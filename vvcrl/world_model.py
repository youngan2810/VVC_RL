"""Physics-Informed Probabilistic Ensemble World Model + Exact Joint MPC (PETS/MOPO) for D8 VVC-RL."""
from itertools import product
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn

from .config import (
    BUDGET_VALUE_SCALE,
    D5_RATE_SAVE_COEF,
    D8_MLP_RESIDUAL_SCALE,
    D8_PPO_LR,
    D8_WM2_ANNEAL_GOPS,
    D8_WM2_BUFFER_CAPACITY,
    D8_WM2_PAIR_RANK,
    D8_WM2_PAIR_SCALE,
    D8_WM2_PRIOR_MIN,
    D8_WM2_R_LOSS_WEIGHT,
    D8_WM2_R_SKIP_SCALE,
    D8_WM2_R_TARGET_CLIP,
    D8_WM2_SKIP_WEIGHT_DECAY,
    D8_WM_CS_ANNEAL_GOPS,
    D8_WM_CS_PRIOR_MIN,
    D8_WM_CS_R_LOSS_WEIGHT,
    D8_WM_CS_R_SKIP_SCALE,
    D8_WM_BATCH_SIZE,
    D8_WM_BETA_NLL,
    D8_WM_BUFFER_CAPACITY,
    D8_WM_DR_CLIP,
    D8_WM_DU_CLIP,
    D8_WM_ENSEMBLE_SIZE,
    D8_WM_INIT_TRAIN_STEPS,
    D8_WM_LR,
    D8_WM_MLP_WEIGHT_DECAY,
    D8_WM_MPC_TEMP,
    D8_WM_SKIP_LR_MULT,
    D8_WM_SKIP_WEIGHT_DECAY,
    D8_WM_STATE,
    D8_WM_UNCERTAINTY_BETA,
    D8_WM_V2OPT_COSINE_UPDATES,
    D8_WM_V2OPT_LR_MIN_MULT,
    D8_WM_V3_MLP_WEIGHT_DECAY,
    D8_WM_V4_COSINE_UPDATES,
    D8_WM_V4B_SKIP_WEIGHT_DECAY,
    D8_WM_WARMUP_GOPS,
    QG_N,
    QG_NX,
    QG_NY,
    is_d8_sac,
    is_d8_wm,
    is_d8_wm2,
    is_d8_wm_cs,
    is_d8_wm_v2opt,
    is_d8_wm_v3,
    is_d8_wm_v4,
    is_d8_wm_v4b,
    is_d8_wm_v2opt_or_v3,
    resolve_ppo_config,
    state_shape,
)
from .ppo import PPO, d5_head_diagnostics, gae, nn_bce, norm_of


def d8_skip_features(g):
    """Extract the 7 normalized controller context features shared across D8 heads."""
    return torch.stack(
        [
            torch.ones_like(g[:, 0]),
            g[:, 0],
            ((g[:, 5] - 0.50) * 4.0).clamp(-3.0, 3.0),
            (g[:, 18] * 4.0).clamp(-2.0, 2.0),
            g[:, 19].clamp(-1.0, 1.0),
            ((g[:, 20] - 0.25) * 3.0).clamp(-2.0, 2.0),
            ((g[:, 22] - 0.30) * 3.0).clamp(-2.0, 2.0),
        ],
        dim=1,
    )


def d8_wm2_skip_features(g):
    """Extend 7 skip features with physical GOP-0 CRA indicator and clip progress (9 dims)."""
    base = d8_skip_features(g)
    is_gop0 = (g[:, 1] < 0.05).to(g.dtype)
    clip_prog = (2.0 * g[:, 1] - 1.0).clamp(-1.0, 1.0)
    return torch.cat([base, is_gop0.unsqueeze(1), clip_prog.unsqueeze(1)], dim=1)


def build_d8_joint_prior(head_specs):
    """Build exact (2160, 7) action index table, strides, and F12 joint log-prior."""
    dims = [len(bins) for _, bins, _, _ in head_specs]
    strides = []
    stride = 1
    for d in reversed(dims):
        strides.append(stride)
        stride *= d
    strides.reverse()

    head_logps = []
    for _, bins, ws_val, ws_prob in head_specs:
        k = len(bins)
        if k <= 1:
            head_logps.append(torch.zeros(k, dtype=torch.float32))
            continue
        gap = float(np.log((ws_prob / (1.0 - ws_prob)) * (k - 1)))
        lg = torch.zeros(k, dtype=torch.float32)
        lg[bins.index(ws_val)] = gap
        head_logps.append(lg.log_softmax(dim=-1))

    joint_rows = list(product(*[range(d) for d in dims]))
    joint_table = torch.tensor(joint_rows, dtype=torch.long)
    prior_logp = torch.zeros(len(joint_rows), dtype=torch.float32)
    for col, lp in enumerate(head_logps):
        prior_logp = prior_logp + lp[joint_table[:, col]]
    return joint_table, torch.tensor(strides, dtype=torch.long), prior_logp


def extract_physics_targets(g, reward, next_g, done):
    """Recover exact GOP bit-usage (% budget) and cap-free residual reward from stored transitions."""
    valid = ~done.bool()
    target_u_pct = (100.0 * (next_g[:, 3] - g[:, 3])).to(torch.float32)
    price = (10.0 * g[:, 14]).clamp_min(0.0)
    cap_exact = -100.0 * price * (next_g[:, 18].clamp_min(0.0) - g[:, 18].clamp_min(0.0))
    target_r_res = (reward - cap_exact).to(torch.float32)
    return valid, target_u_pct, target_r_res, cap_exact


class WMReplayBuffer:
    """Ring replay buffer storing real GOP transitions and per-member Poisson bootstrap weights."""

    def __init__(self, capacity=D8_WM_BUFFER_CAPACITY, ensemble_size=D8_WM_ENSEMBLE_SIZE):
        self.capacity = int(capacity)
        self.ensemble_size = int(ensemble_size)
        if self.capacity < 1 or self.ensemble_size < 1:
            raise ValueError('WMReplayBuffer requires positive capacity and ensemble_size')
        sc, gc = state_shape(D8_WM_STATE)
        self.x = torch.zeros((self.capacity, sc, QG_NY, QG_NX), dtype=torch.float32)
        self.g = torch.zeros((self.capacity, gc), dtype=torch.float32)
        self.actions = torch.zeros((self.capacity, 7), dtype=torch.long)
        self.reward = torch.zeros((self.capacity,), dtype=torch.float32)
        self.next_x = torch.zeros((self.capacity, sc, QG_NY, QG_NX), dtype=torch.float32)
        self.next_g = torch.zeros((self.capacity, gc), dtype=torch.float32)
        self.done = torch.zeros((self.capacity,), dtype=torch.bool)
        self.boot_w = torch.ones((self.capacity, self.ensemble_size), dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    def __len__(self):
        return self.size

    def add_rollout(self, batch):
        done = np.asarray(batch['done'], dtype=bool)
        if done.ndim != 1 or done.size < 2 or not done[-1]:
            raise ValueError('WMReplayBuffer requires complete finite clips')
        n = len(done)
        x = torch.as_tensor(batch['x'], dtype=torch.float32).cpu()
        g = torch.as_tensor(batch['g'], dtype=torch.float32).cpu()
        actions = torch.as_tensor(batch['actions'], dtype=torch.long).cpu()
        reward = torch.as_tensor(batch['reward'], dtype=torch.float32).cpu()
        done_t = torch.as_tensor(done, dtype=torch.bool).cpu()

        next_x = x.clone()
        next_g = g.clone()
        if n > 1:
            non_term = ~done_t[:-1]
            next_x[:-1][non_term] = x[1:][non_term]
            next_g[:-1][non_term] = g[1:][non_term]

        bw = torch.poisson(torch.ones((n, self.ensemble_size), dtype=torch.float32)).clamp(0.0, 4.0)
        empty_rows = bw.sum(dim=1) <= 0.0
        if empty_rows.any():
            fix_cols = torch.randint(0, self.ensemble_size, (int(empty_rows.sum()),))
            bw[empty_rows, fix_cols] = 1.0

        for i in range(n):
            idx = self.ptr
            self.x[idx].copy_(x[i])
            self.g[idx].copy_(g[i])
            self.actions[idx].copy_(actions[i])
            self.reward[idx] = reward[i]
            self.next_x[idx].copy_(next_x[i])
            self.next_g[idx].copy_(next_g[i])
            self.done[idx] = done_t[i]
            self.boot_w[idx].copy_(bw[i])
            self.ptr = (self.ptr + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1

    def sample(self, batch_size):
        if self.size < 1:
            raise ValueError('Cannot sample from empty WMReplayBuffer')
        k = min(int(batch_size), self.size)
        idx = torch.randint(0, self.size, (k,))
        return {
            'x': self.x[idx],
            'g': self.g[idx],
            'actions': self.actions[idx],
            'reward': self.reward[idx],
            'next_x': self.next_x[idx],
            'next_g': self.next_g[idx],
            'done': self.done[idx],
            'boot_w': self.boot_w[idx],
        }

    def all_data(self):
        return {
            'x': self.x[:self.size],
            'g': self.g[:self.size],
            'actions': self.actions[:self.size],
            'reward': self.reward[:self.size],
            'next_x': self.next_x[:self.size],
            'next_g': self.next_g[:self.size],
            'done': self.done[:self.size],
        }

    def state_dict(self):
        return {
            'capacity': self.capacity,
            'ensemble_size': self.ensemble_size,
            'ptr': self.ptr,
            'size': self.size,
            'x': self.x[:self.size].clone(),
            'g': self.g[:self.size].clone(),
            'actions': self.actions[:self.size].clone(),
            'reward': self.reward[:self.size].clone(),
            'next_x': self.next_x[:self.size].clone(),
            'next_g': self.next_g[:self.size].clone(),
            'done': self.done[:self.size].clone(),
            'boot_w': self.boot_w[:self.size].clone(),
        }

    def load_state_dict(self, sd):
        if int(sd['capacity']) != self.capacity or int(sd['ensemble_size']) != self.ensemble_size:
            raise ValueError('WMReplayBuffer shape mismatch')
        sz = int(sd['size'])
        if not 0 <= sz <= self.capacity:
            raise ValueError('Invalid WMReplayBuffer size')
        self.ptr = int(sd['ptr']) % self.capacity
        self.size = sz
        if sz > 0:
            self.x[:sz].copy_(sd['x'])
            self.g[:sz].copy_(sd['g'])
            self.actions[:sz].copy_(sd['actions'])
            self.reward[:sz].copy_(sd['reward'])
            self.next_x[:sz].copy_(sd['next_x'])
            self.next_g[:sz].copy_(sd['next_g'])
            self.done[:sz].copy_(sd['done'])
            self.boot_w[:sz].copy_(sd['boot_w'])


class ProbabilisticDynamicsNet(nn.Module):
    """Dueling factorized heteroscedastic GOP dynamics model (DeltaU%, DeltaR_res)."""

    def __init__(self, head_specs, *, version='v1', pair_scale=None, r_skip_scale=None):
        super().__init__()
        if version not in ('v1', 'v2', 'cs'):
            raise ValueError(f'Unknown ProbabilisticDynamicsNet version: {version}')
        self.version = version
        self.pair_scale = float(D8_WM2_PAIR_SCALE if pair_scale is None else pair_scale)
        self.r_skip_scale = None if r_skip_scale is None else float(r_skip_scale)
        skip_dim = 9 if version in ('v2', 'cs') else 7
        sc, gc = state_shape(D8_WM_STATE)
        self.head_specs = tuple((name, tuple(bins)) for name, bins, _, _ in head_specs)
        self.dims = tuple(len(bins) for _, bins in self.head_specs)
        self.spatial = nn.Sequential(
            nn.Conv2d(sc, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.Tanh(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.Tanh(),
        )
        self.global_net = nn.Sequential(
            nn.Linear(gc, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
        )
        ctx = 16 * 2 + 32 + sc * 2 + gc
        self.trunk = nn.Sequential(nn.Linear(ctx, 48), nn.Tanh())

        self.u_base = nn.Linear(48, 1)
        nn.init.orthogonal_(self.u_base.weight, gain=0.05)
        nn.init.constant_(self.u_base.bias, 12.5)

        self.r_base = nn.Linear(48, 1)
        nn.init.orthogonal_(self.r_base.weight, gain=0.05)
        nn.init.zeros_(self.r_base.bias)

        self.logvar_u_head = nn.Linear(48, 1)
        nn.init.orthogonal_(self.logvar_u_head.weight, gain=0.01)
        nn.init.zeros_(self.logvar_u_head.bias)

        self.logvar_r_head = nn.Linear(48, 1)
        nn.init.orthogonal_(self.logvar_r_head.weight, gain=0.01)
        nn.init.zeros_(self.logvar_r_head.bias)

        for name, bins in self.head_specs:
            if len(bins) <= 1:
                continue
            uh = nn.Linear(48, len(bins))
            nn.init.orthogonal_(uh.weight, gain=0.02)
            nn.init.zeros_(uh.bias)
            setattr(self, f'u_head_{name}', uh)

            usk = nn.Linear(skip_dim, len(bins), bias=False)
            nn.init.normal_(usk.weight, std=0.005)
            setattr(self, f'u_skip_{name}', usk)

            rh = nn.Linear(48, len(bins))
            nn.init.orthogonal_(rh.weight, gain=0.02)
            nn.init.zeros_(rh.bias)
            setattr(self, f'r_head_{name}', rh)

            rsk = nn.Linear(skip_dim, len(bins), bias=False)
            nn.init.normal_(rsk.weight, std=0.005)
            setattr(self, f'r_skip_{name}', rsk)

            if version in ('v2', 'cs'):
                up = nn.Parameter(torch.empty(len(bins), D8_WM2_PAIR_RANK))
                nn.init.normal_(up, std=0.02)
                self.register_parameter(f'u_pair_{name}', up)
                rp = nn.Parameter(torch.empty(len(bins), D8_WM2_PAIR_RANK))
                nn.init.normal_(rp, std=0.02)
                self.register_parameter(f'r_pair_{name}', rp)

    def _encode(self, x, g):
        batch = len(x)
        z = self.spatial(x)
        gz = self.global_net(g)
        p_imp = x[:, 0].clamp(0.0, 1.0)
        area = x[:, 6].clamp_min(1e-8)
        w_hi = (p_imp * area).reshape(batch, QG_N)
        w_lo = ((1.0 - p_imp) * area).reshape(batch, QG_N)

        def wpool(feat, w):
            f = feat.reshape(batch, feat.shape[1], QG_N)
            return (f * w[:, None, :]).sum(-1) / w.sum(-1, keepdim=True).clamp_min(1e-8)

        ctx = torch.cat([wpool(z, w_hi), wpool(z, w_lo), gz, wpool(x, w_hi), wpool(x, w_lo), g], dim=1)
        s_ctrl = d8_wm2_skip_features(g) if getattr(self, 'version', 'v1') in ('v2', 'cs') else d8_skip_features(g)
        return self.trunk(ctx), s_ctrl

    def _pairwise_for_actions(self, actions, prefix):
        if getattr(self, 'version', 'v1') not in ('v2', 'cs'):
            return actions.new_zeros((len(actions),), dtype=torch.float32)
        sum_v = None
        sum_sq = None
        for idx, (name, bins) in enumerate(self.head_specs):
            if len(bins) <= 1:
                continue
            emb = getattr(self, f'{prefix}_pair_{name}')[actions[:, idx]]
            sum_v = emb if sum_v is None else (sum_v + emb)
            sq = emb.square()
            sum_sq = sq if sum_sq is None else (sum_sq + sq)
        inter = 0.5 * (sum_v.square().sum(dim=-1) - sum_sq.sum(dim=-1))
        return getattr(self, 'pair_scale', D8_WM2_PAIR_SCALE) * torch.tanh(inter)

    def _pairwise_all_joint(self, prefix):
        n_heads = len(self.head_specs)
        sum_v = None
        sum_sq = None
        for idx, (name, bins) in enumerate(self.head_specs):
            if len(bins) <= 1:
                continue
            emb = getattr(self, f'{prefix}_pair_{name}')
            shape = tuple(len(bins) if j == idx else 1 for j in range(n_heads)) + (D8_WM2_PAIR_RANK,)
            ev = emb.reshape(shape)
            sum_v = ev if sum_v is None else (sum_v + ev)
            sq = ev.square()
            sum_sq = sq if sum_sq is None else (sum_sq + sq)
        inter = 0.5 * (sum_v.square().sum(dim=-1) - sum_sq.sum(dim=-1))
        return getattr(self, 'pair_scale', D8_WM2_PAIR_SCALE) * torch.tanh(inter.reshape(1, -1))

    def forward(self, x, g):
        h, s_ctrl = self._encode(x, g)
        u0 = self.u_base(h).squeeze(-1)
        r0 = self.r_base(h).squeeze(-1)
        logvar_u = self.logvar_u_head(h).squeeze(-1).clamp(-3.0, 4.5)
        logvar_r = self.logvar_r_head(h).squeeze(-1).clamp(-4.0, 3.0)
        du = {}
        dr = {}
        ver = getattr(self, 'version', 'v1')
        custom_rs = getattr(self, 'r_skip_scale', None)
        r_skip_scale = custom_rs if custom_rs is not None else (D8_WM_CS_R_SKIP_SCALE if ver == 'cs' else (D8_WM2_R_SKIP_SCALE if ver == 'v2' else 1.0))
        for name, bins in self.head_specs:
            if len(bins) <= 1:
                du[name] = u0.new_zeros((len(x), 1))
                dr[name] = r0.new_zeros((len(x), 1))
                continue
            raw_du = getattr(self, f'u_skip_{name}')(s_ctrl) + D8_MLP_RESIDUAL_SCALE * torch.tanh(getattr(self, f'u_head_{name}')(h))
            du[name] = (raw_du - raw_du.mean(dim=-1, keepdim=True)).clamp(-D8_WM_DU_CLIP, D8_WM_DU_CLIP)
            raw_dr = r_skip_scale * getattr(self, f'r_skip_{name}')(s_ctrl) + D8_MLP_RESIDUAL_SCALE * torch.tanh(getattr(self, f'r_head_{name}')(h))
            dr[name] = (raw_dr - raw_dr.mean(dim=-1, keepdim=True)).clamp(-D8_WM_DR_CLIP, D8_WM_DR_CLIP)
        return u0, r0, logvar_u, logvar_r, du, dr

    def predict_for_actions(self, x, g, actions):
        u0, r0, logvar_u, logvar_r, du, dr = self.forward(x, g)
        total_du = u0.clone()
        total_dr = r0.clone()
        for idx, (name, _) in enumerate(self.head_specs):
            a_idx = actions[:, idx].unsqueeze(1)
            total_du = total_du + du[name].gather(1, a_idx).squeeze(1)
            total_dr = total_dr + dr[name].gather(1, a_idx).squeeze(1)
        if getattr(self, 'version', 'v1') in ('v2', 'cs'):
            total_du = total_du + self._pairwise_for_actions(actions, 'u')
            total_dr = total_dr + self._pairwise_for_actions(actions, 'r')
        return total_du, total_dr, logvar_u, logvar_r

    def predict_all_joint(self, x, g):
        u0, _, _, _, du, dr = self.forward(x, g)
        batch = len(x)
        du_joint = u0.new_zeros((batch, *self.dims))
        dr_joint = u0.new_zeros((batch, *self.dims))
        for idx, (name, bins) in enumerate(self.head_specs):
            shape = (batch,) + tuple(len(bins) if j == idx else 1 for j in range(len(self.head_specs)))
            du_joint = du_joint + du[name].reshape(shape)
            dr_joint = dr_joint + dr[name].reshape(shape)
        du_flat = du_joint.reshape(batch, -1)
        dr_flat = dr_joint.reshape(batch, -1)
        if getattr(self, 'version', 'v1') in ('v2', 'cs'):
            du_flat = du_flat + self._pairwise_all_joint('u')
            dr_flat = dr_flat + self._pairwise_all_joint('r')
        return u0, du_flat, dr_flat


def wm_v2opt_lr_mult(update_count, total_updates=D8_WM_V2OPT_COSINE_UPDATES):
    """Deterministic cosine LR multiplier (1.0 -> D8_WM_V2OPT_LR_MIN_MULT) keyed solely by update_count."""
    u = int(update_count)
    if u <= 1:
        return 1.0
    denom = float(max(int(total_updates) - 1, 1))
    p = min(1.0, float(u - 1) / denom)
    return float(D8_WM_V2OPT_LR_MIN_MULT + (1.0 - D8_WM_V2OPT_LR_MIN_MULT) * 0.5 * (1.0 + math.cos(math.pi * p)))


def joint_mpc_evaluate(
    ensemble,
    x,
    g,
    wm_confidence,
    prior_logp,
    *,
    wm_prior_weight=1.0,
    video_calibrated_lookahead=False,
    anchor_relative_lcb=False,
    rd_lagrangian=False,
    relaxed_budget_margin=False,
    calibrated_v3_rd=False,
    calibrated_v4_rd=False,
    calibrated_v4b_rd=False,
    generalized_horizon=False,
    gop_frac=0.125,
    rate_tolerance=0.02,
    beta=D8_WM_UNCERTAINTY_BETA,
    temp=D8_WM_MPC_TEMP,
):
    """Evaluate all joint D8 actions with Physics-Informed Budget Lookahead and MOPO penalty."""
    batch = len(x)
    head_specs = ensemble[0].head_specs
    dims = ensemble[0].dims

    if generalized_horizon:
        n_gops = max(1.0, float(round(1.0 / float(gop_frac))))
        scale_n = 8.0 / n_gops
        t_gop = torch.round(g[:, 1] * n_gops).clamp(0.0, n_gops - 1.0).unsqueeze(1)
        rem_gops = (n_gops - 1.0 - t_gop).clamp_min(0.0)
        nom_first = 16.5 * scale_n
        nom_steady = 11.6 * scale_n
        u0_lo, u0_hi = 4.0 * scale_n, 25.0 * scale_n
        st_lo, st_hi = 8.0 * scale_n, 14.5 * scale_n
        cb_lo, cb_hi = 8.5 * scale_n, 16.0 * scale_n
        vb_lo, vb_hi = -3.0 * scale_n, 3.5 * scale_n
        min_du = 0.5 * scale_n
    else:
        scale_n = 1.0
        t_gop = torch.round(g[:, 1] * 8.0).clamp(0.0, 7.0).unsqueeze(1)
        rem_gops = (7.0 - t_gop).clamp_min(0.0)
        nom_first = 16.5
        nom_steady = 11.6
        u0_lo, u0_hi = 4.0, 25.0
        st_lo, st_hi = 8.0, 14.5
        cb_lo, cb_hi = 8.5, 16.0
        vb_lo, vb_hi = -3.0, 3.5
        min_du = 0.5

    u_t = (100.0 * g[:, 3]).unsqueeze(1)
    price = (10.0 * g[:, 14]).clamp_min(0.0).unsqueeze(1)
    c_end = 100.0 * (1.0 + float(rate_tolerance))

    if video_calibrated_lookahead:
        nom_cum = nom_first + (t_gop - 1.0).clamp_min(0.0) * nom_steady
        video_bias = torch.where(
            t_gop > 0.5,
            ((u_t - nom_cum) / t_gop.clamp_min(1.0)).clamp(vb_lo, vb_hi),
            torch.zeros_like(u_t),
        )
        cal_steady = (nom_steady + 0.6 * video_bias).clamp(cb_lo, cb_hi)

    if rd_lagrangian:
        if calibrated_v4b_rd:
            lam_bd = (0.008 * torch.exp(-0.75 * g[:, 0])).clamp(0.004, 0.016).unsqueeze(1)
            c_end_eff = c_end - 0.8
        elif calibrated_v4_rd:
            lam_bd = (0.008 * torch.exp(-0.75 * g[:, 0])).clamp(0.004, 0.016).unsqueeze(1)
            c_end_eff = c_end - 0.5
        elif calibrated_v3_rd:
            lam_bd = (0.014 * torch.exp(-0.50 * g[:, 0])).clamp(0.010, 0.024).unsqueeze(1)
            c_end_eff = c_end - 1.0
        elif relaxed_budget_margin:
            lam_bd = (0.010 * torch.exp(-0.75 * g[:, 0])).clamp(0.005, 0.020).unsqueeze(1)
            c_end_eff = c_end - 0.5
        else:
            lam_bd = (0.022 * torch.exp(-0.75 * g[:, 0])).clamp(0.012, 0.042).unsqueeze(1)
            c_end_eff = c_end - 2.0
    else:
        c_end_eff = c_end
    cur_hot_bias = (0.5 * video_bias.clamp_min(0.0)) if (rd_lagrangian and video_calibrated_lookahead) else 0.0

    dq_members = []
    dr_members = []
    for member in ensemble:
        u0_k, du_joint_k, dr_joint_k = member.predict_all_joint(x, g)
        u0_c = u0_k.unsqueeze(1).clamp(u0_lo, u0_hi)
        steady_u0 = u0_c.clamp(st_lo, st_hi)
        if video_calibrated_lookahead:
            u_rem_mid = 0.5 * cal_steady + 0.5 * steady_u0
            if rd_lagrangian:
                u_rem_mid = torch.maximum(u_rem_mid, cal_steady)
            u_rem = torch.where(t_gop < 0.5, torch.full_like(u0_c, nom_steady), u_rem_mid)
        else:
            u_rem = torch.where(t_gop < 0.5, torch.full_like(u0_c, nom_steady), 0.5 * nom_steady + 0.5 * steady_u0)
        delta_u_k = (u0_c + du_joint_k).clamp_min(min_du)
        u_end_k = u_t + delta_u_k + cur_hot_bias + rem_gops * u_rem
        u_end_base_k = u_t + u0_c + cur_hot_bias + rem_gops * u_rem
        cap_pen_k = -price * (torch.relu(u_end_k - c_end_eff) - torch.relu(u_end_base_k - c_end_eff))
        if rd_lagrangian:
            if calibrated_v4b_rd:
                surplus_gate = torch.sigmoid((u_end_base_k - 98.5) / 1.5)
                eff_du_k = torch.where(du_joint_k < 0.0, du_joint_k * surplus_gate, du_joint_k)
                obj_k = dr_joint_k - lam_bd * eff_du_k
            else:
                obj_k = dr_joint_k - lam_bd * du_joint_k
        else:
            obj_k = dr_joint_k
        dq_members.append(obj_k + cap_pen_k)
        dr_members.append(obj_k)

    dq_stack = torch.stack(dq_members, dim=0)
    dr_stack = torch.stack(dr_members, dim=0)
    if anchor_relative_lcb:
        anchor_idx = int(prior_logp.argmax().item())
        dq_stack = dq_stack - dq_stack[:, :, anchor_idx:anchor_idx + 1]
        dr_stack = dr_stack - dr_stack[:, :, anchor_idx:anchor_idx + 1]
    q_mean = dq_stack.mean(dim=0)
    q_std = dq_stack.std(dim=0, unbiased=False)
    dr_mean = dr_stack.mean(dim=0)
    dr_std = dr_stack.std(dim=0, unbiased=False)

    conf = float(wm_confidence.item()) if isinstance(wm_confidence, torch.Tensor) else float(wm_confidence)
    conf = max(0.0, min(1.0, conf))
    pw = float(wm_prior_weight.item()) if isinstance(wm_prior_weight, torch.Tensor) else float(wm_prior_weight)
    pw = max(0.0, min(1.0, pw))
    prior = pw * prior_logp.to(x.device).unsqueeze(0)
    joint_logits = prior + conf * (q_mean - float(beta) * q_std) / float(temp)
    unconstrained_logits = prior + conf * (dr_mean - float(beta) * dr_std) / float(temp)
    budget_flip_rate = float((joint_logits.argmax(dim=-1) != unconstrained_logits.argmax(dim=-1)).float().mean().item())

    joint_probs = joint_logits.softmax(dim=-1).reshape((batch, *dims))
    logits_map = {}
    for idx, (name, _) in enumerate(head_specs):
        reduce_dims = tuple(d + 1 for d in range(len(head_specs)) if d != idx)
        marg_p = joint_probs.sum(dim=reduce_dims)
        logits_map[name] = marg_p.clamp_min(1e-12).log()

    return joint_logits, logits_map, q_mean, q_std, budget_flip_rate


def beta_nll_loss(target, mean, logvar, weight, beta=D8_WM_BETA_NLL):
    """Seitzer et al. (ICLR 2022) heteroscedastic Beta-NLL masked by bootstrap weights."""
    var = logvar.exp()
    inv_var = torch.exp(-logvar)
    nll = 0.5 * ((target - mean).square() * inv_var + logvar)
    scaled = (var.detach() ** float(beta)) * nll
    w = weight.clamp_min(0.0)
    return (scaled * w).sum() / w.sum().clamp_min(1.0)


class WorldModelLearner:
    """Supervised PETS-Ensemble learner + Exact Joint MPC planner (no PPO/SAC)."""

    def __init__(self, model, config=None):
        if not is_d8_wm(model.state_version):
            raise ValueError(f'WorldModelLearner requires {D8_WM_STATE}, got {model.state_version}')
        config = resolve_ppo_config(model.state_version, config)
        self.model, self.config = model, config
        self.gamma = float(config.gamma)
        self.isolated = True

        ap, cp = model.actor_parameters(), model.critic_parameters()
        if set(map(id, ap)) & set(map(id, cp)) or set(map(id, ap + cp)) != set(map(id, model.parameters())):
            raise ValueError('WM ensemble/critic parameter partition is not disjoint and exhaustive')

        skip_params, mlp_params = model.d8_wm_param_groups()
        if set(map(id, skip_params)) & set(map(id, mlp_params)) or set(map(id, skip_params + mlp_params)) != set(map(id, ap)):
            raise ValueError('WM skip/MLP parameter partition is not disjoint and exhaustive')

        self.is_v2 = is_d8_wm2(model.state_version)
        self.is_cs = is_d8_wm_cs(model.state_version)
        self.is_v2opt = is_d8_wm_v2opt(model.state_version)
        self.is_v3 = is_d8_wm_v3(model.state_version)
        self.is_v4 = is_d8_wm_v4(model.state_version)
        self.is_v4b = is_d8_wm_v4b(model.state_version)
        self.is_v2opt_family = is_d8_wm_v2opt_or_v3(model.state_version) or self.is_v4
        self.is_v2_family = self.is_v2 or self.is_cs
        skip_wd = D8_WM_V4B_SKIP_WEIGHT_DECAY if self.is_v4b else (D8_WM2_SKIP_WEIGHT_DECAY if self.is_v2_family else D8_WM_SKIP_WEIGHT_DECAY)
        mlp_wd = D8_WM_V3_MLP_WEIGHT_DECAY if (self.is_v3 or self.is_v4) else D8_WM_MLP_WEIGHT_DECAY
        self.optimizer = torch.optim.AdamW(
            [
                {'params': skip_params, 'name': 'wm_skip', 'lr': config.learning_rate * D8_WM_SKIP_LR_MULT, 'weight_decay': skip_wd},
                {'params': mlp_params, 'name': 'wm_mlp', 'lr': config.learning_rate, 'weight_decay': mlp_wd},
                {'params': cp, 'name': 'critic', 'lr': D8_PPO_LR, 'weight_decay': 0.0},
            ],
            lr=config.learning_rate,
        )
        self._base_lrs = [float(pg['lr']) for pg in self.optimizer.param_groups]
        self.buffer = WMReplayBuffer(D8_WM2_BUFFER_CAPACITY if self.is_v2_family else D8_WM_BUFFER_CAPACITY, len(model.wm_ensemble))
        self.update_count = 0

    def _strip_rate_save(self, g, target_u, target_r):
        if self.is_v2opt_family:
            nom_u = torch.where(g[:, 1] < 0.05, torch.full_like(target_u, 16.5), torch.full_like(target_u, 11.6))
            return target_r + D5_RATE_SAVE_COEF * (target_u - nom_u)
        if self.is_cs:
            return target_r + D5_RATE_SAVE_COEF * (target_u - 12.5)
        return target_r

    def extra_state_dict(self):
        return {
            'buffer': self.buffer.state_dict(),
            'update_count': int(self.update_count),
        }

    def load_extra_state_dict(self, sd):
        self.buffer.load_state_dict(sd['buffer'])
        self.update_count = int(sd['update_count'])

    def _named_head_groups(self):
        groups = {}
        for name, bins, _, _ in self.model._d8_head_specs:
            if len(bins) <= 1:
                continue
            h_ps = []
            s_ps = []
            for m in self.model.wm_ensemble:
                h_ps.extend(getattr(m, f'u_head_{name}').parameters())
                h_ps.extend(getattr(m, f'r_head_{name}').parameters())
                s_ps.extend(getattr(m, f'u_skip_{name}').parameters())
                s_ps.extend(getattr(m, f'r_skip_{name}').parameters())
            groups[f'{name}_head'] = h_ps
            groups[f'skip_{name}'] = s_ps
        return groups

    def _evaluate_fit_metrics(self, data):
        with torch.no_grad():
            x = data['x']
            g = data['g']
            actions = data['actions']
            reward = data['reward']
            next_g = data['next_g']
            done = data['done']
            valid, target_u, target_r, _ = extract_physics_targets(g, reward, next_g, done)
            target_r = self._strip_rate_save(g, target_u, target_r)
            if not valid.any():
                return {'wm_u_mae': 0.0, 'wm_u_r2': 0.0, 'wm_r_mae': 0.0, 'wm_r_r2': 0.0}
            u_preds = []
            r_preds = []
            for m in self.model.wm_ensemble:
                up, rp, _, _ = m.predict_for_actions(x[valid], g[valid], actions[valid])
                u_preds.append(up)
                r_preds.append(rp)
            u_mean = torch.stack(u_preds, dim=0).mean(dim=0)
            r_mean = torch.stack(r_preds, dim=0).mean(dim=0)
            tu = target_u[valid]
            tr = target_r[valid]
            u_var = float(tu.var(unbiased=False))
            r_var = float(tr.var(unbiased=False))
            u_mse = float((u_mean - tu).square().mean())
            r_mse = float((r_mean - tr).square().mean())
            return {
                'wm_u_mae': float((u_mean - tu).abs().mean()),
                'wm_u_r2': float(1.0 - u_mse / max(u_var, 1e-6)),
                'wm_r_mae': float((r_mean - tr).abs().mean()),
                'wm_r_r2': float(1.0 - r_mse / max(r_var, 1e-6)),
            }

    def update(self, batch, diagnostics_path=None):
        m, c = self.model, self.config
        if len(batch['done']) < 2 or not bool(batch['done'][-1]):
            raise ValueError('WorldModelLearner requires complete finite episodes')
        x = torch.as_tensor(batch['x'], dtype=torch.float32)
        g = torch.as_tensor(batch['g'], dtype=torch.float32)
        actions = torch.as_tensor(batch['actions'], dtype=torch.long)
        rewards = np.asarray(batch['reward'], dtype=np.float32)
        done = np.asarray(batch['done'], dtype=bool)
        old_lp = torch.as_tensor(batch['log_prob'], dtype=torch.float32)
        old_val = torch.as_tensor(batch['value'], dtype=torch.float32)
        target = torch.as_tensor(batch['aux_target'], dtype=torch.float32)
        weight = torch.as_tensor(batch['aux_weight'], dtype=torch.float32)

        raw_adv, raw_ret = gae(rewards, batch['value'], done, c.gamma, c.gae_lambda)
        ret_t = torch.as_tensor(raw_ret, dtype=torch.float32)
        adv_norm = (raw_adv - raw_adv.mean()) / max(float(raw_adv.std()), 1e-8)

        with torch.no_grad():
            old_out = m.evaluate(x, g, actions)
            replay_err = float((old_out['log_prob'] - old_lp).abs().max())
            val_err = float((old_out['value'] - old_val).abs().max())
            old_joint_probs = old_out['joint_logits'].softmax(dim=-1)
            old_residual_val = old_out['value_residual'].cpu().numpy()
            old_budget_off = old_out['value_budget_offset'].cpu().numpy()
            old_head_diag = d5_head_diagnostics(old_out)
            res_ret = raw_ret - old_budget_off
            res_var = float(np.var(res_ret))
            res_ev = 1.0 - float(np.var(res_ret - old_residual_val)) / res_var if res_var > 1e-8 else 0.0

        head_groups = self._named_head_groups()
        head_before = {k: [p.detach().clone() for p in ps] for k, ps in head_groups.items()}
        all_wm_head_params = [p for ps in head_groups.values() for p in ps]
        before_wm_head = [p.detach().clone() for p in all_wm_head_params]
        before_critic = m.critic[-1].weight.detach().clone()

        self.buffer.add_rollout(batch)
        self.update_count += 1
        cosine_horizon = D8_WM_V4_COSINE_UPDATES if self.is_v4 else D8_WM_V2OPT_COSINE_UPDATES
        lr_mult = wm_v2opt_lr_mult(self.update_count, cosine_horizon) if self.is_v2opt_family else 1.0
        if self.is_v2opt_family:
            for pg, base_lr in zip(self.optimizer.param_groups, self._base_lrs):
                pg['lr'] = base_lr * lr_mult
        n_steps = D8_WM_INIT_TRAIN_STEPS if self.update_count == 1 else int(c.epochs)
        ap = m.actor_parameters()
        cp = m.critic_parameters()

        # Transition confidence and optional prior annealing smoothly with buffer growth
        with torch.no_grad():
            m.wm_confidence.fill_(min(1.0, len(self.buffer) / float(D8_WM_WARMUP_GOPS)))
            if self.is_cs and hasattr(m, 'wm_prior_weight'):
                frac = min(1.0, len(self.buffer) / float(D8_WM_CS_ANNEAL_GOPS))
                m.wm_prior_weight.fill_(max(D8_WM_CS_PRIOR_MIN, 1.0 - (1.0 - D8_WM_CS_PRIOR_MIN) * frac))
            elif self.is_v2 and hasattr(m, 'wm_prior_weight'):
                frac = min(1.0, len(self.buffer) / float(D8_WM2_ANNEAL_GOPS))
                m.wm_prior_weight.fill_(max(D8_WM2_PRIOR_MIN, 1.0 - (1.0 - D8_WM2_PRIOR_MIN) * frac))

        group_norms = {k: [] for k in head_groups}
        step_metrics = []
        n_rollout = len(x)
        n_members = len(m.wm_ensemble)

        for _ in range(n_steps):
            bs = self.buffer.sample(D8_WM_BATCH_SIZE)
            bx = bs['x']
            bg = bs['g']
            bact = bs['actions']
            breward = bs['reward']
            bng = bs['next_g']
            bdone = bs['done']
            bbw = bs['boot_w']
            bvalid, bt_u, bt_r, _ = extract_physics_targets(bg, breward, bng, bdone)

            wm_u_loss = x.new_tensor(0.0)
            wm_r_loss = x.new_tensor(0.0)
            if bvalid.any():
                vf = bvalid.to(torch.float32)
                bt_r_raw = self._strip_rate_save(bg, bt_u, bt_r)
                bt_r_fit = bt_r_raw.clamp(-D8_WM2_R_TARGET_CLIP, D8_WM2_R_TARGET_CLIP) if self.is_v2_family else bt_r_raw
                for k_idx, member in enumerate(m.wm_ensemble):
                    up, rp, lvu, lvr = member.predict_for_actions(bx, bg, bact)
                    wk = vf * bbw[:, k_idx]
                    wm_u_loss = wm_u_loss + beta_nll_loss(bt_u, up, lvu, wk)
                    wm_r_loss = wm_r_loss + beta_nll_loss(bt_r_fit, rp, lvr, wk)
                wm_u_loss = wm_u_loss / float(n_members)
                wm_r_loss = wm_r_loss / float(n_members)
            r_w = D8_WM_CS_R_LOSS_WEIGHT if self.is_cs else (D8_WM2_R_LOSS_WEIGHT if self.is_v2 else 1.0)
            wm_loss = wm_u_loss + r_w * wm_r_loss

            # Disjoint Critic & Auxiliary update on fresh rollout states (for diagnostic parity)
            c_idx = torch.randint(0, n_rollout, (min(int(c.minibatch), n_rollout),))
            cx, cg, cact = x[c_idx], g[c_idx], actions[c_idx]
            cz, cpool = m._features(cx, cg, m.critic_spatial, m.critic_global)
            c_d_roi_lo = m._d8_roi_lo.to(cx.device)[cact[:, 0]][:, None, None]
            c_d_bg_lo = m._d8_bg_lo.to(cx.device)[cact[:, 1]][:, None, None]
            c_d_bg_hi = m._d8_bg_hi.to(cx.device)[cact[:, 2]][:, None, None]
            p_imp_c = cx[:, 0].clamp(0.0, 1.0)
            if self.is_v4:
                c_d_gamma = m._d8_gamma.to(cx.device)[cact[:, 3]][:, None, None]
                p_eff_c = torch.where(p_imp_c > 0.0, p_imp_c.clamp_min(1e-6).pow(c_d_gamma), torch.zeros_like(p_imp_c))
                deltas_lo = torch.round(p_eff_c * c_d_roi_lo + (1.0 - p_eff_c) * c_d_bg_lo).clamp(-6.0, 6.0)
                deltas_hi = torch.round((1.0 - p_eff_c) * c_d_bg_hi).clamp(-6.0, 6.0)
            else:
                deltas_lo = torch.round(p_imp_c * c_d_roi_lo + (1.0 - p_imp_c) * c_d_bg_lo).clamp(-4.0, 6.0)
                deltas_hi = torch.round((1.0 - p_imp_c) * c_d_bg_hi).clamp(-4.0, 6.0)
            c_aux = m.auxiliary(torch.cat([cz, (deltas_lo / 6.0).unsqueeze(1), (deltas_hi / 6.0).unsqueeze(1)], dim=1)).squeeze(1)
            c_vres = m.critic(cpool).squeeze(-1)
            c_voff = m.value_budget_offset(cg)
            val_loss = 0.5 * (c_vres - (ret_t[c_idx] - c_voff)).square().mean()
            per_aux = nn_bce(c_aux, target[c_idx])
            aux_loss = (per_aux * weight[c_idx]).sum() / weight[c_idx].sum().clamp_min(1.0)

            loss = wm_loss + c.value_coef * val_loss + c.auxiliary_coef * aux_loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite World Model objective')

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            wm_head_grad_norm = norm_of(p.grad for p in all_wm_head_params)
            for k_name, ps in head_groups.items():
                group_norms[k_name].append(norm_of(p.grad for p in ps))

            wm_grad = float(torch.nn.utils.clip_grad_norm_(ap, c.max_grad, error_if_nonfinite=True))
            critic_grad = float(torch.nn.utils.clip_grad_norm_(cp, c.max_grad, error_if_nonfinite=True))
            self.optimizer.step()

            if any(not torch.isfinite(p).all() for p in m.parameters()):
                raise ValueError('Nonfinite parameter in World Model update')
            step_metrics.append(
                {
                    'wm_loss': float(wm_loss.detach()),
                    'wm_u_loss': float(wm_u_loss.detach()),
                    'wm_r_loss': float(wm_r_loss.detach()),
                    'value_loss': float(val_loss.detach()),
                    'aux_loss': float(aux_loss.detach()),
                    'grad_norm': float((wm_grad ** 2 + critic_grad ** 2) ** 0.5),
                    'policy_head_gradient_norm': wm_head_grad_norm,
                    'actor_preclip_grad_norm': wm_grad,
                    'critic_preclip_grad_norm': critic_grad,
                }
            )

        with torch.no_grad():
            new_out = m.evaluate(x, g, actions)
            new_joint_probs = new_out['joint_logits'].softmax(dim=-1)
            kl_step = float((old_joint_probs * (old_out['joint_logits'].log_softmax(-1) - new_out['joint_logits'].log_softmax(-1))).sum(-1).mean())
            prior_logp = m._wm_prior_logp.unsqueeze(0).to(x.device)
            kl_to_init = float((new_joint_probs * (new_out['joint_logits'].log_softmax(-1) - prior_logp)).sum(-1).mean())
            entropy_mean = float(new_out['entropy_mean'].mean())
            epi_std_mean = float(new_out['wm_q_std'].mean())
            budget_flip = float(new_out['wm_budget_coupling_flip_rate'].mean())

        buf_fit = self._evaluate_fit_metrics(self.buffer.all_data())
        cur_valid = ~torch.as_tensor(done, dtype=torch.bool)
        if cur_valid.any():
            cur_g = g.clone()
            cur_ng = g.clone()
            cur_ng[:-1] = g[1:]
            cur_fit = self._evaluate_fit_metrics(
                {
                    'x': x,
                    'g': cur_g,
                    'actions': actions,
                    'reward': torch.as_tensor(rewards, dtype=torch.float32),
                    'next_g': cur_ng,
                    'done': torch.as_tensor(done, dtype=torch.bool),
                }
            )
        else:
            cur_fit = {'wm_u_mae': 0.0, 'wm_u_r2': 0.0, 'wm_r_mae': 0.0, 'wm_r_r2': 0.0}

        module_diagnostics = {
            k_name: {
                'policy_loss_grad_norm_mean': float(np.mean(group_norms[k_name])),
                'weighted_entropy_grad_norm_mean': 0.0,
                'total_preclip_grad_norm_mean': float(np.mean(group_norms[k_name])),
                'parameter_max_change': max(float((p.detach() - old).abs().max()) for p, old in zip(ps, head_before[k_name])),
            }
            for k_name, ps in head_groups.items()
        }

        head_probs = np.concatenate([new_out[f'{name}_logits'].softmax(-1).detach().cpu().numpy() for name, _, _, _ in m._d8_head_specs], axis=1)
        learning = {
            'advantage_mean': float(raw_adv.mean()),
            'advantage_std': float(raw_adv.std()),
            'return_mean': float(raw_ret.mean()),
            'return_std': float(raw_ret.std()),
            'explained_variance': float(1.0 - np.var(raw_ret - old_val.numpy()) / max(float(np.var(raw_ret)), 1e-8)),
            'value_decomposition': {
                'budget_offset_mean': float(old_budget_off.mean()),
                'budget_offset_std': float(old_budget_off.std()),
                'residual_return_mean': float(res_ret.mean()),
                'residual_return_std': float(res_ret.std()),
                'residual_explained_variance': float(res_ev),
            },
            'head_behavior_before_update': old_head_diag,
        }

        if diagnostics_path is not None:
            path = Path(diagnostics_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                advantage_raw=raw_adv,
                returns=raw_ret,
                reward=rewards,
                done=done,
                old_value=old_val.numpy(),
                advantage_normalized=adv_norm,
                factor_probabilities=head_probs,
                factor_actions=actions.cpu().numpy(),
                wm_q_mean=new_out['wm_q_mean'].cpu().numpy(),
                wm_q_std=new_out['wm_q_std'].cpu().numpy(),
            )
            learning['transition_signals_file'] = path.name

        stats = {
            'policy_loss': float(np.mean([r['wm_loss'] for r in step_metrics])),
            'wm_loss': float(np.mean([r['wm_loss'] for r in step_metrics])),
            'wm_u_loss': float(np.mean([r['wm_u_loss'] for r in step_metrics])),
            'wm_r_loss': float(np.mean([r['wm_r_loss'] for r in step_metrics])),
            'value_loss': float(np.mean([r['value_loss'] for r in step_metrics])),
            'aux_loss': float(np.mean([r['aux_loss'] for r in step_metrics])),
            'entropy_mean': entropy_mean,
            'approx_kl_joint': kl_step,
            'kl_to_init': kl_to_init,
            'clip_fraction': 0.0,
            'grad_norm': float(np.mean([r['grad_norm'] for r in step_metrics])),
            'policy_head_gradient_norm': float(np.mean([r['policy_head_gradient_norm'] for r in step_metrics])),
            'actor_preclip_grad_norm': float(np.mean([r['actor_preclip_grad_norm'] for r in step_metrics])),
            'critic_preclip_grad_norm': float(np.mean([r['critic_preclip_grad_norm'] for r in step_metrics])),
            'independent_gradient_clipping': True,
            'optimizer_steps': len(step_metrics),
            'early_stop': False,
            'replay_logprob_error': replay_err,
            'replay_value_error': val_err,
            'actor_head_change': max(float((p.detach() - old).abs().max()) for p, old in zip(all_wm_head_params, before_wm_head)),
            'critic_head_change': float((m.critic[-1].weight - before_critic).abs().max().detach()),
            'module_diagnostics': module_diagnostics,
            'learning_diagnostics': learning,
            'buffer_size': int(len(self.buffer)),
            'wm_confidence': float(m.wm_confidence.item()),
            'wm_prior_weight': float(m.wm_prior_weight.item()) if hasattr(m, 'wm_prior_weight') else 1.0,
            'wm_epistemic_std': epi_std_mean,
            'wm_budget_coupling_flip_rate': budget_flip,
            'wm_u_mae': buf_fit['wm_u_mae'],
            'wm_u_r2': buf_fit['wm_u_r2'],
            'wm_r_mae': buf_fit['wm_r_mae'],
            'wm_r_r2': buf_fit['wm_r_r2'],
            'wm_rollout_u_mae': cur_fit['wm_u_mae'],
            'wm_rollout_u_r2': cur_fit['wm_u_r2'],
        }
        if self.is_v2opt_family:
            stats['wm_lr_mult'] = float(lr_mult)
        return stats


def make_learner(model, config=None):
    """Instantiate WorldModelLearner for D8-WM, FactorizedDiscreteSAC for D8-SAC, or PPO otherwise."""
    if is_d8_wm(model.state_version):
        return WorldModelLearner(model, config)
    if is_d8_sac(model.state_version):
        from .sac import FactorizedDiscreteSAC
        return FactorizedDiscreteSAC(model, config)
    return PPO(model, config)

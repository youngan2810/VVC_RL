"""Factorized Discrete Soft Actor-Critic (SAC) for D8 Per-GOP 3-Action VVC-RL."""
import copy
import math
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn

from .config import (
    BUDGET_VALUE_SCALE,
    D8_MLP_LR_MULT,
    D8_MLP_RESIDUAL_SCALE,
    D8_MLP_WEIGHT_DECAY,
    D8_SAC_ADV_CLIP,
    D8_SAC_ALPHA_INIT,
    D8_SAC_ALPHA_LR,
    D8_SAC_ALPHA_MAX,
    D8_SAC_ALPHA_MIN,
    D8_SAC_ACTOR_STEPS,
    D8_SAC_BUFFER_CAPACITY,
    D8_SAC_CRITIC_STEPS,
    D8_SAC_INIT_ACTOR_STEPS,
    D8_SAC_INIT_CRITIC_STEPS,
    D8_SAC_KL_COEF,
    D8_SAC_Q_LR,
    D8_SAC_SKIP_LR_MULT,
    D8_SAC_STATE,
    D8_SAC_TARGET_ENTROPY,
    D8_SAC_TAU,
    QG_N,
    QG_NX,
    QG_NY,
    grid_dims,
    is_d8_cs,
    is_d8_sac,
    resolve_ppo_config,
    state_shape,
)
from .model import ActorCritic
from .ppo import PPO, d5_head_diagnostics, diagnostic_groups, gae, nn_bce, norm_of


class ReplayBuffer:
    """Fixed-capacity ring replay buffer storing complete GOP transitions."""

    def __init__(self, capacity=D8_SAC_BUFFER_CAPACITY):
        self.capacity = int(capacity)
        if self.capacity < 1:
            raise ValueError('ReplayBuffer capacity must be positive')
        sc, gc = state_shape(D8_SAC_STATE)
        self.x = torch.zeros((self.capacity, sc, QG_NY, QG_NX), dtype=torch.float32)
        self.g = torch.zeros((self.capacity, gc), dtype=torch.float32)
        self.actions = torch.zeros((self.capacity, 7), dtype=torch.long)
        self.reward = torch.zeros((self.capacity,), dtype=torch.float32)
        self.next_x = torch.zeros((self.capacity, sc, QG_NY, QG_NX), dtype=torch.float32)
        self.next_g = torch.zeros((self.capacity, gc), dtype=torch.float32)
        self.done = torch.zeros((self.capacity,), dtype=torch.bool)
        self.aux_target = torch.zeros((self.capacity, QG_NY, QG_NX), dtype=torch.float32)
        self.aux_weight = torch.zeros((self.capacity, QG_NY, QG_NX), dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    def __len__(self):
        return self.size

    def add_rollout(self, batch):
        done = np.asarray(batch['done'], dtype=bool)
        if done.ndim != 1 or done.size < 2 or not done[-1]:
            raise ValueError('ReplayBuffer requires complete finite clips')
        n = len(done)
        x = torch.as_tensor(batch['x'], dtype=torch.float32).cpu()
        g = torch.as_tensor(batch['g'], dtype=torch.float32).cpu()
        actions = torch.as_tensor(batch['actions'], dtype=torch.long).cpu()
        reward = torch.as_tensor(batch['reward'], dtype=torch.float32).cpu()
        aux_t = torch.as_tensor(batch['aux_target'], dtype=torch.float32).cpu()
        aux_w = torch.as_tensor(batch['aux_weight'], dtype=torch.float32).cpu()
        done_t = torch.as_tensor(done, dtype=torch.bool).cpu()

        next_x = x.clone()
        next_g = g.clone()
        if n > 1:
            non_term = ~done_t[:-1]
            next_x[:-1][non_term] = x[1:][non_term]
            next_g[:-1][non_term] = g[1:][non_term]

        for i in range(n):
            idx = self.ptr
            self.x[idx].copy_(x[i])
            self.g[idx].copy_(g[i])
            self.actions[idx].copy_(actions[i])
            self.reward[idx] = reward[i]
            self.next_x[idx].copy_(next_x[i])
            self.next_g[idx].copy_(next_g[i])
            self.done[idx] = done_t[i]
            self.aux_target[idx].copy_(aux_t[i])
            self.aux_weight[idx].copy_(aux_w[i])
            self.ptr = (self.ptr + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1

    def sample(self, batch_size):
        if self.size < 1:
            raise ValueError('Cannot sample from empty ReplayBuffer')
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
            'aux_target': self.aux_target[idx],
            'aux_weight': self.aux_weight[idx],
        }

    def state_dict(self):
        return {
            'capacity': self.capacity,
            'ptr': self.ptr,
            'size': self.size,
            'x': self.x[:self.size].clone(),
            'g': self.g[:self.size].clone(),
            'actions': self.actions[:self.size].clone(),
            'reward': self.reward[:self.size].clone(),
            'next_x': self.next_x[:self.size].clone(),
            'next_g': self.next_g[:self.size].clone(),
            'done': self.done[:self.size].clone(),
            'aux_target': self.aux_target[:self.size].clone(),
            'aux_weight': self.aux_weight[:self.size].clone(),
        }

    def load_state_dict(self, sd):
        if int(sd['capacity']) != self.capacity:
            raise ValueError('ReplayBuffer capacity mismatch')
        sz = int(sd['size'])
        if not 0 <= sz <= self.capacity:
            raise ValueError('Invalid ReplayBuffer size')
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
            self.aux_target[:sz].copy_(sd['aux_target'])
            self.aux_weight[:sz].copy_(sd['aux_weight'])


class FactorizedQNet(nn.Module):
    """Dueling additive factorized Q-network over the 7 D8 Per-GOP action heads."""

    def __init__(self, head_specs):
        super().__init__()
        sc, gc = state_shape(D8_SAC_STATE)
        self.head_specs = tuple((name, tuple(bins)) for name, bins, _, _ in head_specs)
        self.spatial = nn.Sequential(
            nn.Conv2d(sc, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.Tanh(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.Tanh(),
        )
        self.global_net = nn.Sequential(
            nn.Linear(gc, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        ctx = 32 * 2 + 64 + sc * 2 + gc
        self.trunk = nn.Sequential(nn.Linear(ctx, 96), nn.Tanh())
        self.v_head = nn.Linear(96, 1)
        nn.init.orthogonal_(self.v_head.weight, gain=0.05)
        nn.init.zeros_(self.v_head.bias)
        for name, bins in self.head_specs:
            ah = nn.Linear(96, len(bins))
            nn.init.orthogonal_(ah.weight, gain=0.05)
            nn.init.zeros_(ah.bias)
            setattr(self, f'adv_{name}_head', ah)
            ask = nn.Linear(7, len(bins), bias=False)
            nn.init.zeros_(ask.weight)
            setattr(self, f'adv_skip_{name}', ask)

    def forward(self, x, g):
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
        h = self.trunk(ctx)
        s_ctrl = ActorCritic.d8_skip_features(g)
        v_res = self.v_head(h).squeeze(-1)
        v_budget = (BUDGET_VALUE_SCALE * 10.0 * g[:, 14] * g[:, 18].clamp_min(0.0)).detach()
        adv = {}
        for name, _ in self.head_specs:
            raw_a = getattr(self, f'adv_skip_{name}')(s_ctrl) + D8_MLP_RESIDUAL_SCALE * torch.tanh(getattr(self, f'adv_{name}_head')(h))
            adv[name] = raw_a - raw_a.mean(dim=-1, keepdim=True)
        return v_res, v_budget, adv

    def q_param_groups(self):
        skip_mods = [getattr(self, f'adv_skip_{name}') for name, _ in self.head_specs]
        mlp_mods = [self.spatial, self.global_net, self.trunk, self.v_head] + [
            getattr(self, f'adv_{name}_head') for name, _ in self.head_specs
        ]
        return [p for m in skip_mods for p in m.parameters()], [p for m in mlp_mods for p in m.parameters()]

    def q_of_actions(self, v_res, v_budget, adv, actions):
        total_adv = v_res.new_zeros(len(v_res))
        for idx, (name, _) in enumerate(self.head_specs):
            a_idx = actions[:, idx].unsqueeze(1)
            total_adv = total_adv + adv[name].gather(1, a_idx).squeeze(1)
        return v_res + v_budget + total_adv


class FactorizedDiscreteSAC:
    """Off-policy Factorized Discrete SAC learner matching PPO D8 interfaces."""

    def __init__(self, model, config=None):
        if not is_d8_sac(model.state_version):
            raise ValueError(f'FactorizedDiscreteSAC requires {D8_SAC_STATE}, got {model.state_version}')
        config = resolve_ppo_config(model.state_version, config)
        self.model, self.config = model, config
        self.gamma = float(config.gamma)
        self.isolated = True
        self.kl_coef = 0.0 if is_d8_cs(model.state_version) else float(D8_SAC_KL_COEF)

        ap, cp = model.actor_parameters(), model.critic_parameters()
        if set(map(id, ap)) & set(map(id, cp)) or set(map(id, ap + cp)) != set(map(id, model.parameters())):
            raise ValueError('Actor/critic parameter partition is not disjoint and exhaustive')
        skip_p, mlp_p = model.d8_actor_param_groups()
        if set(map(id, skip_p)) & set(map(id, mlp_p)) or set(map(id, skip_p + mlp_p)) != set(map(id, ap)):
            raise ValueError('D8 actor skip/MLP parameter partition is not disjoint and exhaustive')

        self.optimizer = torch.optim.AdamW(
            [
                {'params': skip_p, 'name': 'actor_skip', 'lr': config.learning_rate * D8_SAC_SKIP_LR_MULT, 'weight_decay': 0.0},
                {'params': mlp_p, 'name': 'actor_mlp', 'lr': config.learning_rate * D8_MLP_LR_MULT, 'weight_decay': D8_MLP_WEIGHT_DECAY},
                {'params': cp, 'name': 'critic', 'lr': config.learning_rate, 'weight_decay': 0.0},
            ],
            lr=config.learning_rate,
        )
        self.q1 = FactorizedQNet(model._d8_head_specs)
        self.q2 = FactorizedQNet(model._d8_head_specs)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)
        for tnet in (self.q1_target, self.q2_target):
            tnet.eval()
            for p in tnet.parameters():
                p.requires_grad_(False)
        q1_sk, q1_mlp = self.q1.q_param_groups()
        q2_sk, q2_mlp = self.q2.q_param_groups()
        self.q_optimizer = torch.optim.AdamW(
            [
                {'params': q1_sk + q2_sk, 'name': 'q_skip', 'lr': D8_SAC_Q_LR * 2.0, 'weight_decay': 1e-3},
                {'params': q1_mlp + q2_mlp, 'name': 'q_mlp', 'lr': D8_SAC_Q_LR, 'weight_decay': 1e-2},
            ],
            lr=D8_SAC_Q_LR,
        )
        self.log_alpha = torch.tensor(math.log(D8_SAC_ALPHA_INIT), dtype=torch.float32, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=D8_SAC_ALPHA_LR)
        self.init_probs = {
            name: getattr(model, f'd8_skip_{name}').weight[:, 0].detach().softmax(0).clone()
            for name, _, _, _ in model._d8_head_specs
        }
        self.buffer = ReplayBuffer(D8_SAC_BUFFER_CAPACITY)
        self.update_count = 0

    def extra_state_dict(self):
        return {
            'q1': self.q1.state_dict(),
            'q2': self.q2.state_dict(),
            'q1_target': self.q1_target.state_dict(),
            'q2_target': self.q2_target.state_dict(),
            'q_optimizer': self.q_optimizer.state_dict(),
            'log_alpha': self.log_alpha.detach().clone(),
            'alpha_optimizer': self.alpha_optimizer.state_dict(),
            'init_probs': {k: v.detach().clone() for k, v in self.init_probs.items()},
            'buffer': self.buffer.state_dict(),
            'update_count': int(self.update_count),
        }

    def load_extra_state_dict(self, sd):
        self.q1.load_state_dict(sd['q1'])
        self.q2.load_state_dict(sd['q2'])
        self.q1_target.load_state_dict(sd['q1_target'])
        self.q2_target.load_state_dict(sd['q2_target'])
        self.q_optimizer.load_state_dict(sd['q_optimizer'])
        with torch.no_grad():
            self.log_alpha.copy_(sd['log_alpha'])
        self.alpha_optimizer.load_state_dict(sd['alpha_optimizer'])
        self.init_probs = {k: v.detach().clone() for k, v in sd['init_probs'].items()}
        self.buffer.load_state_dict(sd['buffer'])
        self.update_count = int(sd['update_count'])

    def _soft_update_targets(self):
        tau = D8_SAC_TAU
        with torch.no_grad():
            for tgt, src in ((self.q1_target, self.q1), (self.q2_target, self.q2)):
                for pt, ps in zip(tgt.parameters(), src.parameters()):
                    pt.data.mul_(1.0 - tau).add_(ps.data, alpha=tau)

    def _soft_v_target(self, nx, ng, ndone):
        alpha = float(self.log_alpha.detach().exp().clamp(D8_SAC_ALPHA_MIN, D8_SAC_ALPHA_MAX))
        with torch.no_grad():
            out_n = self.model.evaluate(nx, ng)
            v1, vb1, adv1 = self.q1_target(nx, ng)
            v2, vb2, adv2 = self.q2_target(nx, ng)
            v1_soft = v1 + vb1
            v2_soft = v2 + vb2
            for name, _, _, _ in self.model._d8_head_specs:
                lg = out_n[f'{name}_logits']
                log_p = lg.log_softmax(dim=-1)
                p = log_p.exp()
                v1_soft = v1_soft + (p * (adv1[name] - alpha * log_p)).sum(dim=-1)
                v2_soft = v2_soft + (p * (adv2[name] - alpha * log_p)).sum(dim=-1)
            v_next = torch.minimum(v1_soft, v2_soft)
            return torch.where(ndone, torch.zeros_like(v_next), v_next)

    def update(self, batch, diagnostics_path=None):
        c = self.config
        m = self.model
        done_flags = np.asarray(batch['done'])
        if done_flags.ndim != 1 or done_flags.size < 2 or done_flags.dtype.kind not in 'biu' or not np.isin(done_flags, [0, 1]).all() or not done_flags[-1]:
            raise ValueError('SAC update requires complete finite clips')
        n = len(done_flags)
        for key in ('x', 'g', 'actions', 'log_prob', 'value', 'reward', 'aux_target', 'aux_weight'):
            arr = np.asarray(batch[key])
            if len(arr) != n or not np.isfinite(arr).all():
                raise ValueError('Nonfinite or mismatched SAC rollout: ' + key)
        for key in ('log_prob', 'value', 'reward'):
            if np.asarray(batch[key]).shape != (n,):
                raise ValueError('SAC vector shape mismatch: ' + key)
        ny, nx_dim, _ = grid_dims(m.state_version)
        if np.asarray(batch['aux_target']).shape != (n, ny, nx_dim) or np.asarray(batch['aux_weight']).shape != (n, ny, nx_dim) or (np.asarray(batch['aux_target']) < 0).any() or (np.asarray(batch['aux_target']) > 1).any() or (np.asarray(batch['aux_weight']) < 0).any():
            raise ValueError('Invalid auxiliary target or weight')
        if np.asarray(batch['actions']).dtype.kind not in 'iu':
            raise ValueError('SAC requires categorical integer indices')

        x = torch.as_tensor(batch['x'], dtype=torch.float32)
        g = torch.as_tensor(batch['g'], dtype=torch.float32)
        a = torch.as_tensor(batch['actions'], dtype=torch.long)
        old_log = torch.as_tensor(batch['log_prob'], dtype=torch.float32)

        adv, ret = gae(batch['reward'], batch['value'], batch['done'], c.gamma, c.gae_lambda)
        raw_advantage = adv.copy()
        raw_returns = ret.copy()
        old_values = np.asarray(batch['value'], dtype=np.float32)
        rewards = np.asarray(batch['reward'], dtype=np.float32)
        done = np.asarray(batch['done'], dtype=bool)
        next_values = np.concatenate((old_values[1:], np.zeros(1, dtype=np.float32)))
        td_error = rewards + c.gamma * next_values * (~done) - old_values
        variance = float(np.var(ret))
        learning = {
            'ppo_config': asdict(c),
            'advantage_raw_mean': float(np.mean(adv)),
            'advantage_raw_std': float(np.std(adv)),
            'return_mean': float(np.mean(ret)),
            'return_std': float(np.std(ret)),
            'td_error_mean': float(np.mean(td_error)),
            'td_error_std': float(np.std(td_error)),
            'critic_explained_variance': (float(1.0 - np.var(ret - old_values) / variance) if variance > 1e-12 else None),
            'terminal_total_reward_nonzero': int(np.count_nonzero(rewards[done])),
        }

        with torch.no_grad():
            replay = m.evaluate(x, g, a)
            replay_error = float((replay['log_prob'] - old_log).abs().max())
            value_error = float((replay['value'] - torch.as_tensor(batch['value'])).abs().max())
            learning['head_behavior_before_update'] = d5_head_diagnostics(replay)
            head_keys = ('roi_lo_logits', 'bg_lo_logits', 'bg_hi_logits', 'proi_lo_logits', 'pbg_hi_logits', 'filt_lo_logits', 'filt_hi_logits')
            factor_probabilities = np.concatenate([replay[k].softmax(-1).cpu().numpy() for k in head_keys], axis=-1)
            factor_actions = replay['factor_actions'].cpu().numpy()
            factor_active = np.ones((len(x), len(head_keys)), dtype=bool)
            value_offset = replay['value_budget_offset'].cpu().numpy()
            value_residual = replay['value_residual'].cpu().numpy()

        mc_advantage, _ = gae(rewards, old_values, done, c.gamma, 1.0)
        short_advantage, _ = gae(rewards, old_values, done, c.gamma, 0.95)
        learning['credit_assignment'] = {
            'selected': 'sac_offpolicy_replay',
            'gamma': c.gamma,
            'lambda': c.gae_lambda,
            'complete_clips': int(done.sum()),
            'lambda095_advantage_std': float(short_advantage.std()),
            'full_return_advantage_std': float(mc_advantage.std()),
            'lambda095_full_return_sign_disagreement': float(np.mean(np.sign(short_advantage) != np.sign(mc_advantage))),
            'interpretation': 'SAC off-policy buffer diagnostics matching PPO schema.',
        }
        residual_returns = raw_returns - value_offset
        residual_variance = float(np.var(residual_returns))
        learning['value_decomposition'] = {
            'convention': 'V_shaped=V_residual+scale*price*positive_pre_action_pressure',
            'budget_offset_mean': float(value_offset.mean()),
            'budget_offset_max': float(value_offset.max()),
            'residual_return_std': float(residual_returns.std()),
            'residual_explained_variance': float(1.0 - np.var(residual_returns - value_residual) / residual_variance) if residual_variance > 1e-12 else None,
            'gae_mc_sign_disagreement': float(np.mean(np.sign(raw_advantage) != np.sign(mc_advantage))),
            'interpretation': 'Value decomposition vs observed clip returns.',
        }
        if not np.isfinite([replay_error, value_error]).all() or replay_error > 2e-5 or value_error > 2e-5:
            raise ValueError('Collector policy/value differs from optimizer before update')

        self.buffer.add_rollout(batch)
        self.update_count += 1

        actor_head_params = (
            [getattr(m, f'd8_{name}_head').weight for name, _, _, _ in m._d8_head_specs]
            + [getattr(m, f'd8_skip_{name}').weight for name, _, _, _ in m._d8_head_specs]
        )
        before_actor = [p.detach().clone() for p in actor_head_params]
        before_critic = m.critic[-1].weight.detach().clone()
        groups = diagnostic_groups(m)
        group_before = {k: [p.detach().clone() for p in ps] for k, ps in groups.items()}
        group_metrics = {k: [] for k in groups}
        policy_params = m.actor_parameters()
        critic_params = m.critic_parameters()

        n_critic = D8_SAC_INIT_CRITIC_STEPS if self.update_count == 1 else D8_SAC_CRITIC_STEPS
        n_actor = D8_SAC_INIT_ACTOR_STEPS if len(self.buffer) < 128 else D8_SAC_ACTOR_STEPS
        batch_sz = min(c.minibatch, len(self.buffer))

        q_losses, v_losses, aux_losses, critic_grad_norms = [], [], [], []
        for _ in range(n_critic):
            sb = self.buffer.sample(batch_sz)
            bx, bg, ba, br = sb['x'], sb['g'], sb['actions'], sb['reward']
            bnx, bng, bdone = sb['next_x'], sb['next_g'], sb['done']

            soft_next = self._soft_v_target(bnx, bng, bdone)
            target_q = (br + self.gamma * soft_next).detach()

            v1, vb1, adv1 = self.q1(bx, bg)
            v2, vb2, adv2 = self.q2(bx, bg)
            q1_pred = self.q1.q_of_actions(v1, vb1, adv1, ba)
            q2_pred = self.q2.q_of_actions(v2, vb2, adv2, ba)
            q_loss = (
                torch.nn.functional.smooth_l1_loss(q1_pred, target_q, beta=2.0)
                + torch.nn.functional.smooth_l1_loss(q2_pred, target_q, beta=2.0)
            )
            if not torch.isfinite(q_loss):
                raise ValueError('Nonfinite SAC Q loss')
            self.q_optimizer.zero_grad(set_to_none=True)
            q_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), c.max_grad, error_if_nonfinite=True)
            self.q_optimizer.step()
            self._soft_update_targets()
            q_losses.append(float(q_loss.detach()))

            # Keep ActorCritic.critic + auxiliary aligned with Bellman target for logging/value replay
            out_v = m.evaluate(bx, bg, ba)
            v_loss = 0.5 * (out_v['value'] - target_q).square().mean()
            per = nn_bce(out_v['aux_logits'], sb['aux_target'])
            aux_loss = (per * sb['aux_weight']).sum() / sb['aux_weight'].sum().clamp_min(1.0)
            critic_total = c.value_coef * v_loss + c.auxiliary_coef * aux_loss
            self.optimizer.zero_grad(set_to_none=True)
            critic_total.backward()
            cg = float(torch.nn.utils.clip_grad_norm_(critic_params, c.max_grad, error_if_nonfinite=True))
            self.optimizer.step()
            v_losses.append(float(v_loss.detach()))
            aux_losses.append(float(aux_loss.detach()))
            critic_grad_norms.append(cg)

        actor_losses, entropies, kl_inits, q_means, actor_grad_norms, head_grad_norms = [], [], [], [], [], []
        for _ in range(n_actor):
            sb = self.buffer.sample(batch_sz)
            bx, bg = sb['x'], sb['g']
            with torch.no_grad():
                v1, vb1, adv1 = self.q1(bx, bg)
                v2, vb2, adv2 = self.q2(bx, bg)
                adv_min = {}
                for name, _, _, _ in m._d8_head_specs:
                    am = torch.minimum(adv1[name], adv2[name]).detach()
                    am = (am - am.mean(dim=-1, keepdim=True)).clamp(-D8_SAC_ADV_CLIP, D8_SAC_ADV_CLIP)
                    adv_min[name] = am
                q_est = torch.minimum(v1 + vb1, v2 + vb2)

            alpha = self.log_alpha.detach().exp().clamp(D8_SAC_ALPHA_MIN, D8_SAC_ALPHA_MAX)
            out_a = m.evaluate(bx, bg)

            q_obj = bx.new_zeros(())
            ent_term = bx.new_zeros(())
            kl_init_sum = bx.new_zeros(())
            ent_sum = bx.new_zeros(())
            for name, _, _, _ in m._d8_head_specs:
                lg = out_a[f'{name}_logits']
                log_p = lg.log_softmax(dim=-1)
                p = log_p.exp()
                q_obj = q_obj - (p * adv_min[name]).sum(dim=-1).mean()
                ent_h = -(p * log_p).sum(dim=-1).mean()
                ent_sum = ent_sum + ent_h
                ent_term = ent_term - alpha * ent_h
                pi_0 = self.init_probs[name].to(bx.device).clamp_min(1e-8)
                kl_h = (p * (log_p - pi_0.log().unsqueeze(0))).sum(dim=-1).mean()
                kl_init_sum = kl_init_sum + kl_h

            q_kl_loss = q_obj + self.kl_coef * kl_init_sum
            actor_loss = q_kl_loss + ent_term
            if not torch.isfinite(actor_loss):
                raise ValueError('Nonfinite SAC actor loss')

            policy_grads = torch.autograd.grad(q_kl_loss, policy_params, retain_graph=True, allow_unused=True)
            pg = dict(zip(map(id, policy_params), policy_grads))
            head_gn = norm_of(pg.get(id(p)) for p in actor_head_params)
            entropy_grads = torch.autograd.grad(ent_term, policy_params, retain_graph=True, allow_unused=True)
            eg = dict(zip(map(id, policy_params), entropy_grads))

            self.optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            for name, ps in groups.items():
                group_metrics[name].append((
                    norm_of(pg.get(id(p)) for p in ps),
                    norm_of(eg.get(id(p)) for p in ps),
                    norm_of(p.grad for p in ps),
                ))
            ag = float(torch.nn.utils.clip_grad_norm_(policy_params, c.max_grad, error_if_nonfinite=True))
            self.optimizer.step()

            # Temperature update toward target mean normalized entropy
            with torch.no_grad():
                mean_norm_ent = out_a['entropy_mean'].mean()
            alpha_loss = -(self.log_alpha * (D8_SAC_TARGET_ENTROPY - mean_norm_ent))
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            with torch.no_grad():
                self.log_alpha.clamp_(math.log(D8_SAC_ALPHA_MIN), math.log(D8_SAC_ALPHA_MAX))

            actor_losses.append(float(actor_loss.detach()))
            entropies.append(float(mean_norm_ent))
            kl_inits.append(float(kl_init_sum.detach()))
            q_means.append(float(q_est.mean().detach()))
            actor_grad_norms.append(ag)
            head_grad_norms.append(head_gn)

        if any(not torch.isfinite(p).all() for p in m.parameters()):
            raise ValueError('Nonfinite SAC optimizer result')

        with torch.no_grad():
            post = m.evaluate(x, g, a)
            log_ratio = post['log_prob'] - old_log
            kl_step = float(((log_ratio.exp() - 1.0) - log_ratio).mean())

        ag_mean = float(np.mean(actor_grad_norms))
        cg_mean = float(np.mean(critic_grad_norms))
        stats = {
            'policy_loss': float(np.mean(actor_losses)),
            'actor_loss': float(np.mean(actor_losses)),
            'q_loss': float(np.mean(q_losses)),
            'q_mean': float(np.mean(q_means)),
            'value_loss': float(np.mean(v_losses)),
            'aux_loss': float(np.mean(aux_losses)),
            'entropy_mean': float(np.mean(entropies)),
            'alpha': float(self.log_alpha.detach().exp()),
            'kl_to_init': float(np.mean(kl_inits)),
            'approx_kl_joint': kl_step,
            'clip_fraction': 0.0,
            'grad_norm': (ag_mean ** 2 + cg_mean ** 2) ** 0.5,
            'policy_head_gradient_norm': float(np.mean(head_grad_norms)),
            'actor_preclip_grad_norm': ag_mean,
            'critic_preclip_grad_norm': cg_mean,
            'independent_gradient_clipping': True,
            'buffer_size': int(len(self.buffer)),
            'critic_steps': int(n_critic),
            'actor_steps': int(n_actor),
            'optimizer_steps': int(n_critic + n_actor),
            'early_stop': False,
            'replay_logprob_error': replay_error,
            'replay_value_error': value_error,
            'actor_head_change': max(float((p - old).abs().max().detach()) for p, old in zip(actor_head_params, before_actor)),
            'critic_head_change': float((m.critic[-1].weight - before_critic).abs().max().detach()),
            'module_diagnostics': {
                name: {
                    'policy_loss_grad_norm_mean': float(np.mean([r[0] for r in group_metrics[name]])) if group_metrics[name] else 0.0,
                    'weighted_entropy_grad_norm_mean': float(np.mean([r[1] for r in group_metrics[name]])) if group_metrics[name] else 0.0,
                    'total_preclip_grad_norm_mean': float(np.mean([r[2] for r in group_metrics[name]])) if group_metrics[name] else 0.0,
                    'parameter_max_change': max(float((p.detach() - old).abs().max()) for p, old in zip(ps, group_before[name])),
                }
                for name, ps in groups.items()
            },
            'learning_diagnostics': learning,
        }

        if diagnostics_path is not None:
            path = Path(diagnostics_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                advantage_raw=raw_advantage,
                returns=raw_returns,
                td_error=td_error,
                reward=rewards,
                done=done,
                old_value=old_values,
                advantage_normalized=(raw_advantage - raw_advantage.mean()) / (raw_advantage.std() + 1e-8),
                factor_probabilities=factor_probabilities,
                factor_actions=factor_actions,
                factor_active=factor_active,
                value_budget_offset=value_offset,
                value_residual=value_residual,
                returns_residual=residual_returns,
                advantage_monte_carlo=mc_advantage,
                advantage_gae095=short_advantage,
            )
            stats['learning_diagnostics']['transition_signals_file'] = path.name
        return stats


def make_learner(model, config=None):
    """Instantiate FactorizedDiscreteSAC for D8_SAC_STATE, otherwise PPO."""
    if is_d8_sac(model.state_version):
        return FactorizedDiscreteSAC(model, config)
    return PPO(model, config)

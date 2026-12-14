"""Unit tests, physics verification, latency benchmark, and 20-update noisy stress test for D8 World Model + Exact Joint MPC."""
from dataclasses import asdict
from pathlib import Path
import time, tempfile, unittest
import numpy as np
import torch

from vvcrl.config import (
    D51_REWARD, D8_BG_HI_BINS, D8_BG_LO_BINS, D8_FILT_BINS,
    D8_PBG_HI_BINS, D8_PPO_LR, D8_PROI_LO_BINS, D8_ROI_LO_BINS,
    D8_STATE, D8_WM_BUFFER_CAPACITY, D8_WM_ENSEMBLE_SIZE, D8_WM_LR,
    D8_WM_SKIP_LR_MULT, D8_WM_STATE, D8_WM_TRAIN_STEPS,
    Profile, QG_NX, QG_NY, RATES, RewardConfig,
    is_d8, is_d8_wm, is_pergop, resolve_ppo_config, resolve_reward_config,
    transitions_per_episode,
)
from vvcrl.model import ActorCritic, model_hash
from vvcrl.ppo import residual_mechanics_ok
from vvcrl.reward import ProgressiveBudget, RatePrices, reward as compute_reward
from vvcrl.train import load_checkpoint, save_checkpoint
from vvcrl.world_model import (
    WMReplayBuffer,
    WorldModelLearner,
    extract_physics_targets,
    make_learner,
)


def _synthetic_d8_env_step(rng, gop_idx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm, actions, clip_u_bias, clip_r_bias):
    """Contextual noisy VVC-like 8-GOP environment simulator matching state.py & reward.py equations."""
    d_roi_lo = D8_ROI_LO_BINS[int(actions[0])]
    d_bg_lo = D8_BG_LO_BINS[int(actions[1])]
    d_bg_hi = D8_BG_HI_BINS[int(actions[2])]
    p_roi_lo = D8_PROI_LO_BINS[int(actions[3])]
    p_bg_hi = D8_PBG_HI_BINS[int(actions[4])]
    f_lo = D8_FILT_BINS[int(actions[5])]
    f_hi = D8_FILT_BINS[int(actions[6])]

    # True physical bitrate effects (% of clip budget; nominal 12.5% per GOP):
    du_true = (
        12.5
        + clip_u_bias
        - 1.2 * float(log_rate)
        - 0.25 * float(d_roi_lo + 3) * (0.2 + p_imp_mean)
        - 0.45 * float(d_bg_lo - 5)
        - 0.70 * float(d_bg_hi - 6)
        - 0.90 * (0.5 if p_bg_hi == 2 else 0.0)
        + 0.40 * (0.5 if p_roi_lo == 1 else 0.0)
        - 0.35 * float(f_hi == 1)
        - 0.65 * float(f_hi == 2)
        - 0.30 * float(f_lo > 0)
        + float(rng.normal(0.0, 1.1))
    )
    du_true = float(np.clip(du_true, 4.0, 26.0))

    # Optimal contextual policy differs meaningfully from F12 (e.g., protects ROI more on crowded/low-rate scenes, uses filt_hi=2 or bg_hi=5 when headroom permits):
    pressure = (u_pct / 100.0) - 1.02 * (gop_idx / 8.0)
    want_strong_roi = (p_imp_frac > 0.35) or (log_rate < -0.1)
    best_roi_lo = -4 if want_strong_roi else -2
    r_task = (
        clip_r_bias
        + 0.35
        - 0.20 * abs(float(d_roi_lo - best_roi_lo))
        + 0.14 * float(p_roi_lo == 1)
        - 0.08 * float(p_bg_hi == 2) * (0.4 + p_imp_mean)
        + 0.12 * float(f_lo == 0)
        + 0.16 * float(f_hi == 1)
        - 0.18 * float(f_hi == 2)
        + 0.06 * float(d_bg_hi == 5)
        - 0.14 * float(pressure > 0.05) * max(0.0, float(5 - d_bg_hi))
    )
    r_save = -0.08 * (du_true - 12.5)
    noisy_r_res = float(r_task + r_save + rng.normal(0.0, 0.38))

    # Exact progressive cap penalty over the GOP step
    prev_excess = max(0.0, (u_pct / 100.0) - 1.02 * (gop_idx / 8.0))
    next_u_pct = u_pct + du_true
    next_excess = max(0.0, (next_u_pct / 100.0) - 1.02 * ((gop_idx + 1) / 8.0))
    cap_pen = -100.0 * 1.0 * (next_excess - prev_excess)
    total_rew = float(noisy_r_res + cap_pen)
    return next_u_pct, total_rew, r_task + r_save + cap_pen


def _make_d8_state_tensor(rng, gop_idx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm):
    x = np.zeros((9, QG_NY, QG_NX), np.float32)
    # Construct p_imp field whose mean and >0.3 fraction approximate inputs cleanly
    p_map = np.clip(rng.normal(p_imp_mean, 0.08, (QG_NY, QG_NX)), 0.01, 0.99).astype(np.float32)
    n_hi = int(round(p_imp_frac * QG_NY * QG_NX))
    flat = p_map.ravel()
    flat[:] = 0.12
    if n_hi > 0:
        flat[:n_hi] = np.clip(max(0.45, p_imp_mean + 0.25), 0.35, 0.95)
    p_map = flat.reshape(QG_NY, QG_NX)
    rng.shuffle(p_map.ravel())
    x[0] = p_map
    x[6] = 1.0

    g = np.zeros(23, np.float32)
    k = gop_idx * 32
    frames = 256
    used_frac = u_pct / 100.0
    cap = 1.02 * (k / frames)
    next_cap = 1.02 * ((k + 1) / frames)
    g[0] = log_rate
    g[1] = k / frames
    g[2] = k / (frames - 1)
    g[3] = used_frac
    g[4] = np.clip(((1.0 - used_frac) * frames / max(frames - k, 1)), -4.0, 4.0) / 4.0
    g[5] = sqp_norm
    g[7] = 1.0
    g[8] = 1.0
    g[14] = 0.1  # price = 1.0
    g[18] = used_frac - cap
    g[19] = np.clip((next_cap - used_frac) * frames, -4.0, 4.0) / 4.0
    g[20] = float(p_map.mean())
    g[21] = float(p_map.max())
    g[22] = float((p_map > 0.3).mean())
    return x, g


class TestD8WorldModelMPC(unittest.TestCase):
    def test_wm_config_and_update0_exact_f12_parity(self):
        self.assertTrue(is_d8(D8_WM_STATE))
        self.assertTrue(is_d8_wm(D8_WM_STATE))
        self.assertTrue(is_pergop(D8_WM_STATE))
        self.assertFalse(is_d8_wm(D8_STATE))
        self.assertEqual(transitions_per_episode(D8_WM_STATE, Profile(frames=256)), 8)

        cfg_wm = resolve_ppo_config(D8_WM_STATE)
        self.assertAlmostEqual(cfg_wm.learning_rate, D8_WM_LR)
        self.assertEqual(cfg_wm.epochs, D8_WM_TRAIN_STEPS)
        self.assertEqual(resolve_reward_config(D8_WM_STATE).version, D51_REWARD)
        # Ensure D8 PPO defaults untouched
        self.assertAlmostEqual(resolve_ppo_config(D8_STATE).learning_rate, D8_PPO_LR)

        torch.manual_seed(20261120)
        ppo_m = ActorCritic(D8_STATE)
        wm_m = ActorCritic(D8_WM_STATE)
        self.assertEqual(float(wm_m.wm_confidence.item()), 0.0)
        self.assertEqual(len(wm_m.wm_ensemble), D8_WM_ENSEMBLE_SIZE)

        rng = np.random.default_rng(7)
        xs = torch.from_numpy(rng.uniform(0.0, 1.0, (12, 9, QG_NY, QG_NX)).astype(np.float32))
        xs[:, 6] = 1.0
        gs = torch.from_numpy(rng.uniform(-0.2, 0.2, (12, 23)).astype(np.float32))
        gs[:, 1] = torch.from_numpy((np.arange(12, dtype=np.float32) % 8) / 8.0)
        gs[:, 3] = 0.4
        gs[:, 14] = 0.1
        gs[:, 18] = torch.from_numpy(np.linspace(-0.08, 0.08, 12, dtype=np.float32))

        with torch.no_grad():
            o_wm = wm_m.evaluate(xs, gs, deterministic=True)
            o_ppo_0 = ppo_m.evaluate(xs[0:1], gs[0:1], deterministic=True)

        expected_f12 = np.array([
            D8_ROI_LO_BINS.index(-3),
            D8_BG_LO_BINS.index(5),
            D8_BG_HI_BINS.index(6),
            D8_PROI_LO_BINS.index(1),
            D8_PBG_HI_BINS.index(2),
            D8_FILT_BINS.index(0),
            D8_FILT_BINS.index(1),
        ], dtype=np.int64)
        for row in o_wm['actions'].numpy():
            np.testing.assert_array_equal(row, expected_f12)

        # Verify Update-0 marginal probabilities match exact F12 priors to < 1e-5
        for name, bins, ws_val, ws_prob in wm_m._d8_head_specs:
            p_wm = o_wm[f'{name}_logits'].softmax(-1)[0].numpy()
            k = len(bins)
            expected_p = np.full(k, (1.0 - ws_prob) / (k - 1), dtype=np.float32)
            expected_p[bins.index(ws_val)] = ws_prob
            np.testing.assert_allclose(p_wm, expected_p, atol=1e-5)

        np.testing.assert_allclose(o_wm['value_budget_offset'][0].item(), o_ppo_0['value_budget_offset'][0].item(), atol=1e-6)

        # Single-step act + replay parity
        act_out = wm_m.act(xs[0].numpy(), gs[0].numpy(), deterministic=False)
        with torch.no_grad():
            rep = wm_m.evaluate(xs[0:1], gs[0:1], actions=torch.as_tensor(act_out['actions'], dtype=torch.long).unsqueeze(0))
        self.assertLess(abs(float(rep['log_prob'].item()) - float(act_out['log_prob'])), 1e-5)

    def test_physics_target_extraction_exact(self):
        cfg = RewardConfig(D51_REWARD, rate_tolerance=0.02, rate_save_coef=0.08).validate()
        frames = 256
        budget = 120 * 1000.0 * frames / 30.0
        price = 1.25
        rng = np.random.default_rng(42)
        frame_bits = rng.integers(int(budget / frames * 0.6), int(budget / frames * 1.6), size=frames)
        anchor_bits = rng.integers(int(budget / frames * 0.7), int(budget / frames * 1.4), size=frames)
        # Artificially raise bits in GOP 2 and GOP 5 to force crossing the 1.02 online cap
        frame_bits[64:96] = int(budget / frames * 1.55)
        frame_bits[160:192] = int(budget / frames * 1.45)

        pb = ProgressiveBudget(frames, budget, cfg, anchor=None)
        used = 0
        g_list = []
        r_list = []
        true_u_pct = []
        true_r_res = []
        done_list = []

        for gidx in range(8):
            k0 = gidx * 32
            cap0 = 1.02 * budget * k0 / frames
            g = np.zeros(23, np.float32)
            g[1] = k0 / frames
            g[3] = used / budget
            g[14] = price / 10.0
            g[18] = (used - cap0) / budget
            g_list.append(g)

            gop_bits = 0
            gop_rew = 0.0
            gop_non_cap_rew = 0.0
            for j in range(32):
                k = k0 + j
                fb = int(frame_bits[k])
                ab = int(anchor_bits[k])
                used += fb
                gop_bits += fb
                ctx = pb.step(k, fb, used)
                term = (k == frames - 1)
                score = 0.42 if j == 31 else 0.0
                ascore = 0.35 if j == 31 else 0.0
                gw = (1.0 / 8.0) if j == 31 else 0.0
                rw = compute_reward(
                    score, ascore, fb, ab, frames, budget, price,
                    scale=100.0, config=cfg, terminal=term,
                    total_bits=used, anchor_total_bits=int(anchor_bits.sum()) if term else None,
                    progress=ctx, gop_weight=gw,
                )
                gop_rew += float(rw['train'])
                gop_non_cap_rew += 100.0 * (float(rw['task_component']) - cfg.rate_save_coef * (fb - ab) / budget)
            r_list.append(gop_rew)
            true_u_pct.append(100.0 * gop_bits / budget)
            true_r_res.append(gop_non_cap_rew)
            done_list.append(gidx == 7)

        g_t = torch.tensor(np.stack(g_list), dtype=torch.float32)
        next_g_t = g_t.clone()
        next_g_t[:-1] = g_t[1:]
        r_t = torch.tensor(r_list, dtype=torch.float32)
        done_t = torch.tensor(done_list, dtype=torch.bool)

        valid, u_ext, r_res_ext, _ = extract_physics_targets(g_t, r_t, next_g_t, done_t)
        self.assertEqual(int(valid.sum()), 7)
        self.assertFalse(bool(valid[7]))
        np.testing.assert_allclose(u_ext[:7].numpy(), np.asarray(true_u_pct[:7], np.float32), atol=1e-4)
        np.testing.assert_allclose(r_res_ext[:7].numpy(), np.asarray(true_r_res[:7], np.float32), atol=1e-4)

    def test_mpc_budget_coupling_and_uncertainty_penalty(self):
        torch.manual_seed(9)
        m = ActorCritic(D8_WM_STATE)
        with torch.no_grad():
            m.wm_confidence.fill_(1.0)
            for mem in m.wm_ensemble:
                for p in mem.parameters():
                    p.zero_()
                mem.u_base.bias.fill_(12.0)

        # Part A: Tight budget vs ample budget flips action choice via analytical lookahead
        x = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
        x[:, 0] = 0.4
        x[:, 6] = 1.0
        g_tight = torch.zeros((1, 23), dtype=torch.float32)
        g_tight[:, 1] = 7.0 / 8.0   # final GOP (rem_gops = 0)
        g_tight[:, 3] = 0.90        # U_t = 90.0%, baseline U_end = 102.0% (= cap)
        g_tight[:, 14] = 0.1        # price = 1.0

        # Head 2 = bg_hi (bins: 4, 5, 6 -> indices 0, 1, 2)
        # bin 0: du=+4.0% (pushes U_end to 106%, excess=4 -> cap_pen=-4.0), dr=+0.8 (net = -3.2)
        # bin 2: du=-3.0% (keeps U_end at 99%, cap_pen=0), dr=-0.1 (net = -0.1 -> WINNER!)
        with torch.no_grad():
            for mem in m.wm_ensemble:
                mem.u_skip_bg_hi.weight[0, 0] = 5.0
                mem.u_skip_bg_hi.weight[1, 0] = 0.0
                mem.u_skip_bg_hi.weight[2, 0] = -2.0
                mem.r_skip_bg_hi.weight[0, 0] = 0.6
                mem.r_skip_bg_hi.weight[1, 0] = 0.0
                mem.r_skip_bg_hi.weight[2, 0] = -0.3

            out_tight = m.evaluate(x, g_tight, deterministic=True)
            chosen_bg_hi_tight = int(out_tight['actions'][0, 2].item())
            self.assertEqual(chosen_bg_hi_tight, 2)
            self.assertGreater(float(out_tight['wm_budget_coupling_flip_rate'].item()), 0.5)

            g_loose = g_tight.clone()
            g_loose[:, 3] = 0.50  # U_t = 50%, zero risk of cap overshoot -> picks bin 0 (+0.8 quality!)
            out_loose = m.evaluate(x, g_loose, deterministic=True)
            self.assertEqual(int(out_loose['actions'][0, 2].item()), 0)

        # Part B: MOPO epistemic uncertainty blocks a hallucinated "trap" bin
        with torch.no_grad():
            for k_idx, mem in enumerate(m.wm_ensemble):
                for p in mem.parameters():
                    p.zero_()
                mem.u_base.bias.fill_(10.0)
                # Safe bin 1 (roi_lo = -3): unanimous +0.2 across all 5 members (std = 0)
                mem.r_skip_roi_lo.weight[1, 0] = 0.25
                # Trap bin 4 (roi_lo = 0): member 0 hallucinates +4.0, members 1..4 say -0.5 (mean=+0.40, std=1.80 -> lcb=-0.95)
                mem.r_skip_roi_lo.weight[4, 0] = 3.5 if k_idx == 0 else -0.5

            g_safe = torch.zeros((1, 23), dtype=torch.float32)
            g_safe[:, 3] = 0.50
            g_safe[:, 14] = 0.1
            out_mopo = m.evaluate(x, g_safe, deterministic=True)
            self.assertEqual(int(out_mopo['actions'][0, 0].item()), 1)

        # Part C: Regression test for CRA I-frame spike at GOP 0 & GOP 1 (zero phantom overshoot)
        with torch.no_grad():
            for mem in m.wm_ensemble:
                for p in mem.parameters():
                    p.zero_()
                mem.u_skip_bg_hi.weight[0, 0] = 1.0
                mem.u_skip_bg_hi.weight[1, 0] = 0.0
                mem.u_skip_bg_hi.weight[2, 0] = -1.0
                mem.r_skip_bg_hi.weight[0, 0] = 0.6
                mem.r_skip_bg_hi.weight[1, 0] = 0.0
                mem.r_skip_bg_hi.weight[2, 0] = -0.3

            # Case C1: GOP 0 CRA I-frame predicts u0 = 18.0%, u_t = 0 -> u_rem = 11.6 -> U_end = 18 + 7*11.6 = 99.2 <= 102
            for mem in m.wm_ensemble:
                mem.u_base.bias.fill_(18.0)
            g_gop0 = torch.zeros((1, 23), dtype=torch.float32)
            g_gop0[:, 1] = 0.0
            g_gop0[:, 3] = 0.0
            g_gop0[:, 14] = 0.1
            out_gop0 = m.evaluate(x, g_gop0, deterministic=True)
            self.assertEqual(int(out_gop0['actions'][0, 2].item()), 0)
            self.assertAlmostEqual(float(out_gop0['wm_budget_coupling_flip_rate'].item()), 0.0, places=5)

            # Case C2: GOP 1 after 18% I-frame (U_1 = 18.0%, rem_gops = 6), u0 = 11.5% -> U_end = 18 + 11.5 + 6*11.55 = 98.8 <= 102
            for mem in m.wm_ensemble:
                mem.u_base.bias.fill_(11.5)
            g_gop1 = torch.zeros((1, 23), dtype=torch.float32)
            g_gop1[:, 1] = 1.0 / 8.0
            g_gop1[:, 3] = 0.18
            g_gop1[:, 14] = 0.1
            out_gop1 = m.evaluate(x, g_gop1, deterministic=True)
            self.assertEqual(int(out_gop1['actions'][0, 2].item()), 0)
            self.assertAlmostEqual(float(out_gop1['wm_budget_coupling_flip_rate'].item()), 0.0, places=5)

    def test_wm_checkpoint_roundtrip_and_preflight_contracts(self):
        torch.manual_seed(123)
        rng = np.random.default_rng(123)
        model = ActorCritic(D8_WM_STATE)
        cfg = resolve_ppo_config(D8_WM_STATE)
        learner = make_learner(model, cfg)
        self.assertIsInstance(learner, WorldModelLearner)
        self.assertEqual(set(pg['name'] for pg in learner.optimizer.param_groups), {'wm_skip', 'wm_mlp', 'critic'})
        pg_map = {pg['name']: pg for pg in learner.optimizer.param_groups}
        self.assertAlmostEqual(pg_map['wm_skip']['lr'], cfg.learning_rate * D8_WM_SKIP_LR_MULT)

        for n in (16, 64):
            x = np.zeros((n, 9, QG_NY, QG_NX), np.float32)
            x[:, 0] = rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32)
            x[:, 6] = 1.0
            g = rng.uniform(-0.2, 0.2, (n, 23)).astype(np.float32)
            g[:, 1] = np.arange(n, dtype=np.float32) % 8 / 8.0
            g[:, 3] = np.tile(np.linspace(0.0, 0.85, 8, dtype=np.float32), n // 8)
            g[:, 14] = 0.1
            g[:, 18] = rng.uniform(-0.08, 0.08, n).astype(np.float32)

            actions, logp, vals = [], [], []
            for i in range(n):
                o = model.act(x[i], g[i], deterministic=False)
                actions.append(o['actions']); logp.append(float(o['log_prob'])); vals.append(float(o['value']))
            done = np.zeros(n, dtype=bool)
            done[7::8] = True
            rewards = rng.normal(0.0, 0.8, n).astype(np.float32)
            batch = {
                'x': x, 'g': g, 'actions': np.asarray(actions, np.int64),
                'log_prob': np.asarray(logp, np.float32), 'value': np.asarray(vals, np.float32),
                'reward': rewards, 'done': done,
                'aux_target': rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
            }
            before = model_hash(model)
            stats = learner.update(batch)
            self.assertNotEqual(model_hash(model), before)
            self.assertLessEqual(stats['replay_logprob_error'], 2e-5)
            self.assertLessEqual(stats['replay_value_error'], 2e-5)
            self.assertGreater(stats['actor_head_change'], 0.0)
            self.assertGreater(stats['policy_head_gradient_norm'], 0.0)
            self.assertGreater(stats['critic_head_change'], 0.0)
            self.assertTrue(residual_mechanics_ok(model, stats))
            hb = stats['learning_diagnostics']['head_behavior_before_update']
            self.assertEqual(set(hb.keys()), {'roi_lo', 'bg_lo', 'bg_hi', 'proi_lo', 'pbg_hi', 'filt_lo', 'filt_hi'})

        self.assertEqual(len(learner.buffer), 80)
        self.assertAlmostEqual(float(model.wm_confidence.item()), 80.0 / 192.0, places=5)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'd8_wm.pt'
            prices = RatePrices()
            bind = {'source': 'test_d8_wm', 'state_version': D8_WM_STATE, 'ppo': asdict(learner.config)}
            save_checkpoint(ckpt, model, learner, prices, 2, 80, bind, None, 20261120)
            restored = ActorCritic(D8_WM_STATE)
            restored_learner = make_learner(restored, cfg)
            loaded = load_checkpoint(ckpt, restored, restored_learner, bind)
            self.assertEqual(loaded['episodes'], 80)
            self.assertEqual(model_hash(model), model_hash(restored))
            self.assertEqual(len(restored_learner.buffer), 80)
            self.assertEqual(restored_learner.update_count, 2)
            det_a = model.act(x[0], g[0], deterministic=True)
            det_b = restored.act(x[0], g[0], deterministic=True)
            np.testing.assert_array_equal(det_a['actions'], det_b['actions'])
            np.testing.assert_allclose(det_a['log_prob'], det_b['log_prob'], atol=1e-6)

    def test_wm_cpu_inference_latency(self):
        torch.set_num_threads(1)
        m = ActorCritic(D8_WM_STATE)
        m.eval()
        with torch.no_grad():
            m.wm_confidence.fill_(1.0)
        rng = np.random.default_rng(11)
        x0, g0 = _make_d8_state_tensor(rng, 0, 0.0, 0.3, 0.25, 0.0, 0.5)
        _ = m.act(x0, g0, deterministic=True)  # warmup

        n_gops = 32  # 4 full 256-frame clips (1,024 frames)
        t0 = time.perf_counter()
        for k in range(n_gops):
            xk, gk = _make_d8_state_tensor(rng, k % 8, (k % 8) * 12.5, 0.3, 0.25, 0.0, 0.5)
            _ = m.act(xk, gk, deterministic=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_gop = elapsed_ms / n_gops
        ms_per_frame = elapsed_ms / (n_gops * 32.0)
        print(f'\n[WM-MPC CPU Latency] {ms_per_gop:.2f} ms/GOP ({ms_per_frame:.3f} ms/frame)', flush=True)
        self.assertLess(ms_per_frame, 2.5)

    def test_wm_20_update_noisy_physics_stress_test(self):
        torch.manual_seed(20261120)
        rng = np.random.default_rng(20261120)
        model = ActorCritic(D8_WM_STATE)
        cfg = resolve_ppo_config(D8_WM_STATE)
        learner = make_learner(model, cfg)

        def eval_deterministic_mean_return(eval_clips=20):
            ev_rng = np.random.default_rng(999)
            rets = []
            for ci in range(eval_clips):
                rate = RATES[ci % len(RATES)]
                log_rate = float(np.log(rate / 120.0))
                p_imp_mean = float(ev_rng.uniform(0.15, 0.45))
                p_imp_frac = float(ev_rng.uniform(0.10, 0.65))
                clip_u_bias = float(ev_rng.normal(0.0, 1.0))
                clip_r_bias = float(ev_rng.normal(0.0, 0.25))
                sqp_norm = 0.50 - 0.12 * log_rate
                u_pct = 0.0
                clip_ret = 0.0
                for gidx in range(8):
                    xk, gk = _make_d8_state_tensor(ev_rng, gidx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm)
                    out = model.act(xk, gk, deterministic=True)
                    u_pct, _, det_rew = _synthetic_d8_env_step(
                        np.random.default_rng(ci * 100 + gidx), gidx, u_pct, p_imp_mean, p_imp_frac,
                        log_rate, sqp_norm, out['actions'], clip_u_bias, clip_r_bias,
                    )
                    clip_ret += det_rew
                rets.append(clip_ret)
            return float(np.mean(rets))

        baseline_ret = eval_deterministic_mean_return(20)
        last_stats = None

        for upd in range(20):
            xs, gs, acts, lps, vals, rews, dones = [], [], [], [], [], [], []
            for ci in range(8):
                rate = RATES[(upd * 8 + ci) % len(RATES)]
                log_rate = float(np.log(rate / 120.0))
                p_imp_mean = float(rng.uniform(0.15, 0.45))
                p_imp_frac = float(rng.uniform(0.10, 0.65))
                clip_u_bias = float(rng.normal(0.0, 1.2))
                clip_r_bias = float(rng.normal(0.0, 0.3))
                sqp_norm = 0.50 - 0.12 * log_rate
                u_pct = 0.0
                for gidx in range(8):
                    xk, gk = _make_d8_state_tensor(rng, gidx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm)
                    out = model.act(xk, gk, deterministic=False)
                    u_pct, noisy_rew, _ = _synthetic_d8_env_step(
                        rng, gidx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm,
                        out['actions'], clip_u_bias, clip_r_bias,
                    )
                    xs.append(xk); gs.append(gk); acts.append(out['actions'])
                    lps.append(float(out['log_prob'])); vals.append(float(out['value']))
                    rews.append(noisy_rew); dones.append(gidx == 7)

            n = len(xs)
            batch = {
                'x': np.asarray(xs, np.float32), 'g': np.asarray(gs, np.float32),
                'actions': np.asarray(acts, np.int64), 'log_prob': np.asarray(lps, np.float32),
                'value': np.asarray(vals, np.float32), 'reward': np.asarray(rews, np.float32),
                'done': np.asarray(dones, dtype=bool),
                'aux_target': np.zeros((n, QG_NY, QG_NX), np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
            }
            last_stats = learner.update(batch)

        final_ret = eval_deterministic_mean_return(20)
        print(
            f"\n[WM-MPC 20-Upd Stress] buf={last_stats['buffer_size']} u_r2={last_stats['wm_u_r2']:.3f} "
            f"u_mae={last_stats['wm_u_mae']:.3f} r_r2={last_stats['wm_r_r2']:.3f} epi_std={last_stats['wm_epistemic_std']:.3f} "
            f"kl_init={last_stats['kl_to_init']:.3f} ret: {baseline_ret:+.3f} -> {final_ret:+.3f}",
            flush=True,
        )
        self.assertEqual(last_stats['buffer_size'], min(1280, D8_WM_BUFFER_CAPACITY))
        self.assertGreater(last_stats['wm_u_r2'], 0.40)
        self.assertGreater(last_stats['wm_epistemic_std'], 0.0)
        self.assertGreater(last_stats['kl_to_init'], 0.01)
        self.assertLess(last_stats['kl_to_init'], 1.50)
        self.assertGreater(final_ret, baseline_ret)


if __name__ == '__main__':
    unittest.main(verbosity=2)

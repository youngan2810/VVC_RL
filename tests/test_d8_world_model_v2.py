"""Unit tests, pairwise consistency, online video calibration, latency, and 20-update noisy stress test for WM-MPC v2."""
from dataclasses import asdict, replace
from pathlib import Path
import tempfile, time, unittest
import numpy as np
import torch

from vvcrl.config import (
    D51_REWARD, D8_BG_HI_BINS, D8_BG_LO_BINS, D8_FILT_BINS,
    D8_PBG_HI_BINS, D8_PROI_LO_BINS, D8_ROI_LO_BINS,
    D8_STATE, D8_WM2_BUFFER_CAPACITY, D8_WM2_MPC_TEMP, D8_WM2_PRIOR_MIN, D8_WM2_SKIP_WEIGHT_DECAY, D8_WM2_STATE,
    D8_WM_BUFFER_CAPACITY, D8_WM_ENSEMBLE_SIZE, D8_WM_LR,
    D8_WM_SKIP_LR_MULT, D8_WM_SKIP_WEIGHT_DECAY, D8_WM_STATE, D8_WM_TRAIN_STEPS,
    Profile, QG_NX, QG_NY, RATES,
    is_d8, is_d8_wm, is_d8_wm2, is_pergop, resolve_ppo_config,
    resolve_reward_config, transitions_per_episode,
)
from vvcrl.model import ActorCritic, model_hash
from vvcrl.ppo import residual_mechanics_ok
from vvcrl.reward import RatePrices
from vvcrl.train import load_checkpoint, save_checkpoint
from vvcrl.world_model import WorldModelLearner, joint_mpc_evaluate, make_learner


def _make_d8_state(rng, gop_idx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm):
    x = np.zeros((9, QG_NY, QG_NX), np.float32)
    flat = np.clip(rng.normal(p_imp_mean, 0.08, QG_NY * QG_NX), 0.01, 0.99).astype(np.float32)
    n_hi = int(round(p_imp_frac * QG_NY * QG_NX))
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
    g[14] = 0.1
    g[18] = used_frac - cap
    g[19] = np.clip((next_cap - used_frac) * frames, -4.0, 4.0) / 4.0
    g[20] = float(p_map.mean())
    g[21] = float(p_map.max())
    g[22] = float((p_map > 0.3).mean())
    return x, g


def _synthetic_v2_env_step(rng, gop_idx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm, actions, clip_u_bias, clip_r_bias):
    d_roi_lo = D8_ROI_LO_BINS[int(actions[0])]
    d_bg_lo = D8_BG_LO_BINS[int(actions[1])]
    d_bg_hi = D8_BG_HI_BINS[int(actions[2])]
    p_roi_lo = D8_PROI_LO_BINS[int(actions[3])]
    p_bg_hi = D8_PBG_HI_BINS[int(actions[4])]
    f_lo = D8_FILT_BINS[int(actions[5])]
    f_hi = D8_FILT_BINS[int(actions[6])]

    base_u = 16.5 if gop_idx == 0 else 11.4
    du_true = (
        base_u
        + clip_u_bias
        - 1.1 * float(log_rate)
        - 0.28 * float(d_roi_lo + 3) * (0.2 + p_imp_mean)
        - 0.45 * float(d_bg_lo - 5)
        - 0.70 * float(d_bg_hi - 6)
        - 0.85 * (0.5 if p_bg_hi == 2 else 0.0)
        + 0.35 * (0.5 if p_roi_lo == 1 else 0.0)
        - 0.35 * float(f_hi == 1)
        - 0.65 * float(f_hi == 2)
        - 0.30 * float(f_lo > 0)
        + float(rng.normal(0.0, 1.05))
    )
    du_true = float(np.clip(du_true, 4.0, 26.0))

    # Contextual optimal AP: high-rate or dense-car clips want strong roi_lo=-4, sparse clips benefit from bg_lo=6 saving rate, pairwise bonus on (roi_lo=-4, proi_lo=1)
    pressure = (u_pct / 100.0) - 1.02 * (gop_idx / 8.0)
    want_strong_roi = (log_rate >= 0.0) or (p_imp_frac > 0.35)
    best_roi_lo = -4 if want_strong_roi else -2
    pair_bonus = 0.10 if (d_roi_lo == -4 and p_roi_lo == 1) else 0.0
    r_task = (
        clip_r_bias
        + 0.32
        - 0.18 * abs(float(d_roi_lo - best_roi_lo))
        + pair_bonus
        + 0.12 * float(p_roi_lo == 1)
        - 0.07 * float(p_bg_hi == 2) * (0.4 + p_imp_mean)
        + 0.12 * float(f_lo == 0)
        + 0.16 * float(f_hi == 1)
        - 0.18 * float(f_hi == 2)
        + 0.05 * float(d_bg_lo == 6) * float(pressure > 0.02)
        - 0.14 * float(pressure > 0.05) * max(0.0, float(5 - d_bg_hi))
    )
    r_save = -0.08 * (du_true - base_u)
    noisy_r_res = float(r_task + r_save + rng.normal(0.0, 0.35))

    prev_excess = max(0.0, (u_pct / 100.0) - 1.02 * (gop_idx / 8.0))
    next_u_pct = u_pct + du_true
    next_excess = max(0.0, (next_u_pct / 100.0) - 1.02 * ((gop_idx + 1) / 8.0))
    cap_pen = -100.0 * 1.0 * (next_excess - prev_excess)
    return next_u_pct, float(noisy_r_res + cap_pen), float(r_task + r_save + cap_pen)


class TestD8WorldModelV2(unittest.TestCase):
    def test_wm2_update0_exact_f12_parity_and_v1_isolated(self):
        self.assertTrue(is_d8(D8_WM2_STATE))
        self.assertTrue(is_d8_wm(D8_WM2_STATE))
        self.assertTrue(is_d8_wm2(D8_WM2_STATE))
        self.assertTrue(is_pergop(D8_WM2_STATE))
        self.assertFalse(is_d8_wm2(D8_WM_STATE))
        self.assertFalse(is_d8_wm2(D8_STATE))
        self.assertEqual(transitions_per_episode(D8_WM2_STATE, Profile(frames=256)), 8)

        cfg2 = resolve_ppo_config(D8_WM2_STATE)
        self.assertAlmostEqual(cfg2.learning_rate, D8_WM_LR)
        self.assertEqual(cfg2.epochs, D8_WM_TRAIN_STEPS)
        self.assertEqual(resolve_reward_config(D8_WM2_STATE).version, D51_REWARD)

        torch.manual_seed(20261120)
        v1 = ActorCritic(D8_WM_STATE)
        self.assertFalse(hasattr(v1, 'wm_prior_weight'))
        self.assertEqual(v1.wm_ensemble[0].u_skip_roi_lo.in_features, 7)

        torch.manual_seed(20261120)
        v2 = ActorCritic(D8_WM2_STATE)
        self.assertTrue(hasattr(v2, 'wm_prior_weight'))
        self.assertEqual(float(v2.wm_confidence.item()), 0.0)
        self.assertEqual(float(v2.wm_prior_weight.item()), 1.0)
        self.assertEqual(v2.wm_ensemble[0].u_skip_roi_lo.in_features, 9)
        self.assertEqual(len(v2.wm_ensemble), D8_WM_ENSEMBLE_SIZE)

        rng = np.random.default_rng(7)
        xs = torch.from_numpy(rng.uniform(0.0, 1.0, (10, 9, QG_NY, QG_NX)).astype(np.float32))
        xs[:, 6] = 1.0
        gs = torch.from_numpy(rng.uniform(-0.2, 0.2, (10, 23)).astype(np.float32))
        gs[:, 1] = torch.from_numpy((np.arange(10, dtype=np.float32) % 8) / 8.0)
        gs[:, 3] = 0.4
        gs[:, 14] = 0.1

        with torch.no_grad():
            o2 = v2.evaluate(xs, gs, deterministic=True)
        expected_f12 = np.array([
            D8_ROI_LO_BINS.index(-3), D8_BG_LO_BINS.index(5), D8_BG_HI_BINS.index(6),
            D8_PROI_LO_BINS.index(1), D8_PBG_HI_BINS.index(2),
            D8_FILT_BINS.index(0), D8_FILT_BINS.index(1),
        ], dtype=np.int64)
        for row in o2['actions'].numpy():
            np.testing.assert_array_equal(row, expected_f12)
        for name, bins, ws_val, ws_prob in v2._d8_head_specs:
            p2 = o2[f'{name}_logits'].softmax(-1)[0].numpy()
            k = len(bins)
            exp_p = np.full(k, (1.0 - ws_prob) / (k - 1), dtype=np.float32)
            exp_p[bins.index(ws_val)] = ws_prob
            np.testing.assert_allclose(p2, exp_p, atol=1e-5)

    def test_wm2_pairwise_exact_action_consistency(self):
        torch.manual_seed(33)
        m = ActorCritic(D8_WM2_STATE)
        mem = m.wm_ensemble[0]
        rng = np.random.default_rng(33)
        x = torch.from_numpy(rng.uniform(0.0, 1.0, (8, 9, QG_NY, QG_NX)).astype(np.float32))
        x[:, 6] = 1.0
        g = torch.from_numpy(rng.uniform(-0.3, 0.3, (8, 23)).astype(np.float32))
        g[:, 1] = torch.from_numpy(np.arange(8, dtype=np.float32) / 8.0)

        actions = torch.stack([
            torch.randint(0, len(bins), (8,)) for _, bins, _, _ in m._d8_head_specs
        ], dim=1)
        flat_idx = (actions * m._wm_strides).sum(dim=-1)

        with torch.no_grad():
            u_act, r_act, _, _ = mem.predict_for_actions(x, g, actions)
            _, r0, _, _, _, _ = mem.forward(x, g)
            u0, du_all, dr_all = mem.predict_all_joint(x, g)
            rows = torch.arange(len(x))
            u_joint = u0 + du_all[rows, flat_idx]
            r_joint = r0 + dr_all[rows, flat_idx]

        np.testing.assert_allclose(u_act.numpy(), u_joint.numpy(), atol=1e-5)
        np.testing.assert_allclose(r_act.numpy(), r_joint.numpy(), atol=1e-5)

    def test_wm2_online_video_calibrated_lookahead_and_prior_annealing(self):
        torch.manual_seed(17)
        m = ActorCritic(D8_WM2_STATE)
        with torch.no_grad():
            m.wm_confidence.fill_(1.0)
            m.wm_prior_weight.fill_(1.0)
            for mem in m.wm_ensemble:
                for p in mem.parameters():
                    p.zero_()
                mem.u_skip_bg_hi.weight[0, 0] = 1.5
                mem.u_skip_bg_hi.weight[1, 0] = 0.0
                mem.u_skip_bg_hi.weight[2, 0] = -1.5
                mem.r_skip_bg_hi.weight[0, 0] = 0.8
                mem.r_skip_bg_hi.weight[1, 0] = 0.0
                mem.r_skip_bg_hi.weight[2, 0] = -0.2

        x = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
        x[:, 0] = 0.35
        x[:, 6] = 1.0

        with torch.no_grad():
            # (a) GOP 0 (u0=18.0%) & nominal GOP 1 (U_1=16.5%, u0=11.4%) have zero phantom overshoot
            for mem in m.wm_ensemble:
                mem.u_base.bias.fill_(18.0)
            g0 = torch.zeros((1, 23), dtype=torch.float32)
            g0[:, 14] = 0.1
            o0 = m.evaluate(x, g0, deterministic=True)
            self.assertEqual(int(o0['actions'][0, 2].item()), 0)
            self.assertAlmostEqual(float(o0['wm_budget_coupling_flip_rate'].item()), 0.0, places=5)

            for mem in m.wm_ensemble:
                mem.u_base.bias.fill_(11.4)
            g1 = g0.clone(); g1[:, 1] = 1.0 / 8.0; g1[:, 3] = 0.165
            o1 = m.evaluate(x, g1, deterministic=True)
            self.assertEqual(int(o1['actions'][0, 2].item()), 0)
            self.assertAlmostEqual(float(o1['wm_budget_coupling_flip_rate'].item()), 0.0, places=5)

            # (b) At GOP 2 (rem_gops=5, nom_cum=28.1%):
            # Hot video U_2 = 34.5% (+3.2%/GOP bias) with u0=13.0% -> cal_u_rem~13.1%, U_end = 34.5 + 14.5 + 5*13.1 = 114.5 >> 102 -> rescues cap with bg_hi=6 (idx 2)!
            # Cool video U_2 = 22.0% (-3.0%/GOP bias) with u0=13.0% -> U_end < 102 -> picks bg_hi=4 (idx 0) for +0.8 AP!
            for mem in m.wm_ensemble:
                mem.u_base.bias.fill_(13.0)
            g_hot = g0.clone(); g_hot[:, 1] = 2.0 / 8.0; g_hot[:, 3] = 0.345
            g_cool = g0.clone(); g_cool[:, 1] = 2.0 / 8.0; g_cool[:, 3] = 0.220
            self.assertEqual(int(m.evaluate(x, g_hot, deterministic=True)['actions'][0, 2].item()), 2)
            self.assertEqual(int(m.evaluate(x, g_cool, deterministic=True)['actions'][0, 2].item()), 0)

            # (c) Stateless replay invariance
            out_s = m.evaluate(x, g_hot, deterministic=False)
            rep = m.evaluate(x, g_hot, actions=out_s['actions'])
            self.assertLess(abs(float(out_s['log_prob'].item()) - float(rep['log_prob'].item())), 1e-6)

    def test_wm2_checkpoint_roundtrip_and_preflight_contracts(self):
        torch.manual_seed(123)
        rng = np.random.default_rng(123)
        model = ActorCritic(D8_WM2_STATE)
        cfg = resolve_ppo_config(D8_WM2_STATE)
        learner = make_learner(model, cfg)
        self.assertIsInstance(learner, WorldModelLearner)
        self.assertEqual(learner.buffer.capacity, D8_WM2_BUFFER_CAPACITY)
        self.assertEqual(set(pg['name'] for pg in learner.optimizer.param_groups), {'wm_skip', 'wm_mlp', 'critic'})
        pg_map = {pg['name']: pg for pg in learner.optimizer.param_groups}
        self.assertAlmostEqual(pg_map['wm_skip']['lr'], cfg.learning_rate * D8_WM_SKIP_LR_MULT)
        self.assertAlmostEqual(pg_map['wm_skip']['weight_decay'], D8_WM2_SKIP_WEIGHT_DECAY)

        # Ensure v1 still uses v1 buffer capacity (2048) and v1 skip weight decay
        v1_learner = make_learner(ActorCritic(D8_WM_STATE), resolve_ppo_config(D8_WM_STATE))
        self.assertEqual(v1_learner.buffer.capacity, D8_WM_BUFFER_CAPACITY)
        v1_pg_map = {pg['name']: pg for pg in v1_learner.optimizer.param_groups}
        self.assertAlmostEqual(v1_pg_map['wm_skip']['weight_decay'], D8_WM_SKIP_WEIGHT_DECAY)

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
            done = np.zeros(n, dtype=bool); done[7::8] = True
            batch = {
                'x': x, 'g': g, 'actions': np.asarray(actions, np.int64),
                'log_prob': np.asarray(logp, np.float32), 'value': np.asarray(vals, np.float32),
                'reward': rng.normal(0.0, 0.8, n).astype(np.float32), 'done': done,
                'aux_target': rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
            }
            stats = learner.update(batch)
            self.assertLessEqual(stats['replay_logprob_error'], 2e-5)
            self.assertLessEqual(stats['replay_value_error'], 2e-5)
            self.assertGreater(stats['actor_head_change'], 0.0)
            self.assertGreater(stats['policy_head_gradient_norm'], 0.0)
            self.assertTrue(residual_mechanics_ok(model, stats))
            self.assertIn('wm_prior_weight', stats)

        self.assertEqual(len(learner.buffer), 80)
        expected_pw = 1.0 - (1.0 - D8_WM2_PRIOR_MIN) * (80.0 / 960.0)
        self.assertAlmostEqual(float(model.wm_prior_weight.item()), expected_pw, places=5)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'd8_wm2.pt'
            bind = {'source': 'test_d8_wm2', 'state_version': D8_WM2_STATE, 'ppo': asdict(learner.config)}
            save_checkpoint(ckpt, model, learner, RatePrices(), 2, 80, bind, None, 20261120)
            restored = ActorCritic(D8_WM2_STATE)
            restored_learner = make_learner(restored, cfg)
            load_checkpoint(ckpt, restored, restored_learner, bind)
            self.assertEqual(model_hash(model), model_hash(restored))
            self.assertAlmostEqual(float(restored.wm_prior_weight.item()), expected_pw, places=5)
            det_a = model.act(x[0], g[0], deterministic=True)
            det_b = restored.act(x[0], g[0], deterministic=True)
            np.testing.assert_array_equal(det_a['actions'], det_b['actions'])

    def test_wm2_cpu_inference_latency(self):
        torch.set_num_threads(1)
        m = ActorCritic(D8_WM2_STATE)
        m.eval()
        with torch.no_grad():
            m.wm_confidence.fill_(1.0)
            m.wm_prior_weight.fill_(D8_WM2_PRIOR_MIN)
        rng = np.random.default_rng(11)
        x0, g0 = _make_d8_state(rng, 0, 0.0, 0.3, 0.25, 0.0, 0.5)
        _ = m.act(x0, g0, deterministic=True)

        n_gops = 32
        t0 = time.perf_counter()
        for k in range(n_gops):
            xk, gk = _make_d8_state(rng, k % 8, (k % 8) * 12.5, 0.3, 0.25, 0.0, 0.5)
            _ = m.act(xk, gk, deterministic=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_gop = elapsed_ms / n_gops
        ms_per_frame = elapsed_ms / (n_gops * 32.0)
        print(f'\n[WM-MPC v2 CPU Latency] {ms_per_gop:.2f} ms/GOP ({ms_per_frame:.3f} ms/frame)', flush=True)
        self.assertLess(ms_per_frame, 2.5)

    def test_wm2_20_update_noisy_stress_test(self):
        torch.manual_seed(20261120)
        rng = np.random.default_rng(20261120)
        model = ActorCritic(D8_WM2_STATE)
        cfg = resolve_ppo_config(D8_WM2_STATE)
        learner = make_learner(model, cfg)
        f12_tuple = (
            D8_ROI_LO_BINS.index(-3), D8_BG_LO_BINS.index(5), D8_BG_HI_BINS.index(6),
            D8_PROI_LO_BINS.index(1), D8_PBG_HI_BINS.index(2),
            D8_FILT_BINS.index(0), D8_FILT_BINS.index(1),
        )

        def eval_deterministic(eval_clips=20):
            ev_rng = np.random.default_rng(999)
            rets = []
            non_f12 = 0
            tot = 0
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
                    xk, gk = _make_d8_state(ev_rng, gidx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm)
                    out = model.act(xk, gk, deterministic=True)
                    if tuple(int(v) for v in out['actions'].tolist()) != f12_tuple:
                        non_f12 += 1
                    tot += 1
                    u_pct, _, det_rew = _synthetic_v2_env_step(
                        np.random.default_rng(ci * 100 + gidx), gidx, u_pct, p_imp_mean, p_imp_frac,
                        log_rate, sqp_norm, out['actions'], clip_u_bias, clip_r_bias,
                    )
                    clip_ret += det_rew
                rets.append(clip_ret)
            return float(np.mean(rets)), non_f12 / max(tot, 1)

        base_ret, base_non_f12 = eval_deterministic(20)
        self.assertAlmostEqual(base_non_f12, 0.0, places=6)
        last_stats = None

        for upd in range(20):
            xs, gs, acts, lps, vals, rews, dones = [], [], [], [], [], [], []
            for ci in range(8):
                rate = RATES[(upd * 8 + ci) % len(RATES)]
                log_rate = float(np.log(rate / 120.0))
                p_imp_mean = float(rng.uniform(0.15, 0.45))
                p_imp_frac = float(rng.uniform(0.10, 0.65))
                clip_u_bias = float(rng.normal(0.0, 1.1))
                clip_r_bias = float(rng.normal(0.0, 0.25))
                sqp_norm = 0.50 - 0.12 * log_rate
                u_pct = 0.0
                for gidx in range(8):
                    xk, gk = _make_d8_state(rng, gidx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm)
                    out = model.act(xk, gk, deterministic=False)
                    u_pct, noisy_rew, _ = _synthetic_v2_env_step(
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

        final_ret, final_non_f12 = eval_deterministic(20)
        print(
            f"\n[WM-MPC v2 20-Upd Stress] buf={last_stats['buffer_size']} u_r2={last_stats['wm_u_r2']:.3f} "
            f"r_r2={last_stats['wm_r_r2']:.3f} w_pr={last_stats['wm_prior_weight']:.2f} "
            f"epi_std={last_stats['wm_epistemic_std']:.3f} kl_init={last_stats['kl_to_init']:.3f} "
            f"non_F12={final_non_f12*100:.1f}% ret: {base_ret:+.3f} -> {final_ret:+.3f}",
            flush=True,
        )
        self.assertEqual(last_stats['buffer_size'], 1280)
        self.assertAlmostEqual(last_stats['wm_prior_weight'], D8_WM2_PRIOR_MIN, places=5)
        self.assertGreater(last_stats['wm_u_r2'], 0.45)
        self.assertGreater(last_stats['wm_r_r2'], 0.15)
        self.assertGreater(last_stats['kl_to_init'], 0.05)
        self.assertLess(last_stats['kl_to_init'], 2.20)
        self.assertGreater(final_non_f12, 0.05)
        self.assertGreater(final_ret, base_ret)

    def test_wm2_anchor_relative_lcb_zero_uncertainty_at_f12_and_noise_immunity(self):
        torch.manual_seed(20261120)
        rng = np.random.default_rng(20261120)
        model = ActorCritic(D8_WM2_STATE)
        with torch.no_grad():
            for mem in model.wm_ensemble:
                for p in mem.parameters():
                    p.add_(torch.randn_like(p) * 0.05)

        x_probe = torch.from_numpy(rng.uniform(0.0, 1.0, (8, 9, QG_NY, QG_NX)).astype(np.float32))
        x_probe[:, 6] = 1.0
        g_probe = torch.from_numpy(rng.uniform(-0.2, 0.2, (8, 23)).astype(np.float32))
        g_probe[:, 1] = torch.arange(8, dtype=torch.float32) / 8.0
        g_probe[:, 3] = 0.4
        g_probe[:, 14] = 0.1
        f12_idx = int(model._wm_prior_logp.argmax().item())

        with torch.no_grad():
            jl_b1, _, qm_1, qs_1, _ = joint_mpc_evaluate(
                model.wm_ensemble, x_probe, g_probe, 1.0, model._wm_prior_logp,
                wm_prior_weight=D8_WM2_PRIOR_MIN, video_calibrated_lookahead=True,
                anchor_relative_lcb=True, beta=1.0, temp=D8_WM2_MPC_TEMP,
            )
            jl_b2, _, qm_2, qs_2, _ = joint_mpc_evaluate(
                model.wm_ensemble, x_probe, g_probe, 1.0, model._wm_prior_logp,
                wm_prior_weight=D8_WM2_PRIOR_MIN, video_calibrated_lookahead=True,
                anchor_relative_lcb=True, beta=2.0, temp=D8_WM2_MPC_TEMP,
            )

        np.testing.assert_allclose(qm_1[:, f12_idx].numpy(), 0.0, atol=1e-6)
        np.testing.assert_allclose(qs_1[:, f12_idx].numpy(), 0.0, atol=1e-6)
        np.testing.assert_allclose(qm_2[:, f12_idx].numpy(), 0.0, atol=1e-6)
        np.testing.assert_allclose(qs_2[:, f12_idx].numpy(), 0.0, atol=1e-6)
        gap_b1 = jl_b1[:, f12_idx:f12_idx + 1] - jl_b1
        gap_b2 = jl_b2[:, f12_idx:f12_idx + 1] - jl_b2
        self.assertTrue(bool((gap_b2 >= gap_b1 - 1e-6).all().item()))

        # (b) 20 batched updates (1,280 GOPs, full prior annealing) on pure zero-signal N(0, 0.25) noise + exact cap_exact -> false_flip_rate <= 5%
        torch.manual_seed(20261120)
        rng = np.random.default_rng(20261120)
        clean_model = ActorCritic(D8_WM2_STATE)
        noise_cfg = replace(resolve_ppo_config(D8_WM2_STATE), epochs=12)
        learner = make_learner(clean_model, noise_cfg)
        f12_tuple = (
            D8_ROI_LO_BINS.index(-3), D8_BG_LO_BINS.index(5), D8_BG_HI_BINS.index(6),
            D8_PROI_LO_BINS.index(1), D8_PBG_HI_BINS.index(2),
            D8_FILT_BINS.index(0), D8_FILT_BINS.index(1),
        )
        u_traj = np.array([0.0, 0.16, 0.275, 0.39, 0.505, 0.62, 0.735, 0.85], dtype=np.float32)

        for _ in range(20):
            n = 64
            x = np.zeros((n, 9, QG_NY, QG_NX), np.float32)
            x[:, 0] = rng.uniform(0.05, 0.6, (n, QG_NY, QG_NX)).astype(np.float32)
            x[:, 6] = 1.0
            g = np.zeros((n, 23), np.float32)
            rates = np.repeat(rng.choice(np.asarray(RATES, np.float32), 8), 8)
            g[:, 0] = np.log(rates / 120.0)
            g[:, 1] = np.tile(np.arange(8, dtype=np.float32) / 8.0, 8)
            g[:, 3] = np.tile(u_traj, 8)
            g[:, 5] = 0.5
            g[:, 14] = 0.1
            g[:, 18] = g[:, 3] - 1.02 * g[:, 1]
            with torch.no_grad():
                o = clean_model.evaluate(torch.from_numpy(x), torch.from_numpy(g), deterministic=False)
                acts = o['actions'].numpy()
                lps = o['log_prob'].numpy().astype(np.float32)
                vals = o['value'].numpy().astype(np.float32)
            done = np.zeros(n, dtype=bool)
            done[7::8] = True
            ng18 = np.roll(g[:, 18], -1)
            ng18[done] = g[done, 18]
            cap_ex = -100.0 * 1.0 * (np.maximum(0.0, ng18) - np.maximum(0.0, g[:, 18]))
            rew = (rng.normal(0.0, 0.25, n) + cap_ex).astype(np.float32)
            learner.update({
                'x': x, 'g': g, 'actions': acts, 'log_prob': lps, 'value': vals,
                'reward': rew, 'done': done,
                'aux_target': np.zeros((n, QG_NY, QG_NX), np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
            })

        self.assertAlmostEqual(float(clean_model.wm_prior_weight.item()), D8_WM2_PRIOR_MIN, places=5)
        ex = np.zeros((64, 9, QG_NY, QG_NX), np.float32)
        ex[:, 0] = rng.uniform(0.05, 0.6, (64, QG_NY, QG_NX)).astype(np.float32)
        ex[:, 6] = 1.0
        eg = np.zeros((64, 23), np.float32)
        erates = np.repeat(np.array([50, 80, 120, 160, 200, 160, 200, 50], np.float32), 8)
        eg[:, 0] = np.log(erates / 120.0)
        eg[:, 1] = np.tile(np.arange(8, dtype=np.float32) / 8.0, 8)
        eg[:, 3] = np.tile(u_traj, 8)
        eg[:, 5] = 0.5
        eg[:, 14] = 0.1
        eg[:, 18] = eg[:, 3] - 1.02 * eg[:, 1]
        with torch.no_grad():
            det_a = clean_model.evaluate(torch.from_numpy(ex), torch.from_numpy(eg), deterministic=True)['actions'].numpy()
        false_flip_rate = float(np.mean([tuple(int(v) for v in row) != f12_tuple for row in det_a]))
        print(f'\n[WM-MPC v2 Pure-Noise Test] false_flip={false_flip_rate*100:.1f}%', flush=True)
        self.assertLessEqual(false_flip_rate, 0.05)


if __name__ == '__main__':
    unittest.main(verbosity=2)

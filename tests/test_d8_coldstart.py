"""Cold-Start parity, Decoupled RD-Lagrangian verification, and 3-way (PPO vs SAC vs WM-MPC) benchmark tests."""
from dataclasses import asdict
from pathlib import Path
import tempfile, unittest
import numpy as np
import torch

from vvcrl.config import (
    D51_REWARD,
    D5_RATE_SAVE_COEF,
    D8_CS_BG_HI_BINS,
    D8_CS_BG_LO_BINS,
    D8_CS_ROI_LO_BINS,
    D8_FILT_BINS,
    D8_PBG_HI_BINS,
    D8_PPO_CS_STATE,
    D8_PROI_LO_BINS,
    D8_SAC_CS_STATE,
    D8_SAC_STATE,
    D8_STATE,
    D8_WM2_STATE,
    D8_WM_CS_PRIOR_MIN,
    D8_WM_CS_QP_STATE,
    D8_WM_CS_QPPART_STATE,
    D8_WM_CS_STATE,
    D8_WM_STATE,
    Profile,
    QG_NX,
    QG_NY,
    RATES,
    d8_action_bins,
    d8_uses_filter,
    d8_uses_partition,
    is_d8,
    is_d8_cs,
    is_d8_sac,
    is_d8_wm,
    is_d8_wm_cs,
    is_pergop,
    resolve_ppo_config,
    resolve_reward_config,
    transitions_per_episode,
)
from vvcrl.controls import d8_frame_controls
from vvcrl.model import ActorCritic, model_hash
from vvcrl.ppo import PPO, residual_mechanics_ok
from vvcrl.reward import RatePrices
from vvcrl.sac import FactorizedDiscreteSAC
from vvcrl.train import load_checkpoint, save_checkpoint
from vvcrl.world_model import WorldModelLearner, make_learner


def _make_cs_state(rng, gop_idx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm):
    x = np.zeros((9, QG_NY, QG_NX), np.float32)
    flat = np.full(QG_NY * QG_NX, 0.12, np.float32)
    n_hi = int(round(p_imp_frac * QG_NY * QG_NX))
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


def _realistic_cs_vvenc_step(rng, gop_idx, u_pct, p_imp_mean, p_imp_frac, rate, sqp_norm, actions, clip_u_bias, clip_r_bias):
    """Simulate realistic VVenC QPA physics on Cold-Start bins with true BD-rate slope & 0.08 reward distortion."""
    d_roi_lo = D8_CS_ROI_LO_BINS[int(actions[0])]
    d_bg_lo = D8_CS_BG_LO_BINS[int(actions[1])]
    d_bg_hi = D8_CS_BG_HI_BINS[int(actions[2])]
    p_roi_lo = D8_PROI_LO_BINS[int(actions[3])]
    p_bg_hi = D8_PBG_HI_BINS[int(actions[4])]
    f_lo = D8_FILT_BINS[int(actions[5])]
    f_hi = D8_FILT_BINS[int(actions[6])]

    log_rate = float(np.log(rate / 120.0))
    u_anchor = (17.5 if gop_idx == 0 else 11.8) + clip_u_bias - 0.8 * log_rate
    du_delta = (
        -0.30 * float(d_roi_lo) * (0.25 + p_imp_mean)
        - 0.34 * float(d_bg_lo) * (0.85 - p_imp_mean)
        - 0.28 * float(d_bg_hi) * (0.85 - p_imp_mean)
        + 0.15 * float(p_roi_lo == 1)
        - 0.20 * float(p_bg_hi == 2)
        - 0.08 * float(f_lo == 1) - 0.18 * float(f_lo == 2)
        - 0.22 * float(f_hi == 1) - 0.38 * float(f_hi == 2)
    )
    du_true = float(np.clip(u_anchor + du_delta + float(rng.normal(0.0, 0.9)), 3.5, 25.0))

    # Pure AP gain (in percentage points / 100 = [0,1] scale * 100 = pp/gop): matches BDD100K empirical VVenC effects
    want_roi = -3 if rate <= 120 else -4
    pure_ap = (
        clip_r_bias
        + 0.12 * (1.0 - 0.35 * abs(float(d_roi_lo - want_roi)))
        + 0.03 * float(d_bg_lo >= 4)
        - 0.02 * float(d_bg_lo == 6 and rate <= 80 and p_imp_mean < 0.25)
        + 0.03 * float(d_bg_hi >= 3)
        + 0.05 * float(p_roi_lo == 1)
        + 0.02 * float(p_bg_hi == 2) * (rate < 150)
        + 0.03 * float(f_lo == 1) - 0.02 * float(f_lo == 2)
        + 0.08 * float(f_hi == 1) - 0.06 * float(f_hi == 2)
    )
    lam_true = float(np.clip(0.022 * np.exp(-0.75 * log_rate), 0.012, 0.042))
    # Actual reward.py uses D5_RATE_SAVE_COEF = 0.08 distortion!
    r_res_noisy = float(pure_ap - D5_RATE_SAVE_COEF * (du_true - u_anchor) + float(rng.normal(0.0, 0.25)))

    prev_excess = max(0.0, (u_pct / 100.0) - 1.02 * (gop_idx / 8.0))
    next_u_pct = u_pct + du_true
    next_excess = max(0.0, (next_u_pct / 100.0) - 1.02 * ((gop_idx + 1) / 8.0))
    cap_pen = -100.0 * 1.0 * (next_excess - prev_excess)

    # True BD-Rate objective (noise-free) + exact cap penalty
    true_bd_obj = float(pure_ap - lam_true * (du_true - u_anchor) + cap_pen)
    return next_u_pct, float(r_res_noisy + cap_pen), true_bd_obj


class TestD8ColdStart(unittest.TestCase):
    def test_coldstart_update0_exact_vvenc_default_parity_across_all_3(self):
        for sv in (D8_PPO_CS_STATE, D8_SAC_CS_STATE, D8_WM_CS_STATE):
            self.assertTrue(is_d8(sv))
            self.assertTrue(is_d8_cs(sv))
            self.assertTrue(is_pergop(sv))
            self.assertEqual(transitions_per_episode(sv, Profile(frames=256)), 8)
            self.assertEqual(resolve_reward_config(sv).version, D51_REWARD)
            self.assertAlmostEqual(resolve_reward_config(sv).rate_save_coef, D5_RATE_SAVE_COEF)

        self.assertFalse(is_d8_cs(D8_STATE))
        self.assertFalse(is_d8_cs(D8_SAC_STATE))
        self.assertFalse(is_d8_cs(D8_WM_STATE))
        self.assertFalse(is_d8_cs(D8_WM2_STATE))
        self.assertTrue(is_d8_sac(D8_SAC_CS_STATE))
        self.assertTrue(is_d8_wm(D8_WM_CS_STATE))
        self.assertTrue(is_d8_wm_cs(D8_WM_CS_STATE))

        bins = d8_action_bins(D8_WM_CS_STATE)
        self.assertEqual(bins[0], D8_CS_ROI_LO_BINS)
        self.assertEqual(bins[1], D8_CS_BG_LO_BINS)
        self.assertEqual(bins[2], D8_CS_BG_HI_BINS)

        rng = np.random.default_rng(7)
        xs = torch.from_numpy(rng.uniform(0.0, 1.0, (12, 9, QG_NY, QG_NX)).astype(np.float32))
        xs[:, 6] = 1.0
        gs = torch.from_numpy(rng.uniform(-0.2, 0.2, (12, 23)).astype(np.float32))
        gs[:, 1] = torch.from_numpy((np.arange(12, dtype=np.float32) % 8) / 8.0)
        gs[:, 3] = 0.4
        gs[:, 14] = 0.1

        zero_actions = np.array([
            D8_CS_ROI_LO_BINS.index(0),
            D8_CS_BG_LO_BINS.index(0),
            D8_CS_BG_HI_BINS.index(0),
            D8_PROI_LO_BINS.index(0),
            D8_PBG_HI_BINS.index(0),
            D8_FILT_BINS.index(0),
            D8_FILT_BINS.index(0),
        ], dtype=np.int64)

        p_imp = np.full((QG_NY, QG_NX), 0.35, dtype=np.float32)
        for tl in (0, 3):
            deltas, pmodes, filt = d8_frame_controls(zero_actions, p_imp, temporal_layer=tl, reference=True, state_version=D8_WM_CS_STATE)
            np.testing.assert_array_equal(deltas, 0)
            np.testing.assert_array_equal(pmodes, 0)
            self.assertEqual(filt, {'alf_disable': 0, 'sao_mode': 0})

        prob_ref = None
        for sv in (D8_PPO_CS_STATE, D8_SAC_CS_STATE, D8_WM_CS_STATE):
            torch.manual_seed(20261120)
            m = ActorCritic(sv)
            with torch.no_grad():
                det = m.evaluate(xs, gs, deterministic=True)
            for row in det['actions'].numpy():
                np.testing.assert_array_equal(row, zero_actions)
            # Identical Update-0 stochastic head probabilities across PPO-CS, SAC-CS, WM-MPC-CS
            probs = {name: det[f'{name}_logits'].softmax(-1)[0].numpy() for name, _, _, _ in m._d8_head_specs}
            if prob_ref is None:
                prob_ref = probs
            else:
                for name in probs:
                    np.testing.assert_allclose(probs[name], prob_ref[name], atol=0.06)

    def test_coldstart_checkpoint_roundtrip_and_preflight_contracts_all_3(self):
        rng = np.random.default_rng(101)
        expected_cls = {
            D8_PPO_CS_STATE: PPO,
            D8_SAC_CS_STATE: FactorizedDiscreteSAC,
            D8_WM_CS_STATE: WorldModelLearner,
        }
        for sv, cls in expected_cls.items():
            torch.manual_seed(123)
            model = ActorCritic(sv)
            cfg = resolve_ppo_config(sv)
            learner = make_learner(model, cfg)
            self.assertIsInstance(learner, cls)
            if sv == D8_SAC_CS_STATE:
                self.assertEqual(learner.kl_coef, 0.0)

            for _ in range(2):
                n = 64
                x = rng.uniform(0.0, 1.0, (n, 9, QG_NY, QG_NX)).astype(np.float32)
                x[:, 6] = 1.0
                g = rng.uniform(-0.2, 0.2, (n, 23)).astype(np.float32)
                g[:, 1] = np.tile(np.arange(8, dtype=np.float32) / 8.0, 8)
                g[:, 3] = np.tile(np.linspace(0.0, 0.85, 8, dtype=np.float32), 8)
                g[:, 14] = 0.1
                g[:, 18] = rng.uniform(-0.08, 0.08, n).astype(np.float32)
                acts, lps, vals = [], [], []
                for i in range(n):
                    o = model.act(x[i], g[i], deterministic=False)
                    acts.append(o['actions']); lps.append(float(o['log_prob'])); vals.append(float(o['value']))
                done = np.zeros(n, dtype=bool); done[7::8] = True
                stats = learner.update({
                    'x': x, 'g': g, 'actions': np.asarray(acts, np.int64),
                    'log_prob': np.asarray(lps, np.float32), 'value': np.asarray(vals, np.float32),
                    'reward': rng.normal(0.0, 0.5, n).astype(np.float32), 'done': done,
                    'aux_target': rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32),
                    'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
                })
                self.assertLessEqual(stats['replay_logprob_error'], 2e-5)
                self.assertLessEqual(stats['replay_value_error'], 2e-5)
                self.assertGreater(stats['actor_head_change'], 0.0)
                self.assertGreater(stats['policy_head_gradient_norm'], 0.0)
                self.assertTrue(residual_mechanics_ok(model, stats))

            if sv == D8_WM_CS_STATE:
                self.assertEqual(float(model.wm_prior_weight.item()), 0.5)  # 128/256 anneal

            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / f'{sv}.pt'
                bind = {'source': 'test_cs', 'state_version': sv, 'ppo': asdict(cfg)}
                save_checkpoint(ckpt, model, learner, RatePrices(), 2, 16, bind, None, 20261120)
                restored = ActorCritic(sv)
                restored_learner = make_learner(restored, cfg)
                load_checkpoint(ckpt, restored, restored_learner, bind)
                self.assertEqual(model_hash(model), model_hash(restored))
                np.testing.assert_array_equal(
                    model.act(x[0], g[0], deterministic=True)['actions'],
                    restored.act(x[0], g[0], deterministic=True)['actions'],
                )

    def test_wm_cs_decoupled_rd_lagrangian_beats_rate_save_distortion(self):
        torch.manual_seed(29)
        m = ActorCritic(D8_WM_CS_STATE)
        with torch.no_grad():
            m.wm_confidence.fill_(1.0)
            m.wm_prior_weight.fill_(D8_WM_CS_PRIOR_MIN)
            idx_m3 = D8_CS_ROI_LO_BINS.index(-3)
            idx_0 = D8_CS_ROI_LO_BINS.index(0)
            # True physics: roi_lo=-3 gives pure_ap=+0.15, dU=+1.0% -> at 200k (lam~0.014), BD=0.15-0.014=+0.136 > 0!
            # Meanwhile roi_lo=0 gives pure_ap=0.00, dU=-2.5% -> 0.08 reward distortion wrongly favors roi_lo=0 (+0.20 vs +0.07),
            # whereas Decoupled RD-Lagrangian uses pure_ap and favors roi_lo=-3 (+0.136 vs +0.035)!
            for mem in m.wm_ensemble:
                for p in mem.parameters():
                    p.zero_()
                mem.u_base.bias.fill_(11.5)
                mem.u_skip_roi_lo.weight[idx_m3, 0] = 1.0
                mem.u_skip_roi_lo.weight[idx_0, 0] = -2.5
                # Trained on decoupled target_ap: r_skip * 0.50 == pure_ap
                mem.r_skip_roi_lo.weight[idx_m3, 0] = 0.30  # * 0.50 = +0.15 pure_ap
                mem.r_skip_roi_lo.weight[idx_0, 0] = 0.00

        x = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
        x[:, 0] = 0.35; x[:, 6] = 1.0
        g = torch.zeros((1, 23), dtype=torch.float32)
        g[:, 0] = float(np.log(200.0 / 120.0))
        g[:, 1] = 2.0 / 8.0
        g[:, 3] = 0.22
        g[:, 14] = 0.1
        with torch.no_grad():
            out = m.evaluate(x, g, deterministic=True)
        self.assertEqual(int(out['actions'][0, 0].item()), idx_m3)

        # Verify nominal 12.5% GOP (u = u_anchor = 12.5%, ΔAP = 0 -> reward = 0) decoupled target is zero-centered
        from vvcrl.world_model import extract_physics_targets
        g_pair = torch.zeros((2, 23), dtype=torch.float32)
        g_pair[1, 3] = 0.125  # +12.5% nominal GOP bit usage
        rew_nom = torch.tensor([0.0, 0.0], dtype=torch.float32)
        done_nom = torch.tensor([False, True], dtype=torch.bool)
        valid, tu, tr, _ = extract_physics_targets(g_pair, rew_nom, torch.cat([g_pair[1:], g_pair[1:]], dim=0), done_nom)
        decoupled_centered = tr[valid] + D5_RATE_SAVE_COEF * (tu[valid] - 12.5)
        self.assertLess(float(decoupled_centered.abs().max().item()), 1e-5)

    def test_coldstart_head_to_head_20_update_benchmark_ppo_vs_sac_vs_wm(self):
        results = {}
        curves = {}
        f_zero = (
            D8_CS_ROI_LO_BINS.index(0), D8_CS_BG_LO_BINS.index(0), D8_CS_BG_HI_BINS.index(0),
            D8_PROI_LO_BINS.index(0), D8_PBG_HI_BINS.index(0), D8_FILT_BINS.index(0), D8_FILT_BINS.index(0),
        )

        def eval_policy(model):
            ev_rng = np.random.default_rng(777)
            bd_scores = []
            caps = 0
            non_zero = 0
            tot_gops = 0
            for ci in range(20):
                rate = RATES[ci % len(RATES)]
                log_rate = float(np.log(rate / 120.0))
                p_imp_mean = float(ev_rng.uniform(0.15, 0.45))
                p_imp_frac = float(ev_rng.uniform(0.10, 0.65))
                clip_u_bias = float(ev_rng.normal(0.0, 0.9))
                clip_r_bias = float(ev_rng.normal(0.0, 0.20))
                sqp_norm = 0.50 - 0.12 * log_rate
                u_pct = 0.0
                clip_bd = 0.0
                for gidx in range(8):
                    xk, gk = _make_cs_state(ev_rng, gidx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm)
                    out = model.act(xk, gk, deterministic=True)
                    if tuple(int(v) for v in out['actions'].tolist()) != f_zero:
                        non_zero += 1
                    tot_gops += 1
                    u_pct, _, bd_step = _realistic_cs_vvenc_step(
                        np.random.default_rng(ci * 100 + gidx), gidx, u_pct, p_imp_mean, p_imp_frac,
                        rate, sqp_norm, out['actions'], clip_u_bias, clip_r_bias,
                    )
                    clip_bd += bd_step
                if u_pct <= 102.0:
                    caps += 1
                bd_scores.append(clip_bd)
            return float(np.mean(bd_scores)), caps / 20.0, non_zero / max(tot_gops, 1)

        for label, sv in (('PPO-CS', D8_PPO_CS_STATE), ('SAC-CS', D8_SAC_CS_STATE), ('WM-MPC-CS', D8_WM_CS_STATE)):
            torch.manual_seed(20261120)
            rng = np.random.default_rng(20261120)
            model = ActorCritic(sv)
            learner = make_learner(model, resolve_ppo_config(sv))
            b0, cap0, _ = eval_policy(model)
            curve = [(0, b0, cap0)]

            for upd in range(20):
                xs, gs, acts, lps, vals, rews, dones = [], [], [], [], [], [], []
                for ci in range(8):
                    rate = RATES[(upd * 8 + ci) % len(RATES)]
                    log_rate = float(np.log(rate / 120.0))
                    p_imp_mean = float(rng.uniform(0.15, 0.45))
                    p_imp_frac = float(rng.uniform(0.10, 0.65))
                    clip_u_bias = float(rng.normal(0.0, 0.9))
                    clip_r_bias = float(rng.normal(0.0, 0.20))
                    sqp_norm = 0.50 - 0.12 * log_rate
                    u_pct = 0.0
                    for gidx in range(8):
                        xk, gk = _make_cs_state(rng, gidx, u_pct, p_imp_mean, p_imp_frac, log_rate, sqp_norm)
                        out = model.act(xk, gk, deterministic=False)
                        u_pct, noisy_rew, _ = _realistic_cs_vvenc_step(
                            rng, gidx, u_pct, p_imp_mean, p_imp_frac, rate, sqp_norm,
                            out['actions'], clip_u_bias, clip_r_bias,
                        )
                        xs.append(xk); gs.append(gk); acts.append(out['actions'])
                        lps.append(float(out['log_prob'])); vals.append(float(out['value']))
                        rews.append(noisy_rew); dones.append(gidx == 7)
                n = len(xs)
                learner.update({
                    'x': np.asarray(xs, np.float32), 'g': np.asarray(gs, np.float32),
                    'actions': np.asarray(acts, np.int64), 'log_prob': np.asarray(lps, np.float32),
                    'value': np.asarray(vals, np.float32), 'reward': np.asarray(rews, np.float32),
                    'done': np.asarray(dones, dtype=bool),
                    'aux_target': np.zeros((n, QG_NY, QG_NX), np.float32),
                    'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
                })
                if (upd + 1) in (5, 10, 15, 20):
                    bu, capu, nzu = eval_policy(model)
                    curve.append((upd + 1, bu, capu))
            results[label] = (curve[-1][1], curve[-1][2], nzu, curve[0][1])
            curves[label] = curve

        print('\n=== COLD-START 3-WAY BENCHMARK (0 -> 20 Updates = 1,280 GOPs, VVenC=0.00% Init) ===', flush=True)
        for label in ('PPO-CS', 'SAC-CS', 'WM-MPC-CS'):
            pts = ' | '.join(f"U{u:2d}:{b:+.2f}({c*100:.0f}%)" for u, b, c in curves[label])
            print(f"  {label:10s}: {pts}", flush=True)

        wm_bd, wm_cap, _, wm_base = results['WM-MPC-CS']
        ppo_bd, _, _, ppo_base = results['PPO-CS']
        sac_bd, _, _, sac_base = results['SAC-CS']
        self.assertAlmostEqual(wm_base, ppo_base, places=4)
        self.assertAlmostEqual(sac_base, ppo_base, places=4)
        self.assertGreaterEqual(wm_cap, 0.90)
        self.assertGreater(wm_bd, ppo_bd + 0.50)
        self.assertGreater(wm_bd, sac_bd + 0.25)

    def test_eval_heldout_test30_uses_coldstart_bins_and_loads_all_3(self):
        import scripts.eval_heldout_test30 as ev
        src_text = Path(ev.__file__).read_text(encoding='utf-8')
        self.assertIn('d8_action_bins(state_version)', src_text)
        self.assertIn('state_version=state_version', src_text)
        self.assertIn("'state_version': sv if has_rl else None", src_text)

        p_imp = np.full((QG_NY, QG_NX), 0.35, dtype=np.float32)
        d0, pm0, fa0 = d8_frame_controls([4, 0, 0, 0, 0, 0, 0], p_imp, 0, True, state_version=D8_PPO_CS_STATE)
        np.testing.assert_array_equal(d0, 0)
        np.testing.assert_array_equal(pm0, 0)
        self.assertEqual(fa0, {'alf_disable': 0, 'sao_mode': 0})

        with tempfile.TemporaryDirectory() as td:
            for sv in (D8_PPO_CS_STATE, D8_SAC_CS_STATE, D8_WM_CS_STATE):
                torch.manual_seed(99)
                m = ActorCritic(sv)
                cfg = resolve_ppo_config(sv)
                learner = make_learner(m, cfg)
                ckpt = Path(td) / f'{sv}.pt'
                bind = {'source': 'test_cs_eval', 'state_version': sv, 'ppo': asdict(cfg)}
                save_checkpoint(ckpt, m, learner, RatePrices(), 5, 40, bind, None, 20261120)
                loaded, loaded_sv, _, _ = ev.load_frozen_policy(ckpt)
                self.assertEqual(loaded_sv, sv)
                self.assertEqual(model_hash(loaded), model_hash(m))

    def test_paper_baselines_in_eval_heldout_test30(self):
        import scripts.eval_heldout_test30 as ev
        from vvcrl.controls import qg64_ortho_action

        for m in ('qpa', 'qpa_off', 'fischer_no_ilf', 'saliency_roi_qp'):
            self.assertIn(m, ev.ALL_METHODS)

        prof = Profile(frames=256)
        ep = str(Path('vvencapp').resolve())
        sp = str(Path('in.yuv').resolve())
        op = str(Path('out.266').resolve())
        base_cmd = prof.command(ep, sp, op, 120)
        qoff_cmd = ev._qpa_off_command('vvencapp', 'in.yuv', 'out.266', prof, 120)
        self.assertEqual(len(base_cmd), len(qoff_cmd))
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(base_cmd, qoff_cmd)) if a != b]
        self.assertEqual(len(diffs), 1)
        idx, old_v, new_v = diffs[0]
        self.assertEqual(base_cmd[idx - 1], '--qpa')
        self.assertEqual((old_v, new_v), ('1', '0'))

        p_imp = np.zeros((QG_NY, QG_NX), np.float32)
        p_imp[0, :4] = 1.0
        sal_d = qg64_ortho_action(p_imp, -2, 4, 1.0).reshape(QG_NY, QG_NX)
        self.assertTrue((sal_d[0, :4] == -2).all())
        self.assertTrue((sal_d[1:, :] == 4).all())
        self.assertGreaterEqual(int(sal_d.min()), -4)
        self.assertLessEqual(int(sal_d.max()), 6)

    def test_wm_cs_ablation_qp_and_qppart_contracts(self):
        import scripts.eval_heldout_test30 as ev

        expected = (
            (D8_WM_CS_QP_STATE, 60, False, False, 3),
            (D8_WM_CS_QPPART_STATE, 240, True, False, 5),
        )
        zero_actions = np.array([4, 0, 0, 0, 0, 0, 0], dtype=np.int64)
        rng = np.random.default_rng(2026)

        for sv, exp_joint, exp_part, exp_filt, lock_start in expected:
            self.assertTrue(is_d8(sv))
            self.assertTrue(is_d8_cs(sv))
            self.assertTrue(is_d8_wm(sv))
            self.assertTrue(is_d8_wm_cs(sv))
            self.assertEqual(d8_uses_partition(sv), exp_part)
            self.assertEqual(d8_uses_filter(sv), exp_filt)

            torch.manual_seed(20261120)
            m = ActorCritic(sv)
            cfg = resolve_ppo_config(sv)
            learner = make_learner(m, cfg)

            x0 = np.zeros((9, QG_NY, QG_NX), np.float32); x0[0] = 0.4; x0[6] = 1.0
            g0 = np.zeros((23,), np.float32); g0[5] = 0.5; g0[14] = 0.1
            det0 = m.act(x0, g0, deterministic=True)
            np.testing.assert_array_equal(det0['actions'], zero_actions)

            with torch.no_grad():
                xt = torch.from_numpy(x0).unsqueeze(0).repeat(8, 1, 1, 1)
                gt = torch.from_numpy(g0).unsqueeze(0).repeat(8, 1)
                ev_out = m.evaluate(xt, gt, deterministic=False)
                self.assertEqual(ev_out['joint_logits'].shape[-1], exp_joint)
                self.assertTrue((ev_out['actions'][:, lock_start:] == 0).all())

            # 16-GOP preflight update + checkpoint roundtrip + Test30 loader
            xs, gs, acts, lps, vals, rews, dones, at, aw = [], [], [], [], [], [], [], [], []
            for clip in range(4):
                used = 0.0
                for k in range(8):
                    xk = rng.uniform(0.0, 1.0, (9, QG_NY, QG_NX)).astype(np.float32); xk[6] = 1.0
                    gk = rng.uniform(-0.2, 0.2, (23,)).astype(np.float32)
                    gk[1] = k / 8.0; gk[3] = used; gk[5] = 0.5; gk[14] = 0.1; gk[18] = max(0.0, used - 1.02 * (k / 8.0))
                    o = m.act(xk, gk, deterministic=False)
                    self.assertTrue((o['actions'][lock_start:] == 0).all())
                    xs.append(xk); gs.append(gk); acts.append(o['actions'])
                    lps.append(float(o['log_prob'])); vals.append(float(o['value']))
                    rews.append(float(rng.normal(0.0, 0.4)))
                    dones.append(k == 7)
                    at.append(rng.uniform(0.0, 1.0, (QG_NY, QG_NX)).astype(np.float32))
                    aw.append(np.ones((QG_NY, QG_NX), np.float32))
                    used += 0.125
            stats = learner.update({
                'x': np.asarray(xs, np.float32), 'g': np.asarray(gs, np.float32),
                'actions': np.asarray(acts, np.int64), 'log_prob': np.asarray(lps, np.float32),
                'value': np.asarray(vals, np.float32), 'reward': np.asarray(rews, np.float32),
                'done': np.asarray(dones, bool), 'aux_target': np.asarray(at, np.float32),
                'aux_weight': np.asarray(aw, np.float32),
            })
            self.assertLessEqual(stats['replay_logprob_error'], 2e-5)
            self.assertLessEqual(stats['replay_value_error'], 2e-5)
            self.assertGreater(stats['actor_head_change'], 0.0)
            self.assertGreater(stats['policy_head_gradient_norm'], 0.0)
            self.assertTrue(residual_mechanics_ok(m, stats))
            self.assertGreater(stats['critic_head_change'], 0.0)

            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / f'{sv}.pt'
                bind = {'source': 'test_ablation', 'state_version': sv, 'ppo': asdict(cfg)}
                save_checkpoint(ckpt, m, learner, RatePrices(), 1, 32, bind, None, 20261120)
                restored = ActorCritic(sv)
                rlearner = make_learner(restored, cfg)
                load_checkpoint(ckpt, restored, rlearner, bind)
                self.assertEqual(model_hash(m), model_hash(restored))
                loaded, lsv, _, _ = ev.load_frozen_policy(ckpt)
                self.assertEqual(lsv, sv)
                self.assertEqual(model_hash(loaded), model_hash(m))


if __name__ == '__main__':
    unittest.main(verbosity=2)

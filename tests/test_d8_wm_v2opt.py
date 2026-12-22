"""Unit tests for Phase-A WM-v2 optimizations (D8_WM_V2OPT_STATE).

Verifies:
1. Asymmetric CRA-anchor In-Loop Filter protection (T0 locked to default,
   T1-T5 selectable) reducing joint actions 3x (2,160 -> 720) with
   zero change to legacy D8_WM_CS_STATE.
2. Exact numerical parity (<1e-5) of ImportanceNetV2QG64.predict_yuv_batch and
   StateBuilder 32-frame GOP caching.
3. Deterministic Cosine LR Decay keyed by update_count + save/resume parity.
4. Generalized horizon lookahead and relaxed budget margin in joint_mpc_evaluate
   across 8 / 16 / 32 GOPs.
5. End-to-end synthetic WorldModelLearner training updates cleanly with GOP-0-aware
   rate-save stripping and strict filt_lo lock.
"""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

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
    D8_PROI_LO_BINS,
    D8_WM_CS_STATE,
    D8_WM_V2OPT_COSINE_UPDATES,
    D8_WM_V2OPT_LR_MIN_MULT,
    D8_WM_V2OPT_STATE,
    FB,
    H,
    Profile,
    QG_NX,
    QG_NY,
    W,
    d8_action_bins,
    d8_filter_bins_pair,
    d8_uses_filter,
    d8_uses_partition,
    is_d8,
    is_d8_cs,
    is_d8_wm,
    is_d8_wm_cs,
    is_d8_wm_v2opt,
    is_pergop,
    resolve_ppo_config,
    resolve_reward_config,
    transitions_per_episode,
)
from vvcrl.controls import d8_frame_controls
from vvcrl.importance import ImportanceNetV2QG64, luma_local_activity_qg64
from vvcrl.model import ActorCritic, model_hash
from vvcrl.reward import RatePrices
from vvcrl.state import StateBuilder
from vvcrl.train import load_checkpoint, save_checkpoint
from vvcrl.world_model import WorldModelLearner, joint_mpc_evaluate, make_learner, wm_v2opt_lr_mult


def _make_dummy_state(rng, gop_idx, n_gops=8, u_pct=0.0):
    x = np.zeros((9, QG_NY, QG_NX), np.float32)
    x[0] = rng.uniform(0.05, 0.75, size=(QG_NY, QG_NX)).astype(np.float32)
    x[6] = 1.0
    g = np.zeros(23, np.float32)
    frames = n_gops * 32
    k = gop_idx * 32
    used = u_pct / 100.0
    g[0] = 0.0
    g[1] = k / float(frames)
    g[2] = k / float(max(frames - 1, 1))
    g[3] = used
    g[4] = 0.25
    g[5] = 0.50
    g[7] = 1.0
    g[8] = 1.0
    g[14] = 0.10
    g[18] = used - 1.02 * (k / float(frames))
    g[19] = 0.02
    g[20] = float(x[0].mean())
    g[21] = float(x[0].max())
    g[22] = float((x[0] > 0.3).mean())
    return x, g


class TestD8WMV2Opt(unittest.TestCase):
    def test_state_registration_720_actions_and_update0_parity(self):
        sv = D8_WM_V2OPT_STATE
        self.assertTrue(is_d8(sv))
        self.assertTrue(is_d8_cs(sv))
        self.assertTrue(is_d8_wm(sv))
        self.assertTrue(is_d8_wm_cs(sv))
        self.assertTrue(is_d8_wm_v2opt(sv))
        self.assertFalse(is_d8_wm_v2opt(D8_WM_CS_STATE))
        self.assertTrue(is_pergop(sv))
        self.assertTrue(d8_uses_partition(sv))
        self.assertTrue(d8_uses_filter(sv))
        self.assertEqual(transitions_per_episode(sv, Profile(frames=256)), 8)
        self.assertEqual(resolve_reward_config(sv).version, D51_REWARD)
        self.assertAlmostEqual(resolve_reward_config(sv).rate_save_coef, D5_RATE_SAVE_COEF)

        # Backwards-compatible 6-tuple API + new asymmetric filter pair helper
        self.assertEqual(d8_action_bins(sv)[5], D8_FILT_BINS)
        self.assertEqual(d8_filter_bins_pair(sv), ((0,), D8_FILT_BINS))
        self.assertEqual(d8_filter_bins_pair(D8_WM_CS_STATE), (D8_FILT_BINS, D8_FILT_BINS))

        torch.manual_seed(11)
        model = ActorCritic(sv)
        self.assertEqual(tuple(model._wm_joint_table.shape), (720, 7))
        self.assertEqual(len(model._wm_prior_logp), 720)
        # filt_lo must only have index 0
        self.assertTrue((model._wm_joint_table[:, 5] == 0).all())
        self.assertEqual(set(model._wm_joint_table[:, 6].tolist()), {0, 1, 2})

        # Update-0 deterministic action is neutral VVenC default
        rng = np.random.default_rng(11)
        x, g = _make_dummy_state(rng, 0)
        out = model.act(x, g, deterministic=True)
        a = out['actions']
        self.assertEqual(D8_CS_ROI_LO_BINS[int(a[0])], 0)
        self.assertEqual(D8_CS_BG_LO_BINS[int(a[1])], 0)
        self.assertEqual(D8_CS_BG_HI_BINS[int(a[2])], 0)
        self.assertEqual(D8_PROI_LO_BINS[int(a[3])], 0)
        self.assertEqual(D8_PBG_HI_BINS[int(a[4])], 0)
        self.assertEqual(int(a[5]), 0)
        self.assertEqual(int(a[6]), 0)
        delta, part, filt = d8_frame_controls(a, x[0], 0, True, state_version=sv)
        self.assertTrue(np.all(delta == 0))
        self.assertTrue(np.all(part == 0))
        self.assertEqual(filt, {'alf_disable': 0, 'sao_mode': 0})

    def test_asymmetric_reference_filter_protection_vs_legacy(self):
        p_imp = np.full((QG_NY, QG_NX), 0.5, np.float32)
        actions_v2 = np.array([1, 2, 1, 1, 1, 0, 2], dtype=np.int64)  # f_lo=0, f_hi=2 (alf_sao_off)
        # T0 CRA anchor MUST keep default ILF
        _, _, filt_t0 = d8_frame_controls(actions_v2, p_imp, 0, True, state_version=D8_WM_V2OPT_STATE)
        self.assertEqual(filt_t0, {'alf_disable': 0, 'sao_mode': 0})
        # T1..T5 (including ref T1/T2) receive selectable f_hi=2 (alf_sao_off)
        for t_layer, is_ref in ((1, True), (2, True), (2, False), (3, True), (4, False), (5, False)):
            _, _, filt = d8_frame_controls(actions_v2, p_imp, t_layer, is_ref, state_version=D8_WM_V2OPT_STATE)
            self.assertEqual(filt, {'alf_disable': 1, 'sao_mode': 2}, f'Failed on T{t_layer} ref={is_ref}')

        # QP/Partition tier split MUST still separate T0..T2 (ref) vs T3..T5 / non-ref
        d_lo, pm_lo, _ = d8_frame_controls(actions_v2, p_imp, 2, True, state_version=D8_WM_V2OPT_STATE)
        d_hi, pm_hi, _ = d8_frame_controls(actions_v2, p_imp, 2, False, state_version=D8_WM_V2OPT_STATE)
        self.assertFalse(np.array_equal(d_lo, d_hi))
        self.assertFalse(np.array_equal(pm_lo, pm_hi))

        # Legacy D8_WM_CS_STATE MUST remain unchanged (split at T0 vs T1..T5)
        actions_leg = np.array([1, 2, 1, 1, 1, 0, 2], dtype=np.int64)
        _, _, f_t0 = d8_frame_controls(actions_leg, p_imp, 0, True, state_version=D8_WM_CS_STATE)
        _, _, f_t1 = d8_frame_controls(actions_leg, p_imp, 1, True, state_version=D8_WM_CS_STATE)
        self.assertEqual(f_t0, {'alf_disable': 0, 'sao_mode': 0})
        self.assertEqual(f_t1, {'alf_disable': 1, 'sao_mode': 2})

    def test_importance_batch_and_state_gop_cache_parity(self):
        torch.manual_seed(23)
        imp = ImportanceNetV2QG64().eval()
        rng = np.random.default_rng(23)
        frames_total = 40
        yuv_data = rng.integers(16, 235, size=(frames_total, FB), dtype=np.uint8)

        # Direct predict_yuv vs predict_yuv_batch parity
        single = np.stack([
            imp.predict_yuv(
                yuv_data[i],
                yuv_data[i - 1, :W * H] if i > 0 else None,
                luma_local_activity_qg64(yuv_data[i, :W * H]),
            )
            for i in range(frames_total)
        ], axis=0)
        batched = imp.predict_yuv_batch(
            [yuv_data[i] for i in range(frames_total)],
            [yuv_data[i - 1, :W * H] if i > 0 else None for i in range(frames_total)],
        )
        self.assertEqual(batched.shape, single.shape)
        self.assertLess(float(np.max(np.abs(batched - single))), 1e-5)

        # StateBuilder GOP caching: 40 frames = only 2 batched calls (32 + 8)
        calls = {'count': 0}
        orig_batch = imp.predict_yuv_batch

        def spy_batch(*args, **kwargs):
            calls['count'] += 1
            return orig_batch(*args, **kwargs)

        imp.predict_yuv_batch = spy_batch
        with tempfile.TemporaryDirectory() as tmp:
            yuv_path = Path(tmp) / 'clip.yuv'
            yuv_data.tofile(yuv_path)
            sb = StateBuilder(yuv_path, None, frames_total, 120, 1.0, D8_WM_V2OPT_STATE, importance_model=imp)
            try:
                for k in range(frames_total):
                    obs = {
                        'schema': 'vvc-rl-online/1',
                        'k': k,
                        'poc': k,
                        'bits_before': k * 1000,
                        'width': W,
                        'height': H,
                        'ctu': 128,
                        'qp': np.full(12, 32, np.float32),
                        'activity': np.full(12, 10.0, np.float32),
                        'slice_type': 2 if k == 0 else 0,
                        'slice_qp': 32,
                        'temporal_layer': 0 if k % 32 == 0 else 3,
                        'reference': k % 32 == 0,
                    }
                    x, _ = sb.build(obs)
                    self.assertLess(float(np.max(np.abs(x[0] - single[k]))), 1e-5)
                    sb.advance(obs, np.zeros(QG_NY * QG_NX, np.int64), {
                        'k': k, 'poc': k, 'bits': 1000, 'bits_total': (k + 1) * 1000,
                        'winning_qp': np.full((QG_NY, QG_NX), 32.0, np.float32),
                    })
            finally:
                sb.close()
        self.assertEqual(calls['count'], 2)

    def test_cosine_lr_schedule_and_checkpoint_resume_parity(self):
        self.assertAlmostEqual(wm_v2opt_lr_mult(1), 1.0)
        self.assertAlmostEqual(wm_v2opt_lr_mult(D8_WM_V2OPT_COSINE_UPDATES), D8_WM_V2OPT_LR_MIN_MULT)
        self.assertAlmostEqual(wm_v2opt_lr_mult(D8_WM_V2OPT_COSINE_UPDATES + 5), D8_WM_V2OPT_LR_MIN_MULT)
        mults = [wm_v2opt_lr_mult(u) for u in range(1, D8_WM_V2OPT_COSINE_UPDATES + 1)]
        for a, b in zip(mults, mults[1:]):
            self.assertGreaterEqual(a, b)

        torch.manual_seed(31)
        model = ActorCritic(D8_WM_V2OPT_STATE)
        cfg = resolve_ppo_config(D8_WM_V2OPT_STATE)
        learner = make_learner(model, cfg)
        self.assertIsInstance(learner, WorldModelLearner)

        # Build 1 synthetic clip (8 GOPs)
        rng = np.random.default_rng(31)
        xs, gs, acts, lps, vals, rews, dones, at, aw = [], [], [], [], [], [], [], [], []
        u = 0.0
        for g_idx in range(8):
            x, g = _make_dummy_state(rng, g_idx, u_pct=u)
            out = model.act(x, g, deterministic=False)
            du = 16.5 if g_idx == 0 else 11.6
            u += du
            xs.append(x); gs.append(g); acts.append(out['actions'])
            lps.append(float(out['log_prob'])); vals.append(float(out['value']))
            rews.append(float(rng.normal(0.0, 0.2))); dones.append(g_idx == 7)
            at.append(np.full((QG_NY, QG_NX), 0.5, np.float32))
            aw.append(np.ones((QG_NY, QG_NX), np.float32))
        batch = {
            'x': np.asarray(xs), 'g': np.asarray(gs), 'actions': np.asarray(acts),
            'log_prob': np.asarray(lps, np.float32), 'value': np.asarray(vals, np.float32),
            'reward': np.asarray(rews, np.float32), 'done': np.asarray(dones, bool),
            'aux_target': np.asarray(at, np.float32), 'aux_weight': np.asarray(aw, np.float32),
        }

        s1 = learner.update(batch)
        self.assertAlmostEqual(s1['wm_lr_mult'], 1.0)
        s2 = learner.update(batch)
        self.assertLess(s2['wm_lr_mult'], s1['wm_lr_mult'])
        self.assertAlmostEqual(s2['wm_lr_mult'], wm_v2opt_lr_mult(2))
        self.assertAlmostEqual(learner.optimizer.param_groups[1]['lr'], cfg.learning_rate * wm_v2opt_lr_mult(2), places=8)

        # Save / resume checkpoint exact parity
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / 'latest.pt'
            bind = {'state_version': D8_WM_V2OPT_STATE, 'ppo': asdict(cfg)}
            save_checkpoint(ckpt_p, model, learner, RatePrices(), 2, 16, bind, None, 31)
            mh_before = model_hash(model)
            m2 = ActorCritic(D8_WM_V2OPT_STATE)
            l2 = make_learner(m2, cfg)
            load_checkpoint(ckpt_p, m2, l2, bind)
            self.assertEqual(model_hash(m2), mh_before)
            self.assertEqual(l2.update_count, 2)
            self.assertEqual(len(l2.buffer), len(learner.buffer))
            rng_state = torch.get_rng_state()
            s3_orig = learner.update(batch)
            torch.set_rng_state(rng_state)
            s3_res = l2.update(batch)
            self.assertAlmostEqual(s3_orig['wm_lr_mult'], s3_res['wm_lr_mult'], places=10)
            self.assertAlmostEqual(s3_orig['wm_loss'], s3_res['wm_loss'], places=5)

    def test_generalized_horizon_across_clip_lengths(self):
        torch.manual_seed(41)
        model = ActorCritic(D8_WM_V2OPT_STATE)
        rng = np.random.default_rng(41)
        for n_gops in (8, 16, 32):
            x, g = _make_dummy_state(rng, n_gops // 2, n_gops=n_gops, u_pct=50.0)
            xt = torch.from_numpy(x).unsqueeze(0)
            gt = torch.from_numpy(g).unsqueeze(0)
            jl, lm, qm, qs, flip = joint_mpc_evaluate(
                model.wm_ensemble, xt, gt, model.wm_confidence, model._wm_prior_logp,
                wm_prior_weight=model.wm_prior_weight,
                video_calibrated_lookahead=True,
                rd_lagrangian=True,
                generalized_horizon=True,
                gop_frac=1.0 / float(n_gops),
            )
            self.assertEqual(tuple(jl.shape), (1, 720))
            self.assertTrue(torch.isfinite(jl).all())
            self.assertTrue(torch.isfinite(qm).all())
            self.assertTrue(torch.isfinite(qs).all())
            self.assertTrue(0.0 <= flip <= 1.0)
            self.assertEqual(tuple(lm['filt_lo'].shape), (1, 1))
            self.assertEqual(tuple(lm['filt_hi'].shape), (1, 3))

        # Verify exact match between generalized_horizon=True (gop_frac=1/8) and legacy at n_gops=8
        x8, g8 = _make_dummy_state(rng, 3, n_gops=8, u_pct=42.0)
        xt8, gt8 = torch.from_numpy(x8).unsqueeze(0), torch.from_numpy(g8).unsqueeze(0)
        jl_leg, _, qm_leg, _, _ = joint_mpc_evaluate(
            model.wm_ensemble, xt8, gt8, model.wm_confidence, model._wm_prior_logp,
            wm_prior_weight=model.wm_prior_weight, video_calibrated_lookahead=True, rd_lagrangian=True,
            relaxed_budget_margin=False, generalized_horizon=False,
        )
        jl_gen, _, qm_gen, _, _ = joint_mpc_evaluate(
            model.wm_ensemble, xt8, gt8, model.wm_confidence, model._wm_prior_logp,
            wm_prior_weight=model.wm_prior_weight, video_calibrated_lookahead=True, rd_lagrangian=True,
            relaxed_budget_margin=False, generalized_horizon=True, gop_frac=0.125,
        )
        self.assertTrue(torch.allclose(jl_leg, jl_gen, atol=1e-6))
        self.assertTrue(torch.allclose(qm_leg, qm_gen, atol=1e-6))

    def test_relaxed_budget_margin_reduces_underspend_penalty(self):
        class _StubMember:
            def __init__(self, du_val, u0_val=11.6, dr_val=0.10):
                self.head_specs = [('h', (0, 1))]
                self.dims = (2,)
                self._du = torch.tensor([[0.0, du_val]], dtype=torch.float32)
                self._u0 = torch.tensor([u0_val], dtype=torch.float32)
                self._dr = torch.tensor([[0.0, dr_val]], dtype=torch.float32)
            def predict_all_joint(self, x, g):
                return self._u0, self._du, self._dr

        prior = torch.zeros(2, dtype=torch.float32)
        x_dummy = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
        # Last GOP (7/8): cumulative usage u_t = 87.4% -> u0=11.6% lands at 99.0%
        # Action 1 adds du = +1.5% -> lands at 100.5% (below 101.5% relaxed cap, above 100.0% strict cap)
        g_last = torch.zeros((1, 23), dtype=torch.float32)
        g_last[0, 1] = 7.0 / 8.0
        g_last[0, 3] = 0.874
        g_last[0, 14] = 0.10  # price = 1.0
        ens = [_StubMember(du_val=1.5, u0_val=11.6, dr_val=0.10)]
        _, _, q_strict, _, _ = joint_mpc_evaluate(
            ens, x_dummy, g_last, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True,
            relaxed_budget_margin=False, generalized_horizon=True, gop_frac=0.125,
        )
        _, _, q_relax, _, _ = joint_mpc_evaluate(
            ens, x_dummy, g_last, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True,
            relaxed_budget_margin=True, generalized_horizon=True, gop_frac=0.125,
        )
        self.assertGreater(float(q_relax[0, 1]), float(q_strict[0, 1]))
        # Overshoot past 102.0% must still be penalized sharply under relaxed margin
        ens_over = [_StubMember(du_val=4.0, u0_val=11.6, dr_val=0.10)]  # lands at 103.0%
        _, _, q_over, _, _ = joint_mpc_evaluate(
            ens_over, x_dummy, g_last, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True,
            relaxed_budget_margin=True, generalized_horizon=True, gop_frac=0.125,
        )
        self.assertLess(float(q_over[0, 1]), 0.0)

    def test_gop0_aware_rate_save_stripping(self):
        torch.manual_seed(53)
        m_v2 = ActorCritic(D8_WM_V2OPT_STATE)
        l_v2 = make_learner(m_v2)
        m_cs = ActorCritic(D8_WM_CS_STATE)
        l_cs = make_learner(m_cs)
        g = torch.zeros((2, 23), dtype=torch.float32)
        g[0, 1] = 0.0   # GOP 0 -> nominal 16.5%
        g[1, 1] = 0.5   # GOP 4 -> nominal 11.6%
        tu = torch.tensor([16.5, 11.6], dtype=torch.float32)
        tr = torch.tensor([0.0, 0.0], dtype=torch.float32)
        # V2opt strips rate-save cleanly to exact 0.0 on nominal GOPs
        stripped_v2 = l_v2._strip_rate_save(g, tu, tr)
        self.assertTrue(torch.allclose(stripped_v2, torch.zeros(2), atol=1e-6))
        # Legacy CS keeps 12.5% constant unchanged
        stripped_cs = l_cs._strip_rate_save(g, tu, tr)
        expected_cs = D5_RATE_SAVE_COEF * (tu - 12.5)
        self.assertTrue(torch.allclose(stripped_cs, expected_cs, atol=1e-6))

    def test_sanitize_pred_boxes_filters_degenerate_and_passes_coco_ap(self):
        from scripts.eval_heldout_test30 import _sanitize_pred_boxes
        from vvcrl.metrics import coco_ap

        raw_boxes = [
            [10.0, 20.0, 50.0, 60.0, 0.85],          # valid
            [100.0, 50.0, 100.0, 80.0, 0.01],        # zero width
            [100.0, 50.0, 120.0, 50.0, 0.01],        # zero height
            [120.0, 50.0, 100.0, 80.0, 0.02],        # inverted x
            [100.0, 80.0, 120.0, 50.0, 0.02],        # inverted y
            [10.0, float('nan'), 40.0, 50.0, 0.5],   # NaN coord
            [10.0, 20.0, 40.0, 50.0, float('inf')],  # Inf score
            [10.0, 20.0, 40.0, 50.0, -0.01],         # score < 0
            [10.0, 20.0, 40.0, 50.0, 1.01],          # score > 1
            [200.0, 100.0, 200.5, 100.5, 0.001],     # valid tiny box
        ]
        cleaned = _sanitize_pred_boxes(raw_boxes)
        self.assertEqual(cleaned, [
            [10.0, 20.0, 50.0, 60.0, 0.85],
            [200.0, 100.0, 200.5, 100.5, 0.001],
        ])
        gt_frames = [{'image_id': 1, 'boxes': [[10.0, 20.0, 50.0, 60.0]]}]
        preds = [{'image_id': 1, 'boxes': cleaned}]
        res = coco_ap(gt_frames, preds)
        self.assertAlmostEqual(res['ap50_95'], 1.0, places=5)


if __name__ == '__main__':
    unittest.main()

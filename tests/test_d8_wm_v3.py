"""Unit tests for WM-v3b (D8_WM_V3_STATE = 'd8-wm-mpc-v3-pergop-3act-v1').

Verifies:
1. State registration, 360 joint actions (p_bg locked to 0, p_roi in (0, 1)),
   Upd-0 neutral parity, and zero changes to legacy D8_WM_CS_STATE and
   D8_WM_V2OPT_STATE.
2. Unified T0..T5 per-GOP filter decoding (f_hi applied on every temporal layer).
3. Partition semantics on WM-v3b (p_bg=0 always on T3..T5; p_roi=1 unlocks ROI
   on T0..T2 ref).
4. Calibrated WM-v3b MPC (lam_bd in [0.010, 0.024], c_end_eff = c_end - 1.0,
   beta=0.50) balances ROI investment against background savings while keeping
   a tighter cap margin than v2Opt-b (c_end - 0.5).
5. Exact numerical parity (<1e-5) of vectorized ImportanceNetV2QG64.predict_yuv_batch
   and StateBuilder _pool_qg64 vs single-frame predict_yuv and pool.
6. End-to-end synthetic WorldModelLearner update + save/resume parity (mlp_wd=1e-2,
   Cosine LR, GOP-0 16.5% rate-save stripping, rollout_u_r2).
"""
import tempfile
import unittest
from pathlib import Path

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
    D8_V3_BG_THRESH,
    D8_V3_PBG_HI_BINS,
    D8_WM_CS_STATE,
    D8_WM_MLP_WEIGHT_DECAY,
    D8_WM_V2OPT_COSINE_UPDATES,
    D8_WM_V2OPT_LR_MIN_MULT,
    D8_WM_V2OPT_STATE,
    D8_WM_V3_MLP_WEIGHT_DECAY,
    D8_WM_V3_ILF_STATE,
    D8_WM_V3_PART_STATE,
    D8_WM_V3_QPILF_STATE,
    D8_WM_V3_STATE,
    D8_WM_V3_UNCERTAINTY_BETA,
    FB,
    H,
    QG_N,
    QG_NX,
    QG_NY,
    QG_SIZE,
    W,
    d8_action_bins,
    d8_filter_bins_pair,
    d8_uses_filter,
    d8_uses_partition,
    is_d8_wm_cs,
    is_d8_wm_v2opt,
    is_d8_wm_v2opt_or_v3,
    is_d8_wm_v3,
)
from vvcrl.controls import d8_frame_controls
from vvcrl.importance import ImportanceNetV2QG64, luma_local_activity_qg64
from vvcrl.model import ActorCritic
from vvcrl.ppo import residual_mechanics_ok
from vvcrl.state import StateBuilder, _pool_qg64, pool
from vvcrl.world_model import joint_mpc_evaluate, make_learner, wm_v2opt_lr_mult


def _make_synthetic_clip(path: Path, frames: int = 32, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.integers(16, 235, size=(frames, FB), dtype=np.uint8)
    arr.tofile(path)
    return arr


class TestD8WMV3(unittest.TestCase):
    def test_registration_720_actions_and_legacy_isolation(self):
        self.assertTrue(is_d8_wm_v3(D8_WM_V3_STATE))
        self.assertFalse(is_d8_wm_v2opt(D8_WM_V3_STATE))
        self.assertTrue(is_d8_wm_v2opt_or_v3(D8_WM_V3_STATE))
        self.assertTrue(is_d8_wm_v2opt_or_v3(D8_WM_V2OPT_STATE))
        self.assertFalse(is_d8_wm_v3(D8_WM_V2OPT_STATE))
        self.assertFalse(is_d8_wm_v3(D8_WM_CS_STATE))

        bins_v3 = d8_action_bins(D8_WM_V3_STATE)
        self.assertEqual(bins_v3, (
            D8_CS_ROI_LO_BINS,
            D8_CS_BG_LO_BINS,
            D8_CS_BG_HI_BINS,
            D8_PROI_LO_BINS,
            D8_V3_PBG_HI_BINS,
            D8_FILT_BINS,
        ))
        self.assertEqual(D8_V3_PBG_HI_BINS, (0,))
        self.assertEqual(d8_filter_bins_pair(D8_WM_V3_STATE), ((0,), D8_FILT_BINS))
        # Legacy CS and V2Opt retain p_bg=(0, 2)
        self.assertEqual(d8_action_bins(D8_WM_CS_STATE)[4], D8_PBG_HI_BINS)
        self.assertEqual(d8_action_bins(D8_WM_V2OPT_STATE)[4], D8_PBG_HI_BINS)

        m_v3 = ActorCritic(D8_WM_V3_STATE)
        self.assertEqual(m_v3._wm_joint_table.shape, (360, 7))
        self.assertAlmostEqual(D8_WM_V3_UNCERTAINTY_BETA, 0.50, places=8)
        self.assertAlmostEqual(D8_WM_V3_MLP_WEIGHT_DECAY, 1e-2, places=8)
        # Update-0 deterministic neutral parity
        x = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
        g = torch.zeros((1, 23), dtype=torch.float32)
        out = m_v3.act(x[0], g[0], deterministic=True)
        d, pm, fa = d8_frame_controls(out['actions'], x[0, 0], temporal_layer=0, reference=True, state_version=D8_WM_V3_STATE)
        self.assertTrue(np.all(d == 0))
        self.assertTrue(np.all(pm == 0))
        self.assertEqual(fa, {'alf_disable': 0, 'sao_mode': 0})

    def test_unified_t0_to_t5_filter_decoding(self):
        p_imp = np.full((QG_NY, QG_NX), 0.1, dtype=np.float32)
        # f_hi=1 (alf_off), f_hi=2 (alf_sao_off) must apply on T0..T5 identically
        for fh_idx, expected in ((0, {'alf_disable': 0, 'sao_mode': 0}),
                                 (1, {'alf_disable': 1, 'sao_mode': 0}),
                                 (2, {'alf_disable': 1, 'sao_mode': 2})):
            actions = np.array([4, 0, 0, 0, 0, 0, fh_idx], dtype=np.int64)
            for t in range(6):
                _, _, fa_v3 = d8_frame_controls(actions, p_imp, temporal_layer=t, reference=(t <= 2), state_version=D8_WM_V3_STATE)
                self.assertEqual(fa_v3, expected, f'WM-v3 failed unified filter at T{t}')
            # V2Opt must STILL lock T0 to default
            _, _, fa_v2_t0 = d8_frame_controls(actions, p_imp, temporal_layer=0, reference=True, state_version=D8_WM_V2OPT_STATE)
            self.assertEqual(fa_v2_t0, {'alf_disable': 0, 'sao_mode': 0})

    def test_physics_coupled_partition_gate_and_guard_band(self):
        # Construct map with values in all 3 zones: <0.15, [0.15, 0.35), >=0.35
        p_imp = np.full((QG_NY, QG_NX), 0.20, dtype=np.float32)
        p_imp[0, :4] = 0.05   # pure background (< 0.15)
        p_imp[2, :4] = 0.80   # ROI (>= 0.35)
        # In WM-v3b, p_bg is locked to (0,) -> T3..T5 partition modes are always 0
        a_hi = np.array([4, 0, 1, 0, 0, 0, 0], dtype=np.int64)
        _, pm_hi, _ = d8_frame_controls(a_hi, p_imp, temporal_layer=3, reference=False, state_version=D8_WM_V3_STATE)
        self.assertTrue(np.all(pm_hi == 0))
        self.assertEqual(D8_V3_BG_THRESH, 0.15)
        # lo tier (T0..T2 ref): p_roi=1 still unlocks ROI cleanly (-1) while leaving BG untouched (0)
        a_roi = np.array([1, 2, 1, 1, 0, 0, 0], dtype=np.int64)
        _, pm_lo, _ = d8_frame_controls(a_roi, p_imp, temporal_layer=1, reference=True, state_version=D8_WM_V3_STATE)
        pm_lo_2d = pm_lo.reshape(QG_NY, QG_NX)
        self.assertTrue(np.all(pm_lo_2d[2, :4] == -1))
        self.assertTrue(np.all(pm_lo_2d[0, :4] == 0))
        self.assertTrue(np.all(pm_lo_2d[0, 4:] == 0))

    def test_calibrated_v3_mpc_prefers_bg_saving_over_bg_zero(self):
        class _StubMember:
            def __init__(self, du_vec, dr_vec, u0_val=11.6):
                self.head_specs = [('h', (0, 1, 2))]
                self.dims = (3,)
                self._u0 = torch.tensor([u0_val], dtype=torch.float32)
                self._du = torch.tensor([du_vec], dtype=torch.float32)
                self._dr = torch.tensor([dr_vec], dtype=torch.float32)

            def predict_all_joint(self, x, g):
                return self._u0, self._du, self._dr

        prior = torch.zeros(3, dtype=torch.float32)
        x = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
        # Action 0: bg_hi=0 (baseline du=0, dr=0)
        # Action 1: bg_hi=6 (saves 1.0% bit, costs 0.008 AP -> ratio 0.008 < lam_lo 0.010)
        # Action 2: roi_lo=-3 (spends 1.0% bit, gains 0.038 AP -> ratio 0.038 > lam_hi 0.024)
        ens = [_StubMember([0.0, -1.0, +1.0], [0.0, -0.008, +0.038])]
        for log_r in (np.log(50 / 120), np.log(120 / 120), np.log(200 / 120)):
            g = torch.zeros((1, 23), dtype=torch.float32)
            g[0, 0] = float(log_r)
            g[0, 1] = 0.5
            g[0, 3] = 0.50
            g[0, 14] = 0.10
            _, _, q_v3, _, _ = joint_mpc_evaluate(
                ens, x, g, 1.0, prior,
                video_calibrated_lookahead=True, rd_lagrangian=True,
                calibrated_v3_rd=True, generalized_horizon=True,
                beta=D8_WM_V3_UNCERTAINTY_BETA,
            )
            # Both bg_hi=6 (action 1) and roi_lo=-3 (action 2) MUST beat baseline 0 across ALL rates 50k..200k!
            self.assertGreater(float(q_v3[0, 1]), float(q_v3[0, 0]), f'bg_hi=6 lost to 0 at log_r={log_r}')
            self.assertGreater(float(q_v3[0, 2]), float(q_v3[0, 0]), f'roi_lo=-3 lost to 0 at log_r={log_r}')
        # Verify strict margin c_end - 1.0 (101.0%) penalizes overspend vs v2opt-b (c_end - 0.5 = 101.5%)
        ens_over = [_StubMember([0.0, 2.5, 0.0], [0.0, 0.05, 0.0], u0_val=11.6)]
        g_last = torch.zeros((1, 23), dtype=torch.float32)
        g_last[0, 1] = 7.0 / 8.0
        g_last[0, 3] = 0.874  # 87.4 + 11.6 = 99.0% base; +2.5% = 101.5% (above 101.0% v3b cap, at 101.5% v2opt-b cap)
        g_last[0, 14] = 0.10
        _, _, q_v2_last, _, _ = joint_mpc_evaluate(
            ens_over, x, g_last, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True,
            relaxed_budget_margin=True, generalized_horizon=True,
        )
        _, _, q_v3_last, _, _ = joint_mpc_evaluate(
            ens_over, x, g_last, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True,
            calibrated_v3_rd=True, generalized_horizon=True,
        )
        self.assertLess(float(q_v3_last[0, 1]), float(q_v2_last[0, 1]))

    def test_vectorized_importance_batch_and_pool_parity(self):
        torch.manual_seed(11)
        imp = ImportanceNetV2QG64().eval()
        rng = np.random.default_rng(19)
        raw = rng.integers(16, 235, size=(12, FB), dtype=np.uint8)
        prevs = [raw[i - 1, :W * H] if i > 0 else None for i in range(12)]
        batched = imp.predict_yuv_batch(raw, prevs)
        singles = np.stack([imp.predict_yuv(raw[i], prevs[i]) for i in range(12)], axis=0)
        max_diff = float(np.max(np.abs(batched - singles)))
        self.assertLess(max_diff, 1e-5, f'predict_yuv_batch parity drift={max_diff}')

        # Also verify luma-only fallback parity
        luma_only = [raw[i, :W * H] for i in range(4)]
        b_luma = imp.predict_yuv_batch(luma_only, [None] * 4)
        s_luma = np.stack([imp.predict_yuv(luma_only[i], None) for i in range(4)], axis=0)
        self.assertLess(float(np.max(np.abs(b_luma - s_luma))), 1e-5)

        # Verify vectorized _pool_qg64 matches pool(..., QG_SIZE) identically
        img = rng.random((H, W), dtype=np.float32)
        self.assertLess(float(np.max(np.abs(_pool_qg64(img) - pool(img, QG_SIZE)))), 1e-6)

        # Verify StateBuilder works cleanly with cached areas and GOP cache
        with tempfile.TemporaryDirectory() as td:
            yuv = Path(td) / 'clip.yuv'
            _make_synthetic_clip(yuv, frames=32, seed=23)
            sb = StateBuilder(yuv, None, 32, 120, 1.0, D8_WM_V3_STATE, importance_model=imp)
            ev0 = {
                'schema': 'vvc-rl-online/1', 'k': 0, 'poc': 0, 'bits_before': 0,
                'width': W, 'height': H, 'ctu': 128, 'qp': np.full(12, 32.0, np.float32),
                'activity': np.full(12, 100.0, np.float32), 'slice_qp': 32.0,
                'slice_type': 2, 'temporal_layer': 0, 'reference': True,
            }
            x0, g0 = sb.build(ev0)
            self.assertEqual(x0.shape, (9, QG_NY, QG_NX))
            self.assertEqual(g0.shape, (23,))
            self.assertLess(float(np.max(np.abs(x0[0] - singles[0]))), 1.0)
            self.assertIn(31, sb._imp_gop_cache)
            sb.close()

    def test_learner_mlp_wd_cosine_lr_gop0_stripping_and_update(self):
        torch.manual_seed(77)
        m_v3 = ActorCritic(D8_WM_V3_STATE)
        l_v3 = make_learner(m_v3)
        mlp_pg = [pg for pg in l_v3.optimizer.param_groups if pg['name'] == 'wm_mlp'][0]
        self.assertAlmostEqual(mlp_pg['weight_decay'], D8_WM_V3_MLP_WEIGHT_DECAY, places=8)

        m_v2 = ActorCritic(D8_WM_V2OPT_STATE)
        l_v2 = make_learner(m_v2)
        mlp_pg_v2 = [pg for pg in l_v2.optimizer.param_groups if pg['name'] == 'wm_mlp'][0]
        self.assertAlmostEqual(mlp_pg_v2['weight_decay'], D8_WM_MLP_WEIGHT_DECAY, places=8)

        # GOP-0-aware rate-save stripping
        g = torch.zeros((2, 23), dtype=torch.float32)
        g[0, 1] = 0.0
        g[1, 1] = 0.5
        tu = torch.tensor([16.5, 11.6], dtype=torch.float32)
        tr = torch.tensor([0.0, 0.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(l_v3._strip_rate_save(g, tu, tr), torch.zeros(2), atol=1e-6))

        # Synthetic 1-clip update (8 GOPs) + save/resume parity
        n = 8
        xs = np.random.randn(n, 9, QG_NY, QG_NX).astype(np.float32)
        xs[:, 0] = np.clip(xs[:, 0] * 0.2 + 0.3, 0.0, 1.0)
        xs[:, 6] = 1.0
        gs = np.zeros((n, 23), dtype=np.float32)
        gs[:, 1] = np.arange(n, dtype=np.float32) / float(n)
        gs[:, 3] = np.linspace(0.0, 0.85, n, dtype=np.float32)
        gs[:, 14] = 0.10
        acts = np.zeros((n, 7), dtype=np.int64)
        lps = np.zeros(n, dtype=np.float32)
        vals = np.zeros(n, dtype=np.float32)
        with torch.no_grad():
            ev = m_v3.evaluate(torch.from_numpy(xs), torch.from_numpy(gs), torch.from_numpy(acts))
            lps = ev['log_prob'].numpy()
            vals = ev['value'].numpy()
        done = np.zeros(n, dtype=bool)
        done[-1] = True
        batch = {
            'x': xs, 'g': gs, 'actions': acts, 'log_prob': lps, 'value': vals,
            'reward': np.full(n, 0.05, dtype=np.float32), 'done': done,
            'aux_target': np.full((n, QG_NY, QG_NX), 0.5, dtype=np.float32),
            'aux_weight': np.ones((n, QG_NY, QG_NX), dtype=np.float32),
        }
        stats = l_v3.update(batch)
        self.assertIn('wm_lr_mult', stats)
        self.assertIn('wm_rollout_u_r2', stats)
        self.assertAlmostEqual(stats['wm_lr_mult'], wm_v2opt_lr_mult(1), places=6)

        # Resume parity check
        extra = l_v3.extra_state_dict()
        m_res = ActorCritic(D8_WM_V3_STATE)
        m_res.load_state_dict(m_v3.state_dict())
        l_res = make_learner(m_res)
        l_res.load_extra_state_dict(extra)
        self.assertEqual(l_res.update_count, 1)
        self.assertEqual(len(l_res.buffer), n)

    def test_v3_ablation_states_part_ilf_qpilf(self):
        specs = (
            (D8_WM_V3_PART_STATE, 2, True, False, ((0,), (0,))),
            (D8_WM_V3_ILF_STATE, 3, False, True, ((0,), D8_FILT_BINS)),
            (D8_WM_V3_QPILF_STATE, 180, False, True, ((0,), D8_FILT_BINS)),
        )
        p_imp = np.full((QG_NY, QG_NX), 0.10, dtype=np.float32)
        p_imp[2, :4] = 0.80  # ROI >= 0.35

        for sv, exp_n, exp_part, exp_filt, exp_fp in specs:
            self.assertTrue(is_d8_wm_v3(sv))
            self.assertTrue(is_d8_wm_cs(sv))
            self.assertTrue(is_d8_wm_v2opt_or_v3(sv))
            self.assertFalse(is_d8_wm_v2opt(sv))
            self.assertEqual(d8_uses_partition(sv), exp_part)
            self.assertEqual(d8_uses_filter(sv), exp_filt)
            self.assertEqual(d8_filter_bins_pair(sv), exp_fp)

            torch.manual_seed(101)
            m = ActorCritic(sv)
            self.assertEqual(m._wm_joint_table.shape, (exp_n, 7))

            # Update-0 neutral Cold-Start parity
            x0 = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
            g0 = torch.zeros((1, 23), dtype=torch.float32)
            out0 = m.act(x0[0], g0[0], deterministic=True)
            d0, pm0, fa0 = d8_frame_controls(out0['actions'], x0[0, 0], temporal_layer=0, reference=True, state_version=sv)
            self.assertTrue(np.all(d0 == 0))
            self.assertTrue(np.all(pm0 == 0))
            self.assertEqual(fa0, {'alf_disable': 0, 'sao_mode': 0})

            # Active control decoding check
            if sv == D8_WM_V3_PART_STATE:
                act = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.int64)
                d, pm, fa = d8_frame_controls(act, p_imp, temporal_layer=1, reference=True, state_version=sv)
                self.assertTrue(np.all(d == 0))
                pm_2d = pm.reshape(QG_NY, QG_NX)
                self.assertTrue(np.all(pm_2d[2, :4] == -1))
                self.assertTrue(np.all(pm_2d[0, :] == 0))
                self.assertEqual(fa, {'alf_disable': 0, 'sao_mode': 0})
            elif sv == D8_WM_V3_ILF_STATE:
                for fh_idx, exp_fa in ((1, {'alf_disable': 1, 'sao_mode': 0}), (2, {'alf_disable': 1, 'sao_mode': 2})):
                    act = np.array([0, 0, 0, 0, 0, 0, fh_idx], dtype=np.int64)
                    for t in range(6):
                        d, pm, fa = d8_frame_controls(act, p_imp, temporal_layer=t, reference=(t <= 2), state_version=sv)
                        self.assertTrue(np.all(d == 0))
                        self.assertTrue(np.all(pm == 0))
                        self.assertEqual(fa, exp_fa)
            else:  # D8_WM_V3_QPILF_STATE: roi_lo=-4 (idx 0), bg_lo=4 (idx 2), bg_hi=3 (idx 1), filt_hi=1
                act = np.array([0, 2, 1, 0, 0, 0, 1], dtype=np.int64)
                for t in range(6):
                    d, pm, fa = d8_frame_controls(act, p_imp, temporal_layer=t, reference=(t <= 2), state_version=sv)
                    self.assertTrue(np.any(d != 0))
                    self.assertTrue(np.all(pm == 0))
                    self.assertEqual(fa, {'alf_disable': 1, 'sao_mode': 0})

            # Synthetic update + residual_mechanics_ok + save/load round-trip parity
            learner = make_learner(m)
            mlp_pg = [pg for pg in learner.optimizer.param_groups if pg['name'] == 'wm_mlp'][0]
            self.assertAlmostEqual(mlp_pg['weight_decay'], D8_WM_V3_MLP_WEIGHT_DECAY, places=8)
            n = 8
            rng = np.random.default_rng(31)
            xs = rng.normal(0.0, 1.0, size=(n, 9, QG_NY, QG_NX)).astype(np.float32)
            xs[:, 0] = np.clip(xs[:, 0] * 0.2 + 0.3, 0.0, 1.0)
            xs[:, 6] = 1.0
            gs = np.zeros((n, 23), dtype=np.float32)
            gs[:, 1] = np.arange(n, dtype=np.float32) / float(n)
            gs[:, 3] = np.linspace(0.0, 0.85, n, dtype=np.float32)
            gs[:, 14] = 0.10
            acts = np.zeros((n, 7), dtype=np.int64)
            with torch.no_grad():
                ev = m.evaluate(torch.from_numpy(xs), torch.from_numpy(gs), torch.from_numpy(acts))
                lps = ev['log_prob'].numpy()
                vals = ev['value'].numpy()
            done = np.zeros(n, dtype=bool)
            done[-1] = True
            batch = {
                'x': xs, 'g': gs, 'actions': acts, 'log_prob': lps, 'value': vals,
                'reward': np.linspace(0.02, 0.08, n, dtype=np.float32), 'done': done,
                'aux_target': np.full((n, QG_NY, QG_NX), 0.5, dtype=np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), dtype=np.float32),
            }
            stats = learner.update(batch)
            self.assertGreater(stats['actor_head_change'], 0.0, sv)
            self.assertGreater(stats['policy_head_gradient_norm'], 0.0, sv)
            self.assertTrue(residual_mechanics_ok(m, stats), f'residual_mechanics_ok failed for {sv}')

            # Round-trip reload parity
            extra = learner.extra_state_dict()
            m2 = ActorCritic(sv)
            m2.load_state_dict(m.state_dict())
            l2 = make_learner(m2)
            l2.load_extra_state_dict(extra)
            self.assertEqual(l2.update_count, 1)
            self.assertEqual(len(l2.buffer), n)


if __name__ == '__main__':
    unittest.main()

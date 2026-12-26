"""Unit tests for WM-QP+ILF v2 (D8_WM_V4_QPILF_STATE = 'd8-wm-mpc-v4-qpilf-v1').

Covers:
1. State registration, 360 joint actions (5x4x3x2x3), wide QG64 flag, zero Partition,
   Update-0 neutral Cold-Start parity, and zero mutation of legacy v1/v2opt/v3 states.
2. Wide [-6, +6] QP decoding + gamma in {0.65, 1.0} monotonic effect on mid-p_imp cells.
3. Asymmetric Smart ILF (default, alf_off, asym_ilf protecting T0..T2 & reference SAO).
4. Calibrated v4 MPC (lam_bd in [0.004, 0.016], c_end_eff = c_end - 0.5) & 30-update cosine LR.
5. gt_gop_dual_ap (0.65*AP50:95 + 0.35*AP50), gt_gop_ap50_95 parity, and D8_V4_REWARD identity.
6. Balanced Val-4 selection (rd_validation_summary/better_rd_checkpoint balanced=True vs False).
7. End-to-end synthetic WorldModelLearner update, d5_head_diagnostics, residual_mechanics_ok,
   save/resume parity, and NativeProcess wide_delta validation guards.
"""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from vvcrl.config import (
    D51_REWARD,
    D8_CS_BG_HI_BINS,
    D8_CS_BG_LO_BINS,
    D8_FILT_BINS,
    D8_RATE_SAVE_COEF,
    D8_V4_AP50_WEIGHT,
    D8_V4_AP95_WEIGHT,
    D8_V4_DELTAS,
    D8_V4_FILT_NAMES,
    D8_V4_GAMMA_BINS,
    D8_V4_REWARD,
    D8_V4_REWARD_PROTOCOL,
    D8_V4_ROI_LO_BINS,
    D8_V4_TASK,
    D8_WM_CS_STATE,
    D8_WM_V2OPT_COSINE_UPDATES,
    D8_WM_V2OPT_LR_MIN_MULT,
    D8_WM_V2OPT_STATE,
    D8_WM_V3_MLP_WEIGHT_DECAY,
    D8_WM_V3_QPILF_STATE,
    D8_WM_V3_STATE,
    D8_WM_V4_COSINE_UPDATES,
    D8_WM_V4_QPILF_STATE,
    D8_WM_V4B_PAIR_SCALE,
    D8_WM_V4B_QPILF_STATE,
    D8_WM_V4B_R_SKIP_SCALE,
    D8_WM_V4B_SKIP_WEIGHT_DECAY,
    D8_WM_V4B_TRAIN_MPC_TEMP,
    D8_WM_V4B_UNCERTAINTY_BETA,
    D8_PPO_V4_QPILF_STATE,
    D8_SAC_V4_QPILF_STATE,
    D8_WM_CS_MPC_TEMP,
    D8_WM2_PAIR_SCALE,
    D8_WM2_SKIP_WEIGHT_DECAY,
    D8_WM_CS_R_SKIP_SCALE,
    Profile,
    QG_NX,
    QG_NY,
    RATES,
    RewardConfig,
    VALIDATION_SELECTION,
    canonical,
    d8_action_bins,
    d8_filter_bins_pair,
    d8_uses_filter,
    d8_uses_partition,
    is_d8_cs,
    is_d8_sac,
    is_d8_v4,
    is_d8_wm,
    is_d8_wm_cs,
    is_d8_wm_v2opt,
    is_d8_wm_v2opt_or_v3,
    is_d8_wm_v3,
    is_d8_wm_v4,
    is_d8_wm_v4b,
    resolve_ppo_config,
    resolve_reward_config,
    uses_wide_qg64,
)
from vvcrl.controls import d8_frame_controls, qg64_ortho_action
from vvcrl.engine import NativeProcess
from vvcrl.metrics import gt_gop_ap50_95, gt_gop_dual_ap
from vvcrl.model import ActorCritic
from vvcrl.ppo import PPO, d5_head_diagnostics, residual_mechanics_ok
from vvcrl.reward import clip_objective, reward
from vvcrl.sac import FactorizedDiscreteSAC
from vvcrl.validation import better_rd_checkpoint, rd_validation_summary
from vvcrl.world_model import joint_mpc_evaluate, make_learner, wm_v2opt_lr_mult


def _make_rd_rows(ap50_by_rate, ap95_by_rate, rate_mult=1.0):
    """Build valid 4-video x 5-rate RD validation rows matching validation.py contracts."""
    rows = []
    videos = ('v0', 'v1', 'v2', 'v3')
    pairs = []
    for r in RATES:
        for v in videos:
            pairs.append((v, r))
            frames = [{'image_id': 1, 'video_id': v, 'poc': 0, 'boxes': [[10, 10, 40, 40]]}]
            gt_sha = hashlib.sha256(canonical(frames).encode()).hexdigest()
            qpa_ap50 = 0.40 + 0.001 * r
            qpa_ap95 = 0.20 + 0.0005 * r
            ppo_ap50 = ap50_by_rate[r]
            ppo_ap95 = ap95_by_rate[r]
            dur = 256 / 30.0
            qpa_bits = int(round(r * 1000 * dur))
            ppo_bits = int(round(qpa_bits * rate_mult))
            ap_obj = {
                'protocol': VALIDATION_SELECTION,
                'gt_sha256': gt_sha,
                'ground_truth': frames,
                'predictions': [{'image_id': 1, 'boxes': [[10, 10, 40, 40, 0.9]]}],
                'metrics': {'ap50': ppo_ap50, 'ap50_95': ppo_ap95},
            }
            anc_obj = {
                'protocol': VALIDATION_SELECTION,
                'gt_sha256': gt_sha,
                'ground_truth': frames,
                'predictions': [{'image_id': 1, 'boxes': [[10, 10, 40, 40, 0.9]]}],
                'metrics': {'ap50': qpa_ap50, 'ap50_95': qpa_ap95},
            }
            rows.append({
                'video': v,
                'result': {
                    'split': 'val',
                    'rate': r,
                    'bits': ppo_bits,
                    'anchor_bits': qpa_bits,
                    'budget': float(qpa_bits),
                    'actual_kbps': ppo_bits / dur / 1000.0,
                    'task_retention_f1_v2': 0.80,
                    'anchor_quality': 0.80,
                    'identity': {'profile': {'frames': 256, 'fps': 30}},
                    'validation_ap': ap_obj,
                    'anchor_validation_ap': anc_obj,
                },
            })
    return rows, pairs


def _stub_coco_ap(gt, preds):
    """Deterministic stub mapping synthetic predictions back to intended AP."""
    # Never called directly here; patched per-test in test_balanced_val4_selection.
    raise AssertionError('Should be patched')


class TestD8WMV4QPILF(unittest.TestCase):
    def test_registration_360_actions_and_legacy_isolation(self):
        self.assertTrue(is_d8_v4(D8_WM_V4_QPILF_STATE))
        self.assertTrue(is_d8_wm_v4(D8_WM_V4_QPILF_STATE))
        self.assertTrue(is_d8_wm_cs(D8_WM_V4_QPILF_STATE))
        self.assertTrue(uses_wide_qg64(D8_WM_V4_QPILF_STATE))
        self.assertFalse(is_d8_wm_v3(D8_WM_V4_QPILF_STATE))
        self.assertFalse(is_d8_wm_v2opt(D8_WM_V4_QPILF_STATE))
        self.assertFalse(is_d8_wm_v2opt_or_v3(D8_WM_V4_QPILF_STATE))
        self.assertFalse(d8_uses_partition(D8_WM_V4_QPILF_STATE))
        self.assertTrue(d8_uses_filter(D8_WM_V4_QPILF_STATE))

        bins_v4 = d8_action_bins(D8_WM_V4_QPILF_STATE)
        self.assertEqual(bins_v4, (
            D8_V4_ROI_LO_BINS,
            D8_CS_BG_LO_BINS,
            D8_CS_BG_HI_BINS,
            D8_V4_GAMMA_BINS,
            (0,),
            D8_FILT_BINS,
        ))
        self.assertEqual(d8_filter_bins_pair(D8_WM_V4_QPILF_STATE), ((0,), D8_FILT_BINS))
        self.assertEqual(D8_V4_FILT_NAMES, ('default', 'alf_off', 'asym_ilf'))

        # Legacy states completely untouched
        for legacy_sv in (D8_WM_CS_STATE, D8_WM_V2OPT_STATE, D8_WM_V3_STATE, D8_WM_V3_QPILF_STATE):
            self.assertFalse(is_d8_v4(legacy_sv))
            self.assertFalse(is_d8_wm_v4(legacy_sv))
            self.assertFalse(uses_wide_qg64(legacy_sv))
        self.assertEqual(ActorCritic(D8_WM_V3_QPILF_STATE)._wm_joint_table.shape, (180, 7))
        self.assertEqual(resolve_reward_config(D8_WM_V3_QPILF_STATE).version, D51_REWARD)
        self.assertEqual(resolve_reward_config(D8_WM_V4_QPILF_STATE).version, D8_V4_REWARD)

        m = ActorCritic(D8_WM_V4_QPILF_STATE)
        self.assertEqual(m._wm_joint_table.shape, (360, 7))
        self.assertEqual(tuple(n for n, _, _, _ in m._d8_head_specs), (
            'roi_lo', 'bg_lo', 'bg_hi', 'gamma', 'pbg_hi', 'filt_lo', 'filt_hi',
        ))
        # Update-0 deterministic Cold-Start neutral parity
        x0 = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
        g0 = torch.zeros((1, 23), dtype=torch.float32)
        out0 = m.act(x0[0], g0[0], deterministic=True)
        d0, pm0, fa0 = d8_frame_controls(out0['actions'], x0[0, 0], temporal_layer=0, reference=True, state_version=D8_WM_V4_QPILF_STATE)
        self.assertTrue(np.all(d0 == 0))
        self.assertTrue(np.all(pm0 == 0))
        self.assertEqual(fa0, {'alf_disable': 0, 'sao_mode': 0})

    def test_wide_qg64_and_gamma_monotonic_decoding(self):
        p_imp = np.full((QG_NY, QG_NX), 0.40, dtype=np.float32)
        p_imp[0, :4] = 0.0
        p_imp[2, :4] = 1.0

        # roi_lo=-6 (idx 0), bg_lo=6 (idx 3), bg_hi=6 (idx 2), gamma=1.0 (idx 1)
        a_lin = np.array([0, 3, 2, 1, 0, 0, 0], dtype=np.int64)
        # Same QP bins, gamma=0.65 (idx 0)
        a_gam = np.array([0, 3, 2, 0, 0, 0, 0], dtype=np.int64)

        d_lin_lo, pm_lin, _ = d8_frame_controls(a_lin, p_imp, temporal_layer=1, reference=True, state_version=D8_WM_V4_QPILF_STATE)
        d_gam_lo, pm_gam, _ = d8_frame_controls(a_gam, p_imp, temporal_layer=1, reference=True, state_version=D8_WM_V4_QPILF_STATE)
        self.assertTrue(np.all(pm_lin == 0) and np.all(pm_gam == 0))
        # -6 MUST be realized on pure ROI (p=1.0)
        self.assertEqual(int(d_lin_lo.reshape(QG_NY, QG_NX)[2, 0]), -6)
        self.assertEqual(int(d_gam_lo.reshape(QG_NY, QG_NX)[2, 0]), -6)
        # +6 on pure BG (p=0.0)
        self.assertEqual(int(d_lin_lo.reshape(QG_NY, QG_NX)[0, 0]), 6)
        # gamma=0.65 boosts mid-p_imp (0.40^0.65=0.551 > 0.40) -> strictly lower delta on small/distant cars
        self.assertLess(int(d_gam_lo.reshape(QG_NY, QG_NX)[1, 0]), int(d_lin_lo.reshape(QG_NY, QG_NX)[1, 0]))

        # hi_tier (T3 leaf): gamma=0.65 also strictly lowers mid-p_imp delta relative to gamma=1.0
        d_lin_hi, _, _ = d8_frame_controls(a_lin, p_imp, temporal_layer=3, reference=False, state_version=D8_WM_V4_QPILF_STATE)
        d_gam_hi, _, _ = d8_frame_controls(a_gam, p_imp, temporal_layer=3, reference=False, state_version=D8_WM_V4_QPILF_STATE)
        self.assertLess(int(d_gam_hi.reshape(QG_NY, QG_NX)[1, 0]), int(d_lin_hi.reshape(QG_NY, QG_NX)[1, 0]))

        # Default qg64_ortho_action still clamps strictly to [-4, 6]
        self.assertEqual(int(qg64_ortho_action(p_imp, -6, 6, 1.0).min()), -4)
        self.assertEqual(int(qg64_ortho_action(p_imp, -6, 6, 1.0, min_delta=-6, max_delta=6).min()), -6)

    def test_asymmetric_smart_ilf_protects_reference_sao(self):
        p_imp = np.full((QG_NY, QG_NX), 0.2, dtype=np.float32)
        for t in range(6):
            is_lo = (t <= 2)
            # 0: default
            _, _, fa0 = d8_frame_controls([4, 0, 0, 1, 0, 0, 0], p_imp, t, is_lo, state_version=D8_WM_V4_QPILF_STATE)
            self.assertEqual(fa0, {'alf_disable': 0, 'sao_mode': 0})
            # 1: alf_off on all tiers
            _, _, fa1 = d8_frame_controls([4, 0, 0, 1, 0, 0, 1], p_imp, t, is_lo, state_version=D8_WM_V4_QPILF_STATE)
            self.assertEqual(fa1, {'alf_disable': 1, 'sao_mode': 0})
            # 2: asym_ilf -> SAO ON on T0..T2 & ref, SAO OFF on T3..T5 / non-ref
            _, _, fa2 = d8_frame_controls([4, 0, 0, 1, 0, 0, 2], p_imp, t, is_lo, state_version=D8_WM_V4_QPILF_STATE)
            expected_fa2 = {'alf_disable': 1, 'sao_mode': 0} if is_lo else {'alf_disable': 1, 'sao_mode': 2}
            self.assertEqual(fa2, expected_fa2)
        # Non-ref frame even at T2 gets hi-tier SAO OFF under asym_ilf
        _, _, fa_nonref = d8_frame_controls([4, 0, 0, 1, 0, 0, 2], p_imp, 2, False, state_version=D8_WM_V4_QPILF_STATE)
        self.assertEqual(fa_nonref, {'alf_disable': 1, 'sao_mode': 2})

    def test_calibrated_v4_mpc_and_cosine_30(self):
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
        # Action 0: base (du=0, dr=0); Action 1: ROI invest (+1% bit, +0.018 AP)
        # Under v3 (lam_bd@120k=0.014) -> 0.018-0.014=+0.004; under v4 (lam_bd@120k=0.008) -> +0.010 (stronger investment!)
        ens = [_StubMember([0.0, 1.0, -1.0], [0.0, 0.018, -0.010])]
        g = torch.zeros((1, 23), dtype=torch.float32)
        g[0, 1] = 0.5
        g[0, 3] = 0.45
        g[0, 14] = 0.10
        _, _, q_v3, _, _ = joint_mpc_evaluate(ens, x, g, 1.0, prior, video_calibrated_lookahead=True, rd_lagrangian=True, calibrated_v3_rd=True, generalized_horizon=True)
        _, _, q_v4, _, _ = joint_mpc_evaluate(ens, x, g, 1.0, prior, video_calibrated_lookahead=True, rd_lagrangian=True, calibrated_v4_rd=True, generalized_horizon=True)
        self.assertGreater(float(q_v4[0, 1]), float(q_v3[0, 1]))
        # c_end_eff = c_end - 0.5 (101.5%) vs v3 (101.0%)
        ens_cap = [_StubMember([0.0, 2.5, 0.0], [0.0, 0.05, 0.0], u0_val=11.6)]
        g_last = torch.zeros((1, 23), dtype=torch.float32)
        g_last[0, 1] = 7.0 / 8.0
        g_last[0, 3] = 0.874
        g_last[0, 14] = 0.10
        _, _, q_v3_last, _, _ = joint_mpc_evaluate(ens_cap, x, g_last, 1.0, prior, video_calibrated_lookahead=True, rd_lagrangian=True, calibrated_v3_rd=True, generalized_horizon=True)
        _, _, q_v4_last, _, _ = joint_mpc_evaluate(ens_cap, x, g_last, 1.0, prior, video_calibrated_lookahead=True, rd_lagrangian=True, calibrated_v4_rd=True, generalized_horizon=True)
        self.assertGreater(float(q_v4_last[0, 1]), float(q_v3_last[0, 1]))

        # Cosine LR horizons: 20 default intact, 30 for v4
        self.assertAlmostEqual(wm_v2opt_lr_mult(1, D8_WM_V2OPT_COSINE_UPDATES), 1.0, places=8)
        self.assertAlmostEqual(wm_v2opt_lr_mult(20, D8_WM_V2OPT_COSINE_UPDATES), D8_WM_V2OPT_LR_MIN_MULT, places=8)
        self.assertAlmostEqual(wm_v2opt_lr_mult(1, D8_WM_V4_COSINE_UPDATES), 1.0, places=8)
        self.assertAlmostEqual(wm_v2opt_lr_mult(30, D8_WM_V4_COSINE_UPDATES), D8_WM_V2OPT_LR_MIN_MULT, places=8)
        self.assertGreater(wm_v2opt_lr_mult(20, D8_WM_V4_COSINE_UPDATES), D8_WM_V2OPT_LR_MIN_MULT)

    def test_dual_ap_metric_and_v4_reward_identity(self):
        # Empty GT / empty pred edge cases
        self.assertEqual(gt_gop_dual_ap([]), 1.0)
        self.assertEqual(gt_gop_dual_ap([([[10, 10, 50, 50]], [])]), 0.0)
        # Box with IoU = 0.60 passes IoU@0.50 (AP50=1.0) but fails IoU@0.65..0.95 (AP50:95=0.30)
        pairs = [([[0, 0, 100, 100]], [[0, 0, 60, 100, 0.9]])]
        ap95 = gt_gop_ap50_95(pairs)
        dual = gt_gop_dual_ap(pairs, D8_V4_AP95_WEIGHT, D8_V4_AP50_WEIGHT)
        self.assertAlmostEqual(ap95, 0.30, places=6)
        self.assertAlmostEqual(dual, 0.65 * 0.30 + 0.35 * 1.0, places=6)

        rc = RewardConfig(D8_V4_REWARD, rate_tolerance=0.02, rate_save_coef=D8_RATE_SAVE_COEF).validate()
        self.assertTrue(rc.gop_gt_dual_ap and rc.gop_gt_ap and rc.gop_gt_rate and rc.online and rc.progressive and rc.uses_train_gt)
        self.assertEqual(rc.utility, 'gop_gt_dual_ap')
        self.assertEqual(D8_V4_TASK, 'car_detection_gop_gt_dual_ap_rate')
        self.assertEqual(D8_V4_REWARD_PROTOCOL['schema'], 'train-gop-gt-dual-ap-rate/1')
        obj = clip_objective(0.55, 0.50, 99000, 100000, 100000, 1.0, rc)
        step_r = reward(
            0.55, 0.50, 99000, 100000, 256, 100000, 1.0, config=rc, terminal=True,
            total_bits=99000, anchor_total_bits=100000,
            progress={'previous_cap_bits': 0.0, 'cumulative_cap_bits': 100000 * 1.02,
                      'cumulative_bits': 99000, 'previous_bits': 0},
            gop_weight=1.0,
        )
        self.assertAlmostEqual(step_r['raw'], obj['raw'], places=10)

    def test_balanced_val4_selection_vs_legacy(self):
        # Candidate A: stronger AP50:95 (+0.05) but terrible AP50 (-0.01 -> ineligible under balanced!)
        # Candidate B: balanced (+0.02 on AP50, +0.03 on AP50:95 -> eligible!)
        rows_a, pairs = _make_rd_rows(
            {r: 0.40 + 0.001 * r - 0.01 for r in RATES},
            {r: 0.20 + 0.0005 * r + 0.05 for r in RATES},
            rate_mult=0.95,
        )
        rows_b, _ = _make_rd_rows(
            {r: 0.40 + 0.001 * r + 0.02 for r in RATES},
            {r: 0.20 + 0.0005 * r + 0.03 for r in RATES},
            rate_mult=0.95,
        )

        def fake_coco(gt, preds):
            # Look up by matching prediction rate via count in validation_rd call
            raise RuntimeError('unused')

        # Compute via direct mock on bd_metrics to keep test crisp and exact
        def fake_bd(anchor_pts, test_pts):
            # Detect whether ap50 or ap50_95 curve from first y value
            is_ap95 = anchor_pts[0][1] < 0.30
            y_diff = test_pts[0][1] - anchor_pts[0][1]
            if is_ap95:
                return {'bd_rate_percent': -30.0 if y_diff > 0.04 else -25.0, 'bd_ap_pp': y_diff * 100.0, 'reason': 'ok'}
            return {'bd_rate_percent': +5.0 if y_diff < 0 else -20.0, 'bd_ap_pp': y_diff * 100.0, 'reason': 'ok'}

        def fake_coco_from_rows(cur_rows_map):
            def _fn(gt, preds):
                # Recover ap directly from stored row metric matching first frame id & gt count
                return cur_rows_map[len(preds)]
            return _fn

        # Patch metrics.coco_ap using the exact stored metrics inside each row via wrapper
        seq_metrics_a = []
        seq_metrics_b = []
        for r in RATES:
            seq_metrics_a.extend([
                {'ap50': 0.40 + 0.001 * r, 'ap50_95': 0.20 + 0.0005 * r},
                {'ap50': 0.40 + 0.001 * r - 0.01, 'ap50_95': 0.20 + 0.0005 * r + 0.05},
            ])
            seq_metrics_b.extend([
                {'ap50': 0.40 + 0.001 * r, 'ap50_95': 0.20 + 0.0005 * r},
                {'ap50': 0.40 + 0.001 * r + 0.02, 'ap50_95': 0.20 + 0.0005 * r + 0.03},
            ])

        with patch('vvcrl.metrics.coco_ap', side_effect=seq_metrics_a), patch('vvcrl.metrics.bd_metrics', side_effect=fake_bd):
            rep_a_leg = rd_validation_summary(rows_a, pairs)
        with patch('vvcrl.metrics.coco_ap', side_effect=seq_metrics_a), patch('vvcrl.metrics.bd_metrics', side_effect=fake_bd):
            rep_a_bal = rd_validation_summary(rows_a, pairs, balanced=True)
        with patch('vvcrl.metrics.coco_ap', side_effect=seq_metrics_b), patch('vvcrl.metrics.bd_metrics', side_effect=fake_bd):
            rep_b_bal = rd_validation_summary(rows_b, pairs, balanced=True)

        # Legacy AP50:95-only accepts A; balanced REJECTS A (AP50 regressed) and accepts B
        self.assertTrue(rep_a_leg['eligible_checkpoint'])
        self.assertNotIn('bd_balanced', rep_a_leg)
        self.assertFalse(rep_a_bal['eligible_checkpoint'])
        self.assertTrue(rep_b_bal['eligible_checkpoint'])
        self.assertAlmostEqual(rep_b_bal['bd_balanced']['bd_rate_percent'], -22.5, places=6)
        self.assertTrue(better_rd_checkpoint(rep_b_bal, None, balanced=True))
        self.assertFalse(better_rd_checkpoint(rep_b_bal, {'bd_rate_percent': -25.0, 'bd_ap_pp': 2.5}, balanced=True))
        self.assertTrue(better_rd_checkpoint(rep_b_bal, {'bd_rate_percent': -20.0, 'bd_ap_pp': 2.5}, balanced=True))

    def test_v4_learner_update_diagnostics_resume_and_native_guard(self):
        torch.manual_seed(404)
        m = ActorCritic(D8_WM_V4_QPILF_STATE)
        learner = make_learner(m)
        mlp_pg = [pg for pg in learner.optimizer.param_groups if pg['name'] == 'wm_mlp'][0]
        self.assertAlmostEqual(mlp_pg['weight_decay'], D8_WM_V3_MLP_WEIGHT_DECAY, places=8)

        n = 8
        rng = np.random.default_rng(77)
        xs = rng.normal(0.0, 1.0, size=(n, 9, QG_NY, QG_NX)).astype(np.float32)
        xs[:, 0] = np.clip(xs[:, 0] * 0.2 + 0.3, 0.0, 1.0)
        xs[:, 6] = 1.0
        gs = np.zeros((n, 23), dtype=np.float32)
        gs[:, 1] = np.arange(n, dtype=np.float32) / float(n)
        gs[:, 3] = np.linspace(0.0, 0.85, n, dtype=np.float32)
        gs[:, 14] = 0.10
        acts = np.zeros((n, 7), dtype=np.int64)
        acts[:, 0] = 0  # roi_lo = -6
        acts[:, 3] = 0  # gamma = 0.65
        with torch.no_grad():
            ev = m.evaluate(torch.from_numpy(xs), torch.from_numpy(gs), torch.from_numpy(acts))
            self.assertIn('gamma_logits', ev)
            diag = d5_head_diagnostics(ev)
            self.assertIn('gamma', diag)
            lps = ev['log_prob'].numpy()
            vals = ev['value'].numpy()
        done = np.zeros(n, dtype=bool)
        done[-1] = True
        batch = {
            'x': xs, 'g': gs, 'actions': acts, 'log_prob': lps, 'value': vals,
            'reward': np.linspace(0.01, 0.09, n, dtype=np.float32), 'done': done,
            'aux_target': np.full((n, QG_NY, QG_NX), 0.5, dtype=np.float32),
            'aux_weight': np.ones((n, QG_NY, QG_NX), dtype=np.float32),
        }
        stats = learner.update(batch)
        self.assertGreater(stats['actor_head_change'], 0.0)
        self.assertGreater(stats['policy_head_gradient_norm'], 0.0)
        self.assertAlmostEqual(stats['wm_lr_mult'], wm_v2opt_lr_mult(1, D8_WM_V4_COSINE_UPDATES), places=6)
        self.assertTrue(residual_mechanics_ok(m, stats))

        # Resume parity
        extra = learner.extra_state_dict()
        m2 = ActorCritic(D8_WM_V4_QPILF_STATE)
        m2.load_state_dict(m.state_dict())
        l2 = make_learner(m2)
        l2.load_extra_state_dict(extra)
        self.assertEqual(l2.update_count, 1)
        self.assertEqual(len(l2.buffer), n)

        # NativeProcess wide_delta validation guard (mocking Popen so no binary required here)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                NativeProcess('enc', 'src.yuv', Path(td) / 'bad_grid', Profile(frames=32), 120, action_grid=128, wide_delta=True)
            with patch('vvcrl.engine.subprocess.Popen') as mock_popen:
                p_std = NativeProcess('enc', 'src.yuv', Path(td) / 'std', Profile(frames=32), 120, action_grid=64, wide_delta=False)
                self.assertEqual((p_std.min_delta, p_std.max_delta), (-4, 6))
                self.assertEqual(mock_popen.call_args.kwargs['env']['VVCRL_ACTION_GRID'], 'qg64')
                p_std.current = {'poc': 0}
                with self.assertRaises(ValueError):
                    p_std.step(np.full(40, -6, np.int64))
                p_std.logfile.close()

                p_wide = NativeProcess('enc', 'src.yuv', Path(td) / 'wide', Profile(frames=32), 120, action_grid=64, wide_delta=True, enable_filter=True)
                self.assertEqual((p_wide.min_delta, p_wide.max_delta), (-6, 6))
                self.assertEqual(mock_popen.call_args.kwargs['env']['VVCRL_ACTION_GRID'], 'qg64_wide')
                p_wide.logfile.close()

    def test_ppo_and_sac_v4_qpilf_parity_and_update(self):
        cases = (
            (D8_PPO_V4_QPILF_STATE, False, PPO, 6),
            (D8_SAC_V4_QPILF_STATE, True, FactorizedDiscreteSAC, 8),
        )
        for sv, exp_sac, exp_cls, exp_epochs in cases:
            self.assertTrue(is_d8_v4(sv))
            self.assertTrue(uses_wide_qg64(sv))
            self.assertTrue(is_d8_cs(sv))
            self.assertFalse(d8_uses_partition(sv))
            self.assertTrue(d8_uses_filter(sv))
            self.assertFalse(is_d8_wm(sv))
            self.assertFalse(is_d8_wm_v4(sv))
            self.assertFalse(is_d8_wm_cs(sv))
            self.assertEqual(is_d8_sac(sv), exp_sac)
            self.assertEqual(d8_action_bins(sv), (
                D8_V4_ROI_LO_BINS,
                D8_CS_BG_LO_BINS,
                D8_CS_BG_HI_BINS,
                D8_V4_GAMMA_BINS,
                (0,),
                D8_FILT_BINS,
            ))
            rc = resolve_reward_config(sv)
            self.assertEqual(rc.version, D8_V4_REWARD)
            self.assertAlmostEqual(rc.rate_save_coef, D8_RATE_SAVE_COEF, places=8)
            pc = resolve_ppo_config(sv)
            self.assertAlmostEqual(pc.learning_rate, 5e-4, places=8)
            self.assertEqual(pc.epochs, exp_epochs)

            torch.manual_seed(505)
            m = ActorCritic(sv)
            learner = make_learner(m)
            self.assertIsInstance(learner, exp_cls)
            if exp_sac:
                self.assertEqual(learner.kl_coef, 0.0)

            # Update-0 deterministic Cold-Start neutral parity
            x0 = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
            g0 = torch.zeros((1, 23), dtype=torch.float32)
            out0 = m.act(x0[0], g0[0], deterministic=True)
            d0, pm0, fa0 = d8_frame_controls(out0['actions'], x0[0, 0], temporal_layer=0, reference=True, state_version=sv)
            self.assertTrue(np.all(d0 == 0))
            self.assertTrue(np.all(pm0 == 0))
            self.assertEqual(fa0, {'alf_disable': 0, 'sao_mode': 0})

            # Synthetic 8-GOP rollout update + diagnostics + save/reload parity
            n = 8
            rng = np.random.default_rng(91)
            xs = rng.normal(0.0, 1.0, size=(n, 9, QG_NY, QG_NX)).astype(np.float32)
            xs[:, 0] = np.clip(xs[:, 0] * 0.2 + 0.3, 0.0, 1.0)
            xs[:, 6] = 1.0
            gs = np.zeros((n, 23), dtype=np.float32)
            gs[:, 1] = np.arange(n, dtype=np.float32) / float(n)
            gs[:, 3] = np.linspace(0.0, 0.85, n, dtype=np.float32)
            gs[:, 14] = 0.10
            acts = np.zeros((n, 7), dtype=np.int64)
            acts[:, 0] = 0  # roi_lo = -6
            acts[:, 3] = 0  # gamma = 0.65
            with torch.no_grad():
                ev = m.evaluate(torch.from_numpy(xs), torch.from_numpy(gs), torch.from_numpy(acts))
                self.assertIn('gamma_logits', ev)
                diag = d5_head_diagnostics(ev)
                self.assertIn('gamma', diag)
                lps = ev['log_prob'].numpy()
                vals = ev['value'].numpy()
            done = np.zeros(n, dtype=bool)
            done[-1] = True
            batch = {
                'x': xs, 'g': gs, 'actions': acts, 'log_prob': lps, 'value': vals,
                'reward': np.linspace(0.02, 0.12, n, dtype=np.float32), 'done': done,
                'aux_target': np.full((n, QG_NY, QG_NX), 0.5, dtype=np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), dtype=np.float32),
            }
            stats = learner.update(batch)
            self.assertGreater(stats['actor_head_change'], 0.0, sv)
            self.assertGreater(stats['critic_head_change'], 0.0, sv)
            self.assertGreater(stats['policy_head_gradient_norm'], 0.0, sv)
            self.assertTrue(residual_mechanics_ok(m, stats), f'residual_mechanics_ok failed for {sv}')

            # Save/reload parity (model + optimizer + SAC extra_state_dict)
            m2 = ActorCritic(sv)
            m2.load_state_dict(m.state_dict())
            l2 = make_learner(m2)
            l2.optimizer.load_state_dict(learner.optimizer.state_dict())
            if exp_sac:
                l2.load_extra_state_dict(learner.extra_state_dict())
                self.assertEqual(l2.update_count, 1)
                self.assertEqual(len(l2.buffer), n)

        # Confirm WM-v4 remains untouched
        self.assertTrue(is_d8_wm_v4(D8_WM_V4_QPILF_STATE))
        self.assertFalse(is_d8_wm_v4b(D8_WM_V4_QPILF_STATE))
        self.assertTrue(is_d8_wm(D8_WM_V4_QPILF_STATE))
        self.assertTrue(is_d8_wm_cs(D8_WM_V4_QPILF_STATE))
        self.assertEqual(ActorCritic(D8_WM_V4_QPILF_STATE)._wm_joint_table.shape, (360, 7))

    def test_v4b_registration_isolation_and_mdp_parity(self):
        self.assertTrue(is_d8_v4(D8_WM_V4B_QPILF_STATE))
        self.assertTrue(is_d8_wm(D8_WM_V4B_QPILF_STATE))
        self.assertTrue(is_d8_wm_cs(D8_WM_V4B_QPILF_STATE))
        self.assertTrue(is_d8_wm_v4(D8_WM_V4B_QPILF_STATE))
        self.assertTrue(is_d8_wm_v4b(D8_WM_V4B_QPILF_STATE))
        self.assertFalse(is_d8_sac(D8_WM_V4B_QPILF_STATE))
        self.assertTrue(uses_wide_qg64(D8_WM_V4B_QPILF_STATE))
        self.assertFalse(d8_uses_partition(D8_WM_V4B_QPILF_STATE))
        self.assertTrue(d8_uses_filter(D8_WM_V4B_QPILF_STATE))

        # Identical MDP contract (action bins, filter bins, reward) to v4/PPO-v4/SAC-v4
        self.assertEqual(d8_action_bins(D8_WM_V4B_QPILF_STATE), d8_action_bins(D8_WM_V4_QPILF_STATE))
        self.assertEqual(d8_filter_bins_pair(D8_WM_V4B_QPILF_STATE), d8_filter_bins_pair(D8_WM_V4_QPILF_STATE))
        self.assertEqual(resolve_reward_config(D8_WM_V4B_QPILF_STATE), resolve_reward_config(D8_WM_V4_QPILF_STATE))
        self.assertEqual(resolve_reward_config(D8_WM_V4B_QPILF_STATE), resolve_reward_config(D8_PPO_V4_QPILF_STATE))
        self.assertEqual(resolve_reward_config(D8_WM_V4B_QPILF_STATE), resolve_reward_config(D8_SAC_V4_QPILF_STATE))

        m_v4 = ActorCritic(D8_WM_V4_QPILF_STATE)
        m_v4b = ActorCritic(D8_WM_V4B_QPILF_STATE)
        l_v4 = make_learner(m_v4)
        l_v4b = make_learner(m_v4b)
        self.assertEqual(m_v4b._wm_joint_table.shape, (360, 7))
        self.assertAlmostEqual(m_v4.wm_ensemble[0].pair_scale, D8_WM2_PAIR_SCALE)
        self.assertIsNone(m_v4.wm_ensemble[0].r_skip_scale)
        self.assertAlmostEqual(m_v4b.wm_ensemble[0].pair_scale, D8_WM_V4B_PAIR_SCALE)
        self.assertAlmostEqual(m_v4b.wm_ensemble[0].r_skip_scale, D8_WM_V4B_R_SKIP_SCALE)
        skip_wd_v4 = next(pg['weight_decay'] for pg in l_v4.optimizer.param_groups if pg['name'] == 'wm_skip')
        skip_wd_v4b = next(pg['weight_decay'] for pg in l_v4b.optimizer.param_groups if pg['name'] == 'wm_skip')
        self.assertAlmostEqual(skip_wd_v4, D8_WM2_SKIP_WEIGHT_DECAY)
        self.assertAlmostEqual(skip_wd_v4b, D8_WM_V4B_SKIP_WEIGHT_DECAY)

        # Update-0 Cold-Start neutral parity
        x0 = torch.zeros((1, 9, QG_NY, QG_NX), dtype=torch.float32)
        g0 = torch.zeros((1, 23), dtype=torch.float32)
        out0 = m_v4b.act(x0[0], g0[0], deterministic=True)
        d0, pm0, fa0 = d8_frame_controls(out0['actions'], x0[0, 0], temporal_layer=0, reference=True, state_version=D8_WM_V4B_QPILF_STATE)
        self.assertTrue(np.all(d0 == 0))
        self.assertTrue(np.all(pm0 == 0))
        self.assertEqual(fa0, {'alf_disable': 0, 'sao_mode': 0})

    def test_v4b_surplus_gated_lambda_contract(self):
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
        # Action 0: base (du=0, dr=0); Action 1: bit-saving (du=-2.0, dr=0); Action 2: bit-spending (du=+2.0, dr=0)
        ens = [_StubMember([0.0, -2.0, 2.0], [0.0, 0.0, 0.0], u0_val=11.6)]

        # Case 1: u_end_base >= 100% (GOP 7, u_t=90.0 -> u_end_base=101.6%)
        g_hot = torch.zeros((1, 23), dtype=torch.float32)
        g_hot[0, 0] = 0.0  # 120k -> lam_bd = 0.008
        g_hot[0, 1] = 7.0 / 8.0
        g_hot[0, 3] = 0.90
        g_hot[0, 14] = 0.0  # isolate pure RD objective without cap_pen_k
        _, _, q_hot_v4, _, _ = joint_mpc_evaluate(
            ens, x, g_hot, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True, calibrated_v4_rd=True,
        )
        _, _, q_hot_v4b, _, _ = joint_mpc_evaluate(
            ens, x, g_hot, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True, calibrated_v4b_rd=True,
        )
        # Bit-saving bonus retained near full strength (>= 80% of v4) when tight/hot
        self.assertGreater(float(q_hot_v4b[0, 1]), 0.80 * float(q_hot_v4[0, 1]))
        # Bit-spending penalty identical
        self.assertAlmostEqual(float(q_hot_v4b[0, 2]), float(q_hot_v4[0, 2]), places=6)

        # Case 2: u_end_base <= 94% (GOP 7, u_t=82.0 -> u_end_base=93.6%, large surplus)
        g_cool = g_hot.clone()
        g_cool[0, 3] = 0.82
        _, _, q_cool_v4, _, _ = joint_mpc_evaluate(
            ens, x, g_cool, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True, calibrated_v4_rd=True,
        )
        _, _, q_cool_v4b, _, _ = joint_mpc_evaluate(
            ens, x, g_cool, 1.0, prior,
            video_calibrated_lookahead=True, rd_lagrangian=True, calibrated_v4b_rd=True,
        )
        # Bit-saving bonus strongly attenuated (< 15% of v4) when well below target
        self.assertLess(float(q_cool_v4b[0, 1]), 0.15 * float(q_cool_v4[0, 1]))
        # Bit-spending penalty still identical
        self.assertAlmostEqual(float(q_cool_v4b[0, 2]), float(q_cool_v4[0, 2]), places=6)

    def test_v4b_learner_update_temp_and_reload_parity(self):
        sv = D8_WM_V4B_QPILF_STATE
        m = ActorCritic(sv)
        learner = make_learner(m)
        self.assertTrue(learner.is_v4 and learner.is_v4b)
        n = 8
        rng = np.random.default_rng(123)
        xs = rng.normal(0.0, 1.0, size=(n, 9, QG_NY, QG_NX)).astype(np.float32)
        xs[:, 0] = np.clip(xs[:, 0] * 0.2 + 0.3, 0.0, 1.0)
        xs[:, 6] = 1.0
        gs = np.zeros((n, 23), dtype=np.float32)
        gs[:, 1] = np.arange(n, dtype=np.float32) / float(n)
        gs[:, 3] = np.linspace(0.0, 0.85, n, dtype=np.float32)
        gs[:, 14] = 0.10
        acts = np.zeros((n, 7), dtype=np.int64)
        acts[:, 0] = 0
        acts[:, 3] = 0
        with torch.no_grad():
            ev = m.evaluate(torch.from_numpy(xs), torch.from_numpy(gs), torch.from_numpy(acts))
            lps = ev['log_prob'].numpy()
            vals = ev['value'].numpy()
        done = np.zeros(n, dtype=bool)
        done[-1] = True
        batch = {
            'x': xs, 'g': gs, 'actions': acts, 'log_prob': lps, 'value': vals,
            'reward': np.linspace(0.02, 0.12, n, dtype=np.float32), 'done': done,
            'aux_target': np.full((n, QG_NY, QG_NX), 0.5, dtype=np.float32),
            'aux_weight': np.ones((n, QG_NY, QG_NX), dtype=np.float32),
        }
        stats = learner.update(batch)
        self.assertLess(stats['replay_logprob_error'], 1e-5)
        self.assertTrue(residual_mechanics_ok(m, stats))

        # Verify train temp (0.22) vs deterministic eval temp (0.15) logit scaling (excluding unscaled prior)
        with torch.no_grad():
            xt, gt = torch.from_numpy(xs[:1]), torch.from_numpy(gs[:1])
            prior = m.wm_prior_weight * m._wm_prior_logp.unsqueeze(0)
            ev_tr = m.evaluate(xt, gt, deterministic=False)
            ev_ev = m.evaluate(xt, gt, deterministic=True)
            centered_tr = (ev_tr['joint_logits'] - prior) * D8_WM_V4B_TRAIN_MPC_TEMP
            centered_ev = (ev_ev['joint_logits'] - prior) * D8_WM_CS_MPC_TEMP
            self.assertLess(float((centered_tr - centered_ev).abs().max()), 1e-6)

        # Save / reload exact deterministic parity
        m2 = ActorCritic(sv)
        m2.load_state_dict(m.state_dict())
        l2 = make_learner(m2)
        l2.optimizer.load_state_dict(learner.optimizer.state_dict())
        l2.load_extra_state_dict(learner.extra_state_dict())
        with torch.no_grad():
            a1 = m.act(torch.from_numpy(xs[0]), torch.from_numpy(gs[0]), deterministic=True)['actions']
            a2 = m2.act(torch.from_numpy(xs[0]), torch.from_numpy(gs[0]), deterministic=True)['actions']
            self.assertTrue(np.array_equal(a1, a2))


if __name__ == '__main__':
    unittest.main()

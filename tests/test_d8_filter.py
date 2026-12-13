"""Unit contracts for D8 In-Loop Filter hooks (ROI-ALF, Adaptive DBF, Selective SAO)."""
from pathlib import Path
import json, unittest
import numpy as np
import torch

from vvcrl.config import QG_NY, QG_NX, QG_N, RATES, D7_STATE, Profile
from vvcrl.controls import qg64_alf_weights, d71_base_controls
from vvcrl.engine import NativeProcess
from vvcrl.model import ActorCritic
from scripts.filter_headroom_probe import PROBE_CONFIGS, build_filter_action, summarize_probe


class TestD8InLoopFilterContracts(unittest.TestCase):
    def test_qg64_alf_weights_guard_band_ratio_and_mean_norm(self):
        p = np.zeros((QG_NY, QG_NX), np.float32)
        p[0:2, :] = 0.05   # 16 BG cells (< 0.25)
        p[2, :]   = 0.30   # 8 Guard Band cells [0.25, 0.35)
        p[3:5, :] = 0.85   # 16 ROI cells (>= 0.35)

        # Unit weights return exact ones
        w1 = qg64_alf_weights(p, roi_weight=1.0, bg_weight=1.0)
        self.assertEqual(w1.shape, (QG_N,))
        np.testing.assert_allclose(w1, np.ones(QG_N, np.float32), atol=1e-7)

        # ROI=4.0, BG=0.25, mean-normalized -> mean == 1.0, exact 16:1 ROI/BG ratio, Guard Band strictly between
        w = qg64_alf_weights(p, roi_weight=4.0, bg_weight=0.25, normalize_mean=True).reshape(QG_NY, QG_NX)
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=5)
        self.assertAlmostEqual(float(w[3, 0] / w[0, 0]), 16.0, places=5)
        self.assertAlmostEqual(float(w[2, 0] / w[0, 0]), 4.0, places=5)
        self.assertTrue((w[3:5, :] > w[2, 0]).all())
        self.assertTrue((w[0:2, :] < w[2, 0]).all())

        # Empty car frame (all BG) normalizes cleanly back to all 1.0 (zero RDO distortion shift!)
        p_empty = np.full((QG_NY, QG_NX), 0.05, np.float32)
        w_empty = qg64_alf_weights(p_empty, roi_weight=10.0, bg_weight=0.10, normalize_mean=True)
        np.testing.assert_allclose(w_empty, np.ones(QG_N, np.float32), atol=1e-6)

        # Invalid ranges rejected
        with self.assertRaises(ValueError):
            qg64_alf_weights(p, roi_weight=0.5, bg_weight=0.5)
        with self.assertRaises(ValueError):
            qg64_alf_weights(p, roi_weight=4.0, bg_weight=2.0)
        with self.assertRaises(ValueError):
            qg64_alf_weights(p, roi_weight=4.0, bg_weight=0.01)

    def test_d71_base_controls_match_actor_critic_warmstart_exact(self):
        torch.manual_seed(42)
        model = ActorCritic(D7_STATE).eval()
        x = torch.zeros((2, 9, QG_NY, QG_NX), dtype=torch.float32)
        p = np.zeros((QG_NY, QG_NX), np.float32)
        p[0:2, :] = 0.05
        p[2, :]   = 0.30
        p[3:5, :] = 0.85
        x[:, 0] = torch.from_numpy(p)
        x[:, 6] = 1.0
        g = torch.zeros((2, 23), dtype=torch.float32)
        g[0, 6] = 0.0 / 7.0; g[0, 7] = 1.0  # T0 ref -> lo
        g[1, 6] = 4.0 / 7.0; g[1, 7] = 0.0  # T4 non-ref -> hi
        with torch.no_grad():
            out = model.evaluate(x, g, deterministic=True)

        d_lo, pm_lo = d71_base_controls(p, temporal_layer=0, reference=True)
        d_hi, pm_hi = d71_base_controls(p, temporal_layer=4, reference=False)
        np.testing.assert_array_equal(d_lo, out['deltas'][0].numpy())
        np.testing.assert_array_equal(pm_lo, out['part_modes'][0].numpy())
        np.testing.assert_array_equal(d_hi, out['deltas'][1].numpy())
        np.testing.assert_array_equal(pm_hi, out['part_modes'][1].numpy())

    def test_build_filter_action_all_probe_configs_valid(self):
        p = np.zeros((QG_NY, QG_NX), np.float32)
        p[3:5, 2:6] = 0.85
        for name, _use_d71, enable_filter, mode in PROBE_CONFIGS:
            for rate in RATES:
                fa = build_filter_action(mode, p, rate)
                if not enable_filter:
                    self.assertIsNone(fa, msg=name)
                else:
                    self.assertIsInstance(fa, dict, msg=name)
                    if 'dbf_beta' in fa:
                        self.assertTrue(-6 <= fa['dbf_beta'] <= 6)
                    if 'dbf_tc' in fa:
                        self.assertTrue(-6 <= fa['dbf_tc'] <= 6)
                    if 'sao_mode' in fa:
                        self.assertIn(fa['sao_mode'], (0, 1, 2))
                    if 'alf_weights' in fa:
                        w = np.asarray(fa['alf_weights'], np.float32)
                        self.assertEqual(w.shape, (QG_N,))
                        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=4)

        # Rate-adaptive schedule must differ between 50k (aggressive) and 200k (gentle)
        fa50 = build_filter_action('rate_adapt', p, 50)
        fa120 = build_filter_action('rate_adapt', p, 120)
        fa200 = build_filter_action('rate_adapt', p, 200)
        self.assertEqual(fa50.get('sao_mode'), 2)
        self.assertEqual(fa50.get('dbf_beta'), -2)
        self.assertNotIn('sao_mode', fa120)
        self.assertEqual(fa120.get('dbf_beta'), -2)
        self.assertNotIn('dbf_override', fa200)
        self.assertIn('alf_weights', fa200)

        # Round-2 ALF-OFF focused configs (f12..f16)
        self.assertEqual(build_filter_action('alf_off_t0_on', p, 120, temporal_layer=0), {'alf_disable': 0})
        self.assertEqual(build_filter_action('alf_off_t0_on', p, 120, temporal_layer=1), {'alf_disable': 1})
        self.assertEqual(build_filter_action('alf_off_t0_on', p, 120, temporal_layer=5), {'alf_disable': 1})

        p_empty = np.full((QG_NY, QG_NX), 0.10, np.float32)
        self.assertEqual(build_filter_action('alf_off_roi_only', p, 120), {'alf_disable': 1})
        self.assertEqual(build_filter_action('alf_off_roi_only', p_empty, 120), {'alf_disable': 0})

        self.assertEqual(
            build_filter_action('alf_off_dbf_p2', p, 120),
            {'alf_disable': 1, 'dbf_override': 1, 'dbf_disable': 0, 'dbf_beta': 2, 'dbf_tc': 2},
        )
        self.assertEqual(build_filter_action('alf_off_sao_off_50k', p, 50), {'alf_disable': 1, 'sao_mode': 2})
        self.assertEqual(build_filter_action('alf_off_sao_off_50k', p, 80), {'alf_disable': 1})
        self.assertEqual(build_filter_action('alf_off_sao_off_all', p, 200), {'alf_disable': 1, 'sao_mode': 2})

    def test_native_process_filter_action_validation_contracts(self):
        # Construct a lightweight mock NativeProcess without spawning a real binary
        np_obj = object.__new__(NativeProcess)
        np_obj.expected_n = QG_N
        np_obj.min_delta = -4
        np_obj.max_delta = 6
        np_obj.enable_filter = False
        np_obj.episode = 'ep'
        np_obj.k = 0
        np_obj.current = {'poc': 0}
        zeros = np.zeros(QG_N, np.int64)

        # Unknown key rejected
        with self.assertRaisesRegex(ValueError, 'Unknown filter_action'):
            np_obj.step(zeros, filter_action={'bad_key': 1})
        # Out-of-range DBF offset rejected
        np_obj.enable_filter = True
        with self.assertRaisesRegex(ValueError, 'dbf_beta'):
            np_obj.step(zeros, filter_action={'dbf_override': 1, 'dbf_beta': -7})
        with self.assertRaisesRegex(ValueError, 'dbf_tc'):
            np_obj.step(zeros, filter_action={'dbf_override': 1, 'dbf_tc': 7})
        # Invalid sao_mode rejected
        with self.assertRaisesRegex(ValueError, 'sao_mode'):
            np_obj.step(zeros, filter_action={'sao_mode': 3})
        # Invalid alf_weights shape / bounds rejected
        with self.assertRaisesRegex(ValueError, 'alf_weights'):
            np_obj.step(zeros, filter_action={'alf_weights': np.ones(12)})
        with self.assertRaisesRegex(ValueError, 'alf_weights'):
            np_obj.step(zeros, filter_action={'alf_weights': np.full(QG_N, -1.0)})
        # Active filter with enable_filter=False rejected
        np_obj.enable_filter = False
        with self.assertRaisesRegex(ValueError, 'enable_filter=True'):
            np_obj.step(zeros, filter_action={'sao_mode': 2})

    def test_summarize_probe_computes_vs_qpa_and_vs_d71(self):
        # Synthetic monotone RD curves for 1 video across 5 rates
        val_gt = {'v1': {'frames': [{'image_id': 1, 'boxes': [[10, 10, 50, 50]]}]}}

        def _make_rows(cfg, kbps_scale, ap_shift):
            rows = []
            for r in RATES:
                # 1 perfect box when r is higher to give monotone AP, simplified by mocking via actual coco_ap
                # Use 2 frames with 1 box each to get varying AP cleanly
                rows.append({
                    'video': 'v1', 'rate': r, 'duration_seconds': 8.0,
                    'budget_bits': r * 1000.0 * 8.0,
                    'bits': int(r * 1000.0 * 8.0 * kbps_scale),
                    'psnr_y_10bit': 30.0 + r * 0.02 + ap_shift,
                    'native_encode_ms_total': 1000.0,
                    'native_encode_ms_per_frame': 4.0,
                    'controller_ms_per_frame': 0.5,
                    'predictions': [{'image_id': 1, 'boxes': [[10, 10, 50, 50, 0.9]] if r >= 80 else []}],
                })
            return rows

        cfgs = PROBE_CONFIGS[:3]
        all_rows = {
            'qpa': _make_rows('qpa', 1.00, 0.0),
            'd71_base': _make_rows('d71_base', 0.96, -0.3),
            'f1_alf_roi4': _make_rows('f1_alf_roi4', 0.94, -0.2),
        }
        sums, comps = summarize_probe(all_rows, val_gt, cfgs)
        self.assertEqual(set(sums.keys()), {'qpa', 'd71_base', 'f1_alf_roi4'})
        self.assertIn('vs_qpa_bd_ap50_95', comps['d71_base'])
        self.assertIn('vs_d71_bd_ap50_95', comps['f1_alf_roi4'])
        self.assertIn('per_rate_delta_ap50_95_pp_vs_d71', comps['f1_alf_roi4'])

    def test_native_header_and_manifest_in_sync(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(
            (root / 'native/VvcRlSession.h').read_bytes(),
            (root / 'vendor/vvenc/source/Lib/EncoderLib/VvcRlSession.h').read_bytes(),
        )
        m = json.loads((root / 'native/online_manifest.json').read_text(encoding='utf-8'))
        self.assertIn('source/Lib/EncoderLib/EncAdaptiveLoopFilter.cpp', m['before'])
        self.assertIn('source/Lib/EncoderLib/EncAdaptiveLoopFilter.cpp', m['after'])


if __name__ == '__main__':
    unittest.main(verbosity=2)

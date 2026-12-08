"""Unit contracts for D7 Joint QP + QTMT Partition hook and YUV QG64 ImportanceNetV2."""
from pathlib import Path
import tempfile, unittest
import numpy as np
import torch

from vvcrl.config import W, H, FB, QG_NY, QG_NX, QG_N, digest
from vvcrl.controls import qg64_partition_modes, qg64_ortho_action
from vvcrl.importance import (
    ImportanceNetV2QG64, IMPORTANCE_V2_QG64_SCHEMA,
    downsample_yuv_pair, luma_local_activity_qg64, save_importance, load_importance,
)


class TestD7PartitionAndImportanceV2QG64(unittest.TestCase):
    def test_partition_modes_guard_band_and_zero_conflict(self):
        p = np.zeros((QG_NY, QG_NX), np.float32)
        p[0, 0] = 0.05  # pure BG (< 0.25)
        p[1, 1] = 0.24  # pure BG (< 0.25)
        p[2, 2] = 0.30  # Guard Band [0.25, 0.35) -> MUST stay 0!
        p[3, 3] = 0.35  # car ROI (>= 0.35)
        p[4, 7] = 0.92  # car ROI (>= 0.35)

        # No-op produces exact all zeros
        m0 = qg64_partition_modes(p, p_bg=0, p_roi=0)
        self.assertTrue((m0 == 0).all())
        self.assertEqual(m0.shape, (QG_N,))

        # Two-sided joint mode: BG gets +p_bg, Guard Band stays 0, ROI gets -p_roi
        m = qg64_partition_modes(p, p_bg=2, p_roi=2, gamma=1.0).reshape(QG_NY, QG_NX)
        self.assertEqual(int(m[0, 0]), 2)
        self.assertEqual(int(m[1, 1]), 2)
        self.assertEqual(int(m[2, 2]), 0)   # Guard Band NEVER pruned and NEVER unlocked!
        self.assertEqual(int(m[3, 3]), -2)  # ROI unlocked!
        self.assertEqual(int(m[4, 7]), -2)  # ROI unlocked!
        # Verify strict sign separation: no cell with p >= 0.25 is ever pruned (>0)
        self.assertTrue((m[p >= 0.25] <= 0).all())
        # Verify strict sign separation: no cell with p < 0.35 is ever ROI-unlocked (<0)
        self.assertTrue((m[p < 0.35] >= 0).all())

        # Shared gamma coupling: gamma=0.5 expands protection (p=0.10 -> p_eff=0.316 enters Guard Band!)
        p_border = np.full((QG_NY, QG_NX), 0.10, np.float32)
        m_g10 = qg64_partition_modes(p_border, p_bg=3, p_roi=1, gamma=1.0)
        m_g05 = qg64_partition_modes(p_border, p_bg=3, p_roi=1, gamma=0.5)
        self.assertTrue((m_g10 == 3).all())
        self.assertTrue((m_g05 == 0).all())

        # Invalid levels rejected
        with self.assertRaises(ValueError):
            qg64_partition_modes(p, p_bg=4, p_roi=0)
        with self.assertRaises(ValueError):
            qg64_partition_modes(p, p_bg=0, p_roi=3)

    def test_importance_net_v2_qg64_zero_domain_shift_and_roundtrip(self):
        rng = np.random.default_rng(77)
        raw_cur = rng.integers(16, 235, FB, dtype=np.uint8)
        raw_prev = rng.integers(16, 235, FB, dtype=np.uint8)
        y_prev = raw_prev[:W * H]
        act_qg = luma_local_activity_qg64(raw_cur[:W * H])
        self.assertEqual(act_qg.shape, (QG_NY, QG_NX))
        img4 = downsample_yuv_pair(raw_cur, y_prev)
        self.assertEqual(img4.shape, (4, 80, 120))

        torch.manual_seed(19)
        imp = ImportanceNetV2QG64().eval()
        with torch.inference_mode():
            p_train = torch.sigmoid(imp(torch.from_numpy(img4[None]), torch.from_numpy(act_qg[None, None]))).squeeze().numpy()
        p_infer = imp.predict_yuv(raw_cur, y_prev, act_qg)
        self.assertEqual(p_infer.shape, (QG_NY, QG_NX))
        np.testing.assert_allclose(p_train, p_infer, atol=1e-6, rtol=0.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'importance_v2_qg64.pt'
            save_importance(p, imp, {'dataset_mode': 'full'})
            loaded, ident = load_importance(p, expected_sha256=digest(p), device='cpu')
            self.assertIsInstance(loaded, ImportanceNetV2QG64)
            self.assertEqual(ident['schema'], IMPORTANCE_V2_QG64_SCHEMA)
            np.testing.assert_allclose(p_infer, loaded.predict_yuv(raw_cur, y_prev, act_qg), atol=1e-6, rtol=0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)

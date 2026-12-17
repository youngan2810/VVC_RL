import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_qualitative_visuals import (
    build_side_by_side_frame,
    match_detections_to_gt,
    render_qualitative_figure,
    select_showcase_frame_and_zoom,
)
from vvcrl.config import H, QG_NX, QG_NY, W


class TestQualitativeVisuals(unittest.TestCase):
    def test_match_detections_to_gt_counts_tp_fp_fn_and_f1(self):
        gt = [[50.0, 50.0, 150.0, 150.0], [250.0, 100.0, 350.0, 200.0]]
        preds = [
            [52.0, 52.0, 148.0, 148.0, 0.90],   # TP -> GT 0
            [380.0, 20.0, 440.0, 80.0, 0.60],   # FP
            [250.0, 100.0, 350.0, 200.0, 0.10], # below conf=0.25 -> ignored
        ]
        tp_gt, fn_gt, tp_pred, fp_pred, f1 = match_detections_to_gt(gt, preds, conf_thres=0.25, iou_thres=0.50)
        self.assertEqual(tp_gt, [0])
        self.assertEqual(fn_gt, [1])
        self.assertEqual(tp_pred, [0])
        self.assertEqual(fp_pred, [1])
        self.assertAlmostEqual(f1, 0.5, places=5)

    def test_select_showcase_frame_and_zoom_picks_largest_wm_advantage(self):
        gt_by_poc = {
            0: [[40.0, 40.0, 120.0, 100.0]],
            12: [[100.0, 100.0, 200.0, 180.0], [240.0, 120.0, 320.0, 190.0]],
        }
        qpa_preds = {
            0: [[40.0, 40.0, 120.0, 100.0, 0.85]],
            12: [[240.0, 120.0, 320.0, 190.0, 0.80]],  # missed box 0 at poc 12
        }
        wm_preds = {
            0: [[40.0, 40.0, 120.0, 100.0, 0.88]],
            12: [[100.0, 100.0, 200.0, 180.0, 0.82], [240.0, 120.0, 320.0, 190.0, 0.84]],
        }
        poc, (zx1, zy1, zx2, zy2) = select_showcase_frame_and_zoom(gt_by_poc, qpa_preds, wm_preds)
        self.assertEqual(poc, 12)
        self.assertGreaterEqual(zx1, 0)
        self.assertGreaterEqual(zy1, 0)
        self.assertLessEqual(zx2, W)
        self.assertLessEqual(zy2, H)
        # Recovered car center (150, 140) lies strictly inside the zoom window
        self.assertTrue(zx1 < 150 < zx2 and zy1 < 140 < zy2)

    def test_render_qualitative_figure_writes_publication_png(self):
        rng = np.random.default_rng(7)
        raw_rgb = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
        gt = [[100.0, 110.0, 200.0, 190.0], [280.0, 130.0, 340.0, 185.0]]
        imp_map = np.linspace(0.05, 0.95, QG_NY * QG_NX, dtype=np.float32).reshape(QG_NY, QG_NX)
        qp_map = np.where(imp_map >= 0.4, -3, 5).astype(np.int64)
        part_map = np.where(imp_map >= 0.4, -1, 2).astype(np.int64)
        methods = {
            'qpa': {'rgb': raw_rgb, 'boxes': [[280.0, 130.0, 340.0, 185.0, 0.72]], 'kbps': 49.5},
            'saliency_roi_qp': {'rgb': raw_rgb, 'boxes': [[100.0, 110.0, 200.0, 190.0, 0.55]], 'kbps': 48.9},
            'wm_mpc_cs': {'rgb': raw_rgb, 'boxes': [[100.0, 110.0, 200.0, 190.0, 0.85], [280.0, 130.0, 340.0, 185.0, 0.78]], 'kbps': 48.2},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / 'qual.png'
            render_qualitative_figure(
                out_png, 'Unit Test Qualitative Figure', raw_rgb, gt, imp_map, qp_map, part_map,
                'alf_sao_off', methods, (70, 90, 230, 196),
            )
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 20_000)

    def test_build_side_by_side_frame_shape_and_dtype(self):
        img = np.full((H, W, 3), 120, dtype=np.uint8)
        frame = build_side_by_side_frame(
            img, img, poc=8, rate=50,
            qpa_info={'kbps': 49.8},
            wm_info={'kbps': 48.6, 'ctrl_label': 'QP(-4,+2,+6) P(1,2) alf_sao_off'},
            gt_boxes=[[100.0, 100.0, 180.0, 160.0]],
            qpa_boxes=[],
            wm_boxes=[[100.0, 100.0, 180.0, 160.0, 0.81]],
        )
        self.assertEqual(frame.shape, (380, 960, 3))
        self.assertEqual(frame.dtype, np.uint8)


if __name__ == '__main__':
    unittest.main()

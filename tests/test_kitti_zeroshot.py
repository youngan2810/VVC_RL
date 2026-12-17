import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_heldout_test30 import summarize_test30
from scripts.eval_kitti_zeroshot import (
    ALL_KITTI_METHODS,
    KITTI_SCHEMA,
    compute_center_crop_16_9,
    discover_kitti_tracking,
    parse_kitti_sequence_gt,
)
from vvcrl.config import RATES


class TestKittiZeroShot(unittest.TestCase):
    def test_center_crop_16_9_preserves_aspect_and_even_dims(self):
        x0, y0, cw, ch = compute_center_crop_16_9(1242, 375)
        self.assertEqual((x0, y0, cw, ch), (289, 0, 664, 374))
        self.assertEqual(cw % 2, 0)
        self.assertEqual(ch % 2, 0)
        self.assertAlmostEqual(cw / ch, 16.0 / 9.0, delta=0.01)

    def test_parse_kitti_sequence_gt_crops_filters_and_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            lbl = Path(tmp) / '0000.txt'
            lines = [
                # Frame 0: Centered Car inside [288, 954] -> kept & scaled to 480x320
                '0 1 Car 0 0 -1.5 500.0 150.0 742.0 300.0 1.5 1.6 4.0 1.0 1.0 10.0 0.0',
                # Frame 0: Edge Car mostly outside crop (< 40% visible inside [288, 954]) -> dropped
                '0 2 Car 0 0 -1.5 200.0 150.0 310.0 300.0 1.5 1.6 4.0 -5.0 1.0 10.0 0.0',
                # Frame 0: Non-Car classes -> ignored
                '0 3 Pedestrian 0 0 0.0 550.0 120.0 620.0 320.0 1.7 0.6 0.8 0.0 1.0 8.0 0.0',
                '0 4 Van 0 0 0.0 520.0 130.0 700.0 310.0 1.8 1.9 4.5 0.0 1.0 9.0 0.0',
                '0 -1 DontCare -1 -1 -10 500.0 120.0 700.0 320.0 -1 -1 -1 -1000 -1000 -1000 -10',
                # Frame 2 (not divisible by stride=4) -> skipped
                '2 1 Car 0 0 -1.5 500.0 150.0 742.0 300.0 1.5 1.6 4.0 1.0 1.0 10.0 0.0',
                # Frame 4: Valid tiny car (2 px wide at 480x320) -> dropped by min_box_px=6
                '4 5 Car 0 0 -1.5 600.0 180.0 602.0 210.0 1.5 1.6 4.0 0.0 1.0 50.0 0.0',
                # Frame 16 >= frames=16 -> skipped
                '16 1 Car 0 0 -1.5 500.0 150.0 742.0 300.0 1.5 1.6 4.0 1.0 1.0 10.0 0.0',
            ]
            lbl.write_text('\n'.join(lines) + '\n', encoding='utf-8')
            gt = parse_kitti_sequence_gt(lbl, seq_idx=0, seq_id='0000', w_src=1242, h_src=375, frames=16, gt_stride=4)
            self.assertEqual(gt['crop_rect'], [289, 0, 664, 374])
            self.assertEqual(len(gt['frames']), 4)  # poc 0, 4, 8, 12
            self.assertEqual(gt['total_car_boxes'], 1)
            f0 = gt['frames'][0]
            self.assertEqual(f0['poc'], 0)
            self.assertEqual(len(f0['boxes']), 1)
            bx1, by1, bx2, by2 = f0['boxes'][0]
            self.assertAlmostEqual(bx1, (500.0 - 289.0) * (480.0 / 664.0), places=4)
            self.assertAlmostEqual(bx2, (742.0 - 289.0) * (480.0 / 664.0), places=4)
            self.assertAlmostEqual(by1, 150.0 * (320.0 / 374.0), places=4)
            self.assertAlmostEqual(by2, 300.0 * (320.0 / 374.0), places=4)

    def test_discover_kitti_tracking_prefers_image02_and_filters_short(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Valid sequence 0001 with both image_02 and image_03 + oxts noise
            for sub, count in [
                ('data_tracking_image_2/training/image_02/0001', 10),
                ('data_tracking_image_2/training/image_03/0001', 10),
                ('data_tracking_image_2/training/image_02/0002', 4),  # too short
            ]:
                d = root / sub
                d.mkdir(parents=True)
                for idx in range(count):
                    (d / f'{idx:06d}.png').write_bytes(b'png')
            lbl_dir = root / 'data_tracking_label_2/training/label_02'
            lbl_dir.mkdir(parents=True)
            (lbl_dir / '0001.txt').write_text(
                '0 1 Car 0 0 -1.5 500 150 700 300 1.5 1.6 4.0 1 1 10 0\n',
                encoding='utf-8',
            )
            (lbl_dir / '0002.txt').write_text(
                '0 1 Car 0 0 -1.5 500 150 700 300 1.5 1.6 4.0 1 1 10 0\n',
                encoding='utf-8',
            )
            oxts = root / 'data_tracking_oxts/training/oxts'
            oxts.mkdir(parents=True)
            (oxts / '0001.txt').write_text('49.01 8.43 112.5 0.01 0.02 0.03\n', encoding='utf-8')

            found = discover_kitti_tracking(root, frames=8)
            self.assertEqual(list(found.keys()), ['0001'])
            self.assertIn('image_02', found['0001']['img_dir'].as_posix())
            self.assertIn('label_02', found['0001']['label_path'].as_posix())
            self.assertEqual(len(found['0001']['img_files']), 8)

    def test_discover_kitti_tracking_never_picks_testing_over_training_and_supports_label_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            img_root = base / 'images'
            lbl_root = base / 'labels'
            for sub, count in [
                ('data_tracking_image_2/testing/image_02/0000', 10),
                ('data_tracking_image_2/training/image_02/0000', 10),
                ('data_tracking_image_2/testing/image_02/0005', 10),
            ]:
                d = img_root / sub
                d.mkdir(parents=True)
                for idx in range(count):
                    (d / f'{idx:06d}.png').write_bytes(b'png')
            calib_dir = img_root / 'kitti_tracking/testing/calib'
            calib_dir.mkdir(parents=True)
            (calib_dir / '0000.txt').write_text('P0: 7.215377e+02 0.0 6.095593e+02 0.0\n', encoding='utf-8')

            lbl_dir = lbl_root / 'training/label_02'
            lbl_dir.mkdir(parents=True)
            (lbl_dir / '0000.txt').write_text(
                '0 1 Car 0 0 -1.5 500 150 700 300 1.5 1.6 4.0 1 1 10 0\n',
                encoding='utf-8',
            )
            (lbl_dir / '0005.txt').write_text(
                '0 1 Car 0 0 -1.5 500 150 700 300 1.5 1.6 4.0 1 1 10 0\n',
                encoding='utf-8',
            )

            found = discover_kitti_tracking(img_root, frames=8, label_root=lbl_root)
            self.assertEqual(list(found.keys()), ['0000'])
            self.assertIn('training', found['0000']['img_dir'].as_posix())
            self.assertNotIn('testing', found['0000']['img_dir'].as_posix())
            self.assertEqual(found['0000']['label_path'], lbl_root / 'training/label_02/0000.txt')

    def test_summarize_test30_handles_all_kitti_method_keys(self):
        gt_map = {
            '0000': {
                'frames': [{'image_id': 1, 'video_id': '0000', 'poc': 0, 'boxes': [[100.0, 100.0, 220.0, 200.0]]}],
            }
        }
        methods = ('qpa', 'saliency_roi_qp', 'sac_cs', 'ppo_cs', 'wm_mpc_cs')
        self.assertTrue(set(methods).issubset(set(ALL_KITTI_METHODS)))
        all_results = {}
        for m_idx, m in enumerate(methods):
            rows = []
            for r_idx, rate in enumerate(RATES):
                ap_boost = 0.03 * m_idx + 0.05 * r_idx
                score = min(0.99, 0.55 + ap_boost)
                rows.append({
                    'schema': KITTI_SCHEMA,
                    'method': 'd8_rl' if m.endswith('_cs') else m,
                    'video': '0000',
                    'rate': rate,
                    'frames': 256,
                    'duration_seconds': 256.0 / 30.0,
                    'budget_bits': rate * 1000.0 * (256.0 / 30.0),
                    'bits': int(rate * 950.0 * (256.0 / 30.0)),
                    'actual_kbps': float(rate) * 0.95,
                    'psnr_y_10bit': 34.0 + r_idx,
                    'native_encode_ms_total': 20000.0 - 200.0 * m_idx,
                    'native_encode_ms_per_frame': (20000.0 - 200.0 * m_idx) / 256.0,
                    'clip_ap': {'ap50_95': 0.15 + ap_boost, 'ap50': 0.35 + ap_boost},
                    'predictions': [{'image_id': 1, 'boxes': [[100.0, 100.0, 220.0, 200.0, score]]}],
                    'timing_ms_per_frame': {'state': 1.0, 'decision': 0.5, 'encode_handshake': 80.0, 'detector_ap': 2.0},
                })
            all_results[m] = rows
        msum, comps = summarize_test30(all_results, gt_map, methods, rate_tolerance=0.02)
        for m in methods:
            self.assertTrue(msum[m]['complete'])
            if m != 'qpa':
                self.assertIn(f'{m}_vs_qpa', comps)
                self.assertEqual(comps[f'{m}_vs_qpa']['strict_cap_passed'], 5)


if __name__ == '__main__':
    unittest.main()

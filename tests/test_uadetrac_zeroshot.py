import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_heldout_test30 import summarize_test30
from scripts.eval_uadetrac_zeroshot import (
    ALL_UADETRAC_METHODS,
    UADETRAC_SCHEMA,
    discover_uadetrac,
    parse_uadetrac_sequence_gt,
    select_diverse_sequences,
)
from vvcrl.config import RATES


SAMPLE_XML = """<?xml version="1.0" encoding="utf-8"?>
<sequence name="MVI_39031">
  <sequence_attribute camera_state="unstable" sence_weather="cloudy"/>
  <frame num="1" density="3">
    <target_list>
      <target id="1">
        <box left="100.0" top="100.0" width="200.0" height="120.0"/>
        <attribute vehicle_type="car" orientation="10.0"/>
      </target>
      <target id="2">
        <box left="300.0" top="120.0" width="140.0" height="160.0"/>
        <attribute vehicle_type="bus"/>
      </target>
      <target id="3">
        <box left="500.0" top="140.0" width="120.0" height="100.0"/>
        <attribute vehicle_type="van"/>
      </target>
    </target_list>
  </frame>
  <frame num="2" density="1">
    <target_list>
      <target id="1">
        <box left="104.0" top="100.0" width="200.0" height="120.0"/>
        <attribute vehicle_type="car"/>
      </target>
    </target_list>
  </frame>
  <frame num="5" density="2">
    <target_list>
      <target id="4">
        <box left="400.0" top="200.0" width="4.0" height="20.0"/>
        <attribute vehicle_type="car"/>
      </target>
    </target_list>
  </frame>
</sequence>
"""


class TestUadetracZeroShot(unittest.TestCase):
    def test_discover_uadetrac_prefers_test_xml_and_supports_xml_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            img_root = base / 'DETRAC-Images'
            xml_root = base / 'xml_repo'
            for seq, n in [('MVI_20011', 10), ('MVI_39031', 10), ('MVI_39051', 10), ('MVI_39211', 10), ('MVI_39999', 4)]:
                d = img_root / seq
                d.mkdir(parents=True)
                for idx in range(1, n + 1):
                    (d / f'img{idx:05d}.jpg').write_bytes(b'jpg')
            train_xml = xml_root / 'DETRAC-Train-Annotations-XML'
            test_xml = xml_root / 'DETRAC-Test-Annotations-XML'
            train_xml.mkdir(parents=True)
            test_xml.mkdir(parents=True)
            (train_xml / 'MVI_20011_v3.xml').write_text('<sequence name="MVI_20011"></sequence>', encoding='utf-8')
            for s in ('MVI_39031', 'MVI_39051', 'MVI_39211', 'MVI_39999'):
                (test_xml / f'{s}_v3.xml').write_text(SAMPLE_XML, encoding='utf-8')

            found = discover_uadetrac(img_root, frames=8, xml_root=xml_root, prefer_test=True)
            self.assertEqual(sorted(found.keys()), ['MVI_39031', 'MVI_39051', 'MVI_39211'])
            for sid in found:
                self.assertTrue(found[sid]['is_test'])
                self.assertEqual(len(found[sid]['img_files']), 8)

    def test_select_diverse_sequences_picks_uniform_subset(self):
        disc = {f'MVI_{39000 + i}': {'idx': i} for i in range(40)}
        picked = select_diverse_sequences(disc, max_seqs=15)
        self.assertEqual(len(picked), 15)
        keys = sorted(picked.keys())
        self.assertEqual(keys[0], 'MVI_39000')
        self.assertEqual(keys[-1], 'MVI_39039')

    def test_parse_uadetrac_sequence_gt_converts_1based_and_filters_car_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml_p = Path(tmp) / 'MVI_39031.xml'
            xml_p.write_text(SAMPLE_XML, encoding='utf-8')
            gt = parse_uadetrac_sequence_gt(xml_p, seq_idx=0, seq_id='MVI_39031', w_src=960, h_src=540, frames=8, gt_stride=4)
            self.assertEqual(gt['weather'], 'cloudy')
            self.assertEqual(gt['camera_state'], 'unstable')
            self.assertEqual(len(gt['frames']), 2)  # poc 0 (num=1) and poc 4 (num=5)
            self.assertEqual(gt['total_car_boxes'], 1)
            f0 = gt['frames'][0]
            self.assertEqual(f0['poc'], 0)
            bx1, by1, bx2, by2 = f0['boxes'][0]
            self.assertAlmostEqual(bx1, 100.0 * (480.0 / 960.0), places=4)
            self.assertAlmostEqual(bx2, 300.0 * (480.0 / 960.0), places=4)
            self.assertAlmostEqual(by1, 100.0 * (320.0 / 540.0), places=4)
            self.assertAlmostEqual(by2, 220.0 * (320.0 / 540.0), places=4)

    def test_summarize_test30_supports_all_7_uadetrac_methods(self):
        gt_map = {'MVI_39031': {'frames': [{'image_id': 1, 'video_id': 'MVI_39031', 'poc': 0, 'boxes': [[50.0, 60.0, 150.0, 140.0]]}]}}
        all_results = {}
        for m_idx, m in enumerate(ALL_UADETRAC_METHODS):
            rows = []
            for r_idx, rate in enumerate(RATES):
                ap_boost = 0.02 * m_idx + 0.05 * r_idx
                score = min(0.99, 0.50 + ap_boost)
                rows.append({
                    'schema': UADETRAC_SCHEMA,
                    'method': 'd8_rl' if m.endswith('_cs') else m,
                    'video': 'MVI_39031',
                    'rate': rate,
                    'frames': 256,
                    'duration_seconds': 256.0 / 30.0,
                    'budget_bits': rate * 1000.0 * (256.0 / 30.0),
                    'bits': int(rate * 960.0 * (256.0 / 30.0)),
                    'actual_kbps': float(rate) * 0.96,
                    'psnr_y_10bit': 33.0 + r_idx,
                    'native_encode_ms_total': 20000.0 - 150.0 * m_idx,
                    'native_encode_ms_per_frame': (20000.0 - 150.0 * m_idx) / 256.0,
                    'clip_ap': {'ap50_95': 0.12 + ap_boost, 'ap50': 0.30 + ap_boost},
                    'predictions': [{'image_id': 1, 'boxes': [[50.0, 60.0, 150.0, 140.0, score]]}],
                    'timing_ms_per_frame': {'state': 1.0, 'decision': 0.5, 'encode_handshake': 75.0, 'detector_ap': 2.0},
                })
            all_results[m] = rows
        msum, comps = summarize_test30(all_results, gt_map, ALL_UADETRAC_METHODS, rate_tolerance=0.02)
        for m in ALL_UADETRAC_METHODS:
            self.assertTrue(msum[m]['complete'])
            if m != 'qpa':
                self.assertIn(f'{m}_vs_qpa', comps)
                self.assertEqual(comps[f'{m}_vs_qpa']['strict_cap_passed'], 5)


if __name__ == '__main__':
    unittest.main()

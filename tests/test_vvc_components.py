import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_vvc_components_test30 import (
    BATCH_PRESETS,
    COMPONENT_SPECS,
    _clean_env,
    _make_synthetic_textured_yuv,
    _sanitize_pred_boxes,
    build_component_command,
    format_bd_rate,
    merge_component_reports,
    summarize_components,
)
from vvcrl.config import RATES, Profile, digest
from vvcrl.metrics import coco_ap

LOCAL_VVENC = ROOT / 'vendor' / 'vvenc' / 'bin' / 'release-static' / 'vvencapp.exe'


def _parse_additional(cmd):
    idx = cmd.index('--additional')
    tokens = [t for t in cmd[idx + 1].split(':') if t]
    out = {}
    for tok in tokens:
        k, v = tok.split('=', 1)
        assert k not in out, f'Duplicate key in --additional: {k}'
        out[k] = v
    return out


class TestVvcComponents(unittest.TestCase):
    def test_component_specs_and_batches(self):
        self.assertEqual(len(COMPONENT_SPECS), 16)
        self.assertIn('anchor_qpa', COMPONENT_SPECS)
        self.assertEqual(BATCH_PRESETS['batch1'][0], 'anchor_qpa')
        self.assertEqual(BATCH_PRESETS['batch2'][0], 'anchor_qpa')
        self.assertEqual(BATCH_PRESETS['batch3'][0], 'anchor_qpa')
        b1, b2, b3 = set(BATCH_PRESETS['batch1']), set(BATCH_PRESETS['batch2']), set(BATCH_PRESETS['batch3'])
        union = b1 | b2 | b3
        self.assertEqual(union, set(COMPONENT_SPECS.keys()))
        self.assertEqual(set(BATCH_PRESETS['all']), set(COMPONENT_SPECS.keys()))
        # Overlap between any two batches is strictly anchor_qpa
        self.assertEqual(b1 & b2, {'anchor_qpa'})
        self.assertEqual(b1 & b3, {'anchor_qpa'})
        self.assertEqual(b2 & b3, {'anchor_qpa'})

        prof = Profile(frames=256)
        for name, spec in COMPONENT_SPECS.items():
            cmd = build_component_command('vvencapp', 'in.yuv', 'out.266', prof, 120, spec)
            qidx = cmd.index('--qpa')
            self.assertEqual(cmd[qidx + 1], str(spec['qpa']))
            add = _parse_additional(cmd)
            if name == 'mctf_off':
                self.assertEqual(add.get('MCTF'), '0')
                self.assertEqual(add.get('BIM'), '0')
                self.assertEqual(add.get('PerceptQPATempFiltIPic'), '0')
            elif name == 'dbf_off':
                self.assertEqual(add.get('LoopFilterDisable'), '1')
                self.assertEqual(add.get('EDO'), '0')
            elif name == 'alf_off':
                self.assertEqual(add.get('ALF'), '0')
                self.assertEqual(add.get('CCALF'), '0')
            elif name == 'sao_alf_off':
                self.assertEqual(add.get('SAO'), '0')
                self.assertEqual(add.get('ALF'), '0')
                self.assertEqual(add.get('CCALF'), '0')
            elif name == 'depquant_off':
                self.assertEqual(add.get('DepQuant'), '0')
            elif name == 'transform_new_off':
                self.assertEqual(add.get('LFNST'), '0')
                self.assertEqual(add.get('MTSImplicit'), '0')
            elif name == 'chroma_cc_off':
                self.assertEqual(add.get('JointCbCr'), '0')
                self.assertEqual(add.get('LMChroma'), '0')

        # Duplicate key must raise
        bad_spec = {'qpa': 1, 'extra_additional': ('GOPSize=16',)}
        with self.assertRaises(ValueError):
            build_component_command('vvencapp', 'in.yuv', 'out.266', prof, 120, bad_spec)

    @unittest.skipUnless(LOCAL_VVENC.is_file(), 'Local compiled vvencapp.exe not found')
    def test_live_vvenc_all_cli_configs_smoke(self):
        env = _clean_env()
        prof = Profile(frames=32).validate()
        cli_methods = [k for k, v in COMPONENT_SPECS.items() if v['mode'] == 'cli']
        self.assertEqual(len(cli_methods), 15)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            yuv = _make_synthetic_textured_yuv(tdir / 'synth_32.yuv', frames=32)
            shas = {}
            bits_map = {}
            for m in cli_methods:
                spec = COMPONENT_SPECS[m]
                stream = tdir / f'{m}.266'
                cmd = build_component_command(LOCAL_VVENC, yuv, stream, prof, 120, spec)
                res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
                self.assertEqual(res.returncode, 0, f'{m} failed: {res.stderr[-800:]}')
                self.assertTrue(stream.is_file() and stream.stat().st_size > 0, f'{m} empty bitstream')
                shas[m] = digest(stream)
                bits_map[m] = stream.stat().st_size * 8

            anchor_sha = shas['anchor_qpa']
            for m in cli_methods:
                if m == 'anchor_qpa':
                    continue
                self.assertNotEqual(
                    shas[m], anchor_sha,
                    f'CLI config {m} produced identical bitstream to anchor_qpa (bits={bits_map[m]})',
                )

    def test_summarize_and_merge_reports(self):
        videos = ['v1']
        test_gt = {
            'v1': {
                'frames': [
                    {'image_id': 1, 'video_id': 'v1', 'poc': 0, 'boxes': [[10, 10, 50, 50], [100, 100, 150, 150]]},
                    {'image_id': 2, 'video_id': 'v1', 'poc': 6, 'boxes': [[20, 20, 60, 60]]},
                ],
                'gt_sha256': 'dummy',
            }
        }

        def make_rows(method, kbps_scale, hit_second, enc_ms, psnr_shift=0.0):
            rows = []
            for ri, rate in enumerate(RATES):
                # Higher rate slightly improves detection confidence
                conf_hi = 0.85
                conf_mid = 0.15 + 0.20 * ri  # crosses 0.25 at ri>=1
                boxes_f1 = [[10, 10, 50, 50, conf_hi]]
                if hit_second or ri >= 2:
                    boxes_f1.append([100, 100, 150, 150, conf_mid])
                # Add a false positive for anchor at low rate to verify precision deltas
                if method == 'anchor_qpa' and ri < 3:
                    boxes_f1.append([300, 200, 340, 240, 0.40])
                boxes_f2 = [[20, 20, 60, 60, conf_hi]]
                preds = [
                    {'image_id': 1, 'boxes': boxes_f1},
                    {'image_id': 2, 'boxes': boxes_f2},
                ]
                dur = 256.0 / 30.0
                actual_kbps = rate * kbps_scale
                bits = int(round(actual_kbps * 1000.0 * dur))
                rows.append({
                    'video': 'v1',
                    'rate': rate,
                    'duration_seconds': dur,
                    'budget_bits': float(rate * 1000.0 * dur),
                    'bits': bits,
                    'actual_kbps': actual_kbps,
                    'psnr_y_10bit': 32.0 + ri * 1.5 + psnr_shift,
                    'native_encode_ms_total': enc_ms * 256.0,
                    'native_encode_ms_per_frame': enc_ms,
                    'predictions': preds,
                    'timing_ms_per_frame': {'state': 0.0, 'decision': 0.0, 'encode_handshake': enc_ms, 'detector_ap': 1.0},
                })
            return rows

        # Batch 1
        r1_all = {
            'anchor_qpa': make_rows('anchor_qpa', 1.00, hit_second=False, enc_ms=200.0, psnr_shift=0.0),
            'qpa_off': make_rows('qpa_off', 0.98, hit_second=True, enc_ms=180.0, psnr_shift=0.4),
        }
        ms1, c1 = summarize_components(r1_all, test_gt, ['anchor_qpa', 'qpa_off'])
        self.assertIn('qpa_off_vs_anchor', c1)
        self.assertAlmostEqual(c1['qpa_off_vs_anchor']['mean_delta_encode_time_pct_vs_anchor'], -10.0, places=4)
        self.assertGreater(c1['qpa_off_vs_anchor']['mean_delta_precision_pp'], 0.0)
        self.assertGreater(c1['qpa_off_vs_anchor']['mean_delta_recall_pp'], 0.0)
        self.assertAlmostEqual(ms1['anchor_qpa']['rd_curves'][0]['precision_025'], 2.0 / 3.0, places=4)
        self.assertAlmostEqual(ms1['anchor_qpa']['rd_curves'][0]['recall_025'], 2.0 / 3.0, places=4)

        # Batch 2 with a different VM anchor speed (250 ms vs 200 ms) but identical RD curves
        r2_all = {
            'anchor_qpa': make_rows('anchor_qpa', 1.00, hit_second=False, enc_ms=250.0, psnr_shift=0.0),
            'mctf_off': make_rows('mctf_off', 0.99, hit_second=True, enc_ms=225.0, psnr_shift=-0.2),
        }
        ms2, c2 = summarize_components(r2_all, test_gt, ['anchor_qpa', 'mctf_off'])
        self.assertAlmostEqual(c2['mctf_off_vs_anchor']['mean_delta_encode_time_pct_vs_anchor'], -10.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p1 = tdir / 'b1.json'
            p2 = tdir / 'b2.json'
            p_out = tdir / 'merged.json'
            p1.write_text(json.dumps({'batch': 'batch1', 'videos': 1, 'frames': 256, 'rates': list(RATES), 'methods': ms1, 'comparisons': c1}), encoding='utf8')
            p2.write_text(json.dumps({'batch': 'batch2', 'videos': 1, 'frames': 256, 'rates': list(RATES), 'methods': ms2, 'comparisons': c2}), encoding='utf8')
            merged = merge_component_reports([p1, p2], p_out)
            self.assertEqual(set(merged['methods'].keys()), {'anchor_qpa', 'qpa_off', 'mctf_off'})
            self.assertAlmostEqual(merged['comparisons']['qpa_off_vs_anchor']['mean_delta_encode_time_pct_vs_anchor'], -10.0, places=4)
            self.assertAlmostEqual(merged['comparisons']['mctf_off_vs_anchor']['mean_delta_encode_time_pct_vs_anchor'], -10.0, places=4)
            self.assertEqual(merged['comparisons']['qpa_off_vs_anchor']['source_batch'], 'batch1')
            self.assertEqual(merged['comparisons']['mctf_off_vs_anchor']['source_batch'], 'batch2')

    def test_merge_tolerance_and_none_bd_rate_formatting(self):
        self.assertEqual(format_bd_rate(None), 'N/A')
        self.assertEqual(format_bd_rate(-12.345), '-12.35%')
        self.assertEqual(format_bd_rate(4.2), '+4.20%')

        def _rep(batch, method, ap50_anchor):
            rd_a = [{'target_kbps': r, 'actual_kbps': float(r), 'ap50': ap50_anchor, 'ap50_95': 0.3,
                     'precision_025': 0.5, 'recall_025': 0.5, 'f1_025': 0.5, 'psnr_y_10bit': 35.0} for r in RATES]
            rd_m = [{'target_kbps': r, 'actual_kbps': float(r), 'ap50': 0.5, 'ap50_95': 0.3,
                     'precision_025': 0.5, 'recall_025': 0.5, 'f1_025': 0.5, 'psnr_y_10bit': 35.0} for r in RATES]
            return {
                'batch': batch, 'videos': 1, 'frames': 256, 'rates': list(RATES),
                'methods': {
                    'anchor_qpa': {'group': 'anchor', 'rd_curves': rd_a},
                    method: {'group': 'bit_alloc', 'rd_curves': rd_m},
                },
                'comparisons': {
                    f'{method}_vs_anchor': {
                        'group': 'bit_alloc',
                        'bd_ap50': {'bd_rate_percent': None},
                        'bd_ap50_95': {'bd_rate_percent': -5.0},
                        'mean_delta_encode_time_pct_vs_anchor': -2.0,
                    }
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p1 = tdir / 'r1.json'
            p_ok = tdir / 'r_ok.json'
            p_bad = tdir / 'r_bad.json'
            p1.write_text(json.dumps(_rep('batch1', 'qpa_off', 0.50000)), encoding='utf8')
            p_ok.write_text(json.dumps(_rep('batch2', 'mctf_off', 0.50005)), encoding='utf8')
            p_bad.write_text(json.dumps(_rep('batch2', 'mctf_off', 0.50100)), encoding='utf8')
            merged = merge_component_reports([p1, p_ok], tdir / 'm.json')
            self.assertEqual(set(merged['methods'].keys()), {'anchor_qpa', 'qpa_off', 'mctf_off'})
            with self.assertRaises(ValueError):
                merge_component_reports([p1, p_bad], tdir / 'm2.json')

    def test_sanitize_pred_boxes_drops_degenerate_boxes(self):
        raw = [
            [10.0, 20.0, 50.0, 60.0, 0.85],          # valid
            [0.0, 15.0, 0.0, 45.0, 0.002],           # zero-width border box
            [10.0, 320.0, 40.0, 320.0, 0.003],       # zero-height border box
            [50.0, 20.0, 40.0, 60.0, 0.50],          # inverted x
            [10.0, 70.0, 50.0, 60.0, 0.50],          # inverted y
            [10.0, float('nan'), 50.0, 60.0, 0.40],  # non-finite
            [10.0, 20.0, 50.0, 60.0, 1.05],          # score > 1
            [10.0, 20.0, 50.0, 60.0, -0.01],         # score < 0
            [12.5, 22.5, 48.0, 58.0, 0.001],         # valid low-conf
        ]
        cleaned = _sanitize_pred_boxes(raw)
        self.assertEqual(cleaned, [
            [10.0, 20.0, 50.0, 60.0, 0.85],
            [12.5, 22.5, 48.0, 58.0, 0.001],
        ])
        gt = [{'image_id': 1, 'video_id': 'v1', 'poc': 0, 'boxes': [[10.0, 20.0, 50.0, 60.0]]}]
        ap = coco_ap(gt, [{'image_id': 1, 'boxes': cleaned}])
        self.assertAlmostEqual(ap['ap50'], 1.0, places=4)


if __name__ == '__main__':
    unittest.main()

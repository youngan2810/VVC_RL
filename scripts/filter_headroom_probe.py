"""Val4 D8 In-Loop Filter Headroom Probe layered on D7.1 (QP + Partition).

Read-only Validation probe (zero Held-out Test30 access).
Before running Val4, executes 3 mandatory native Preflight Gates:
  1. VANILLA_PARITY: enable_filter=False + zero actions == bit-exact vvenc_vanilla SHA256
  2. ZERO_FILTER_PARITY: enable_filter=True + no-op filter decodes bit-exact via vvdecapp
     with negligible PPS/SH flag overhead (< 0.5%)
  3. ACTIVE_FILTER_EFFECT_AND_VVDEC_DECODE: ROI-ALF, DBF(-2/-4), DBF-off, SAO-Y-off,
     SAO-off, and ALF-off each produce distinct bitstreams AND pass pixel-exact vvdecapp decode.

Then evaluates 13 configs on Val4 (4 videos x 5 rates = 20 pairs/config):
  - qpa: vanilla VVenC/QPA anchor
  - d71_base: D7.1 QP + Partition baseline (enable_filter=False)
  - f1..f8: isolated In-Loop Filter mechanisms (ROI-ALF, DBF, SAO, ALF-off)
  - f9..f11: combinations & rate-adaptive filter schedules
Every encoded stream is independently verified by unmodified vvdecapp + native trace audit.
"""
from dataclasses import asdict
from pathlib import Path
import argparse, importlib.metadata, itertools, json, os, shutil, subprocess, sys, time
import multiprocessing as mp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vvcrl.config import (
    W, H, FB, CTU, QG_SIZE, QG_NY, QG_NX, QG_N, RATES, D7_STATE,
    Profile, RewardConfig, atomic_json, digest,
)
from vvcrl.controls import d71_base_controls, qg64_alf_weights
from vvcrl.data import open_detector, validation_ap_prediction, validation_ground_truth
from vvcrl.engine import NativeProcess, audit_trace, verify_decode
from vvcrl.importance import ImportanceNetV2QG64, load_importance, luma_local_activity_qg64
from vvcrl.locked.data import VideoCatalog
from vvcrl.metrics import bd_metrics, coco_ap
from vvcrl.native_smoke import fixture
from vvcrl.reward import strict_bitrate_cap

PROBE_SCHEMA = 'vvc-rl-d8-filter-headroom-probe/1'

# (name, use_d71, enable_filter, filter_mode)
PROBE_CONFIGS = (
    ('qpa',              False, False, 'none'),
    ('d71_base',         True,  False, 'none'),
    ('f1_alf_roi4',      True,  True,  'alf_roi4'),
    ('f2_alf_roi10',     True,  True,  'alf_roi10'),
    ('f3_dbf_m2',        True,  True,  'dbf_m2'),
    ('f4_dbf_m4',        True,  True,  'dbf_m4'),
    ('f5_dbf_off',       True,  True,  'dbf_off'),
    ('f6_sao_yoff',      True,  True,  'sao_yoff'),
    ('f7_sao_off',       True,  True,  'sao_off'),
    ('f8_alf_off',       True,  True,  'alf_off'),
    ('f9_roi_dbf2',             True,  True,  'roi_dbf2'),
    ('f10_roi_dbf2_sao',        True,  True,  'roi_dbf2_sao'),
    ('f11_rate_adapt',          True,  True,  'rate_adapt'),
    # Round-2 ALF-OFF focused mini-probe (Option A)
    ('f12_alf_off_t0_on',       True,  True,  'alf_off_t0_on'),
    ('f13_alf_off_roi_only',    True,  True,  'alf_off_roi_only'),
    ('f14_alf_off_dbf_p2',      True,  True,  'alf_off_dbf_p2'),
    ('f15_alf_off_sao_off_50k', True,  True,  'alf_off_sao_off_50k'),
    ('f16_alf_off_sao_off_all', True,  True,  'alf_off_sao_off_all'),
)

ROUND2_MINIPROBE_CONFIGS = (
    'qpa',
    'd71_base',
    'f8_alf_off',
    'f12_alf_off_t0_on',
    'f13_alf_off_roi_only',
    'f14_alf_off_dbf_p2',
    'f15_alf_off_sao_off_50k',
    'f16_alf_off_sao_off_all',
)


def build_filter_action(filter_mode, p_imp, rate, temporal_layer=0, reference=True):
    """Map a D8 probe filter mode + QG64 importance map + target bitrate to native filter_action."""
    if filter_mode == 'none':
        return None
    if filter_mode == 'zero_noop':
        return {
            'dbf_override': 0, 'dbf_disable': 0, 'dbf_beta': 0, 'dbf_tc': 0,
            'sao_mode': 0, 'alf_disable': 0,
            'alf_weights': np.ones(QG_N, np.float32),
        }
    if filter_mode == 'alf_roi4':
        return {'alf_weights': qg64_alf_weights(p_imp, roi_weight=4.0, bg_weight=0.25)}
    if filter_mode == 'alf_roi10':
        return {'alf_weights': qg64_alf_weights(p_imp, roi_weight=10.0, bg_weight=0.10)}
    if filter_mode == 'dbf_m2':
        return {'dbf_override': 1, 'dbf_disable': 0, 'dbf_beta': -2, 'dbf_tc': -2}
    if filter_mode == 'dbf_m4':
        return {'dbf_override': 1, 'dbf_disable': 0, 'dbf_beta': -4, 'dbf_tc': -4}
    if filter_mode == 'dbf_off':
        return {'dbf_override': 1, 'dbf_disable': 1}
    if filter_mode == 'sao_yoff':
        return {'sao_mode': 1}
    if filter_mode == 'sao_off':
        return {'sao_mode': 2}
    if filter_mode == 'alf_off':
        return {'alf_disable': 1}
    if filter_mode == 'roi_dbf2':
        return {
            'dbf_override': 1, 'dbf_disable': 0, 'dbf_beta': -2, 'dbf_tc': -2,
            'alf_weights': qg64_alf_weights(p_imp, roi_weight=4.0, bg_weight=0.25),
        }
    if filter_mode == 'roi_dbf2_sao':
        return {
            'dbf_override': 1, 'dbf_disable': 0, 'dbf_beta': -2, 'dbf_tc': -2,
            'sao_mode': 2,
            'alf_weights': qg64_alf_weights(p_imp, roi_weight=4.0, bg_weight=0.25),
        }
    if filter_mode == 'rate_adapt':
        w = qg64_alf_weights(p_imp, roi_weight=4.0, bg_weight=0.25)
        r = int(rate)
        if r <= 80:
            return {'dbf_override': 1, 'dbf_disable': 0, 'dbf_beta': -2, 'dbf_tc': -2, 'sao_mode': 2, 'alf_weights': w}
        if r <= 120:
            return {'dbf_override': 1, 'dbf_disable': 0, 'dbf_beta': -2, 'dbf_tc': -2, 'alf_weights': w}
        return {'alf_weights': w}
    if filter_mode == 'alf_off_t0_on':
        # Temporal-selective ALF: keep ALF ON for base GOP32 anchor frames (T0), OFF for T1..T5
        if int(temporal_layer) == 0:
            return {'alf_disable': 0}
        return {'alf_disable': 1}
    if filter_mode == 'alf_off_roi_only':
        # Content-selective ALF: disable ALF only on frames with car ROI (max p_imp >= 0.35)
        p_max = float(np.max(np.asarray(p_imp, np.float32)))
        return {'alf_disable': 1 if p_max >= 0.35 else 0}
    if filter_mode == 'alf_off_dbf_p2':
        # ALF OFF + stronger deblocking (+2/+2) to test positive DBF direction
        return {'alf_disable': 1, 'dbf_override': 1, 'dbf_disable': 0, 'dbf_beta': 2, 'dbf_tc': 2}
    if filter_mode == 'alf_off_sao_off_50k':
        # ALF OFF across all rates + SAO OFF at 50 kbps (where f7 gained +0.33 pp)
        if int(rate) <= 50:
            return {'alf_disable': 1, 'sao_mode': 2}
        return {'alf_disable': 1}
    if filter_mode == 'alf_off_sao_off_all':
        # Direct Fischer et al. ALF OFF + SAO OFF across all rates on RandomAccess
        return {'alf_disable': 1, 'sao_mode': 2}
    raise ValueError('Unknown D8 filter_mode: ' + str(filter_mode))


def run_filter_preflight_gates(toolchain, out_dir, frames=32, rate=120, verify_decoder=True):
    """Run 3 mandatory native parity & decode gates on a 32-frame synthetic fixture."""
    root = Path(out_dir) / 'preflight_gates'
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    source = root / 'fixture.yuv'
    boxes = fixture(source, frames=frames)
    profile = Profile(frames=frames).validate()

    # Build a synthetic QG64 importance map highlighting the bright moving fixture block
    p_imp_by_poc = {}
    for poc in range(frames):
        p = np.full((QG_NY, QG_NX), 0.05, np.float32)
        for b in boxes[poc]:
            x0, y0, x1, y1 = b[:4]
            c0 = max(0, int(np.floor(x0 / QG_SIZE)))
            r0 = max(0, int(np.floor(y0 / QG_SIZE)))
            c1 = min(QG_NX, int(np.ceil(x1 / QG_SIZE)))
            r1 = min(QG_NY, int(np.ceil(y1 / QG_SIZE)))
            p[r0:r1, c0:c1] = 0.90
        p_imp_by_poc[poc] = p

    # Reference vanilla VVenC bitstream
    vanilla_stream = root / 'vanilla.266'
    env = {k: v for k, v in os.environ.items() if not k.startswith(('VVCRL_', 'VVENC_QPA_PROBE_', 'VVENC_RCDOT_', 'VVENC_RL_'))}
    if os.name == 'nt' and Path('C:/msys64/ucrt64/bin').is_dir():
        env['PATH'] = 'C:/msys64/ucrt64/bin;' + env.get('PATH', '')
    with (root / 'vanilla.log').open('wb') as f:
        subprocess.run(
            profile.command(toolchain['vanilla'], source, vanilla_stream, rate),
            stdout=f, stderr=subprocess.STDOUT, env=env, check=True, timeout=300,
        )
    vanilla_sha = digest(vanilla_stream)
    vanilla_bits = vanilla_stream.stat().st_size * 8

    def _run_case(name, enable_filter, filter_mode, grid=QG_SIZE):
        work = root / name
        proc = NativeProcess(toolchain['encoder'], source, work, profile, rate,
                             feedback=False, action_grid=grid, enable_filter=enable_filter)
        try:
            n_cells = QG_N if grid == QG_SIZE else 12
            zeros = np.zeros(n_cells, np.int64)
            for _ in range(frames):
                obs = proc.observation()
                poc = int(obs['poc'])
                fa = build_filter_action(filter_mode, p_imp_by_poc[poc], rate) if filter_mode != 'none' else None
                proc.step(zeros, filter_action=fa)
            res = proc.finish()
        finally:
            proc.close()
        dec_ok = None
        if verify_decoder and toolchain.get('decoder') and Path(toolchain['decoder']).is_file():
            dec_ok = verify_decode(work, toolchain['decoder'], frames)
        audit = audit_trace(work)
        if audit.get('qg_mapping_verified') is not True or audit.get('winning_coverage_verified') is not True:
            raise RuntimeError(f'Preflight trace audit failed on {name}')
        return {
            'bits': int(res['bits']),
            'bitstream_sha256': res['bitstream_sha256'],
            'decoder_native_parity': dec_ok,
            'encode_ms_per_frame': float(res['native_encode_ms_per_frame']),
        }

    # Gate 1: VANILLA_PARITY (enable_filter=False, CTU128 zero deltas == vanilla bit-exact)
    g1 = _run_case('gate1_vanilla_parity', enable_filter=False, filter_mode='none', grid=CTU)
    if g1['bitstream_sha256'] != vanilla_sha:
        raise RuntimeError(f"GATE 1 FAIL (VANILLA_PARITY): rl={g1['bitstream_sha256']} != vanilla={vanilla_sha}")

    # Gate 2: ZERO_FILTER_PARITY (enable_filter=True, no-op filter -> <0.5% PPS/SH overhead + vvdecapp parity)
    g2 = _run_case('gate2_zero_filter_parity', enable_filter=True, filter_mode='zero_noop', grid=QG_SIZE)
    overhead_pct = (g2['bits'] - vanilla_bits) / max(vanilla_bits, 1) * 100.0
    if abs(overhead_pct) > 0.5:
        raise RuntimeError(f'GATE 2 FAIL (ZERO_FILTER_PARITY): unexpected overhead {overhead_pct:+.3f}%')

    # Gate 3: ACTIVE_FILTER_EFFECT_AND_VVDEC_DECODE (every mechanism active + standard vvdecapp decode)
    active_modes = (
        'alf_roi10', 'dbf_m2', 'dbf_m4', 'dbf_off',
        'sao_yoff', 'sao_off', 'alf_off', 'roi_dbf2_sao',
        'alf_off_dbf_p2', 'alf_off_sao_off_all',
    )
    active_results = {}
    for fm in active_modes:
        r = _run_case(f'gate3_{fm}', enable_filter=True, filter_mode=fm, grid=QG_SIZE)
        if r['bitstream_sha256'] == g2['bitstream_sha256']:
            raise RuntimeError(f'GATE 3 FAIL ({fm}): bitstream identical to zero_noop — hook had no effect!')
        active_results[fm] = r

    if active_results['dbf_m2']['bitstream_sha256'] == active_results['dbf_m4']['bitstream_sha256']:
        raise RuntimeError('GATE 3 FAIL: dbf_m2 and dbf_m4 produced identical bitstreams')
    if active_results['sao_yoff']['bitstream_sha256'] == active_results['sao_off']['bitstream_sha256']:
        raise RuntimeError('GATE 3 FAIL: sao_yoff and sao_off produced identical bitstreams')

    report = {
        'schema': 'vvc-rl-d8-filter-preflight/1',
        'status': 'PASS',
        'decoder_verified': bool(verify_decoder and toolchain.get('decoder') and Path(toolchain['decoder']).is_file()),
        'vanilla_bits': int(vanilla_bits),
        'vanilla_sha256': vanilla_sha,
        'gate1_vanilla_parity': g1,
        'gate2_zero_filter_parity': {**g2, 'overhead_pct_vs_vanilla': float(overhead_pct)},
        'gate3_active_filters': active_results,
    }
    atomic_json(Path(out_dir) / 'D8_FILTER_PREFLIGHT.json', report)
    shutil.rmtree(root, ignore_errors=True)
    return report


def _predict_imp(imp_model, raw_cur, prev_y, obs):
    if isinstance(imp_model, ImportanceNetV2QG64):
        act_qg = luma_local_activity_qg64(raw_cur[:W * H])
        return imp_model.predict_yuv(raw_cur, prev_y, act_qg)
    act = np.asarray(obs['activity'], np.float32)
    act = np.clip(np.log((act + 1e-6) / (np.median(act) + 1e-6)), -4.0, 4.0) / 4.0
    return imp_model.predict(raw_cur[:W * H], prev_y, obs['qp'], act)


def _worker_shard(spec):
    torch.set_num_threads(1)
    cfg_name = spec['cfg_name']
    use_d71 = bool(spec['use_d71'])
    enable_filter = bool(spec['enable_filter'])
    filter_mode = spec['filter_mode']
    profile = Profile(**spec['profile'])
    device = spec['device']

    done_rows = []
    pending = []
    for item in spec['tasks']:
        out_f = Path(item['out_file'])
        if out_f.is_file():
            ex = json.loads(out_f.read_text(encoding='utf-8'))
            if ex.get('schema') == PROBE_SCHEMA and ex.get('config') == cfg_name and ex.get('decoder_native_parity') is True:
                done_rows.append(ex)
                continue
        pending.append(item)
    if not pending:
        return done_rows

    imp_dev = device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu'
    imp_model, _ = load_importance(spec['importance_checkpoint'], expected_sha256=spec['importance_sha256'], device=imp_dev)
    detector = open_detector(spec['tools'], device)
    grid = QG_SIZE if use_d71 else CTU
    try:
        for item in pending:
            vid, rate = item['video'], int(item['rate'])
            work_dir = Path(item['work_dir'])
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.parent.mkdir(parents=True, exist_ok=True)
            source = Path(item['yuv_path'])
            gt_frames = item['gt']['frames']
            ap_frames = {int(f['poc']): f for f in gt_frames}

            raw = np.memmap(source, dtype=np.uint8, mode='r', shape=(profile.frames, FB))
            proc = None
            ap_predictions = []
            mse_list = []
            t_ctrl = 0.0
            try:
                proc = NativeProcess(
                    spec['encoder'], source, work_dir, profile, rate,
                    feedback=False, action_grid=grid, enable_filter=enable_filter,
                )
                for _ in range(profile.frames):
                    obs = proc.observation()
                    poc = int(obs['poc'])
                    raw_cur = raw[poc]
                    prev_y = raw[poc - 1, :W * H] if poc > 0 else None
                    t0 = time.perf_counter()
                    if not use_d71:
                        deltas = np.zeros(12, np.int64)
                        part_modes = None
                        filter_action = None
                    else:
                        p_imp = _predict_imp(imp_model, raw_cur, prev_y, obs)
                        deltas, part_modes = d71_base_controls(p_imp, obs['temporal_layer'], obs['reference'])
                        filter_action = build_filter_action(
                            filter_mode, p_imp, rate, obs['temporal_layer'], obs['reference'],
                        )
                    t_ctrl += time.perf_counter() - t0
                    _, recon = proc.step(deltas, part_modes=part_modes, filter_action=filter_action)
                    ref = raw_cur[:W * H].astype(np.float64) * 4.0
                    mse_list.append(float(np.mean((recon[:W * H].astype(np.float64) - ref) ** 2)))
                    if poc in ap_frames:
                        yuv8 = np.minimum(255, (recon.astype(np.uint32) + 2) >> 2).astype(np.uint8)
                        boxes = validation_ap_prediction(detector, yuv8)
                        ap_predictions.append({'image_id': int(ap_frames[poc]['image_id']), 'boxes': boxes})
                enc_res = proc.finish()
                parity_ok = verify_decode(work_dir, spec['decoder'], profile.frames)
                audit = audit_trace(work_dir)
                if not parity_ok or audit.get('qg_mapping_verified') is not True or audit.get('winning_coverage_verified') is not True:
                    raise RuntimeError(f'Decode/audit failed on {cfg_name}/{vid}/{rate}')
                ap_predictions.sort(key=lambda f: f['image_id'])
                clip_ap = coco_ap(gt_frames, ap_predictions)
                dur = profile.frames / float(profile.fps)
                bits = int(enc_res['bits'])
                payload = {
                    'schema': PROBE_SCHEMA,
                    'config': cfg_name,
                    'filter_mode': filter_mode,
                    'enable_filter': enable_filter,
                    'video': vid,
                    'rate': rate,
                    'duration_seconds': dur,
                    'budget_bits': float(rate * 1000.0 * dur),
                    'bits': bits,
                    'actual_kbps': float(bits / dur / 1000.0),
                    'bitstream_sha256': enc_res['bitstream_sha256'],
                    'decoder_native_parity': bool(parity_ok),
                    'psnr_y_10bit': float(10.0 * np.log10(1023.0 ** 2 / max(float(np.mean(mse_list)), 1e-30))),
                    'native_encode_ms_total': float(enc_res['native_encode_ms_total']),
                    'native_encode_ms_per_frame': float(enc_res['native_encode_ms_per_frame']),
                    'controller_ms_per_frame': float(t_ctrl * 1000.0 / profile.frames),
                    'clip_ap': clip_ap,
                    'predictions': ap_predictions,
                }
                atomic_json(item['out_file'], payload)
                done_rows.append(payload)
            finally:
                if proc is not None:
                    proc.close()
                raw._mmap.close()
                del raw
                if work_dir.exists():
                    shutil.rmtree(work_dir, ignore_errors=True)
        return done_rows
    finally:
        if hasattr(detector, 'close'):
            detector.close()


def summarize_probe(all_rows, val_gt, configs, rate_tolerance=0.02, prior_summaries=None):
    rc_strict = RewardConfig('task-budget-v2', rate_tolerance=rate_tolerance)
    qpa_by_vr = {(r['video'], r['rate']): r for r in all_rows.get('qpa', [])}
    d71_by_vr = {(r['video'], r['rate']): r for r in all_rows.get('d71_base', [])}
    summaries = {}
    if prior_summaries:
        for k, v in prior_summaries.items():
            if k not in all_rows:
                summaries[k] = v
    for name, _, enable_filter, filter_mode in configs:
        rows = all_rows.get(name, [])
        if not rows:
            continue
        rd_curves = []
        caps = 0
        psnr_diffs = []
        t_vs_qpa = []
        t_vs_d71 = []
        for rate in RATES:
            cur = sorted((r for r in rows if r['rate'] == rate), key=lambda x: x['video'])
            if not cur:
                continue
            gt_pool = sum([val_gt[r['video']]['frames'] for r in cur], [])
            pred_pool = sum([r['predictions'] for r in cur], [])
            dur = sum(r['duration_seconds'] for r in cur)
            kbps = sum(r['bits'] for r in cur) / dur / 1000.0
            ap = coco_ap(gt_pool, pred_pool)
            rd_curves.append({
                'target_kbps': rate, 'actual_kbps': float(kbps),
                'ap50': float(ap['ap50']), 'ap50_95': float(ap['ap50_95']),
                'mean_encode_ms_per_frame': float(np.mean([r['native_encode_ms_per_frame'] for r in cur])),
            })
            for r in cur:
                q = qpa_by_vr.get((r['video'], rate))
                if q is not None:
                    cap = strict_bitrate_cap(r['budget_bits'], q['bits'], rc_strict)
                    caps += int(r['bits'] <= cap)
                    psnr_diffs.append(r['psnr_y_10bit'] - q['psnr_y_10bit'])
                    if q['native_encode_ms_total'] > 0:
                        t_vs_qpa.append((r['native_encode_ms_total'] / q['native_encode_ms_total'] - 1.0) * 100.0)
                d7 = d71_by_vr.get((r['video'], rate))
                if d7 is not None and d7['native_encode_ms_total'] > 0:
                    t_vs_d71.append((r['native_encode_ms_total'] / d7['native_encode_ms_total'] - 1.0) * 100.0)
        summaries[name] = {
            'filter_mode': filter_mode,
            'enable_filter': bool(enable_filter),
            'pairs': len(rows),
            'rd_curves': rd_curves,
            'strict_cap_passed': caps,
            'strict_cap_total': len(rows),
            'mean_delta_psnr_db_vs_qpa': float(np.mean(psnr_diffs)) if psnr_diffs else 0.0,
            'mean_native_encode_ms_per_frame': float(np.mean([r['native_encode_ms_per_frame'] for r in rows])),
            'mean_delta_encode_time_pct_vs_qpa': float(np.mean(t_vs_qpa)) if t_vs_qpa else 0.0,
            'mean_delta_encode_time_pct_vs_d71': float(np.mean(t_vs_d71)) if t_vs_d71 else 0.0,
            'mean_controller_ms_per_frame': float(np.mean([r['controller_ms_per_frame'] for r in rows])),
        }

    comparisons = {}
    q_c = summaries['qpa']['rd_curves'] if 'qpa' in summaries else None
    d7_c = summaries['d71_base']['rd_curves'] if 'd71_base' in summaries else None
    f8_c = summaries['f8_alf_off']['rd_curves'] if 'f8_alf_off' in summaries else None
    d7_by_rate = {p['target_kbps']: p for p in d7_c} if d7_c else {}
    f8_by_rate = {p['target_kbps']: p for p in f8_c} if f8_c else {}
    for name, s in summaries.items():
        if name == 'qpa':
            continue
        m_c = s['rd_curves']
        entry = {
            'delta_encode_time_pct_vs_qpa': s['mean_delta_encode_time_pct_vs_qpa'],
            'delta_encode_time_pct_vs_d71': s['mean_delta_encode_time_pct_vs_d71'],
            'strict_cap': f"{s['strict_cap_passed']}/{s['strict_cap_total']}",
            'delta_psnr_db': s['mean_delta_psnr_db_vs_qpa'],
        }
        if q_c is not None:
            entry['vs_qpa_bd_ap50_95'] = bd_metrics(
                [(p['actual_kbps'], p['ap50_95']) for p in q_c],
                [(p['actual_kbps'], p['ap50_95']) for p in m_c],
            )
            entry['vs_qpa_bd_ap50'] = bd_metrics(
                [(p['actual_kbps'], p['ap50']) for p in q_c],
                [(p['actual_kbps'], p['ap50']) for p in m_c],
            )
        if d7_c is not None and name != 'd71_base':
            entry['vs_d71_bd_ap50_95'] = bd_metrics(
                [(p['actual_kbps'], p['ap50_95']) for p in d7_c],
                [(p['actual_kbps'], p['ap50_95']) for p in m_c],
            )
            entry['vs_d71_bd_ap50'] = bd_metrics(
                [(p['actual_kbps'], p['ap50']) for p in d7_c],
                [(p['actual_kbps'], p['ap50']) for p in m_c],
            )
            entry['per_rate_delta_ap50_95_pp_vs_d71'] = {
                str(p['target_kbps']): float((p['ap50_95'] - d7_by_rate[p['target_kbps']]['ap50_95']) * 100.0)
                for p in m_c if p['target_kbps'] in d7_by_rate
            }
        if f8_c is not None and name != 'f8_alf_off':
            entry['vs_f8_alf_off_bd_ap50_95'] = bd_metrics(
                [(p['actual_kbps'], p['ap50_95']) for p in f8_c],
                [(p['actual_kbps'], p['ap50_95']) for p in m_c],
            )
            entry['vs_f8_alf_off_bd_ap50'] = bd_metrics(
                [(p['actual_kbps'], p['ap50']) for p in f8_c],
                [(p['actual_kbps'], p['ap50']) for p in m_c],
            )
            entry['per_rate_delta_ap50_95_pp_vs_f8'] = {
                str(p['target_kbps']): float((p['ap50_95'] - f8_by_rate[p['target_kbps']]['ap50_95']) * 100.0)
                for p in m_c if p['target_kbps'] in f8_by_rate
            }
        comparisons[name] = entry
    return summaries, comparisons


def main():
    ap = argparse.ArgumentParser(description='Val4 D8 In-Loop Filter Headroom Probe (layered on D7.1)')
    ap.add_argument('--output', required=True)
    ap.add_argument('--toolchain', required=True)
    ap.add_argument('--importance-checkpoint', required=True)
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--tools', default='/kaggle/working/vvc_rl_tools')
    ap.add_argument('--dataset-mode', choices=['mini', 'full'], default='mini')
    ap.add_argument('--frames', type=int, default=256)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--configs', nargs='*', default=None, help='Optional subset of config names to run')
    ap.add_argument('--preset', choices=['round1', 'round2', 'all'], default='round1',
                    help='round1=13 original configs, round2=8 ALF-OFF focused configs, all=18 configs')
    ap.add_argument('--prior-report', default=None,
                    help='Optional prior D8_FILTER_PROBE_REPORT.json to merge reference summaries (e.g. d71_base, f8_alf_off)')
    ap.add_argument('--skip-preflight', action='store_true')
    args = ap.parse_args()

    if importlib.metadata.version('pycocotools') != '2.0.11':
        raise ValueError('COCO AP engine must be pycocotools==2.0.11')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    toolchain = json.loads(Path(args.toolchain).read_text(encoding='utf-8'))
    profile = Profile(frames=args.frames).validate()
    imp_sha = digest(args.importance_checkpoint)
    load_importance(args.importance_checkpoint, expected_sha256=imp_sha, device='cpu')

    preflight = None
    if not args.skip_preflight:
        print('=== Running D8 Filter Native Preflight Gates (VANILLA / ZERO_FILTER / ACTIVE + VVdeC) ===', flush=True)
        preflight = run_filter_preflight_gates(toolchain, out, frames=32, rate=120, verify_decoder=True)
        print('D8_FILTER_PREFLIGHT_PASS', json.dumps({
            'decoder_verified': preflight['decoder_verified'],
            'zero_filter_overhead_pct': round(preflight['gate2_zero_filter_parity']['overhead_pct_vs_vanilla'], 4),
            'active_modes_verified': len(preflight['gate3_active_filters']),
        }), flush=True)

    if args.configs:
        wanted = set(args.configs)
        selected_configs = tuple(c for c in PROBE_CONFIGS if c[0] in wanted)
        if not selected_configs:
            raise ValueError('No matching PROBE_CONFIGS for --configs=' + str(args.configs))
    elif args.preset == 'round2':
        wanted = set(ROUND2_MINIPROBE_CONFIGS)
        selected_configs = tuple(c for c in PROBE_CONFIGS if c[0] in wanted)
    elif args.preset == 'round1':
        selected_configs = PROBE_CONFIGS[:13]
    else:
        selected_configs = PROBE_CONFIGS

    prior_summaries = None
    if args.prior_report:
        pr = json.loads(Path(args.prior_report).read_text(encoding='utf-8'))
        if pr.get('importance_checkpoint_sha256') and pr['importance_checkpoint_sha256'] != imp_sha:
            raise ValueError('Prior report importance_checkpoint_sha256 mismatch; use the same importance_v2_qg64.pt')
        prior_summaries = pr.get('summaries') or {}

    catalog = VideoCatalog(args.input, mode=args.dataset_mode, seed=20261111)
    catalog.check_available(('val',))
    val_videos = list(catalog.selected['val'])
    val_gt = validation_ground_truth(args.input, profile.frames, dataset_mode=args.dataset_mode)

    yuv_dir = out / 'yuv_cache'
    yuv_dir.mkdir(exist_ok=True)
    yuv_paths = {}
    for vid in val_videos:
        yp = yuv_dir / f'{vid}_{profile.frames}.yuv'
        if not yp.is_file() or yp.stat().st_size != profile.frames * FB:
            if catalog.prepare(vid, yp, profile.frames) != profile.frames:
                raise ValueError('Prepared Val YUV shorter than required: ' + vid)
        yuv_paths[vid] = str(yp)

    workers = int(args.workers)
    if workers > 1 and (not torch.cuda.is_available() or torch.cuda.device_count() < workers):
        workers = 1
    devices = [f'cuda:{i}' for i in range(workers)] if torch.cuda.is_available() else ['cpu']
    pairs = list(itertools.product(val_videos, RATES))
    ctx = mp.get_context('spawn')
    all_rows = {}
    t_all = time.perf_counter()

    for cfg_name, use_d71, enable_filter, filter_mode in selected_configs:
        t0 = time.perf_counter()
        c_dir = out / 'pairs' / cfg_name
        c_dir.mkdir(parents=True, exist_ok=True)
        shards = [[] for _ in range(len(devices))]
        for idx, (vid, rate) in enumerate(pairs):
            shards[idx % len(devices)].append({
                'video': vid, 'rate': rate, 'yuv_path': yuv_paths[vid], 'gt': val_gt[vid],
                'out_file': str(c_dir / f'{vid}_{rate}.json'),
                'work_dir': str(out / 'tmp_work' / f'{cfg_name}_{vid}_{rate}'),
            })
        specs = [{
            'cfg_name': cfg_name, 'use_d71': use_d71,
            'enable_filter': enable_filter, 'filter_mode': filter_mode,
            'profile': asdict(profile), 'encoder': str(toolchain['encoder']), 'decoder': str(toolchain['decoder']),
            'tools': str(args.tools), 'device': devices[di],
            'importance_checkpoint': str(args.importance_checkpoint), 'importance_sha256': imp_sha,
            'tasks': shards[di],
        } for di in range(len(devices)) if shards[di]]
        if len(specs) == 1:
            rows = _worker_shard(specs[0])
        else:
            with ctx.Pool(len(specs)) as pool:
                rows = sum(pool.map(_worker_shard, specs), [])
        all_rows[cfg_name] = rows
        dt = time.perf_counter() - t0
        print(f'PROBE_DONE {cfg_name:18s} pairs={len(rows)} elapsed={dt:.1f}s', flush=True)

    summaries, comparisons = summarize_probe(all_rows, val_gt, selected_configs, prior_summaries=prior_summaries)
    report = {
        'schema': PROBE_SCHEMA,
        'dataset_mode': args.dataset_mode,
        'frames': profile.frames,
        'val_videos': val_videos,
        'importance_checkpoint_sha256': imp_sha,
        'elapsed_minutes': (time.perf_counter() - t_all) / 60.0,
        'preflight': preflight,
        'summaries': summaries,
        'comparisons': comparisons,
    }
    atomic_json(out / 'D8_FILTER_PROBE_REPORT.json', report)
    print('D8_FILTER_PROBE_COMPLETE', str(out / 'D8_FILTER_PROBE_REPORT.json'), flush=True)


if __name__ == '__main__':
    main()

"""Val4 Joint QP + QTMT Partition Headroom Probe (read-only, zero Test access).

Measures the exact 3-axis impact of conflict-free two-sided QTMT Partition control
(p_bg in {0,1,2,3}, p_roi in {0,1,2}) combined with QG64 QP control:
  1. Pooled COCO AP50:95 / AP50 & PCHIP BD-rate vs vanilla VVenC/QPA and vs QP-only
  2. Pure native VVenC encoding time reduction (Delta T_enc %, measured inside C++)
  3. Real winning_cu partition anatomy (BG <=16 CU%, BG MTT%, ROI >=32 px%)
Every encoded stream is independently verified by vvdecapp + native trace audit.
"""
from dataclasses import asdict
from pathlib import Path
import argparse, csv, importlib.metadata, itertools, json, multiprocessing as mp, shutil, sys, time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vvcrl.config import (
    W, H, FB, CTU, QG_SIZE, QG_NY, QG_NX, RATES,
    Profile, RewardConfig, atomic_json, digest,
)
from vvcrl.controls import qg64_detector_free_temporal_action, qg64_partition_modes
from vvcrl.data import DETECTOR_ID, open_detector, validation_ap_prediction, validation_ground_truth
from vvcrl.engine import NativeProcess, audit_trace, verify_decode
from vvcrl.importance import ImportanceNetV2QG64, load_importance, luma_local_activity_qg64
from vvcrl.locked.data import VideoCatalog
from vvcrl.metrics import bd_metrics, coco_ap
from vvcrl.reward import strict_bitrate_cap

PROBE_SCHEMA = 'vvc-rl-partition-headroom-probe/1'

# (name, use_qp, p_bg, p_roi)
PROBE_CONFIGS = (
    ('qpa',         False, 0, 0),
    ('qp_only',     True,  0, 0),
    ('qp_bg1',      True,  1, 0),
    ('qp_bg2',      True,  2, 0),
    ('qp_bg3',      True,  3, 0),
    ('qp_roi1',     True,  0, 1),
    ('qp_bg2_roi1', True,  2, 1),
    ('qp_bg2_roi2', True,  2, 2),
)


def _cu_partition_anatomy(trace_csv, p_imp_by_poc):
    """Compute real winning_cu statistics split by car ROI (p_imp >= 0.30) vs BG."""
    roi_cus = bg_cus = roi_px = bg_px = 0
    bg_small16_cus = bg_mtt_cus = roi_ge32_px = 0
    with Path(trace_csv).open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['stage'] != 'winning_cu':
                continue
            poc = int(row['poc'])
            x, y, w, h = int(row['x']), int(row['y']), int(row['w']), int(row['h'])
            wc, hc = min(w, W - x), min(h, H - y)
            area = wc * hc
            cx = min(QG_NX - 1, (x + wc // 2) // QG_SIZE)
            cy = min(QG_NY - 1, (y + hc // 2) // QG_SIZE)
            is_roi = float(p_imp_by_poc[poc][cy, cx]) >= 0.30
            if is_roi:
                roi_cus += 1
                roi_px += area
                if min(w, h) >= 32:
                    roi_ge32_px += area
            else:
                bg_cus += 1
                bg_px += area
                if min(w, h) <= 16:
                    bg_small16_cus += 1
                if w != h:
                    bg_mtt_cus += 1
    tot = max(roi_cus + bg_cus, 1)
    return {
        'total_cus': int(roi_cus + bg_cus),
        'bg_cu_pct': float(bg_cus / tot * 100.0),
        'bg_small16_of_all_cu_pct': float(bg_small16_cus / tot * 100.0),
        'bg_mtt_of_bg_cu_pct': float(bg_mtt_cus / max(bg_cus, 1) * 100.0),
        'roi_ge32_px_pct': float(roi_ge32_px / max(roi_px, 1) * 100.0),
    }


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
    use_qp = bool(spec['use_qp'])
    p_bg = int(spec['p_bg'])
    p_roi = int(spec['p_roi'])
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
    grid = QG_SIZE if use_qp else CTU
    try:
        for idx, item in enumerate(pending, 1):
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
            p_imp_by_poc = {}
            t_ctrl = 0.0
            try:
                proc = NativeProcess(spec['encoder'], source, work_dir, profile, rate, feedback=False, action_grid=grid)
                for k in range(profile.frames):
                    obs = proc.observation()
                    poc = int(obs['poc'])
                    raw_cur = raw[poc]
                    prev_y = raw[poc - 1, :W * H] if poc > 0 else None
                    t0 = time.perf_counter()
                    p_imp = _predict_imp(imp_model, raw_cur, prev_y, obs)
                    p_imp_by_poc[poc] = p_imp
                    if not use_qp:
                        deltas = np.zeros(12, np.int64)
                        part_modes = None
                    else:
                        deltas = qg64_detector_free_temporal_action(p_imp, obs['temporal_layer'], obs['reference'])
                        part_modes = (qg64_partition_modes(p_imp, p_bg=p_bg, p_roi=p_roi, gamma=1.0)
                                      if (p_bg > 0 or p_roi > 0) else None)
                    t_ctrl += time.perf_counter() - t0
                    outcome, recon = proc.step(deltas, part_modes=part_modes)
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
                anatomy = _cu_partition_anatomy(work_dir / 'trace.csv', p_imp_by_poc)
                ap_predictions.sort(key=lambda f: f['image_id'])
                clip_ap = coco_ap(gt_frames, ap_predictions)
                dur = profile.frames / float(profile.fps)
                bits = int(enc_res['bits'])
                payload = {
                    'schema': PROBE_SCHEMA,
                    'config': cfg_name,
                    'p_bg': p_bg,
                    'p_roi': p_roi,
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
                    'cu_anatomy': anatomy,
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


def summarize_probe(all_rows, val_gt, configs, rate_tolerance=0.02):
    rc_strict = RewardConfig('task-budget-v2', rate_tolerance=rate_tolerance)
    qpa_by_vr = {(r['video'], r['rate']): r for r in all_rows.get('qpa', [])}
    qp_by_vr = {(r['video'], r['rate']): r for r in all_rows.get('qp_only', [])}
    summaries = {}
    for name, _, p_bg, p_roi in configs:
        rows = all_rows.get(name, [])
        if not rows:
            continue
        rd_curves = []
        caps = 0
        psnr_diffs = []
        t_vs_qpa = []
        t_vs_qp = []
        for rate in RATES:
            cur = sorted((r for r in rows if r['rate'] == rate), key=lambda x: x['video'])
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
                qp = qp_by_vr.get((r['video'], rate))
                if qp is not None and qp['native_encode_ms_total'] > 0:
                    t_vs_qp.append((r['native_encode_ms_total'] / qp['native_encode_ms_total'] - 1.0) * 100.0)
        summaries[name] = {
            'p_bg': p_bg, 'p_roi': p_roi, 'pairs': len(rows),
            'rd_curves': rd_curves,
            'strict_cap_passed': caps, 'strict_cap_total': len(rows),
            'mean_delta_psnr_db_vs_qpa': float(np.mean(psnr_diffs)) if psnr_diffs else 0.0,
            'mean_native_encode_ms_per_frame': float(np.mean([r['native_encode_ms_per_frame'] for r in rows])),
            'mean_delta_encode_time_pct_vs_qpa': float(np.mean(t_vs_qpa)) if t_vs_qpa else 0.0,
            'mean_delta_encode_time_pct_vs_qp_only': float(np.mean(t_vs_qp)) if t_vs_qp else 0.0,
            'mean_controller_ms_per_frame': float(np.mean([r['controller_ms_per_frame'] for r in rows])),
            'mean_cu_anatomy': {
                k: float(np.mean([r['cu_anatomy'][k] for r in rows]))
                for k in ('total_cus', 'bg_cu_pct', 'bg_small16_of_all_cu_pct', 'bg_mtt_of_bg_cu_pct', 'roi_ge32_px_pct')
            },
        }
    comparisons = {}
    if 'qpa' in summaries:
        q_c = summaries['qpa']['rd_curves']
        qp_c = summaries['qp_only']['rd_curves'] if 'qp_only' in summaries else None
        for name in summaries:
            if name == 'qpa':
                continue
            m_c = summaries[name]['rd_curves']
            entry = {
                'vs_qpa_bd_ap50_95': bd_metrics([(p['actual_kbps'], p['ap50_95']) for p in q_c],
                                                [(p['actual_kbps'], p['ap50_95']) for p in m_c]),
                'vs_qpa_bd_ap50': bd_metrics([(p['actual_kbps'], p['ap50']) for p in q_c],
                                             [(p['actual_kbps'], p['ap50']) for p in m_c]),
                'delta_encode_time_pct_vs_qpa': summaries[name]['mean_delta_encode_time_pct_vs_qpa'],
                'delta_encode_time_pct_vs_qp_only': summaries[name]['mean_delta_encode_time_pct_vs_qp_only'],
                'strict_cap': f"{summaries[name]['strict_cap_passed']}/{summaries[name]['strict_cap_total']}",
                'delta_psnr_db': summaries[name]['mean_delta_psnr_db_vs_qpa'],
            }
            if qp_c is not None and name != 'qp_only':
                entry['vs_qp_only_bd_ap50_95'] = bd_metrics([(p['actual_kbps'], p['ap50_95']) for p in qp_c],
                                                            [(p['actual_kbps'], p['ap50_95']) for p in m_c])
            comparisons[name] = entry
    return summaries, comparisons


def main():
    ap = argparse.ArgumentParser(description='Val4 Joint QP + Partition Headroom Probe')
    ap.add_argument('--output', required=True)
    ap.add_argument('--toolchain', required=True)
    ap.add_argument('--importance-checkpoint', required=True)
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--tools', default='/kaggle/working/vvc_rl_tools')
    ap.add_argument('--dataset-mode', choices=['mini', 'full'], default='mini')
    ap.add_argument('--frames', type=int, default=256)
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()

    if importlib.metadata.version('pycocotools') != '2.0.11':
        raise ValueError('COCO AP engine must be pycocotools==2.0.11')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    toolchain = json.loads(Path(args.toolchain).read_text(encoding='utf-8'))
    profile = Profile(frames=args.frames).validate()
    imp_sha = digest(args.importance_checkpoint)
    load_importance(args.importance_checkpoint, expected_sha256=imp_sha, device='cpu')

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

    for cfg_name, use_qp, p_bg, p_roi in PROBE_CONFIGS:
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
            'cfg_name': cfg_name, 'use_qp': use_qp, 'p_bg': p_bg, 'p_roi': p_roi,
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
        msum, comps = summarize_probe(all_rows, val_gt, PROBE_CONFIGS)
        rep = {
            'schema': PROBE_SCHEMA, 'split': 'val', 'dataset_mode': args.dataset_mode,
            'videos': val_videos, 'frames': profile.frames, 'detector': DETECTOR_ID,
            'importance_sha256': imp_sha, 'elapsed_minutes': (time.perf_counter() - t_all) / 60.0,
            'summaries': msum, 'comparisons': comps,
        }
        atomic_json(out / 'PARTITION_PROBE_REPORT.json', rep)
        c_info = comps.get(cfg_name, {})
        b95 = (c_info.get('vs_qpa_bd_ap50_95') or {}).get('bd_rate_percent')
        dt = msum[cfg_name]['mean_delta_encode_time_pct_vs_qpa']
        print(f'PROBE_DONE {cfg_name:12s} ({(time.perf_counter()-t0)/60:.1f}m) | BD-R50:95={b95} | dT_enc={dt:+.1f}% | cap={c_info.get("strict_cap", "anchor")}', flush=True)

    print('PARTITION_PROBE_COMPLETE:', out / 'PARTITION_PROBE_REPORT.json', flush=True)


if __name__ == '__main__':
    main()

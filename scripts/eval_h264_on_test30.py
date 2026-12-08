"""Read-only Held-out Test30 evaluation for H.264 (vanilla x264 & frozen RL-RC-DoT).

Evaluates H.264 methods under the EXACT SAME protocol as VVC Test30
(scripts/eval_heldout_test30.py) for 100% apples-to-apples H.264 vs H.266 comparison:
  - Exact same locked BDD100K Test30 (30 videos x 5 rates: 50, 80, 120, 160, 200 kbps)
  - Exact same 256 frames, 480x320, 30fps, BT.709 TV-range I420 input pixels
  - Independent FFmpeg H.264 decode byte-exact parity verification on every frame
  - Exact same YOLOv5n-v7-FP32 (conf=0.001, nms=0.45, max_det=300, class=car, RGB709)
  - Exact same authenticated BDD100K mot_labels.parquet Ground Truth
  - Exact same pooled COCO AP50:95 & AP50 (pycocotools==2.0.11), F1@0.25, PCHIP BD-rate
"""
from pathlib import Path
import argparse, hashlib, importlib.metadata, json, multiprocessing as mp, os, shutil, subprocess, sys, tempfile, time, zipfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from eval_heldout_test30 import load_test30_ground_truth, micro_pr_at_conf
from vvcrl.config import W, H, FB, RATES, atomic_json, digest
from vvcrl.data import DETECTOR_ID, open_detector, validation_ap_prediction
from vvcrl.locked.data import VideoCatalog
from vvcrl.metrics import bd_metrics, coco_ap

H264_TEST30_SCHEMA = 'h264-rlrcdot-heldout-test30/1'
DEFAULT_METHODS = ('x264', 'h264_rl')


def _policy_weights_sha256(model):
    h = hashlib.sha256()
    for k, v in sorted(model.policy.state_dict().items()):
        h.update(k.encode('utf8'))
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


EXPECTED_POLICY_PTH_SHA256 = '8a389893f1106d67f58539a15e0d88d62cc3ad989a469d608dd6adfe3e95fcfc'
EXPECTED_DATA_SHA256 = '757d7f4cddf3881fa0b863ea038a139e99f6f5172468e14fa563ee2c0058c99c'


def verify_sb3_zip_members(ckpt_path, expected_policy_sha=None, expected_data_sha=None):
    """Verify exact cryptographic SHA256 of policy.pth & data inside an SB3 zip.

    Works identically for intact best_validation.zip AND zips repacked after
    Kaggle auto-unzips uploaded .zip files.
    """
    with zipfile.ZipFile(ckpt_path) as z:
        pol_sha = hashlib.sha256(z.read('policy.pth')).hexdigest()
        data_bytes = z.read('data')
        data_sha = hashlib.sha256(data_bytes).hexdigest()
        data = json.loads(data_bytes)
    if expected_policy_sha and pol_sha != expected_policy_sha:
        raise ValueError(f'policy.pth SHA256 mismatch: {pol_sha} != {expected_policy_sha}')
    if expected_data_sha and data_sha != expected_data_sha:
        raise ValueError(f'data SHA256 mismatch: {data_sha} != {expected_data_sha}')
    return pol_sha, data_sha, data


def verify_and_load_h264_policy(ckpt_path, h264_src, device='cuda:0', expected_sha256=None,
                                expected_policy_sha=EXPECTED_POLICY_PTH_SHA256,
                                expected_data_sha=EXPECTED_DATA_SHA256):
    """Verify H.264 checkpoint weights/binding and load frozen AuxPPO."""
    p = Path(ckpt_path).resolve()
    ident_p = p.with_suffix('.identity.json')
    if not ident_p.is_file():
        raise ValueError('Missing H.264 checkpoint identity sidecar: ' + str(ident_p))
    ident = json.loads(ident_p.read_text(encoding='utf8'))
    file_sha = digest(p)
    pol_sha, data_sha, data = verify_sb3_zip_members(p, expected_policy_sha, expected_data_sha)
    if expected_sha256 and file_sha != expected_sha256 and not expected_policy_sha:
        raise ValueError(f'H.264 checkpoint SHA256 differs from pin: {file_sha} != {expected_sha256}')
    binding = data.get('paper_binding', {})
    if ident.get('binding') != binding:
        raise ValueError('H.264 checkpoint binding mismatch with identity sidecar')

    src_dir = str(Path(h264_src).resolve())
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from ppo_aux import AuxPPO  # noqa: E402

    try:
        model = AuxPPO.load(str(p), device=device)
    except Exception:
        model = AuxPPO.load(
            str(p),
            device=device,
            custom_objects={'lr_schedule': lambda _: 0.0, 'clip_range': lambda _: 0.2},
        )
    if int(model.num_timesteps) != int(ident['timesteps']):
        raise ValueError(f'Timesteps mismatch: {model.num_timesteps} != {ident["timesteps"]}')
    model.policy.eval()
    act_h = int(binding.get('settings', {}).get('act_h', 5))
    act_w = int(binding.get('settings', {}).get('act_w', 7))
    return model, (act_h, act_w), ident, pol_sha


def _eval_h264_worker_batch(batch_spec):
    """Evaluate a shard of (method, video, rate) pairs on one dedicated GPU."""
    torch.set_num_threads(1)
    method = batch_spec['method']
    device = batch_spec['device']
    frames = int(batch_spec['frames'])
    ffmpeg = batch_spec['ffmpeg']
    h264_src = str(Path(batch_spec['h264_src']).resolve())
    if h264_src not in sys.path:
        sys.path.insert(0, h264_src)

    tasks = batch_spec['tasks']
    results = []
    pending = []
    for item in tasks:
        out_file = Path(item['out_file'])
        if out_file.is_file():
            existing = json.loads(out_file.read_text(encoding='utf8'))
            if (existing.get('schema') == H264_TEST30_SCHEMA and existing.get('method') == method
                    and existing.get('video') == item['video'] and existing.get('rate') == int(item['rate'])
                    and existing.get('independent_decode_verified') is True):
                results.append(existing)
                continue
        pending.append(item)
    if not pending:
        return results

    from env import RLRCEncoderEnv  # noqa: E402

    model = None
    act_res = (5, 7)
    before_hash = None
    if method == 'h264_rl':
        model, act_res, _, _ = verify_and_load_h264_policy(
            batch_spec['checkpoint'], h264_src, device=device,
            expected_sha256=batch_spec.get('checkpoint_sha256'),
        )
        before_hash = _policy_weights_sha256(model)
    elif method != 'x264':
        raise ValueError('Unknown H.264 evaluation method: ' + str(method))

    detector = open_detector(batch_spec['tools'], device)
    t_shard = time.perf_counter()
    try:
        for idx_i, item in enumerate(pending, 1):
            video = item['video']
            rate = int(item['rate'])
            out_file = Path(item['out_file'])
            source = Path(item['yuv_path'])
            gt_frames = item['gt']['frames']
            ap_frames = {int(f['poc']): f for f in gt_frames}

            raw_mm = np.memmap(source, dtype=np.uint8, mode='r', shape=(frames, FB))
            try:
                raw_list = [np.ascontiguousarray(raw_mm[p]).copy() for p in range(frames)]
            finally:
                raw_mm._mmap.close()

            vanilla = (method == 'x264')
            env = RLRCEncoderEnv(
                raw_list, W, H,
                target_bitrate_kbps=rate,
                task='car',
                act_res=act_res,
                fps=30,
                preset='medium',
                detector=None,
                device=device,
                use_baseline=False,
                bypass_hook=vanilla,
                reward_mode='paper',
                compute_reward=False,
            )
            env.keep_recons = True

            timing = {'decision': 0.0, 'encode': 0.0, 'detector_ap': 0.0}
            packets = []
            try:
                obs, _ = env.reset()
                done = False
                zero_act = np.zeros(env.action_space.shape, np.float32)
                while not done:
                    t0 = time.perf_counter()
                    if vanilla:
                        action = zero_act
                    else:
                        action = model.predict(obs, deterministic=True)[0]
                    timing['decision'] += time.perf_counter() - t0

                    t1 = time.perf_counter()
                    obs, _, term, trunc, info = env.step(action)
                    timing['encode'] += time.perf_counter() - t1
                    packets.append(info['stream_bytes'])
                    done = term or trunc

                if set(env.recon_history.keys()) != set(range(frames)):
                    raise RuntimeError(f'Incomplete H.264 picture coverage on {method}/{video}/{rate}')

                total_bits = sum(int(env.recon_history[i][0]['frame_size']) for i in range(frames))
                stream = b''.join(packets)
                if len(stream) * 8 != total_bits:
                    raise RuntimeError(f'Bitstream accounting differs: {len(stream)*8} vs {total_bits}')

                # Independent FFmpeg H.264 decode byte-exact parity check
                with tempfile.TemporaryDirectory() as td:
                    h264_path = Path(td) / 'stream.h264'
                    h264_path.write_bytes(stream)
                    dec_raw = subprocess.check_output(
                        [ffmpeg, '-hide_banner', '-nostdin', '-v', 'error', '-i', str(h264_path),
                         '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                        timeout=60,
                    )
                    if len(dec_raw) != frames * FB:
                        raise RuntimeError(f'Independent FFmpeg decode length mismatch: {len(dec_raw)} vs {frames*FB}')
                    for i in range(frames):
                        recon = env.recon_history[i][1]
                        if hashlib.sha256(dec_raw[i * FB:(i + 1) * FB]).hexdigest() != hashlib.sha256(recon.tobytes()).hexdigest():
                            raise RuntimeError(f'Independent FFmpeg decode differs at frame {i} on {method}/{video}/{rate}')

                # PSNR-Y (both 8-bit standard & 10-bit-equivalent matching VVC formula) + GT COCO AP
                mse8_list = []
                mse10_list = []
                ap_predictions = []
                for poc in range(frames):
                    recon = env.recon_history[poc][1]
                    ref_y = raw_list[poc][:W * H].astype(np.float64)
                    rec_y = recon[:W * H].astype(np.float64)
                    mse8_list.append(float(np.mean((rec_y - ref_y) ** 2)))
                    mse10_list.append(float(np.mean((rec_y * 4.0 - ref_y * 4.0) ** 2)))
                    if poc in ap_frames:
                        t2 = time.perf_counter()
                        boxes = validation_ap_prediction(detector, recon)
                        timing['detector_ap'] += time.perf_counter() - t2
                        ap_predictions.append({'image_id': int(ap_frames[poc]['image_id']), 'boxes': boxes})
            finally:
                env.close()

            if model is not None and _policy_weights_sha256(model) != before_hash:
                raise RuntimeError('Frozen H.264 policy weights changed during Test30 inference!')

            ap_predictions.sort(key=lambda f: f['image_id'])
            clip_ap = coco_ap(gt_frames, ap_predictions)
            clip_pr = micro_pr_at_conf(gt_frames, ap_predictions, conf_thres=0.25, iou_thres=0.50)
            duration = frames / 30.0
            actual_kbps = total_bits / duration / 1000.0
            psnr_y_8bit = float(10.0 * np.log10(255.0 ** 2 / max(float(np.mean(mse8_list)), 1e-30)))
            psnr_y_10bit = float(10.0 * np.log10(1023.0 ** 2 / max(float(np.mean(mse10_list)), 1e-30)))

            payload = {
                'schema': H264_TEST30_SCHEMA,
                'method': method,
                'video': video,
                'rate': rate,
                'frames': frames,
                'duration_seconds': duration,
                'budget_bits': float(rate * 1000.0 * duration),
                'bits': int(total_bits),
                'actual_kbps': float(actual_kbps),
                'bitstream_sha256': hashlib.sha256(stream).hexdigest(),
                'independent_decode_verified': True,
                'psnr_y_8bit': psnr_y_8bit,
                'psnr_y_10bit': psnr_y_10bit,
                'clip_ap': clip_ap,
                'clip_pr_025': clip_pr,
                'predictions': ap_predictions,
                'timing_ms_per_frame': {k: v * 1000.0 / frames for k, v in timing.items()},
                'model_sha256': before_hash,
            }
            atomic_json(out_file, payload)
            results.append(payload)
            if idx_i % 10 == 0 or idx_i == len(pending):
                mins = (time.perf_counter() - t_shard) / 60.0
                ap95_v = clip_ap.get('ap50_95')
                ap95_s = f'{ap95_v:.4f}' if ap95_v is not None else 'None'
                print(
                    f'H264_TEST30_PROGRESS [{device}] method={method} {idx_i}/{len(pending)} '
                    f'({mins:.1f} min) last={video}@{rate}k kbps={actual_kbps:.1f} ap95={ap95_s}',
                    flush=True,
                )
        return results
    finally:
        if hasattr(detector, 'close'):
            detector.close()


def summarize_h264_test30(all_results, test_gt, methods):
    """Compute pooled COCO AP50:95, AP50, F1@0.25, PSNR, latency, and PCHIP BD-rate."""
    x264_by_pair = {(r['video'], r['rate']): r for r in all_results.get('x264', [])}
    videos = sorted(test_gt.keys())

    method_summaries = {}
    for m in methods:
        rows = all_results.get(m, [])
        if len(rows) != len(videos) * len(RATES):
            continue
        rd_curves = []
        psnr_deltas = []
        per_video = {v: {'bits_m': [], 'bits_x': [], 'ap95_m': [], 'ap95_x': []} for v in videos}
        for rate in RATES:
            cur = sorted((r for r in rows if r['rate'] == rate), key=lambda x: x['video'])
            gt_pool = sum([test_gt[r['video']]['frames'] for r in cur], [])
            pred_pool = sum([r['predictions'] for r in cur], [])
            dur = sum(r['duration_seconds'] for r in cur)
            actual_kbps = sum(r['bits'] for r in cur) / dur / 1000.0
            ap = coco_ap(gt_pool, pred_pool)
            pr = micro_pr_at_conf(gt_pool, pred_pool, conf_thres=0.25, iou_thres=0.50)
            rd_curves.append({
                'target_kbps': rate,
                'videos': len(cur),
                'duration_seconds': dur,
                'actual_kbps': float(actual_kbps),
                'ap50': float(ap['ap50']),
                'ap50_95': float(ap['ap50_95']),
                'precision_025': float(pr['precision']),
                'recall_025': float(pr['recall']),
                'f1_025': float(pr['f1']),
                'mean_psnr_y_8bit': float(np.mean([r['psnr_y_8bit'] for r in cur])),
                'mean_psnr_y_10bit': float(np.mean([r['psnr_y_10bit'] for r in cur])),
            })
            for r in cur:
                x = x264_by_pair.get((r['video'], rate))
                if x is not None:
                    psnr_deltas.append(r['psnr_y_8bit'] - x['psnr_y_8bit'])
                    pv = per_video[r['video']]
                    pv['bits_m'].append(r['bits'])
                    pv['bits_x'].append(x['bits'])
                    pv['ap95_m'].append(r['clip_ap']['ap50_95'])
                    pv['ap95_x'].append(x['clip_ap']['ap50_95'])

        mean_timing = {}
        for k in ('decision', 'encode', 'detector_ap'):
            mean_timing[k] = float(np.mean([r['timing_ms_per_frame'][k] for r in rows]))

        pv_summary = []
        for v in videos:
            pv = per_video[v]
            if pv['bits_m'] and pv['bits_x']:
                dr = float(np.mean([(b - bx) / max(bx, 1) * 100.0 for b, bx in zip(pv['bits_m'], pv['bits_x'])]))
                valid_ap = [(a - ax) * 100.0 for a, ax in zip(pv['ap95_m'], pv['ap95_x']) if a is not None and ax is not None]
                dap = float(np.mean(valid_ap)) if valid_ap else 0.0
                pv_summary.append({'video': v, 'mean_delta_bitrate_pct_vs_x264': dr, 'mean_delta_ap50_95_pp_vs_x264': dap})

        method_summaries[m] = {
            'complete': True,
            'pairs': len(rows),
            'rd_curves': rd_curves,
            'mean_delta_psnr_db_vs_x264': float(np.mean(psnr_deltas)) if psnr_deltas else 0.0,
            'mean_timing_ms_per_frame': mean_timing,
            'per_video': pv_summary,
        }

    comparisons = {}
    if 'x264' in method_summaries and 'h264_rl' in method_summaries:
        a = method_summaries['x264']['rd_curves']
        b = method_summaries['h264_rl']['rd_curves']
        comparisons['h264_rl_vs_x264'] = {
            'bd_ap50_95': bd_metrics([(p['actual_kbps'], p['ap50_95']) for p in a],
                                     [(p['actual_kbps'], p['ap50_95']) for p in b]),
            'bd_ap50': bd_metrics([(p['actual_kbps'], p['ap50']) for p in a],
                                  [(p['actual_kbps'], p['ap50']) for p in b]),
            'bd_f1_025': bd_metrics([(p['actual_kbps'], p['f1_025']) for p in a],
                                    [(p['actual_kbps'], p['f1_025']) for p in b]),
            'mean_delta_psnr_db': method_summaries['h264_rl']['mean_delta_psnr_db_vs_x264'],
        }
    return method_summaries, comparisons


def main():
    p = argparse.ArgumentParser(description='Read-only H.264 (x264 + RL-RC-DoT) evaluation on locked BDD100K Test30')
    p.add_argument('--output', required=True, help='Output directory for per-pair JSONs & H264_TEST30_REPORT.json')
    p.add_argument('--input', required=True, help='Kaggle/local input root containing BDD100K .mov and mot_labels.parquet')
    p.add_argument('--tools', required=True, help='Directory containing yolov5/ and yolov5n.pt')
    p.add_argument('--h264-src', required=True, help='Path to reproductions/rl_rc_dot/src directory')
    p.add_argument('--librlxd', required=True, help='Path to compiled librlxd.so')
    p.add_argument('--checkpoint', required=True, help='Path to frozen H.264 best_validation.zip')
    p.add_argument('--expected-ckpt-sha256', default='4583095afa33a67b60042ce868abdb2b0a0797707dd1faaa2913a02855b5411e')
    p.add_argument('--expected-librlxd-sha256', default='68ab3ba49b66a67fcbcd6d08d4e71e9dad653abb780982694f4ec7607f134b0a')
    p.add_argument('--methods', default=','.join(DEFAULT_METHODS), help='Comma-separated methods: x264,h264_rl')
    p.add_argument('--frames', type=int, default=256)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--ffmpeg', default='ffmpeg')
    a = p.parse_args()

    pycoco_ver = importlib.metadata.version('pycocotools')
    if pycoco_ver != '2.0.11':
        raise RuntimeError(f'Locked Test30 requires pycocotools==2.0.11, found {pycoco_ver}')

    out_root = Path(a.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    yuv_cache = out_root / 'test30_yuv_cache'
    yuv_cache.mkdir(parents=True, exist_ok=True)

    # Verify & install librlxd.so into h264_src
    lib_src = Path(a.librlxd).resolve()
    lib_sha = digest(lib_src)
    if a.expected_librlxd_sha256 and lib_sha != a.expected_librlxd_sha256:
        raise ValueError(f'librlxd.so SHA256 mismatch: {lib_sha} != {a.expected_librlxd_sha256}')
    h264_src = Path(a.h264_src).resolve()
    lib_dst = h264_src / 'librlxd.so'
    if not lib_dst.is_file() or digest(lib_dst) != lib_sha:
        shutil.copy2(lib_src, lib_dst)

    # Verify checkpoint internal weights (policy.pth & data) and sidecar binding
    ckpt_p = Path(a.checkpoint).resolve()
    ckpt_sha = digest(ckpt_p)
    pol_sha, data_sha, ckpt_data = verify_sb3_zip_members(
        ckpt_p, EXPECTED_POLICY_PTH_SHA256, EXPECTED_DATA_SHA256
    )
    ident = json.loads(ckpt_p.with_suffix('.identity.json').read_text(encoding='utf8'))
    if ident.get('binding') != ckpt_data.get('paper_binding'):
        raise ValueError('H.264 checkpoint binding mismatch with identity sidecar')
    if int(ckpt_data.get('num_timesteps', -1)) != int(ident.get('timesteps', -2)):
        raise ValueError('H.264 checkpoint timesteps mismatch with identity sidecar')

    t_start = time.perf_counter()
    print('=== H.264 HELD-OUT TEST30 EVALUATION (READ-ONLY, LOCKED GT COCO) ===', flush=True)
    print(f'Checkpoint: {a.checkpoint} (updates={ident.get("updates")}, steps={ident.get("timesteps")}, policy_sha={pol_sha[:12]}...)', flush=True)
    print(f'librlxd.so: {lib_dst} (sha256={lib_sha[:12]}...)', flush=True)

    test_gt = load_test30_ground_truth(a.input, frames=a.frames)
    videos = sorted(test_gt.keys())
    print(f'Authenticated GT for {len(videos)} locked Test30 videos ({sum(len(v["frames"]) for v in test_gt.values())} annotated frames).', flush=True)

    # Prepare locked 480x320 BT.709 TV I420 raw YUV files ONCE (byte-identical to VVC Test30)
    catalog = VideoCatalog(a.input, mode='mini', seed=20261111)
    yuv_paths = {}
    for vi, vid in enumerate(videos, 1):
        yp = yuv_cache / f'{vid}_{a.frames}f.yuv'
        if not yp.is_file() or yp.stat().st_size != a.frames * FB:
            n_got = catalog.prepare(vid, yp, a.frames)
            if n_got != a.frames:
                raise RuntimeError(f'Prepared {n_got} frames for {vid}, expected {a.frames}')
        yuv_paths[vid] = str(yp)
    print(f'Prepared/verified all {len(videos)} raw Test30 YUV clips in {(time.perf_counter()-t_start):.1f}s.', flush=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_workers = max(1, min(a.workers, n_gpus if n_gpus > 0 else 1))
    devices = [f'cuda:{i}' for i in range(n_workers)] if n_gpus > 0 else ['cpu']
    methods = [m.strip() for m in a.methods.split(',') if m.strip()]
    print(f'Running methods={methods} across {len(videos)}x{len(RATES)}={len(videos)*len(RATES)} pairs on devices={devices}', flush=True)

    all_results = {}
    ctx = mp.get_context('spawn')
    for m in methods:
        t_m = time.perf_counter()
        pair_dir = out_root / 'pairs' / m
        pair_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        for vid in videos:
            for rate in RATES:
                tasks.append({
                    'video': vid,
                    'rate': int(rate),
                    'yuv_path': yuv_paths[vid],
                    'gt': test_gt[vid],
                    'out_file': str(pair_dir / f'{vid}_{rate}k.json'),
                })
        shards = [tasks[i::n_workers] for i in range(n_workers)]
        specs = [{
            'method': m,
            'device': devices[i],
            'frames': a.frames,
            'ffmpeg': a.ffmpeg,
            'h264_src': str(h264_src),
            'tools': str(Path(a.tools).resolve()),
            'checkpoint': str(Path(a.checkpoint).resolve()),
            'checkpoint_sha256': ckpt_sha,
            'tasks': shards[i],
        } for i in range(n_workers) if shards[i]]

        if len(specs) == 1:
            rows = _eval_h264_worker_batch(specs[0])
        else:
            with ctx.Pool(len(specs)) as pool:
                parts = pool.map(_eval_h264_worker_batch, specs)
            rows = sum(parts, [])
        all_results[m] = rows
        print(f'METHOD_COMPLETE {m}: {len(rows)}/150 pairs in {(time.perf_counter()-t_m)/60.0:.1f} min', flush=True)

    method_summaries, comparisons = summarize_h264_test30(all_results, test_gt, methods)
    report = {
        'schema': H264_TEST30_SCHEMA,
        'status': 'COMPLETE',
        'split': 'test',
        'videos': len(videos),
        'video_ids': videos,
        'rates': list(RATES),
        'frames': a.frames,
        'detector': DETECTOR_ID,
        'checkpoint_sha256': ckpt_sha,
        'checkpoint_updates': ident.get('updates'),
        'checkpoint_timesteps': ident.get('timesteps'),
        'librlxd_sha256': lib_sha,
        'elapsed_minutes': (time.perf_counter() - t_start) / 60.0,
        'methods': method_summaries,
        'comparisons': comparisons,
    }
    atomic_json(out_root / 'H264_TEST30_REPORT.json', report)

    print('\n=== H.264 HELD-OUT TEST30 SUMMARY (30 videos x 5 rates = 150 pairs) ===', flush=True)
    def _fmt(v, suffix=''):
        return f'{v:+.2f}{suffix}' if v is not None else 'N/A'
    for key, comp in comparisons.items():
        b95 = comp['bd_ap50_95']
        b50 = comp['bd_ap50']
        bf1 = comp['bd_f1_025']
        print(f'  {key:24s} | BD-rate 50:95 = {_fmt(b95["bd_rate_percent"], "%")} ({_fmt(b95["bd_ap_pp"], " pp")})'
              f' | BD-rate 50 = {_fmt(b50["bd_rate_percent"], "%")} ({_fmt(b50["bd_ap_pp"], " pp")})'
              f' | BD-rate F1 = {_fmt(bf1["bd_rate_percent"], "%")} ({_fmt(bf1["bd_ap_pp"], " pp")})'
              f' | dPSNR = {comp["mean_delta_psnr_db"]:+.3f} dB', flush=True)
    for m, ms in method_summaries.items():
        t = ms['mean_timing_ms_per_frame']
        print(f'\nMethod: {m} | decision={t["decision"]:.2f} ms/f | encode={t["encode"]:.2f} ms/f', flush=True)
        for pt in ms['rd_curves']:
            print(f'  {pt["target_kbps"]:3d}k: actual={pt["actual_kbps"]:6.2f} kbps | AP50:95={pt["ap50_95"]:.4f}'
                  f' | AP50={pt["ap50"]:.4f} | F1@0.25={pt["f1_025"]:.4f} | PSNR8={pt["mean_psnr_y_8bit"]:.2f} dB', flush=True)
    print(f'\nSaved report: {out_root / "H264_TEST30_REPORT.json"}', flush=True)


if __name__ == '__main__':
    main()

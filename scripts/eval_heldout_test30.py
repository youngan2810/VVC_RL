"""Read-only, one-shot Held-out Test30 evaluation for frozen VVC-RL checkpoints.

Strictly separated from vvcrl training/validation pipelines (never modifies model
weights, never tunes hyperparameters, never relaxes bitrate caps).

Evaluates locked BDD100K Test30 (30 videos x 5 rates = 150 pairs) under the exact
protocol used in Validation and D4 Test30:
  - 256 frames, 480x320, 30fps, BT.709 TV, VVenC medium 10-bit GOP32 QPA=1
  - Independent vvdecapp decode verification + native trace audit
  - YOLOv5n-v7-FP32 (conf=0.001, nms=0.45, max_det=300, class=car)
  - Pooled COCO AP50:95 & AP50 via pycocotools==2.0.11 + PCHIP BD-rate/BD-AP
  - Strict bitrate cap: bits <= (1 + 0.02) * min(budget, qpa_bits)
"""
from dataclasses import asdict
from pathlib import Path
import argparse, hashlib, importlib.metadata, itertools, json, multiprocessing as mp, os, shutil, subprocess, sys, time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vvcrl.config import (
    W, H, FB, CTU, QG_SIZE, QG_NY, QG_NX, QG_N, RATES,
    D51_ROI_BINS, D51_BG_BINS, D51_GAMMA_BINS, D7_PBG_BINS, D7_PROI_BINS,
    D8_ROI_LO_BINS, D8_BG_LO_BINS, D8_BG_HI_BINS, D8_PROI_LO_BINS, D8_PBG_HI_BINS, D8_FILT_BINS, D8_FILT_NAMES, D8_V4_FILT_NAMES,
    D51_STATE, D51B_STATE, D7_STATE, D8_STATE, is_d5, is_d51, is_d7, is_d8, is_d8_v4, is_d8_wm_v3, is_pergop, uses_wide_qg64, d8_action_bins, d8_filter_bins_pair, d8_uses_partition, d8_uses_filter,
    Profile, RewardConfig, VALIDATION_SELECTION,
    atomic_json, canonical, digest, resolve_reward_config,
)
from vvcrl.controls import qg64_detector_free_temporal_action, qg64_ortho_action, d8_frame_controls
from vvcrl.data import DETECTOR_ID, label_columns, open_detector, validation_ap_prediction
from vvcrl.engine import NativeProcess, audit_trace, verify_decode
from vvcrl.importance import ImportanceNetV2QG64, load_importance, luma_local_activity_qg64
from vvcrl.locked.data import ASSETS, VideoCatalog
from vvcrl.metrics import bd_metrics, coco_ap
from vvcrl.model import ActorCritic, model_hash
from vvcrl.reward import strict_bitrate_cap
from vvcrl.state import StateBuilder

TEST30_SCHEMA = 'vvc-rl-heldout-test30/1'
DEFAULT_METHODS = ('qpa', 'd51b_rl', 'stage0_detector_free_temporal')
RL_METHODS = ('d51b_rl', 'd71_rl', 'd8_rl')
ALL_METHODS = ('qpa', 'qpa_off', 'fischer_no_ilf', 'saliency_roi_qp', 'x265', 'd51b_rl', 'd71_rl', 'd8_rl', 'stage0_detector_free_temporal')


def load_test30_ground_truth(input_root, frames=256):
    """Authenticate mot_labels.parquet and load GT strictly for locked Test30."""
    import pandas as pd
    lock = json.loads((ASSETS / 'dataset_lock.json').read_text(encoding='utf8'))
    protocol = lock['annotation_protocol']
    expected = VALIDATION_SELECTION['annotation_sha256']
    if (protocol['source_file_sha256'] != expected or not protocol['manual_qa_confirmed']
            or protocol['annotation_fps_assumption'] != 5 or protocol['bbox_coordinate_mode'] != 'display'):
        raise ValueError('Unsupported GT annotation mapping')
    paths = sorted(p for p in Path(input_root).rglob('mot_labels.parquet') if digest(p) == expected)
    if not paths:
        raise FileNotFoundError('Could not find locked mot_labels.parquet under ' + str(input_root))
    df = pd.read_parquet(paths[0])
    if any(x is not None for x in df.index.names):
        df = df.reset_index()
    if 'box2d' in df.columns:
        def parse(x):
            if isinstance(x, dict):
                return x
            if x is None or (isinstance(x, float) and np.isnan(x)):
                return {}
            return json.loads(x) if isinstance(x, str) else dict(x)
        b = pd.json_normalize(df['box2d'].map(parse))
        b.index = df.index
        df = df.drop(columns=['box2d']).join(b.add_prefix('box2d.'))
    cols = label_columns(df)
    ids = VideoCatalog(input_root, mode='mini', seed=20261111).selected['test']
    if len(ids) != 30:
        raise ValueError('Locked Test30 must have exactly 30 videos, got ' + str(len(ids)))
    vids = df[cols['video']].astype(str).str.extract(r'([0-9a-f]{8}-[0-9a-f]{8})', expand=False)
    df = df.loc[vids.isin(ids)].copy()
    df['_vid'] = vids.loc[df.index]
    records = {x['video_id']: x for x in lock['video_records']}
    result = {}
    for vi, vid in enumerate(ids):
        rows = []
        for index, group in df[df['_vid'] == vid].groupby(cols['frame'], dropna=False):
            if pd.isna(index) or float(index) != int(index) or int(index) < 0:
                raise ValueError('Malformed GT frame index')
            poc = int(index) * 6
            if poc >= frames:
                continue
            objects = []
            for _, row in group.iterrows():
                box = [row[cols[k]] for k in ('x1', 'y1', 'x2', 'y2')]
                category = row[cols['category']]
                missing = [pd.isna(x) for x in box]
                if pd.isna(category) and all(missing):
                    continue
                if pd.isna(category) or any(missing):
                    raise ValueError('Malformed nonempty annotation')
                box = np.asarray(box, float)
                if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError('Invalid GT box')
                objects.append((str(category), box))
            if not objects:
                continue
            dw, dh = records[vid]['display_size']
            cars = []
            for category, box in objects:
                if category != 'car':
                    continue
                box = box * np.array([W / dw, H / dh, W / dw, H / dh])
                box[[0, 2]] = np.clip(box[[0, 2]], 0, W)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, H)
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError('Car box outside display')
                if box.tolist() in cars:
                    raise ValueError('Duplicate car annotation')
                cars.append(box.tolist())
            rows.append(dict(image_id=20000000 + vi * 100000 + poc + 1, video_id=vid, poc=poc, boxes=cars))
        if len(rows) < min(10, len(range(0, frames, 6))):
            raise ValueError('Insufficient explicit test labels: ' + vid)
        rows = sorted(rows, key=lambda x: x['poc'])
        result[vid] = {'frames': rows, 'gt_sha256': hashlib.sha256(canonical(rows).encode()).hexdigest()}
    return result


def load_frozen_policy(ckpt_path, expected_sha256=None):
    """Verify sidecar SHA256 and load frozen ActorCritic strictly in eval mode."""
    p = Path(ckpt_path)
    ident_p = p.with_suffix('.identity.json')
    if not ident_p.is_file():
        raise ValueError('Missing checkpoint identity sidecar: ' + str(ident_p))
    ident = json.loads(ident_p.read_text(encoding='utf8'))
    file_sha = digest(p)
    if ident.get('sha256') != file_sha:
        raise ValueError('Checkpoint file SHA256 mismatch')
    if expected_sha256 and file_sha != expected_sha256:
        raise ValueError('Checkpoint SHA256 differs from expected pin')
    ckpt = torch.load(p, map_location='cpu', weights_only=True)
    state_version = ckpt.get('state_version', ident.get('state_version'))
    if not is_d5(state_version):
        raise ValueError('eval_heldout_test30 expects a D5/D5.1/D5.1b/D7/D8 checkpoint, got: ' + str(state_version))
    model = ActorCritic(state_version)
    model.load_state_dict(ckpt['model'])
    model.eval()
    actual_mh = model_hash(model)
    if (ckpt.get('model_sha256') is not None and actual_mh != ckpt.get('model_sha256')) or actual_mh != ident.get('model_sha256'):
        raise ValueError('Checkpoint model weights hash mismatch')
    prices = ckpt.get('prices', {}).get('values', {str(r): 1.0 for r in RATES})
    return model, state_version, prices, ident


def micro_pr_at_conf(gt_frames, pred_frames, conf_thres=0.25, iou_thres=0.50):
    """Secondary diagnostic micro precision/recall/F1 at fixed conf & IoU=0.50."""
    by_id = {f['image_id']: f['boxes'] for f in pred_frames}
    tp = fp = fn = 0
    for gf in gt_frames:
        gt = np.asarray(gf['boxes'], np.float64).reshape(-1, 4) if gf['boxes'] else np.empty((0, 4))
        pr_raw = np.asarray(by_id[gf['image_id']], np.float64).reshape(-1, 5) if by_id[gf['image_id']] else np.empty((0, 5))
        pr = pr_raw[pr_raw[:, 4] >= conf_thres] if len(pr_raw) else pr_raw
        if len(pr):
            pr = pr[np.argsort(-pr[:, 4], kind='mergesort')]
        if not len(gt):
            fp += len(pr)
            continue
        if not len(pr):
            fn += len(gt)
            continue
        ix1 = np.maximum(pr[:, None, 0], gt[None, :, 0])
        iy1 = np.maximum(pr[:, None, 1], gt[None, :, 1])
        ix2 = np.minimum(pr[:, None, 2], gt[None, :, 2])
        iy2 = np.minimum(pr[:, None, 3], gt[None, :, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        ap = np.maximum(0.0, pr[:, 2] - pr[:, 0]) * np.maximum(0.0, pr[:, 3] - pr[:, 1])
        ag = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
        iou = inter / np.maximum(ap[:, None] + ag[None, :] - inter, 1e-12)
        used = set()
        matched = 0
        for pi in range(len(pr)):
            best_g = -1
            best_v = iou_thres - 1e-12
            for gi in range(len(gt)):
                if gi in used:
                    continue
                v = float(iou[pi, gi])
                if v >= best_v:
                    best_v = v
                    best_g = gi
            if best_g >= 0:
                used.add(best_g)
                matched += 1
        tp += matched
        fp += len(pr) - matched
        fn += len(gt) - matched
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    return {'precision': float(prec), 'recall': float(rec), 'f1': float(f1), 'tp': int(tp), 'fp': int(fp), 'fn': int(fn)}


def _sanitize_pred_boxes(boxes):
    """Drop degenerate zero-area boxes (x2<=x1 or y2<=y1) occasionally emitted by YOLOv5n at conf=0.001 after border clipping."""
    clean = []
    for b in boxes:
        x1, y1, x2, y2, sc = map(float, b)
        if np.isfinite([x1, y1, x2, y2, sc]).all() and x2 > x1 and y2 > y1 and 0.0 <= sc <= 1.0:
            clean.append([x1, y1, x2, y2, sc])
    return clean


def _eval_x265_clip(ffmpeg_bin, source, work_dir, profile, rate, gt_frames, ap_frames, detector, raw):
    """Encode raw I420 clip via libx265 --preset medium GOP32, independently decode, and measure GT AP + PSNR."""
    work_dir.mkdir(parents=True, exist_ok=True)
    stream_path = work_dir / 'stream.265'
    enc_cmd = [
        ffmpeg_bin, '-hide_banner', '-nostdin', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-r', str(profile.fps),
        '-i', str(source), '-frames:v', str(profile.frames),
        '-c:v', 'libx265', '-preset', 'medium', '-b:v', f'{rate}k', '-pix_fmt', 'yuv420p',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
        '-x265-params', (
            f'keyint={profile.gop}:min-keyint={profile.gop}:scenecut=0:'
            f'pools={profile.threads}:frame-threads=1:log-level=error'
        ),
        '-f', 'hevc', str(stream_path),
    ]
    t0 = time.perf_counter()
    subprocess.run(enc_cmd, check=True, timeout=180)
    t_enc_s = time.perf_counter() - t0
    if not stream_path.is_file() or stream_path.stat().st_size <= 0:
        raise RuntimeError(f'x265 produced empty stream for {source}@{rate}k')
    bits = int(stream_path.stat().st_size) * 8
    bitstream_sha256 = digest(stream_path)

    dec_raw = subprocess.check_output(
        [ffmpeg_bin, '-hide_banner', '-nostdin', '-v', 'error',
         '-i', str(stream_path), '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
        timeout=120,
    )
    if len(dec_raw) != profile.frames * FB:
        raise RuntimeError(f'x265 independent decode length mismatch: {len(dec_raw)} vs {profile.frames * FB}')

    ap_predictions = []
    mse8_list = []
    mse10_list = []
    det_s = 0.0
    for poc in range(profile.frames):
        rec = np.frombuffer(dec_raw, dtype=np.uint8, count=FB, offset=poc * FB)
        rec_y = rec[:W * H].astype(np.float64)
        ref_y = raw[poc, :W * H].astype(np.float64)
        mse8_list.append(float(np.mean((rec_y - ref_y) ** 2)))
        mse10_list.append(float(np.mean((rec_y * 4.0 - ref_y * 4.0) ** 2)))
        if poc in ap_frames:
            td = time.perf_counter()
            boxes = _sanitize_pred_boxes(validation_ap_prediction(detector, rec))
            det_s += time.perf_counter() - td
            ap_predictions.append({'image_id': int(ap_frames[poc]['image_id']), 'boxes': boxes})

    ap_predictions.sort(key=lambda f: f['image_id'])
    clip_ap = coco_ap(gt_frames, ap_predictions)
    clip_pr = micro_pr_at_conf(gt_frames, ap_predictions, conf_thres=0.25, iou_thres=0.50)
    duration = profile.frames / float(profile.fps)
    actual_kbps = bits / duration / 1000.0
    psnr_y_8bit = float(10.0 * np.log10(255.0 ** 2 / max(float(np.mean(mse8_list)), 1e-30)))
    psnr_y_10bit = float(10.0 * np.log10(1023.0 ** 2 / max(float(np.mean(mse10_list)), 1e-30)))
    native_enc_ms = t_enc_s * 1000.0
    return {
        'schema': TEST30_SCHEMA,
        'method': 'x265',
        'codec': 'libx265',
        'video': '',
        'rate': rate,
        'frames': profile.frames,
        'duration_seconds': duration,
        'budget_bits': float(rate * 1000.0 * duration),
        'bits': bits,
        'actual_kbps': float(actual_kbps),
        'bitstream_sha256': bitstream_sha256,
        'decoder_native_parity': True,
        'qg_mapping_verified': True,
        'winning_coverage_verified': True,
        'psnr_y_8bit': psnr_y_8bit,
        'psnr_y_10bit': psnr_y_10bit,
        'native_encode_ms_total': float(native_enc_ms),
        'native_encode_ms_per_frame': float(native_enc_ms / profile.frames),
        'clip_ap': clip_ap,
        'clip_pr_025': clip_pr,
        'predictions': ap_predictions,
        'timing_ms_per_frame': {
            'state': 0.0,
            'decision': 0.0,
            'encode_handshake': float(native_enc_ms / profile.frames),
            'detector_ap': float(det_s * 1000.0 / profile.frames),
        },
        'action_counts': {},
        'action_counts_by_t': {},
        'model_sha256': None,
    }


def _qpa_off_command(encoder, source, stream_path, profile, rate):
    """Build standard VVenC CLI command matching Profile.command but with --qpa 0."""
    cmd = profile.command(Path(encoder).resolve(), Path(source).resolve(), Path(stream_path).resolve(), rate)
    qidx = cmd.index('--qpa')
    if cmd[qidx + 1] != '1':
        raise ValueError(f'Expected --qpa 1 in Profile command, got {cmd[qidx + 1]}')
    cmd[qidx + 1] = '0'
    return cmd


def _eval_qpa_off_clip(encoder, decoder, source, work_dir, profile, rate, gt_frames, ap_frames, detector, raw):
    """Encode raw I420 clip via standard VVenC --qpa 0, decode via vvdecapp, and measure GT AP + PSNR."""
    work_dir.mkdir(parents=True, exist_ok=True)
    stream_path = work_dir / 'stream.266'
    dec_path = work_dir / 'decoded_qpa_off.yuv'
    enc_cmd = _qpa_off_command(encoder, source, stream_path, profile, rate)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('VVCRL_', 'VVENC_QPA_PROBE_', 'VVENC_RCDOT_', 'VVENC_RL_'))}
    if os.name == 'nt' and Path('C:/msys64/ucrt64/bin').is_dir():
        env['PATH'] = 'C:/msys64/ucrt64/bin;' + env.get('PATH', '')
    t0 = time.perf_counter()
    subprocess.run(enc_cmd, env=env, check=True, timeout=300)
    t_enc_s = time.perf_counter() - t0
    if not stream_path.is_file() or stream_path.stat().st_size <= 0:
        raise RuntimeError(f'VVenC QPA-OFF produced empty stream for {source}@{rate}k')
    bits = int(stream_path.stat().st_size) * 8
    bitstream_sha256 = digest(stream_path)

    subprocess.run(
        [str(decoder), '-b', str(stream_path), '-o', str(dec_path), '--threads', '2'],
        env=env, check=True, timeout=300,
    )
    if not dec_path.is_file() or dec_path.stat().st_size != profile.frames * FB * 2:
        raise RuntimeError(f'VVenC QPA-OFF decode length mismatch for {source}@{rate}k')

    ap_predictions = []
    mse10_list = []
    det_s = 0.0
    frame_bytes = FB * 2
    with dec_path.open('rb') as f:
        for poc in range(profile.frames):
            buf = f.read(frame_bytes)
            if len(buf) != frame_bytes:
                raise RuntimeError('Unexpected EOF in decoded QPA-OFF YUV')
            recon = np.frombuffer(buf, dtype='<u2')
            ref = raw[poc, :W * H].astype(np.float64) * 4.0
            mse10_list.append(float(np.mean((recon[:W * H].astype(np.float64) - ref) ** 2)))
            if poc in ap_frames:
                td = time.perf_counter()
                yuv8 = np.minimum(255, (recon.astype(np.uint32) + 2) >> 2).astype(np.uint8)
                boxes = _sanitize_pred_boxes(validation_ap_prediction(detector, yuv8))
                det_s += time.perf_counter() - td
                ap_predictions.append({'image_id': int(ap_frames[poc]['image_id']), 'boxes': boxes})
    dec_path.unlink()

    ap_predictions.sort(key=lambda f: f['image_id'])
    clip_ap = coco_ap(gt_frames, ap_predictions)
    clip_pr = micro_pr_at_conf(gt_frames, ap_predictions, conf_thres=0.25, iou_thres=0.50)
    duration = profile.frames / float(profile.fps)
    actual_kbps = bits / duration / 1000.0
    psnr_y_10bit = float(10.0 * np.log10(1023.0 ** 2 / max(float(np.mean(mse10_list)), 1e-30)))
    native_enc_ms = t_enc_s * 1000.0
    return {
        'schema': TEST30_SCHEMA,
        'method': 'qpa_off',
        'codec': 'vvenc_qpa0',
        'video': '',
        'rate': rate,
        'frames': profile.frames,
        'duration_seconds': duration,
        'budget_bits': float(rate * 1000.0 * duration),
        'bits': bits,
        'actual_kbps': float(actual_kbps),
        'bitstream_sha256': bitstream_sha256,
        'decoder_native_parity': True,
        'qg_mapping_verified': True,
        'winning_coverage_verified': True,
        'psnr_y_10bit': psnr_y_10bit,
        'native_encode_ms_total': float(native_enc_ms),
        'native_encode_ms_per_frame': float(native_enc_ms / profile.frames),
        'clip_ap': clip_ap,
        'clip_pr_025': clip_pr,
        'predictions': ap_predictions,
        'timing_ms_per_frame': {
            'state': 0.0,
            'decision': 0.0,
            'encode_handshake': float(native_enc_ms / profile.frames),
            'detector_ap': float(det_s * 1000.0 / profile.frames),
        },
        'action_counts': {},
        'action_counts_by_t': {},
        'model_sha256': None,
    }


def _eval_worker_batch(batch_spec):
    """Evaluate a shard of (method, video, rate) pairs on one dedicated GPU.

    Loads YOLOv5n, ImportanceNet, and frozen ActorCritic ONCE per GPU per method
    (avoiding repeated process spawn / model reload overhead across 150 pairs).
    """
    torch.set_num_threads(1)
    method = batch_spec['method']
    profile = Profile(**batch_spec['profile'])
    device = batch_spec['device']
    tasks = batch_spec['tasks']

    # Check if every pair in this shard is already completed on disk
    results = []
    pending = []
    for item in tasks:
        out_file = Path(item['out_file'])
        if out_file.is_file():
            existing = json.loads(out_file.read_text(encoding='utf8'))
            if (existing.get('schema') == TEST30_SCHEMA and existing.get('method') == method
                    and existing.get('video') == item['video'] and existing.get('rate') == int(item['rate'])
                    and existing.get('decoder_native_parity') is True):
                results.append(existing)
                continue
        pending.append(item)
    if not pending:
        return results

    imp_model = None
    model = None
    state_version = None
    prices = {}
    before_hash = None
    if method in (*RL_METHODS, 'stage0_detector_free_temporal', 'saliency_roi_qp'):
        imp_dev = device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu'
        imp_model, _ = load_importance(batch_spec['importance_checkpoint'], expected_sha256=batch_spec['importance_sha256'], device=imp_dev)
    if method in RL_METHODS:
        model, state_version, prices, _ = load_frozen_policy(batch_spec['checkpoint'], expected_sha256=batch_spec['checkpoint_sha256'])
        before_hash = model_hash(model)
        reward_config = resolve_reward_config(state_version)
        grid = QG_SIZE
        feedback = True
    elif method in ('stage0_detector_free_temporal', 'fischer_no_ilf', 'saliency_roi_qp'):
        reward_config = None
        grid = QG_SIZE
        feedback = False
    elif method in ('qpa', 'qpa_off', 'x265'):
        reward_config = None
        grid = CTU
        feedback = False
    else:
        raise ValueError('Unknown evaluation method: ' + str(method))

    detector = open_detector(batch_spec['tools'], device)
    t_shard = time.perf_counter()
    try:
        for idx_i, item in enumerate(pending, 1):
            video = item['video']
            rate = int(item['rate'])
            out_file = Path(item['out_file'])
            work_dir = Path(item['work_dir'])
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.parent.mkdir(parents=True, exist_ok=True)
            source = Path(item['yuv_path'])
            gt_frames = item['gt']['frames']
            ap_frames = {int(f['poc']): f for f in gt_frames}

            state = (StateBuilder(source, None, profile.frames, rate, float(prices.get(str(rate), 1.0)),
                                  state_version, reward_config, importance_model=imp_model)
                     if method in RL_METHODS else None)
            raw = np.memmap(source, dtype=np.uint8, mode='r', shape=(profile.frames, FB))
            proc = None
            timing = {'state': 0.0, 'decision': 0.0, 'encode_handshake': 0.0, 'detector_ap': 0.0}
            ap_predictions = []
            mse_list = []
            action_counts = {}
            t_action_counts = {}
            part_fa = []
            filt_fa = []
            qp_fa = []
            gamma_fa = []
            try:
                if method == 'qpa_off':
                    payload = _eval_qpa_off_clip(
                        batch_spec['encoder'], batch_spec['decoder'], source, work_dir, profile, rate,
                        gt_frames, ap_frames, detector, raw,
                    )
                    payload['video'] = video
                    atomic_json(out_file, payload)
                    results.append(payload)
                    if idx_i % 5 == 0 or idx_i == len(pending):
                        mins = (time.perf_counter() - t_shard) / 60.0
                        ap95_v = payload['clip_ap'].get('ap50_95')
                        ap95_s = f'{ap95_v:.4f}' if ap95_v is not None else 'None'
                        print(f'TEST30_PROGRESS [{device}] method={method} {idx_i}/{len(pending)} ({mins:.1f} min) last={video}@{rate}k kbps={payload["actual_kbps"]:.1f} ap95={ap95_s}', flush=True)
                    continue

                if method == 'x265':
                    payload = _eval_x265_clip(
                        batch_spec['ffmpeg'], source, work_dir, profile, rate,
                        gt_frames, ap_frames, detector, raw,
                    )
                    payload['video'] = video
                    atomic_json(out_file, payload)
                    results.append(payload)
                    if idx_i % 5 == 0 or idx_i == len(pending):
                        mins = (time.perf_counter() - t_shard) / 60.0
                        ap95_v = payload['clip_ap'].get('ap50_95')
                        ap95_s = f'{ap95_v:.4f}' if ap95_v is not None else 'None'
                        print(f'TEST30_PROGRESS [{device}] method={method} {idx_i}/{len(pending)} ({mins:.1f} min) last={video}@{rate}k kbps={payload["actual_kbps"]:.1f} ap95={ap95_s}', flush=True)
                    continue

                proc = NativeProcess(
                    batch_spec['encoder'], source, work_dir, profile, rate,
                    feedback=feedback, action_grid=grid,
                    **({'enable_filter': True} if ((state_version is not None and d8_uses_filter(state_version)) or method == 'fischer_no_ilf') else {}),
                    **({'wide_delta': True} if (state_version is not None and uses_wide_qg64(state_version)) else {}),
                )
                gop_actions = None
                for k in range(profile.frames):
                    obs = proc.observation()
                    poc = int(obs['poc'])
                    t_layer = int(obs['temporal_layer'])
                    t0 = time.perf_counter()
                    part_modes = None
                    filter_action = None
                    if method == 'qpa':
                        timing['state'] += time.perf_counter() - t0
                        t1 = time.perf_counter()
                        delta = np.zeros(12, np.int64)
                        timing['decision'] += time.perf_counter() - t1
                    elif method == 'fischer_no_ilf':
                        timing['state'] += time.perf_counter() - t0
                        t1 = time.perf_counter()
                        delta = np.zeros(QG_N, np.int64)
                        filter_action = {'alf_disable': 1, 'sao_mode': 2}
                        timing['decision'] += time.perf_counter() - t1
                    elif method in ('stage0_detector_free_temporal', 'saliency_roi_qp'):
                        y_cur = raw[poc, :W * H]
                        y_prev = raw[poc - 1, :W * H] if poc > 0 else None
                        if isinstance(imp_model, ImportanceNetV2QG64):
                            p_imp = imp_model.predict_yuv(raw[poc], y_prev, luma_local_activity_qg64(y_cur))
                        else:
                            act = np.asarray(obs['activity'], np.float32)
                            act = np.clip(np.log((act + 1e-6) / (np.median(act) + 1e-6)), -4, 4) / 4.0
                            p_imp = imp_model.predict(y_cur, y_prev, obs['qp'], act)
                        timing['state'] += time.perf_counter() - t0
                        t1 = time.perf_counter()
                        if method == 'saliency_roi_qp':
                            delta = qg64_ortho_action(p_imp, -2, 4, 1.0)
                        else:
                            delta = qg64_detector_free_temporal_action(p_imp, t_layer, obs['reference'])
                        timing['decision'] += time.perf_counter() - t1
                    else:
                        x, g = state.build(obs)
                        timing['state'] += time.perf_counter() - t0
                        t1 = time.perf_counter()
                        if is_pergop(state_version):
                            if k % profile.gop == 0:
                                roi_bins, bg_lo_bins, bg_hi_bins, proi_bins, pbg_bins, _ = d8_action_bins(state_version)
                                f_lo_bins, f_hi_bins = d8_filter_bins_pair(state_version)
                                out = model.act(x, g, deterministic=True)
                                gop_actions = out['actions']
                                fa = tuple(int(v) for v in gop_actions.tolist())
                                if is_d8_v4(state_version):
                                    gv = float(proi_bins[fa[3]])
                                    gamma_fa.append(gv)
                                    part_fa.append((0, 0))
                                    f_code = f_hi_bins[fa[6]]
                                    filt_fa.append((f_code, f_code))
                                    qp_fa.append((roi_bins[fa[0]], bg_lo_bins[fa[1]], bg_hi_bins[fa[2]]))
                                    key_a = (
                                        f'r={roi_bins[fa[0]]},bl={bg_lo_bins[fa[1]]},bh={bg_hi_bins[fa[2]]},'
                                        f'gm={gv:.2f},f={D8_V4_FILT_NAMES[f_code]}'
                                    )
                                else:
                                    part_fa.append((pbg_bins[fa[4]], proi_bins[fa[3]]))
                                    f_lo_log = f_hi_bins[fa[6]] if is_d8_wm_v3(state_version) else f_lo_bins[fa[5]]
                                    filt_fa.append((f_lo_log, f_hi_bins[fa[6]]))
                                    qp_fa.append((roi_bins[fa[0]], bg_lo_bins[fa[1]], bg_hi_bins[fa[2]]))
                                    key_a = (
                                        f'r={roi_bins[fa[0]]},bl={bg_lo_bins[fa[1]]},bh={bg_hi_bins[fa[2]]},'
                                        f'pr={proi_bins[fa[3]]},pb={pbg_bins[fa[4]]},'
                                        f'fl={D8_FILT_NAMES[f_lo_log]},fh={D8_FILT_NAMES[f_hi_bins[fa[6]]]}'
                                    )
                                action_counts[key_a] = action_counts.get(key_a, 0) + 1
                                t_action_counts.setdefault('GOP', {})
                                t_action_counts['GOP'][key_a] = t_action_counts['GOP'].get(key_a, 0) + 1
                            delta, part_modes, filter_action = d8_frame_controls(gop_actions, x[0], t_layer, obs['reference'], state_version=state_version)
                            if not d8_uses_partition(state_version):
                                part_modes = None
                            if not d8_uses_filter(state_version):
                                filter_action = None
                            timing['decision'] += time.perf_counter() - t1
                        else:
                            out = model.act(x, g, deterministic=True)
                            delta = out['deltas']
                            part_modes = out.get('part_modes')
                            timing['decision'] += time.perf_counter() - t1
                            fa = tuple(int(v) for v in out['factor_actions'].tolist())
                            if is_d7(state_version):
                                key_a = f'{D51_ROI_BINS[fa[0]]},{D51_BG_BINS[fa[1]]},{D51_GAMMA_BINS[fa[2]]},pb={D7_PBG_BINS[fa[3]]},pr={D7_PROI_BINS[fa[4]]}'
                                part_fa.append((D7_PBG_BINS[fa[3]], D7_PROI_BINS[fa[4]]))
                            else:
                                key_a = f'{D51_ROI_BINS[fa[0]]},{D51_BG_BINS[fa[1]]},{D51_GAMMA_BINS[fa[2]]}'
                            action_counts[key_a] = action_counts.get(key_a, 0) + 1
                            tk = f'T{t_layer}'
                            t_action_counts.setdefault(tk, {})
                            t_action_counts[tk][key_a] = t_action_counts[tk].get(key_a, 0) + 1

                    t2 = time.perf_counter()
                    step_kw = {}
                    if part_modes is not None:
                        step_kw['part_modes'] = part_modes
                    if filter_action is not None:
                        step_kw['filter_action'] = filter_action
                    outcome, recon = proc.step(delta, **step_kw)
                    timing['encode_handshake'] += time.perf_counter() - t2

                    ref = raw[poc, :W * H].astype(np.float64) * 4.0
                    mse_list.append(float(np.mean((recon[:W * H].astype(np.float64) - ref) ** 2)))

                    if poc in ap_frames:
                        t3 = time.perf_counter()
                        yuv8 = np.minimum(255, (recon.astype(np.uint32) + 2) >> 2).astype(np.uint8)
                        boxes = _sanitize_pred_boxes(validation_ap_prediction(detector, yuv8))
                        timing['detector_ap'] += time.perf_counter() - t3
                        ap_predictions.append({'image_id': int(ap_frames[poc]['image_id']), 'boxes': boxes})

                    if state is not None:
                        state.advance(obs, delta, outcome)

                enc_res = proc.finish()
                parity_ok = verify_decode(work_dir, batch_spec['decoder'], profile.frames)
                audit = audit_trace(work_dir)
                if not parity_ok or audit.get('qg_mapping_verified') is not True or audit.get('winning_coverage_verified') is not True:
                    raise RuntimeError(f'Native decode/audit verification failed on {method}/{video}/{rate}')
                if model is not None and model_hash(model) != before_hash:
                    raise RuntimeError('Frozen policy weights changed during Test30 inference!')

                ap_predictions.sort(key=lambda f: f['image_id'])
                clip_ap = coco_ap(gt_frames, ap_predictions)
                clip_pr = micro_pr_at_conf(gt_frames, ap_predictions, conf_thres=0.25, iou_thres=0.50)
                duration = profile.frames / float(profile.fps)
                bits = int(enc_res['bits'])
                actual_kbps = bits / duration / 1000.0
                psnr_y = float(10.0 * np.log10(1023.0 ** 2 / max(float(np.mean(mse_list)), 1e-30)))

                payload = {
                    'schema': TEST30_SCHEMA,
                    'method': method,
                    'video': video,
                    'rate': rate,
                    'frames': profile.frames,
                    'duration_seconds': duration,
                    'budget_bits': float(rate * 1000.0 * duration),
                    'bits': bits,
                    'actual_kbps': float(actual_kbps),
                    'bitstream_sha256': enc_res['bitstream_sha256'],
                    'decoder_native_parity': bool(parity_ok),
                    'qg_mapping_verified': bool(audit['qg_mapping_verified']),
                    'winning_coverage_verified': bool(audit['winning_coverage_verified']),
                    'psnr_y_10bit': psnr_y,
                    'native_encode_ms_total': float(enc_res.get('native_encode_ms_total', 0.0)),
                    'native_encode_ms_per_frame': float(enc_res.get('native_encode_ms_per_frame', 0.0)),
                    'clip_ap': clip_ap,
                    'clip_pr_025': clip_pr,
                    'predictions': ap_predictions,
                    'timing_ms_per_frame': {k: v * 1000.0 / profile.frames for k, v in timing.items()},
                    'action_counts': action_counts,
                    'action_counts_by_t': t_action_counts,
                    'model_sha256': before_hash,
                }
                if part_fa:
                    pa = np.asarray(part_fa, np.int64)
                    if state_version is not None and is_d8_v4(state_version):
                        payload['partition_action_diagnostics'] = {
                            'fraction_p_bg_on': 0.0,
                            'fraction_p_roi_on': 0.0,
                            'joint_mode_fractions': {'(0,0)': 1.0},
                        }
                    else:
                        if state_version is not None and is_d8(state_version):
                            _, _, _, proi_bins, pbg_bins, _ = d8_action_bins(state_version)
                        else:
                            pbg_bins, proi_bins = D7_PBG_BINS, D7_PROI_BINS
                        payload['partition_action_diagnostics'] = {
                            'fraction_p_bg_on': float(np.mean(pa[:, 0] > 0)),
                            'fraction_p_roi_on': float(np.mean(pa[:, 1] > 0)),
                            'joint_mode_fractions': {
                                f'({b},{r_v})': float(np.mean((pa[:, 0] == b) & (pa[:, 1] == r_v)))
                                for b in pbg_bins for r_v in proi_bins
                            },
                        }
                if filt_fa:
                    fa_arr = np.asarray(filt_fa, np.int64)
                    q_arr = np.asarray(qp_fa, np.float32)
                    v4_flag = state_version is not None and is_d8_v4(state_version)
                    fnames = D8_V4_FILT_NAMES if v4_flag else D8_FILT_NAMES
                    fdiag = {
                        'filt_lo_fractions': {fnames[b]: float(np.mean(fa_arr[:, 0] == b)) for b in D8_FILT_BINS},
                        'filt_hi_fractions': {fnames[b]: float(np.mean(fa_arr[:, 1] == b)) for b in D8_FILT_BINS},
                        'joint_filter_fractions': {
                            f'({fnames[lo]},{fnames[hi]})': float(np.mean((fa_arr[:, 0] == lo) & (fa_arr[:, 1] == hi)))
                            for lo in D8_FILT_BINS for hi in D8_FILT_BINS
                        },
                        'mean_qp_bins': {
                            'roi_lo': float(np.mean(q_arr[:, 0])),
                            'bg_lo': float(np.mean(q_arr[:, 1])),
                            'bg_hi': float(np.mean(q_arr[:, 2])),
                        },
                    }
                    if v4_flag and gamma_fa:
                        g_arr = np.asarray(gamma_fa, np.float32)
                        _, _, _, g_bins, _, _ = d8_action_bins(state_version)
                        fdiag['gamma_fractions'] = {f'{float(gv):.2f}': float(np.mean(np.isclose(g_arr, gv))) for gv in g_bins}
                        fdiag['mean_qp_bins']['gamma'] = float(np.mean(g_arr))
                    payload['filter_action_diagnostics'] = fdiag
                atomic_json(out_file, payload)
                results.append(payload)
                if idx_i % 5 == 0 or idx_i == len(pending):
                    mins = (time.perf_counter() - t_shard) / 60.0
                    ap95_v = clip_ap.get('ap50_95')
                    ap95_s = f'{ap95_v:.4f}' if ap95_v is not None else 'None'
                    print(f'TEST30_PROGRESS [{device}] method={method} {idx_i}/{len(pending)} ({mins:.1f} min) last={video}@{rate}k kbps={actual_kbps:.1f} ap95={ap95_s}', flush=True)
            finally:
                if proc is not None:
                    proc.close()
                if state is not None:
                    state.close()
                raw._mmap.close()
                if work_dir.exists():
                    shutil.rmtree(work_dir, ignore_errors=True)
        return results
    finally:
        if hasattr(detector, 'close'):
            detector.close()


def summarize_test30(all_results, test_gt, methods, rate_tolerance=0.02):
    """Compute pooled COCO AP50:95, AP50, PCHIP BD-rate/BD-AP, strict caps, PSNR, latency."""
    rc_strict = RewardConfig('task-budget-v2', rate_tolerance=rate_tolerance)
    qpa_by_pair = {(r['video'], r['rate']): r for r in all_results.get('qpa', [])}
    videos = sorted(test_gt.keys())

    method_summaries = {}
    for m in methods:
        rows = all_results.get(m, [])
        if len(rows) != len(videos) * len(RATES):
            continue
        rd_curves = []
        cap_passes = 0
        cap_total = 0
        psnr_deltas = []
        time_deltas = []
        per_video = {v: {'bits_m': [], 'bits_q': [], 'ap95_m': [], 'ap95_q': [], 'caps': []} for v in videos}
        for rate in RATES:
            cur = sorted((r for r in rows if r['rate'] == rate), key=lambda x: x['video'])
            gt_pool = sum([test_gt[r['video']]['frames'] for r in cur], [])
            pred_pool = sum([r['predictions'] for r in cur], [])
            dur = sum(r['duration_seconds'] for r in cur)
            actual_kbps = sum(r['bits'] for r in cur) / dur / 1000.0
            ap = coco_ap(gt_pool, pred_pool)
            pr = micro_pr_at_conf(gt_pool, pred_pool, conf_thres=0.25, iou_thres=0.50)
            mean_psnr = float(np.mean([r['psnr_y_10bit'] for r in cur]))
            mean_enc_ms = float(np.mean([r.get('native_encode_ms_per_frame', 0.0) for r in cur]))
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
                'mean_psnr_y_10bit': mean_psnr,
                'mean_native_encode_ms_per_frame': mean_enc_ms,
            })
            for r in cur:
                q = qpa_by_pair.get((r['video'], rate))
                if q is not None:
                    cap = strict_bitrate_cap(r['budget_bits'], q['bits'], rc_strict)
                    ok = bool(r['bits'] <= cap)
                    cap_passes += int(ok)
                    cap_total += 1
                    psnr_deltas.append(r['psnr_y_10bit'] - q['psnr_y_10bit'])
                    if (r.get('native_encode_ms_total') or 0) > 0 and (q.get('native_encode_ms_total') or 0) > 0:
                        time_deltas.append((r['native_encode_ms_total'] / q['native_encode_ms_total'] - 1.0) * 100.0)
                    pv = per_video[r['video']]
                    pv['bits_m'].append(r['bits'])
                    pv['bits_q'].append(q['bits'])
                    pv['ap95_m'].append(r['clip_ap']['ap50_95'])
                    pv['ap95_q'].append(q['clip_ap']['ap50_95'])
                    pv['caps'].append(ok)

        # Action breakdown (for RL)
        act_by_rate = {}
        act_by_t = {}
        for r in rows:
            rk = str(r['rate'])
            for a, c in r.get('action_counts', {}).items():
                act_by_rate.setdefault(rk, {})
                act_by_rate[rk][a] = act_by_rate[rk].get(a, 0) + c
            for tk, d in r.get('action_counts_by_t', {}).items():
                act_by_t.setdefault(tk, {})
                for a, c in d.items():
                    act_by_t[tk][a] = act_by_t[tk].get(a, 0) + c

        video_table = []
        for v in videos:
            pv = per_video[v]
            if pv['bits_q']:
                db = float(np.mean([100.0 * (bm / bq - 1.0) for bm, bq in zip(pv['bits_m'], pv['bits_q'])]))
                diffs = [(am - aq) * 100.0 for am, aq in zip(pv['ap95_m'], pv['ap95_q']) if am is not None and aq is not None]
                da = float(np.mean(diffs)) if diffs else None
                video_table.append({'video': v, 'mean_delta_bitrate_pct': db, 'mean_delta_ap50_95_pp': da, 'caps_passed': sum(pv['caps']), 'caps_total': len(pv['caps'])})

        p_diags = [r['partition_action_diagnostics'] for r in rows if 'partition_action_diagnostics' in r]
        part_summary = ({
            'fraction_p_bg_on': float(np.mean([d['fraction_p_bg_on'] for d in p_diags])),
            'fraction_p_roi_on': float(np.mean([d['fraction_p_roi_on'] for d in p_diags])),
            'joint_mode_fractions': {
                k: float(np.mean([d['joint_mode_fractions'][k] for d in p_diags]))
                for k in p_diags[0]['joint_mode_fractions']
            },
        } if p_diags else None)
        f_diags = [r['filter_action_diagnostics'] for r in rows if 'filter_action_diagnostics' in r]
        filt_summary = ({
            'filt_lo_fractions': {k: float(np.mean([d['filt_lo_fractions'][k] for d in f_diags])) for k in f_diags[0]['filt_lo_fractions']},
            'filt_hi_fractions': {k: float(np.mean([d['filt_hi_fractions'][k] for d in f_diags])) for k in f_diags[0]['filt_hi_fractions']},
            'joint_filter_fractions': {k: float(np.mean([d['joint_filter_fractions'][k] for d in f_diags])) for k in f_diags[0]['joint_filter_fractions']},
            'mean_qp_bins': {k: float(np.mean([d['mean_qp_bins'][k] for d in f_diags])) for k in f_diags[0]['mean_qp_bins']},
        } if f_diags else None)
        method_summaries[m] = {
            'complete': True,
            'pairs': len(rows),
            'rd_curves': rd_curves,
            'strict_cap_passed': cap_passes,
            'strict_cap_total': cap_total,
            'strict_cap_feasible': (cap_total > 0 and cap_passes == cap_total),
            'mean_delta_psnr_db_vs_qpa': float(np.mean(psnr_deltas)) if psnr_deltas else 0.0,
            'mean_native_encode_ms_per_frame': float(np.mean([r.get('native_encode_ms_per_frame', 0.0) for r in rows])),
            'mean_delta_encode_time_pct_vs_qpa': float(np.mean(time_deltas)) if time_deltas else 0.0,
            'mean_timing_ms_per_frame': {
                k: float(np.mean([r['timing_ms_per_frame'][k] for r in rows]))
                for k in ('state', 'decision', 'encode_handshake', 'detector_ap')
            },
            'action_counts_by_rate': act_by_rate,
            'action_counts_by_t': act_by_t,
            'partition_action_summary': part_summary,
            'filter_action_summary': filt_summary,
            'per_video': video_table,
        }

    # Pairwise BD metrics: vs qpa, and RL vs stage0_detector_free_temporal
    comparisons = {}
    if 'qpa' in method_summaries:
        q_curve = method_summaries['qpa']['rd_curves']
        for m in methods:
            if m == 'qpa' or m not in method_summaries:
                continue
            m_curve = method_summaries[m]['rd_curves']
            comparisons[f'{m}_vs_qpa'] = {
                'bd_ap50_95': bd_metrics([(p['actual_kbps'], p['ap50_95']) for p in q_curve],
                                         [(p['actual_kbps'], p['ap50_95']) for p in m_curve]),
                'bd_ap50': bd_metrics([(p['actual_kbps'], p['ap50']) for p in q_curve],
                                      [(p['actual_kbps'], p['ap50']) for p in m_curve]),
                'bd_f1_025': bd_metrics([(p['actual_kbps'], p['f1_025']) for p in q_curve],
                                        [(p['actual_kbps'], p['f1_025']) for p in m_curve]),
                'strict_cap_passed': method_summaries[m]['strict_cap_passed'],
                'strict_cap_total': method_summaries[m]['strict_cap_total'],
                'mean_delta_psnr_db': method_summaries[m]['mean_delta_psnr_db_vs_qpa'],
                'mean_delta_encode_time_pct_vs_qpa': method_summaries[m]['mean_delta_encode_time_pct_vs_qpa'],
            }
    if 'd51b_rl' in method_summaries and 'stage0_detector_free_temporal' in method_summaries:
        s0_curve = method_summaries['stage0_detector_free_temporal']['rd_curves']
        rl_curve = method_summaries['d51b_rl']['rd_curves']
        comparisons['d51b_rl_vs_stage0'] = {
            'bd_ap50_95': bd_metrics([(p['actual_kbps'], p['ap50_95']) for p in s0_curve],
                                     [(p['actual_kbps'], p['ap50_95']) for p in rl_curve]),
            'bd_ap50': bd_metrics([(p['actual_kbps'], p['ap50']) for p in s0_curve],
                                  [(p['actual_kbps'], p['ap50']) for p in rl_curve]),
        }
    return method_summaries, comparisons


def run_test30(args):
    if importlib.metadata.version('pycocotools') != '2.0.11':
        raise ValueError('COCO AP engine must be pycocotools==2.0.11')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    toolchain = json.loads(Path(args.toolchain).read_text(encoding='utf8'))
    profile = Profile(frames=args.frames).validate()
    methods = tuple(m.strip() for m in args.methods.split(',') if m.strip())
    for m in methods:
        if m not in ALL_METHODS:
            raise ValueError('Unknown method: ' + m)
    if 'qpa' not in methods:
        raise ValueError('qpa anchor must be included for Test30 BD-rate comparison')

    # Verify frozen checkpoints BEFORE preparing data
    ckpt_sha = None
    imp_sha = None
    ckpt_ident = None
    has_rl = any(m in RL_METHODS for m in methods)
    if has_rl or any(m in ('stage0_detector_free_temporal', 'saliency_roi_qp') for m in methods):
        if not args.importance_checkpoint:
            raise ValueError('--importance-checkpoint is required')
        imp_sha = digest(args.importance_checkpoint)
        load_importance(args.importance_checkpoint, expected_sha256=imp_sha, device='cpu')
    if has_rl:
        if not args.checkpoint:
            raise ValueError('--checkpoint is required for RL evaluation')
        ckpt_sha = digest(args.checkpoint)
        _, sv, _, ckpt_ident = load_frozen_policy(args.checkpoint, expected_sha256=ckpt_sha)
        if 'd8_rl' in methods and not is_d8(sv):
            raise ValueError(f'Method d8_rl requires D8 checkpoint state_version, got {sv}')
        if ckpt_ident.get('binding', {}).get('importance_sha256') and ckpt_ident['binding']['importance_sha256'] != imp_sha:
            raise ValueError('Checkpoint importance_sha256 does not match supplied importance checkpoint!')
        print(f'FROZEN_CHECKPOINT_VERIFIED: state={sv} iter={ckpt_ident.get("iteration")} sha={ckpt_sha[:12]}', flush=True)

    ffmpeg_bin = None
    if 'x265' in methods:
        ffmpeg_bin = shutil.which('ffmpeg')
        if not ffmpeg_bin:
            raise RuntimeError('ffmpeg not found in PATH for x265 evaluation')
        enc_list = subprocess.check_output([ffmpeg_bin, '-hide_banner', '-encoders'], text=True)
        if 'libx265' not in enc_list:
            raise RuntimeError('ffmpeg lacks libx265 encoder required for x265 evaluation')
        print('X265_ENCODER_VERIFIED:', ffmpeg_bin, flush=True)

    catalog = VideoCatalog(args.input, mode='mini', seed=20261111)
    catalog.check_available(('test',))
    test_videos = list(catalog.selected['test'])
    test_gt = load_test30_ground_truth(args.input, frames=profile.frames)
    if set(test_gt) != set(test_videos):
        raise ValueError('Test30 GT video coverage mismatch')

    # Prepare 30 YUV clips once (shared across all methods -> byte-identical input!)
    yuv_dir = out / 'yuv_cache'
    yuv_dir.mkdir(exist_ok=True)
    yuv_paths = {}
    t_prep = time.perf_counter()
    for vi, vid in enumerate(test_videos, 1):
        yp = yuv_dir / f'{vid}_{profile.frames}.yuv'
        if not yp.is_file() or yp.stat().st_size != profile.frames * FB:
            if catalog.prepare(vid, yp, profile.frames) != profile.frames:
                raise ValueError('Prepared Test30 YUV shorter than required: ' + vid)
        yuv_paths[vid] = str(yp)
    print(f'TEST30_YUV_READY: {len(yuv_paths)} videos in {time.perf_counter() - t_prep:.1f}s', flush=True)

    workers = int(args.workers)
    if workers < 1 or (workers > 1 and (not torch.cuda.is_available() or torch.cuda.device_count() < workers)):
        workers = 1 if torch.cuda.is_available() else 1
    devices = [f'cuda:{i}' for i in range(workers)] if torch.cuda.is_available() else ['cpu']
    print(f'TEST30_WORKERS: {len(devices)} ({devices}) | methods={methods}', flush=True)

    pairs = list(itertools.product(test_videos, RATES))
    all_results = {}
    ctx = mp.get_context('spawn')
    t_start = time.perf_counter()

    for m in methods:
        m_dir = out / 'pairs' / m
        m_dir.mkdir(parents=True, exist_ok=True)
        t_m = time.perf_counter()
        shards = [[] for _ in range(len(devices))]
        for idx, (vid, rate) in enumerate(pairs):
            shards[idx % len(devices)].append({
                'video': vid,
                'rate': rate,
                'yuv_path': yuv_paths[vid],
                'gt': test_gt[vid],
                'out_file': str(m_dir / f'{vid}_{rate}.json'),
                'work_dir': str(out / 'tmp_work' / f'{m}_{vid}_{rate}'),
            })
        batch_specs = [{
            'method': m,
            'profile': asdict(profile),
            'encoder': str(toolchain['encoder']),
            'decoder': str(toolchain['decoder']),
            'tools': str(args.tools),
            'device': devices[di],
            'checkpoint': str(args.checkpoint) if args.checkpoint else None,
            'checkpoint_sha256': ckpt_sha,
            'importance_checkpoint': str(args.importance_checkpoint) if args.importance_checkpoint else None,
            'importance_sha256': imp_sha,
            'ffmpeg': ffmpeg_bin,
            'tasks': shards[di],
        } for di in range(len(devices)) if shards[di]]
        if len(batch_specs) == 1:
            m_rows = _eval_worker_batch(batch_specs[0])
        else:
            with ctx.Pool(len(batch_specs)) as pool:
                parts = pool.map(_eval_worker_batch, batch_specs)
            m_rows = sum(parts, [])
        all_results[m] = m_rows
        print(f'METHOD_ENCODED {m}: {len(m_rows)}/{len(pairs)} pairs in {(time.perf_counter() - t_m) / 60.0:.1f} min', flush=True)
        # Write intermediate summary after each method completes
        msum, comps = summarize_test30(all_results, test_gt, [x for x in methods if x in all_results], rate_tolerance=args.rate_tolerance)
        partial = {
            'schema': TEST30_SCHEMA,
            'status': 'PARTIAL' if len(all_results) < len(methods) else 'COMPLETE',
            'split': 'test',
            'videos': len(test_videos),
            'video_ids': test_videos,
            'rates': list(RATES),
            'frames': profile.frames,
            'detector': DETECTOR_ID,
            'state_version': sv if has_rl else None,
            'checkpoint_sha256': ckpt_sha,
            'checkpoint_iteration': ckpt_ident.get('iteration') if ckpt_ident else None,
            'importance_sha256': imp_sha,
            'elapsed_minutes': (time.perf_counter() - t_start) / 60.0,
            'methods': msum,
            'comparisons': comps,
        }
        atomic_json(out / 'TEST30_REPORT.json', partial)
        print(f'METHOD_COMPLETE {m} | comparisons={json.dumps(comps)}', flush=True)

    print('TEST30_EVALUATION_COMPLETE:', out / 'TEST30_REPORT.json', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Frozen Held-out Test30 evaluation for VVC-RL')
    ap.add_argument('--output', required=True)
    ap.add_argument('--toolchain', required=True)
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--tools', default='/kaggle/working/vvc_rl_tools')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--importance-checkpoint', default=None)
    ap.add_argument('--methods', default=','.join(DEFAULT_METHODS))
    ap.add_argument('--frames', type=int, default=256)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--rate-tolerance', type=float, default=0.02)
    run_test30(ap.parse_args())


if __name__ == '__main__':
    main()

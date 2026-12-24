"""Read-only VVC Component-Wise Impact Study on BDD100K Test-30.

Evaluates 1 Anchor (VVenC medium QPA-ON) + 12 standalone VVC component
configurations spanning all 4 VVC pillars without modifying any existing
runtime/native C++ files or training any model:

  - Bit Allocation / QP : qpa_off, bim_off, qpa_bim_off
  - In-Loop & Temporal  : dbf_off, sao_off, alf_off, sao_alf_off, mctf_off
  - Prediction Tools    : inter_refine_off (DMVR/BDOF),
                          inter_complex_off (Affine/Geo),
                          intra_new_off (MIP/ISP)
  - Spatial Partition   : bg_mtt_prune (QG64 ImportanceNet, p_bg=2, dQP=0)

Records BD-R50, BD-R50:95, BD-F1@0.25, ΔmAP50, ΔmAP50:95, ΔPrecision,
ΔRecall, ΔF1, ΔPSNR, strict bitrate cap compliance, and same-session ΔT_enc%.
"""
from dataclasses import asdict
from pathlib import Path
import argparse, hashlib, importlib.metadata, itertools, json, multiprocessing as mp, os, shutil, subprocess, sys, time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_heldout_test30 import load_test30_ground_truth, micro_pr_at_conf
from vvcrl.config import (
    W, H, FB, QG_SIZE, QG_N, RATES,
    Profile, RewardConfig, atomic_json, digest,
)
from vvcrl.controls import qg64_partition_modes
from vvcrl.data import DETECTOR_ID, open_detector, validation_ap_prediction
from vvcrl.engine import NativeProcess, verify_decode
from vvcrl.importance import ImportanceNetV2QG64, load_importance, luma_local_activity_qg64
from vvcrl.locked.data import VideoCatalog
from vvcrl.metrics import bd_metrics, coco_ap
from vvcrl.reward import strict_bitrate_cap

COMPONENT_SCHEMA = 'vvc-rl-component-study-test30/1'
PREFLIGHT_SCHEMA = 'vvc-rl-component-study-preflight/1'
MERGED_SCHEMA = 'vvc-rl-component-study-merged/1'

COMPONENT_SPECS = {
    'anchor_qpa': {
        'label': 'VVC Default (QPA-ON)',
        'group': 'anchor',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': (),
    },
    'qpa_off': {
        'label': 'QPA=0',
        'group': 'bit_alloc',
        'mode': 'cli',
        'qpa': 0,
        'extra_additional': (),
    },
    'bim_off': {
        'label': 'BIM=0',
        'group': 'bit_alloc',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('BIM=0',),
    },
    'qpa_bim_off': {
        'label': 'QPA=0 + BIM=0',
        'group': 'bit_alloc',
        'mode': 'cli',
        'qpa': 0,
        'extra_additional': ('BIM=0',),
    },
    'dbf_off': {
        'label': 'DBF=0 (EDO=0)',
        'group': 'filtering',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('LoopFilterDisable=1', 'EDO=0'),
    },
    'sao_off': {
        'label': 'SAO=0',
        'group': 'filtering',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('SAO=0',),
    },
    'alf_off': {
        'label': 'ALF=0 (CCALF=0)',
        'group': 'filtering',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('ALF=0', 'CCALF=0'),
    },
    'sao_alf_off': {
        'label': 'SAO=0 + ALF=0',
        'group': 'filtering',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('SAO=0', 'ALF=0', 'CCALF=0'),
    },
    'mctf_off': {
        'label': 'MCTF=0 (BIM=0)',
        'group': 'filtering',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('MCTF=0', 'BIM=0', 'PerceptQPATempFiltIPic=0'),
    },
    'inter_refine_off': {
        'label': 'DMVR=0 + BDOF=0',
        'group': 'prediction',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('DMVR=0', 'BDOF=0'),
    },
    'inter_complex_off': {
        'label': 'Affine=0 + Geo=0',
        'group': 'prediction',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('Affine=0', 'Geo=0'),
    },
    'intra_new_off': {
        'label': 'MIP=0 + ISP=0',
        'group': 'prediction',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('MIP=0', 'ISP=0'),
    },
    'bg_mtt_prune': {
        'label': 'BG-MTT Prune (p_bg=2, dQP=0)',
        'group': 'partition',
        'mode': 'native_part',
        'qpa': 1,
        'extra_additional': (),
        'p_bg': 2,
        'p_roi': 0,
    },
    'depquant_off': {
        'label': 'DepQuant=0',
        'group': 'transform',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('DepQuant=0',),
    },
    'transform_new_off': {
        'label': 'LFNST=0 + MTSImplicit=0',
        'group': 'transform',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('LFNST=0', 'MTSImplicit=0'),
    },
    'chroma_cc_off': {
        'label': 'JointCbCr=0 + CCLM=0',
        'group': 'transform',
        'mode': 'cli',
        'qpa': 1,
        'extra_additional': ('JointCbCr=0', 'LMChroma=0'),
    },
}

BATCH_PRESETS = {
    'batch1': (
        'anchor_qpa',
        'qpa_off',
        'bim_off',
        'qpa_bim_off',
        'dbf_off',
        'sao_off',
        'alf_off',
    ),
    'batch2': (
        'anchor_qpa',
        'sao_alf_off',
        'mctf_off',
        'inter_refine_off',
        'inter_complex_off',
        'intra_new_off',
        'bg_mtt_prune',
    ),
    'batch3': (
        'anchor_qpa',
        'depquant_off',
        'transform_new_off',
        'chroma_cc_off',
    ),
    'all': tuple(COMPONENT_SPECS.keys()),
}


def _clean_env():
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(('VVCRL_', 'VVENC_QPA_PROBE_', 'VVENC_RCDOT_', 'VVENC_RL_'))
    }
    if os.name == 'nt' and Path('C:/msys64/ucrt64/bin').is_dir():
        env['PATH'] = 'C:/msys64/ucrt64/bin;' + env.get('PATH', '')
    return env


def build_component_command(encoder, source, stream_path, profile, rate, spec):
    """Build standard VVenC CLI command matching Profile with exact component overrides."""
    cmd = profile.command(Path(encoder).resolve(), Path(source).resolve(), Path(stream_path).resolve(), rate)
    qpa_val = int(spec['qpa'])
    if qpa_val not in (0, 1):
        raise ValueError(f'Invalid qpa setting: {qpa_val}')
    qidx = cmd.index('--qpa')
    cmd[qidx + 1] = str(qpa_val)

    extras = tuple(spec.get('extra_additional', ()))
    if extras:
        aidx = cmd.index('--additional')
        base_tokens = [tok for tok in cmd[aidx + 1].split(':') if tok]
        seen_keys = set()
        for tok in base_tokens:
            if '=' not in tok:
                raise ValueError(f'Malformed --additional token: {tok}')
            seen_keys.add(tok.split('=', 1)[0])
        new_tokens = list(base_tokens)
        for tok in extras:
            if '=' not in tok:
                raise ValueError(f'Malformed extra_additional token: {tok}')
            k = tok.split('=', 1)[0]
            if k in seen_keys:
                raise ValueError(f'Duplicate --additional key: {k}')
            seen_keys.add(k)
            new_tokens.append(tok)
        cmd[aidx + 1] = ':'.join(new_tokens)
    return cmd


def _resolve_methods(batch_name, methods_override=None):
    if methods_override:
        methods = tuple(m.strip() for m in methods_override.split(',') if m.strip())
    else:
        if batch_name not in BATCH_PRESETS:
            raise ValueError(f'Unknown batch preset: {batch_name}')
        methods = BATCH_PRESETS[batch_name]
    for m in methods:
        if m not in COMPONENT_SPECS:
            raise ValueError(f'Unknown component config: {m}')
    if 'anchor_qpa' not in methods:
        raise ValueError('anchor_qpa must be included for same-session BD-rate and ΔT_enc comparison')
    if len(set(methods)) != len(methods):
        raise ValueError(f'Duplicate methods specified: {methods}')
    return methods


def _make_synthetic_textured_yuv(path, frames=32):
    """Generate deterministic 480x320 YUV420p clip with affine/diagonal/high-contrast motion.

    Designed so all VVC coding tools (QPA, BIM, MCTF, DBF, SAO, ALF, DMVR/BDOF,
    Affine/Geo, MIP/ISP) have meaningful signal to trigger during smoke/preflight checks.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261220)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Rich textured background canvas (bigger than frame for panning/rotation)
    bg_h, bg_w = H + 96, W + 96
    by, bx = np.mgrid[0:bg_h, 0:bg_w].astype(np.float32)
    bg = (
        118.0
        + 36.0 * np.sin(bx / 11.0 + by / 17.0)
        + 24.0 * np.cos(bx / 5.3 - by / 7.9)
        + 18.0 * np.sin((bx * 0.7 + by * 0.3) / 3.1)
    )
    noise = rng.normal(0.0, 9.0, size=(bg_h, bg_w)).astype(np.float32)
    # High-contrast diagonal checkerboard & step edges for DBF/SAO/ALF/Geo/ISP
    grid_mask = (((bx.astype(np.int32) // 16) + (by.astype(np.int32) // 16)) % 2).astype(np.float32)
    bg = bg + noise + 22.0 * (grid_mask - 0.5)

    # UV base coordinates
    ch, cw = H // 2, W // 2
    cy, cx = np.mgrid[0:ch, 0:cw].astype(np.float32)

    with path.open('wb') as f:
        for t in range(frames):
            ox = int(48 + 20.0 * np.sin(t * 0.19) + t * 0.7) % 96
            oy = int(48 + 14.0 * np.cos(t * 0.15)) % 96
            y_img = bg[oy:oy + H, ox:ox + W].copy()

            # Moving rotating + scaling high-contrast polygon/rectangle (triggers Affine/Geo/DMVR/BDOF)
            cx0 = 150.0 + 5.2 * t
            cy0 = 140.0 + 28.0 * np.sin(t * 0.21)
            ang = 0.08 * t
            scale = 1.0 + 0.015 * t
            dx = (xx - cx0) / scale
            dy = (yy - cy0) / scale
            rx = dx * np.cos(ang) + dy * np.sin(ang)
            ry = -dx * np.sin(ang) + dy * np.cos(ang)
            rot_box = (np.abs(rx) < 52.0) & (np.abs(ry) < 28.0)
            y_img[rot_box] = np.clip(210.0 - 1.6 * np.abs(rx[rot_box]) + 35.0 * np.sin(ry[rot_box] / 2.2), 16.0, 235.0)

            # Second fast diagonal wedge + vertical sharp bar (triggers Geo/ISP/MIP/MCTF)
            wx = 340.0 - 4.4 * t
            wy = 210.0 - 2.1 * t
            wedge = ((xx - wx) + 0.85 * (yy - wy) > -42.0) & ((xx - wx) + 0.85 * (yy - wy) < 42.0) & (np.abs(yy - wy) < 46.0)
            y_img[wedge] = np.where((((xx[wedge] + yy[wedge]) // 6).astype(np.int32) % 2) == 0, 28.0, 224.0)

            # Moving sharp high-contrast block edge + subtle temporal grain (triggers DBF/SAO/ALF/BIM)
            bx0 = int((40 + 7 * t) % (W - 80))
            by0 = int(20 + 6 * np.sin(t * 0.3))
            y_img[by0:by0 + 64, bx0:bx0 + 64] = np.where(
                ((xx[by0:by0 + 64, bx0:bx0 + 64] - bx0) * 1.1 + (yy[by0:by0 + 64, bx0:bx0 + 64] - by0) * 0.7) > 58.0,
                228.0,
                24.0,
            )

            # Mild frame-dependent temporal noise so MCTF acts clearly
            tnoise = rng.normal(0.0, 4.0, size=(H, W)).astype(np.float32)
            y_u8 = np.clip(np.rint(y_img + tnoise), 16, 235).astype(np.uint8)

            u_img = 128.0 + 30.0 * np.sin((cx + t * 2.0) / 18.0)
            v_img = 128.0 + 30.0 * np.cos((cy - t * 1.5) / 14.0)
            u_img[rot_box[::2, ::2]] = 90.0
            v_img[rot_box[::2, ::2]] = 185.0
            u_u8 = np.clip(np.rint(u_img), 16, 240).astype(np.uint8)
            v_u8 = np.clip(np.rint(v_img), 16, 240).astype(np.uint8)

            f.write(y_u8.tobytes())
            f.write(u_u8.tobytes())
            f.write(v_u8.tobytes())
    return path


def _sanitize_pred_boxes(boxes):
    """Drop degenerate zero-area boxes (x2<=x1 or y2<=y1) occasionally emitted by YOLOv5n at conf=0.001 after border clipping."""
    clean = []
    for b in boxes:
        x1, y1, x2, y2, sc = map(float, b)
        if np.isfinite([x1, y1, x2, y2, sc]).all() and x2 > x1 and y2 > y1 and 0.0 <= sc <= 1.0:
            clean.append([x1, y1, x2, y2, sc])
    return clean


def _eval_cli_component_clip(method, spec, encoder, decoder, source, work_dir, profile, rate, gt_frames, ap_frames, detector, raw):
    work_dir.mkdir(parents=True, exist_ok=True)
    stream_path = work_dir / 'stream.266'
    dec_path = work_dir / 'decoded.yuv'
    enc_cmd = build_component_command(encoder, source, stream_path, profile, rate, spec)
    env = _clean_env()

    t0 = time.perf_counter()
    subprocess.run(enc_cmd, env=env, check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    t_enc_s = time.perf_counter() - t0

    if not stream_path.is_file() or stream_path.stat().st_size <= 0:
        raise RuntimeError(f'{method} produced empty stream for {source}@{rate}k')
    bits = int(stream_path.stat().st_size) * 8
    bitstream_sha256 = digest(stream_path)

    subprocess.run(
        [str(decoder), '-b', str(stream_path), '-o', str(dec_path), '--threads', '2'],
        env=env, check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    expected_bytes = profile.frames * FB * 2
    if not dec_path.is_file() or dec_path.stat().st_size != expected_bytes:
        raise RuntimeError(f'{method} decode length mismatch for {source}@{rate}k')

    ap_predictions = []
    mse10_list = []
    det_s = 0.0
    frame_bytes = FB * 2
    with dec_path.open('rb') as f:
        for poc in range(profile.frames):
            buf = f.read(frame_bytes)
            if len(buf) != frame_bytes:
                raise RuntimeError(f'Unexpected EOF in decoded YUV for {method}')
            recon = np.frombuffer(buf, dtype='<u2')
            ref = raw[poc, :W * H].astype(np.float64) * 4.0
            mse10_list.append(float(np.mean((recon[:W * H].astype(np.float64) - ref) ** 2)))
            if poc in ap_frames:
                td = time.perf_counter()
                yuv8 = np.minimum(255, (recon.astype(np.uint32) + 2) >> 2).astype(np.uint8)
                boxes = _sanitize_pred_boxes(validation_ap_prediction(detector, yuv8))
                det_s += time.perf_counter() - td
                ap_predictions.append({'image_id': int(ap_frames[poc]['image_id']), 'boxes': boxes})
    dec_path.unlink(missing_ok=True)

    ap_predictions.sort(key=lambda f: f['image_id'])
    clip_ap = coco_ap(gt_frames, ap_predictions)
    clip_pr = micro_pr_at_conf(gt_frames, ap_predictions, conf_thres=0.25, iou_thres=0.50)
    duration = profile.frames / float(profile.fps)
    actual_kbps = bits / duration / 1000.0
    psnr_y_10bit = float(10.0 * np.log10(1023.0 ** 2 / max(float(np.mean(mse10_list)), 1e-30)))
    native_enc_ms = t_enc_s * 1000.0
    return {
        'schema': COMPONENT_SCHEMA,
        'method': method,
        'group': spec['group'],
        'mode': spec['mode'],
        'video': '',
        'rate': int(rate),
        'frames': profile.frames,
        'duration_seconds': duration,
        'budget_bits': float(rate * 1000.0 * duration),
        'bits': bits,
        'actual_kbps': float(actual_kbps),
        'bitstream_sha256': bitstream_sha256,
        'decoder_native_parity': True,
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
    }


def _gop_predict_importance(imp_model, raw, gop_start, gop_end):
    """Batch-predict ImportanceNetV2QG64 maps for [gop_start, gop_end) once per GOP."""
    pocs = list(range(gop_start, gop_end))
    frames = [raw[p] for p in pocs]
    prevs = [raw[p - 1, :W * H] if p > 0 else None for p in pocs]
    if isinstance(imp_model, ImportanceNetV2QG64):
        acts = [luma_local_activity_qg64(raw[p, :W * H]) for p in pocs]
        preds = imp_model.predict_yuv_batch(frames, prevs, acts)
    else:
        raise TypeError(f'bg_mtt_prune requires ImportanceNetV2QG64, got {type(imp_model).__name__}')
    return {p: preds[i] for i, p in enumerate(pocs)}


def _eval_native_part_clip(method, spec, encoder, decoder, source, work_dir, profile, rate, gt_frames, ap_frames, detector, imp_model, raw):
    """Evaluate standalone QTMT partition pruning (dQP=0, p_bg=2, p_roi=0) via NativeProcess."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.parent.mkdir(parents=True, exist_ok=True)
    p_bg = int(spec['p_bg'])
    p_roi = int(spec['p_roi'])
    zero_deltas = np.zeros(QG_N, np.int64)
    timing = {'state': 0.0, 'decision': 0.0, 'encode_handshake': 0.0, 'detector_ap': 0.0}
    ap_predictions = []
    mse10_list = []
    imp_cache = {}
    proc = None
    try:
        proc = NativeProcess(encoder, source, work_dir, profile, rate, feedback=False, action_grid=QG_SIZE)
        for _ in range(profile.frames):
            obs = proc.observation()
            poc = int(obs['poc'])

            t0 = time.perf_counter()
            if poc not in imp_cache:
                g0 = (poc // profile.gop) * profile.gop
                g1 = min(profile.frames, g0 + profile.gop)
                imp_cache.update(_gop_predict_importance(imp_model, raw, g0, g1))
            p_imp = imp_cache.pop(poc)
            timing['state'] += time.perf_counter() - t0

            t1 = time.perf_counter()
            part_modes = qg64_partition_modes(p_imp, p_bg=p_bg, p_roi=p_roi, gamma=1.0)
            timing['decision'] += time.perf_counter() - t1

            t2 = time.perf_counter()
            _, recon = proc.step(zero_deltas, part_modes=part_modes)
            timing['encode_handshake'] += time.perf_counter() - t2

            ref = raw[poc, :W * H].astype(np.float64) * 4.0
            mse10_list.append(float(np.mean((recon[:W * H].astype(np.float64) - ref) ** 2)))
            if poc in ap_frames:
                td = time.perf_counter()
                yuv8 = np.minimum(255, (recon.astype(np.uint32) + 2) >> 2).astype(np.uint8)
                boxes = _sanitize_pred_boxes(validation_ap_prediction(detector, yuv8))
                timing['detector_ap'] += time.perf_counter() - td
                ap_predictions.append({'image_id': int(ap_frames[poc]['image_id']), 'boxes': boxes})

        enc_res = proc.finish()
        parity_ok = verify_decode(work_dir, decoder, profile.frames)
        if not parity_ok:
            raise RuntimeError(f'Independent decode parity failed on {method}/{source}@{rate}k')

        ap_predictions.sort(key=lambda f: f['image_id'])
        clip_ap = coco_ap(gt_frames, ap_predictions)
        clip_pr = micro_pr_at_conf(gt_frames, ap_predictions, conf_thres=0.25, iou_thres=0.50)
        duration = profile.frames / float(profile.fps)
        bits = int(enc_res['bits'])
        actual_kbps = bits / duration / 1000.0
        psnr_y_10bit = float(10.0 * np.log10(1023.0 ** 2 / max(float(np.mean(mse10_list)), 1e-30)))
        return {
            'schema': COMPONENT_SCHEMA,
            'method': method,
            'group': spec['group'],
            'mode': spec['mode'],
            'video': '',
            'rate': int(rate),
            'frames': profile.frames,
            'duration_seconds': duration,
            'budget_bits': float(rate * 1000.0 * duration),
            'bits': bits,
            'actual_kbps': float(actual_kbps),
            'bitstream_sha256': enc_res['bitstream_sha256'],
            'decoder_native_parity': bool(parity_ok),
            'psnr_y_10bit': psnr_y_10bit,
            'native_encode_ms_total': float(enc_res.get('native_encode_ms_total', 0.0)),
            'native_encode_ms_per_frame': float(enc_res.get('native_encode_ms_per_frame', 0.0)),
            'clip_ap': clip_ap,
            'clip_pr_025': clip_pr,
            'predictions': ap_predictions,
            'timing_ms_per_frame': {k: v * 1000.0 / profile.frames for k, v in timing.items()},
        }
    finally:
        if proc is not None:
            proc.close()


def _eval_worker_batch(batch_spec):
    torch.set_num_threads(1)
    method = batch_spec['method']
    spec = COMPONENT_SPECS[method]
    profile = Profile(**batch_spec['profile'])
    device = batch_spec['device']
    tasks = batch_spec['tasks']

    results = []
    pending = []
    for item in tasks:
        out_file = Path(item['out_file'])
        if out_file.is_file():
            existing = json.loads(out_file.read_text(encoding='utf8'))
            if (existing.get('schema') == COMPONENT_SCHEMA
                    and existing.get('method') == method
                    and existing.get('video') == item['video']
                    and existing.get('rate') == int(item['rate'])
                    and existing.get('decoder_native_parity') is True):
                results.append(existing)
                continue
        pending.append(item)
    if not pending:
        return results

    imp_model = None
    if spec['mode'] == 'native_part':
        imp_dev = device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu'
        imp_model, _ = load_importance(
            batch_spec['importance_checkpoint'],
            expected_sha256=batch_spec['importance_sha256'],
            device=imp_dev,
        )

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
            source = Path(item['yuv_path'])
            gt_frames = item['gt']['frames']
            ap_frames = {int(f['poc']): f for f in gt_frames}
            raw = np.memmap(source, dtype=np.uint8, mode='r', shape=(profile.frames, FB))
            try:
                if spec['mode'] == 'cli':
                    payload = _eval_cli_component_clip(
                        method, spec, batch_spec['encoder'], batch_spec['decoder'],
                        source, work_dir, profile, rate, gt_frames, ap_frames, detector, raw,
                    )
                elif spec['mode'] == 'native_part':
                    payload = _eval_native_part_clip(
                        method, spec, batch_spec['encoder'], batch_spec['decoder'],
                        source, work_dir, profile, rate, gt_frames, ap_frames, detector, imp_model, raw,
                    )
                else:
                    raise ValueError(f'Unsupported component mode: {spec["mode"]}')
                payload['video'] = video
                atomic_json(out_file, payload)
                results.append(payload)
                if idx_i % 5 == 0 or idx_i == len(pending):
                    mins = (time.perf_counter() - t_shard) / 60.0
                    ap95_v = payload['clip_ap'].get('ap50_95')
                    ap95_s = f'{ap95_v:.4f}' if ap95_v is not None else 'None'
                    print(
                        f'COMP_PROGRESS [{device}] method={method} {idx_i}/{len(pending)} '
                        f'({mins:.1f} min) last={video}@{rate}k kbps={payload["actual_kbps"]:.1f} ap95={ap95_s}',
                        flush=True,
                    )
            finally:
                raw._mmap.close()
                if work_dir.exists():
                    shutil.rmtree(work_dir, ignore_errors=True)
        return results
    finally:
        if hasattr(detector, 'close'):
            detector.close()


def run_preflight_gate(encoder, decoder, methods, out_dir, sample_yuv=None, rate=120, importance_checkpoint=None, importance_sha256=None):
    """Encode 32 frames at 120 kbps for every selected config, decode-verify, and check distinct SHAs."""
    out_dir = Path(out_dir)
    pf_dir = out_dir / 'preflight_work'
    if pf_dir.exists():
        shutil.rmtree(pf_dir)
    pf_dir.mkdir(parents=True, exist_ok=True)
    pf_profile = Profile(frames=32).validate()
    env = _clean_env()

    if sample_yuv is None or not Path(sample_yuv).is_file():
        clip_path = pf_dir / 'synthetic_32.yuv'
        _make_synthetic_textured_yuv(clip_path, frames=32)
        clip_source = 'synthetic_textured_32'
    else:
        src = Path(sample_yuv)
        clip_path = pf_dir / 'real_sample_32.yuv'
        with src.open('rb') as fin, clip_path.open('wb') as fout:
            data = fin.read(32 * FB)
            if len(data) != 32 * FB:
                raise ValueError('Sample YUV shorter than 32 frames for preflight')
            fout.write(data)
        clip_source = str(src)

    expected_dec_bytes = 32 * FB * 2
    entries = {}
    anchor_sha = None
    try:
        ordered = ['anchor_qpa'] + [m for m in methods if m != 'anchor_qpa']
        raw = np.memmap(clip_path, dtype=np.uint8, mode='r', shape=(32, FB))
        try:
            for m in ordered:
                spec = COMPONENT_SPECS[m]
                mdir = pf_dir / m
                if spec['mode'] == 'cli':
                    mdir.mkdir(parents=True, exist_ok=True)
                    stream_path = mdir / 'stream.266'
                    dec_path = mdir / 'decoded.yuv'
                    cmd = build_component_command(encoder, clip_path, stream_path, pf_profile, rate, spec)
                    t0 = time.perf_counter()
                    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
                    enc_ms = (time.perf_counter() - t0) * 1000.0
                    if res.returncode != 0:
                        raise RuntimeError(f'Preflight encode failed for {m}: {res.stderr[-1000:]}')
                    bsha = digest(stream_path)
                    bits = int(stream_path.stat().st_size) * 8
                    dres = subprocess.run(
                        [str(decoder), '-b', str(stream_path), '-o', str(dec_path), '--threads', '2'],
                        env=env, capture_output=True, text=True, timeout=180,
                    )
                    if dres.returncode != 0:
                        raise RuntimeError(f'Preflight decode failed for {m}: {dres.stderr[-1000:]}')
                    if dec_path.stat().st_size != expected_dec_bytes:
                        raise RuntimeError(f'Preflight decode size mismatch for {m}')
                    dec_ok = True
                    dec_path.unlink(missing_ok=True)
                elif spec['mode'] == 'native_part':
                    if not importance_checkpoint:
                        raise ValueError('Preflight for bg_mtt_prune requires --importance-checkpoint')
                    imp_model, _ = load_importance(importance_checkpoint, expected_sha256=importance_sha256, device='cpu')
                    imp_cache = _gop_predict_importance(imp_model, raw, 0, 32)
                    zero_deltas = np.zeros(QG_N, np.int64)
                    proc = NativeProcess(encoder, clip_path, mdir, pf_profile, rate, feedback=False, action_grid=QG_SIZE)
                    t0 = time.perf_counter()
                    try:
                        for _ in range(32):
                            obs = proc.observation()
                            pm = qg64_partition_modes(imp_cache[int(obs['poc'])], p_bg=spec['p_bg'], p_roi=spec['p_roi'], gamma=1.0)
                            proc.step(zero_deltas, part_modes=pm)
                        enc_res = proc.finish()
                    finally:
                        proc.close()
                    enc_ms = (time.perf_counter() - t0) * 1000.0
                    bsha = enc_res['bitstream_sha256']
                    bits = int(enc_res['bits'])
                    dec_ok = bool(verify_decode(mdir, decoder, 32))
                else:
                    raise ValueError(f'Unknown component mode: {spec["mode"]}')

                if m == 'anchor_qpa':
                    anchor_sha = bsha
                    distinct = True
                else:
                    distinct = bool(bsha != anchor_sha)
                    if not distinct:
                        raise RuntimeError(
                            f'Preflight FAILED: config {m} produced identical bitstream SHA-256 to anchor_qpa ({bsha[:12]})'
                        )
                entries[m] = {
                    'group': spec['group'],
                    'mode': spec['mode'],
                    'bits': bits,
                    'bitstream_sha256': bsha,
                    'encode_ms_total': float(enc_ms),
                    'decoder_verified': dec_ok,
                    'distinct_from_anchor': distinct,
                }
                print(f'PREFLIGHT_OK {m:20s} bits={bits:8d} sha={bsha[:12]} distinct={distinct}', flush=True)
        finally:
            raw._mmap.close()
        extra_report = {}
        if any(COMPONENT_SPECS[m]['mode'] == 'native_part' for m in methods):
            nat_dir = pf_dir / 'anchor_qpa_native'
            zero_deltas = np.zeros(QG_N, np.int64)
            proc = NativeProcess(encoder, clip_path, nat_dir, pf_profile, rate, feedback=False, action_grid=QG_SIZE)
            try:
                for _ in range(32):
                    proc.observation()
                    proc.step(zero_deltas)
                nat_res = proc.finish()
            finally:
                proc.close()
            nat_sha = nat_res['bitstream_sha256']
            if nat_sha != anchor_sha:
                raise RuntimeError(
                    f'Preflight FAILED: native anchor_qpa SHA ({nat_sha[:12]}) != CLI anchor_qpa SHA ({anchor_sha[:12]})'
                )
            nat_dec_ok = bool(verify_decode(nat_dir, decoder, 32))
            nat_cpp_ms = float(nat_res['native_encode_ms_total'])
            cli_enc_ms = float(entries['anchor_qpa']['encode_ms_total'])
            overhead_pct = (nat_cpp_ms / cli_enc_ms - 1.0) * 100.0 if cli_enc_ms > 0 else 0.0
            extra_report = {
                'native_anchor_parity': nat_dec_ok,
                'native_anchor_cpp_ms_total': nat_cpp_ms,
                'native_vs_cli_overhead_pct': float(overhead_pct),
            }
            print(
                f'PREFLIGHT_OK native_anchor_parity={nat_dec_ok} sha={nat_sha[:12]} '
                f'native_vs_cli_overhead={overhead_pct:+.2f}%',
                flush=True,
            )
    finally:
        shutil.rmtree(pf_dir, ignore_errors=True)

    report = {
        'schema': PREFLIGHT_SCHEMA,
        'status': 'PASS',
        'clip_source': clip_source,
        'frames': 32,
        'rate_kbps': int(rate),
        'methods': entries,
        **extra_report,
    }
    atomic_json(out_dir / 'VVC_COMPONENTS_PREFLIGHT.json', report)
    return report


def summarize_components(all_results, test_gt, methods, rate_tolerance=0.02):
    """Compute pooled COCO AP, Precision/Recall/F1, BD-Rate, PSNR, and same-session ΔT_enc%."""
    rc_strict = RewardConfig('task-budget-v2', rate_tolerance=rate_tolerance)
    anchor_by_pair = {(r['video'], r['rate']): r for r in all_results.get('anchor_qpa', [])}
    videos = sorted(test_gt.keys())

    method_summaries = {}
    for m in methods:
        rows = all_results.get(m, [])
        if len(rows) != len(videos) * len(RATES):
            continue
        spec = COMPONENT_SPECS[m]
        rd_curves = []
        cap_passes = 0
        cap_total = 0
        psnr_deltas = []
        time_deltas = []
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
                'target_kbps': int(rate),
                'videos': len(cur),
                'duration_seconds': float(dur),
                'actual_kbps': float(actual_kbps),
                'ap50': float(ap['ap50']),
                'ap50_95': float(ap['ap50_95']),
                'precision_025': float(pr['precision']),
                'recall_025': float(pr['recall']),
                'f1_025': float(pr['f1']),
                'tp': int(pr['tp']),
                'fp': int(pr['fp']),
                'fn': int(pr['fn']),
                'psnr_y_10bit': mean_psnr,
                'native_encode_ms_per_frame': mean_enc_ms,
            })
            for r in cur:
                q = anchor_by_pair.get((r['video'], rate))
                if q is not None:
                    cap = strict_bitrate_cap(r['budget_bits'], q['bits'], rc_strict)
                    ok = bool(r['bits'] <= cap)
                    cap_passes += int(ok)
                    cap_total += 1
                    psnr_deltas.append(r['psnr_y_10bit'] - q['psnr_y_10bit'])
                    if (r.get('native_encode_ms_total') or 0) > 0 and (q.get('native_encode_ms_total') or 0) > 0:
                        time_deltas.append((r['native_encode_ms_total'] / q['native_encode_ms_total'] - 1.0) * 100.0)

        method_summaries[m] = {
            'label': spec['label'],
            'group': spec['group'],
            'mode': spec['mode'],
            'timing_mode': 'same_session_native_cpp' if spec['mode'] == 'native_part' else 'same_session_cli_wall',
            'complete': True,
            'pairs': len(rows),
            'rd_curves': rd_curves,
            'strict_cap_passed': int(cap_passes),
            'strict_cap_total': int(cap_total),
            'mean_delta_psnr_db_vs_anchor': float(np.mean(psnr_deltas)) if psnr_deltas else 0.0,
            'mean_native_encode_ms_per_frame': float(np.mean([r.get('native_encode_ms_per_frame', 0.0) for r in rows])),
            'mean_delta_encode_time_pct_vs_anchor': float(np.mean(time_deltas)) if time_deltas else 0.0,
            'mean_timing_ms_per_frame': {
                k: float(np.mean([r['timing_ms_per_frame'][k] for r in rows]))
                for k in ('state', 'decision', 'encode_handshake', 'detector_ap')
            },
        }

    comparisons = {}
    if 'anchor_qpa' in method_summaries:
        a_curve = method_summaries['anchor_qpa']['rd_curves']
        for m in methods:
            if m == 'anchor_qpa' or m not in method_summaries:
                continue
            ms = method_summaries[m]
            m_curve = ms['rd_curves']
            comparisons[f'{m}_vs_anchor'] = {
                'group': ms['group'],
                'timing_mode': ms['timing_mode'],
                'bd_ap50_95': bd_metrics(
                    [(p['actual_kbps'], p['ap50_95']) for p in a_curve],
                    [(p['actual_kbps'], p['ap50_95']) for p in m_curve],
                ),
                'bd_ap50': bd_metrics(
                    [(p['actual_kbps'], p['ap50']) for p in a_curve],
                    [(p['actual_kbps'], p['ap50']) for p in m_curve],
                ),
                'bd_f1_025': bd_metrics(
                    [(p['actual_kbps'], p['f1_025']) for p in a_curve],
                    [(p['actual_kbps'], p['f1_025']) for p in m_curve],
                ),
                'mean_delta_ap50_pp': float(np.mean([(mp['ap50'] - ap['ap50']) * 100.0 for mp, ap in zip(m_curve, a_curve)])),
                'mean_delta_ap50_95_pp': float(np.mean([(mp['ap50_95'] - ap['ap50_95']) * 100.0 for mp, ap in zip(m_curve, a_curve)])),
                'mean_delta_precision_pp': float(np.mean([(mp['precision_025'] - ap['precision_025']) * 100.0 for mp, ap in zip(m_curve, a_curve)])),
                'mean_delta_recall_pp': float(np.mean([(mp['recall_025'] - ap['recall_025']) * 100.0 for mp, ap in zip(m_curve, a_curve)])),
                'mean_delta_f1_pp': float(np.mean([(mp['f1_025'] - ap['f1_025']) * 100.0 for mp, ap in zip(m_curve, a_curve)])),
                'mean_delta_psnr_db': ms['mean_delta_psnr_db_vs_anchor'],
                'mean_delta_encode_time_pct_vs_anchor': ms['mean_delta_encode_time_pct_vs_anchor'],
                'strict_cap_passed': ms['strict_cap_passed'],
                'strict_cap_total': ms['strict_cap_total'],
            }
    return method_summaries, comparisons


def merge_component_reports(report_paths, out_path, rd_tol=1e-4):
    """Merge multiple batch reports while preserving each method's same-session ΔT_enc%."""
    reports = [json.loads(Path(p).read_text(encoding='utf8')) for p in report_paths]
    if not reports:
        raise ValueError('No reports supplied to merge')
    ref_anchor = reports[0]['methods']['anchor_qpa']['rd_curves']
    for idx, rep in enumerate(reports[1:], 1):
        cur_anchor = rep['methods']['anchor_qpa']['rd_curves']
        if len(cur_anchor) != len(ref_anchor):
            raise ValueError(f'Report {idx} anchor RD curve length mismatch')
        for r0, r1 in zip(ref_anchor, cur_anchor):
            for key in ('target_kbps', 'actual_kbps', 'ap50', 'ap50_95', 'precision_025', 'recall_025', 'f1_025', 'psnr_y_10bit'):
                if abs(float(r0[key]) - float(r1[key])) > rd_tol:
                    raise ValueError(
                        f'Anchor RD mismatch in report {idx} at {r0["target_kbps"]}k field={key}: {r0[key]} vs {r1[key]}'
                    )

    merged_methods = {'anchor_qpa': reports[0]['methods']['anchor_qpa']}
    merged_comps = {}
    for rep in reports:
        batch_tag = rep.get('batch', 'unknown')
        for m, ms in rep['methods'].items():
            if m == 'anchor_qpa':
                continue
            ms_copy = dict(ms)
            ms_copy['source_batch'] = batch_tag
            merged_methods[m] = ms_copy
        for ck, cv in rep['comparisons'].items():
            cv_copy = dict(cv)
            cv_copy['source_batch'] = batch_tag
            merged_comps[ck] = cv_copy

    ordered_methods = {k: merged_methods[k] for k in COMPONENT_SPECS if k in merged_methods}
    ordered_comps = {f'{k}_vs_anchor': merged_comps[f'{k}_vs_anchor'] for k in COMPONENT_SPECS if f'{k}_vs_anchor' in merged_comps}
    merged = {
        'schema': MERGED_SCHEMA,
        'status': 'COMPLETE' if len(ordered_methods) == len(COMPONENT_SPECS) else 'PARTIAL',
        'source_reports': [str(p) for p in report_paths],
        'split': reports[0].get('split', 'test'),
        'videos': reports[0].get('videos'),
        'rates': reports[0].get('rates', list(RATES)),
        'frames': reports[0].get('frames'),
        'detector': reports[0].get('detector', DETECTOR_ID),
        'anchor_rd_verified_tol': rd_tol,
        'methods': ordered_methods,
        'comparisons': ordered_comps,
    }
    if out_path is not None:
        atomic_json(out_path, merged)
    return merged


def format_bd_rate(val):
    return f'{val:+.2f}%' if val is not None else 'N/A'


def run_component_study(args):
    if args.merge_reports:
        paths = [p.strip() for p in args.merge_reports.split(',') if p.strip()]
        out_file = Path(args.output) / 'VVC_COMPONENTS_MERGED_REPORT.json'
        merged = merge_component_reports(paths, out_file)
        print(f'MERGED_COMPONENT_REPORT_OK: {out_file} ({len(merged["methods"])} configs)', flush=True)
        return

    if not args.toolchain:
        raise ValueError('--toolchain is required unless using --merge-reports')
    toolchain = json.loads(Path(args.toolchain).read_text(encoding='utf8'))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    methods = _resolve_methods(args.batch, args.methods)
    profile = Profile(frames=args.frames).validate()

    imp_sha = None
    needs_imp = any(COMPONENT_SPECS[m]['mode'] == 'native_part' for m in methods)
    if needs_imp:
        if not args.importance_checkpoint:
            raise ValueError('--importance-checkpoint is required when bg_mtt_prune is included')
        imp_sha = digest(args.importance_checkpoint)
        load_importance(args.importance_checkpoint, expected_sha256=imp_sha, device='cpu')
        print(f'IMPORTANCE_VERIFIED: sha={imp_sha[:12]}', flush=True)

    if args.preflight_only:
        run_preflight_gate(
            toolchain['encoder'], toolchain['decoder'], methods, out,
            sample_yuv=None, rate=120,
            importance_checkpoint=args.importance_checkpoint, importance_sha256=imp_sha,
        )
        return

    if importlib.metadata.version('pycocotools') != '2.0.11':
        raise ValueError('COCO AP engine must be pycocotools==2.0.11')

    catalog = VideoCatalog(args.input, mode='mini', seed=20261111)
    catalog.check_available(('test',))
    test_videos = list(catalog.selected['test'])
    full_gt = load_test30_ground_truth(args.input, frames=profile.frames)
    if set(full_gt) != set(test_videos):
        raise ValueError('Test30 GT video coverage mismatch')
    if args.max_videos is not None:
        if args.max_videos < 1 or args.max_videos > len(test_videos):
            raise ValueError(f'--max-videos must be in [1, {len(test_videos)}]')
        test_videos = test_videos[:args.max_videos]
    test_gt = {v: full_gt[v] for v in test_videos}

    yuv_dir = out / 'yuv_cache'
    yuv_dir.mkdir(exist_ok=True)
    yuv_paths = {}
    t_prep = time.perf_counter()
    for vid in test_videos:
        yp = yuv_dir / f'{vid}_{profile.frames}.yuv'
        if not yp.is_file() or yp.stat().st_size != profile.frames * FB:
            if catalog.prepare(vid, yp, profile.frames) != profile.frames:
                raise ValueError('Prepared Test30 YUV shorter than required: ' + vid)
        yuv_paths[vid] = str(yp)
    print(f'COMPONENTS_YUV_READY: {len(yuv_paths)} videos in {time.perf_counter() - t_prep:.1f}s', flush=True)

    if not args.skip_preflight:
        run_preflight_gate(
            toolchain['encoder'], toolchain['decoder'], methods, out,
            sample_yuv=None, rate=120,
            importance_checkpoint=args.importance_checkpoint, importance_sha256=imp_sha,
        )

    workers = int(args.workers)
    if workers < 1 or (workers > 1 and (not torch.cuda.is_available() or torch.cuda.device_count() < workers)):
        workers = 1
    devices = [f'cuda:{i}' for i in range(workers)] if torch.cuda.is_available() else ['cpu']
    print(f'COMPONENTS_WORKERS: {len(devices)} ({devices}) | batch={args.batch} | methods={methods}', flush=True)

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
            'importance_checkpoint': str(args.importance_checkpoint) if args.importance_checkpoint else None,
            'importance_sha256': imp_sha,
            'tasks': shards[di],
        } for di in range(len(devices)) if shards[di]]
        if len(batch_specs) == 1:
            m_rows = _eval_worker_batch(batch_specs[0])
        else:
            with ctx.Pool(len(batch_specs)) as pool:
                parts = pool.map(_eval_worker_batch, batch_specs)
            m_rows = sum(parts, [])
        all_results[m] = m_rows
        print(f'COMPONENT_ENCODED {m}: {len(m_rows)}/{len(pairs)} pairs in {(time.perf_counter() - t_m) / 60.0:.1f} min', flush=True)

        msum, comps = summarize_components(all_results, test_gt, [x for x in methods if x in all_results], rate_tolerance=args.rate_tolerance)
        partial = {
            'schema': COMPONENT_SCHEMA,
            'status': 'PARTIAL' if len(all_results) < len(methods) else 'COMPLETE',
            'batch': args.batch if not args.methods else 'custom',
            'split': 'test',
            'videos': len(test_videos),
            'video_ids': test_videos,
            'rates': list(RATES),
            'frames': profile.frames,
            'detector': DETECTOR_ID,
            'importance_sha256': imp_sha,
            'elapsed_minutes': (time.perf_counter() - t_start) / 60.0,
            'methods': msum,
            'comparisons': comps,
        }
        atomic_json(out / 'VVC_COMPONENTS_REPORT.json', partial)
        if m != 'anchor_qpa' and f'{m}_vs_anchor' in comps:
            c = comps[f'{m}_vs_anchor']
            b50_s = format_bd_rate(c['bd_ap50'].get('bd_rate_percent'))
            b95_s = format_bd_rate(c['bd_ap50_95'].get('bd_rate_percent'))
            print(
                f'COMPONENT_DONE {m:20s} | BD-R50={b50_s} BD-R95={b95_s} '
                f'| dPrec={c["mean_delta_precision_pp"]:+.2f}pp dRec={c["mean_delta_recall_pp"]:+.2f}pp '
                f'| dT={c["mean_delta_encode_time_pct_vs_anchor"]:+.2f}% '
                f'| Cap={c["strict_cap_passed"]}/{c["strict_cap_total"]}',
                flush=True,
            )

    print('VVC_COMPONENTS_STUDY_COMPLETE:', out / 'VVC_COMPONENTS_REPORT.json', flush=True)


def main():
    ap = argparse.ArgumentParser(description='VVC Component-Wise Impact Study on BDD100K Test-30')
    ap.add_argument('--output', required=True)
    ap.add_argument('--toolchain', default=None)
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--tools', default='/kaggle/working/vvc_rl_tools')
    ap.add_argument('--batch', choices=tuple(BATCH_PRESETS.keys()), default='batch1')
    ap.add_argument('--methods', default=None)
    ap.add_argument('--importance-checkpoint', default=None)
    ap.add_argument('--frames', type=int, default=256)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--max-videos', type=int, default=None)
    ap.add_argument('--rate-tolerance', type=float, default=0.02)
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--skip-preflight', action='store_true')
    ap.add_argument('--merge-reports', default=None)
    run_component_study(ap.parse_args())


if __name__ == '__main__':
    main()

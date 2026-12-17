"""Read-only Zero-Shot Cross-Dataset evaluation on KITTI 2D Object Tracking.

Evaluates frozen BDD100K-trained checkpoints (NO retraining, NO fine-tuning) and
peer-reviewed VVC/VCM baselines on KITTI Tracking sequences converted via
aspect-preserving 16:9 center crop -> 480x320 BT.709 TV I420 (256 frames,
50-200 kbps) under the exact same VVenC medium 10-bit GOP32 + independent
vvdecapp + YOLOv5n-v7-FP32 + pycocotools==2.0.11 protocol.
"""
from dataclasses import asdict
from pathlib import Path
import argparse, hashlib, importlib.metadata, itertools, json, multiprocessing as mp, os, re, shutil, subprocess, sys, time
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_heldout_test30 import _eval_worker_batch, load_frozen_policy, summarize_test30
from vvcrl.config import FB, H, Profile, RATES, W, atomic_json, canonical, digest, is_d8
from vvcrl.data import DETECTOR_ID
from vvcrl.importance import load_importance

KITTI_SCHEMA = 'vvc-rl-kitti-zeroshot/1'
ALL_KITTI_METHODS = ('qpa', 'qpa_off', 'fischer_no_ilf', 'saliency_roi_qp', 'sac_cs', 'ppo_cs', 'wm_mpc_cs')
RL_KITTI_METHODS = {
    'sac_cs': ('sac_checkpoint', 'sac_importance'),
    'ppo_cs': ('ppo_checkpoint', 'ppo_importance'),
    'wm_mpc_cs': ('wm_checkpoint', 'wm_importance'),
}
IMG_EXTS = {'.png', '.jpg', '.jpeg'}
SEQ_DIR_RE = re.compile(r'^0\d{3}$')
LABEL_FILE_RE = re.compile(r'^(0\d{3})\.txt$')


def compute_center_crop_16_9(w_src, h_src):
    """Return even-aligned 16:9 aspect-preserving center crop (x0, y0, crop_w, crop_h)."""
    w_src = int(w_src)
    h_src = int(h_src)
    if w_src < 16 or h_src < 16:
        raise ValueError(f'Invalid source image dimensions: {w_src}x{h_src}')
    crop_h = h_src - (h_src % 2)
    crop_w = min(w_src, int(round(crop_h * 16.0 / 9.0)))
    crop_w -= crop_w % 2
    x0 = (w_src - crop_w) // 2
    y0 = (h_src - crop_h) // 2
    return int(x0), int(y0), int(crop_w), int(crop_h)


def _is_valid_kitti_label_file(path):
    try:
        for raw_line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            return (
                len(parts) >= 10
                and parts[0].lstrip('-').isdigit()
                and parts[1].lstrip('-').isdigit()
                and any(ch.isalpha() for ch in parts[2])
            )
        return False
    except OSError:
        return False


def _path_split_rank(p):
    parts = {pt.lower() for pt in Path(p).parts}
    if 'training' in parts or 'train' in parts:
        return 0
    if 'testing' in parts or 'test' in parts:
        return 2
    return 1


def _rank_image_dir(p):
    s = p.as_posix().lower()
    cam_rank = 0 if 'image_02' in s or 'image_2' in s else (2 if 'image_03' in s or 'image_3' in s else 1)
    return (_path_split_rank(p), cam_rank, len(s), s)


def _rank_label_file(p):
    s = p.as_posix().lower()
    lbl_rank = 0 if 'label_02' in s or 'label_2' in s else 1
    return (_path_split_rank(p), lbl_rank, len(s), s)


def discover_kitti_tracking(input_root, frames=256, label_root=None):
    """Discover KITTI Tracking sequences (>= frames images) paired with matching .txt labels."""
    root = Path(input_root)
    if not root.exists():
        raise FileNotFoundError('KITTI input root does not exist: ' + str(root))

    seq_dirs = {}
    label_files = {}
    for p in root.rglob('*'):
        if p.is_dir() and SEQ_DIR_RE.match(p.name):
            imgs = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
            if len(imgs) >= int(frames):
                seq_dirs.setdefault(p.name, []).append((p, imgs))
        elif p.is_file():
            m = LABEL_FILE_RE.match(p.name)
            if m and _is_valid_kitti_label_file(p):
                label_files.setdefault(m.group(1), []).append(p)

    if label_root is not None:
        lroot = Path(label_root)
        if lroot.exists():
            for p in lroot.rglob('*'):
                if p.is_file():
                    m = LABEL_FILE_RE.match(p.name)
                    if m and _is_valid_kitti_label_file(p):
                        label_files.setdefault(m.group(1), []).append(p)

    discovered = {}
    for seq_id in sorted(set(seq_dirs) & set(label_files)):
        non_test = [item for item in seq_dirs[seq_id] if _path_split_rank(item[0]) != 2]
        if not non_test:
            continue
        best_dir, best_imgs = min(non_test, key=lambda item: _rank_image_dir(item[0]))
        best_lbl = min(label_files[seq_id], key=_rank_label_file)
        discovered[seq_id] = {
            'img_dir': best_dir,
            'img_files': best_imgs[:int(frames)],
            'total_images': len(best_imgs),
            'label_path': best_lbl,
        }
    return discovered


def parse_kitti_sequence_gt(
    label_path,
    seq_idx,
    seq_id,
    w_src,
    h_src,
    frames=256,
    gt_stride=4,
    min_vis_frac=0.40,
    min_box_px=6.0,
):
    """Parse KITTI label_02/{seq}.txt into 480x320 COCO Car GT synced with the 16:9 center crop."""
    x0, y0, cw, ch = compute_center_crop_16_9(w_src, h_src)
    sx = W / float(cw)
    sy = H / float(ch)
    cx_max = float(x0 + cw)
    cy_max = float(y0 + ch)

    by_frame = {}
    for raw_line in Path(label_path).read_text(encoding='utf-8', errors='replace').splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        poc = int(parts[0])
        if poc < 0 or poc >= int(frames) or (poc % int(gt_stride)) != 0:
            continue
        obj_type = parts[2]
        if obj_type != 'Car':
            continue
        bx1, by1, bx2, by2 = map(float, parts[6:10])
        orig_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        if orig_area <= 0.0:
            continue
        ix1 = max(float(x0), min(cx_max, bx1))
        iy1 = max(float(y0), min(cy_max, by1))
        ix2 = max(float(x0), min(cx_max, bx2))
        iy2 = max(float(y0), min(cy_max, by2))
        vis_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if vis_area / orig_area < float(min_vis_frac):
            continue
        ox1 = float(np.clip((ix1 - x0) * sx, 0.0, float(W)))
        oy1 = float(np.clip((iy1 - y0) * sy, 0.0, float(H)))
        ox2 = float(np.clip((ix2 - x0) * sx, 0.0, float(W)))
        oy2 = float(np.clip((iy2 - y0) * sy, 0.0, float(H)))
        if (ox2 - ox1) < float(min_box_px) or (oy2 - oy1) < float(min_box_px):
            continue
        box = [ox1, oy1, ox2, oy2]
        cars = by_frame.setdefault(poc, [])
        if box not in cars:
            cars.append(box)

    rows = []
    total_cars = 0
    for poc in range(0, int(frames), int(gt_stride)):
        cars = by_frame.get(poc, [])
        total_cars += len(cars)
        rows.append({
            'image_id': 30000000 + int(seq_idx) * 100000 + poc + 1,
            'video_id': str(seq_id),
            'poc': poc,
            'boxes': cars,
        })

    return {
        'frames': rows,
        'total_car_boxes': int(total_cars),
        'src_size': [int(w_src), int(h_src)],
        'crop_rect': [x0, y0, cw, ch],
        'gt_sha256': hashlib.sha256(canonical(rows).encode('utf-8')).hexdigest(),
    }


def prepare_kitti_yuv(img_files, yuv_path, crop_rect, frames=256, fps=30, ffmpeg_bin='ffmpeg'):
    """Convert KITTI image sequence slice via 16:9 center crop -> 480x320 BT.709 TV I420."""
    out_p = Path(yuv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = int(frames) * FB
    if out_p.is_file() and out_p.stat().st_size == expected_bytes:
        return expected_bytes

    selected = list(img_files)[:int(frames)]
    if len(selected) != int(frames):
        raise ValueError(f'Need {frames} images to build {out_p}, got {len(selected)}')

    x0, y0, cw, ch = crop_rect
    list_file = out_p.with_suffix('.concat.txt')
    tmp_yuv = out_p.with_suffix('.tmp.yuv')
    try:
        lines = []
        for img in selected:
            safe = str(Path(img).resolve()).replace("'", r"'\''")
            lines.append(f"file '{safe}'")
        list_file.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        vf = (
            f'crop={cw}:{ch}:{x0}:{y0},'
            f'scale={W}:{H}:flags=bicubic:in_range=full:out_color_matrix=bt709:out_range=tv,'
            f'format=yuv420p'
        )
        cmd = [
            ffmpeg_bin, '-hide_banner', '-nostdin', '-v', 'error', '-y',
            '-r', str(fps), '-f', 'concat', '-safe', '0', '-i', str(list_file),
            '-frames:v', str(frames),
            '-vf', vf,
            '-f', 'rawvideo', '-pix_fmt', 'yuv420p', str(tmp_yuv),
        ]
        subprocess.run(cmd, check=True, timeout=180)
        if not tmp_yuv.is_file() or tmp_yuv.stat().st_size != expected_bytes:
            actual = tmp_yuv.stat().st_size if tmp_yuv.is_file() else 0
            raise RuntimeError(f'Prepared KITTI YUV size mismatch: {actual} != {expected_bytes}')
        tmp_yuv.replace(out_p)
        return expected_bytes
    finally:
        if list_file.exists():
            list_file.unlink()
        if tmp_yuv.exists():
            tmp_yuv.unlink()


def _verify_rl_pair(ckpt_path, imp_path, label):
    if not ckpt_path or not imp_path:
        raise ValueError(f'Both checkpoint and importance checkpoint are required for {label}')
    ckpt_sha = digest(ckpt_path)
    imp_sha = digest(imp_path)
    load_importance(imp_path, expected_sha256=imp_sha, device='cpu')
    _, sv, _, ident = load_frozen_policy(ckpt_path, expected_sha256=ckpt_sha)
    if not is_d8(sv):
        raise ValueError(f'{label} requires D8 state_version, got {sv}')
    bound_imp = ident.get('binding', {}).get('importance_sha256')
    if bound_imp and bound_imp != imp_sha:
        raise ValueError(f'{label} importance_sha256 mismatch: {imp_sha} != {bound_imp}')
    return {
        'checkpoint': str(Path(ckpt_path).resolve()),
        'checkpoint_sha256': ckpt_sha,
        'importance': str(Path(imp_path).resolve()),
        'importance_sha256': imp_sha,
        'state_version': sv,
        'iteration': ident.get('iteration'),
    }


def run_kitti_zeroshot(args):
    if importlib.metadata.version('pycocotools') != '2.0.11':
        raise ValueError('COCO AP engine must be pycocotools==2.0.11')
    ffmpeg_bin = shutil.which('ffmpeg')
    if not ffmpeg_bin:
        raise RuntimeError('ffmpeg is required in PATH to prepare KITTI YUV clips')

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    toolchain = json.loads(Path(args.toolchain).read_text(encoding='utf-8'))
    profile = Profile(frames=args.frames).validate()
    methods = tuple(m.strip() for m in args.methods.split(',') if m.strip())
    for m in methods:
        if m not in ALL_KITTI_METHODS:
            raise ValueError('Unknown KITTI zero-shot method: ' + str(m))
    if 'qpa' not in methods:
        raise ValueError('qpa anchor must be included in KITTI zero-shot evaluation')

    # Verify all required frozen checkpoints BEFORE encoding
    rl_specs = {}
    for m in methods:
        if m in RL_KITTI_METHODS:
            c_attr, i_attr = RL_KITTI_METHODS[m]
            rl_specs[m] = _verify_rl_pair(getattr(args, c_attr), getattr(args, i_attr), m)
            print(
                f"KITTI_RL_PIN_OK [{m}]: sv={rl_specs[m]['state_version']} "
                f"iter={rl_specs[m]['iteration']} ckpt={rl_specs[m]['checkpoint_sha256'][:12]} "
                f"imp={rl_specs[m]['importance_sha256'][:12]}",
                flush=True,
            )

    sal_imp_path = None
    sal_imp_sha = None
    if 'saliency_roi_qp' in methods:
        sal_imp_path = args.saliency_importance or args.wm_importance
        if not sal_imp_path:
            raise ValueError('--saliency-importance (or --wm-importance) is required for saliency_roi_qp')
        sal_imp_sha = digest(sal_imp_path)
        load_importance(sal_imp_path, expected_sha256=sal_imp_sha, device='cpu')
        print(f'KITTI_SALIENCY_IMP_OK: {sal_imp_sha[:12]}', flush=True)

    discovered = discover_kitti_tracking(args.input, frames=profile.frames, label_root=args.label_root)
    if not discovered:
        raise FileNotFoundError(f'No valid KITTI Tracking sequences (>= {profile.frames} frames) found under {args.input}')
    first_id = sorted(discovered.keys())[0]
    first_info = discovered[first_id]
    print(f'KITTI_SAMPLE_PAIR [{first_id}]: img={first_info["img_dir"]} | lbl={first_info["label_path"]}', flush=True)

    kitti_gt = {}
    yuv_dir = out / 'yuv_cache'
    yuv_paths = {}
    skipped = []
    t_prep = time.perf_counter()
    for seq_idx, (seq_id, info) in enumerate(sorted(discovered.items())):
        with Image.open(info['img_files'][0]) as im:
            w_src, h_src = im.size
        gt_entry = parse_kitti_sequence_gt(
            info['label_path'],
            seq_idx=seq_idx,
            seq_id=seq_id,
            w_src=w_src,
            h_src=h_src,
            frames=profile.frames,
            gt_stride=args.gt_stride,
        )
        if gt_entry['total_car_boxes'] < int(args.min_cars):
            skipped.append((seq_id, gt_entry['total_car_boxes']))
            continue
        yp = yuv_dir / f'kitti_{seq_id}_{profile.frames}.yuv'
        prepare_kitti_yuv(info['img_files'], yp, gt_entry['crop_rect'], frames=profile.frames, fps=profile.fps, ffmpeg_bin=ffmpeg_bin)
        kitti_gt[seq_id] = gt_entry
        yuv_paths[seq_id] = str(yp)

    if len(kitti_gt) < 3:
        raise RuntimeError(f'Too few valid KITTI sequences with cars ({len(kitti_gt)}); skipped={skipped}')

    seq_ids = sorted(kitti_gt.keys())
    total_boxes = sum(kitti_gt[s]['total_car_boxes'] for s in seq_ids)
    print(
        f'KITTI_ZEROSHOT_DATA_READY: {len(seq_ids)} sequences ({total_boxes} Car GT boxes, '
        f'skipped={skipped}) prepared in {time.perf_counter() - t_prep:.1f}s',
        flush=True,
    )

    workers = int(args.workers)
    if workers < 1 or (workers > 1 and (not torch.cuda.is_available() or torch.cuda.device_count() < workers)):
        workers = 1
    devices = [f'cuda:{i}' for i in range(workers)] if torch.cuda.is_available() else ['cpu']
    print(f'KITTI_WORKERS: {len(devices)} ({devices}) | methods={methods}', flush=True)

    pairs = list(itertools.product(seq_ids, RATES))
    all_results = {}
    ctx = mp.get_context('spawn')
    t_start = time.perf_counter()

    for m in methods:
        m_dir = out / 'pairs' / m
        m_dir.mkdir(parents=True, exist_ok=True)
        t_m = time.perf_counter()
        worker_method = 'd8_rl' if m in RL_KITTI_METHODS else m
        if m in RL_KITTI_METHODS:
            spec = rl_specs[m]
            c_path, c_sha, i_path, i_sha = spec['checkpoint'], spec['checkpoint_sha256'], spec['importance'], spec['importance_sha256']
        elif m == 'saliency_roi_qp':
            c_path, c_sha, i_path, i_sha = None, None, str(Path(sal_imp_path).resolve()), sal_imp_sha
        else:
            c_path = c_sha = i_path = i_sha = None

        shards = [[] for _ in range(len(devices))]
        for idx, (seq_id, rate) in enumerate(pairs):
            shards[idx % len(devices)].append({
                'video': seq_id,
                'rate': rate,
                'yuv_path': yuv_paths[seq_id],
                'gt': kitti_gt[seq_id],
                'out_file': str(m_dir / f'{seq_id}_{rate}.json'),
                'work_dir': str(out / 'tmp_work' / f'{m}_{seq_id}_{rate}'),
            })
        batch_specs = [{
            'method': worker_method,
            'profile': asdict(profile),
            'encoder': str(toolchain['encoder']),
            'decoder': str(toolchain['decoder']),
            'tools': str(args.tools),
            'device': devices[di],
            'checkpoint': c_path,
            'checkpoint_sha256': c_sha,
            'importance_checkpoint': i_path,
            'importance_sha256': i_sha,
            'ffmpeg': ffmpeg_bin,
            'tasks': shards[di],
        } for di in range(len(devices)) if shards[di]]

        if len(batch_specs) == 1:
            m_rows = _eval_worker_batch(batch_specs[0])
        else:
            with ctx.Pool(len(batch_specs)) as pool:
                parts = pool.map(_eval_worker_batch, batch_specs)
            m_rows = sum(parts, [])

        for r in m_rows:
            r['kitti_method'] = m
        all_results[m] = m_rows
        print(f'KITTI_METHOD_ENCODED {m}: {len(m_rows)}/{len(pairs)} pairs in {(time.perf_counter() - t_m) / 60.0:.1f} min', flush=True)

        msum, comps = summarize_test30(all_results, kitti_gt, [x for x in methods if x in all_results], rate_tolerance=args.rate_tolerance)
        report = {
            'schema': KITTI_SCHEMA,
            'status': 'PARTIAL' if len(all_results) < len(methods) else 'COMPLETE',
            'dataset': 'KITTI_Tracking_ZeroShot_16x9',
            'sequences': len(seq_ids),
            'sequence_ids': seq_ids,
            'skipped_sequences': skipped,
            'total_car_gt_boxes': total_boxes,
            'gt_stride': int(args.gt_stride),
            'rates': list(RATES),
            'frames': profile.frames,
            'detector': DETECTOR_ID,
            'rl_specs': rl_specs,
            'saliency_importance_sha256': sal_imp_sha,
            'elapsed_minutes': (time.perf_counter() - t_start) / 60.0,
            'methods': msum,
            'comparisons': comps,
        }
        atomic_json(out / 'KITTI_ZEROSHOT_REPORT.json', report)
        print(f'KITTI_METHOD_COMPLETE {m} | comparisons={json.dumps(comps)}', flush=True)

    print('KITTI_ZEROSHOT_COMPLETE:', out / 'KITTI_ZEROSHOT_REPORT.json', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Zero-Shot 7-method evaluation on KITTI Tracking')
    ap.add_argument('--output', required=True)
    ap.add_argument('--toolchain', required=True)
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--label-root', default=None)
    ap.add_argument('--tools', default='/kaggle/working/vvc_rl_tools')
    ap.add_argument('--methods', default=','.join(ALL_KITTI_METHODS))
    ap.add_argument('--wm-checkpoint', default=None)
    ap.add_argument('--wm-importance', default=None)
    ap.add_argument('--ppo-checkpoint', default=None)
    ap.add_argument('--ppo-importance', default=None)
    ap.add_argument('--sac-checkpoint', default=None)
    ap.add_argument('--sac-importance', default=None)
    ap.add_argument('--saliency-importance', default=None)
    ap.add_argument('--frames', type=int, default=256)
    ap.add_argument('--gt-stride', type=int, default=4)
    ap.add_argument('--min-cars', type=int, default=10)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--rate-tolerance', type=float, default=0.02)
    run_kitti_zeroshot(ap.parse_args())


if __name__ == '__main__':
    main()

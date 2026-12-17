"""Read-only Zero-Shot Cross-Dataset evaluation on UA-DETRAC Traffic Surveillance.

Evaluates frozen BDD100K-trained checkpoints (NO retraining, NO fine-tuning) and
peer-reviewed VVC/VCM baselines on UA-DETRAC fixed overhead camera sequences
scaled to 480x320 BT.709 TV I420 (256 frames, 50-200 kbps) under the exact same
VVenC medium 10-bit GOP32 + independent vvdecapp + YOLOv5n-v7-FP32 +
pycocotools==2.0.11 protocol.
"""
from dataclasses import asdict
from pathlib import Path
import argparse, hashlib, importlib.metadata, itertools, json, multiprocessing as mp, re, shutil, sys, time
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_heldout_test30 import _eval_worker_batch, summarize_test30
from scripts.eval_kitti_zeroshot import (
    ALL_KITTI_METHODS as ALL_UADETRAC_METHODS,
    RL_KITTI_METHODS as RL_UADETRAC_METHODS,
    _verify_rl_pair,
    prepare_kitti_yuv,
)
from vvcrl.config import H, Profile, RATES, W, atomic_json, canonical, digest
from vvcrl.data import DETECTOR_ID
from vvcrl.importance import load_importance

UADETRAC_SCHEMA = 'vvc-rl-uadetrac-zeroshot/1'
IMG_EXTS = {'.jpg', '.jpeg', '.png'}
SEQ_DIR_RE = re.compile(r'^(MVI_\d+)$', re.IGNORECASE)
XML_FILE_RE = re.compile(r'^(MVI_\d+)(?:_v\d+)?\.xml$', re.IGNORECASE)


def _is_test_xml_path(p):
    s = Path(p).as_posix().lower()
    return 'test' in s and 'train' not in s


def _rank_image_dir(p):
    s = Path(p).as_posix().lower()
    return (0 if 'test' in s else 1, len(s), s)


def _rank_xml_file(p):
    s = Path(p).as_posix().lower()
    return (0 if _is_test_xml_path(p) else 1, len(s), s)


def _is_valid_uadetrac_xml(path):
    try:
        head = Path(path).read_text(encoding='utf-8', errors='replace')[:1024]
        return '<sequence' in head or '<frame' in head
    except OSError:
        return False


def discover_uadetrac(input_root, frames=256, xml_root=None, prefer_test=True):
    """Discover UA-DETRAC MVI_* image directories (>= frames) paired with matching XML annotations."""
    root = Path(input_root)
    if not root.exists():
        raise FileNotFoundError('UA-DETRAC input root does not exist: ' + str(root))

    seq_dirs = {}
    xml_files = {}
    roots = [root] + ([Path(xml_root)] if xml_root is not None and Path(xml_root).exists() else [])
    for r in roots:
        for p in r.rglob('*'):
            if p.is_dir():
                m_dir = SEQ_DIR_RE.match(p.name)
                if m_dir:
                    imgs = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
                    if len(imgs) >= int(frames):
                        seq_dirs.setdefault(m_dir.group(1).upper(), []).append((p, imgs))
            elif p.is_file():
                m_xml = XML_FILE_RE.match(p.name)
                if m_xml and _is_valid_uadetrac_xml(p):
                    xml_files.setdefault(m_xml.group(1).upper(), []).append(p)

    paired = {}
    for seq_id in sorted(set(seq_dirs) & set(xml_files)):
        best_dir, best_imgs = min(seq_dirs[seq_id], key=lambda item: _rank_image_dir(item[0]))
        best_xml = min(xml_files[seq_id], key=_rank_xml_file)
        paired[seq_id] = {
            'img_dir': best_dir,
            'img_files': best_imgs[:int(frames)],
            'total_images': len(best_imgs),
            'xml_path': best_xml,
            'is_test': _is_test_xml_path(best_xml),
        }

    if prefer_test:
        test_only = {k: v for k, v in paired.items() if v['is_test']}
        if len(test_only) >= 3:
            return test_only
    return paired


def select_diverse_sequences(discovered, max_seqs=15):
    """Deterministically select up to max_seqs uniformly spaced sequences by ID."""
    ids = sorted(discovered.keys())
    if max_seqs <= 0 or len(ids) <= int(max_seqs):
        return {k: discovered[k] for k in ids}
    idxs = sorted({int(round(x)) for x in np.linspace(0, len(ids) - 1, int(max_seqs))})
    while len(idxs) < int(max_seqs):
        for cand in range(len(ids)):
            if cand not in idxs:
                idxs.append(cand)
                if len(idxs) == int(max_seqs):
                    break
        idxs.sort()
    return {ids[i]: discovered[ids[i]] for i in idxs}


def parse_uadetrac_sequence_gt(
    xml_path,
    seq_idx,
    seq_id,
    w_src,
    h_src,
    frames=256,
    gt_stride=4,
    min_box_px=6.0,
):
    """Parse UA-DETRAC XML into 480x320 COCO Car GT (converts 1-based frame num -> 0-based poc)."""
    sx = W / float(w_src)
    sy = H / float(h_src)
    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    seq_attr = root.find('sequence_attribute')
    weather = 'unknown'
    cam_state = 'unknown'
    if seq_attr is not None:
        weather = str(seq_attr.attrib.get('sence_weather') or seq_attr.attrib.get('weather') or 'unknown')
        cam_state = str(seq_attr.attrib.get('camera_state') or 'unknown')

    by_frame = {}
    for frame_el in root.findall('frame'):
        num_str = frame_el.attrib.get('num')
        if not num_str:
            continue
        poc = int(num_str) - 1
        if poc < 0 or poc >= int(frames) or (poc % int(gt_stride)) != 0:
            continue
        tlist = frame_el.find('target_list')
        if tlist is None:
            continue
        cars = by_frame.setdefault(poc, [])
        for target_el in tlist.findall('target'):
            attr_el = target_el.find('attribute')
            if attr_el is None or str(attr_el.attrib.get('vehicle_type', '')).strip().lower() != 'car':
                continue
            box_el = target_el.find('box')
            if box_el is None:
                continue
            left = float(box_el.attrib.get('left', 0.0))
            top = float(box_el.attrib.get('top', 0.0))
            bw = float(box_el.attrib.get('width', 0.0))
            bh = float(box_el.attrib.get('height', 0.0))
            if bw <= 0.0 or bh <= 0.0:
                continue
            ox1 = float(np.clip(left * sx, 0.0, float(W)))
            oy1 = float(np.clip(top * sy, 0.0, float(H)))
            ox2 = float(np.clip((left + bw) * sx, 0.0, float(W)))
            oy2 = float(np.clip((top + bh) * sy, 0.0, float(H)))
            if (ox2 - ox1) < float(min_box_px) or (oy2 - oy1) < float(min_box_px):
                continue
            box = [ox1, oy1, ox2, oy2]
            if box not in cars:
                cars.append(box)

    rows = []
    total_cars = 0
    for poc in range(0, int(frames), int(gt_stride)):
        cars = by_frame.get(poc, [])
        total_cars += len(cars)
        rows.append({
            'image_id': 40000000 + int(seq_idx) * 100000 + poc + 1,
            'video_id': str(seq_id),
            'poc': poc,
            'boxes': cars,
        })

    return {
        'frames': rows,
        'total_car_boxes': int(total_cars),
        'src_size': [int(w_src), int(h_src)],
        'weather': weather,
        'camera_state': cam_state,
        'gt_sha256': hashlib.sha256(canonical(rows).encode('utf-8')).hexdigest(),
    }


def prepare_uadetrac_yuv(img_files, yuv_path, frames=256, fps=30, ffmpeg_bin='ffmpeg'):
    """Convert UA-DETRAC image slice via full-frame scale -> 480x320 BT.709 TV I420."""
    with Image.open(img_files[0]) as im:
        w_src, h_src = im.size
    crop_rect = (0, 0, w_src - (w_src % 2), h_src - (h_src % 2))
    return prepare_kitti_yuv(img_files, yuv_path, crop_rect, frames=frames, fps=fps, ffmpeg_bin=ffmpeg_bin)


def run_uadetrac_zeroshot(args):
    if importlib.metadata.version('pycocotools') != '2.0.11':
        raise ValueError('COCO AP engine must be pycocotools==2.0.11')
    ffmpeg_bin = shutil.which('ffmpeg')
    if not ffmpeg_bin:
        raise RuntimeError('ffmpeg is required in PATH to prepare UA-DETRAC YUV clips')

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    toolchain = json.loads(Path(args.toolchain).read_text(encoding='utf-8'))
    profile = Profile(frames=args.frames).validate()
    methods = tuple(m.strip() for m in args.methods.split(',') if m.strip())
    for m in methods:
        if m not in ALL_UADETRAC_METHODS:
            raise ValueError('Unknown UA-DETRAC zero-shot method: ' + str(m))
    if 'qpa' not in methods:
        raise ValueError('qpa anchor must be included in UA-DETRAC zero-shot evaluation')

    rl_specs = {}
    for m in methods:
        if m in RL_UADETRAC_METHODS:
            c_attr, i_attr = RL_UADETRAC_METHODS[m]
            rl_specs[m] = _verify_rl_pair(getattr(args, c_attr), getattr(args, i_attr), m)
            print(
                f"UADETRAC_RL_PIN_OK [{m}]: sv={rl_specs[m]['state_version']} "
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
        print(f'UADETRAC_SALIENCY_IMP_OK: {sal_imp_sha[:12]}', flush=True)

    discovered = discover_uadetrac(args.input, frames=profile.frames, xml_root=args.xml_root, prefer_test=True)
    if not discovered:
        raise FileNotFoundError(f'No valid UA-DETRAC sequences (>= {profile.frames} frames) found under {args.input}')

    first_id = sorted(discovered.keys())[0]
    print(f'UADETRAC_SAMPLE_PAIR [{first_id}]: img={discovered[first_id]["img_dir"]} | xml={discovered[first_id]["xml_path"]}', flush=True)

    eligible_gt = {}
    skipped = []
    for seq_idx, (seq_id, info) in enumerate(sorted(discovered.items())):
        with Image.open(info['img_files'][0]) as im:
            w_src, h_src = im.size
        gt_entry = parse_uadetrac_sequence_gt(
            info['xml_path'], seq_idx=seq_idx, seq_id=seq_id,
            w_src=w_src, h_src=h_src, frames=profile.frames, gt_stride=args.gt_stride,
        )
        if gt_entry['total_car_boxes'] < int(args.min_cars):
            skipped.append((seq_id, gt_entry['total_car_boxes']))
            continue
        eligible_gt[seq_id] = gt_entry

    selected_meta = select_diverse_sequences(eligible_gt, max_seqs=args.max_seqs)
    if len(selected_meta) < 3:
        raise RuntimeError(f'Too few valid UA-DETRAC sequences with cars ({len(selected_meta)}); skipped={skipped}')

    seq_ids = sorted(selected_meta.keys())
    uadetrac_gt = {s: eligible_gt[s] for s in seq_ids}
    yuv_dir = out / 'yuv_cache'
    yuv_paths = {}
    t_prep = time.perf_counter()
    for s in seq_ids:
        yp = yuv_dir / f'uadetrac_{s}_{profile.frames}.yuv'
        prepare_uadetrac_yuv(discovered[s]['img_files'], yp, frames=profile.frames, fps=profile.fps, ffmpeg_bin=ffmpeg_bin)
        yuv_paths[s] = str(yp)

    total_boxes = sum(uadetrac_gt[s]['total_car_boxes'] for s in seq_ids)
    weather_summary = {}
    for s in seq_ids:
        w_key = uadetrac_gt[s]['weather']
        weather_summary[w_key] = weather_summary.get(w_key, 0) + 1
    print(
        f'UADETRAC_ZEROSHOT_DATA_READY: {len(seq_ids)} sequences ({total_boxes} Car GT boxes, '
        f'weather={weather_summary}, skipped={len(skipped)}) prepared in {time.perf_counter() - t_prep:.1f}s',
        flush=True,
    )

    workers = int(args.workers)
    if workers < 1 or (workers > 1 and (not torch.cuda.is_available() or torch.cuda.device_count() < workers)):
        workers = 1
    devices = [f'cuda:{i}' for i in range(workers)] if torch.cuda.is_available() else ['cpu']
    print(f'UADETRAC_WORKERS: {len(devices)} ({devices}) | methods={methods}', flush=True)

    pairs = list(itertools.product(seq_ids, RATES))
    all_results = {}
    ctx = mp.get_context('spawn')
    t_start = time.perf_counter()

    for m in methods:
        m_dir = out / 'pairs' / m
        m_dir.mkdir(parents=True, exist_ok=True)
        t_m = time.perf_counter()
        worker_method = 'd8_rl' if m in RL_UADETRAC_METHODS else m
        if m in RL_UADETRAC_METHODS:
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
                'gt': uadetrac_gt[seq_id],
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
            r['uadetrac_method'] = m
        all_results[m] = m_rows
        print(f'UADETRAC_METHOD_ENCODED {m}: {len(m_rows)}/{len(pairs)} pairs in {(time.perf_counter() - t_m) / 60.0:.1f} min', flush=True)

        msum, comps = summarize_test30(all_results, uadetrac_gt, [x for x in methods if x in all_results], rate_tolerance=args.rate_tolerance)
        report = {
            'schema': UADETRAC_SCHEMA,
            'status': 'PARTIAL' if len(all_results) < len(methods) else 'COMPLETE',
            'dataset': 'UA_DETRAC_ZeroShot_StaticCamera',
            'sequences': len(seq_ids),
            'sequence_ids': seq_ids,
            'weather_summary': weather_summary,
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
        atomic_json(out / 'UADETRAC_ZEROSHOT_REPORT.json', report)
        print(f'UADETRAC_METHOD_COMPLETE {m} | comparisons={json.dumps(comps)}', flush=True)

    print('UADETRAC_ZEROSHOT_COMPLETE:', out / 'UADETRAC_ZEROSHOT_REPORT.json', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Zero-Shot 7-method evaluation on UA-DETRAC')
    ap.add_argument('--output', required=True)
    ap.add_argument('--toolchain', required=True)
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--xml-root', default=None)
    ap.add_argument('--tools', default='/kaggle/working/vvc_rl_tools')
    ap.add_argument('--methods', default=','.join(ALL_UADETRAC_METHODS))
    ap.add_argument('--wm-checkpoint', default=None)
    ap.add_argument('--wm-importance', default=None)
    ap.add_argument('--ppo-checkpoint', default=None)
    ap.add_argument('--ppo-importance', default=None)
    ap.add_argument('--sac-checkpoint', default=None)
    ap.add_argument('--sac-importance', default=None)
    ap.add_argument('--saliency-importance', default=None)
    ap.add_argument('--max-seqs', type=int, default=15)
    ap.add_argument('--frames', type=int, default=256)
    ap.add_argument('--gt-stride', type=int, default=4)
    ap.add_argument('--min-cars', type=int, default=20)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--rate-tolerance', type=float, default=0.02)
    run_uadetrac_zeroshot(ap.parse_args())


if __name__ == '__main__':
    main()

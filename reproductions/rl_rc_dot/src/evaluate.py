"""Evaluate RL-RC-DoT vs vanilla x264 across bit-rates -> RD curves + BD-rate.

Protocol:
  * Formal / Gate B+C validation: full streams (``--max-frames 0``), paper val
    split (7 streams). Fast validation may use fewer val streams but still
    full frame counts — never the old 3×120 distorted smoke.
  * Test 98 streams: run only once on the final selected checkpoint.
  * Baseline x264 RD and raw-frame detections are cached so each checkpoint
    only re-encodes with the RL policy.
"""
import argparse
import glob
import hashlib
import json
import os
os.environ["MPLBACKEND"]="Agg"
os.environ["YOLOv5_AUTOINSTALL"]="false"
import sys
import warnings
import subprocess
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from video import load_image_dir_i420, load_video_i420
from yuv import i420_to_rgb
from env import RLRCEncoderEnv
from tasks import (CarDetector, precision_recall, match_detections, psnr_y,
                   saliency_weighted_psnr)
from bdrate import bd_rate, nanmean_sem
from ppo_aux import AuxPPO


def load_frames(path, w, h, max_frames):
    if os.path.isdir(path):
        return load_image_dir_i420(path, w, h, max_frames)
    return load_video_i420(path, w, h, max_frames)


def _cache_key(path, w, h, max_frames, bitrate=None, tag=""):
    from protocol import sha
    source_id = sha(path) if os.path.isfile(path) else hashlib.sha256("".join(sha(p) for p in sorted(glob.glob(os.path.join(path, "*.png")))) .encode()).hexdigest()
    base = f"{source_id}|{w}x{h}|mf={max_frames}|{tag}"
    if bitrate is not None:
        base += f"|br={bitrate}"
    return hashlib.sha1(base.encode()).hexdigest()[:16]


class EvalCache:
    """Disk cache for baseline RD points and raw-frame detections."""

    def __init__(self, root):
        self.root = root
        if root:
            os.makedirs(root, exist_ok=True)

    def _path(self, kind, key):
        return os.path.join(self.root, f"{kind}_{key}.json")

    def get(self, kind, key):
        if not self.root:
            return None
        p = self._path(kind, key)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)

    def put(self, kind, key, obj):
        if not self.root:
            return
        p = self._path(kind, key)
        with open(p, "w") as f:
            json.dump(obj, f)


def encode_collect(frames, w, h, bitrate, task, detector, model=None,
                   act_res=(5, 7), max_qp_delta=10.0, device="cuda", cache=None,
                   stream_path=None, max_frames=None):
    """Faithfully encode with the policy and collect per-frame PSNR + task.

    When ``model is None`` (baseline), results are cached under
    ``baseline_<key>``. Raw detections for each coded frame are also cached
    when a detector is provided, so subsequent checkpoints skip YOLO on GT.
    """
    vanilla = model is None
    if vanilla and cache is not None and stream_path is not None:
        key = _cache_key(stream_path, w, h, max_frames, bitrate, "base")
        hit = cache.get("baseline", key)
        if hit is not None:
            return hit

    env = RLRCEncoderEnv(frames, w, h, target_bitrate_kbps=bitrate, task=task,
                         act_res=act_res, max_qp_delta=max_qp_delta,
                         detector=detector, device=device,
                         use_baseline=False, bypass_hook=vanilla,
                         reward_mode="paper", compute_reward=False)
    env.keep_recons = True
    obs, _ = env.reset()
    total_bits = 0
    psnrs = []
    task_scores = []
    tp_total = n_pred_total = n_gt_total = 0
    done = False
    seen = set(); packets = []; native_hashes = {}

    # Optional raw-detection cache (keyed by stream, independent of bitrate)
    det_cache = {}
    det_key = None
    if task == "car" and cache is not None and stream_path is not None:
        det_key = _cache_key(stream_path, w, h, max_frames, tag="det")
        hit = cache.get("detections", det_key)
        if hit is not None:
            det_cache = {int(k): np.asarray(v, np.float32) for k, v in hit.items()}

    def raw_dets(idx, raw):
        if idx in det_cache:
            return det_cache[idx]
        boxes = detector.detect(i420_to_rgb(raw, w, h))
        det_cache[idx] = boxes
        return boxes

    def drain():
        nonlocal total_bits, tp_total, n_pred_total, n_gt_total
        for idx, (st, recon) in list(env.recon_history.items()):
            if idx in seen or recon is None or idx >= len(frames):
                continue
            seen.add(idx)
            raw = frames[idx]
            total_bits += st["frame_size"]
            native_hashes[idx] = hashlib.sha256(recon.tobytes()).hexdigest()
            psnrs.append(psnr_y(raw, recon, w, h))
            if task == "car":
                b_raw = raw_dets(idx, raw)
                b_rec = detector.detect(i420_to_rgb(recon, w, h))
                mp, _ = match_detections(b_rec, b_raw, 0.5)
                tp_total += len(mp)
                n_pred_total += len(b_rec)
                n_gt_total += len(b_raw)
            else:
                yy, xx = np.mgrid[0:h, 0:w]
                sal = np.exp(-(((xx - w / 2) / (w / 3)) ** 2 +
                               ((yy - h / 2) / (h / 3)) ** 2))
                task_scores.append(
                    saliency_weighted_psnr(raw, recon, sal, w, h) / 60.0)

    try:
        while not done:
            if vanilla:
                action = np.zeros(env.action_space.shape, np.float32)
            else:
                action = model.predict(obs, deterministic=True)[0]
            obs, reward, term, trunc, info = env.step(action)
            packets.append(info["stream_bytes"])
            done = term or trunc
            drain()
        if seen != set(range(len(frames))): raise RuntimeError("Incomplete evaluation picture coverage")
        stream = b"".join(packets)
        if len(stream)*8 != total_bits: raise RuntimeError("Actual bitstream accounting differs")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"stream.h264";path.write_bytes(stream)
            raw = subprocess.check_output([os.environ.get("RLRC_FFMPEG","ffmpeg"),"-v","error","-i",str(path),
                "-f","rawvideo","-pix_fmt","yuv420p","-"])
            size=w*h*3//2
            if len(raw)!=len(frames)*size:raise RuntimeError("Independent decoder picture count differs")
            for i in range(len(frames)):
                if hashlib.sha256(raw[i*size:(i+1)*size]).hexdigest()!=native_hashes[i]:
                    raise RuntimeError("Independent decoder reconstruction differs")
    finally:
        env.close()

    if task == "car" and cache is not None and det_key is not None:
        cache.put("detections", det_key,
                  {str(k): v.tolist() for k, v in det_cache.items()})

    kbps = (total_bits / 1000.0) / (len(psnrs) / 30.0) if psnrs else 0.0
    if task == "car":
        precision = tp_total / n_pred_total if n_pred_total else 0.0
        recall = tp_total / n_gt_total if n_gt_total else 0.0
        task_val = recall
    else:
        precision = recall = 0.0
        task_val = float(np.mean(task_scores)) if task_scores else 0.0
    result = {
        "kbps": float(kbps),
        "psnr": float(np.mean(psnrs)) if psnrs else 0.0,
        "task": float(task_val),
        "precision": float(precision),
        "recall": float(recall),
        "n_frames": int(len(psnrs)),
        "independent_decode_verified": True,
        "stream_sha256": hashlib.sha256(stream).hexdigest(),
        "bits": total_bits,
        "relative_bitrate_error": float(abs(kbps/bitrate-1)),
        "relative_bitrate_error_x1e3": float(1000*abs(kbps/bitrate-1)),
        "tp": tp_total, "n_pred": n_pred_total, "n_reference": n_gt_total,
        "metric_aggregation": "per-video micro TP/count; declared reproduction choice",
        "empty_pred_frac": float(
            1.0 - (n_pred_total > 0)) if task == "car" else 0.0,
    }
    if vanilla and cache is not None and stream_path is not None:
        key = _cache_key(stream_path, w, h, max_frames, bitrate, "base")
        cache.put("baseline", key, result)
    return result


def eval_stream(frames, args, detector, model, act_res, cache=None,
                stream_path=None):
    """RD curves (baseline vs policy) for one stream; returns dict of lists."""
    keys = ["kbps", "psnr", "task", "precision", "recall", "relative_bitrate_error_x1e3"]
    base = {k: [] for k in keys}
    ours = {k: [] for k in keys}
    max_frames = args.max_frames or None
    max_qp_delta = float(getattr(args, "max_qp_delta", 10.0))
    for br in args.bitrates:
        b = encode_collect(frames, args.width, args.height, br, args.task,
                           detector, model=None, act_res=act_res,
                           max_qp_delta=max_qp_delta,
                           device=args.device, cache=cache,
                           stream_path=stream_path, max_frames=max_frames)
        for k in keys:
            base[k].append(b[k])
        line = (f"  br={br:4d} | x264 {b['kbps']:6.1f}kbps "
                f"PSNR {b['psnr']:.2f}")
        if args.task == "car":
            line += f" P {b['precision']:.3f} R {b['recall']:.3f}"
        if model is not None:
            o = encode_collect(frames, args.width, args.height, br, args.task,
                               detector, model=model, act_res=act_res,
                               max_qp_delta=max_qp_delta,
                               device=args.device, cache=cache,
                               stream_path=stream_path, max_frames=max_frames)
            for k in keys:
                ours[k].append(o[k])
            line += (f" || RL {o['kbps']:6.1f}kbps PSNR {o['psnr']:.2f}")
            if args.task == "car":
                line += f" P {o['precision']:.3f} R {o['recall']:.3f}"
        print(line, flush=True)
    return base, ours


def stream_paths(args):
    """Resolve --data to a list of per-stream sources (video file or dir)."""
    if os.path.isfile(args.data):
        raise ValueError("No video files in formal evaluation split")
    if glob.glob(os.path.join(args.data, "*.mov")) or \
       glob.glob(os.path.join(args.data, "*.mp4")):
        files = sorted(glob.glob(os.path.join(args.data, "*.mov")) +
                       glob.glob(os.path.join(args.data, "*.mp4")))
        lists_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "bdd100k_streams.json")
        split = os.path.basename(args.data.rstrip("/"))
        if os.path.exists(lists_path):
            with open(lists_path) as f:
                lists = json.load(f)
                if split not in ("val", "test"):
                    raise ValueError("Formal evaluation directory must be val or test")
                keep = set(lists[split])
            if keep:
                files = [p for p in files
                         if os.path.splitext(os.path.basename(p))[0] in keep]
        if args.max_streams:
            files = files[:args.max_streams]
        return files
    raise ValueError("No video files in formal evaluation split")


def _summarize(rows, out_dir):
    """Nan-safe BD-rate summary + JSON/TSV detail dump."""
    if not rows:
        return
    os.makedirs(out_dir, exist_ok=True) if out_dir else None
    tsv_path = os.path.join(out_dir, "eval_detail.tsv") if out_dir else None
    json_path = os.path.join(out_dir, "eval_detail.json") if out_dir else None
    if tsv_path:
        with open(tsv_path, "w") as f:
            cols = ["stream", "precision_bdrate", "recall_bdrate",
                    "psnr_bdrate", "n_frames"]
            f.write("\t".join(cols) + "\n")
            for r in rows:
                f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    if json_path:
        with open(json_path, "w") as f:
            json.dump(rows, f, indent=2)

    def agg(key):
        return nanmean_sem([r[key] for r in rows])

    print("\n==== BD-rate (RL-RC-DoT vs x264), nan-safe mean over streams ====")
    for label, key in [("precision", "precision_bdrate"),
                       ("recall", "recall_bdrate"),
                       ("PSNR", "psnr_bdrate")]:
        mean, sem, n_ok, n_nan = agg(key)
        sign = "" if label != "PSNR" else ""
        print(f"{label:10s} BD-rate: {mean:+.2f}% ± {sem:.2f} "
              f"(n_valid={n_ok}, n_nan={n_nan})")
        if n_nan:
            warnings.warn(
                f"{n_nan} stream(s) had non-computable {label} BD-rate "
                f"and were excluded from the mean",
                RuntimeWarning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bdd100k/val",
                    help="video file, image dir, or dir of .mov streams")
    ap.add_argument("--task", default="car", choices=["car"])
    ap.add_argument("--detector-repo", required=True)
    ap.add_argument("--detector-weights", required=True)
    ap.add_argument("--ffmpeg",default="ffmpeg")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--bitrates", nargs="+", type=int,
                    default=[50, 80, 120, 160, 200])
    ap.add_argument("--model", default="runs/car_full/rl_rc_dot.zip")
    ap.add_argument("--act-h", type=int, default=5)
    ap.add_argument("--act-w", type=int, default=7)
    ap.add_argument("--max-qp-delta", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=0,
                    help="cap frames per stream (0 = all; formal eval uses 0)")
    ap.add_argument("--max-streams", type=int, default=0,
                    help="cap number of streams (0 = all)")
    ap.add_argument("--cache-dir", default="runs/eval_cache",
                    help="cache baseline RD + raw detections ('' to disable)")
    ap.add_argument("--out", default="",
                    help="directory for eval_detail.{tsv,json}")
    ap.add_argument("--vecnormalize", default="",
                    help="optional VecNormalize stats pkl (obs-norm unused; "
                         "kept for checkpoint compatibility)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.environ["RLRC_FFMPEG"] = args.ffmpeg
    from protocol import sha, source_binding, checkpoint_binding, runtime_binding, pixel_binding, SCHEMA
    os.environ["RLRC_YOLO_REPO"] = os.path.abspath(args.detector_repo)
    os.environ["RLRC_YOLO_WEIGHTS"] = os.path.abspath(args.detector_weights)
    model_binding = checkpoint_binding(args.model)  # Missing/old model is an error, never baseline-only.
    if model_binding["runtime"] != runtime_binding():
        raise ValueError("Evaluation runtime differs from the training binding")
    if model_binding["binary_sha256"] != sha(Path(__file__).parent/"librlxd.so") or model_binding["pixel_tools"]!=pixel_binding():
        raise ValueError("Encoder/FFmpeg identity differs from training")
    if (args.act_h,args.act_w) != (model_binding["settings"]["act_h"],model_binding["settings"]["act_w"]):
        raise ValueError("Action resolution differs from checkpoint")
    if float(args.max_qp_delta) != float(model_binding["settings"].get("max_qp_delta", 10.0)):
        raise ValueError("max_qp_delta differs from checkpoint")
    if sha(args.detector_weights) != model_binding["detector_weights_sha256"]:
        raise ValueError("Detector differs from training")
    detector = CarDetector(device=args.device)
    model = None
    if args.model and os.path.exists(args.model):
        from train import load_model
        model = load_model(args.model, device=args.device)
        print(f"[eval] loaded policy {args.model}")
        if args.vecnormalize and os.path.exists(args.vecnormalize):
            print(f"[eval] noted VecNormalize stats {args.vecnormalize} "
                  f"(reward-only norm; inference unaffected)")
    elif args.model:
        print(f"[eval] model not found: {args.model} (baseline-only)")
    act_res = (args.act_h, args.act_w)
    max_frames = args.max_frames or None
    cache_id = hashlib.sha256(json.dumps({"source": source_binding(),
        "binary": sha(os.path.join(os.path.dirname(__file__), "librlxd.so")),
        "weights": sha(args.detector_weights), "schema": SCHEMA}, sort_keys=True).encode()).hexdigest()
    cache = EvalCache(os.path.join(args.cache_dir, cache_id)) if args.cache_dir else None
    out_dir = args.out or (os.path.dirname(args.model) if args.model else ".")

    paths = stream_paths(args)
    print(f"[eval] {len(paths)} stream(s), max_frames={max_frames or 'all'}")
    rows = []
    for p in paths:
        name = os.path.splitext(os.path.basename(p.rstrip("/")))[0]
        frames = load_frames(p, args.width, args.height, max_frames)
        print(f"[eval] {name}: {len(frames)} frames")
        base, ours = eval_stream(frames, args, detector, model, act_res,
                                 cache=cache, stream_path=p)
        if model is not None:
            bdr_p = bd_rate(base["kbps"], base["precision"],
                            ours["kbps"], ours["precision"])
            bdr_r = bd_rate(base["kbps"], base["recall"],
                            ours["kbps"], ours["recall"])
            bdr_ps = bd_rate(base["kbps"], base["psnr"],
                             ours["kbps"], ours["psnr"])
            row = {
                "stream": name,
                "n_frames": len(frames),
                "precision_bdrate": bdr_p,
                "recall_bdrate": bdr_r,
                "psnr_bdrate": bdr_ps,
                "base": base,
                "ours": ours,
            }
            rows.append(row)
            print(f"  -> {name}: P-BD {bdr_p:+.2f}% R-BD {bdr_r:+.2f}% "
                  f"PSNR-BD {bdr_ps:+.2f}%", flush=True)

    if model is not None:
        _summarize(rows, out_dir)


if __name__ == "__main__":
    main()


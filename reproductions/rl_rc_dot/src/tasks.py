"""Downstream task models and task-reward computation for RL-RC-DoT.

The task reward compares the downstream-task output on the *raw* frame (used as
pseudo ground-truth, since real labels are unavailable at the encoder) with the
output on the *reconstructed* frame. This is the self-supervised signal of the
paper:

    r_task = D[ f_task(frame_raw), f_task(frame_recon) ]

Two tasks are implemented:
  * car detection  (YOLOv5-nano)      -> precision / recall style reward
  * ROI encoding   (saliency map)     -> saliency-weighted PSNR reward
"""
import numpy as np


# ----------------------------------------------------------------------
# Car detection with YOLOv5n
# ----------------------------------------------------------------------
class CarDetector:
    """YOLOv5-nano car detector (class 'car' = COCO id 2)."""

    def __init__(self, device="cuda", conf_thres=0.25, iou_thres=0.45):
        import os, sys, subprocess
        from pathlib import Path
        from unittest.mock import patch
        import torch
        from protocol import YOLO, YOLO_WEIGHTS, sha
        self.device = device
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA detector is unavailable")
        self.conf_thres = conf_thres; self.iou_thres = iou_thres; self.car_class = 2
        repo = Path(os.environ.get("RLRC_YOLO_REPO", ""))
        weights = Path(os.environ.get("RLRC_YOLO_WEIGHTS", ""))
        if not (repo / "models/common.py").is_file() or not weights.is_file():
            raise ValueError("Set RLRC_YOLO_REPO and RLRC_YOLO_WEIGHTS to pinned legacy YOLOv5 files")
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if head != YOLO or sha(weights) != YOLO_WEIGHTS:
            raise ValueError("Legacy YOLO source/weights identity differs")
        if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
            raise ValueError("Legacy detector has tracked source edits")
        sys.path.insert(0, str(repo.resolve()))
        # Trust only the hash-verified legacy checkpoint; restore torch.load after load.
        original_load = torch.load
        def trusted_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return original_load(*args, **kwargs)
        from models.experimental import attempt_load
        from models.common import AutoShape
        with patch("torch.load", trusted_load):
            self.model = AutoShape(attempt_load(str(weights), device=torch.device(device), fuse=True))
        self.model.eval(); self.model.amp = False
        self.model.conf = conf_thres; self.model.iou = iou_thres
        self.model.classes = [self.car_class]; self.model.max_det = 300

    def detect(self, rgb):
        """rgb: (H,W,3) uint8. Returns (N,6) array [x1,y1,x2,y2,conf,cls] cars."""
        import torch
        with torch.no_grad():
            result = self.model(rgb, size=640)
        return result.xyxy[0].detach().cpu().numpy().astype(np.float32, copy=True)


def box_iou(a, b):
    """a:(N,4) b:(M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.clip(union, 1e-6, None)).astype(np.float32)


def match_detections(pred_boxes, gt_boxes, iou_thres=0.5):
    """Greedy one-to-one matching by IoU (>= iou_thres), highest IoU first.

    Each prediction and each ground-truth box is used at most once, so two
    duplicate predictions cannot both match the same GT (standard COCO-style
    assignment). Returns (matched_pred_idx, matched_gt_idx)."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    iou = box_iou(pred_boxes[:, :4], gt_boxes[:, :4])      # (Npred, Ngt)
    order = np.argsort(-iou, axis=None)                    # flat, descending
    pi_idx, gi_idx = np.unravel_index(order, iou.shape)
    used_p, used_g = set(), set()
    mp, mg = [], []
    for k in range(len(order)):
        if iou[pi_idx[k], gi_idx[k]] < iou_thres:
            break
        pi, gi = int(pi_idx[k]), int(gi_idx[k])
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi); used_g.add(gi)
        mp.append(pi); mg.append(gi)
    return np.array(mp, dtype=int), np.array(mg, dtype=int)


def precision_recall(raw_boxes, recon_boxes, iou_thres=0.5):
    """raw detections act as pseudo ground-truth, recon as predictions.

    Uses one-to-one matching. precision = TP / #predictions,
    recall = TP / #pseudo-GT. Both default sensibly on empty sets."""
    if len(raw_boxes) == 0 and len(recon_boxes) == 0:
        return 1.0, 1.0
    if len(recon_boxes) == 0:        # nothing predicted
        return 0.0, (1.0 if len(raw_boxes) == 0 else 0.0)
    if len(raw_boxes) == 0:          # all predictions are false positives
        return 0.0, 1.0
    mp, mg = match_detections(recon_boxes, raw_boxes, iou_thres)
    tp = len(mp)
    return float(tp / len(recon_boxes)), float(tp / len(raw_boxes))


def detection_precision_recall(raw_boxes, recon_boxes, iou_thres=0.5):
    """Backward-compatible alias for :func:`precision_recall`."""
    return precision_recall(raw_boxes, recon_boxes, iou_thres)


def detection_reward_per_block(raw_boxes, recon_boxes, mb_w, mb_h,
                             frame_w, frame_h, iou_thres=0.5):
    """Per-macro-block task reward used for the paper's auxiliary prediction
    loss (Sec. 3.2 / 5.1): the precision score computed per block.

    Detections are matched ONE-TO-ONE globally first, then assigned to the block
    containing each *prediction* box center. For a block with k predictions and j
    of them matched, the block reward is j/k (its local precision). Blocks with
    no prediction carry 0 (NOT 1): a frame typically has only a handful of cars,
    so the previous "empty block = precision 1" made the label a near-constant
    1.0 that the head learned trivially. Empty->0 makes the label non-degenerate
    and localises where task-relevant detections actually occur."""
    rw = frame_w / mb_w
    rh = frame_h / mb_h
    reward = np.zeros((mb_h, mb_w), dtype=np.float32)
    if len(recon_boxes) == 0:
        return reward
    mp, mg = match_detections(recon_boxes, raw_boxes, iou_thres)
    matched_pred = np.zeros(len(recon_boxes), dtype=bool)
    matched_pred[mp] = True
    n_pred = np.zeros(mb_w * mb_h, dtype=np.int32)
    tp = np.zeros(mb_w * mb_h, dtype=np.int32)
    for i, b in enumerate(recon_boxes):
        cx = (b[0] + b[2]) / 2
        cy = (b[1] + b[3]) / 2
        bx = min(int(cx // rw), mb_w - 1)
        by = min(int(cy // rh), mb_h - 1)
        n_pred[by * mb_w + bx] += 1
        if matched_pred[i]:
            tp[by * mb_w + bx] += 1
    nz = n_pred > 0
    vals = np.zeros(mb_w * mb_h, dtype=np.float32)
    vals[nz] = tp[nz] / n_pred[nz]
    reward = vals.reshape(mb_h, mb_w).astype(np.float32)
    return reward


# ----------------------------------------------------------------------
# ROI / saliency-weighted PSNR
# ----------------------------------------------------------------------
def psnr_y(raw_yuv, recon_yuv, w, h):
    """PSNR of the luma plane. Both args are flat I420 uint8."""
    y1 = raw_yuv[:w * h].astype(np.float32)
    y2 = recon_yuv[:w * h].astype(np.float32)
    mse = ((y1 - y2) ** 2).mean()
    if mse < 1e-6:
        return 99.0
    return float(10 * np.log10(255.0 ** 2 / mse))


def saliency_weighted_psnr(raw_yuv, recon_yuv, saliency, w, h):
    """Saliency-weighted PSNR. saliency is (H,W) float in [0,1]."""
    y1 = raw_yuv[:w * h].reshape(h, w).astype(np.float32)
    y2 = recon_yuv[:w * h].reshape(h, w).astype(np.float32)
    wmap = saliency.astype(np.float32)
    wsum = wmap.sum() + 1e-6
    wmse = (((y1 - y2) ** 2) * wmap).sum() / wsum
    if wmse < 1e-6:
        return 99.0
    return float(10 * np.log10(255.0 ** 2 / wmse))


def saliency_per_block(saliency, mb_w, mb_h):
    """Average saliency per macro-block -> (mb_h, mb_w)."""
    h, w = saliency.shape
    bh = h // mb_h
    bw = w // mb_w
    out = np.zeros((mb_h, mb_w), dtype=np.float32)
    for by in range(mb_h):
        for bx in range(mb_w):
            out[by, bx] = saliency[by * bh:(by + 1) * bh, bx * bw:(bx + 1) * bw].mean()
    return out


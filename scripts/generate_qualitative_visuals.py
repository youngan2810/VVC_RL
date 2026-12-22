"""Qualitative Frame & Side-by-Side Video Visualizer for VVC_RL (BDD100K & KITTI).

Read-only visualization generator: runs VVenC (QPA-ON), Saliency ROI-QP, and
frozen WM-MPC-CS on selected showcase clips, captures decoded frames, QG64
importance maps, active 3-axis controls (Delta-QP, Partition, In-Loop Filter),
and YOLOv5n detections, then renders:
  1) Publication-grade 300-DPI 6-panel comparison PNGs with zoomed recovered-car insets.
  2) Side-by-side H.264 MP4 comparison videos (VVenC QPA-ON vs WM-MPC-CS) with HUD.
"""
from dataclasses import asdict
from pathlib import Path
import argparse, json, shutil, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_heldout_test30 import load_frozen_policy, load_test30_ground_truth
from scripts.eval_kitti_zeroshot import discover_kitti_tracking, parse_kitti_sequence_gt, prepare_kitti_yuv
from vvcrl.config import D8_FILT_NAMES, FB, H, Profile, QG_NX, QG_NY, QG_SIZE, W, atomic_json, d8_action_bins, d8_filter_bins_pair, digest, is_d8_wm_v2opt, is_d8_wm_v3, resolve_reward_config
from vvcrl.controls import d8_frame_controls, qg64_ortho_action
from vvcrl.data import open_detector, validation_ap_prediction
from vvcrl.engine import NativeProcess, verify_decode
from vvcrl.importance import load_importance, luma_local_activity_qg64
from vvcrl.locked.data import VideoCatalog
from vvcrl.state import StateBuilder

QUAL_SCHEMA = 'vvc-rl-qualitative/1'


def yuv420_to_rgb(yuv8):
    """Convert flat 8-bit BT.709 TV I420 frame (FB bytes) into (H, W, 3) uint8 RGB."""
    arr = np.asarray(yuv8, dtype=np.uint8).ravel()
    y_sz = W * H
    uv_sz = (W // 2) * (H // 2)
    y = arr[:y_sz].reshape(H, W).astype(np.float32)
    u = arr[y_sz:y_sz + uv_sz].reshape(H // 2, W // 2).astype(np.float32)
    v = arr[y_sz + uv_sz:y_sz + 2 * uv_sz].reshape(H // 2, W // 2).astype(np.float32)
    u = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)
    v = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)
    yc = (y - 16.0) * (255.0 / 219.0)
    uc = (u - 128.0) * (255.0 / 224.0)
    vc = (v - 128.0) * (255.0 / 224.0)
    r = yc + 1.5748 * vc
    g = yc - 0.187324 * uc - 0.468124 * vc
    b = yc + 1.8556 * uc
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)


def match_detections_to_gt(gt_boxes, pred_boxes, conf_thres=0.25, iou_thres=0.50):
    """Greedy confidence-ordered 1-to-1 matching between predictions and GT boxes."""
    gt = np.asarray(gt_boxes, np.float64).reshape(-1, 4) if len(gt_boxes) else np.empty((0, 4))
    pr_raw = np.asarray(pred_boxes, np.float64).reshape(-1, 5) if len(pred_boxes) else np.empty((0, 5))
    keep_raw_idx = np.where(pr_raw[:, 4] >= conf_thres)[0] if len(pr_raw) else np.empty((0,), np.int64)
    if len(keep_raw_idx):
        order = np.argsort(-pr_raw[keep_raw_idx, 4], kind='mergesort')
        keep_raw_idx = keep_raw_idx[order]
    pr = pr_raw[keep_raw_idx] if len(keep_raw_idx) else np.empty((0, 5))

    if len(gt) == 0 and len(pr) == 0:
        return [], [], [], [], 1.0
    if len(gt) == 0:
        return [], [], [], keep_raw_idx.tolist(), 0.0
    if len(pr) == 0:
        return [], list(range(len(gt))), [], [], 0.0

    ix1 = np.maximum(pr[:, None, 0], gt[None, :, 0])
    iy1 = np.maximum(pr[:, None, 1], gt[None, :, 1])
    ix2 = np.minimum(pr[:, None, 2], gt[None, :, 2])
    iy2 = np.minimum(pr[:, None, 3], gt[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    ap = np.maximum(0.0, pr[:, 2] - pr[:, 0]) * np.maximum(0.0, pr[:, 3] - pr[:, 1])
    ag = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    iou = inter / np.maximum(ap[:, None] + ag[None, :] - inter, 1e-12)

    used_gt = set()
    tp_gt, tp_pred, fp_pred = [], [], []
    for pi in range(len(pr)):
        best_g, best_iou = -1, iou_thres - 1e-12
        for gi in range(len(gt)):
            if gi not in used_gt and float(iou[pi, gi]) >= best_iou:
                best_iou = float(iou[pi, gi])
                best_g = gi
        raw_pi = int(keep_raw_idx[pi])
        if best_g >= 0:
            used_gt.add(best_g)
            tp_gt.append(best_g)
            tp_pred.append(raw_pi)
        else:
            fp_pred.append(raw_pi)
    fn_gt = [gi for gi in range(len(gt)) if gi not in used_gt]
    tp, fp, fn = len(tp_gt), len(fp_pred), len(fn_gt)
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 1.0
    return tp_gt, fn_gt, tp_pred, fp_pred, float(f1)


def select_showcase_frame_and_zoom(gt_by_poc, qpa_preds_by_poc, wm_preds_by_poc, width=W, height=H):
    """Select annotated frame maximizing recovered cars (WM vs QPA) and centered zoom box."""
    best_poc = None
    best_score = (-1, -1.0, -1, 0)
    for poc in sorted(gt_by_poc):
        gt_boxes = gt_by_poc[poc]
        if not gt_boxes:
            continue
        q_tp, _, _, _, q_f1 = match_detections_to_gt(gt_boxes, qpa_preds_by_poc.get(poc, []))
        w_tp, _, _, _, w_f1 = match_detections_to_gt(gt_boxes, wm_preds_by_poc.get(poc, []))
        cand = (len(w_tp) - len(q_tp), round(w_f1 - q_f1, 6), len(w_tp), len(gt_boxes))
        if best_poc is None or cand > best_score:
            best_score = cand
            best_poc = int(poc)

    if best_poc is None:
        raise ValueError('No annotated frames with non-empty Car GT boxes available for visualization')

    gt_boxes = gt_by_poc[best_poc]
    _, q_fn, _, _, _ = match_detections_to_gt(gt_boxes, qpa_preds_by_poc.get(best_poc, []))
    w_tp, _, _, _, _ = match_detections_to_gt(gt_boxes, wm_preds_by_poc.get(best_poc, []))
    recovered = sorted(set(q_fn) & set(w_tp))
    cand_indices = recovered or list(range(len(gt_boxes)))

    target_box = max((gt_boxes[i] for i in cand_indices), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    cx = 0.5 * (target_box[0] + target_box[2])
    cy = 0.5 * (target_box[1] + target_box[3])
    bw = max(96.0, min(192.0, (target_box[2] - target_box[0]) * 2.4))
    bh = max(64.0, min(128.0, bw * (float(height) / float(width))))
    x1 = int(np.clip(round(cx - 0.5 * bw), 0, max(0, int(width - round(bw)))))
    y1 = int(np.clip(round(cy - 0.5 * bh), 0, max(0, int(height - round(bh)))))
    x2 = int(min(width, x1 + round(bw)))
    y2 = int(min(height, y1 + round(bh)))
    return best_poc, (x1, y1, x2, y2)


def _draw_detection_panel(ax, rgb, gt_boxes, pred_boxes, zoom_rect, title_str):
    ax.imshow(rgb)
    tp_gt, fn_gt, tp_pred, fp_pred, _ = match_detections_to_gt(gt_boxes, pred_boxes)
    fn_set = set(fn_gt)
    for gi, b in enumerate(gt_boxes):
        if gi in fn_set:
            ax.add_patch(patches.Rectangle(
                (b[0], b[1]), b[2] - b[0], b[3] - b[1],
                linewidth=1.5, edgecolor='#EF4444', facecolor='none', linestyle='--', zorder=3,
            ))
    for pi in fp_pred:
        b = pred_boxes[pi]
        ax.add_patch(patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=1.1, edgecolor='#F59E0B', facecolor='none', linestyle=':', zorder=3,
        ))
    for pi in tp_pred:
        b = pred_boxes[pi]
        ax.add_patch(patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=1.7, edgecolor='#22C55E', facecolor='none', zorder=4,
        ))
    zx1, zy1, zx2, zy2 = zoom_rect
    ax.add_patch(patches.Rectangle(
        (zx1, zy1), zx2 - zx1, zy2 - zy1,
        linewidth=1.3, edgecolor='#38BDF8', facecolor='none', linestyle='-', zorder=5,
    ))
    axins = inset_axes(ax, width='38%', height='38%', loc='upper right', borderpad=0.35)
    axins.imshow(rgb[zy1:zy2, zx1:zx2])
    for gi, b in enumerate(gt_boxes):
        if gi in fn_set:
            axins.add_patch(patches.Rectangle((b[0] - zx1, b[1] - zy1), b[2] - b[0], b[3] - b[1], lw=1.6, ec='#EF4444', fc='none', ls='--'))
    for pi in tp_pred:
        b = pred_boxes[pi]
        axins.add_patch(patches.Rectangle((b[0] - zx1, b[1] - zy1), b[2] - b[0], b[3] - b[1], lw=1.8, ec='#22C55E', fc='none'))
    axins.set_xlim(0, max(1, zx2 - zx1))
    axins.set_ylim(max(1, zy2 - zy1), 0)
    axins.set_xticks([])
    axins.set_yticks([])
    for sp in axins.spines.values():
        sp.set_edgecolor('#38BDF8')
        sp.set_linewidth(1.4)
    ax.set_title(title_str, fontsize=9.1, fontweight='bold', pad=5)
    ax.set_xticks([])
    ax.set_yticks([])
    return len(tp_gt), len(gt_boxes)


def render_qualitative_figure(out_png, title, raw_rgb, gt_boxes, imp_map, qp_map, part_map, filter_label, methods_data, zoom_rect):
    """Render 6-panel qualitative comparison figure (300 DPI PNG) with zoomed car inset."""
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.9), dpi=300)
    fig.suptitle(title, fontsize=11.4, fontweight='bold', color='#0F172A', y=0.985)

    # Top-left: Original + GT
    ax0 = axes[0, 0]
    ax0.imshow(raw_rgb)
    for b in gt_boxes:
        ax0.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], lw=1.6, ec='#22C55E', fc='none'))
    ax0.set_title(f'(a) Ảnh gốc & Ground Truth ({len(gt_boxes)} xe Car)', fontsize=9.2, fontweight='bold', pad=5)
    ax0.set_xticks([])
    ax0.set_yticks([])

    # Top-middle: Detector-Free QG64 Importance Heatmap
    ax1 = axes[0, 1]
    ax1.imshow(raw_rgb, alpha=0.55)
    imp_up = np.repeat(np.repeat(np.asarray(imp_map, np.float32).reshape(QG_NY, QG_NX), QG_SIZE, axis=0), QG_SIZE, axis=1)
    im1 = ax1.imshow(imp_up, cmap='inferno', vmin=0.0, vmax=1.0, alpha=0.58)
    for gx in range(0, W + 1, QG_SIZE):
        ax1.axvline(gx - 0.5, color='white', lw=0.45, alpha=0.55)
    for gy in range(0, H + 1, QG_SIZE):
        ax1.axhline(gy - 0.5, color='white', lw=0.45, alpha=0.55)
    for ry in range(QG_NY):
        for rx in range(QG_NX):
            v = float(imp_map[ry, rx])
            ax1.text(rx * QG_SIZE + 32, ry * QG_SIZE + 32, f'{v:.2f}', ha='center', va='center', fontsize=6.4, color='white', fontweight='bold')
    fig.colorbar(im1, ax=ax1, fraction=0.036, pad=0.02)
    ax1.set_title('(b) ImportanceNetV2QG64 (0% YOLO khi nén)', fontsize=9.2, fontweight='bold', pad=5)
    ax1.set_xticks([])
    ax1.set_yticks([])

    # Top-right: WM-MPC-CS 3-Axis Active Control Map
    ax2 = axes[0, 2]
    ax2.imshow(raw_rgb, alpha=0.55)
    qp_arr = np.asarray(qp_map, np.float32).reshape(QG_NY, QG_NX)
    qp_up = np.repeat(np.repeat(qp_arr, QG_SIZE, axis=0), QG_SIZE, axis=1)
    im2 = ax2.imshow(qp_up, cmap='coolwarm', vmin=-4.0, vmax=6.0, alpha=0.55)
    part_arr = np.asarray(part_map, np.int64).reshape(QG_NY, QG_NX)
    for ry in range(QG_NY):
        for rx in range(QG_NX):
            qv = int(qp_arr[ry, rx])
            pv = int(part_arr[ry, rx])
            ptag = f'P{pv:+d}' if pv != 0 else 'P0'
            if pv < 0:
                ax2.add_patch(patches.Rectangle((rx * QG_SIZE + 2, ry * QG_SIZE + 2), QG_SIZE - 4, QG_SIZE - 4, lw=1.4, ec='#38BDF8', fc='none'))
            elif pv > 0:
                ax2.add_patch(patches.Rectangle((rx * QG_SIZE + 2, ry * QG_SIZE + 2), QG_SIZE - 4, QG_SIZE - 4, lw=1.2, ec='#F97316', fc='none', ls='--'))
            ax2.text(rx * QG_SIZE + 32, ry * QG_SIZE + 32, f'{qv:+d}\n{ptag}', ha='center', va='center', fontsize=6.1, color='#0F172A', fontweight='bold')
    fig.colorbar(im2, ax=ax2, fraction=0.036, pad=0.02)
    ax2.set_title(f'(c) Điều khiển 3 trục WM-MPC ({filter_label})', fontsize=9.2, fontweight='bold', pad=5)
    ax2.set_xticks([])
    ax2.set_yticks([])

    # Bottom row: Decoded frames & detections for 3 methods
    panel_tags = [('(d)', 'qpa', 'VVenC QPA-ON'), ('(e)', 'saliency_roi_qp', 'Saliency ROI-QP'), ('(f)', 'wm_mpc_cs', 'WM-MPC-CS (Đề xuất)')]
    gt_cnt = len(gt_boxes)
    for col, (tag, key, label) in enumerate(panel_tags):
        m = methods_data[key]
        tp_l, _, _, _, f1 = match_detections_to_gt(gt_boxes, m['boxes'])
        t_str = f"{tag} {label} | {m['kbps']:.1f} kbps | Bắt {len(tp_l)}/{gt_cnt} xe (F1={f1*100:.0f}%)"
        _draw_detection_panel(axes[1, col], m['rgb'], gt_boxes, m['boxes'], zoom_rect, t_str)

    fig.text(
        0.5, 0.012,
        'Chú thích: Khung Xanh lá = Phát hiện đúng (TP, IoU>=0.5, conf>=0.25) | Khung Đỏ nét đứt = Xe bị bỏ sót (FN) | Khung Xanh dương = Vùng phóng đại',
        ha='center', fontsize=8.3, color='#334155', fontweight='bold',
    )
    fig.subplots_adjust(left=0.02, right=0.975, top=0.90, bottom=0.055, wspace=0.16, hspace=0.18)
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def build_side_by_side_frame(qpa_rgb, wm_rgb, poc, rate, qpa_info, wm_info, gt_boxes, qpa_boxes, wm_boxes):
    """Build a crisp (380, 960, 3) RGB comparison frame for MP4 defense showcase."""
    hud_h = 60
    canvas = Image.new('RGB', (W * 2, H + hud_h), (15, 23, 42))
    q_img = Image.fromarray(np.asarray(qpa_rgb, np.uint8)).copy()
    w_img = Image.fromarray(np.asarray(wm_rgb, np.uint8)).copy()

    def _annotate(pil_img, boxes):
        draw = ImageDraw.Draw(pil_img)
        _, fn_gt, tp_pred, _fp_pred, f1 = match_detections_to_gt(gt_boxes, boxes)
        for gi in fn_gt:
            x1, y1, x2, y2 = gt_boxes[gi]
            draw.rectangle([x1, y1, x2, y2], outline=(239, 68, 68), width=2)
        for pi in tp_pred:
            x1, y1, x2, y2, _ = boxes[pi]
            draw.rectangle([x1, y1, x2, y2], outline=(34, 197, 94), width=2)
        return len(gt_boxes) - len(fn_gt), f1

    q_tp, q_f1 = _annotate(q_img, qpa_boxes)
    w_tp, w_f1 = _annotate(w_img, wm_boxes)
    canvas.paste(q_img, (0, hud_h))
    canvas.paste(w_img, (W, hud_h))

    hud = ImageDraw.Draw(canvas)
    hud.line([(W, 0), (W, H + hud_h)], fill=(56, 189, 248), width=2)
    gt_n = len(gt_boxes)
    gt_tag = f' | Car TP={q_tp}/{gt_n} (F1={q_f1*100:.0f}%)' if gt_n else ''
    hud.text((12, 10), f"VVenC QPA-ON (Anchor) @ {rate}k | Frame {poc:03d} | {qpa_info['kbps']:.1f} kbps{gt_tag}", fill=(248, 250, 252))
    hud.text((12, 32), 'Green = Detected Car (TP) | Red = Missed Car (FN)', fill=(148, 163, 184))

    w_gt_tag = f' | Car TP={w_tp}/{gt_n} (F1={w_f1*100:.0f}%)' if gt_n else ''
    hud.text((W + 12, 10), f"WM-MPC-CS (Proposed) @ {rate}k | {wm_info['kbps']:.1f} kbps{w_gt_tag}", fill=(56, 189, 248))
    hud.text((W + 12, 32), f"3-Axis Control: {wm_info.get('ctrl_label', '')}", fill=(134, 239, 172))
    return np.asarray(canvas, dtype=np.uint8)


def write_comparison_mp4(ffmpeg_bin, out_mp4, frames_rgb, fps=15):
    """Write list of uniform RGB frames to a clean H.264 YUV420p MP4 clip."""
    if not frames_rgb:
        raise ValueError('No RGB frames supplied for MP4 creation')
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h_out, w_out, ch = frames_rgb[0].shape
    if ch != 3:
        raise ValueError(f'Expected 3-channel RGB frames, got shape {frames_rgb[0].shape}')
    cmd = [
        ffmpeg_bin, '-hide_banner', '-nostdin', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w_out}x{h_out}', '-r', str(int(fps)),
        '-i', '-', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', str(out_p),
    ]
    raw_bytes = b''.join(np.asarray(f, dtype=np.uint8).tobytes() for f in frames_rgb)
    subprocess.run(cmd, input=raw_bytes, check=True, timeout=180)
    return out_p


def _encode_and_capture(method, yuv_path, rate, profile, encoder, decoder, tools_dir, work_dir,
                        detector, device, checkpoint=None, importance_checkpoint=None):
    """Encode a clip and return decoded RGB frames, QG64 maps, filter info, and detections."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    source = Path(yuv_path)
    raw = np.memmap(source, dtype=np.uint8, mode='r', shape=(profile.frames, FB))

    imp_model = None
    model = None
    state_version = None
    reward_config = None
    prices = {}
    if method in ('saliency_roi_qp', 'wm_mpc_cs'):
        imp_model, _ = load_importance(importance_checkpoint, device='cpu')
    if method == 'wm_mpc_cs':
        model, state_version, prices, _ = load_frozen_policy(checkpoint)
        grid = QG_SIZE
        feedback = True
        reward_config = resolve_reward_config(state_version)
        state = StateBuilder(source, None, profile.frames, rate, float(prices.get(str(rate), 1.0)), state_version, reward_config, importance_model=imp_model)
    elif method == 'saliency_roi_qp':
        grid = QG_SIZE
        feedback = False
        state = None
    else:
        grid = 128
        feedback = False
        state = None

    proc = NativeProcess(
        encoder, source, work_dir, profile, rate, feedback=feedback, action_grid=grid,
        **({'enable_filter': True} if method == 'wm_mpc_cs' else {}),
    )
    frame_meta = {}
    try:
        gop_actions = None
        for k in range(profile.frames):
            obs = proc.observation()
            poc = int(obs['poc'])
            t_layer = int(obs['temporal_layer'])
            part_modes = None
            filter_action = None
            ctrl_label = 'QPA Default'
            if method == 'qpa':
                delta = np.zeros(12, np.int64)
                p_imp = np.zeros((QG_NY, QG_NX), np.float32)
            elif method == 'saliency_roi_qp':
                y_prev = raw[poc - 1, :W * H] if poc > 0 else None
                p_imp = imp_model.predict_yuv(raw[poc], y_prev, luma_local_activity_qg64(raw[poc, :W * H]))
                delta = qg64_ortho_action(p_imp, -2, 4, 1.0)
                ctrl_label = 'Static (-2, +4)'
            else:
                x, g = state.build(obs)
                p_imp = np.asarray(x[0], np.float32).reshape(QG_NY, QG_NX)
                if k % profile.gop == 0:
                    out = model.act(x, g, deterministic=True)
                    gop_actions = out['actions']
                delta, part_modes, filter_action = d8_frame_controls(gop_actions, x[0], t_layer, obs['reference'], state_version=state_version)
                roi_b, bg_lo_b, bg_hi_b, pr_b, pb_b, _ = d8_action_bins(state_version)
                fl_lo_b, fl_hi_b = d8_filter_bins_pair(state_version)
                a = gop_actions.tolist()
                if is_d8_wm_v3(state_version):
                    f_code = fl_hi_b[int(a[6])]
                else:
                    is_lo = (t_layer <= 2 and bool(obs['reference'])) if is_d8_wm_v2opt(state_version) else (t_layer == 0)
                    f_code = fl_lo_b[int(a[5])] if is_lo else fl_hi_b[int(a[6])]
                ctrl_label = f"QP({roi_b[a[0]]:+d},{bg_lo_b[a[1]]:+d},{bg_hi_b[a[2]]:+d}) P({pr_b[a[3]]},{pb_b[a[4]]}) {D8_FILT_NAMES[f_code]}"

            step_kw = {}
            if part_modes is not None:
                step_kw['part_modes'] = part_modes
            if filter_action is not None:
                step_kw['filter_action'] = filter_action
            outcome, recon = proc.step(delta, **step_kw)
            yuv8 = np.minimum(255, (recon.astype(np.uint32) + 2) >> 2).astype(np.uint8)
            rgb = yuv420_to_rgb(yuv8)
            boxes = validation_ap_prediction(detector, yuv8)
            frame_meta[poc] = {
                'rgb': rgb,
                'boxes': boxes,
                'imp_map': np.asarray(p_imp, np.float32).reshape(QG_NY, QG_NX),
                'qp_map': np.asarray(delta, np.int64).reshape(QG_NY, QG_NX) if delta.size == QG_NY * QG_NX else np.zeros((QG_NY, QG_NX), np.int64),
                'part_map': np.asarray(part_modes, np.int64).reshape(QG_NY, QG_NX) if part_modes is not None else np.zeros((QG_NY, QG_NX), np.int64),
                'ctrl_label': ctrl_label,
            }
            if state is not None:
                state.advance(obs, delta, outcome)

        enc_res = proc.finish()
        if not verify_decode(work_dir, decoder, profile.frames):
            raise RuntimeError(f'Parity decode failed on {method}@{rate}k')
        return {
            'kbps': float(enc_res['actual_kbps']),
            'bits': int(enc_res['bits']),
            'raw_yuv_frames': raw,
            'frames': frame_meta,
        }
    finally:
        proc.close()
        if state is not None:
            state.close()


def run_qualitative_visuals(args):
    ffmpeg_bin = shutil.which('ffmpeg')
    if not ffmpeg_bin:
        raise RuntimeError('ffmpeg is required to build qualitative visuals and MP4s')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    toolchain = json.loads(Path(args.toolchain).read_text(encoding='utf-8'))
    profile = Profile(frames=args.frames).validate()
    rates = [int(r.strip()) for r in args.rates.split(',') if r.strip()]
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    detector = open_detector(args.tools, device)
    ckpt_sha = digest(args.wm_checkpoint)
    imp_sha = digest(args.wm_importance)

    work_root = out / 'work'
    yuv_cache = out / 'yuv_cache'
    yuv_cache.mkdir(parents=True, exist_ok=True)
    tasks = []

    # Auto-detect BDD100K if present
    bdd_vids = [v.strip() for v in args.bdd_videos.split(',') if v.strip()]
    if bdd_vids:
        try:
            bdd_gt = load_test30_ground_truth(args.input, frames=profile.frames)
            cat = VideoCatalog(args.input, mode='mini', seed=20261111)
            for vid in bdd_vids:
                if vid in bdd_gt:
                    yp = yuv_cache / f'bdd_{vid}_{profile.frames}.yuv'
                    if not yp.is_file():
                        cat.prepare(vid, yp, profile.frames)
                    tasks.append(('bdd100k', vid, yp, {f['poc']: f['boxes'] for f in bdd_gt[vid]['frames']}))
        except Exception as e:
            print('Skip BDD100K qualitative:', e, flush=True)

    # Auto-detect KITTI Tracking if present
    kitti_seqs = [s.strip() for s in args.kitti_seqs.split(',') if s.strip()]
    if kitti_seqs:
        try:
            disc = discover_kitti_tracking(args.input, frames=profile.frames, label_root=args.label_root)
            for idx, sid in enumerate(kitti_seqs):
                if sid in disc:
                    info = disc[sid]
                    with Image.open(info['img_files'][0]) as im:
                        ws, hs = im.size
                    gt = parse_kitti_sequence_gt(info['label_path'], idx, sid, ws, hs, frames=profile.frames, gt_stride=4)
                    yp = yuv_cache / f'kitti_{sid}_{profile.frames}.yuv'
                    prepare_kitti_yuv(info['img_files'], yp, gt['crop_rect'], frames=profile.frames, fps=profile.fps, ffmpeg_bin=ffmpeg_bin)
                    tasks.append(('kitti', sid, yp, {f['poc']: f['boxes'] for f in gt['frames']}))
        except Exception as e:
            print('Skip KITTI qualitative:', e, flush=True)

    if not tasks:
        raise FileNotFoundError(f'No matching BDD100K or KITTI clips found under {args.input}')

    summary = {'schema': QUAL_SCHEMA, 'checkpoint_sha256': ckpt_sha, 'importance_sha256': imp_sha, 'items': []}
    try:
        for ds, cid, yp, gt_by_poc in tasks:
            raw_mm = np.memmap(yp, dtype=np.uint8, mode='r', shape=(profile.frames, FB))
            for rate in rates:
                t0 = time.perf_counter()
                res = {}
                for m in ('qpa', 'saliency_roi_qp', 'wm_mpc_cs'):
                    res[m] = _encode_and_capture(
                        m, yp, rate, profile, toolchain['encoder'], toolchain['decoder'],
                        args.tools, work_root / f'{ds}_{cid}_{rate}_{m}', detector, device,
                        checkpoint=args.wm_checkpoint, importance_checkpoint=args.wm_importance,
                    )
                best_poc, zoom_rect = select_showcase_frame_and_zoom(
                    gt_by_poc,
                    {p: v['boxes'] for p, v in res['qpa']['frames'].items()},
                    {p: v['boxes'] for p, v in res['wm_mpc_cs']['frames'].items()},
                )
                raw_rgb = yuv420_to_rgb(raw_mm[best_poc])
                wm_f = res['wm_mpc_cs']['frames'][best_poc]
                methods_data = {
                    m: {'rgb': res[m]['frames'][best_poc]['rgb'], 'boxes': res[m]['frames'][best_poc]['boxes'], 'kbps': res[m]['kbps']}
                    for m in ('qpa', 'saliency_roi_qp', 'wm_mpc_cs')
                }
                png_path = out / f'qualitative_{ds}_{cid}_{rate}k_poc{best_poc:03d}.png'
                render_qualitative_figure(
                    png_path,
                    f"{ds.upper()} ({cid}) @ {rate} kbps | Frame {best_poc:03d} — QPA-ON vs Saliency ROI-QP vs WM-MPC-CS",
                    raw_rgb, gt_by_poc[best_poc], wm_f['imp_map'], wm_f['qp_map'], wm_f['part_map'], wm_f['ctrl_label'].split()[-1],
                    methods_data, zoom_rect,
                )

                sbs_frames = []
                for poc in range(0, profile.frames, 2):
                    gt_b = gt_by_poc.get(poc, [])
                    wm_meta = res['wm_mpc_cs']['frames'][poc]
                    sbs_frames.append(build_side_by_side_frame(
                        res['qpa']['frames'][poc]['rgb'], wm_meta['rgb'],
                        poc, rate, res['qpa'], {**res['wm_mpc_cs'], 'ctrl_label': wm_meta['ctrl_label']}, gt_b,
                        res['qpa']['frames'][poc]['boxes'], wm_meta['boxes'],
                    ))
                mp4_path = out / f'compare_{ds}_{cid}_{rate}k.mp4'
                write_comparison_mp4(ffmpeg_bin, mp4_path, sbs_frames, fps=15)
                shutil.rmtree(work_root, ignore_errors=True)
                rec = {
                    'dataset': ds, 'clip_id': cid, 'rate': rate, 'showcase_poc': best_poc,
                    'zoom_rect': list(zoom_rect), 'qpa_kbps': res['qpa']['kbps'], 'wm_kbps': res['wm_mpc_cs']['kbps'],
                    'png': png_path.name, 'mp4': mp4_path.name, 'elapsed_s': round(time.perf_counter() - t0, 1),
                }
                summary['items'].append(rec)
                print('QUAL_READY:', json.dumps(rec), flush=True)
    finally:
        if hasattr(detector, 'close'):
            detector.close()

    atomic_json(out / 'QUALITATIVE_SUMMARY.json', summary)
    print('QUALITATIVE_COMPLETE:', out / 'QUALITATIVE_SUMMARY.json', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Generate qualitative frame figures and side-by-side MP4 demos')
    ap.add_argument('--output', required=True)
    ap.add_argument('--toolchain', required=True)
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--label-root', default=None)
    ap.add_argument('--tools', default='/kaggle/working/vvc_rl_tools')
    ap.add_argument('--wm-checkpoint', required=True)
    ap.add_argument('--wm-importance', required=True)
    ap.add_argument('--bdd-videos', default='020fb8c8-9a194dc3,017e2d3b-acac71ff')
    ap.add_argument('--kitti-seqs', default='0010,0007')
    ap.add_argument('--rates', default='50,80')
    ap.add_argument('--frames', type=int, default=256)
    run_qualitative_visuals(ap.parse_args())


if __name__ == '__main__':
    main()

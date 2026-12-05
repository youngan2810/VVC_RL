# D5 — Detector-Free QG64 Temporal-Aware VVC-RL (`research/d5-qg64-detector-free`)

## 1. Motivation & Thesis Contribution

Historical D4 (`d4-budget-value-v1` + `task-budget-v5-online-gt-ap50-95`) improved over vanilla `VVenC/QPA` (`-8.33%` BD-rate / `+0.24 pp` BD-mAP50:95 on Test30), yet remained within `+0.69%` BD-rate of the fixed heuristic `(ROI=0, BG=+1)` due to four structural bottlenecks:

1. **Coarse spatial control & narrow QP ceiling:** `CTU=128` on `480×320` produces only `3×4 = 12` blocks (making ROI cover ~65% of the frame), and clamping residuals to `[-2, +2]` across 2 binary factors leaves minimal room for adaptive RL over the best constant pair.
2. **No reward for bitrate savings below cap:** `max(0, bits - cap)` gives zero incentive to lower bitrate below QPA at equal mAP.
3. **2-clip terminal-only variance:** Computing one terminal GT AP per 256-frame clip yields only 2 independent task signals per PPO update.
4. **Encoder-side detector dependency:** Feeding source-frame YOLOv5n boxes to the Actor at inference departs from the detector-free premise of RL-RC-DoT.

**D5 (`d5-qg64-detector-free-v1`)** addresses all four simultaneously while preserving 100% backward compatibility with all legacy/C/D0–D4 variants:

| Dimension | D4 (Historical) | **D5 (Proposed)** |
| :--- | :--- | :--- |
| **Native Action Grid** | `CTU=128` (`3×4 = 12`), `ΔQP ∈ [-2, +2]` | **`QG=64` (`5×8 = 40`), `ΔQP ∈ [-4, +6]`** (`MaxCuDQPSubdiv=2` native) |
| **Actor Inference Input** | Requires source-frame YOLOv5n boxes | **100% Detector-Free** (`ImportanceNet` ~18K params, `<0.5 ms/frame` on downsampled Y + VVenC QPA stats) |
| **Policy Action Space** | 2 binary factors `(ROI, BG)` in `[-2, +2]` | **3 structured temporal-aware factors** `(Δ_base ∈ [-2..+3], Δ_roi ∈ [-4..+1], Δ_bg ∈ [0..+6])` mapped smoothly via soft `p_imp (5×8)` |
| **Reward (`v6`)** | Terminal-only clip GT AP, no spare-bit reward | **Dense per-GOP32 GT Multi-IoU F1 (`0.50:0.05:0.95`)** + **asymmetric rate-saving (`α=0.08`)** + progressive cap penalty + D4 analytic Value Decomposition |
| **Batch / Credit** | 2 clips/update, `λ=1.0` | Configurable `--clips-per-update 4` (or `2`), dense `λ=0.95` |

---

## 2. Mathematical Formulation

### Stage 1: Lightweight Detector-Free Importance Predictor (`ImportanceNet`)
- Input: downsampled luma pair `(Y_t/255, |Y_t - Y_{t-1}|/219)` at `80×120` + VVenC `qp/63` and normalized `activity` projected onto `5×8`.
- Output: soft spatial importance map $p_{\text{imp}} \in (0, 1)^{5\times 8}$.
- Trained strictly on the locked **16 Train videos** with authenticated `mot_labels.parquet` GT boxes (weighted BCE + Dice loss with small-car upweighting); Val4 selects checkpoint; Test is never touched.

### Stage 2: Structured 3-Factor QG64 Residual Mapping
At every coded picture $k$ (given `temporal_layer`, `reference`, `slice_qp`, `budget_pressure`, `headroom`, feedback winning QP, and `p_imp`):
$$\Delta\text{QP}_{i,j} = \text{clip}\Big(\text{round}\big(\Delta_{\text{base}} + p_{\text{imp}}(i,j)\cdot \Delta_{\text{roi}} + (1 - p_{\text{imp}}(i,j))\cdot \Delta_{\text{bg}}\big),\; -4,\; +6\Big)$$

### Reward V6 (`task-budget-v6-gop-gt-rate`)
Telescopes exactly (`identity error < 1e-10`) to the clip objective:
$$J_{\text{clip}} = \big(\bar{U}_{\text{GT-mIoU}} - \bar{U}_{\text{GT-mIoU}}^{\text{QPA}}\big) - \alpha_{\text{save}}\cdot \frac{\text{bits} - \text{bits}_{\text{QPA}}}{\text{budget}} - \text{price}\cdot \max\left(0,\frac{\text{bits} - \text{cap}}{\text{budget}}\right)$$
- Per-GOP task rewards are emitted at every GOP32 boundary (`k = 31, 63, ..., 255`), giving **8 dense GT-aligned task signals per clip**.
- Per-picture bit rewards combine `-α_save * (bits - anchor_bits) / budget` with the telescoping online cap potential (paired with D4's analytic `value_budget_offset`).

---

## 3. Recommended Kaggle Workflow (4 Stages)

### Stage 0: Build Native VVenC (with updated `VvcRlSession.h`) + Zero-Train Headroom Probe (~45 min)
```bash
python scripts/setup_kaggle.py --tools /kaggle/working/vvc_rl_tools --jobs 2
python -m vvcrl headroom-probe \
  --output /kaggle/working/d5_headroom \
  --toolchain /kaggle/working/vvc_rl_tools/TOOLCHAIN.json \
  --input /kaggle/input --tools /kaggle/working/vvc_rl_tools \
  --max-diagnostic-encodes 100
```

### Stage 1: Train Detector-Free `ImportanceNet` (~5 min GPU)
```bash
python -m vvcrl train-importance \
  --output /kaggle/working/d5_importance \
  --input /kaggle/input --frames 256 --importance-epochs 30 --device cuda:0
```
*(Optional: re-run `headroom-probe` passing `--importance-checkpoint /kaggle/working/d5_importance/importance.pt` to measure zero-shot detector-free QG64 performance before any RL training!)*

### Stage 2: D5 Preflight + Closed-Loop RL Training
```bash
python -m vvcrl preflight \
  --output /kaggle/working/d5_preflight \
  --toolchain /kaggle/working/vvc_rl_tools/TOOLCHAIN.json \
  --input /kaggle/input --tools /kaggle/working/vvc_rl_tools \
  --state-version d5-qg64-detector-free-v1 \
  --importance-checkpoint /kaggle/working/d5_importance/importance.pt \
  --clips-per-update 4

python -m vvcrl train-mini \
  --output /kaggle/working/d5_train \
  --toolchain /kaggle/working/vvc_rl_tools/TOOLCHAIN.json \
  --input /kaggle/input --tools /kaggle/working/vvc_rl_tools \
  --preflight /kaggle/working/d5_preflight \
  --state-version d5-qg64-detector-free-v1 \
  --importance-checkpoint /kaggle/working/d5_importance/importance.pt \
  --clips-per-update 4 --updates 20 --val-every 5 --start-mini-training
```

### Stage 3: Validation Comparison vs QPA & Fixed QG64 Controls
```bash
python -m vvcrl diagnose \
  --output /kaggle/working/d5_diagnose \
  --toolchain /kaggle/working/vvc_rl_tools/TOOLCHAIN.json \
  --input /kaggle/input --tools /kaggle/working/vvc_rl_tools \
  --preflight /kaggle/working/d5_preflight \
  --resume /kaggle/working/d5_train/checkpoints/best_validation.pt \
  --state-version d5-qg64-detector-free-v1 \
  --importance-checkpoint /kaggle/working/d5_importance/importance.pt \
  --clips-per-update 4 --max-diagnostic-encodes 120
```

# RL-RC-DoT: independent paper-aligned H264 reproduction

This directory is a separate H264/x264 vs H264+RL experiment. It does not use
VVC, D4 rewards, GT-mAP, BD-mAP or VVC model selection. It is NOT the authors'
implementation/checkpoint and no paper-level performance is claimed.

Based on Puiching-Memory/RL-RC-DoT at
`04b4f5acc264a78e8abbc1dd622edcf67ae8636d`.
Reference: Gadot et al., arXiv:2501.12216v2 (21 pages), local PDF SHA256
`ac8f22d45ab50de85a7cf2081d106b8544b5d3933bd0254441787a918fdd973e`.

## Paper-defined elements

* x264 medium, lookahead 10, 480x320, 16x16 MBs, target range 50-200 kbps.
* Figure 7 + Appendix 7.1.2 + empirical V3/V4 ablation (Schema `/5`): per-MB
  lookahead maps `(energy, intra_cost, propagate_cost, inv_qscale)` with
  `log1p + per-frame z-score` -> three compact Conv/ReLU layers (`3x3 / 4x4 / 3x3`,
  stride 1) -> spatial FC128/LayerNorm/ReLU -> concatenate global statistics ->
  shared FC64/LayerNorm/Tanh -> SB3 default `MultiInputPolicy` heads (`pi=[64,64]`,
  `vf=[64,64]`, `Box(-10, 10)` on `5x7` grid with smooth env `tanh`, `±10` QP
  delta, bilinear upsampling to `20x30`) plus two-FC macro-block reward head.
* Reward (Paper Sec. 5.1 *"true positives divided by total positives"*):
  `-|log(cumulative_average_kbps/target)| + 20 * (TP / #raw_boxes)` (= Recall).
  Raw-frame detector outputs are pseudo-GT. No human GT is used. This matches
  Paper Table 1's vanilla `x264` baseline parity (`0.25/0.47` vs paper
  `0.22/0.45` at 50 kbps; `0.66/0.73` vs paper `0.66/0.81` at 200 kbps) and
  eliminates the `TP/#pred` precision-hacking loophole (blurring hard cars to
  score `1/1 = 1.0` at the expense of PSNR).
* Plain per-block auxiliary MSE with coefficient 0.1 over `raw_boxes` (local
  `TP / #raw` per overlapped macro-block); no positive-target weighting.
* Pinned SB3 PPO base: LR 3e-4, 2048 steps/env, 10 epochs, clip 0.2, gamma .99,
  GAE .95, `net_arch=dict(pi=[64,64], vf=[64,64])`, default `--batch-size 128`
  and `--target-kl 0.30` (allows full epochs across 35 continuous dims while
  preventing post-2.5M KL explosions; `--target-kl 0` disables). Optional CLI
  overrides (`--lr`, `--batch-size`, `--target-kl`), `--seed-cache-from` (safe
  cache reuse across schema generations with zero weight transfer), and
  warm-continuation (`--continue-from <checkpoint.zip>` into a fresh `--out`
  directory with a fresh Adam optimizer while strictly verifying identical
  codec/env/policy/PPO/detector/dataset bindings and recording `continued_from`
  provenance in `RUN_BINDING.json`) are always declared in `RUN_BINDING.json`.
  Training wraps reward-only `VecNormalize(norm_obs=False, norm_reward=True,
  clip_reward=10.0, gamma=0.99)` to keep return scale O(1) while preserving
  exact `lambda=20` and leaving inference unaffected (`norm_obs=False`).
  The historical SB3 version is unknown; our chosen version is 2.7.1, not asserted
  to be the authors' version.
* Formal budget: 8 environments, 20 million picture decisions. Session limits
  stop between complete updates without changing that global horizon.

## Correctness changes from the third-party source

The original Python step fed one input frame even when x264 emitted no picture.
Its initial observations were zeros, and multiple delayed-picture rewards were
summed into the last step; only the last auxiliary target survived that flush.
This branch pauses at the native pre-MB-coding hook AFTER frame RC has selected
QP. A Python worker supplies the analysed picture's state, waits for its action,
then returns exactly its encoded outcome. Flush pictures receive their own
decisions and transitions. No dummy policy actions or repeated PPO transitions.
Raw future GT/detection/outcomes never enter the decision state. Normal encoder
lookahead remains available. The bridge is our implementation, not an author patch.

`next_qp` now reads x264's actual selected frame QP, not last-QP-by-type.
Selected complexity now reads `fdec->i_satd`, populated by x264 RC analysis;
`fenc->i_satd` was never populated on the tested path. No extra RC analysis is run.
`rlxd_open` now keeps `i_log_level = X264_LOG_INFO` with a silent `pf_log`
callback so x264 natively computes both `b_psnr` and `b_ssim` (x264 silently
disabled both whenever `i_log_level < X264_LOG_INFO`, leaving `g9/ssim == 0`).
`intra_cost` reads true intra cost, not inter cost. Energy calls x264's native
AC-energy routine and restores the frame pixel statistics it temporarily touches.
The energy interpretation is declared; the paper does not identify its exact C field.
The native baseline bypasses action overwrite, retaining AQ/MB-tree.
Packets use actual NAL length, not the ctypes buffer capacity.

Every new formal evaluation checks bitstream size and decodes all pictures using
independent FFmpeg, requiring byte equality with native reconstruction.
Native x264 and RL use identical encoder settings, detector and metric functions.
Existing VVC/upstream checkpoints are rejected by schema/source bindings.
Native hook ownership is thread-local, so a paused training encoder cannot be
rebound by a validation encoder on another pump thread.
Model + optimizer are saved at complete update boundaries; hashes and selection
state accompany each checkpoint. Resume needs the full run directory and matching
source/runtime/data/binary; encoder episodes restart, so it is not bit-exact with
an uninterrupted run. Logs use a new session directory rather than overwriting.

## Declared choices / missing author details

These are NOT claimed to match unpublished settings:

| Choice in this branch | Author detail still needed |
| --- | --- |
| x264 `0480cb0`, no B frames, one encoder thread, ABR, 8-bit I420, 30 fps | Revision, full parameter dump, threading and reordering |
| Action `5x7` grid, SB3 default Gaussian in `Box(-10, 10)` + smooth env `tanh`, `±10` QP delta (`--max-qp-delta`), bilinear upsampling to `20x30`; conv widths `16/32/16` (`3x3/4x4/3x3`), spatial FC128+LN, shared FC64+LN+Tanh | Exact QP-delta multiplier (`max_qp_delta`), exact hidden channel widths, and policy distribution head |
| Legacy YOLOv5 v7.0 `915bbf2`, public yolov5n.pt SHA `4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3`, conf .25, NMS .45, input640/maxDet300 | Exact detector revision/weights/thresholds/preprocessing |
| FFmpeg converts from input matrix/range metadata to BT.601 limited I420; detector RGB expands limited range consistently | Exact author colour/scaling settings; unspecified input metadata still uses FFmpeg's fallback |
| Native AC energy, `i_intra_cost`, `i_propagate_cost`, `i_inv_qscale_factor` with `log1p + per-frame z-score` (keeps all 4 channels at `std ~ 1` regardless of C-level scale); `log1p(ordinal)/8`, cumulative bits/whole-clip target budget, `log1p(SATD/MB)/8`; fractional progress retained separately | Exact C-level lookahead field scaling and global feature transforms |
| IoU .5 greedy one-to-one box matching; task reward `TP / #raw_boxes` (Paper Sec. 5.1 *"true positives divided by total positives"*); assign local `TP / #raw` to all MBs overlapped by each raw box; empty block=0, empty/empty frame=1 | Block attribution and empty-case conventions |
| Per-video micro P/R, mean frame PSNR; upstream linear log-rate BD helper, report valid/NA counts | Exact aggregation/interpolator and treatment of nonmonotonic curves |
| SB3 default `pi=[64,64]` / `vf=[64,64]` heads + two-FC auxiliary head on the shared latent; reward-only `VecNormalize` during training; evaluation Gaussian mean/mode (`deterministic=True`); minimum finite mean Val Recall (`TP/#raw`) BD-rate over every available Val video | Head depth/width, return scaling, inference and checkpoint-selection protocol |
| Full streams, uniform per-episode integer bitrate50..200, seed0, five evaluation targets50/80/120/160/200 | Frame windows, sampling, exact rate knots and seeds |

Both Recall (`TP/#raw`, Paper Sec. 5.1 training objective) and Precision
(`TP/#pred`) BD-rates vs native x264 are reported alongside PSNR and actual
bitrate. A paper-like saving is an observed outcome, never an acceptance rule
or tuning target. NA cases and nonmonotonic curves are disclosed.
Do not change these choices based on Test outcomes.

## Audit corrections before training (Schema `/3`, `/4` & `/5`)

Schema `/5` combines the empirically validated V3 representation/action core
with the Paper Sec. 5.1 reward-definition fix (strictly rejecting `/1`–`/4`
checkpoints while reusing verified `librlxd.so`, `raw_det_cache`, and baseline
`eval_cache` via `--seed-cache-from`):

* **Reward alignment (`r_task = TP / #raw_boxes`):** Controlled comparison of
  our vanilla `x264` baseline on 30 strictly unseen BDD100K streams (`50 kbps`:
  `P = 0.47, R = 0.25`; `200 kbps`: `P = 0.73, R = 0.66`) against Paper Table 1
  (`50 kbps`: `P = 0.22, R = 0.45`; `200 kbps`: `P = 0.66, R = 0.81`) and Paper
  Sec. 5.1 (*"true positives divided by total positives"*) showed that the
  paper's training reward is `TP / #raw_boxes` (= Recall). Optimizing `TP/#pred`
  in V3/V4 allowed blurring hard cars to keep `1/1 = 1.0` (hurting PSNR-BD to
  `+13.6%`); Schema `/5` optimizes `TP / #raw_boxes` directly and aligns
  `detection_reward_per_block` over `raw_boxes` and Validation checkpoint
  selection on `Recall BD-rate`.
* **Restored proven V3 core after V3 vs V4 ablation:** In a 3.59M-step Kaggle
  ablation, V4's raw `[0, 5000]/5000` clip saturated our C-level `ac_energy_mb`
  (up to `50,000`) while drowning `i_inv_qscale_factor` (`~100–400`, `std` 12×
  smaller), and `TanhMeanMultiInputPolicy` + `Box(-1, 1)` hard clipping drove
  `clip_fraction` to `55–62%` (peak Val P-BD only `-3.19%` vs V3 `-8.86%`).
  Schema `/5` restores V3's balanced `log1p + z-score` per-MB features,
  `5x7` bilinear grid, smooth env `tanh` with SB3 default `"MultiInputPolicy"`,
  `max_qp_delta = 10.0`, and stabilized PPO defaults (`batch_size = 128`,
  `target_kl = 0.30`).

Schema `/3` intentionally rejects checkpoints/preflight from `/1` and `/2` after
diagnosing two fatal bugs in the real 2-update Kaggle `/2` run:

1. **100% shared-trunk `FC64 + Tanh` saturation by Update 2:** With unnormalized
   returns (~1,000, `value_loss ~ 48,000`), `net_arch=[]` (linear critic directly
   on `FC64 + Tanh`) and an unnormalized 17,632-input `spatial_fc`, Update 1 sent
   `weighted_value_shared_norm = 9,360` into `FC64 + Tanh`, pinning 64/64 latent
   units to `±1.000000` (`tanh'(z) ~ 0`, `policy_shared_norm = 9.3e-8`,
   `weighted_auxiliary_shared_norm = 1.6e-9`). Schema `/3` fixes all three
   compounding causes while staying faithful to Paper Appendix 7.1.2 & 7.7:
   * Restores SB3 PPO default distinct MLP heads `net_arch={"pi":[64,64],"vf":[64,64]}`.
   * Uses compact CNN widths `16/32/16` + `LayerNorm` before `ReLU`/`Tanh` + ortho init.
   * Wraps training with reward-only `VecNormalize(norm_obs=False, norm_reward=True)`
     (persisted inside checkpoints via `paper_vecnorm`; inference unchanged).
   * Scales `g1` and `g15` by `/8` so all 16 global features sit in `[-1, ~1.2]`.
2. **Dead `g9` (`SSIM == 0.0`) feature:** `x264` disabled both `b_psnr` and
   `b_ssim` because `rlxd_open` set `i_log_level = X264_LOG_ERROR`. Schema `/3`
   uses `X264_LOG_INFO` with a no-op log callback `rlxd_log_noop`.
3. **Dense block-level auxiliary precision & faster runtime:** `detection_reward_per_block`
   attributes each predicted box to all macro-blocks it overlaps (Sec. 5.1).
   `train.py` shares a disk `raw_det_cache` across all 8 workers and resumes,
   supports optional `--yuv-cache-dir` (e.g. `/tmp/yuv_cache`), and `build_native.py`
   enables `nasm` ASM automatically on Linux when `nasm` is installed.

Evaluation disables the environment's discarded reward computation: raw and
reconstructed images are detected once each, or only recon is detected when
the raw cache is available. Training retains both required inputs and memoizes
raw detections by exact I420-content SHA in memory and in a shared per-run disk
cache. Reconstruction detections are never reused as raw labels.

Each rollout logs task/budget/action/cache statistics, min/max/std of all 16
global features, and std of all 4 per-MB channels. Each update records weighted
policy/value/auxiliary shared gradient norms, cosine alignment, and
`train/latent_tanh_sat_frac` / `train/latent_std` on its FIRST minibatch before
clipping, without altering optimizer state or the PPO step.

Evaluation points additionally expose `abs(actual_kbps/target_kbps - 1)` and
that quantity times 1000. This definition is explicit; identical aggregation
to the paper's bit-rate error tables is not asserted.

## Dataset identity

`data/bdd100k_streams.json` is the upstream transcription of Appendix Tables10-12.
Train has 65 unique IDs. The PDF Test table has 100 entries but 98 unique IDs:
`cdc05b0a-3bb83a9c` and `cd3dab20-1b3e564e` each repeat. We keep the 98 unique
IDs and never invent replacements. The PDF Val ID `00d15d58-9197cde54` differs
from the upstream transcription `00d15d58-9197cde5`; ask the authors to resolve it.
Missing Val data blocks training unless `--allow-incomplete-val` explicitly
declares it; identities/hashes/missing IDs are recorded. Test is never used in
training or model selection. Using 6 Val streams or 98 unique Test streams must
not be reported as having confirmed the authors' complete split.

## Linux/Kaggle setup

Work inside this directory (not the parent VVC root). Install a compatible
PyTorch/CUDA wheel for T4, then `python -m pip install -r requirements.txt`.
The declared package set is a reproducible choice, not the paper's environment.
Require gcc, make, git, FFmpeg and libavutil/libswscale development packages.

```bash
python scripts/build_native.py --jobs 2
git clone https://github.com/ultralytics/yolov5.git third_party/yolov5
git -C third_party/yolov5 checkout --detach 915bbf294bb74c859f0b41f1c23bc395014ea679
```

Obtain the public `yolov5n.pt` from the Ultralytics v7.0 release. The loader
requires the hash above; no fallback to yolov5nu, automatic weight replacement,
or silent CPU fallback. Loading legacy pickle is scoped to the verified file.

```bash
python scripts/preflight.py --detector-repo third_party/yolov5 \
  --detector-weights /path/yolov5n.pt --device cuda:0 \
  --output /kaggle/working/h264_preflight.json
python src/train.py --data /path/bdd100k --detector-repo third_party/yolov5 \
  --detector-weights /path/yolov5n.pt --preflight /kaggle/working/h264_preflight.json \
  --out /kaggle/working/h264_paper_run --device cuda:0 \
  --env-devices cuda:0 cuda:1 --session-updates 2
```

This starts a fresh paper-profile run with 8 environments and a fixed20M global
horizon, stopping after TWO complete updates for review. It does not request an
unbounded training launch from Codex. Add `--allow-incomplete-val` only if the
recorded missing validation IDs are intentionally accepted. Resume with the same
arguments and `--resume /kaggle/working/h264_paper_run/latest.zip`; keep the full
run directory. Old third-party checkpoints cannot resume this changed model.

After Validation-based model selection, evaluate the paper split (no VVC inputs):

```bash
python src/evaluate.py --data /path/bdd100k/test --model /path/run/best_validation.zip \
  --detector-repo third_party/yolov5 --detector-weights /path/yolov5n.pt \
  --device cuda:0 --out /kaggle/working/h264_paper_test
```

## Verification / limits

Run `python -m unittest discover -s tests -v`. Without the native library,
native tests are explicitly skipped, never counted as native PASS. Preflight
requires a built library and performs real encode/decode plus actual detector
inference. Tests include late-picture impulses, exact QP-map alignment, every
picture's reward/auxiliary target, total bytes, independent decode, model replay,
CPU optimizer flow, compatible reload and incompatible/corrupt checkpoint rejection.
No long RL training or detector/GPU experiment has been performed during this
source-edit task. Consult the final handoff for the actual executed local tests.

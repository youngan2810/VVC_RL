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
* Figure 7 + direct author guidance (Schema `/4`): per-MB lookahead maps
  `(energy, inv_qscale, intra_cost, propagate_cost)` clipped to `[0, 5000]` and
  scaled to `[0, 1]` -> three compact Conv/ReLU layers (`3x3 / 4x4 / 3x3`,
  stride 1) -> spatial FC128/LayerNorm/ReLU -> concatenate global statistics ->
  shared FC64/LayerNorm/Tanh -> three distinct FC networks: actor `pi=[64,64]`
  with `Tanh`-bounded mean in `(-1, 1)` + learned `log_std` (`4x6` coarse grid,
  coarsening factor 5, bicubic upsampling to `20x30`, default `±8` QP delta),
  critic `vf=[64,64]`, and two-FC macro-block reward head (Appendix 7.1.2).
* Reward: `-|log(cumulative_average_kbps/target)| + 20 * Precision`.
  Raw-frame detector outputs are pseudo-GT. No human GT is used.
* Plain per-block auxiliary MSE with coefficient 0.1; no positive-target weighting.
* Pinned SB3 PPO defaults: LR 3e-4, 2048 steps/env, batch 64, 10 epochs,
  clip 0.2, gamma .99, GAE .95, `net_arch=dict(pi=[64,64], vf=[64,64])`, no KL
  early-stop or LR schedule by default. Optional explicit CLI overrides
  (`--lr`, `--batch-size`, `--target-kl`) and warm-continuation
  (`--continue-from <checkpoint.zip>` into a fresh `--out` directory with a
  fresh Adam optimizer while strictly verifying identical codec/env/policy/PPO/
  detector/dataset bindings and recording `continued_from` provenance in
  `RUN_BINDING.json`) are supported for post-convergence PPO stabilization and
  are always declared in `RUN_BINDING.json`. Training wraps reward-only
  `VecNormalize(norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)`
  to keep return scale O(1) while preserving exact `lambda=20` and leaving
  inference unaffected (`norm_obs=False`).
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
| Action `4x6` (coarsening factor 5 per author guidance), actor `Tanh` mean in `(-1, 1)` + learned std, `±8` QP delta (`--max-qp-delta`), bicubic upsampling; conv widths `16/32/16` (`3x3/4x4/3x3`), spatial FC128+LN, shared FC64+LN+Tanh | Exact QP-delta multiplier (`max_qp_delta`) and exact hidden channel widths |
| Legacy YOLOv5 v7.0 `915bbf2`, public yolov5n.pt SHA `4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3`, conf .25, NMS .45, input640/maxDet300 | Exact detector revision/weights/thresholds/preprocessing |
| FFmpeg converts from input matrix/range metadata to BT.601 limited I420; detector RGB expands limited range consistently | Exact author colour/scaling settings; unspecified input metadata still uses FFmpeg's fallback |
| Native AC energy, `i_inv_qscale_factor`, `i_intra_cost`, `i_propagate_cost` clipped to `[0, 5000]` and scaled to `[0, 1]` (per author guidance); `log1p(ordinal)/8`, cumulative bits/whole-clip target budget, `log1p(SATD/MB)/8`; fractional progress retained separately | Exact C-level lookahead field scaling and global feature transforms |
| IoU .5 greedy one-to-one box matching; assign local precision to all MBs overlapped by each predicted box; empty block=0, empty/empty frame Precision=1 | Block attribution and empty-case conventions |
| Per-video micro P/R, mean frame PSNR; upstream linear log-rate BD helper, report valid/NA counts | Exact aggregation/interpolator and treatment of nonmonotonic curves |
| SB3 default `pi=[64,64]` / `vf=[64,64]` heads + two-FC auxiliary head on the shared latent; reward-only `VecNormalize` during training; evaluation Gaussian mean/mode (`deterministic=True`); minimum finite mean Val Precision BD over every available Val video | Head depth/width, return scaling, inference and checkpoint-selection protocol |
| Full streams, uniform per-episode integer bitrate50..200, seed0, five evaluation targets50/80/120/160/200 | Frame windows, sampling, exact rate knots and seeds |

The primary metric is Precision BD-rate vs native x264, accompanied by Recall,
PSNR and actual bitrate. A paper-like saving is an observed outcome, never an
acceptance rule or tuning target. NA cases and nonmonotonic curves are disclosed.
Do not change these choices based on Test outcomes.

## Audit corrections before training (Schema `/3` & Schema `/4`)

Schema `/4` incorporates direct author reproduction guidance on top of Schema `/3`
while strictly rejecting checkpoints from `/1`, `/2`, and `/3`:

* **Per-MB lookahead normalization:** Clips `(energy, inv_qscale, intra_cost,
  propagate_cost)` to `[0, 5000]` and scales to `[0, 1]` (replacing V3's
  per-frame z-score, which discarded cross-frame scene complexity contrast).
* **Action space & interpolation:** Uses coarsening factor 5 (`4x6 = 24` dims on
  the `20x30` MB grid) with bicubic upsampling (`cv2.INTER_CUBIC`), `Tanh`-bounded
  actor mean (`TanhMeanMultiInputPolicy`) + learned `log_std` inside `Box(-1, 1)`,
  and default `--max-qp-delta 8.0` (avoiding V3's `±12` PSNR degradation and
  unbounded-mean saturation drift).
* **CNN kernel order & PPO stability:** Sets conv kernels to `3x3 / 4x4 / 3x3`
  (preserving LayerNorm + orthogonal init + reward-only `VecNormalize`), defaults
  to `--batch-size 256 --target-kl 0.05` (preventing V3's post-2.56M KL explosion
  from step 0), and supports `--seed-cache-from` to safely reuse verified
  `raw_det_cache` and baseline `eval_cache` across clean fresh V4 runs without
  ever loading V3 weights.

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

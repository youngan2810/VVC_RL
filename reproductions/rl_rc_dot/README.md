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
* Figure 7: three Conv/ReLU layers -> spatial FC/ReLU -> concatenate global
  statistics -> shared FC64/Tanh -> diagonal-Gaussian policy/value/reward heads.
* Reward: `-|log(cumulative_average_kbps/target)| + 20 * Precision`.
  Raw-frame detector outputs are pseudo-GT. No human GT is used.
* Plain per-block auxiliary MSE with coefficient 0.1; no positive-target weighting.
* Pinned SB3 PPO defaults: LR 3e-4, 2048 steps/env, batch 64, 10 epochs,
  clip 0.2, gamma .99, GAE .95, no KL early-stop or LR schedule.
  No VecNormalize reward wrapper. The historical SB3 version is unknown;
  our chosen version is 2.7.1, not asserted to be the authors' version.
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
| Action 5x7, tanh x12, bilinear interpolation; conv widths 16/32/32, spatial FC128 | Exact action range/resolution/transformation and all hidden dimensions |
| Legacy YOLOv5 v7.0 `915bbf2`, public yolov5n.pt SHA `4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3`, conf .25, NMS .45, input640/maxDet300 | Exact detector revision/weights/thresholds/preprocessing |
| FFmpeg converts from input matrix/range metadata to BT.601 limited I420; detector RGB expands limited range consistently | Exact author colour/scaling settings; unspecified input metadata still uses FFmpeg's fallback |
| Native AC energy; per-MB z-score; log1p picture ordinal, cumulative bits/whole-clip target budget, SATD/MB; fractional progress retained separately | Feature definitions, normalization and time convention |
| IoU .5 greedy one-to-one box matching; assign local precision by prediction centre; empty block=0, empty/empty frame Precision=1 | Block attribution and empty-case conventions |
| Per-video micro P/R, mean frame PSNR; upstream linear log-rate BD helper, report valid/NA counts | Exact aggregation/interpolator and treatment of nonmonotonic curves |
| Linear actor/critic heads on the shared latent, two-FC auxiliary head; evaluation Gaussian mean/mode (`deterministic=True`); minimum finite mean Val Precision BD over every available Val video | Head depth/width, inference and checkpoint-selection protocol |
| Full streams, uniform per-episode integer bitrate50..200, seed0, five evaluation targets50/80/120/160/200 | Frame windows, sampling, exact rate knots and seeds |

The primary metric is Precision BD-rate vs native x264, accompanied by Recall,
PSNR and actual bitrate. A paper-like saving is an observed outcome, never an
acceptance rule or tuning target. NA cases and nonmonotonic curves are disclosed.
Do not change these choices based on Test outcomes.

## Audit corrections before training

Schema `/2` intentionally rejects checkpoints/preflight from `/1`; changed
observation and colour semantics require a fresh training run. Reward, PPO,
Gaussian action mapping, auxiliary targets/coefficient and BD interpolation/
selection rules are unchanged. No claim is made that deeper heads or a changed
critic coefficient would be closer to unpublished author settings.

Evaluation disables the environment's discarded reward computation: raw and
reconstructed images are detected once each, or only recon is detected when
the raw cache is available. Training retains both required inputs but memoizes
raw detections by exact I420-content SHA per fixed detector instance. The cache
survives resets and is bounded by 100,000 entries and 32 MiB of array payload
per worker (Python key/container overhead is additional); eviction changes
runtime only. Reconstruction detections are never reused as raw labels.

Each rollout logs task/budget/action/cache statistics and the min/max/std of
all global features. Each update records weighted policy/value/auxiliary shared
gradient norms and cosine alignment on its FIRST minibatch, before clipping.
These frozen diagnostics do not describe every executed Adam step and are not
proof of gradient domination or successful learning. They use autograd.grad
without changing optimizer state or the usual PPO backward/clip/step.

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

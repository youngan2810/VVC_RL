> D5 Temporal-Option RL implementation: [method, artifact inventory and Kaggle instructions](docs/D5_TEMPORAL_OPTION.md). D5 training and formal Validation have **not** run. The D4 workflow below remains a preserved reference.
>
> Current D4 experiment: supervised **Train GT AP50:95 task reward**, with full-clip credit (gamma=lambda=1), unchanged bitrate cap and native QPA integration. Train labels never enter Actor/state. Validation selects by real-GT BD-rate/BD-AP; Test never selects. This changes the training method from the historical teacher-only proxy; it is not a label-free paper reproduction.
>
> Use the newly pinned D-Series Stage 1, then fresh Stage 2 weights. Old proxy gates/checkpoints are incompatible. CPU tests establish accounting/learning mechanics, **not that PPO now beats QPA or fixed controls**. See [method, evidence and limits](docs/D_SERIES.md).

# VVC_RL — task-aware residual QP control over native VVenC QPA

This is a new research implementation, not a resume of the earlier Gaussian/PPO or D3QN experiments. QPA and rate control remain active. The learned policy selects an integer residual per CTU to preserve object-detection information under a bitrate budget. Only QP control is implemented; Partition, MTS and other machine tasks are future work.

## Current D4 experiment

On `research/d-series-adaptive-policy`, use [D-Series Preflight](notebooks/VVC_RL_D_Series_01_Preflight_Kaggle.ipynb), then [Train 10 updates](notebooks/VVC_RL_D_Series_02_Train10_Kaggle.ipynb). Review the first 10 updates before using [Resume to 40](notebooks/VVC_RL_D_Series_03_Resume30_Kaggle.ipynb). These launchers default to **D4**, pin an immutable functional commit and fingerprint, and require a fresh same-source gate. Historical B/V2 launchers below remain pinned controls.

D4 preserves D3's 11 spatial / 20 global state, two ROI/background categoricals, native encoder, Critic-only auxiliary and 2% cap. The critic adds the known causal budget-refund potential analytically; the neural value target excludes it. The task objective is now clip GT AP50:95 minus paired QPA clip GT AP50:95, delivered at the final coding step. Budget shaping and terminal excess cost remain unchanged; no spare-bit bonus. Actor probabilities are not forced to change. See [D-series method, evidence and limits](docs/D_SERIES.md). D3 checkpoints cannot resume D4 even though weight shapes coincide. Start fresh; unchanged legacy methods remain available for controlled comparisons.

Stage 1 needs the locked BDD100K MOV dataset plus authenticated `mot_labels.parquet`; it checks all 16 Train and 4 Val label coverages before native builds and requires 19 gate checks. Stage 2 additionally needs the **new D4** preflight SAFE and its exact toolchain bundle. Stage 3 also needs the completed D4 Stage 2 SAFE. Kaggle-expanded outer SAFE payloads and toolchain directories are supported. Do not manually unpack `VVC_RL_payload.bin`. CPU tests/replay do not prove detection improvement; native two-GPU preflight and matched validation remain mandatory.

## Historical B/V2 research design

- PPO-Clip + GAE; two learned categorical factors per coded picture (source-ROI / background), each in `{-2,-1,0,1,2}`, mapped to the existing 12 integer CTU residuals. QPA still supplies the detailed base QPs. Neither region is forced to receive a particular sign or nonzero action.
- Native 480×320, 30 fps, CTU128, QPA enabled, medium preset, GOP32, one-pass RC, serial coded pictures. Two independent GPU detector/encoder collectors; PPO itself runs on CPU.
- State: 8 spatial channels and 15 global features. Frozen source-frame YOLOv5n semantic cues complement native QPA information. Current decoded detections are reward/auxiliary targets, never current-state inputs.
- Reward V2 (default): `J = (F1 - F1_QPA) - price * max(0, (bits - cap)/target_bits)`, with `cap = (1 + tolerance) * min(target_bits, QPA_bits)`. Default tolerance is 2%, shared by reward, rate-price adaptation and validation checkpoint selection; use `--rate-tolerance 0` for no slack. There is no bonus for spare bits below the cap. Task gain is dense; the overshoot penalty is applied exactly once at the final **coding step**, with actual Annex-B accounting verified after encoder completion. This remains a soft training penalty; only validation-feasible checkpoints qualify as best.
- Auxiliary action-conditioned source-object retention prediction is retained. It is not described as a causal CTU reward.
- Native QG residual and lambda changes, quantization candidates, winning CU QP pixel coverage, actual bitstream size, and independent VVdeC reconstructions are audited separately.

Current semantic-region policy, unchanged V2 objective and historical definitions: [docs/DESIGN.txt](docs/DESIGN.txt). Code uses task-retention F1 v2 (empty teacher + empty prediction = 1) and also records legacy F1. These teacher-retention scores are **not ground-truth mAP**.

## Run on Kaggle first

Import [notebooks/VVC_RL_QPA_Preflight_Kaggle.ipynb](notebooks/VVC_RL_QPA_Preflight_Kaggle.ipynb), enable Internet and **two GPUs**, then add **one dataset containing the original locked BDD100K `.mov` videos** (the Driving Video dataset is usable if its files match the lock). Metadata-only `bdd100k.zip`, snapshot, old training checkpoints and previous evaluation exports are not required. Video identities, bytes and mini splits are checked from the lock included in this repository: 16 train / 4 validation; 30 Test videos remain reserved.

The notebook defaults to **preflight only**. It builds vanilla and instrumented VVenC from the same pinned source, builds pinned VVdeC, checks the frozen YOLO source/weights, runs native action tests, collects real train rollouts on both GPUs, performs one mechanical PPO update, and verifies validation without updating weights. This single update is a mechanism test, not a trained model.

**Schedule-mix-only experiment (2026-11-22):** The two Train collectors now receive different source videos in every update via deterministic, seed-based interleaving. All 16 videos × 5 rates are covered exactly once across 40 updates. PPO/reward/model/native, validation pairs, bitrate cap, and mini budget are unchanged. The Kaggle preflight launcher pins the revised source; use its separate `vvc_rl_mini_regions_mixed` output, run a fresh preflight, and **start from new weights** rather than resuming historical ROI/background checkpoints. This is an ablation, not a claim of improved detection.

The current preflight notebook pins the semantic-region runtime and offers **40 mini updates = 80 train clips = 20,480 transitions** for each selected A/B/C run. State, reward, bitrate tolerance, LR, auxiliary, seed and dataset stay fixed. A→B changes schedule only; B→C changes GAE lambda only. ROI/background policy and native action mapping stay fixed. The other mini launchers are historical V1/V2 independent-CTU notebooks pinned to their original commits. They cannot launch or authorize this policy. Use the current preflight entry point for a fresh experiment; no old preflight/checkpoint is silently migrated.

**Three controlled experiments on the same source and locked Train/Validation split:**

| Experiment | Train schedule | Gamma | GAE lambda | Kaggle output |
| --- | --- | --- | --- | --- |
| A | blocked (original order) | 1.0 | 0.95 | `vvc_rl_mini_A` |
| B | mixed (distinct videos per update) | 1.0 | 0.95 | `vvc_rl_mini_B` |
| C | mixed (distinct videos per update) | 1.0 | 1.0 | `vvc_rl_mini_C` |

The existing Kaggle notebook defaults to B with training disabled. Change `EXPERIMENT` before the preflight to select A or C. Each needs a fresh configuration-bound preflight; outputs and SAFE archives use distinct names. A here means a **fresh blocked-order control run**, not the historical already-trained checkpoint. Preserve old outputs. `--gamma 1 --gae-lambda {0.95|1.0} --train-schedule {blocked|mixed}` must match for preflight, training, checkpoint loading, and diagnosis. A checkpoint from B is rejected under C, and vice versa. These are ablations, not claims of a better F1; lambda=1 may increase variance/value gradients.

Mini training requires both an intact `PASS_READY_FOR_MINI` report bound to the same source/profile/binaries/environment and an explicit `RUN_MINI_TRAINING=True`. No long training is started automatically. A passing preflight does not claim useful learning.

## Commands

```bash
python -m unittest discover -s tests -v
python scripts/setup_kaggle.py --tools /kaggle/working/vvc_rl_tools
python -m vvcrl preflight --output /kaggle/working/vvc_rl_preflight --toolchain /kaggle/working/vvc_rl_tools/TOOLCHAIN.json
# Only after reviewing the real-data preflight:
python -m vvcrl train-mini --output /kaggle/working/vvc_rl_mini --toolchain /kaggle/working/vvc_rl_tools/TOOLCHAIN.json --preflight /kaggle/working/vvc_rl_preflight --updates 10 --start-mini-training
```

For a checkpoint resume, add `--resume /path/checkpoints/latest.pt` and keep its adjacent `.identity.json`. Source, profile and environment changes invalidate compatibility. The semantic-region policy requires a fresh model and preflight: old V1/V2 checkpoints remain frozen controls, not optimizer/weight resume inputs. Checkpoint format `/2` is unchanged; experiment schema `/3` and source fingerprint distinguish this policy. A `paired-linear-v1` run here changes only the formula, not the policy, so it is not an exact V1 replication. Historical V1 remains at `4d185279e0ba6596ff31bbf6359ab88a33f36288`, independent-CTU V2 at `968d9de9792b790d65fde25424f80e602537a549`.

Per-update `updates/000001_signals.npz` (and subsequent numbers) preserves raw per-transition advantage, return, TD error, rewards, done flags, ROI/background categorical probabilities, executed factors and active-head masks. `updates/000001.json` includes summary statistics and critic explained variance; validation JSON includes per-head probability variation and deterministic action frequencies across observed states. These diagnose behavior but do not establish improved F1. SAFE exports use experiment-specific names, not a shared overwrite-prone archive.

Additional `--updates` means additional complete two-clip PPO updates, not episodes or epochs. The schedule rotates all 16 train videos × 5 rates; a short run is not a complete schedule. Windows encoder builds use `scripts/build_native.py` with MinGW; the complete real-data preflight requires Linux/CUDA.

`python -m vvcrl diagnose` provides validation-only paired PPO/random/fixed−2/fixed+2/no-op/ROI-protect/ROI-redistribute comparisons at 120 kbps. Pass the same toolchain/preflight and trained checkpoint using `--resume`. It does not optimize on validation and is not a BD-rate study. Historical mini variants use teacher-F1 validation at 50/120/200 kbps. **Current D4 uses real-GT car AP on four Validation videos at all five rates, selecting the lowest valid BD-rate AP50:95 vs QPA with positive BD-AP50:95 and all 20 pairs within the unchanged bitrate cap.** Undefined RD metrics never fall back to F1. See [the exact D4 selection protocol](docs/D_SERIES.md#checkpoint-selection-d4-current-source-only). It logs task/bitrate reward components, requested/effective actions, entropy, budget feasibility and per-clip quality regressions. No Test data changes prices or policy. If no checkpoint qualifies, there is no claimed best model.

SAFE exports preserve the payload as `.bin` inside a ZIP and contain checkpoints, policy logits/actions, rollout arrays, bitstreams, QP/lambda traces, source/decoded detector boxes, metrics and hashes. Raw source/reconstructed video is excluded after decode parity is verified. Keep the whole SAFE archive. `python -m vvcrl import --package ... --output ...` validates it before extracting into an empty directory. Export commands use `--output` as the existing run folder.

## Verification and limits

Independent-CTU V2 completed 40 updates but all 96 validation clips were no-op. In 20,480 sampled Train frames, no map was coherent within both ROI/background regions; the expected number of exact ROI(-2)/background(+1) maps under recorded logits was only 0.0000629. Joint PPO log-probability was correct, but exploration rarely tested coordinated allocations previously observed to help on some matched controls. This motivates a smaller learned action space; it does not prove a unique cause or guarantee better F1. Global F1 still cannot provide causal per-CTU credit.

The two factors are pooled by actual CTU area from separate ROI/background logits. ROI comes only from the existing source-occupancy state. Inactive factors are marginalized. The rollout still stores the exact 12 integer CTU categories; replay recovers their unique active factors and rejects incoherent old maps. Log probability and joint entropy count each active factor once, never once per CTU. Both factors may select any sign or no-op. Auxiliary remains action-conditioned on the executed CTU map. At the same host/seed, both actor heads clone the old initial head, while shared/Critic/Aux tensors and CPU RNG state remain identical to the original initialization; the heads then train independently.

GAE lambda is selectable between 0.95 and 1.0 (gamma is locked at 1.0): a historical recorded-data lambda=1 probe removed direct terminal attenuation but enlarged value gradients sharply on overshooting clips (e.g. 1.22 to 15.97). C is an independent controlled ablation, not an automatic upgrade. Biases retain the same mild no-op prior. StateBuilder, reward, PPO optimizer, Auxiliary, native QPA/RC code, metric, bitrate cap and dataset lock are unchanged. Validation/Test data never train the policy. Real BDD100K learning and useful F1/bitrate improvement remain unverified for this policy.

See [docs/VERIFICATION.json](docs/VERIFICATION.json) for actual local checks. Local CPU/native smoke fixtures cannot authorize mini training and do not establish detection gains. Real BDD100K + YOLO + two-GPU preflight remains mandatory on Kaggle. Neither better accuracy nor lower BD-rate is guaranteed by this implementation. Final held-out Test/ground-truth mAP and BD analyses belong after the learning check; they are not silently run by this notebook.

## Source and licensing

`vendor/vvenc` includes the full VVenC source at `1a4f83bd9feeb91c6792fb8e0676b1c8f3683d4f` with the narrow native integration. `native/originals` and `native/online_manifest.json` preserve the original/modified hashes. Vanilla baseline is restored from those originals; old CTU32 or unrelated binary results must not be substituted. External decoder/detector versions and weights are pinned separately. See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) and preserved upstream licenses. No models, credentials, videos or historical results are published.


## D-series research variants

See [D-series design and controlled training protocol](docs/D_SERIES.md). Existing historical notebooks remain pinned; select D-series explicitly via CLI and run a new full preflight.

The [D5 Train16 launcher](docs/D5_TRAIN16.md) trains all 16 videos in four updates,
then evaluates all four checkpoints on Validation and exports the best eligible checkpoint.

## Current reference-baseline repair (schema /5)

The D5 launchers now select `BASELINE_MODE='reference'`, with the same interval 8, initial Actor, 4 clips/update, 16 Train / 4 Validation / 30 Test lock, rates, reward, cap, and BD validation. Fresh preflight and weights are mandatory; /4 SAFE checkpoints cannot resume this learner.

The on-policy audit completed 12 continuations at four matched Train prefixes. It found useful cap-feasible tails, weak state-dependent action ranking, and task/cost baseline errors; it did not prove a unique cause or a superior estimator. In update 3, QPA already used 178.568 kbps against a 163.2 kbps cap. Reference-centering addresses this known clip-dependent cost; it does not relax the cap.

Let `c0=max(0,(QPA_bits-cap)/target_bits)` and `c=max(0,(RL_bits-cap)/target_bits)`. The new cost head learns the **signed** target `100*(c-c0)` and reconstructs `Vcost=100*c0+Vdelta`. Incurred cost remains available from the existing causal budget/state features; it is not added again. `V=Vtask-price*Vcost+known_budget_offset`, the real reward and PPO ratio are unchanged. `c0` comes only from the already verified QPA reference, never the terminal outcome of the current RL rollout, and never enters Actor inputs.

In `reference`, prefix AP is an input to the task head, not a fixed additive extrapolation of terminal clip AP. AP is non-additive, so the conditional network must learn the prefix-to-terminal relationship. Auxiliary supervision stays per-picture on the isolated Critic branch. No QPA/native/RDO, Actor architecture, sampling/argmax, entropy coefficient or reward coefficient is changed.

Run the same-source arms `causal` (previous baseline), `reference-cost` (cost repair only), and `reference` (also learn task-prior use), holding interval, initial Actor, clip order, seed, picture/optimizer budget and validation cadence fixed. Do not copy the four-root diagnostic LOO estimates to diverged tail states, replace PPO by a fitted action ranker, or force nonzero/diverse actions. Four replicas/root do not establish a better general estimator; LOO is not silently introduced into training.

Diagnostics now include signed cost targets, fixed-reference cost, residual MSE, and the unchanged absolute task/cost and gradient diagnostics. Unit/native mechanics passing is not evidence of improved BD-rate/BD-mAP. Review Stage 1, then the first 5 updates / 20 clips / 5,120 native pictures / 640 grouped decisions before continuing.

> Current D5 experiment: causal task/cost Critic, with the unchanged D4 **Train GT AP50:95 reward**, full-clip credit (gamma=lambda=1), bitrate cap and native QPA integration. Train labels never enter Actor/state. Validation selects by real-GT BD-rate/BD-AP; Test never selects. This is supervised task optimization, not a label-free paper reproduction.
>
> Use the newly pinned D-Series Stage 1, then fresh D5 Stage 2 weights. D4 and older gates/checkpoints cannot resume D5. CPU tests establish accounting/learning mechanics, **not that PPO now beats QPA or fixed controls**. Historical D-series evidence remains in [docs/D_SERIES.md](docs/D_SERIES.md).

# VVC_RL — task-aware residual QP control over native VVenC QPA

This is a new research implementation, not a resume of the earlier Gaussian/PPO or D3QN experiments. QPA and rate control remain active. The learned policy selects an integer residual per CTU to preserve object-detection information under a bitrate budget. Only QP control is implemented; Partition, MTS and other machine tasks are future work.

## Previous D5 controlled experiment (preserved ablation context)

On `research/d-series-adaptive-policy`, start with [D-Series Preflight](notebooks/VVC_RL_D_Series_01_Preflight_Kaggle.ipynb), then [the first 5,120 native pictures](notebooks/VVC_RL_D_Series_02_Train10_Kaggle.ipynb). Only after reviewing Validation should [Stage 3](notebooks/VVC_RL_D_Series_03_Resume30_Kaggle.ipynb) complete the 20,480-picture mini budget. Existing filenames are retained; D5 uses four clips/update, so these stages finish at 5 and 20 updates (20 and 80 clips), not the historical D4 10/40 updates. The current two/four-clip launcher configurations both validate at 5,120-picture milestones; this is not the historical D4 five-update cadence. Two GPU workers run in two waves under one frozen policy and price state, with distinct seeds. Prices still receive one original-size update per pair of Train clips after collection.

D5 keeps the D4 Actor, 11 spatial / 20 global observations, two ROI/background categoricals, native QPA/RC, GT AP50:95 reward, cap and dataset lock. The current grouped-credit revision adds a coding-picture decision interval and a causal residual baseline, described below; native reward and validation remain unchanged. A 14-channel paired detection-prefix summary enters the task predictor only, after its pictures complete. The cost predictor does not receive GT context. Actor/critic parameters remain disjoint, and seeded Actor weights/logits match D4. Validation/inference is Actor-only and requires no GT for actions. Training must store causal contexts and task/cost targets; the loader reconstructs the prefix and rejects current/future leakage. Returns and joint PPO ratios are unchanged; never use fixed-tail intervention outcomes as Q-pi targets.

The CPU probe used 80 historical Train clips with leave-video-out folds. Prefix features reduced pooled task MSE by about 5%, but improved only 7/16 video groups and worsened cost MSE. This motivates a controlled task-only input, not a demonstrated RL improvement. Compare D4 and D5 with explicit `--clips-per-update 2` or `4`, identical transitions and Validation milestones. Do not infer useful adaptation from gradient/entropy/EV alone. The implementation does not claim to beat QPA or the fixed `(0,+1)` control before a fresh experiment.

Start the current schema /4 from fresh weights and a new same-source preflight (23 checks for interval 8 + causal baseline). D4 gates/checkpoints cannot resume D5. Stage 1 needs the original locked BDD100K MOV dataset and authenticated MOT labels; Stage 2 adds the new gate SAFE and its exact toolchain; Stage 3 adds the completed Stage 2 SAFE. Expanded payload/sidecar and toolchain directories are supported. Historical D4 remains selectable as a frozen-method control, with its defaults unchanged. No encoder/C++/reward/metric changes are part of D5.

The optional [combined launcher](notebooks/VVC_RL_D_Series_Training_Kaggle.ipynb) accepts a SAFE ZIP, a raw `payload.bin` with its `payload_sha256.txt`, or their expanded directory for resume. It checks the sidecar before the existing importer verifies every member; training still rejects incompatible source/configuration/checkpoints. The three-stage workflow above is the recommended route across Kaggle sessions.

Optional fixed controls are **disabled by default**, with `MAX_DIAGNOSTIC_ENCODES=0`. D4/D5 uses `rd` mode on 4 Val videos x 5 rates: up to **120 encodes including uncached QPA anchors**. To run, explicitly enable `RUN_FIXED_DIAGNOSTICS` and set the budget to at least 120. Historical compact controls need up to 60. Controls do not select checkpoints or read Test; they are not part of the required preflight/training path.

## Historical B/V2 research design

The following B/V2 workflow, commands and results are retained for historical reference. They do **not** launch D5. Use the D-Series Stage 1-3 links above for the current method.

- PPO-Clip + GAE; two learned categorical factors per coded picture (source-ROI / background), each in `{-2,-1,0,1,2}`, mapped to the existing 12 integer CTU residuals. QPA still supplies the detailed base QPs. Neither region is forced to receive a particular sign or nonzero action.
- Native 480×320, 30 fps, CTU128, QPA enabled, medium preset, GOP32, one-pass RC, serial coded pictures. Two independent GPU detector/encoder collectors; PPO itself runs on CPU.
- State: 8 spatial channels and 15 global features. Frozen source-frame YOLOv5n semantic cues complement native QPA information. Current decoded detections are reward/auxiliary targets, never current-state inputs.
- Reward V2 (default): `J = (F1 - F1_QPA) - price * max(0, (bits - cap)/target_bits)`, with `cap = (1 + tolerance) * min(target_bits, QPA_bits)`. Default tolerance is 2%, shared by reward, rate-price adaptation and validation checkpoint selection; use `--rate-tolerance 0` for no slack. There is no bonus for spare bits below the cap. Task gain is dense; the overshoot penalty is applied exactly once at the final **coding step**, with actual Annex-B accounting verified after encoder completion. This remains a soft training penalty; only validation-feasible checkpoints qualify as best.
- Auxiliary action-conditioned source-object retention prediction is retained. It is not described as a causal CTU reward.
- Native QG residual and lambda changes, quantization candidates, winning CU QP pixel coverage, actual bitstream size, and independent VVdeC reconstructions are audited separately.

Historical semantic-region policy, V2 objective and definitions: [docs/DESIGN.txt](docs/DESIGN.txt). Code uses task-retention F1 v2 (empty teacher + empty prediction = 1) and also records legacy F1. These teacher-retention scores are **not ground-truth mAP**.

## Historical B/V2 Kaggle workflow

Import [notebooks/VVC_RL_QPA_Preflight_Kaggle.ipynb](notebooks/VVC_RL_QPA_Preflight_Kaggle.ipynb), enable Internet and **two GPUs**, then add **one dataset containing the original locked BDD100K `.mov` videos** (the Driving Video dataset is usable if its files match the lock). Metadata-only `bdd100k.zip`, snapshot, old training checkpoints and previous evaluation exports are not required. Video identities, bytes and mini splits are checked from the lock included in this repository: 16 train / 4 validation; 30 Test videos remain reserved.

The notebook defaults to **preflight only**. It builds vanilla and instrumented VVenC from the same pinned source, builds pinned VVdeC, checks the frozen YOLO source/weights, runs native action tests, collects real train rollouts on both GPUs, performs one mechanical PPO update, and verifies validation without updating weights. This single update is a mechanism test, not a trained model.

**Schedule-mix-only experiment (2026-11-22):** The two Train collectors now receive different source videos in every update via deterministic, seed-based interleaving. All 16 videos × 5 rates are covered exactly once across 40 updates. PPO/reward/model/native, validation pairs, bitrate cap, and mini budget are unchanged. The Kaggle preflight launcher pins the revised source; use its separate `vvc_rl_mini_regions_mixed` output, run a fresh preflight, and **start from new weights** rather than resuming historical ROI/background checkpoints. This is an ablation, not a claim of improved detection.

The historical B/V2 preflight notebook pins the semantic-region runtime and offers **40 mini updates = 80 train clips = 20,480 transitions** for each selected A/B/C run. State, reward, bitrate tolerance, LR, auxiliary, seed and dataset stay fixed. A→B changes schedule only; B→C changes GAE lambda only. ROI/background policy and native action mapping stay fixed. The other mini launchers are historical V1/V2 independent-CTU notebooks pinned to their original commits. They cannot launch or authorize this policy. Use that historical entry point only for a fresh B/V2 experiment; no old preflight/checkpoint is silently migrated.

**Three controlled experiments on the same source and locked Train/Validation split:**

| Experiment | Train schedule | Gamma | GAE lambda | Kaggle output |
| --- | --- | --- | --- | --- |
| A | blocked (original order) | 1.0 | 0.95 | `vvc_rl_mini_A` |
| B | mixed (distinct videos per update) | 1.0 | 0.95 | `vvc_rl_mini_B` |
| C | mixed (distinct videos per update) | 1.0 | 1.0 | `vvc_rl_mini_C` |

The historical B/V2 Kaggle notebook defaults to B with training disabled. Change `EXPERIMENT` before the preflight to select A or C. Each needs a fresh configuration-bound preflight; outputs and SAFE archives use distinct names. A here means a **fresh blocked-order control run**, not the historical already-trained checkpoint. Preserve old outputs. `--gamma 1 --gae-lambda {0.95|1.0} --train-schedule {blocked|mixed}` must match for preflight, training, checkpoint loading, and diagnosis. A checkpoint from B is rejected under C, and vice versa. These are ablations, not claims of a better F1; lambda=1 may increase variance/value gradients.

Mini training requires both an intact `PASS_READY_FOR_MINI` report bound to the same source/profile/binaries/environment and an explicit `RUN_MINI_TRAINING=True`. No long training is started automatically. A passing preflight does not claim useful learning.

## Historical B/V2 CLI examples

```bash
python -m unittest discover -s tests -v
python scripts/setup_kaggle.py --tools /kaggle/working/vvc_rl_tools
python -m vvcrl preflight --output /kaggle/working/vvc_rl_preflight --toolchain /kaggle/working/vvc_rl_tools/TOOLCHAIN.json
# Only after reviewing the real-data preflight:
python -m vvcrl train-mini --output /kaggle/working/vvc_rl_mini --toolchain /kaggle/working/vvc_rl_tools/TOOLCHAIN.json --preflight /kaggle/working/vvc_rl_preflight --updates 10 --start-mini-training
```

For a checkpoint resume, add `--resume /path/checkpoints/latest.pt` and keep its adjacent `.identity.json`. Source, profile and environment changes invalidate compatibility. The semantic-region policy requires a fresh model and preflight: old V1/V2 checkpoints remain frozen controls, not optimizer/weight resume inputs. Historical B/V2 uses checkpoint format `/2`. Current D5 uses `/4`, its own state version and configuration binding, and cannot resume historical checkpoints. A `paired-linear-v1` run here changes only the formula, not the policy, so it is not an exact V1 replication. Historical V1 remains at `4d185279e0ba6596ff31bbf6359ab88a33f36288`, independent-CTU V2 at `968d9de9792b790d65fde25424f80e602537a549`.

Per-update `updates/000001_signals.npz` (and subsequent numbers) preserves raw per-transition advantage, return, TD error, rewards, done flags, ROI/background categorical probabilities, executed factors and active-head masks. `updates/000001.json` includes summary statistics and critic explained variance; validation JSON includes per-head probability variation and deterministic action frequencies across observed states. These diagnose behavior but do not establish improved F1. SAFE exports use experiment-specific names, not a shared overwrite-prone archive.

For historical B/V2, `--updates` counts complete two-clip PPO updates. Current D5 defaults to four clips/update: 5 updates = 5,120 native pictures and 20 updates = 20,480 native pictures; divide by decision_interval for the policy transition count. In both methods it counts optimizer collection cycles, not individual clips or epochs. The schedule rotates all 16 train videos × 5 rates; a short run is not a complete schedule. Windows encoder builds use `scripts/build_native.py` with MinGW; the complete real-data preflight requires Linux/CUDA.

`python -m vvcrl diagnose` provides validation-only paired PPO/random/fixed−2/fixed+2/no-op/ROI-protect/ROI-redistribute comparisons at 120 kbps. Pass the same toolchain/preflight and trained checkpoint using `--resume`. It does not optimize on validation and is not a BD-rate study. Historical mini variants use teacher-F1 validation at 50/120/200 kbps. **D4 and current D5 use real-GT car AP on four Validation videos at all five rates, selecting the lowest valid BD-rate AP50:95 vs QPA with positive BD-AP50:95 and all 20 pairs within the unchanged bitrate cap.** Undefined RD metrics never fall back to F1. See [the selection protocol retained from D4](docs/D_SERIES.md#checkpoint-selection-d4-current-source-only). It logs task/bitrate reward components, requested/effective actions, entropy, budget feasibility and per-clip quality regressions. No Test data changes prices or policy. If no checkpoint qualifies, there is no claimed best model.

SAFE exports preserve the payload as `.bin` inside a ZIP and contain checkpoints, policy logits/actions, rollout arrays, bitstreams, QP/lambda traces, source/decoded detector boxes, metrics and hashes. Raw source/reconstructed video is excluded after decode parity is verified. Keep the whole SAFE archive. `python -m vvcrl import --package ... --output ...` validates it before extracting into an empty directory. Export commands use `--output` as the existing run folder.

## Historical B/V2 verification and limits

Independent-CTU V2 completed 40 updates but all 96 validation clips were no-op. In 20,480 sampled Train frames, no map was coherent within both ROI/background regions; the expected number of exact ROI(-2)/background(+1) maps under recorded logits was only 0.0000629. Joint PPO log-probability was correct, but exploration rarely tested coordinated allocations previously observed to help on some matched controls. This motivates a smaller learned action space; it does not prove a unique cause or guarantee better F1. Global F1 still cannot provide causal per-CTU credit.

The two factors are pooled by actual CTU area from separate ROI/background logits. ROI comes only from the existing source-occupancy state. Inactive factors are marginalized. The rollout still stores the exact 12 integer CTU categories; replay recovers their unique active factors and rejects incoherent old maps. Log probability and joint entropy count each active factor once, never once per CTU. Both factors may select any sign or no-op. Auxiliary remains action-conditioned on the executed CTU map. At the same host/seed, both actor heads clone the old initial head, while shared/Critic/Aux tensors and CPU RNG state remain identical to the original initialization; the heads then train independently.

GAE lambda is selectable between 0.95 and 1.0 (gamma is locked at 1.0): a historical recorded-data lambda=1 probe removed direct terminal attenuation but enlarged value gradients sharply on overshooting clips (e.g. 1.22 to 15.97). C is an independent controlled ablation, not an automatic upgrade. Biases retain the same mild no-op prior. StateBuilder, reward, PPO optimizer, Auxiliary, native QPA/RC code, metric, bitrate cap and dataset lock are unchanged. Validation/Test data never train the policy. Real BDD100K learning and useful F1/bitrate improvement remain unverified for this policy.

See [docs/VERIFICATION.json](docs/VERIFICATION.json) for actual local checks. Local CPU/native smoke fixtures cannot authorize mini training and do not establish detection gains. Real BDD100K + YOLO + two-GPU preflight remains mandatory on Kaggle. Neither better accuracy nor lower BD-rate is guaranteed by this implementation. Final held-out Test/ground-truth mAP and BD analyses belong after the learning check; they are not silently run by this notebook.

## Source and licensing

`vendor/vvenc` includes the full VVenC source at `1a4f83bd9feeb91c6792fb8e0676b1c8f3683d4f` with the narrow native integration. `native/originals` and `native/online_manifest.json` preserve the original/modified hashes. Vanilla baseline is restored from those originals; old CTU32 or unrelated binary results must not be substituted. External decoder/detector versions and weights are pinned separately. See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) and preserved upstream licenses. No models, credentials, videos or historical results are published.


## Grouped D5 decisions and causal residual baseline

The current runtime/checkpoint schema is `/4`. Start fresh weights and a fresh
configuration-bound preflight; historical `/3` D5 checkpoints remain frozen
evidence, not resume inputs. The existing four `VVC_RL_D_Series_*` notebooks
default to `--decision-interval 8 --baseline-mode causal` for D5.

`decision_interval=1` with `baseline_mode=frozen` retains the previous picture
policy and value estimator. At interval 8, both ROI/background categorical
factors are sampled once from the first coding picture's state, including a
currently absent region. This is a latent action, not a prediction of future
ROI. Both factors enter the joint log probability exactly once. Each picture
routes the held pair through its own current source ROI mask. Argmax uses the
same holding/remapping rule at inference. A final short group is one terminal
transition. With gamma=lambda=1, summing original picture rewards within each
group preserves the complete task/budget objective and terminal correction.
An absent region retains its existing learned Actor intercept plus the causal
region context head; its empty spatial pool must not erase the intercept into
uniform logits and an artificial argmax tie at category -2.

`rollout.npz` contains one policy transition per group; `pictures.npz` preserves
every picture's state, executed CTU map, reward and auxiliary target. The
auxiliary loss consumes those individual labels, never an averaged group label.
For 256 pictures there are 32 decisions, not 256 duplicated policy samples.

The optional `causal` Critic adds a learner-only baseline prior: paired GT
AP50:95 on strictly completed labelled coding pictures, coverage-scaled and
refreshed every 32 completed coding pictures; already incurred terminal-cap
overshoot; and the fixed QPA-reference cap ratio. The learned task/cost heads
predict residual errors around these priors. Prefix AP is **not** an additive
reward, a counterfactual action value, or an Actor input. No current/future RL
outcome enters it. The reference cap is available from the QPA anchor encoded
before the episode. The existing analytic online-budget offset is retained
separately, with the original return identity checked during PPO replay.

For a pre-action history-dependent baseline `b(H)`, conditional categorical
scores satisfy `E[b(H) grad log pi(a|s) | H] = 0`. We retain frozen collector
values, full-clip returns and the unchanged joint PPO clipped objective; there
is no current-rollout Critic refit before advantage construction and no per-clip
advantage centering. The clipped surrogate and batch normalization retain their
usual PPO approximation; this is not a claim of an unbiased clipped gradient.

A read-only CPU probe on the existing D5 Stage-2 SAFE (20 Train clips, five
updates) added the implemented 32-picture-cadence priors to the frozen historical
values at every eighth saved decision state. Mean return MSE decreased from
5.91036 to 5.20425 (11.95%), with lower four-clip mean MSE in all five updates.
No model fit, action intervention or new rollout was performed. These are
historical picture-policy trajectories, not held-out baseline evaluation or
evidence that the grouped policy will improve mAP. A cross-fitted Critic-refit
candidate was rejected after worsening MSE in four of these five batches.

Run the four controlled arms separately: `(1,frozen)`, `(8,frozen)`,
`(1,causal)`, `(8,causal)`. Keep seed, ordered Train clips, initial Actor,
reward, prices update rule, validation cadence and the 80-clip budget fixed.
The picture minibatch remains 64: at interval 8 it contains 8 decisions and
their 64 original auxiliary pictures. Four 256-picture clips and 3 epochs give
48 planned Adam steps per update in both intervals; actual KL early stops are
logged and must be reported. This matches optimizer exposure and native data,
not the number or independence of policy decisions. The first 20 clips give
5,120 native pictures: 5,120 decisions at interval 1 or 640 at interval 8.
The full 80 clips give 20,480 pictures: 20,480 or 2,560 decisions respectively.

Diagnostics record pre-update task/cost MSE, explained variance, prior errors,
between/within-clip gradient decomposition, categorical probabilities and
matched saved-state sensitivity. The gradient decomposition is diagnostic only;
it does not transform the optimization advantage. These changes are testable
research hypotheses, not evidence of better detection or guaranteed action
diversity. Require the fresh native/two-GPU preflight, then inspect the first
mini stage and unchanged Validation BD-rate/BD-AP/cap criteria before continuing.

## D-series research variants

See [D-series design and controlled training protocol](docs/D_SERIES.md). Existing historical notebooks remain pinned; select D-series explicitly via CLI and run a new full preflight.

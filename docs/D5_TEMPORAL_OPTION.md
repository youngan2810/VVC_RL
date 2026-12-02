# D5 Temporal-Option RL

Status: implementation and implementation tests only. No D5 mini training,
Kaggle Validation, RD gain, or content-adaptation result has been obtained.
The original D4 implementation/checkpoint/launchers remain unchanged.

## Locked method

- 256 pictures, original Profile/GT/detector/cap; 32 option decisions in coding
  order, H=8. Source ROI and StateBuilder/encoder feedback advance every picture.
- O0: frozen original D4 best30, deterministic each picture on the actual state.
  O1: ROI0/BG+1; O2: ROI-1/BG+1; O3: ROI+1/BG+2. Recompute ROI every picture.
- Policy: two 15-dimensional vectors and three option biases (33 learned
  parameters); O0 logit=0. For i=1..3,
  `logit_i=b_i+delta_roi_i*(w_roi @ phi)+delta_bg_i*(w_bg @ phi)`.
  Initialize both vectors to zero, biases to `-log(2)`: probabilities .4/.2/.2/.2.
- No critic, Q-network, learned feature extractor, entropy, L2 or diversity loss.
- Full-batch Adam LR=.03, <=20 steps/update; forward KL incumbent-to-candidate
  <=.05 on all 128 base states. Backtracking only shrinks an update. An exact
  zero-signal update does not advance Adam momentum. Never force an argmax change.
- Seed=20261202. Eight distinct videos sampled from the locked 16 Train videos;
  the deterministic seeded schedule covers all five rates. `--dry-run` prints
  the exact videos, rates, tapes, contexts and proposal uniforms before collection.
  Four clips/update; update 2 collects fresh trajectories under the new policy.

## Feature schema d5-phi15/1

`x,g` are the original D4 observation. `a=areas()`, `R=x[0]>0`.
`P_R(z)=sum(a*R*z)/sum(a*R)`; likewise background. Empty pools=0. CTU boundary
areas are 128/128/64 high and 128/128/128/96 wide, not equal cell weights.

| # | Exact expression |
|---|---|
| 1 | g[0] = log(rate/120) |
| 2 | sum(a*R)/sum(a) |
| 3 | P_R(x[1]) |
| 4 | max(x[2]) |
| 5 | clip(P_R(x[5]),0,1) |
| 6 | clip(P_B(x[5]),0,1) |
| 7 | P_R(x[3]) (native QPA QP/63) |
| 8 | P_B(x[3]) |
| 9 | (P_R(x[4])-P_B(x[4]))/2 |
| 10 | g[6] (temporal layer/7) |
| 11 | g[7] (reference flag) |
| 12 | 1-g[1] |
| 13 | clip(g[18],-1,1) |
| 14 | g[19] (D4 clipped headroom) |
| 15 | clip(g[15],-1,1), previous winning ROI-BG QP gap |

Feature 15 uses the **previous** ROI mask, as in D4, and is zero before feedback
or without two previous regions. No fitted scaler or Validation statistics.
Option arithmetic uses float64; the frozen D4 observation/weights remain float32.

## Objective and estimator accounting

`J = clip_GT_AP50:95 - paired_QPA_AP50:95
     - price_r * max(0,(bits - 1.02*min(target_bits,QPA_bits))/target_bits)`.
Prices are loaded from the verified D4 checkpoint and frozen for both updates.
`G=sum(picture_reward.train)=100*clip_objective.raw` is the single learner return.
Never add those two representations together or apply another penalty/scale.

For B=4, T=32, m=2 and incumbent pi_k:

```
b_i = mean(G_j for j != i)
L_on = (1/B) sum_i sum_t [pi_theta(a_it|s_it)/pi_k(a_it|s_it)]*(G_i-b_i)
q = .5*pi_k + .5*Uniform4
L_pair = T/(B*m) sum_i sum_{t in S_i}
             [pi_theta(alt_it|s_it)/q(alt_it|s_it)]*(G_branch_it-G_i)
L = .5*L_on + .5*L_pair
```

Each component has the same expected gradient at the incumbent. Context indices
are uniform without replacement. Proposal uniforms and context sampling have
independent RNG domains from the base tape. Repeated baseline options are not
rejected/resampled; the identical episode may be reused explicitly.
All 256 base decisions contribute, but there are only eight independent base
clips, not 256 independent task outcomes. No current-batch advantage scaling.
Mixture variance is not guaranteed to be lower. After a finite step the surrogate
is approximate; the deterministic full policy must be measured.

## Records, replay and resume

`d5-native-episode/1` has option-level probabilities/log-probabilities and
picture-level requested maps, state/reconstruction hashes, bits and feedback.
There are no picture PPO log-probabilities, fabricated values or PPO rollouts.
The D5 runner does not invoke the PPO loader.

Each branch verifies every prefix state/action/bit/reconstruction/winning-QP
record and the state at the intervention. The suffix uses indexed common
uniforms but recomputes policy distributions on its own actual state.
Every new episode receives independent decoding and native action checks.

Checkpoints are immutable files plus an atomic LATEST pointer. They bind the
policy/optimizer/RNG, progress, feature/option/estimator contract, D4 hash/prices,
source bundle/fingerprint, native binaries, dataset/GT/detector, environment,
schedule and encode ceiling. Partial collection resumes with the same incumbent.
Complete sealed episodes are reused even if interruption preceded checkpoint
publication. An incomplete native attempt is preserved and **not silently
retried**; its budget must be reconciled explicitly before restarting it.
SAFE export follows each completed encode/update and on handled interruption.

## Artifacts and cache inventory

Original best30 checkpoint SHA256:
`9be3a90bb07f3975d95d77ebbe82f7d7780c0d5a015464c943a368348722a0c3`.

`D5_ARTIFACT_INVENTORY.json` records a targeted local inspection of the original
D4 archive (no Test evaluation): 48 distinct sealed episodes, 37,268 episode
files checked against both episode seals and original archive manifest.
They cover 8 Train QPA + 20 Val QPA + 20 Val D4 reference roles. Eleven Val D4
episodes also have all 256 maps exactly equal to ROI0/BG+1 and are reusable for
that fixed control. The remaining **9 fixed Validation cases are missing**.
Other historical D5 control packages inspected had different native hashes and
were rejected. No outcomes from them select this method.

Prepared local deliverables (not committed): `dist/D5_REFERENCE_CACHE.zip` and
`dist/D5_FROZEN_D4_BEST30.zip`. Package hashes are in the inventory. No dataset,
checkpoint or cache is committed to Git.

On actual reuse, recreate and verify source pixels. Genuine saved source-detector
boxes may be reused only with exact pixel/detector/teacher hashes. Frozen D4
actions are replayed against cached states before D4 reference reuse. If the
current detector/metric environment differs, re-decode and re-score references
under the current detector into derived, runtime-bound records; original files
remain read-only. This costs decoding/inference but **zero encoder runs**.
Derived historical rewards are not exposed as current training returns.

## Kaggle launch

1. Use `notebooks/VVC_RL_D5_Temporal_Option_Mini_Kaggle.ipynb`. Attach the immutable
   source ZIP, checkpoint/cache packages, exact original D4 Linux toolchain ZIP,
   and the original BDD MOV files plus `mot_labels.parquet`. Set the input paths
   in cell 1. With Kaggle Internet enabled, the notebook stages the pinned YOLOv5
   source/weights and FFmpeg/RGB dependencies; no native encoder rebuild. An
   existing exact YOLO checkout/weights can instead be attached with
   PREPARE_DETECTOR=False and TOOLS set accordingly.
2. Leave all RUN flags false. The notebook verifies package hashes, stages inputs,
   verifies the runtime fingerprint, prints the locked plan and checks caches.
   It performs no encoder run or training in this mode.
3. Training requires a separate user approval. Then enable RUN_TRAINING and
   RUN_VALIDATION for the two mini updates followed by deterministic evaluation.
   With the currently inventoried cache, explicitly authorize **MAX_NEW_ENCODES=53**
   (24 Train + 20 candidate + 9 missing fixed). The distributed default remains
   44 and blocks experimental execution when inventory exceeds that ceiling.
4. Resume with the exported D5 SAFE in RESTORE_SAFE and a new empty OUTPUT; keep
   all method/input/source settings and the original encode ceiling unchanged.
5. RUN_UNCONDITIONAL is separately authorized and requires the initial candidate
   RD gate. It permits at most 20 additional unconditional encodes, with its option
   chosen by the last **Train** batch surrogate (ties choose lowest index).

CLI equivalents:

```
python -m vvcrl.d5 --dry-run
python -m vvcrl.d5 --config D5_CONFIG.json --inventory
# Only after experimental approval:
python -m vvcrl.d5 --config D5_CONFIG.json --train --authorize-training --validate --authorize-validation
python -m vvcrl.d5 --config D5_CONFIG.json --resume --unconditional --authorize-validation
```

Default no-experiment switches are intentional; no automatic fallback to D4
training, another checkpoint, reward, dataset, or native binary is permitted.

## Measurement and implementation verification

Validation reports actual pooled bitrate, AP50/AP50:95, caps for every method,
PCHIP Pareto-frontier BD-rate/BD-mAP, both integration domains and undefined
overlap. Report comparisons to QPA, frozen D4, fixed01 and the conditional
unconditional control. There is one frozen candidate after update 2, no Test30
selection, no best-of-Validation option search. Mini results are not final
generalization or proof of content adaptation.

The implementation tests enumerate an exact small environment to check both
gradients and their mixture, and cover feature geometry, controller/replay,
accounting, KL, zero signal, resume, record/source/cache identities, current-runtime
reference re-scoring, full orchestration and launcher defaults.
Native smoke is **synthetic mechanics only**: three 32-picture cases establish
bit-exact all-O0 and mixed options; two additional cases check a native paired
prefix and divergent live suffix, all independently decoded. These do not verify
BDD detector/GT effectiveness or the Linux Kaggle experiment.

Before training, the Kaggle host must pass real-input/source/native/metric
inventory and the first real episode's invariants. No D5 mini training or formal
Validation has been run in this implementation phase.

# Deterministic Headroom28

This experiment tests whether the existing H8 ROI/BG option codebook has learnable headroom under the actual deterministic frozen-D4 continuation. It is not D5.2, Agent training, Validation, or Test. D4/D5/D5.1 source, weights and artifacts remain unchanged.

Open `notebooks/VVC_RL_Headroom28_Kaggle.ipynb` on Kaggle, retain GPU T4 + Internet and the existing inputs, check paths, then Run All. `RUN_HEADROOM=True` explicitly enables this approved experiment only. No separate native smoke is run.

Required inputs, accepting ZIPs or Kaggle-extracted folders:

1. Existing immutable `VVC_RL_D51_SOURCE` (the same original/repacked mode used in preflight).
2. Original `D5_FROZEN_D4_BEST30`.
3. Original Linux `D4_TOOLCHAIN`.
4. `D5_TRAIN16_REFERENCE_CACHE`.
5. BDD Driving Video with Object Tracking, including `mot_labels.parquet`.

The old `d5_train16_SAFE` donor may remain attached but is not staged or read. No D5/D5.1 stochastic outcome is imported as a deterministic label. No new source upload is required: the notebook embeds a separately hash-bound extension outside the immutable base tree. Prepared sessions reuse bootstrap/tool/source paths. The old D5.1 output/config is not overwritten; output is `/kaggle/working/headroom28`.

## Preregistered sample

| Train video | kbps | H8 option indices, coding order |
|---|---:|---|
| `00ca8821-db8033d5` | 50 | 5, 23 |
| `00de601c-cfa2404b` | 80 | 13, 19 |
| `00e8c106-e197c4b1` | 120 | 3, 17 |
| `00a395fe-d60c0b47` | 200 | 0, 29 |

Seed20261204 samples a video uniformly from each predeclared 50/80/120/200 stratum of the locked Train16 schedule, then one context uniformly in each half of its 32 coding-order contexts. The selection does not read previous outcomes; it intentionally replaces the gain-informed contexts suggested in the research reassessment. The exact cases are asserted against a literal lock, printed and saved before collection. This is a diagnostic rate-stratified sample, omitting rate160, not a representative estimate over all videos/rates. Four videos are four correlated clusters, not 24 independent branches.

Base: deterministic frozen D4 for all 256 pictures. At each context, O0 reuses that base outcome. O1=(ROI0,BG+1), O2=(ROI−1,BG+1), O3=(ROI+1,BG+2) are forced for exactly eight coding-order pictures. ROI mask/state/feedback update every picture; all suffix pictures return to frozen D4 on each branch's actual full D4 state. GT/AP, reward scale100, frozen prices, bitrate cap and native profile are unchanged.

## Budget, cache and recovery

Maximum **4 base + 24 branch = 28 new native attempts**, including failures and uncertain launches. Required QPA cache metadata is checked before collection. Full container/seal/physical/GT checks happen before use. A missing or incompatible QPA reference causes failure, never an extra reference encode. Only the four required reference results are opened; no full inventory or unused Train/Val reference hashing is performed. ZIP reference inputs stage only the four required episodes, defer container hashing until first use, and validate seals before use. Session verification is shared by the existing I/O layer.

An exact alias requires replay of the entire prefix and eight alternative native control inputs, the actual source, profile, physical identity, frozen D4, state, bit accounting and feedback; equal AP/bitrate or the first picture is insufficient. If proof fails, encode. Alias outcomes explicitly point to the original base plus certificate; they are not relabeled native episodes. Optional `MATCHED_ROOTS` accepts only prior Headroom caches with identical method, plan, source, environment and physical identity. It never accepts a D5 stochastic donor.

The encode ledger and checkpoint are committed to compressed-once incremental recovery before launching VVenC. Already sealed episodes are reusable; an uncertain reservation is not silently retried. Resume preserves the same source/input mode, device, prices and environment. A sealed native episode discovered after an interruption can reconcile its original reservation without a new encode. Local/matched sealed episodes receive full verification on first use in a new session, and in-session reuse avoids rehashing them.

Ordinary failures are logged and exported. A hard kernel termination cannot execute final ZIP export: preserve `headroom28_RECOVERY/` through Kaggle outputs. Existing local bound output resumes automatically; a new session can set `RESTORE_SAFE` to the original Headroom recovery ZIP/folder or complete results SAFE. Never point it at the old D5/D5.1 run.

## Evidence and analysis

`MATCHED_Q.json` contains each full state/phi and all four outcomes: AP50, AP50:95, actual bitrate/bits, cap, penalty, original full-clip return, advantage, ranking, cost-sensitive regret and AP/bit Pareto membership. `ACTION_VALUES.csv` is the flat table. Native episodes retain all requested maps, winning-QP maps, native QG/CU trace, observations, recon hashes, decoder parity, reward accounting and source binding. Direct and suffix changes include bit deltas, state/request/reconstruction changes, area-weighted winning-QP response and prediction-hybrid AP attribution. Hybrid AP is an offline metric decomposition, not a separately encoded outcome; its nonlinear interaction is explicit.

The small probe is a 33-parameter linear ranking model using the existing15 feature/two option-embedding axes and three biases; it is not a trained deployed Agent. All six action-pair comparisons use outcome-gap-weighted logistic loss plus L2 for this offline probe. Alpha={0.1,1,10} is selected by inner leave-one-video-out regret on the outer training videos only; preprocessing is fitted separately in each inner/outer training fold. All zero/negative contrasts remain present. There is no entropy/diversity loss or forced action change. All-zero costs yield O0 ties.

Outer leave-one-video-out reports outcome regret, advantage over O0, actual selected AP/bitrate and cap, with per-video values. Controls include O0, each constant intervention option, a constant selected on the outer training fold, and a constant ranker. The hindsight best constant on the complete table is an explicitly retrospective control, never used to fit the held-video predictor. It also reports the fraction of observed single-intervention headroom explained by one constant alternative.

The recommendation distinguishes no observed reward headroom from observed headroom with insufficient learnability/data. A promising flag requires gains on multiple videos, lower held-video regret than O0 and both train-selected and hindsight constants, and cap feasibility at all eight selected interventions. This is a small-sample screening rule, not statistical significance or automatic approval to build/train an Agent. Effect sizes and Pareto outcomes must also be inspected. Feature insufficiency cannot be concluded merely from a weak four-video probe.

No BD-rate/BD-mAP is computed: these separate interventions across different video/rate pairs are not a full common RD grid or a composed policy. If promising, a new approved plan must cover all16 Train, followed by deterministic full-policy Val4×5rate and finally separately approved Test30×5rate. Never sum single-action gains or equate the constant-intervention controls with a full unconditional policy.

## Outputs and verification status

Download and send **`/kaggle/working/HEADROOM28_RESULTS.zip`**. It contains native evidence, `SUMMARY.json`, analysis/folds, source extension, locked plan, checkpoint, cache provenance and ledger. Recovery is also exported as `HEADROOM28_RECOVERY.zip`; final full SAFE compression occurs once, while incremental saves only compress new/changed evidence.

Focused tests and read-only checks are recorded in `HEADROOM28_VERIFICATION.json`. Actual native Headroom execution, prefix parity on the new selected videos and interrupted native Kaggle resume have **not** been run during implementation. Each first experiment encode performs independent decode/audit and strict prefix checks. Unit fixtures and stored-state O0 equivalence do not establish native Headroom outcomes. No full training, Validation or Test stage exists in this notebook.

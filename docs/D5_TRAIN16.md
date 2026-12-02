# D5 Train16 and best checkpoint selection

Launcher IO correction: prefer
`notebooks/VVC_RL_D5_Train16_BestVal_IOFix_Kaggle.ipynb`. It uses the exact same
pinned Train16 source, four existing input packages and schedule. Extracted
Kaggle inputs are used read-only instead of copying 43,534 reference files
(about 895 MB uncompressed) to Working. Every selected episode seal and native/
checkpoint identity is still verified by D5 inventory. Current-runtime AP and
training artifacts are written under OUTPUT, never into input references.
Inventory emits a 30-second waiting heartbeat; this is elapsed-stage status,
not proof of encode progress. ZIP inputs still use verified extraction and
verify existing files when completing a partial extraction. Local checks pass
for input immutability, binding rejection, partial ZIP completion, corruption/
path-traversal rejection, identical pins/config and nbformat. This launcher has
not yet been executed on Kaggle. No input ZIP re-upload is required. It does
not change or stop an already running Kaggle session.

User-approved extension of the two-update pilot: four updates, four distinct
Train videos/update, all 16 Train videos used once. The seeded permutation,
rate cycling and random tapes preserve the original first eight cases. All
features, H8/options, 33 policy parameters, estimator, prices, reward and Adam/KL
settings are unchanged. No encoder or D4 weight changes.

All training finishes before evaluating the immutable snapshots at updates
1, 2, 3 and 4. Every checkpoint uses the same four Validation videos at all five
rates. Validation does not change subsequent training or the schedule. Rank
only checkpoints passing all 20 caps and having defined finite pooled QPA
BD-rate/BD-mAP AP50:95: smallest BD-rate, then largest BD-mAP, then earlier update.
Report every checkpoint, including failures. If none is eligible, publish no
best checkpoint. A best checkpoint is not automatically proof of improvement.

The selected weights are copied byte-for-byte to `checkpoints/best_validation.pt`.
`BEST_VALIDATION.json` identifies the original immutable snapshot and SHA256;
`VALIDATION.json` is its report. `CHECKPOINT_SELECTION.json` includes all four
candidates. `checkpoints/LATEST.json` always points to the final/interrupted
**training** state, never an older checkpoint temporarily being evaluated.
Resume checks the exact method, source, dataset, environment and encode ceiling.
An old two-update/preflight checkpoint cannot be resumed into this new schedule.

## Files to upload and run

Import `notebooks/VVC_RL_D5_Train16_BestVal_Kaggle.ipynb` into Kaggle. Update the
existing `d5source` dataset with these two NEW packages:

- `VVC_RL_D5_TRAIN16_SOURCE.zip` (old pilot source cannot run the new schedule).
- `D5_TRAIN16_REFERENCE_CACHE.zip` (all 16 Train QPA cases, 20 Val QPA, 20 Val D4,
  11 exact fixed aliases; nine fixed cases still need encoding).

Keep the original `D5_FROZEN_D4_BEST30.zip` and `D4_TOOLCHAIN.zip`. Attach the
BDD Driving Video dataset used in preflight. Notebook input paths are preset to
the exact dataset slugs in that preflight; edit only input paths if Kaggle names
them differently. Both original ZIP files and Kaggle-extracted directories are
supported. Source directory ingestion verifies the pinned manifest and every
source member, then records a deterministic repack's actual SHA. Original ZIP
verification and member verification are explicitly distinguished.

Select GPU T4 and enable Internet for pinned detector/dependency setup. Training
and Validation switches are True in this user-requested training launcher;
unconditional is False. Run All starts training, followed by four Validation
grids and best selection. No Test30 stage is present.

For an inventory-only launch set RUN_TRAINING=RUN_VALIDATION=False. To resume,
attach the exported `d5_train16_SAFE.zip`, set RESTORE_SAFE to its path and keep
the source, inputs, environment and ceiling unchanged. Use a fresh OUTPUT.
SAFE exports follow completed episodes/updates and handled interruptions. An
incomplete native attempt is preserved and not automatically retried.

## Actual inventory and budget

`D5_TRAIN16_ARTIFACT_INVENTORY.json` verifies 56 distinct sealed historical
episodes, 43,476 episode files, covering 67/76 reference roles. This uses only
Train/Validation artifacts. No Test30 data or outcomes select the schedule.
Source pixels are re-created and verified on actual reuse. References are
decoded/re-scored under the current detector runtime when needed; no encoding
is needed for re-scoring.

| Stage | Maximum new encodes |
|---|---:|
| Train bases and paired branches (16 + 32) | 48 |
| Four checkpoints x 4 Val videos x 5 rates | 80 |
| Missing fixed controls | 9 |
| Total ceiling of this launcher | 137 |

The three already completed preflight diagnostic encodes are outside this fresh
run. Duplicate sampled branches and proven all-O0 candidates may reduce actual
encodes; no such saving is assumed. No additional Train QPA encode is needed
with the expanded compatible cache. Missing/incompatible cache causes the
inventory budget guard to stop rather than silently exceed 137.

Unconditional control (<=20 more) and Test30 are separate stages and are not
started by this notebook. No content-adaptation claim is justified by selection
alone. All RD reports include AP50, AP50:95, actual bitrate, caps, BD-rate,
BD-mAP and common integration domains.

## Verification scope

The original Kaggle preflight verified real Linux native mechanics on 3 x 256
pictures without training. This extension changes schedule, snapshot selection
and launcher input staging. Targeted CPU tests cover those changes, including
all-four checkpoint selection/resume, cap eligibility, deterministic ties,
preservation of training LATEST during evaluation, expanded encode limits and
the actual extracted-source bootstrap. No new training, formal Validation, or
Test30 execution is performed while preparing this distribution.

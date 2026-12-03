# D5.1 — implementation and run protocol

D5.1 is an independent method (`temporal-option-d51/1`). Original D5 files,
checkpoints, notebooks, D4 weights and native sources are unchanged. The approved
method is in `D51_FINAL_DESIGN.md`. Passing implementation tests does not establish
bitrate–mAP improvement, content adaptation, or generalization.

## Method and evidence

`vvcrl/d51.py` reuses exactly the D5 15-feature extraction and 33-parameter policy.
H=8, four options, prior .4/.2/.2/.2, frozen D4, cap and scale=100 are unchanged.
Original returns remain in episode records. QPA's control variate is computed
with the existing `clip_objective`; residual LOO is detached and uses other clips.
On-policy contributions sum all 32 decisions and average four clips. Paired
contributions use 32/(4*2); there is no extra division by 32, whitening or trimming.
Mixture weights remain .5/.5.

Conditional proposals exclude only the actual baseline label, with denominator
q0(a)/(1-q0(A)). Sampling uses one independent planned uniform over the three
supported labels. Zero, negative and over-cap outcomes remain in the batch.
Full-suffix continuation uses incumbent probabilities on each branch's actual
state, with the original indexed uniform tape.

The optimizer has no moments. It computes the full 33x33 Fisher on all 128 base
states, uses its floored diagonal for the direction, and full curvature for the
initial KL radius. One accepted step ends the update. Every fraction is logged;
acceptance requires Armijo and actual forward KL <= .05. Exact zero gradients
leave weights unchanged. Nonfinite incumbent/gradient/Fisher values stop with an
error. Unreliable curvature produces an explicit no-step diagnostic. Finite
non-ascent roundoff uses the explicitly logged gradient direction fallback.

`d51_episode.py` is an explicit, versioned D5 episode fork with a separate schema
and full observations/logits added to evidence. It does not write PPO records.
Picture state, budget, QPA and winning-QP feedback update every picture. Native
streams still require independent decoding and action/coverage audit.

`d51_evidence.py` validates donor source/run identity, physical input, current
incumbent, probabilities, tape, prefix, intervention, continuation, original draw
and denominator. It replays all 256 full D4 observations using genuine source
pixels and recorded native feedback. The historical result is returned unchanged
with a separate collection certificate. A new conditional draw is made BEFORE
cache lookup; its q-minus is the contribution denominator. The original q0 is
retained as historical provenance and never relabeled. This is cached execution
of a newly sampled intervention, not reweighting a selected old training dataset.
Changing the historical detector/metric environment prevents Train donor import.

Exact aliases require the whole prefix plus all eight native requested maps,
full state hashes, actual bridge action/session inputs and native command/profile.
Only equal prior controls license the next baseline observation. At the following
boundary, equal encoder/StateBuilder/budget history and the memoryless policy plus
common tape imply equal suffixes. Missing observations or any differing map require
a native branch. Option names and equal final AP/bits are never alias evidence.

An all-O0 Validation shortcut also replays all 256 frozen-D4 native requests on
CURRENT full causal states before evaluating the 32 candidate argmax decisions.
Stored historical phi alone is insufficient. Replay proofs and per-policy logits,
probabilities, margins and entropy are retained under `validation_reuse/`.

Constant fixed01 donor references can be reused across detector environments
after all 256 actual maps are checked; their AP is independently rescored under
the current runtime. They are evaluation references, not imported training returns.

## Kaggle inputs and cells

Notebook: `notebooks/VVC_RL_D51_Train16_Kaggle.ipynb`.

Attach:

1. New `VVC_RL_D51_SOURCE.zip` (do not replace the historical D5 ZIP).
2. Original `D5_FROZEN_D4_BEST30.zip`.
3. Original Linux `D4_TOOLCHAIN.zip` (the verified D4 binary package).
4. `D5_TRAIN16_REFERENCE_CACHE.zip`.
5. Original completed `d5_train16_SAFE.zip` as donor evidence.
6. Locked BDD videos and `mot_labels.parquet`.

Edit only input paths/device/budget/explicit stage flags in the configuration
cell. Kaggle T4 and the historical runtime maximize exact donor compatibility;
different runtimes are checked, never silently treated as identical. ZIPs and
auto-extracted directories are supported. Extracted reference inputs are read
directly. SAFE donor staging selects first-batch episodes and fixed references
by identity, not outcome, and verifies selected bytes against the authenticated
original payload. It does not copy the full reference directory.

Cells are configuration, pinned bootstrap, preflight, training, Validation,
separately gated Test, export. All experiment flags default False. Preflight runs
math/workflow tests and reference inventory without an Agent update. Optional
`RUN_NATIVE_SMOKE` runs five synthetic 32-picture native checks (160 pictures);
these are additional short attempts, not part of the 256-picture Train/Val budget.
Their output does not establish BDD/AP end-to-end correctness.

After training approval, set `RUN_TRAINING=True`: all 16 locked Train videos are
used once in four updates of four distinct videos. There is no interleaved
Validation. All four immutable update checkpoints are retained. Only after all
training, set `RUN_VALIDATION=True` to evaluate each checkpoint on Val4 x five
rates. Best selection is all 20 caps feasible, finite QPA BD-rate AP50:95 minimum,
then maximum BD-mAP, then earlier update. Test never selects a checkpoint.
Unconditional O2/O3 controls require incremental RD gain over D4 and fixed01.

Equivalent CLI stages, using the notebook-generated configuration:

```sh
python -m vvcrl.d51 --config /kaggle/working/D51_CONFIG.json --inventory
python -m vvcrl.d51 --config /kaggle/working/D51_CONFIG.json --train --authorize-training
python -m vvcrl.d51 --config /kaggle/working/D51_CONFIG.json --resume --validate --authorize-validation
```

No command above has been executed as a real training or Validation experiment
during implementation. The Test module supports all 30 x five pairs with a
separate `--test --authorize-test` gate and immutable selected checkpoint; it has
not been run. A cold Test comparison would need up to 150 candidate plus 450
QPA/D4/fixed encodes, requiring separate future approval.

## Resume, provenance and budget

`RUN_BINDING.json` binds source container/manifest/fingerprint, method, full
schedule, prices, D4 file/model, binaries, detector/runtime, GT hashes and donor
run identities. Source is verified before import/execution. The source pin is
the immutable functional commit; a later notebook/metadata commit may follow
without changing its functional fingerprint.

`ENCODES.json` counts sealed native attempts and conservative launch reservations,
including interrupted attempts whose launch/completion is uncertain. A reservation
is exported to SAFE BEFORE launching the encoder, so restoring only SAFE cannot
forget an interrupted attempt and silently retry outside the budget.
`CACHE_USES.json`, `donor_imports/` and `aliases/` account for reuse separately.
An incomplete native attempt is not silently retried or removed from the budget.
Keep its evidence and explicitly reconcile any additional attempt before retry.
Current native results, collection records, update diagnostics and checkpoints
are exported to a SAFE ZIP after episode/update publication. The final export
cell produces `D51_RESULTS_SAFE.zip`. Restoring D5 as a D5.1 checkpoint is refused.
Supply the same immutable source, artifacts and runtime for exact resume.

With compatible donors and the two anticipated aliases, Train <=39 new full
encodes, all-checkpoint Validation <=80: <=119 core. Without Train donor reuse,
Train <=48 and Validation <=80: <=128 when all reference roles are available.
Missing QPA/D4/fixed reference roles add their actual encodes; preflight lists
them and requires an explicit budget. Default core ceiling is 128. Optional O2/O3
controls add <=40 only after the RD gate. The core, controls and Test ledgers have
separate ceilings. No historical two-update/eight-video limit is used.

Validation reports pooled actual bitrate, AP50, AP50:95, both BD metrics and
their common integration domains, and all pairwise caps. A changed argmax or a
surrogate increase alone is not research acceptance. Four-clip batches, one seed
and Val4 still limit statistical conclusions even if RD improves.

## Verification status

See `D51_VERIFICATION.json` and `D51_ARTIFACT_INVENTORY.json` for executed checks
and exact available artifacts. Offline replay uses all four recorded D5 incumbents
independently with their ORIGINAL q0 denominators. It is not a chained D5.1 run
and cannot infer RD performance for newly proposed actions.

D5.1 native/Kaggle full-episode collection, actual donor replay on recreated BDD
pixels, interrupted Kaggle resume and resulting bitrate–mAP remain unverified
until those stages execute on the pinned Linux binaries and authentic dataset.
Local unit fixtures are not native evidence. No full training, Validation,
new native encode or Test30 was run during this implementation.

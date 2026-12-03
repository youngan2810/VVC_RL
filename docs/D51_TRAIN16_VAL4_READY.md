# D5.1 Train16 → Val4 notebook

Open `notebooks/VVC_RL_D51_Train16_Val4_Ready_Kaggle.ipynb` on Kaggle, retain the six preflight inputs, GPU T4 and Internet ON, then Run All. This notebook explicitly enables training and post-training Validation. Test30 and additional unconditional controls remain disabled.

Inputs (ZIP or Kaggle-extracted directory):

1. Original `VVC_RL_D51_SOURCE`.
2. `D5_FROZEN_D4_BEST30`.
3. Original Linux `D4_TOOLCHAIN`.
4. `D5_TRAIN16_REFERENCE_CACHE`.
5. Original D5 donor `d5_train16_SAFE`.
6. BDD Driving Video with Object Tracking, including `mot_labels.parquet`.

The configuration cell contains input paths. A prepared kernel reuses its authenticated configuration, runtime and staged donor. A fresh session bootstraps the same pinned base and embedded I/O overlay. No new source archive or preflight input is required. The reviewed preflight summary and provenance are embedded; the full 522-member preflight archive was reviewed separately. No native smoke or exhaustive inventory is repeated; sealed references still undergo full verification before first use.

Run order: four updates × four distinct locked Train videos; save all four immutable checkpoints; then deterministic Validation of all four checkpoints on four videos × five rates. The existing selection rule requires all 20 cap checks and finite QPA BD-rate AP50:95, minimizes that BD-rate, breaks ties by BD-mAP then earliest update. No eligible candidate means no selected checkpoint. Selection alone does not establish improvement over D4/fixed.

Download `/kaggle/working/D51_TRAIN16_VAL4_RESULTS.zip` and send that single file for analysis. It contains checkpoints, selection, bitrate/AP/BD reports, learning evidence, provenance, encode ledger and logs. An ordinary Python failure or interruption is also packaged with failure status; it is never reported as successful training.

Incremental recovery is retained at `/kaggle/working/d51_train16_RECOVERY/`; the launcher also creates `/kaggle/working/D51_RECOVERY_SAFE.zip`. Existing bound local output resumes automatically. For a new session set `RESTORE_SAFE` to an attached D5.1 recovery ZIP/folder or complete D5.1 SAFE. Preserve source-container mode, runtime, inputs, device and encode ceiling. Uncertain native reservations remain counted and are not silently retried. A forced kernel/session termination cannot execute the final export: preserve the recovery directory or the most recent recovery ZIP through Kaggle outputs.

The base source remains `7b50b2a36a7cb97f39a74aef1141b8343a962be7`, functional fingerprint `367a8f4c768294ff23ef1f236eec0d88d3c80b57d50889cdc1885f58882f376e`; I/O overlay SHA256 is `d23a95d96d6eb61771c347dab25c6edc5adcea093f6c7a4a558c98886cf7dd0f`. The launcher is embedded outside that immutable tree and records its own SHA256. The learning algorithm, source manifest, native code and D4 checkpoint are unchanged.

Budget ceiling remains 128 new core encodes: at most 48 training plus 80 Validation when compatible references are available; exact donor/alias reuse can reduce this. Missing reference encodes consume the same ledger ceiling, so the ceiling does not guarantee completion without the required reference cache. No extra native encode is used to check this launcher.

Verification: notebook cells compile; launcher authorization, training-before-Validation, failure/checkpoint preservation and SAFE export are covered by orchestration tests. Readiness was checked against the actual immutable base source and reviewed preflight identity without constructing a training Run. These tests are not a real Kaggle Train16/Val4 execution. The previously received Kaggle native preflight passed; actual D5.1 learning performance and interrupted real training resume remain to be observed.

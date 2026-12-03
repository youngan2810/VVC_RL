# D5.1 I/O fix — apply in the current Kaggle session

No change to the learner, 15 features, 33 parameters, options, H=8, prior,
reward/cap, paired sampling, estimator, optimizer or Train16–Val4–Test30 protocol.
The original source ZIP remains pinned to functional commit
`7b50b2a36a7cb97f39a74aef1141b8343a962be7`. The overlay's own SHA256 is added to
the source/checkpoint binding. No original manifest or historical result is edited.

## Current session: no new input uploads or bootstrap

1. Interrupt the slow inventory cell. Do not restart the kernel.
2. Open `VVC_RL_D51_Current_Session_IO_Patch.ipynb` and copy its single code cell
   into a new cell in the existing Kaggle notebook. Alternatively, paste the
   contents of `D51_CURRENT_SESSION_IO_PATCH.py` into that cell.
3. Run the new cell. It reuses the existing `cfg_path`/`cfg`, dependencies, native
   tools, source runtime and donor staging. It runs metadata inventory only.
4. Expect `D51_INVENTORY_METADATA 1 / 76` through `76 / 76`, then a completion
   message. This does not claim all reference payloads have been verified.
5. Continue using the existing training/Validation cells only when authorized.
   The patch does not turn on any experiment flag or invoke an encoder.

An experiment already started under the old source binding is not silently
migrated. The patch is intended for the current pre-training inventory stage.
In-memory verification records belong to this patched session; console logs of
earlier verification are never treated as a substitute for an integrity proof.

## New sessions

Use `VVC_RL_D51_Train16_IOFix_Kaggle.ipynb` with exactly the same six inputs.
Copy the working input paths from the current configuration, including the real
donor path. The I/O overlay is embedded, so no new source ZIP or dataset upload
is required. Existing source-container and method validation remains active.
Preflight no longer reruns implementation unit tests on Kaggle.

## Verification and local cache

Inventory reads source/native/checkpoint identity and reference metadata/index.
It neither calls the full sealed-episode verifier nor proves action equivalence.
Budget estimates are explicitly provisional until first-use checks succeed.

At first actual use, every sealed member is checked. Kaggle Input episodes are
copied to `/kaggle/working/d51_verified_cache` while their hashes are checked;
the original semantic verifier then runs locally. Subsequent state/prefix/suffix
replay reads the verified local copy. Progress is reported every 128 files.
The successful result is shared by training and Validation within the kernel.
Local stat guards detect changes to verified copies; failed/corrupt verification
is never memoized as successful. A new kernel starts with no persisted trust.
Donor continuation, original proposal and exact control-history checks remain.

## Durable incremental recovery

Before and after each encode, checkpoint publication and the encode ledger are
committed to `<OUTPUT>_RECOVERY/CURRENT.json` and content-addressed ZIP objects.
New sealed episodes are compressed once. Later saves compress only changed/new
files, including the current checkpoint pointer and ledger. Object files are
durable and checked before the CURRENT pointer is atomically replaced.
The reservation remains committed BEFORE native launch; uncertain interrupted
attempts cannot disappear from the budget after recovery.

The recovery folder is the live recovery artifact. An old conventional SAFE ZIP
is not automatically refreshed after each encode. Keep CURRENT.json together
with its `objects/` directory when saving/downloading interrupted Kaggle outputs.
To make a portable recovery ZIP without re-compressing historical evidence:

```python
io_layer.pack_recovery(OUTPUT, '/kaggle/working/D51_RECOVERY_SAFE.zip')
```

The updated notebook's final export cell also creates the conventional
`D51_RESULTS_SAFE.zip` once on demand/completion. It remains compatible with the
existing SAFE importer and offline analysis. The notebook accepts either a
conventional SAFE or the incremental recovery ZIP/directory via `RESTORE_SAFE`.
Restore verifies object and member hashes before publishing an empty destination;
compressed objects are carried forward verbatim for subsequent saves.

## Checks actually run

- Eight focused I/O tests: corruption before use, one successful verifier call
  across instances, local cache mutation, unchanged-method/weights checks,
  delta compression, recovery of the reserved ledger, round-trip restore and
  rejection of corrupt recovery objects.
- Metadata integration against the actual locked cache/donor metadata: 76/76
  roles represented, with full verifiers, native constructor and learner update
  patched to fail if called. Zero such calls occurred. Local measured inventory
  time was about 22.18 seconds; this is not a Kaggle timing claim.
- Both notebooks' code cells compile; original base source pin and all experiment
  flags remain unchanged. No new training or native encode was executed.

Kaggle wall-clock speed and actual interruption/recovery on Kaggle remain to be
observed. Metadata inventory passing is not native or bitrate–mAP evidence.

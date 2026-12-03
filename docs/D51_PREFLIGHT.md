# D5.1 preflight-only notebook

Use `notebooks/VVC_RL_D51_Preflight_Kaggle.ipynb` with the same six inputs.
Run all three code cells. There are no training, Validation or Test execution cells.

In an existing prepared kernel the notebook reuses D51_CONFIG.json, source,
dependencies, binaries and staged donor data. It does not repeat bootstrap or
donor extraction. In a fresh kernel it uses the pinned bootstrap and embedded
I/O overlay; check the input paths in Configuration. A separately attached donor
can be found by its exact payload-hash marker, using a bounded directory search
that does not traverse episode files or Test directories.

The notebook performs:

1. Metadata-only reference inventory with progress and provisional budget.
2. Pinned detector-file identity, pycocotools version and configured GPU checks.
3. Five synthetic native encodes, 32 pictures each: direct D4, D51 all O0,
   mixed H8 options, and paired base/branch with common random numbers.
4. Validation of actual bitstreams, independent-decoder/audit results, O0/D4
   equality, H8/action/ROI mapping, paired prefix and divergent live suffix states.

Complete existing native smoke evidence with matching binary/checkpoint identity
may be reused after validation. A corrupt completed cache fails explicitly.
An incomplete previous directory is preserved; a fresh attempt uses a unique
output directory, and actual observed starts are recorded separately.

One final file is exported automatically:

`/kaggle/working/D51_PREFLIGHT_RESULTS.zip`

It contains D51_PREFLIGHT_SUMMARY.json, D51_PREFLIGHT_INVENTORY.json, full setup
and preflight logs, PREFLIGHT_ENCODES.json, source/environment provenance,
native reports, streams, traces, commands, decoder/encoder logs and a member-hash
manifest. Raw YUV/reconstruction files are excluded. Send this ZIP, not a source
bundle. Setup/native errors and ordinary interruption also produce a FAIL or
INTERRUPTED bundle. A hard kernel/VM loss can prevent final packaging; preserve
the unique preflight run directory in that situation.

PASS_PREFLIGHT covers metadata and synthetic native mechanics. Full reference
integrity, real Train donor compatibility and source/GT loading remain enforced
at actual use. This is not BDD/AP end-to-end verification or evidence of improved
bitrate–mAP. No Agent update is performed.

Release checks: four packaging/orchestration/notebook tests passed, including
failure ZIP generation, manifest hashes, exclusion of raw YUV and absence of
training/Validation/Test execution cells. No new native encode or training was
run by the implementation agent; the requested native checks run on Kaggle.

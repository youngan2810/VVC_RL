"""Generate a pinned, opt-in D5.1 Kaggle notebook after functional commit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'))
from vvcrl.config import digest
from vvcrl.d51_run import BEST30_FILE_SHA256
from d51_bundle import bundle


def notebook(root, manifest, sha, manifest_sha, commit):
    root = Path(root)
    metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
    config = f'''# GPU T4, Internet ON. Paths may be ZIPs or Kaggle-extracted folders.
SOURCE_COMMIT = {commit!r}
EXPECTED_BUNDLE_SHA256 = {sha!r}
EXPECTED_SOURCE_MANIFEST_SHA256 = {manifest_sha!r}
EXPECTED_SOURCE_FINGERPRINT = {manifest['functional_fingerprint']!r}
SOURCE_BUNDLE = '/kaggle/input/datasets/thanhanhihi/d5source/VVC_RL_D51_SOURCE'
INPUT = '/kaggle/input/datasets/robikscube/driving-video-with-object-tracking'
TOOLS = '/kaggle/working/d51_tools'
PREPARE_DETECTOR = True
TOOLCHAIN_PACKAGE = '/kaggle/input/datasets/thanhanhihi/d5source/D4_TOOLCHAIN'
D4_PACKAGE = '/kaggle/input/datasets/thanhanhihi/d5source/D5_FROZEN_D4_BEST30'
REFERENCE_PACKAGE = '/kaggle/input/datasets/thanhanhihi/d5source/D5_TRAIN16_REFERENCE_CACHE'
DONOR_PACKAGE = '/kaggle/input/datasets/thanhanhihi/d5source/d5_train16_SAFE'
REFERENCE_BINDING_SHA256 = 'd10b28549e9bc1c03160a161e6d0b12042c44339d5e05932828e94c95d78d110'
TOOLCHAIN_PACKAGE_SHA256 = '915be5ed02234d63a1639c31288c403508a00742644cd50742b90872d32f95d0'
D4_PACKAGE_SHA256 = '84e1e63d54003c9145ab73e34b140868b8670e13f9f8c559024190a45ff6911a'
REFERENCE_PACKAGE_SHA256 = '98b347cafb6d1b23778107570c89d251e9c75d9567804d20bdbc2cb9f15a10ff'
D4_CHECKPOINT_SHA256 = {BEST30_FILE_SHA256!r}
OUTPUT = '/kaggle/working/d51_train16'
RESTORE_SAFE = '' # optional D5.1 SAFE ZIP or extracted SAFE directory; never D5 resume
MAX_NEW_ENCODES = 128 # conservative core ceiling; <=119 only after exact donor/alias reuse
DEVICE = 'cuda:0'
RUN_TRAINING = False # set True only after explicit training approval
RUN_NATIVE_SMOKE = False # optional 5 short synthetic native checks, 160 pictures total
RUN_VALIDATION = False # separate cell, only after all 4 updates
RUN_UNCONDITIONAL = False # O2 and O3; candidate must first beat D4 and fixed
RUN_TEST30 = False # requires separate future Test30 approval; never used for selection
RESUME = False
'''
    bootstrap = (root/'scripts/d51_kaggle_bootstrap.py').read_text()
    bootstrap += '''
from vvcrl.d51_inputs import stage_donor
DONOR_ROOTS = [str(stage_donor(DONOR_PACKAGE, '/kaggle/working/d51_inputs/donor'))] if DONOR_PACKAGE else []
print('D51_INPUTS_READY; no Agent update performed', flush=True)
'''
    preflight = '''# Preflight: inventory and mathematical/workflow tests only; zero optimizer updates.
from vvcrl.d51_run import main
from vvcrl.artifacts import import_run
from vvcrl.d51_inputs import locate
if RESTORE_SAFE and not pathlib.Path(OUTPUT).exists():
    restore = locate(RESTORE_SAFE)
    if restore.is_dir():
        payload = restore/'VVC_RL_payload.bin'
        assert file_sha(payload)==(restore/'payload_sha256.txt').read_text().strip()
        restore = payload
    import_run(restore, OUTPUT)
    RESUME = True
cfg = dict(input=INPUT, tools=TOOLS, toolchain=TOOLCHAIN, d4_checkpoint=D4_CHECKPOINT,
    d4_checkpoint_sha256=D4_CHECKPOINT_SHA256, source_manifest=str(runtime/'D51_SOURCE.json'),
    source_bundle=str(archive), source_bundle_sha256=RUNTIME_BUNDLE_SHA256,
    output=OUTPUT, reference_roots=REFERENCE_ROOTS, donor_roots=DONOR_ROOTS,
    max_new_encodes=MAX_NEW_ENCODES, device=DEVICE)
cfg_path = pathlib.Path('/kaggle/working/D51_CONFIG.json')
cfg_path.write_text(json.dumps(cfg, indent=2))
subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(runtime/'tests'),
                '-p', 'test_d51.py', '-q'], cwd=runtime, check=True)
import threading, time
finished = threading.Event()
def heartbeat():
    started=time.monotonic()
    while not finished.wait(30): print('D51_PREFLIGHT_VERIFYING', round(time.monotonic()-started), 'seconds; no training', flush=True)
thread=threading.Thread(target=heartbeat, daemon=True); thread.start()
try:
    inventory=main(['--config',str(cfg_path),'--inventory'])
finally:
    finished.set(); thread.join(timeout=1)
assert MAX_NEW_ENCODES>=inventory['total_upper_bound_to_first_evaluation'], 'Missing reference caches: review inventory and explicit core encode ceiling'
pathlib.Path('/kaggle/working/D51_PREFLIGHT_INVENTORY.json').write_text(json.dumps(inventory,indent=2))
print('D51_PREFLIGHT_COMPLETE; native full-episode donor replay remains checked at actual collection', flush=True)
if RUN_NATIVE_SMOKE:
    import torch
    from vvcrl.d51_run import load_toolchain
    frozen=torch.load(D4_CHECKPOINT, map_location='cpu', weights_only=True)
    binaries=load_toolchain(TOOLCHAIN, frozen['binding']['binary_sha256'])
    smoke_output=pathlib.Path('/kaggle/working/d51_native_smoke')
    assert not smoke_output.exists(), 'Preserve previous smoke evidence; choose a new output explicitly'
    subprocess.run([sys.executable,str(runtime/'scripts/d51_native_smoke.py'),
        '--encoder',str(binaries['encoder']),'--decoder',str(binaries['decoder']),
        '--checkpoint',D4_CHECKPOINT,'--output',str(smoke_output)],cwd=runtime,check=True)
'''
    training = '''# Training only: all 16 locked Train videos, 4 updates; no Validation here.
if RUN_TRAINING:
    args=['--config',str(cfg_path),'--train','--authorize-training']
    if RESUME or pathlib.Path(OUTPUT).exists(): args+=['--resume']
    main(args)
    RESUME=True
else: print('D51_TRAINING_DISABLED: await explicit approval', flush=True)
'''
    validation = '''# Only after ALL training: deterministic 4 checkpoints x 4 videos x 5 rates.
if RUN_VALIDATION:
    main(['--config',str(cfg_path),'--resume','--validate','--authorize-validation'])
else: print('D51_VALIDATION_DISABLED', flush=True)
if RUN_UNCONDITIONAL:
    main(['--config',str(cfg_path),'--resume','--unconditional','--authorize-validation'])
'''
    test = '''# Future held-out evaluation ONLY after separate approval. No tuning/selection.
if RUN_TEST30:
    main(['--config',str(cfg_path),'--resume','--test','--authorize-test'])
else: print('D51_TEST30_DISABLED', flush=True)
'''
    export = '''# Run this cell after interruption or completion; original inputs remain read-only.
from vvcrl.artifacts import export_run
if pathlib.Path(OUTPUT).exists():
    final_zip=export_run(OUTPUT, pathlib.Path('/kaggle/working/D51_RESULTS_SAFE.zip'))
    print('Download:',final_zip, flush=True)
else: print('No training run created; inventory is /kaggle/working/D51_PREFLIGHT_INVENTORY.json')
'''
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': '# D5.1 Temporal-Option RL â€” Train16 / post-training Val4\n\nImmutable source; original D5/D4 remain unchanged. Set input paths in cell 1. Preflight does not update the Agent. Training, Validation, optional controls and Test have separate explicit flags. Download SAFE results for offline review. No bitrateâ€“mAP improvement is claimed by preflight tests.\n'}]
    for text in (config, bootstrap, preflight, training, validation, test, export):
        compile(text, 'D51 notebook cell', 'exec')
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text})
    for i, cell in enumerate(cells): cell['id'] = f'd51-{i:02d}'
    return {'nbformat': 4, 'nbformat_minor': 5, 'metadata': metadata, 'cells': cells}


def make(root, path, commit):
    manifest = bundle(root, path, commit)
    with zipfile.ZipFile(path) as z: mh = hashlib.sha256(z.read('D51_SOURCE.json')).hexdigest()
    n = notebook(root, manifest, digest(path), mh, commit)
    target = Path(root)/'notebooks/VVC_RL_D51_Train16_Kaggle.ipynb'
    target.write_bytes((json.dumps(n, indent=2)+'\n').encode())
    return target


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--bundle', required=True); p.add_argument('--commit')
    args=p.parse_args()
    commit=args.commit or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    print(make(ROOT,args.bundle,commit))

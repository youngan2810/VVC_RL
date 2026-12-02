"""Publish D5 launcher metadata AFTER the tested functional source is committed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'))
from d5_bundle import bundle
from vvcrl.config import digest
from vvcrl.d5_run import BEST30_FILE_SHA256


def make(root, bundle_path, commit):
    root, bundle_path = Path(root), Path(bundle_path)
    manifest = bundle(root, bundle_path, commit)
    sha = digest(bundle_path)
    inventory = json.loads((root/'docs/D5_ARTIFACT_INVENTORY.json').read_text()) if (root/'docs/D5_ARTIFACT_INVENTORY.json').exists() else {}
    config = f'''# Attach source ZIP, original D4 best30, exact D4 Linux toolchain,
# detector tools, BDD videos+mot_labels.parquet, and unpacked reference SAFE.
SOURCE_COMMIT = {commit!r}
EXPECTED_BUNDLE_SHA256 = {sha!r}
EXPECTED_SOURCE_FINGERPRINT = {manifest['functional_fingerprint']!r}
SOURCE_BUNDLE = '/kaggle/input/REPLACE-D5-SOURCE/VVC_RL_D5_SOURCE.zip'
INPUT = '/kaggle/input/REPLACE-BDD'
TOOLS = '/kaggle/working/d5_tools'
PREPARE_DETECTOR = True  # pinned source/weights only; no encoder build or training
TOOLCHAIN_PACKAGE = '/kaggle/input/REPLACE-D4-TOOLCHAIN/VVC_RL_D4_full-clip_seed20261120_ad4ae62a_TOOLCHAIN.zip'
D4_PACKAGE = '/kaggle/input/REPLACE-D4-BEST30/D5_FROZEN_D4_BEST30.zip'
REFERENCE_PACKAGE = '/kaggle/input/REPLACE-D5-REFERENCES/D5_REFERENCE_CACHE.zip'
TOOLCHAIN_PACKAGE_SHA256 = {inventory.get('toolchain_zip_sha256','REPLACE_WITH_ORIGINAL_TOOLCHAIN_SHA256')!r}
D4_PACKAGE_SHA256 = {inventory.get('checkpoint_zip_sha256','REPLACE_WITH_CHECKPOINT_PACKAGE_SHA256')!r}
REFERENCE_PACKAGE_SHA256 = {inventory.get('cache_zip_sha256','REPLACE_WITH_REFERENCE_PACKAGE_SHA256')!r}
D4_CHECKPOINT_SHA256 = {BEST30_FILE_SHA256!r}
OUTPUT = '/kaggle/working/d5'
RESTORE_SAFE = ''  # optional prior D5 SAFE ZIP, into a new empty OUTPUT
MAX_NEW_ENCODES = 44  # includes missing references and failed native attempts
DEVICE = 'cuda:0'
RUN_TRAINING = False
RUN_VALIDATION = False
RUN_UNCONDITIONAL = False
RESUME = False
'''
    bootstrap = '''import hashlib, json, pathlib, sys, zipfile, subprocess
archive = pathlib.Path(SOURCE_BUNDLE)
def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
assert file_sha(archive)==EXPECTED_BUNDLE_SHA256, 'Wrong source bundle'
runtime=pathlib.Path('/kaggle/working/d5_runtime')
runtime.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    m=json.loads(z.read('D5_SOURCE.json'))
    assert m['functional_commit']==SOURCE_COMMIT
    assert m['functional_fingerprint']==EXPECTED_SOURCE_FINGERPRINT
    assert len(z.namelist())==len(set(z.namelist()))
    assert set(z.namelist())==set(m['files'])|{'D5_SOURCE.json'}
    for name in z.namelist():
        target=(runtime/name).resolve()
        assert '\\\\' not in name and target.is_relative_to(runtime.resolve())
        content=z.read(name)
        assert name=='D5_SOURCE.json' or hashlib.sha256(content).hexdigest()==m['files'][name]
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists(): assert target.read_bytes()==content, 'Runtime was modified'
        else: target.write_bytes(content)
sys.path.insert(0,str(runtime))
# Preserve the Kaggle PyTorch/CUDA build.
subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check',
    'setuptools==80.9.0','gitpython==3.1.45','requests','PyYAML','pandas',
    'pyarrow','pycocotools==2.0.11','seaborn','scipy','pillow','tqdm',
    'psutil','opencv-python-headless'],check=True)
subprocess.run(['apt-get','update','-qq'],check=True)
subprocess.run(['apt-get','install','-y','-qq','git','ffmpeg','libswscale-dev','libavutil-dev'],check=True)
from vvcrl.data import DETECTOR_ID
from scripts.setup_kaggle import pinned_repo
if PREPARE_DETECTOR:
    import urllib.request
    tools=pathlib.Path(TOOLS);tools.mkdir(parents=True,exist_ok=True)
    pinned_repo('https://github.com/ultralytics/yolov5.git',tools/'yolov5',DETECTOR_ID['source'])
    weights=tools/'yolov5n.pt'
    if not weights.exists():
        temporary=weights.with_suffix('.download')
        urllib.request.urlretrieve('https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.pt',temporary)
        assert file_sha(temporary)==DETECTOR_ID['weights']
        temporary.replace(weights)
    assert file_sha(weights)==DETECTOR_ID['weights']
from vvcrl.locked.pixels import verify_conversion
print('D5_RGB_PROTOCOL',verify_conversion())
from vvcrl.d5_run import source_binding
print(source_binding(runtime,runtime/'D5_SOURCE.json',archive,EXPECTED_BUNDLE_SHA256))
def stage_package(package,destination,expected_sha):
    assert file_sha(package)==expected_sha, 'Wrong input artifact package'
    destination=pathlib.Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        for name in z.namelist():
            target=(destination/name).resolve()
            assert '\\\\' not in name and target.is_relative_to(destination.resolve())
            if name.endswith('/'): target.mkdir(parents=True,exist_ok=True); continue
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                with z.open(name) as f:
                    assert file_sha(target)==hashlib.sha256(f.read()).hexdigest(), 'Staged artifact changed'
            else:
                import shutil
                with z.open(name) as src,target.open('wb') as dst: shutil.copyfileobj(src,dst)
stage_package(TOOLCHAIN_PACKAGE,'/kaggle/working/d5_inputs/native',TOOLCHAIN_PACKAGE_SHA256)
stage_package(D4_PACKAGE,'/kaggle/working/d5_inputs/d4',D4_PACKAGE_SHA256)
stage_package(REFERENCE_PACKAGE,'/kaggle/working/d5_inputs/references',REFERENCE_PACKAGE_SHA256)
TOOLCHAIN='/kaggle/working/d5_inputs/native/manifest.json'
D4_CHECKPOINT='/kaggle/working/d5_inputs/d4/best_validation.pt'
REFERENCE_ROOTS=['/kaggle/working/d5_inputs/references']
'''
    run = '''from vvcrl.d5_run import main
from vvcrl.artifacts import import_run
if RESTORE_SAFE:
    assert not pathlib.Path(OUTPUT).exists(), 'Restore needs an empty destination'
    import_run(RESTORE_SAFE,OUTPUT)
    RESUME=True
cfg=dict(input=INPUT,tools=TOOLS,toolchain=TOOLCHAIN,d4_checkpoint=D4_CHECKPOINT,
    d4_checkpoint_sha256=D4_CHECKPOINT_SHA256,source_manifest=str(runtime/'D5_SOURCE.json'),
    source_bundle=SOURCE_BUNDLE,source_bundle_sha256=EXPECTED_BUNDLE_SHA256,
    output=OUTPUT,reference_roots=REFERENCE_ROOTS,max_new_encodes=MAX_NEW_ENCODES,device=DEVICE)
cfg_path=pathlib.Path('/kaggle/working/D5_CONFIG.json')
cfg_path.write_text(json.dumps(cfg,indent=2))
main(['--dry-run'])  # zero encoder/detector/training activity
inventory=main(['--config',str(cfg_path),'--inventory'])
if RUN_TRAINING or RUN_VALIDATION or RUN_UNCONDITIONAL:
    assert MAX_NEW_ENCODES>=inventory['total_upper_bound_to_first_evaluation'], 'Missing reference caches: approve the explicit inventory budget before training'
    args=['--config',str(cfg_path)]
    if RESUME: args+=['--resume']
    if RUN_TRAINING: args+=['--train','--authorize-training']
    if RUN_VALIDATION: args+=['--validate','--authorize-validation']
    if RUN_UNCONDITIONAL: args+=['--unconditional','--authorize-validation']
    main(args)
else:
    print('INVENTORY ONLY. Await explicit training approval; no experiment ran.')
'''
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source':
              '# D5 Temporal-Option RL — approved method\n\n'
              'Defaults to inventory only. Training and Validation require separate explicit switches. '
              'The source is immutable; original D4 artifacts are read-only. '
              'A failed/interrupted native attempt is recorded and never silently retried.\n'},
             *[{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}
               for s in (config, bootstrap, run)]]
    for index, cell in enumerate(cells):
        cell['id'] = f'd5-{index:02d}'
    notebook = {'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'cells': cells}
    path = root/'notebooks/VVC_RL_D5_Temporal_Option_Mini_Kaggle.ipynb'
    path.write_bytes((json.dumps(notebook, indent=2)+'\n').encode('utf-8'))
    return path


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',required=True);p.add_argument('--commit')
    a=p.parse_args();commit=a.commit or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    print(make(ROOT,a.bundle,commit))

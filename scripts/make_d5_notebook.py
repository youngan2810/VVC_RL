"""Publish D5 launcher metadata AFTER the tested functional source is committed."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'))
from d5_bundle import bundle
from vvcrl.config import digest
from vvcrl.d5_run import BEST30_FILE_SHA256


def make(root, bundle_path, commit):
    root, bundle_path = Path(root), Path(bundle_path)
    manifest = bundle(root, bundle_path, commit)
    sha = digest(bundle_path)
    inventory_path = root/'docs/D5_TRAIN16_ARTIFACT_INVENTORY.json'
    inventory = json.loads(inventory_path.read_text()) if inventory_path.exists() else {}
    cache = root/'dist/D5_TRAIN16_REFERENCE_CACHE.zip'
    binding_sha = hashlib.sha256(zipfile.ZipFile(cache).read('TRAIN_BINDING.json')).hexdigest() if cache.exists() else 'FIXTURE'
    manifest_sha = hashlib.sha256(zipfile.ZipFile(bundle_path).read('D5_SOURCE.json')).hexdigest()
    config = f'''# Attach source ZIP, original D4 best30, exact D4 Linux toolchain,
# detector tools, BDD videos+mot_labels.parquet, and unpacked reference SAFE.
SOURCE_COMMIT = {commit!r}
EXPECTED_BUNDLE_SHA256 = {sha!r}
EXPECTED_SOURCE_FINGERPRINT = {manifest['functional_fingerprint']!r}
EXPECTED_SOURCE_MANIFEST_SHA256 = {manifest_sha!r}
SOURCE_BUNDLE = '/kaggle/input/datasets/thanhanhihi/d5source/VVC_RL_D5_TRAIN16_SOURCE'
INPUT = '/kaggle/input/datasets/robikscube/driving-video-with-object-tracking'
TOOLS = '/kaggle/working/d5_tools'
PREPARE_DETECTOR = True  # pinned source/weights only; no encoder build or training
TOOLCHAIN_PACKAGE = '/kaggle/input/datasets/thanhanhihi/d5source/D4_TOOLCHAIN'
D4_PACKAGE = '/kaggle/input/datasets/thanhanhihi/d5source/D5_FROZEN_D4_BEST30'
REFERENCE_PACKAGE = '/kaggle/input/datasets/thanhanhihi/d5source/D5_TRAIN16_REFERENCE_CACHE'
REFERENCE_BINDING_SHA256 = {binding_sha!r}
TOOLCHAIN_PACKAGE_SHA256 = '915be5ed02234d63a1639c31288c403508a00742644cd50742b90872d32f95d0'
D4_PACKAGE_SHA256 = '84e1e63d54003c9145ab73e34b140868b8670e13f9f8c559024190a45ff6911a'
REFERENCE_PACKAGE_SHA256 = {inventory.get('cache_zip_sha256','REPLACE_WITH_REFERENCE_PACKAGE_SHA256')!r}
D4_CHECKPOINT_SHA256 = {BEST30_FILE_SHA256!r}
OUTPUT = '/kaggle/working/d5_train16'
RESTORE_SAFE = ''  # optional prior D5 SAFE ZIP, into a new empty OUTPUT
MAX_NEW_ENCODES = 137  # 48 Train + 80 checkpoint Validation + 9 missing fixed references
DEVICE = 'cuda:0'
RUN_TRAINING = True
RUN_VALIDATION = True
RUN_UNCONDITIONAL = False
RESUME = False
'''
    bootstrap = '''import hashlib, json, pathlib, sys, zipfile, subprocess
archive = pathlib.Path(SOURCE_BUNDLE)
if not archive.exists() and pathlib.Path(str(archive)+'.zip').is_file():
    archive=pathlib.Path(str(archive)+'.zip')
def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
# Kaggle may extract uploaded ZIPs. Verify the pinned manifest + EVERY member,
# then bind the locally repacked container under its actual hash (not the original).
SOURCE_ORIGINAL_SHA_VERIFIED = archive.is_file()
if archive.is_dir():
    assert file_sha(archive/'D5_SOURCE.json')==EXPECTED_SOURCE_MANIFEST_SHA256, 'Wrong extracted source version'
    source_root=archive
    manifest=json.loads((source_root/'D5_SOURCE.json').read_text())
    archive=pathlib.Path('/kaggle/working/VVC_RL_D5_TRAIN16_SOURCE_REPACKED.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,expected in sorted(manifest['files'].items()):
            p=(source_root/name).resolve()
            assert p.is_relative_to(source_root.resolve()) and file_sha(p)==expected, name
            info=zipfile.ZipInfo(name,date_time=(2026,12,2,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
        info=zipfile.ZipInfo('D5_SOURCE.json',date_time=(2026,12,2,0,0,0))
        z.writestr(info,(source_root/'D5_SOURCE.json').read_bytes())
    RUNTIME_BUNDLE_SHA256=file_sha(archive)
else:
    assert file_sha(archive)==EXPECTED_BUNDLE_SHA256, 'Wrong source bundle'
    RUNTIME_BUNDLE_SHA256=EXPECTED_BUNDLE_SHA256
runtime=pathlib.Path('/kaggle/working/d5_train16_runtime')
runtime.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    m=json.loads(z.read('D5_SOURCE.json'))
    assert hashlib.sha256(z.read('D5_SOURCE.json')).hexdigest()==EXPECTED_SOURCE_MANIFEST_SHA256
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
print(source_binding(runtime,runtime/'D5_SOURCE.json',archive,RUNTIME_BUNDLE_SHA256))
print('SOURCE_CONTAINER_PROVENANCE',dict(original_archive_verified=SOURCE_ORIGINAL_SHA_VERIFIED,
    original_sha256=EXPECTED_BUNDLE_SHA256,runtime_sha256=RUNTIME_BUNDLE_SHA256))
def stage_package(package,destination,expected_sha):
    package=pathlib.Path(package)
    if not package.exists() and pathlib.Path(str(package)+'.zip').is_file():
        package=pathlib.Path(str(package)+'.zip')
    if package.is_dir():
        # Internal checkpoint/native hashes and every selected episode seal are
        # verified by the unchanged D5 inventory before any experimental encode.
        if package==pathlib.Path(REFERENCE_PACKAGE):
            assert file_sha(package/'TRAIN_BINDING.json')==REFERENCE_BINDING_SHA256
        import shutil
        destination=pathlib.Path(destination)
        if not destination.exists(): shutil.copytree(package,destination)
        return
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
    source_bundle=str(archive),source_bundle_sha256=RUNTIME_BUNDLE_SHA256,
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
              '# D5 Train16 — select best of four checkpoints\n\n'
              'Runs four fixed training updates, then all four Validation grids. No Test30. '
              'The source is immutable; original D4 artifacts are read-only. '
              'A failed/interrupted native attempt is recorded and never silently retried.\n'},
             *[{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}
               for s in (config, bootstrap, run)]]
    for index, cell in enumerate(cells):
        cell['id'] = f'd5-{index:02d}'
    notebook = {'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'cells': cells}
    path = root/'notebooks/VVC_RL_D5_Train16_BestVal_Kaggle.ipynb'
    path.write_bytes((json.dumps(notebook, indent=2)+'\n').encode('utf-8'))
    return path


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',required=True);p.add_argument('--commit')
    a=p.parse_args();commit=a.commit or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    print(make(ROOT,a.bundle,commit))

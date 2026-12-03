import hashlib, json, pathlib, sys, zipfile, subprocess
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
    assert file_sha(archive/'D51_SOURCE.json')==EXPECTED_SOURCE_MANIFEST_SHA256, 'Wrong extracted source version'
    source_root=archive
    manifest=json.loads((source_root/'D51_SOURCE.json').read_text())
    archive=pathlib.Path('/kaggle/working/VVC_RL_D51_SOURCE_REPACKED.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,expected in sorted(manifest['files'].items()):
            p=(source_root/name).resolve()
            assert p.is_relative_to(source_root.resolve()) and file_sha(p)==expected, name
            info=zipfile.ZipInfo(name,date_time=(2026,12,2,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
        info=zipfile.ZipInfo('D51_SOURCE.json',date_time=(2026,12,2,0,0,0))
        z.writestr(info,(source_root/'D51_SOURCE.json').read_bytes())
    RUNTIME_BUNDLE_SHA256=file_sha(archive)
else:
    assert file_sha(archive)==EXPECTED_BUNDLE_SHA256, 'Wrong source bundle'
    RUNTIME_BUNDLE_SHA256=EXPECTED_BUNDLE_SHA256
runtime=pathlib.Path('/kaggle/working/d51_runtime')
runtime.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    m=json.loads(z.read('D51_SOURCE.json'))
    assert hashlib.sha256(z.read('D51_SOURCE.json')).hexdigest()==EXPECTED_SOURCE_MANIFEST_SHA256
    assert m['functional_commit']==SOURCE_COMMIT
    assert m['functional_fingerprint']==EXPECTED_SOURCE_FINGERPRINT
    assert len(z.namelist())==len(set(z.namelist()))
    assert set(z.namelist())==set(m['files'])|{'D51_SOURCE.json'}
    for name in z.namelist():
        target=(runtime/name).resolve()
        assert '\\' not in name and target.is_relative_to(runtime.resolve())
        content=z.read(name)
        assert name=='D51_SOURCE.json' or hashlib.sha256(content).hexdigest()==m['files'][name]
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
print('D51_RGB_PROTOCOL',verify_conversion())
from vvcrl.d51_run import source_binding
print(source_binding(runtime,runtime/'D51_SOURCE.json',archive,RUNTIME_BUNDLE_SHA256))
print('SOURCE_CONTAINER_PROVENANCE',dict(original_archive_verified=SOURCE_ORIGINAL_SHA_VERIFIED,
    original_sha256=EXPECTED_BUNDLE_SHA256,runtime_sha256=RUNTIME_BUNDLE_SHA256))
def stage_package(package,destination,expected_sha):
    package=pathlib.Path(package)
    if not package.exists() and pathlib.Path(str(package)+'.zip').is_file():
        package=pathlib.Path(str(package)+'.zip')
    print('D51_INPUT_OPEN',str(package),flush=True)
    if package.is_dir():
        if package==pathlib.Path(REFERENCE_PACKAGE):
            assert file_sha(package/'TRAIN_BINDING.json')==REFERENCE_BINDING_SHA256
        # Input is read-only. All native/checkpoint hashes and episode seals
        # remain checked by D5 inventory. Derived AP is written under OUTPUT.
        print('D51_INPUT_READ_ONLY_READY',str(package),'no directory copy',flush=True)
        return package
    assert package.is_file(), 'Input package not found: '+str(package)
    assert file_sha(package)==expected_sha, 'Wrong input artifact package'
    destination=pathlib.Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        for index,name in enumerate(z.namelist(),1):
            target=(destination/name).resolve()
            assert chr(92) not in name and target.is_relative_to(destination.resolve())
            if name.endswith('/'): target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                with z.open(name) as f:
                    assert file_sha(target)==hashlib.sha256(f.read()).hexdigest(), 'Partial/different staged file: '+name
            else:
                import shutil
                temporary=target.with_name(target.name+'.d51-copy-tmp')
                with z.open(name) as src,temporary.open('wb') as dst: shutil.copyfileobj(src,dst)
                temporary.replace(target)
            if index%500==0:print('D51_INPUT_EXTRACTED',index,'/',len(z.namelist()),flush=True)
    print('D51_INPUT_ZIP_READY',str(destination),flush=True)
    return destination
native_root=stage_package(TOOLCHAIN_PACKAGE,'/kaggle/working/d51_inputs/native',TOOLCHAIN_PACKAGE_SHA256)
d4_root=stage_package(D4_PACKAGE,'/kaggle/working/d51_inputs/d4',D4_PACKAGE_SHA256)
reference_root=stage_package(REFERENCE_PACKAGE,'/kaggle/working/d51_inputs/references',REFERENCE_PACKAGE_SHA256)
TOOLCHAIN=str(native_root/'manifest.json')
D4_CHECKPOINT=str(d4_root/'best_validation.pt')
REFERENCE_ROOTS=[str(reference_root)]

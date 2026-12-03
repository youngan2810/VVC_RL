"""Build a preflight-only Kaggle notebook with one automatic results ZIP."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def build(root=ROOT):
    root=Path(root)
    template=json.loads((root/'notebooks/VVC_RL_D51_Train16_IOFix_Kaggle.ipynb').read_text())
    helper=(root/'vvcrl/d51_preflight.py').read_text(encoding='utf8')
    config='''# Preflight ONLY. Keep existing prepared paths when this kernel has them.
import json, pathlib
_PREPARED_CFG=globals().get('cfg')
_existing=pathlib.Path('/kaggle/working/D51_CONFIG.json')
if _PREPARED_CFG is None and _existing.is_file(): _PREPARED_CFG=json.loads(_existing.read_text())
'''+template['cells'][1]['source'].replace('RUN_NATIVE_SMOKE = False','RUN_NATIVE_SMOKE = True')+'''
REUSE_PREPARED_SESSION = True
PREFLIGHT_ZIP = '/kaggle/working/D51_PREFLIGHT_RESULTS.zip'
NATIVE_SMOKE_CACHE = '/kaggle/working/d51_native_smoke'
# This notebook has no training, Validation or Test execution cells.
'''
    setup=f'''import hashlib, importlib.util, sys, traceback, contextlib, shutil
PREFLIGHT_HELPER_SOURCE={helper!r}
PREFLIGHT_HELPER_SHA256={hashlib.sha256(helper.encode()).hexdigest()!r}
assert hashlib.sha256(PREFLIGHT_HELPER_SOURCE.encode()).hexdigest()==PREFLIGHT_HELPER_SHA256
helper_path=pathlib.Path('/kaggle/working/d51_preflight_runner.py')
helper_path.write_bytes(PREFLIGHT_HELPER_SOURCE.encode())
spec=importlib.util.spec_from_file_location('d51_preflight_runner',helper_path)
preflight_runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(preflight_runner)
setup_log=pathlib.Path('/kaggle/working/D51_PREFLIGHT_SETUP.log')
'''+f'BOOTSTRAP_SOURCE={template["cells"][2]["source"]!r}\nIO_INSTALLER_SOURCE={template["cells"][3]["source"]!r}\n'+'''
try:
    with setup_log.open('w',encoding='utf8',buffering=1) as _log:
        with contextlib.redirect_stdout(preflight_runner.Tee(sys.stdout,_log)),contextlib.redirect_stderr(preflight_runner.Tee(sys.stderr,_log)):
            _reuse=REUSE_PREPARED_SESSION and isinstance(_PREPARED_CFG,dict) and pathlib.Path(_PREPARED_CFG.get('source_manifest','__missing__')).is_file()
            if _reuse:
                cfg=dict(_PREPARED_CFG)
                runtime=pathlib.Path(cfg['source_manifest']).parent
                assert preflight_runner.digest(cfg['source_manifest'])==EXPECTED_SOURCE_MANIFEST_SHA256,'Wrong prepared source manifest'
                sys.path.insert(0,str(runtime))
                OUTPUT=cfg['output']
                print('D51_PREFLIGHT_REUSED_PREPARED_SESSION: no pip/bootstrap/donor restaging',flush=True)
            else:
                # Donor may be attached as a separate Kaggle dataset. Look only
                # for its tiny authenticated marker; never crawl episode files.
                if not pathlib.Path(DONOR_PACKAGE).exists() and not pathlib.Path(DONOR_PACKAGE+'.zip').exists():
                    import os
                    _found=[]
                    _staged=pathlib.Path('/kaggle/working/d51_inputs/donor')
                    if (_staged/'RUN_BINDING.json').is_file() and preflight_runner.digest(_staged/'RUN_BINDING.json')=='81eca79f42faffb83cb275492bbfad04f6d1edeae5b511ce38de438e58b3767a':
                        _found=[_staged]
                    else:
                        for _base,_dirs,_names in os.walk('/kaggle/input'):
                            _p=pathlib.Path(_base)
                            _depth=len(_p.relative_to('/kaggle/input').parts)
                            _dirs[:]=[d for d in _dirs if d not in ('episodes','references','bridge','recon','source_cache','train','val','videos') and 'test' not in d.lower()]
                            if _depth>=6 or 'D5_CACHE_INVENTORY.json' in _names: _dirs[:]=[]
                            if 'payload_sha256.txt' in _names and 'VVC_RL_payload.bin' in _names:
                                if (_p/'payload_sha256.txt').read_text().strip()=='0c21c4490039cfbe9c39bc588217eaa61444bb86dea2b13ce9c5769e96c9b927':_found.append(_p)
                                _dirs[:]=[]
                    if _found:
                        DONOR_PACKAGE=str(sorted(_found)[0]);print('D51_DONOR_AUTOLOCATED',DONOR_PACKAGE,flush=True)
                exec(BOOTSTRAP_SOURCE,globals())
                cfg=dict(input=INPUT,tools=TOOLS,toolchain=TOOLCHAIN,d4_checkpoint=D4_CHECKPOINT,
                    d4_checkpoint_sha256=D4_CHECKPOINT_SHA256,source_manifest=str(runtime/'D51_SOURCE.json'),
                    source_bundle=str(archive),source_bundle_sha256=RUNTIME_BUNDLE_SHA256,
                    output=OUTPUT,reference_roots=REFERENCE_ROOTS,donor_roots=DONOR_ROOTS,
                    max_new_encodes=MAX_NEW_ENCODES,device=DEVICE)
            exec(IO_INSTALLER_SOURCE,globals())
            import vvcrl.d51_run as _run
            assert pathlib.Path(_run.__file__).resolve().parents[1]==runtime.resolve(),'Loaded module differs from prepared source'
            preflight_runner.save('/kaggle/working/D51_PREFLIGHT_ACTIVE_CONFIG.json',cfg)
            cfg_path=pathlib.Path('/kaggle/working/D51_CONFIG.json')
            preflight_runner.save(cfg_path,cfg)
except BaseException:
    _failed=pathlib.Path('/kaggle/working/d51_preflight_setup_failure');_failed.mkdir(exist_ok=True)
    (_failed/'ERROR.log').write_text(traceback.format_exc(),encoding='utf8')
    if setup_log.exists(): shutil.copyfile(setup_log,_failed/'D51_SETUP.log')
    preflight_runner.save(_failed/'D51_PREFLIGHT_SUMMARY.json',dict(status='FAIL',failed_stage='setup',training_performed=False,validation_performed=False,test30_performed=False))
    preflight_runner.package_results(_failed,PREFLIGHT_ZIP)
    print('Download failure evidence:',PREFLIGHT_ZIP,flush=True)
    raise
'''
    run='''# Runs metadata inventory + native smoke. No Agent updates or dataset experiment.
from IPython.display import display, FileLink
try:
    result_zip=preflight_runner.execute(cfg,io_layer,destination=PREFLIGHT_ZIP,
        reuse_native=NATIVE_SMOKE_CACHE,setup_log=setup_log)
finally:
    if pathlib.Path(PREFLIGHT_ZIP).is_file():
        print('SEND THIS ONE FILE:',PREFLIGHT_ZIP,flush=True)
        display(FileLink(PREFLIGHT_ZIP))
'''
    cells=[{'cell_type':'markdown','metadata':{},'source':
        '# D5.1 — Preflight only\n\nRun All. This notebook runs metadata inventory and five short synthetic native checks (160 pictures), then automatically exports **D51_PREFLIGHT_RESULTS.zip**. It never trains or runs Validation/Test30.\n\nUse the same six inputs. In an already prepared kernel, existing configuration/tools/donor staging are reused automatically. For a new kernel, copy the working input paths into Configuration, especially DONOR_PACKAGE. Complete matching native smoke evidence can be reused.\n\nSend only **/kaggle/working/D51_PREFLIGHT_RESULTS.zip** after completion. FAIL evidence is packaged too. A PASS is metadata/native-mechanics readiness, not full BDD/AP or bitrate–mAP validation.\n'}]
    for source in (config,setup,run):
        compile(source,'D51 preflight cell','exec')
        cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':source})
    for i,c in enumerate(cells):c['id']=f'd51-preflight-{i:02}'
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':template['metadata'],'cells':cells}
    path=root/'notebooks/VVC_RL_D51_Preflight_Kaggle.ipynb'
    path.write_bytes((json.dumps(notebook,indent=2)+'\n').encode())
    return path


if __name__=='__main__':print(build())

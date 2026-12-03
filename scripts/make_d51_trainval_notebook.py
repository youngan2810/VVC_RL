"""Build the authorized Train16 -> all-checkpoint Val4 notebook. No execution."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build(root=ROOT,review_archive=None):
    root=Path(root)
    if review_archive is not None:
        review_archive=Path(review_archive)
        with zipfile.ZipFile(review_archive) as z:
            review={'archive_sha256':hashlib.sha256(review_archive.read_bytes()).hexdigest(),
                    'summary':json.loads(z.read('D51_PREFLIGHT_SUMMARY.json')),
                    'provenance':json.loads(z.read('PROVENANCE.json')),
                    'reviewed_manifest_members':len(json.loads(z.read('PREFLIGHT_MANIFEST.json'))['files'])}
    else:
        review=json.loads((root/'docs/D51_PREFLIGHT_REVIEW.json').read_text(encoding='utf8'))
    if review['summary']['status']!='PASS_PREFLIGHT':raise ValueError('Build requires reviewed passing preflight')
    pref=json.loads((root/'notebooks/VVC_RL_D51_Preflight_Kaggle.ipynb').read_text())
    config=pref['cells'][1]['source'].replace('Preflight ONLY.','Train16 followed by Val4.')
    config=config.replace('RUN_TRAINING = False','RUN_TRAINING = True').replace('RUN_VALIDATION = False','RUN_VALIDATION = True')
    config=config.replace('RUN_NATIVE_SMOKE = True','RUN_NATIVE_SMOKE = False')
    config=config[:config.index('PREFLIGHT_ZIP =')]+'''
RESULTS_ZIP='/kaggle/working/D51_TRAIN16_VAL4_RESULTS.zip'
# RESTORE_SAFE may be a D51 recovery ZIP/folder or complete D51 SAFE.
# The reviewed preflight is embedded below; do NOT upload another input for it.
'''
    source=(root/'vvcrl/d51_launch.py').read_text(encoding='utf8')
    setup=f'''import hashlib, importlib.util, sys, traceback, contextlib, shutil
LAUNCHER_SOURCE={source!r}
LAUNCHER_SHA256={hashlib.sha256(source.encode()).hexdigest()!r}
REVIEWED_PREFLIGHT={review!r}
assert hashlib.sha256(LAUNCHER_SOURCE.encode()).hexdigest()==LAUNCHER_SHA256
launcher_path=pathlib.Path('/kaggle/working/d51_trainval_launcher.py')
launcher_path.write_bytes(LAUNCHER_SOURCE.encode())
spec=importlib.util.spec_from_file_location('d51_trainval_launcher',launcher_path)
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
setup_log=pathlib.Path('/kaggle/working/D51_TRAINVAL_SETUP.log')
'''
    old_setup=pref['cells'][2]['source']
    # Keep the already-tested source bootstrap, bounded donor discovery and
    # prepared-session reuse. Remove the preflight runner/helper installation.
    setup+=old_setup[old_setup.index('BOOTSTRAP_SOURCE='):]
    setup=setup.replace('preflight_runner','launcher').replace('PREFLIGHT_ZIP','RESULTS_ZIP')
    setup=setup.replace('d51_preflight_setup_failure','d51_trainval_setup_failure')
    setup=setup.replace('D51_PREFLIGHT_REUSED_PREPARED_SESSION','D51_TRAINVAL_REUSED_PREPARED_SESSION')
    setup=setup.replace('launcher.package_results','launcher.error_export')
    setup=setup.replace("_failed/'D51_PREFLIGHT_SUMMARY.json'","_failed/'D51_TRAINVAL_SUMMARY.json'")
    setup=setup.replace("launcher.save('/kaggle/working/D51_PREFLIGHT_ACTIVE_CONFIG.json',cfg)",
                        "launcher.save('/kaggle/working/D51_TRAINVAL_ACTIVE_CONFIG.json',cfg)")
    setup=setup.replace('\nexcept BaseException:\n',
        "\n            if RESTORE_SAFE:\n                launcher.restore_if_needed(RESTORE_SAFE,OUTPUT,io_layer)\nexcept BaseException:\n")
    setup+='''
print('D51_TRAINVAL_SETUP_READY; no repeated native smoke or full reference inventory',flush=True)
'''
    execute='''# The explicit True flags above authorize this notebook's run.
# One Run object keeps caches/models/GT loaded between training and Validation.
# No unconditional-control stage and no Test30 entry exists in this notebook.
from IPython.display import display,FileLink
try:
    result_zip=launcher.execute(cfg,io_layer,REVIEWED_PREFLIGHT,
        authorize_training=RUN_TRAINING,authorize_validation=RUN_VALIDATION,
        destination=RESULTS_ZIP,setup_log=setup_log)
finally:
    if pathlib.Path(RESULTS_ZIP).is_file():
        print('SEND THIS FILE:',RESULTS_ZIP,flush=True)
        display(FileLink(RESULTS_ZIP))
'''
    recovery='''# Optional: run separately after interruption if a portable recovery ZIP is needed.
# Live CURRENT.json + objects/ are already committed during each native attempt.
if pathlib.Path(OUTPUT).is_dir() and (pathlib.Path(OUTPUT)/'RUN_BINDING.json').is_file():
    recovery_zip=io_layer.pack_recovery(OUTPUT,'/kaggle/working/D51_RECOVERY_SAFE.zip')
    print('Recovery:',recovery_zip,flush=True)
else:print('No initialized training run to recover')
'''
    cells=[{'cell_type':'markdown','metadata':{},'source':
        '# D5.1 — Train16, then all-checkpoint Val4\n\n**Run All starts training and then Validation.** Uses all 16 locked Train videos in four updates, saves all four checkpoints, then validates each on Val4 x five rates and selects best using the locked cap/BD rule. No Test30 or additional unconditional controls.\n\nUse the same six inputs and T4 environment as the passed preflight. A prepared kernel is reused automatically. No extra source ZIP or preflight upload is required; reviewed preflight identity is embedded. No native smoke or exhaustive inventory is repeated. Full reference checks remain required at first use.\n\nAutomatic outputs: **D51_TRAIN16_VAL4_RESULTS.zip**, containing checkpoints, best selection, RD reports, learning evidence and logs; **D51_RECOVERY_SAFE.zip** plus live `d51_train16_RECOVERY/` for resume. A failure is packaged too. Interrupted/uncertain native attempts remain counted and are not silently retried.\n\nFor a new session resume, set RESTORE_SAFE to the recovery ZIP/directory or complete SAFE, retain the same source-container mode, runtime, inputs, device and encode ceiling. A source/environment mismatch is rejected.\n'}]
    for text in (config,setup,execute,recovery):
        compile(text,'D51 TrainVal cell','exec')
        cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text})
    for i,c in enumerate(cells):c['id']=f'd51-trainval-{i:02}'
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':pref['metadata'],'cells':cells}
    path=root/'notebooks/VVC_RL_D51_Train16_Val4_Ready_Kaggle.ipynb'
    path.write_bytes((json.dumps(notebook,indent=2)+'\n').encode())
    return path


if __name__=='__main__':print(build())

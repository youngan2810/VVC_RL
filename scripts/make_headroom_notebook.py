"""Build self-contained extension notebook; original D51 source input stays immutable."""
import ast,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODULES=('d51_launch','headroom_inputs','headroom_episode','headroom_analysis','headroom')


def build(root=ROOT):
    root=Path(root)
    prior=json.loads((root/'notebooks/VVC_RL_D51_Preflight_Kaggle.ipynb').read_text(encoding='utf8'))
    tree=ast.parse(prior['cells'][2]['source'])
    literals={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and
        isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('BOOTSTRAP_SOURCE','IO_INSTALLER_SOURCE')}
    bootstrap=literals['BOOTSTRAP_SOURCE'].split('from vvcrl.d51_inputs import stage_donor')[0]
    bootstrap=bootstrap.replace("reference_root=stage_package(REFERENCE_PACKAGE,'/kaggle/working/d51_inputs/references',REFERENCE_PACKAGE_SHA256)",
        "reference_root=stage_headroom_references(REFERENCE_PACKAGE,'/kaggle/working/headroom_reference_inputs',LOCKED_CASES,REFERENCE_BINDING_SHA256,REFERENCE_PACKAGE_SHA256)")
    config=prior['cells'][1]['source']
    config=config[:config.index('REUSE_PREPARED_SESSION =')]
    config=config.replace("OUTPUT = '/kaggle/working/d51_train16'","OUTPUT = '/kaggle/working/headroom28'")
    config=config.replace('MAX_NEW_ENCODES = 128 # conservative core ceiling; <=119 only after exact donor/alias reuse','MAX_NEW_ENCODES = 28 # all new native attempts, no extra references/smokes')
    config=config.replace('RUN_NATIVE_SMOKE = True','RUN_NATIVE_SMOKE = False')
    config=config.replace("RESTORE_SAFE = '' # optional D5.1 SAFE ZIP or extracted SAFE directory; never D5 resume",
                          "RESTORE_SAFE = '' # optional Headroom recovery/results package; never a D5/D51 run")
    prefixes=('DONOR_PACKAGE =','RUN_TRAINING =','RUN_NATIVE_SMOKE =','RUN_VALIDATION =','RUN_UNCONDITIONAL =','RUN_TEST30 =','RESUME =')
    config='\n'.join(line for line in config.splitlines() if not line.startswith(prefixes))+'\n'
    config+='''
RUN_TRAINING=False
RUN_NATIVE_SMOKE=False
RUN_VALIDATION=False
RUN_UNCONDITIONAL=False
RUN_TEST30=False
REUSE_PREPARED_SESSION=True
RUN_HEADROOM=True # Run All explicitly starts only the approved <=28-encode experiment
MATCHED_ROOTS=[] # optional original HEADROOM_CACHE.json roots; never D5/D51 stochastic results
RESULTS_ZIP='/kaggle/working/HEADROOM28_RESULTS.zip'
# Donor input can remain attached, but is not staged, read or imported.
'''
    modules={name:(root/'vvcrl'/f'{name}.py').read_text(encoding='utf8') for name in MODULES}
    manifest={'schema':'headroom-extension/1','files':{n+'.py':hashlib.sha256(s.encode()).hexdigest() for n,s in modules.items()},
        'base_functional_commit':'7b50b2a36a7cb97f39a74aef1141b8343a962be7',
        'base_functional_fingerprint':'367a8f4c768294ff23ef1f236eec0d88d3c80b57d50889cdc1885f58882f376e',
        'io_sha256':'d23a95d96d6eb61771c347dab25c6edc5adcea093f6c7a4a558c98886cf7dd0f'}
    setup=f'''import hashlib,importlib.util,sys,traceback
BOOTSTRAP_SOURCE={bootstrap!r}
IO_INSTALLER_SOURCE={literals['IO_INSTALLER_SOURCE']!r}
EXTENSION_SOURCE={modules!r}
EXTENSION_MANIFEST={manifest!r}
LOCKED_CASES=[{{'video':'00ca8821-db8033d5','rate':50,'contexts':[5,23]}},
    {{'video':'00de601c-cfa2404b','rate':80,'contexts':[13,19]}},
    {{'video':'00e8c106-e197c4b1','rate':120,'contexts':[3,17]}},
    {{'video':'00a395fe-d60c0b47','rate':200,'contexts':[0,29]}}]
try:
    for name,text in EXTENSION_SOURCE.items():
        assert hashlib.sha256(text.encode()).hexdigest()==EXTENSION_MANIFEST['files'][name+'.py']
    exec(EXTENSION_SOURCE['headroom_inputs'],globals())
    reuse=REUSE_PREPARED_SESSION and isinstance(_PREPARED_CFG,dict) and pathlib.Path(_PREPARED_CFG.get('source_manifest','__missing__')).is_file()
    if reuse:
        cfg=dict(_PREPARED_CFG);runtime=pathlib.Path(cfg['source_manifest']).parent
        assert hashlib.sha256((runtime/'D51_SOURCE.json').read_bytes()).hexdigest()==EXPECTED_SOURCE_MANIFEST_SHA256
        sys.path.insert(0,str(runtime))
        print('HEADROOM_REUSED_PREPARED_SESSION: no pip, donor staging or full inventory',flush=True)
    else:
        exec(BOOTSTRAP_SOURCE,globals())
        cfg=dict(input=INPUT,tools=TOOLS,toolchain=TOOLCHAIN,d4_checkpoint=D4_CHECKPOINT,
            d4_checkpoint_sha256=D4_CHECKPOINT_SHA256,source_manifest=str(runtime/'D51_SOURCE.json'),
            source_bundle=str(archive),source_bundle_sha256=RUNTIME_BUNDLE_SHA256,reference_roots=REFERENCE_ROOTS,device=DEVICE)
    cfg.update(output=OUTPUT,max_new_encodes=28,donor_roots=[],matched_roots=MATCHED_ROOTS)
    exec(IO_INSTALLER_SOURCE,globals())
    import vvcrl.d51_run as pinned_core
    assert pathlib.Path(pinned_core.__file__).resolve().parents[1]==runtime.resolve(),'Wrong immutable runtime loaded'
    assert io_layer.sha(io_layer.__file__)==EXTENSION_MANIFEST['io_sha256']
    extension_dir=pathlib.Path('/kaggle/working/headroom_extension');extension_dir.mkdir(exist_ok=True)
    import vvcrl
    for name,text in EXTENSION_SOURCE.items():
        assert hashlib.sha256(text.encode()).hexdigest()==EXTENSION_MANIFEST['files'][name+'.py']
        path=extension_dir/(name+'.py')
        full='vvcrl.'+name
        if full in sys.modules:
            assert getattr(sys.modules[full],'_headroom_loaded_sha',None)==EXTENSION_MANIFEST['files'][name+'.py'],'Different extension already loaded; restart instead of migrating'
            assert hashlib.sha256(pathlib.Path(sys.modules[full].__file__).read_bytes()).hexdigest()==EXTENSION_MANIFEST['files'][name+'.py']
        else:
            path.write_bytes(text.encode())
            spec=importlib.util.spec_from_file_location(full,path);module=importlib.util.module_from_spec(spec)
            sys.modules[full]=module;spec.loader.exec_module(module);setattr(vvcrl,name,module)
            module._headroom_loaded_sha=EXTENSION_MANIFEST['files'][name+'.py']
    from vvcrl import headroom as experiment
    from vvcrl.d51_launch import restore_if_needed
    if RESTORE_SAFE:restore_if_needed(RESTORE_SAFE,OUTPUT,io_layer)
    from vvcrl.config import atomic_json
    atomic_json('/kaggle/working/HEADROOM_PREREGISTERED.json',experiment.locked_plan())
    atomic_json('/kaggle/working/HEADROOM_CONFIG.json',cfg)
    atomic_json(extension_dir/'SOURCE.json',EXTENSION_MANIFEST)
    print('HEADROOM_LOCKED_PLAN',experiment.locked_plan(),flush=True)
    print('HEADROOM_SETUP_READY; no native encode or Agent update performed',flush=True)
except BaseException:
    failure=pathlib.Path('/kaggle/working/headroom_setup_failure');failure.mkdir(exist_ok=True)
    (failure/'ERROR.log').write_text(traceback.format_exc(),encoding='utf8')
    # The reusable setup failure exporter is embedded, even before core imports.
    scope={{'__file__':'embedded_d51_launch.py'}}
    exec(EXTENSION_SOURCE['d51_launch'],scope)
    scope['error_export'](failure,RESULTS_ZIP)
    print('Download setup failure:',RESULTS_ZIP,flush=True)
    raise
'''
    collect='''# Collection performs at most 28 new native attempts. No Agent training or Validation.
from IPython.display import display,FileLink
try:
    result=experiment.execute(cfg,io_layer,EXTENSION_MANIFEST,authorized=RUN_HEADROOM,destination=RESULTS_ZIP)
finally:
    if pathlib.Path(RESULTS_ZIP).is_file():
        print('SEND THIS FILE:',RESULTS_ZIP,flush=True);display(FileLink(RESULTS_ZIP))
'''
    analysis='''# Re-read the result, without another encode; the runner already computed this analysis.
summary_path=pathlib.Path(OUTPUT)/'SUMMARY.json'
if summary_path.exists():
    summary=json.loads(summary_path.read_text());print(json.dumps(summary,indent=2))
else:print('No experiment summary; inspect setup/collection failure ZIP')
'''
    recovery='''# Optional portable recovery snapshot; no native work.
if (pathlib.Path(OUTPUT)/'RUN_BINDING.json').is_file():
    path=io_layer.pack_recovery(OUTPUT,'/kaggle/working/HEADROOM28_RECOVERY.zip')
    print(path,flush=True)
'''
    cells=[{'cell_type':'markdown','metadata':{},'source':
        '# Deterministic Headroom28\n\nRun All starts the approved hypothesis experiment only: 4 Train videos, 2 prelocked contexts each, complete O0–O3 outcomes, deterministic frozen-D4 prefix/suffix, H8. No full training, Validation, Test or extra native smoke. Ceiling28 includes failed/uncertain attempts.\n\nKeep the existing source, D4 best30, Linux toolchain, Train16 reference cache and BDD inputs. The old D5 donor may remain attached but is unused. ZIP and Kaggle-extracted input folders are supported by the existing pinned bootstrap. No new source upload is required: the separate extension is embedded and hash-bound.\n\nPlan: seed20261204; rate strata50/80/120/200; uniformly sampled video within each stratum and context in each half clip. These are diagnostic strata, not a representative sample of all rates. Plan is printed and saved before collection; it cannot adapt to outcomes.\n\nOutputs: HEADROOM28_RESULTS.zip, incremental headroom28_RECOVERY/, and HEADROOM28_RECOVERY.zip. Download the results ZIP on success or failure. For a new session resume set RESTORE_SAFE to an original Headroom recovery/results package; keep the same environment/source/input mode. Native reservations are never silently retried. A hard kernel termination cannot execute final export; preserve the recovery directory through Kaggle outputs.\n\nAnalysis uses complete matched outcomes, Pareto trade-offs, and cost-sensitive nested leave-one-video-out. Eight contexts are four correlated video clusters and separate single interventions. No BD-rate claim or automatic follow-on training is made.\n'}]
    for i,text in enumerate((config,setup,collect,analysis,recovery),1):
        compile(text,f'headroom cell{i}','exec');cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text})
    for i,c in enumerate(cells):c['id']=f'headroom28-{i:02}'
    path=root/'notebooks/VVC_RL_Headroom28_Kaggle.ipynb'
    path.write_bytes((json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':prior['metadata'],'cells':cells},indent=2)+'\n').encode())
    (root/'dist').mkdir(exist_ok=True)
    (root/'dist/HEADROOM_EXTENSION.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
    return path

if __name__=='__main__':print(build())

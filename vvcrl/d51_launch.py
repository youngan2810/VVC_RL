"""Train16 then all-checkpoint Val4 launcher. No method changes or Test entry.

Embedded outside the immutable base source, like the session I/O overlay.
Only an explicitly authorized execute() can call the original D51 Run methods.
"""
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
import uuid
import zipfile


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode());tmp.replace(p)


class Tee:
    def __init__(self,console,file):self.console,self.file=console,file
    def write(self,text):self.console.write(text);self.file.write(text);self.file.flush();return len(text)
    def flush(self):self.console.flush();self.file.flush()


def error_export(root,destination):
    """Conventional SAFE envelope, also usable before core imports/setup succeed."""
    root,destination=Path(root),Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    files={p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*'))
           if p.is_file() and p.suffix not in ('.yuv','.tmp','.pyc') and
           not {'source_cache','recon','__pycache__'} & set(p.relative_to(root).parts) and p.name!='EXPORT_MANIFEST.json'}
    payload=destination.with_name(destination.stem+'_payload.bin');tmp=payload.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for n in files:z.write(root/n,n)
        z.writestr('EXPORT_MANIFEST.json',json.dumps({'schema':'vvc-rl-safe/1','files':files}))
    tmp.replace(payload);tmp=destination.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        z.write(payload,'VVC_RL_payload.bin');z.writestr('payload_sha256.txt',digest(payload))
    tmp.replace(destination);return destination


def restore_if_needed(package,output,io_layer):
    if not package:return False
    output=Path(output)
    if output.exists():
        if (output/'RUN_BINDING.json').is_file():
            print('D51_RESUME_EXISTING_OUTPUT: keep latest local checkpoint; do not roll back to restore package',flush=True)
            return True
        raise ValueError('Restore requires an empty/nonexistent output; preserve existing files')
    source=Path(package)
    if not source.exists() and Path(str(source)+'.zip').is_file():source=Path(str(source)+'.zip')
    incremental=source.is_dir() and (source/'CURRENT.json').is_file()
    if source.is_file():
        with zipfile.ZipFile(source) as z:incremental='CURRENT.json' in z.namelist()
    if incremental:io_layer.restore_recovery(source,output)
    else:
        from vvcrl.artifacts import import_run
        if source.is_dir():
            payload=source/'VVC_RL_payload.bin'
            if digest(payload)!=(source/'payload_sha256.txt').read_text().strip():raise ValueError('SAFE payload hash differs')
            source=payload
        import_run(source,output)
    return True


def readiness(cfg,io_layer,review):
    import vvcrl.d51_run as run
    from vvcrl.d51 import method_contract
    config_file=Path(cfg['output']).parent/'D51_TRAINVAL_ACTIVE_CONFIG.json'
    save(config_file,cfg);run.read_config(config_file)
    if review['summary']['status']!='PASS_PREFLIGHT':raise ValueError('Reviewed preflight was not PASS')
    if review['summary']['method']!=method_contract():raise ValueError('Reviewed preflight method differs')
    source=run.source_binding(run.ROOT,cfg['source_manifest'],cfg['source_bundle'],cfg['source_bundle_sha256'])
    expected=review['summary']['source']
    # Repacked containers may differ; their pinned manifest and functional bytes
    # must still match. Actual container identity remains strictly bound on resume.
    for k in ('manifest_sha256','functional_fingerprint','functional_commit','io_overlay'):
        if source[k]!=expected[k]:raise ValueError('Source differs from reviewed preflight: '+k)
    if digest(io_layer.__file__)!=review['provenance']['io_overlay_sha256']:raise ValueError('I/O overlay changed')
    plan=run.locked_plan()
    if len(plan['schedule'])!=16 or len({x['video'] for x in plan['schedule']})!=16 or len(plan['validation'])!=20:
        raise ValueError('Train16/Val4 coverage differs')
    return {'source':source,'plan':plan,'reviewed_preflight_archive_sha256':review['archive_sha256']}


def execute(cfg,io_layer,review,*,authorize_training=False,authorize_validation=False,
            destination='/kaggle/working/D51_TRAIN16_VAL4_RESULTS.zip',setup_log=None):
    if not authorize_training or not authorize_validation:
        raise PermissionError('This launcher requires explicit Train16 and post-training Val4 authorization')
    import torch
    torch.set_num_threads(1)
    import vvcrl.d51_run as core
    output=Path(cfg['output']);destination=Path(destination)
    log_path=output.parent/'D51_TRAIN16_VAL4.log';log_path.parent.mkdir(parents=True,exist_ok=True)
    run=None;failure=None;export_error=None;phase='readiness';stop=threading.Event()
    summary={'schema':'d51-train16-val4-launch/1','status':'RUNNING','test30_performed':False,
             'unconditional_performed':False,'training_updates_required':4,'train_videos':16,
             'validation_checkpoints':4,'validation_pairs_per_checkpoint':20}
    thread=None
    with log_path.open('a',encoding='utf8',buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
            try:
                print('D51_TRAINVAL_READINESS; no repeated native smoke or full inventory',flush=True)
                ready=readiness(cfg,io_layer,review)
                phase='initialize_or_resume'
                if output.exists() and not (output/'RUN_BINDING.json').is_file():
                    raise ValueError('Output exists without run binding; no silent overwrite')
                resumed=(output/'RUN_BINDING.json').is_file()
                run=core.Run(cfg,resume=resumed)
                save(output/'REVIEWED_PREFLIGHT.json',review)
                save(output/'LAUNCHER_PROVENANCE.json',{'sha256':digest(__file__),'readiness':ready,
                    'authorize_training':True,'authorize_validation':True,'resumed':resumed,
                    'test_enabled':False,'unconditional_enabled':False})
                if setup_log and Path(setup_log).is_file():shutil.copyfile(setup_log,output/'TRAINVAL_SETUP.log')
                started=time.monotonic()
                def heartbeat():
                    while not stop.wait(30):
                        ledger_path=output/'ENCODES.json'
                        try:ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
                        except (OSError,ValueError):ledger=[]
                        print('D51_RUN_PROGRESS',phase,'updates',run.progress['updates'],'/4;',
                              'native sealed',sum(e['status']=='sealed' for e in ledger),'attempts/reservations',len(ledger),
                              'validated checkpoints',len(list((output/'validations').glob('update_*.json'))),'/4;',
                              'elapsed',round(time.monotonic()-started),'seconds',flush=True)
                thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
                phase='training'
                print('D51_TRAIN_BEGIN: 4 updates x 4 distinct videos; no interleaved Validation',flush=True)
                run.train()
                if run.progress['updates']!=4 or not run.progress['trained']:
                    raise ValueError('Do not validate before all four training updates complete')
                phase='validation'
                print('D51_VALIDATION_BEGIN: checkpoints 1,2,3,4; each Val4 x five rates',flush=True)
                selection=run.evaluate()
                if not all((output/'validations'/f'update_{u}.json').is_file() for u in range(1,5)):
                    raise ValueError('Missing checkpoint Validation evidence')
                summary.update(status='COMPLETED' if selection['selected_update'] is not None else 'COMPLETED_NO_ELIGIBLE_CHECKPOINT',
                    training_updates_completed=4,validation_checkpoints_completed=4,
                    selected_update=selection['selected_update'],selection=selection)
                if selection['selected_update'] is not None:
                    best=json.loads((output/'VALIDATION.json').read_text())
                    summary['comparisons']=best['comparisons']
                    summary['all_caps_pass']=best['methods']['d51']['all_caps_pass']
                    summary['eligible_for_future_unconditional_controls']=best['eligible_for_unconditional']
                print('D51_TRAINVAL_COMPLETE',summary['status'],'best update',summary['selected_update'],flush=True)
            except BaseException as error:
                failure=error;summary.update(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAIL',
                                            failed_stage=phase,error=str(error))
                print(traceback.format_exc(),flush=True)
            finally:
                stop.set()
                if thread:thread.join(timeout=2)
                if run is not None:
                    # Core commits at episode/update/validation boundaries. An
                    # exception inside a partially applied update must NOT save
                    # uncommitted in-memory weights over the last coherent CP.
                    run.close()
                summary['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
                evidence=output if output.exists() else output.parent/('d51_launch_failure_'+uuid.uuid4().hex[:8])
                evidence.mkdir(parents=True,exist_ok=True)
                save(evidence/'D51_TRAINVAL_SUMMARY.json',summary)
    shutil.copyfile(log_path,evidence/'D51_TRAIN16_VAL4.log')
    try:
        if run is not None:
            io_layer.pack_recovery(output,output.parent/'D51_RECOVERY_SAFE.zip')
            io_layer.final_export(output,destination)
        else:error_export(evidence,destination)
    except BaseException as error:
        export_error=error;summary['status']='EXPORT_FAILED';summary['export_error']=str(error)
        save(evidence/'D51_TRAINVAL_SUMMARY.json',summary)
        # Failure evidence only; do not pretend training continued or data passed.
        error_export(evidence,destination)
    print('D51_FINAL_RESULTS_ZIP',destination,'status',summary['status'],flush=True)
    if failure is not None or export_error is not None:
        raise RuntimeError('Run stopped; download '+str(destination)+' and preserve *_RECOVERY directory') from (failure or export_error)
    return destination

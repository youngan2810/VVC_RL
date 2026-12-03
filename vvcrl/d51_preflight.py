"""Preflight-only orchestration; always export one evidence ZIP, even on failure.

Native checks are five synthetic 32-picture cases. No training, Validation,
Test30, detector/AP experiment or full reference audit is invoked here.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zipfile

CASES=('direct_d4','d51_all_o0','d51_mixed','paired/base','paired/branch')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_bytes((json.dumps(data,indent=2,allow_nan=False)+'\n').encode());tmp.replace(p)


class Tee:
    def __init__(self,console,file):self.console,self.file=console,file
    def write(self,text):self.console.write(text);self.file.write(text);self.file.flush();return len(text)
    def flush(self):self.console.flush();self.file.flush()


def progress(native):
    rows=[]
    for case in CASES:
        folder=Path(native)/case
        frames=len(list((folder/'bridge').glob('out_*.json')))
        rows.append({'case':case,'pictures_observed':frames,
                     'status':'completed' if (folder/'MECHANICS.json').is_file() else
                              'started' if (folder/'command.json').is_file() else 'not_started'})
    return rows


def validate_native(folder, expected_binaries, checkpoint_sha):
    """Read actual generated reports/streams; absent or inconsistent evidence fails."""
    folder=Path(folder)
    main=json.loads((folder/'D51_NATIVE_SMOKE.json').read_text())
    paired=json.loads((folder/'paired/D51_PAIRED_NATIVE_SMOKE.json').read_text())
    if (main['encoder_sha256']!=expected_binaries['encoder'] or main['decoder_sha256']!=expected_binaries['decoder']
            or main['frozen_d4_sha256']!=checkpoint_sha):raise ValueError('Native cache identity differs')
    for key in ('all_o0_bit_exact','independent_decode_all','native_action_audit_all'):
        if main.get(key) is not True:raise ValueError('Native main check failed: '+key)
    for key in ('prefix_bit_and_state_exact','common_random_tape','suffix_live_state_diverged','independent_decode_all'):
        if paired.get(key) is not True:raise ValueError('Native paired check failed: '+key)
    if (main['cases'],main['pictures'],paired['cases'],paired['pictures'])!=(3,96,2,64):
        raise ValueError('Wrong native preflight coverage')
    records={};results={}
    for case in CASES:
        p=folder/case
        data=json.loads((p/'MECHANICS.json').read_text())
        result=data['result'] if 'result' in data else data
        rows=data['frames'] if 'frames' in data else data['records']
        if len(rows)!=32 or [r['k'] for r in rows]!=list(range(32)) or len({r['poc'] for r in rows})!=32:
            raise ValueError('Incomplete native coding-order coverage: '+case)
        if digest(p/'stream.266')!=result['bitstream_sha256'] or (p/'stream.266').stat().st_size*8!=result['bits']:
            raise ValueError('Native bitstream hash/accounting differs: '+case)
        if not (p/'decoder.log').is_file():raise ValueError('Missing independent decoder log')
        if case in CASES[:3]:
            if result['independent_decode'] is not True:raise ValueError('Independent decode failed')
            if any(result['audit'].get(k) is not True for k in ('qg_mapping_verified','winning_coverage_verified')):
                raise ValueError('Native action/coverage audit failed')
        results[case]=result;records[case]=rows
    if (results['direct_d4']['bitstream_sha256']!=results['d51_all_o0']['bitstream_sha256']
            or records['direct_d4']!=records['d51_all_o0']):raise ValueError('O0/D4 equivalence failed')
    base,branch=results['paired/base'],results['paired/branch']
    if base['random_tape']!=branch['random_tape'] or records['paired/base'][:8]!=records['paired/branch'][:8]:
        raise ValueError('Paired prefix/tape differs')
    if not any(a['state_sha256']!=b['state_sha256'] for a,b in zip(records['paired/base'][16:],records['paired/branch'][16:])):
        raise ValueError('Paired suffix did not use divergent live states')
    from vvcrl.controls import roi_pair_action
    from vvcrl.d51 import OPTIONS
    mixed=records['d51_mixed']
    for r in mixed:
        option=(2,0,3,1)[r['k']//8]
        if option==0:continue
        poc=r['poc'];left=float((poc*13)%350)
        expected=roi_pair_action([[left,80.,left+70,150.,.8]],*OPTIONS[option]).tolist()
        if r['delta']!=expected:raise ValueError('H=8 action/ROI mapping differs')
    for r in (base,branch):
        if [d['k'] for d in r['decisions']]!=[0,8,16,24]:raise ValueError('Option duration differs')
    return {'status':'PASS','cases':5,'pictures':160,'o0_d4_bit_exact':True,
            'option_h8_and_roi_mapping':True,'independent_decode_all':True,
            'paired_prefix_tape_and_live_suffix':True,
            'scope':'synthetic 32-picture native mechanics; not full BDD/GT/AP or RD validation'}


def package_results(root,destination):
    root,destination=Path(root),Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    files={p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*'))
           if p.is_file() and p.suffix not in ('.yuv','.tmp','.pyc') and 'recon' not in p.relative_to(root).parts
           and p.name!='PREFLIGHT_MANIFEST.json'}
    save(root/'PREFLIGHT_MANIFEST.json',{'schema':'d51-preflight-evidence/1','files':files,
                                      'raw_yuv_excluded':True,'training_executed':False})
    tmp=destination.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for name in files:z.write(root/name,name)
        z.write(root/'PREFLIGHT_MANIFEST.json','PREFLIGHT_MANIFEST.json')
    tmp.replace(destination);return destination


def execute(cfg,io_layer,*,runs_root='/kaggle/working/d51_preflight_runs',
            destination='/kaggle/working/D51_PREFLIGHT_RESULTS.zip',
            reuse_native='/kaggle/working/d51_native_smoke',setup_log=None):
    root=Path(runs_root)/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]);root.mkdir(parents=True)
    native=root/'native';stage='metadata';failure=None
    summary={'schema':'d51-preflight-summary/1','status':'RUNNING','training_performed':False,
             'validation_performed':False,'test30_performed':False,'new_native_cases_planned':5,
             'reference_integrity':'deferred until first actual use; not waived',
             'scope':'metadata inventory + five synthetic native/decoder mechanics cases',
             'not_verified':['full Train donor replay on real BDD pixels','full BDD/detector/GT/AP episode',
                             'actual training/Validation bitrate-mAP performance','Kaggle interrupted training resume']}
    save(root/'D51_PREFLIGHT_SUMMARY.json',summary)
    if setup_log and Path(setup_log).is_file():shutil.copyfile(setup_log,root/'D51_SETUP.log')
    with (root/'D51_PREFLIGHT.log').open('w',encoding='utf8',buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
            try:
                import torch
                torch.set_num_threads(1)
                import vvcrl.d51_run as run
                from vvcrl.d51 import method_contract
                print('D51_PREFLIGHT_METADATA_BEGIN',flush=True)
                inventory=run.inventory(cfg);save(root/'D51_PREFLIGHT_INVENTORY.json',inventory)
                if inventory['plan']['method']!=method_contract():raise ValueError('D51 method changed')
                if cfg['max_new_encodes']<inventory['total_upper_bound_to_first_evaluation']:
                    raise ValueError('Inventory exceeds the explicit core encode budget')
                summary['inventory']={'status':'PASS_METADATA','roles':len(inventory['cache_metadata_candidates']),
                    'missing':inventory['missing_reference_candidates'],'core_budget':cfg['max_new_encodes'],
                    'budget_provisional':True}
                summary['source']=inventory['source'];summary['method']=method_contract()
                stage='tool_identity'
                if not Path(cfg['input']).is_dir():raise FileNotFoundError('Dataset input directory missing: '+cfg['input'])
                tools_identity=run.detector_tools_identity(cfg['tools'])
                if run.importlib.metadata.version('pycocotools')!='2.0.11':raise ValueError('Expected pycocotools==2.0.11')
                gpu=None
                if cfg['device'].startswith('cuda'):
                    if not torch.cuda.is_available():raise RuntimeError('Enable Kaggle GPU for the configured CUDA device')
                    gpu=torch.cuda.get_device_name(cfg['device'])
                checkpoint=torch.load(cfg['d4_checkpoint'],map_location='cpu',weights_only=True)
                binaries=run.load_toolchain(cfg['toolchain'],checkpoint['binding']['binary_sha256'])
                expected={k:digest(p) for k,p in binaries.items()}
                script=run.ROOT/'scripts/d51_native_smoke.py'
                save(root/'PROVENANCE.json',{'source':inventory['source'],'io_overlay_sha256':digest(io_layer.__file__),
                    'preflight_runner_sha256':digest(__file__),'native_script_sha256':digest(script),
                    'native_binaries':expected,'frozen_d4_sha256':digest(cfg['d4_checkpoint']),
                    'detector_tools':tools_identity,'python':platform.python_version(),'torch':str(torch.__version__),
                    'numpy':run.np.__version__,'device':cfg['device'],'gpu':gpu,'platform':platform.platform()})
                (root/'provenance').mkdir()
                shutil.copyfile(__file__,root/'provenance/preflight_runner.py')
                shutil.copyfile(io_layer.__file__,root/'provenance/io_overlay.py')
                shutil.copyfile(script,root/'provenance/native_smoke.py')
                stage='native_smoke'
                reuse=Path(reuse_native) if reuse_native else None
                if reuse and (reuse/'D51_NATIVE_SMOKE.json').is_file() and (reuse/'paired/D51_PAIRED_NATIVE_SMOKE.json').is_file():
                    validate_native(reuse,expected,cfg['d4_checkpoint_sha256'])
                    shutil.copytree(reuse,native,ignore=shutil.ignore_patterns('recon','*.yuv','*.tmp'))
                    summary['native_reused']=True;summary['new_native_cases_planned']=0
                    print('D51_PREFLIGHT_REUSED_VERIFIED_NATIVE',reuse,flush=True)
                else:
                    summary['native_reused']=False
                    if reuse and reuse.exists():summary['previous_partial_native_preserved']=str(reuse)
                    command=[sys.executable,'-u',str(script),'--encoder',str(binaries['encoder']),
                             '--decoder',str(binaries['decoder']),'--checkpoint',cfg['d4_checkpoint'],'--output',str(native)]
                    save(root/'NATIVE_COMMAND.json',command)
                    finished=threading.Event();started=time.monotonic()
                    def heartbeat():
                        while not finished.wait(10):
                            rows=progress(native);save(root/'PREFLIGHT_ENCODES.json',rows)
                            print('D51_NATIVE_PROGRESS',sum(r['pictures_observed'] for r in rows),'/160 pictures;',
                                  sum(r['status']=='completed' for r in rows),'/5 cases;',round(time.monotonic()-started),'seconds',flush=True)
                    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
                    proc=None
                    try:
                        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                              bufsize=1,start_new_session=os.name!='nt')
                        for line in proc.stdout:print(line,end='',flush=True)
                        if proc.wait()!=0:raise RuntimeError('Native smoke process failed; inspect D51_PREFLIGHT.log')
                    finally:
                        if proc is not None and proc.poll() is None:
                            if os.name!='nt':os.killpg(proc.pid,signal.SIGTERM)
                            else:proc.terminate()
                            try:proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                if os.name!='nt':os.killpg(proc.pid,signal.SIGKILL)
                                else:proc.kill()
                                proc.wait()
                        finished.set();thread.join(timeout=2)
                summary['native']=validate_native(native,expected,cfg['d4_checkpoint_sha256'])
                summary['status']='PASS_PREFLIGHT'
                print('D51_PREFLIGHT_PASS: metadata + 5 native mechanics cases; no training/Validation/Test',flush=True)
            except BaseException as error:
                failure=error;summary['status']='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAIL'
                summary['failed_stage']=stage;summary['error']=str(error)
                text=traceback.format_exc();print(text,flush=True);(root/'ERROR.log').write_text(text,encoding='utf8')
            finally:
                rows=progress(native)
                save(root/'PREFLIGHT_ENCODES.json',rows)
                summary['native_cases_started_or_reused']=sum(r['status']!='not_started' for r in rows)
                summary['native_pictures_observed']=sum(r['pictures_observed'] for r in rows)
                summary['new_native_cases_started']=0 if summary.get('native_reused') else summary['native_cases_started_or_reused']
                summary['completed_at_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
                save(root/'D51_PREFLIGHT_SUMMARY.json',summary)
    archive=package_results(root,destination)
    print('D51_PREFLIGHT_OUTPUT',archive,'status',summary['status'],flush=True)
    if failure is not None:raise RuntimeError('Preflight failed; download '+str(archive)) from failure
    return archive

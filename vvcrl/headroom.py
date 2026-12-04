"""Preregistered deterministic headroom experiment, never a training launcher."""
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
import torch
from . import d51_run as core
from .config import Profile, RewardConfig, GT_REWARD, atomic_json, digest
from .locked.data import ASSETS, VideoCatalog
from .data import training_ground_truth, DETECTOR_ID
from .d5 import load_frozen_d4
from .model import model_hash
from .d51_evidence import replay
from .headroom_episode import (Controller, SCHEMA, method_contract, object_hash,
    episode_identity, run_episode, verified_episode)
from .headroom_inputs import selected_references,verify_reference_containers

SEED=20261204
RATES=(50,80,120,200)
CEILING=28
LOCKED_CASES=[{'video':'00ca8821-db8033d5','rate':50,'contexts':[5,23]},
    {'video':'00de601c-cfa2404b','rate':80,'contexts':[13,19]},
    {'video':'00e8c106-e197c4b1','rate':120,'contexts':[3,17]},
    {'video':'00a395fe-d60c0b47','rate':200,'contexts':[0,29]}]


def locked_plan():
    original=core.locked_plan()['schedule']
    rng=np.random.default_rng(SEED);cases=[]
    for rate in RATES:
        pool=sorted([x for x in original if x['rate']==rate],key=lambda x:x['video'])
        item=pool[int(rng.integers(len(pool)))]
        cases.append({'video':item['video'],'rate':rate,
            'contexts':[int(rng.integers(0,16)),int(rng.integers(16,32))]})
    if cases!=LOCKED_CASES:raise ValueError('Sampler differs from preregistered cases; no outcome-dependent replacement')
    return {'schema':SCHEMA,'seed':SEED,'method':method_contract(),'cases':cases,
        'sampling_frame_sha256':object_hash([{'video':x['video'],'rate':x['rate']} for x in original]),
        'sampling':'seeded-uniform-video-within-50/80/120/200-strata; uniform context in each half',
        'interpretation':'diagnostic stratified sample; excludes rate160; not representative of all videos/rates',
        'outcome_selection':False,'base_encodes':4,'maximum_branches':24,
        'maximum_new_native_attempts':28,'qpa_missing':'fail; never spend an extra reference encode',
        'training':False,'validation':False,'test':False}


def alias_certificate(base,t,a,context,d4,price):
    if a not in (1,2,3):raise ValueError('Alias only for a drawn deterministic alternative')
    r=base['result'];source,boxes,gt,physical=context
    if len(base.get('frames',[]))!=256:raise ValueError('Alias requires a complete 256-picture base')
    if (r['schema']!='deterministic-headroom-native/1' or r['identity']!=physical
            or r['headroom_identity']['controller']['intervention'] is not None
            or r['headroom_identity']['controller']['d4_model_sha256']!=model_hash(d4)
            or r['reward_price']!=price or r['training_ap']['gt_sha256']!=gt['gt_sha256']
            or r['training_ap']['ground_truth']!=gt['frames']):
        raise ValueError('Not a matched pure frozen D4 headroom base')
    control=Controller(d4,base=base,intervention=(t,a))
    transcript=replay(base,source,boxes,r['rate'],price,control,stop=(t+1)*8)
    if transcript is None:return None
    return {'schema':'headroom-sequential-alias/1','base_identity':r['episode_identity'],
        'base_seal_sha256':digest(Path(base['folder'])/'SEAL.json'),'physical':physical,
        'gt_sha256':gt['gt_sha256'],'d4_model_sha256':model_hash(d4),'context':t,'alternative':a,
        'source_binding':r['headroom_identity']['source_binding'],
        'prefix_and_window_replayed':len(transcript),'full_control_transcript_sha256':object_hash(transcript),
        'control_inputs':transcript,'suffix':'same deterministic D4, causal state equal by sequential induction',
        'native_encode_performed':False,'contrast':0.}


class Ledger:
    def __init__(self,root,save):self.root=Path(root);self.save=save
    def read(self):
        p=self.root/'ENCODES.json';rows=json.loads(p.read_text()) if p.exists() else []
        if len(rows)>28 or len({r['key'] for r in rows})!=len(rows) or any(r['status'] not in ('sealed','reserved-before-native-launch') for r in rows):
            raise ValueError('Invalid native ledger')
        return rows
    def reserve(self,key,expected):
        rows=self.read()
        if any(x['key']==key for x in rows):
            raise RuntimeError('Uncertain/incomplete native reservation; no silent retry: '+key)
        if len(rows)>=CEILING:raise RuntimeError('28 native attempts exhausted, including failed/uncertain attempts')
        rows.append({'key':key,'identity':object_hash(expected),'category':'deterministic-headroom',
                     'status':'reserved-before-native-launch'})
        atomic_json(self.root/'ENCODES.json',rows);self.save()
    def seal(self,key,folder):
        rows=self.read();found=[x for x in rows if x['key']==key]
        if len(found)!=1:raise ValueError('Sealed local encode lacks a unique reservation')
        found[0].update(status='sealed',seal_sha256=digest(Path(folder)/'SEAL.json'))
        atomic_json(self.root/'ENCODES.json',rows)


class Run:
    # Reuse only data/reference plumbing, not the D51 learner, checkpoints or schedule.
    seed_source_cache=core.Run.seed_source_cache
    current_reference=core.Run.current_reference
    close=core.Run.close

    def context(self,video,rate,split):
        if split!='train':raise ValueError('Headroom is Train-only')
        verify_reference_containers(self.cfg['reference_roots'])
        return core.Run.context(self,video,rate,split)

    def __init__(self,cfg,io_layer,extension,*,resume=False):
        if cfg['max_new_encodes']!=28 or cfg.get('donor_roots'):
            raise ValueError('Headroom requires ceiling28 and no stochastic donor imports')
        if cfg.get('d4_checkpoint_sha256')!=core.BEST30_FILE_SHA256:
            raise ValueError('Headroom requires the original frozen D4 best30 file, not another checkpoint')
        if set(extension['files'])!={'d51_launch.py','headroom.py','headroom_episode.py','headroom_analysis.py','headroom_inputs.py'}:
            raise ValueError('Incomplete extension source contract')
        extension_paths={name:Path(sys.modules['vvcrl.'+Path(name).stem].__file__) for name in extension['files']}
        if any(digest(path)!=extension['files'][name] for name,path in extension_paths.items()):
            raise ValueError('Headroom extension source differs from notebook pin')
        self.cfg=cfg;self.io=io_layer;self.output=Path(cfg['output']);self.profile=Profile()
        self.plan=locked_plan();self.detector=None
        base_source=core.source_binding(core.ROOT,cfg['source_manifest'],cfg['source_bundle'],cfg['source_bundle_sha256'])
        self.source={**base_source,'headroom_extension':extension,'plan_sha256':object_hash(self.plan)}
        self.d4,self.prices=load_frozen_d4(cfg['d4_checkpoint'],cfg['d4_checkpoint_sha256'])
        self.d4_hash=model_hash(self.d4)
        checkpoint=torch.load(cfg['d4_checkpoint'],map_location='cpu',weights_only=True)
        self.tools=core.load_toolchain(cfg['toolchain'],checkpoint['binding']['binary_sha256'])
        detector_tools=core.detector_tools_identity(cfg['tools'])
        if importlib.metadata.version('pycocotools')!='2.0.11':raise ValueError('Locked GT AP backend required')
        self.catalog=VideoCatalog(cfg['input'],mode='mini',seed=20261111)
        self.catalog.check_available(('train',))
        all_gt=training_ground_truth(cfg['input'],256)
        self.train_gt={c['video']:all_gt[c['video']] for c in self.plan['cases']}
        self.refs=selected_references(core,io_layer,cfg['reference_roots'],self.plan['cases'],self.d4_hash,checkpoint['binding']['binary_sha256'],self.d4)
        # Keep only relevant metadata before any full reference verification.
        wanted={(c['video'],c['rate']) for c in self.plan['cases']}
        self.refs.entries=[e for e in self.refs.entries if e['split']=='train' and e['method']=='qpa' and (e['video'],e['rate']) in wanted]
        missing=wanted-{(e['video'],e['rate']) for e in self.refs.entries}
        if missing:raise ValueError('Required QPA cache metadata missing; no extra encode permitted: '+repr(missing))
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        env={'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,
            'scipy':importlib.metadata.version('scipy'),'pycocotools':importlib.metadata.version('pycocotools'),
            'detector_backend':{'device':cfg['device'],'cuda':torch.version.cuda,
                'gpu':torch.cuda.get_device_name(cfg['device']) if cfg['device'].startswith('cuda') else None,
                'cudnn':torch.backends.cudnn.version(),'allow_tf32':False,'cudnn_allow_tf32':False,
                'cudnn_deterministic':True,'cudnn_benchmark':False}}
        self.binding={'schema':SCHEMA,'source':self.source,'method':method_contract(),'plan':self.plan,
            'prices':self.prices,'d4_file_sha256':cfg['d4_checkpoint_sha256'],'d4_model_sha256':self.d4_hash,
            'binary_sha256':checkpoint['binding']['binary_sha256'],'dataset_lock_sha256':digest(ASSETS/'dataset_lock.json'),
            'detector':DETECTOR_ID,'detector_tools':detector_tools,'profile':asdict(self.profile),
            'gt_train':{k:v['gt_sha256'] for k,v in self.train_gt.items()},'reference_bindings':self.refs.roots,
            'environment':env,'encode_ceiling':28,'device':cfg['device']}
        self.matched_roots=[Path(p) for p in cfg.get('matched_roots',[])]
        self.external=[]
        for root in self.matched_roots:
            if json.loads((root/'RUN_BINDING.json').read_text())!=self.binding:
                raise ValueError('Matched cache method/source/environment differs; stochastic artifacts forbidden')
            for e in json.loads((root/'HEADROOM_CACHE.json').read_text()):
                folder=(root/e['folder']).resolve()
                if not folder.is_relative_to(root.resolve()):raise ValueError('Unsafe matched cache path')
                self.external.append((folder,e['episode_identity']))
        if resume:
            if json.loads((self.output/'RUN_BINDING.json').read_text())!=self.binding:raise ValueError('Headroom resume binding changed')
            cp=json.loads((self.output/'CHECKPOINT.json').read_text())
            if cp['binding_sha256']!=object_hash(self.binding):raise ValueError('Checkpoint binding differs')
            self.progress=cp['progress']
            current=json.loads((self.output/'ENCODES.json').read_text()) if (self.output/'ENCODES.json').exists() else []
            for old in cp['encode_ledger']:
                found=[r for r in current if r['key']==old['key']]
                if len(found)!=1 or found[0]['identity']!=old['identity'] or (old['status']=='sealed' and found[0]!=old):
                    raise ValueError('Native ledger rolled back or changed')
        else:
            self.output.mkdir(parents=True,exist_ok=False)
            atomic_json(self.output/'RUN_BINDING.json',self.binding);atomic_json(self.output/'LOCKED_PLAN.json',self.plan)
            self.progress={'completed':[],'collection_complete':False}
        self.ledger=Ledger(self.output,self.save);self._episodes={}
        import shutil
        snapshots=self.output/'SOURCE_EXTENSION';snapshots.mkdir(exist_ok=True)
        for name,path in extension_paths.items():
            target=snapshots/name
            if target.exists() and digest(target)!=extension['files'][name]:raise ValueError('Saved source extension changed')
            if not target.exists():shutil.copyfile(path,target)
        atomic_json(snapshots/'SOURCE.json',extension)
        self.save()

    def save(self):
        atomic_json(self.output/'CHECKPOINT.json',{'schema':SCHEMA,'binding_sha256':object_hash(self.binding),
            'progress':self.progress,'rng':{'kind':'prelocked-plan-only; deterministic collection','seed':SEED},
            'encode_ledger':json.loads((self.output/'ENCODES.json').read_text()) if (self.output/'ENCODES.json').exists() else [],
            'encode_ledger_sha256':digest(self.output/'ENCODES.json') if (self.output/'ENCODES.json').exists() else None})
        self.io.recovery_store(self.output).save()

    def record_reuse(self,key,proof):
        p=self.output/'CACHE_USES.json';d=json.loads(p.read_text()) if p.exists() else {}
        if key in d and d[key]!=proof:raise ValueError('Changed cache provenance')
        d[key]=proof;atomic_json(p,d)

    def begin_encode(self,*args):raise RuntimeError('QPA must be a verified cache; reference encoding is forbidden')

    def qpa(self,case,context):
        verify_reference_containers(self.cfg['reference_roots'])
        return core.Run.reference(self,'qpa',case['video'],case['rate'],'train',context)

    def episode(self,key,case,context,anchor,controller):
        source,boxes,gt,_=context;folder=self.output/'episodes'/key
        expected=episode_identity(encoder=self.tools['encoder'],decoder=self.tools['decoder'],source=source,boxes=boxes,
            detector_identity=DETECTOR_ID,profile=self.profile,rate=case['rate'],split='train',gt=gt,
            price=self.prices[str(case['rate'])],controller=controller,source_binding=self.source)
        if key in self._episodes:return self._episodes[key]
        cached=verified_episode(folder,expected)
        if cached is not None:
            if any(e['key']==key for e in self.ledger.read()):self.ledger.seal(key,folder)
            else:
                uses=json.loads((self.output/'CACHE_USES.json').read_text())
                if uses.get(key,{}).get('episode_identity')!=object_hash(expected):raise ValueError('Unaccounted local cache')
        else:
            uid=object_hash(expected)
            matches=[p for p,h in self.external if h==uid]
            if matches:
                candidate=self.io.verified_once('headroom',matches[0],verified_episode)
                if candidate['result']['headroom_identity']!=expected:raise ValueError('Matched cache identity mismatch')
                self.record_reuse(key,{'kind':'matched-deterministic-headroom','original_seal_sha256':digest(matches[0]/'SEAL.json'),
                    'episode_identity':uid,'native_encode_performed':False})
                # Evidence is copied once into the new run for a self-contained export.
                import shutil
                import tempfile
                folder.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.matched-') as temp:
                    staged=Path(temp)/'episode';shutil.copytree(candidate['folder'],staged);staged.replace(folder)
                cached=verified_episode(folder,expected)
            else:
                self.ledger.reserve(key,expected)
                print('HEADROOM_NATIVE',len(self.ledger.read()),'/28',key,flush=True)
                cached=run_episode(encoder=self.tools['encoder'],decoder=self.tools['decoder'],source=source,boxes=boxes,
                    detector=self.detector,detector_identity=DETECTOR_ID,profile=self.profile,rate=case['rate'],folder=folder,
                    gt=gt,anchor=anchor['result'],price=self.prices[str(case['rate'])],controller=controller,split='train',source_binding=self.source)
                self.ledger.seal(key,folder)
        self._episodes[key]=cached
        if key not in self.progress['completed']:self.progress['completed'].append(key)
        index=[{'folder':'episodes/'+k,'episode_identity':v['result']['episode_identity']} for k,v in self._episodes.items()]
        previous=self.output/'HEADROOM_CACHE.json'
        old=json.loads(previous.read_text()) if previous.exists() else []
        merged={e['folder']:e for e in old+index};atomic_json(previous,list(merged.values()))
        self.save();return cached

    def collect(self):
        from .headroom_analysis import context_record
        table=[]
        for ci,case in enumerate(self.plan['cases']):
            print('HEADROOM_REFERENCE',ci+1,'/4',case,flush=True)
            verify_reference_containers(self.cfg['reference_roots']) # before seed_source_cache uses any reference bytes
            context=self.context(case['video'],case['rate'],'train');anchor=self.qpa(case,context)
            base=self.episode(f'v{ci}_base',case,context,anchor,Controller(self.d4))
            for t in case['contexts']:
                alternatives=[base];certificates=[None]
                for a in (1,2,3):
                    key=f'v{ci}_t{t}_O{a}'
                    cert=alias_certificate(base,t,a,context,self.d4,self.prices[str(case['rate'])])
                    if cert is not None:
                        atomic_json(self.output/'aliases'/(key+'.json'),cert)
                        self.record_reuse(key,{'kind':'exact-sequential-alias','certificate_sha256':object_hash(cert),'native_encode_performed':False})
                        alternatives.append(base);certificates.append(cert)
                    else:alternatives.append(self.episode(key,case,context,anchor,Controller(self.d4,base=base,intervention=(t,a))));certificates.append(None)
                row=context_record(case,t,base,alternatives,certificates)
                table.append(row);atomic_json(self.output/'MATCHED_Q.json',table);self.save()
                print('HEADROOM_CONTEXT',len(table),'/8','Q',[round(x['return'],6) for x in row['actions']],flush=True)
        self.progress['collection_complete']=True;self.save();return table


def execute(cfg,io_layer,extension,*,authorized=False,destination=None):
    if not authorized:raise PermissionError('Explicit RUN_HEADROOM authorization required')
    from .headroom_analysis import analyze
    from .d51_launch import Tee,error_export
    import contextlib,traceback,threading
    torch.set_num_threads(1);torch.manual_seed(SEED);np.random.seed(SEED)
    output=Path(cfg['output']);destination=Path(destination or output.parent/'HEADROOM28_RESULTS.zip')
    output.parent.mkdir(parents=True,exist_ok=True);log=output.parent/'HEADROOM28.log';run=None;failure=None
    stop=threading.Event();thread=None;summary={'schema':SCHEMA,'status':'RUNNING','training':False,'validation':False,'test':False}
    with log.open('a',encoding='utf8',buffering=1) as stream,contextlib.redirect_stdout(Tee(sys.stdout,stream)),contextlib.redirect_stderr(Tee(sys.stderr,stream)):
        try:
            run=Run(cfg,io_layer,extension,resume=(output/'RUN_BINDING.json').is_file())
            def heartbeat():
                while not stop.wait(30):print('HEADROOM_PROGRESS','completed episodes',len(run.progress['completed']),
                    'native reservations',len(run.ledger.read()),'/28',flush=True)
            thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
            table=run.collect();summary.update(status='COMPLETED',analysis=analyze(table,output),native_attempts=len(run.ledger.read()))
        except BaseException as e:
            failure=e;summary.update(status='INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'FAIL',error=str(e))
            print(traceback.format_exc(),flush=True)
        finally:
            stop.set()
            if thread:thread.join(timeout=2)
            if run is not None:
                try:run.close()
                except BaseException as e:
                    failure=failure or e;summary.update(status='FAIL',close_error=str(e))
            evidence=output if output.is_dir() else output.parent/'headroom_setup_failure'
            evidence.mkdir(parents=True,exist_ok=True);atomic_json(evidence/'SUMMARY.json',summary)
    import shutil
    shutil.copyfile(log,evidence/'HEADROOM28.log')
    try:
        if run is not None:
            io_layer.pack_recovery(output,output.parent/'HEADROOM28_RECOVERY.zip')
            io_layer.final_export(output,destination)
        else:error_export(evidence,destination)
    except BaseException as e:
        failure=failure or e;summary.update(status='EXPORT_FAILED',export_error=str(e));atomic_json(evidence/'SUMMARY.json',summary)
        error_export(evidence,destination)
    print('HEADROOM_RESULTS',destination,summary['status'],flush=True)
    if failure is not None:raise RuntimeError('Experiment stopped; download results and preserve recovery') from failure
    return destination

"""Fresh on-policy episodes in independent detector/native processes."""
from dataclasses import asdict
from pathlib import Path
import hashlib,json,multiprocessing as mp,os,time
import numpy as np
import torch
from .config import (Profile,RewardConfig,atomic_json,canonical,digest,LEGACY_STATE,D5_STATE,W,H,FB,
                     UTILITY_SCHEMA,state_shape,NY,NX,grid_dims,is_d72,collector_mode,TRAINING_REWARD_PROTOCOL,VALIDATION_SELECTION)
from .model import ActorCritic,model_hash
from .data import DETECTOR_ID,open_detector,prepared_clip
from .episode import run_episode,verified_result,cache_identity
from .controls import roi_action,roi_pair_action,qg64_roi_pair_action,qg64_temporal_action,qg64_detector_free_temporal_action
from .importance import ImportanceNetV2QG64,load_importance,luma_local_activity_qg64

def anchor_episode(spec,detector,source,boxes,profile):
    key=hashlib.sha256(canonical({'video':spec['video'],'split':spec['split'],'decoder':digest(spec['decoder']),'pixel':digest(source),'teacher_sha256':hashlib.sha256(canonical(boxes).encode()).hexdigest(),'frames':profile.frames,'rate':spec['rate'],'encoder':digest(spec['encoder']),'detector':DETECTOR_ID,'profile':asdict(profile),'task':'task_retention_f1_v2','utility_schema':UTILITY_SCHEMA,'reward':spec.get('reward_config',{}),'reward_scale':spec.get('reward_scale',100.),'validation_gt':spec.get('validation_gt'),'training_gt':spec.get('training_gt')}).encode()).hexdigest()
    base=Path(spec['output'])/'anchors'/key;base.mkdir(parents=True,exist_ok=True)
    for p in sorted(base.glob('attempt*')):
        r=verified_result(p)
        if r is not None:
            if r['split']!=spec['split'] or r['reward_config']!=asdict(RewardConfig(**spec.get('reward_config',{}))) or r['reward_scale']!=spec.get('reward_scale',100.) or r['identity']!=cache_identity(source,profile,spec['rate'],spec['encoder'],DETECTOR_ID,boxes,RewardConfig(**spec.get('reward_config',{}))):raise ValueError('Anchor cache contract mismatch')
            if r['model_sha256'] is not None or r['requested_action_distribution'].get('0')!=1. or r['anchor_bits']!=r['bits'] or r['anchor_quality']!=r['task_retention_f1_v2']:raise ValueError('Cached anchor is not a verified no-op')
            for name,ap_key in (('validation_gt','validation_ap'),('training_gt','training_ap')):
                if spec.get(name) is None:continue
                gt=spec[name];ap=r.get(ap_key,{})
                if ap.get('gt_sha256')!=gt['gt_sha256'] or ap.get('protocol')!=gt['protocol'] or ap.get('ground_truth')!=gt['frames']:
                    raise ValueError('Cached anchor lacks exact split-specific GT/AP')
            return r
    folder=base/f'attempt{len(list(base.glob("attempt*"))):03}'
    r,_=run_episode(encoder=spec['encoder'],decoder=spec['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=DETECTOR_ID,
      profile=profile,rate=spec['rate'],folder=folder,split=spec['split'],deterministic=True,reward_config=RewardConfig(**spec.get('reward_config',{})),reward_scale=spec.get('reward_scale',100.),validation_gt=spec.get('validation_gt'),training_gt=spec.get('training_gt'))
    return r

def _worker(spec):
    torch.set_num_threads(1);torch.manual_seed(spec['seed']);np.random.seed(spec['seed']%(2**32))
    for name,split in (('training_gt','train'),('validation_gt','val')):
        gt=spec.get(name)
        if gt is not None and (spec['split']!=split or {f['video_id'] for f in gt['frames']}!={spec['video']}):
            raise ValueError('Collector GT split/video mismatch')
    version=spec.get('state_version',LEGACY_STATE)
    checkpoint=torch.load(spec['snapshot'],map_location='cpu',weights_only=True)
    if checkpoint.get('state_version',checkpoint.get('binding',{}).get('state_version',LEGACY_STATE))!=version:raise ValueError('Collector state schema mismatch')
    model=ActorCritic(version);model.load_state_dict(checkpoint['model']);model.eval()
    if model_hash(model)!=spec['model_sha256']:raise ValueError('Collector checkpoint differs from parent')
    imp_model=None
    if spec.get('importance_checkpoint'):
        imp_dev=spec['device'] if (is_d72(version) and str(spec.get('device','')).startswith('cuda') and torch.cuda.is_available()) else 'cpu'
        imp_model,_=load_importance(spec['importance_checkpoint'],expected_sha256=spec.get('importance_sha256'),device=imp_dev)
    profile=Profile(**spec['profile']);detector=open_detector(spec['tools'],spec['device'])
    try:
        cache=Path(spec['output'])/'source_cache'/spec['device'].replace(':','_')
        dataset_mode=spec.get('dataset_mode','mini')
        source,boxes,key=prepared_clip(spec['input'],cache,spec['video'],profile.frames,detector,spec['split'],dataset_mode=dataset_mode)
        anchor=anchor_episode(spec,detector,source,boxes,profile)
        folder=Path(spec['output'])/'episodes'/spec['episode_id']
        control=spec.get('control','ppo');fixed=None;policy=model;ctrl_grid=None;ctrl_raw=None
        if control=='random':
            rng=np.random.default_rng(spec['seed']);fixed=lambda obs:rng.integers(-2,3,12);policy=None
        elif control=='fixed_m2':fixed=lambda obs:np.full(12,-2);policy=None
        elif control=='fixed_p2':fixed=lambda obs:np.full(12,2);policy=None
        elif control=='noop':fixed=lambda obs:np.zeros(12,int);policy=None
        elif control in ('roi_protect','roi_redistribute'):
            fixed=lambda obs:roi_action(boxes[obs['poc']],control=='roi_redistribute');policy=None
        elif control in ('roi_0_bg_p1','roi_m1_bg_p1','roi_m2_bg_p1','roi_0_bg_m1'):
            rd,bd={'roi_0_bg_p1':(0,1),'roi_m1_bg_p1':(-1,1),'roi_m2_bg_p1':(-2,1),'roi_0_bg_m1':(0,-1)}[control]
            fixed=lambda obs:roi_pair_action(boxes[obs['poc']],rd,bd);policy=None;ctrl_grid=128
        elif control in ('qg64_roi_m2_bg_p4','qg64_roi_m2_bg_p6'):
            rd,bd={'qg64_roi_m2_bg_p4':(-2,4),'qg64_roi_m2_bg_p6':(-2,6)}[control]
            fixed=lambda obs:qg64_roi_pair_action(boxes[obs['poc']],rd,bd);policy=None;ctrl_grid=64
        elif control=='qg64_temporal':
            fixed=lambda obs:qg64_temporal_action(boxes[obs['poc']],obs['temporal_layer'],obs['reference']);policy=None;ctrl_grid=64
        elif control=='qg64_detector_free_temporal':
            if imp_model is None:raise ValueError('qg64_detector_free_temporal requires importance_checkpoint')
            ctrl_raw=np.memmap(source,dtype=np.uint8,mode='r',shape=(profile.frames,FB))
            def _df_temp(obs):
                p=obs['poc']
                y_cur=ctrl_raw[p,:W*H];y_prev=ctrl_raw[p-1,:W*H] if p>0 else None
                if isinstance(imp_model,ImportanceNetV2QG64):
                    p_imp=imp_model.predict_yuv(ctrl_raw[p],y_prev,luma_local_activity_qg64(y_cur))
                else:
                    act=np.asarray(obs['activity'],np.float32)
                    act=np.clip(np.log((act+1e-6)/(np.median(act)+1e-6)),-4,4)/4
                    p_imp=imp_model.predict(y_cur,y_prev,obs['qp'],act)
                return qg64_detector_free_temporal_action(p_imp,obs['temporal_layer'],obs['reference'])
            fixed=_df_temp;policy=None;ctrl_grid=64
        elif control!='ppo':raise ValueError('Unknown diagnostic control')
        try:
            result,batch=run_episode(encoder=spec['encoder'],decoder=spec['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=DETECTOR_ID,
              profile=profile,rate=spec['rate'],folder=folder,model=policy,fixed=fixed,anchor=anchor,price=spec['price'],deterministic=spec['split']!='train',split=spec['split'],reward_config=RewardConfig(**spec.get('reward_config',{})),state_version=version,reward_scale=spec.get('reward_scale',100.),validation_gt=spec.get('validation_gt'),training_gt=spec.get('training_gt'),action_grid=ctrl_grid,importance_model=imp_model)
        finally:
            if ctrl_raw is not None:ctrl_raw._mmap.close()
        cache_meta=json.loads((cache/key/'cache.json').read_text())
        atomic_json(folder/'collector.json',{'video':spec['video'],'split':spec['split'],'device':spec['device'],'model_sha256':model_hash(model),'input_cache_key':key,'seed':spec['seed'],
          'control':control,'source_stage_timing':cache_meta.get('timing'),'state_version':version,'reward_config':result['reward_config'],'reward_scale':result['reward_scale']})
        seal=json.loads((folder/'SEAL.json').read_text());seal['collector.json']=digest(folder/'collector.json');atomic_json(folder/'SEAL.json',seal)
        return {'folder':str(folder),'result':result,'pid':os.getpid(),'device':spec['device'],'model_sha256':model_hash(model),'video':spec['video']}
    finally:detector.close()

def collect(specs):
    if not specs:raise ValueError('Empty collection')
    if len({(s['video'],s['rate'],s['split']) for s in specs})!=len(specs):raise ValueError('Concurrent duplicate anchor key')
    modes={collector_mode(s.get('state_version',LEGACY_STATE)) for s in specs}
    if len(modes)!=1:raise ValueError('Cannot mix collector execution profiles')
    sequential=modes=={'single-gpu-sequential'}
    if not sequential and len({s['device'] for s in specs})!=len(specs):
        raise ValueError('One episode per device per batch is required')
    # Keep logical clip order, seeds and one transition per picture unchanged.
    # A fresh child per clip avoids detector/CUDA state leaking across episodes.
    work=[dict(s,device='cuda:0') for s in specs] if sequential else specs
    ctx=mp.get_context('spawn')
    with ctx.Pool(1 if sequential else len(specs),maxtasksperchild=1 if sequential else None) as pool:
        results=pool.map(_worker,work,chunksize=1)
    if len({x['pid'] for x in results})!=len(specs):raise ValueError('Collectors were not independent processes')
    return results

def load_batches(results,*,expected_split=None,state_version=None,reward_config=None,reward_scale=None,expected_model=None):
    if not results:raise ValueError('Empty rollout batch')
    if len({str(Path(r['folder']).resolve()) for r in results})!=len(results):raise ValueError('Duplicate rollout episode')
    records=[];contracts=[]
    for r in results:
        proof=verified_result(r['folder'])
        if proof is None or proof!=r['result']:raise ValueError('Rollout evidence does not match collector')
        version=proof.get('state_version',LEGACY_STATE);sc,gc=state_shape(version)
        cfg=proof['reward_config'];scale=proof.get('reward_scale',100.)
        if expected_split is not None and proof['split']!=expected_split:raise ValueError('Rollout split mismatch; never train on validation')
        if state_version is not None and version!=state_version:raise ValueError('Rollout state schema mismatch')
        if reward_config is not None and cfg!=asdict(reward_config):raise ValueError('Rollout reward binding mismatch')
        if reward_scale is not None and scale!=reward_scale:raise ValueError('Rollout reward scale mismatch')
        if expected_model is not None and proof['model_sha256']!=expected_model:raise ValueError('Rollout is not from the current policy')
        if RewardConfig(**cfg).gt_ap:
            key='training_ap' if proof['split']=='train' else 'validation_ap'
            expected_protocol=TRAINING_REWARD_PROTOCOL if proof['split']=='train' else VALIDATION_SELECTION
            ap=proof.get(key);base=proof.get('anchor_'+key)
            if ap is None or base is None or ap['protocol']!=expected_protocol or base['protocol']!=expected_protocol:
                raise ValueError('GT reward rollout lacks same-split AP evidence')
            if any(ap[k]!=base[k] for k in ('gt_sha256','ground_truth')) or proof['task_utility']!=ap['metrics']['ap50_95'] or proof['anchor_task_utility']!=base['metrics']['ap50_95']:
                raise ValueError('GT reward rollout objective/labels mismatch')
        contracts.append((proof['split'],version,canonical(cfg),scale,proof['model_sha256']))
        with np.load(Path(r['folder'])/'rollout.npz',allow_pickle=False) as z:record={k:z[k].copy() for k in z.files}
        if expected_split is not None and proof.get('deterministic',expected_split=='val')!=(expected_split=='val'):raise ValueError('Rollout sampling mode differs from split')
        n=proof['identity']['profile']['frames']
        ny,nx,_=grid_dims(version)
        if record['x'].shape!=(n,sc,ny,nx) or record['g'].shape!=(n,gc) or record['done'].shape!=(n,) or not record['done'][-1] or record['done'][:-1].any():raise ValueError('Rollout tensor/complete episode contract mismatch')
        records.append(record)
    if len(set(contracts))!=1:raise ValueError('Cannot mix split, schema, reward or policy in a rollout batch')
    return {k:np.concatenate([r[k] for r in records]) for k in records[0]}

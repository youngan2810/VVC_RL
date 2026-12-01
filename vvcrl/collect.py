"""Fresh on-policy episodes in independent detector/native processes."""
from dataclasses import asdict
from pathlib import Path
import hashlib,json,multiprocessing as mp,os,time
import numpy as np
import torch
from .config import Profile,RewardConfig,atomic_json,canonical,digest,LEGACY_STATE,UTILITY_SCHEMA,state_shape,NY,NX,TRAINING_REWARD_PROTOCOL,VALIDATION_SELECTION,D5_STATE,CRITIC_CONTEXT_SIZE,uses_prior,REFERENCE_BASELINES
from .model import ActorCritic,model_hash
from .data import DETECTOR_ID,open_detector,prepared_clip
from .episode import run_episode,verified_result,cache_identity
from .controls import roi_action,roi_pair_action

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
    interval=int(spec.get('decision_interval',1))
    if checkpoint.get('decision_interval',1)!=interval:raise ValueError('Collector checkpoint decision interval differs')
    mode=spec.get('baseline_mode','frozen')
    if checkpoint.get('baseline_mode','frozen')!=mode:raise ValueError('Collector Critic baseline semantics differ')
    model=ActorCritic(version,interval,mode);model.load_state_dict(checkpoint['model']);model.eval()
    if model_hash(model)!=spec['model_sha256']:raise ValueError('Collector checkpoint differs from parent')
    profile=Profile(**spec['profile']);detector=open_detector(spec['tools'],spec['device'])
    try:
        cache=Path(spec['output'])/'source_cache'/spec['device'].replace(':','_')
        source,boxes,key=prepared_clip(spec['input'],cache,spec['video'],profile.frames,detector,spec['split'])
        anchor=anchor_episode(spec,detector,source,boxes,profile)
        folder=Path(spec['output'])/'episodes'/spec['episode_id']
        control=spec.get('control','ppo');fixed=None;policy=model
        if control=='random':
            rng=np.random.default_rng(spec['seed']);fixed=lambda obs:rng.integers(-2,3,12);policy=None
        elif control=='fixed_m2':fixed=lambda obs:np.full(12,-2);policy=None
        elif control=='fixed_p2':fixed=lambda obs:np.full(12,2);policy=None
        elif control=='noop':fixed=lambda obs:np.zeros(12,int);policy=None
        elif control in ('roi_protect','roi_redistribute'):
            fixed=lambda obs:roi_action(boxes[obs['poc']],control=='roi_redistribute');policy=None
        elif control in ('roi_0_bg_p1','roi_m1_bg_p1','roi_m2_bg_p1','roi_0_bg_m1'):
            rd,bd={'roi_0_bg_p1':(0,1),'roi_m1_bg_p1':(-1,1),'roi_m2_bg_p1':(-2,1),'roi_0_bg_m1':(0,-1)}[control]
            fixed=lambda obs:roi_pair_action(boxes[obs['poc']],rd,bd);policy=None
        elif control!='ppo':raise ValueError('Unknown diagnostic control')
        result,batch=run_episode(encoder=spec['encoder'],decoder=spec['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=DETECTOR_ID,
          profile=profile,rate=spec['rate'],folder=folder,model=policy,fixed=fixed,anchor=anchor,price=spec['price'],deterministic=spec['split']!='train',split=spec['split'],reward_config=RewardConfig(**spec.get('reward_config',{})),state_version=version,reward_scale=spec.get('reward_scale',100.),validation_gt=spec.get('validation_gt'),training_gt=spec.get('training_gt'))
        cache_meta=json.loads((cache/key/'cache.json').read_text())
        atomic_json(folder/'collector.json',{'video':spec['video'],'split':spec['split'],'device':spec['device'],'model_sha256':model_hash(model),'input_cache_key':key,'seed':spec['seed'],
          'control':control,'source_stage_timing':cache_meta.get('timing'),'state_version':version,'reward_config':result['reward_config'],'reward_scale':result['reward_scale']})
        seal=json.loads((folder/'SEAL.json').read_text());seal['collector.json']=digest(folder/'collector.json');atomic_json(folder/'SEAL.json',seal)
        return {'folder':str(folder),'result':result,'pid':os.getpid(),'device':spec['device'],'model_sha256':model_hash(model),'video':spec['video']}
    finally:detector.close()

def collect(specs):
    if not specs:raise ValueError('Empty collection')
    if len({(s['video'],s['rate'],s['split']) for s in specs})!=len(specs):raise ValueError('Concurrent duplicate anchor key')
    if len({s['device'] for s in specs})!=len(specs):raise ValueError('One episode per device per batch is required')
    ctx=mp.get_context('spawn')
    with ctx.Pool(len(specs)) as pool:results=pool.map(_worker,specs)
    if len({x['pid'] for x in results})!=len(specs):raise ValueError('Collectors were not independent processes')
    return results

def load_batches(results,*,expected_split=None,state_version=None,reward_config=None,reward_scale=None,expected_model=None,decision_interval=None,baseline_mode=None):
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
        interval=proof.get('decision_interval',1)
        if baseline_mode is not None and proof.get('baseline_mode','frozen')!=baseline_mode:raise ValueError('Rollout baseline semantics differ')
        if type(interval) is not int or interval not in (1,8):raise ValueError('Invalid rollout interval')
        if interval>1 and (version!=D5_STATE or proof.get('rollout_schema')!='coding-group-policy/1' or proof.get('policy_transitions')!=(proof['identity']['profile']['frames']+interval-1)//interval):raise ValueError('Grouped rollout schema/decision count mismatch')
        if decision_interval is not None and interval!=decision_interval:raise ValueError('Rollout decision interval differs')
        contracts.append((proof['split'],version,canonical(cfg),scale,proof['model_sha256'],interval,proof.get('baseline_mode','frozen')))
        with np.load(Path(r['folder'])/'rollout.npz',allow_pickle=False) as z:record={k:z[k].copy() for k in z.files}
        if expected_split is not None and proof.get('deterministic',expected_split=='val')!=(expected_split=='val'):raise ValueError('Rollout sampling mode differs from split')
        pictures=proof['identity']['profile']['frames'];n=(pictures+interval-1)//interval
        if record['x'].shape!=(n,sc,NY,NX) or record['g'].shape!=(n,gc) or record['done'].shape!=(n,) or not record['done'][-1] or record['done'][:-1].any():raise ValueError('Rollout tensor/complete episode contract mismatch')
        if version==D5_STATE:
            mode='causal-task-prefix' if proof['split']=='train' else 'actor-only-no-training-value'
            if proof.get('critic_mode')!=mode:raise ValueError('Wrong critic collection mode')
            for key,shape in (('critic_context',(n,CRITIC_CONTEXT_SIZE)),('task_return',(n,)),('cost_return',(n,))):
                if key not in record or record[key].shape!=shape or not np.isfinite(record[key]).all():raise ValueError('Missing causal critic evidence: '+key)
            if not np.allclose(record['task_return'],scale*proof['clip_objective']['task_component'],rtol=0,atol=2e-5) or not np.allclose(record['cost_return'],scale*proof['clip_objective']['overshoot_fraction'],rtol=0,atol=2e-5):raise ValueError('Critic targets differ from real clip objective')
            if interval>1:
                from .rollout import validate_group
                validate_group(record,pictures,interval)
                with np.load(Path(r['folder'])/'pictures.npz',allow_pickle=False) as f:picture_record={k:f[k].copy() for k in f.files}
                starts=record['picture_start']
                for key in ('x','g','actions','aux_target','aux_weight'):
                    if not np.array_equal(record['picture_'+key],picture_record[key]):raise ValueError('Picture auxiliary evidence differs')
                for key in ('critic_context','task_return','cost_return','log_prob','value',*(('critic_prior',) if uses_prior(proof.get('baseline_mode')) else ())):
                    if not np.array_equal(record[key],picture_record[key][starts]):raise ValueError('Decision is not the group start: '+key)
                summed=np.array([picture_record['reward'][s:s+c].astype(np.float64).sum() for s,c in zip(starts,record['picture_count'])],np.float32)
                if not np.array_equal(record['reward'],summed):raise ValueError('Grouped reward conservation failed')
            else:picture_record=record
            if proof['split']=='train':
                from .state import CausalTaskContext
                frames=json.loads((Path(r['folder'])/'frames.json').read_text());ap=proof['training_ap'];base=proof['anchor_training_ap']
                labels={f['poc']:f for f in ap['ground_truth']};pred={f['image_id']:f['boxes'] for f in ap['predictions']};anchor_pred={f['image_id']:f['boxes'] for f in base['predictions']};context=CausalTaskContext(pictures,paired_ap=uses_prior(proof.get('baseline_mode')))
                for k,frame in enumerate(frames):
                    if not np.array_equal(picture_record['critic_context'][k],context.before(k)):raise ValueError('Critic context uses current/future data or differs from completed prefix')
                    if uses_prior(proof.get('baseline_mode')):
                        cap=proof['clip_objective']['budget_cap_bits']
                        reference_cost=max(0.,(proof['anchor_bits']-cap)/proof['budget']) if proof.get('baseline_mode') in REFERENCE_BASELINES else None
                        prior=context.prior(k,frame['reward']['previous_bits'],proof['budget'],cap,reference_cost=reference_cost)
                        if not np.array_equal(picture_record['critic_prior'][k],prior):raise ValueError('Prior contains unavailable/current/future outcomes or wrong cap')
                    label=labels.get(frame['poc']);context.advance(k,frame['poc'],label['boxes'] if label else None,pred[label['image_id']] if label else None,anchor_pred[label['image_id']] if label else None)
            elif record['critic_context'].any() or record['value'].any() or ('critic_prior' in record and record['critic_prior'].any()):raise ValueError('Validation must be Actor-only')
        records.append(record)
    if len(set(contracts))!=1:raise ValueError('Cannot mix split, schema, reward or policy in a rollout batch')
    from .rollout import concatenate
    return concatenate(records)

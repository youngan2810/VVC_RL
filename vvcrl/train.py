from dataclasses import asdict
from pathlib import Path
import itertools,json,time,uuid,math,sys
import numpy as np
import torch
from .config import (Profile,PPOConfig,RewardConfig,RATES,atomic_json,digest,LEGACY_STATE,CHECKPOINT_SCHEMA,
                     D_STATES,D5_STATE,D51_STATE,is_d51,is_d8_v4,resolve_ppo_config,resolve_reward_config)
from .locked.data import VideoCatalog
from .model import ActorCritic,model_hash,state_dict_hash
from .ppo import PPO,policy_state_diagnostics
from .world_model import make_learner
from .reward import RatePrices
from .validation import validation_summary,rd_validation_summary,better_rd_checkpoint,selection_progress,rollout_summary
from .collect import collect,load_batches
from .gates import binding,require_gate
from .artifacts import export_run
from .policy_diagnostics import validation_policy_diagnostics

def mixed_train_schedule(videos,rates=RATES,*,seed=20261120):
    """Deterministic seeded interleaving: one video per round and every video/rate once.

    Each round spans all source videos; adjacent collector pairs cannot share a
    video. Use a private NumPy RNG so Actor/Critic initialization and PPO RNG
    remain exactly as in the blocked-order baseline.
    """
    videos=tuple(videos);rates=tuple(rates)
    if len(videos)<2 or len(videos)%2 or len(set(videos))!=len(videos):
        raise ValueError('Mini schedule requires an even number of distinct videos')
    if not rates or len(set(rates))!=len(rates):
        raise ValueError('Mini schedule requires distinct bitrate levels')
    rng=np.random.default_rng(seed)
    schedule=[]
    for round_index in range(len(rates)):
        for index in rng.permutation(len(videos)):
            i=int(index)
            schedule.append((videos[i],rates[(i+round_index)%len(rates)]))
    return schedule

def epoch_train_schedule(videos,rates=RATES,*,total_episodes=80,train_schedule='mixed',seed=20261120):
    """Deterministic multi-epoch on-policy clip schedule (re-encodes freshly with new policy)."""
    videos=tuple(videos);rates=tuple(rates)
    if len(videos)<2 or len(set(videos))!=len(videos) or not rates or len(set(rates))!=len(rates):
        raise ValueError('Invalid train video/rate list')
    schedule=[];epoch=0
    while len(schedule)<max(total_episodes,len(videos)*len(rates)):
        if train_schedule=='mixed':
            if len(videos)%2==0:
                ep=mixed_train_schedule(videos,rates,seed=seed+epoch*10007)
            else:
                rng=np.random.default_rng(seed+epoch*10007)
                ep=[(videos[int(i)],rates[(int(i)+r_idx)%len(rates)]) for r_idx in range(len(rates)) for i in rng.permutation(len(videos))]
        else:
            ep=list(itertools.product(videos,rates))
        if schedule and len(schedule)%2==1 and ep[0]==schedule[-1]:
            ep=ep[1:]+ep[:1]
        schedule.extend(ep);epoch+=1
    return schedule

def save_checkpoint(path,model,ppo,prices,iteration,episodes,bind,best,seed):
    if bind.get('ppo')!=asdict(ppo.config):raise ValueError('Checkpoint PPO config differs from training binding')
    if bind.get('state_version',LEGACY_STATE)!=model.state_version:raise ValueError('Checkpoint state schema differs from model')
    if ppo.model is not model:raise ValueError('Checkpoint optimizer/model mismatch')
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    payload={'schema':CHECKPOINT_SCHEMA,'model':model.state_dict(),'optimizer':ppo.optimizer.state_dict(),
      'prices':prices.state(),'iteration':iteration,'episodes':episodes,'binding':bind,'best_validation':best,'seed':seed,
      'torch_rng':torch.get_rng_state(),'model_sha256':model_hash(model),'ppo_config':asdict(ppo.config),'state_version':model.state_version}
    if hasattr(ppo,'extra_state_dict'):payload['learner_state']=ppo.extra_state_dict()
    torch.save(payload,tmp)
    tmp.replace(p);atomic_json(p.with_suffix('.identity.json'),{'sha256':digest(p),'model_sha256':model_hash(model),'iteration':iteration,'binding':bind,'checkpoint_schema':CHECKPOINT_SCHEMA,'state_version':model.state_version})

def load_checkpoint(path,model,ppo,expected):
    p=Path(path);identity=json.loads(p.with_suffix('.identity.json').read_text())
    if digest(p)!=identity['sha256']:raise ValueError('Checkpoint digest differs')
    c=torch.load(p,map_location='cpu',weights_only=True)
    schema=c.get('schema')
    if schema not in (CHECKPOINT_SCHEMA,'vvc-rl-checkpoint/2'):
        raise ValueError('Legacy frozen controls cannot resume a current PPO experiment')
    if (c.get('binding')!=expected
            or c.get('ppo_config')!=asdict(ppo.config) or expected.get('ppo')!=asdict(ppo.config)):
        raise ValueError('Checkpoint PPO/GAE/schedule/reward/source/environment binding differs; resume blocked')
    if schema=='vvc-rl-checkpoint/2' and 'state_version' in expected:raise ValueError('Historical checkpoint cannot resume a versioned experiment')
    if c.get('state_version',LEGACY_STATE)!=expected.get('state_version',LEGACY_STATE) or model.state_version!=expected.get('state_version',LEGACY_STATE):raise ValueError('Checkpoint state schema differs; resume blocked')
    if ppo.model is not model:raise ValueError('Checkpoint optimizer/model mismatch')
    if any(identity.get(k)!=c.get(k) for k in ('model_sha256','iteration','binding')):raise ValueError('Checkpoint sidecar identity differs')
    if schema==CHECKPOINT_SCHEMA and (identity.get('checkpoint_schema')!=schema or identity.get('state_version')!=model.state_version):raise ValueError('Checkpoint sidecar schema differs')
    weights=c['model'];target=model.state_dict()
    if set(weights)!=set(target) or any(weights[k].shape!=target[k].shape or weights[k].dtype!=target[k].dtype for k in target) or state_dict_hash(weights)!=c['model_sha256']:raise ValueError('Checkpoint weight identity/shape differs')
    model.load_state_dict(weights);ppo.optimizer.load_state_dict(c['optimizer'])
    if 'learner_state' in c and hasattr(ppo,'load_extra_state_dict'):ppo.load_extra_state_dict(c['learner_state'])
    if model_hash(model)!=c['model_sha256']:raise ValueError('Checkpoint weight identity differs')
    torch.set_rng_state(c['torch_rng']);return c

def run_protocol(output,seed,val_every,resume):
    """Never overwrite a completed run or silently change the selection cadence."""
    output=Path(output);path=output/'RUN_PROTOCOL.json'
    wanted={'schema':'vvc-rl-run/1','seed':seed,'val_every':val_every}
    if resume:
        latest=output/'checkpoints/latest.pt'
        if Path(resume).resolve()!=latest.resolve() or not latest.is_file():
            raise ValueError('Resume requires latest checkpoint in the same imported run directory')
        if not path.is_file() or json.loads(path.read_text())!=wanted:
            raise ValueError('Resume seed/validation cadence differs or run protocol missing')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('New training requires an empty output directory')
    return wanted

def resume_progress(output,state):
    """Fail closed on inconsistent journals; never reuse an older update."""
    output=Path(output);latest=output/'checkpoints/latest.pt'
    progress=json.loads((output/'PROGRESS.json').read_text())
    expected={str(k):state[k] for k in ('iteration','episodes')}
    if any(progress.get(k)!=v for k,v in expected.items()) or progress.get('checkpoint')!='checkpoints/latest.pt' or progress.get('checkpoint_sha256')!=digest(latest) or any(progress.get(k)!=v for k,v in selection_progress(state['best_validation'],state.get('binding',{})).items()):
        raise ValueError('Resume journal/checkpoint mismatch; recover last intact SAFE export')
    if type(progress.get('validation_pending')) is not bool:raise ValueError('Resume validation journal missing')
    expected_ids={f'{i:06}' for i in range(1,state['iteration']+1)}
    updates=output/'updates'
    if {p.stem for p in updates.glob('*.json')}!=expected_ids or {p.stem.removesuffix('_signals') for p in updates.glob('*_signals.npz')}!=expected_ids:
        raise ValueError('Incomplete or newer update history; recover last intact SAFE export')
    for p in updates.glob('*.json'):
        if json.loads(p.read_text()).get('iteration')!=int(p.stem):raise ValueError('Update journal identity mismatch')
    return progress['validation_pending']

def check_update_budget(iteration,episodes,updates,schedule_size,pending,clips_per_update=2,allow_multi_epoch=False):
    if episodes<0 or iteration<0 or iteration*clips_per_update!=episodes or updates<0 or (updates==0 and not pending):
        raise ValueError('Mini schedule/resume exceeds the unique train budget or has nothing pending')
    if not allow_multi_epoch and episodes+clips_per_update*updates>schedule_size:
        raise ValueError('Mini schedule/resume exceeds the unique train budget or has nothing pending')

def export_training_run(output,invocation,failed=False):
    """A failed attempt must not overwrite the last resumable SAFE export."""
    output=Path(output)
    name=f'VVC_RL_MINI_{output.name}'
    destination=output.parent/(name+(f'_FAILED_{invocation}' if failed else '')+'_SAFE.zip')
    return export_run(output,destination)

def mini_train(root,output,preflight,toolchain,input_root,tools,*,updates=10,val_every=5,profile=Profile(),seed=20261120,resume=None,authorized=False,hours=10.,reward_config=None,ppo_config=None,train_schedule='mixed',state_version=LEGACY_STATE,importance_checkpoint=None,clips_per_update=2,dataset_mode='mini',validate_initial=None):
    if not authorized:raise RuntimeError('Training disabled: explicitly pass --start-mini-training after reviewing full preflight')
    ppo_config=resolve_ppo_config(state_version,ppo_config)
    reward_config=resolve_reward_config(state_version,reward_config)
    imp_sha=digest(importance_checkpoint) if importance_checkpoint else None
    root=Path(root);output=Path(output);bind=binding(root,toolchain,profile,2,reward_config,ppo_config,train_schedule,state_version,importance_sha256=imp_sha,clips_per_update=clips_per_update,dataset_mode=dataset_mode);require_gate(preflight,bind)
    if type(updates) is not int or type(val_every) is not int or type(seed) is not int or updates<0 or (updates==0 and not resume) or val_every<1 or seed<0 or not math.isfinite(hours) or not 0<hours<=11.75:raise ValueError('Invalid update budget, seed, validation cadence or hours')
    rd_selection='validation_selection' in bind
    if rd_selection:
        from .data import validation_ground_truth
        val_gt=validation_ground_truth(input_root,profile.frames,dataset_mode=dataset_mode)
    else:val_gt={}
    if reward_config.uses_train_gt:
        from .data import training_ground_truth
        train_gt=training_ground_truth(input_root,profile.frames,dataset_mode=dataset_mode)
    else:train_gt={}
    run_contract=run_protocol(output,seed,val_every,resume)
    output.mkdir(parents=True,exist_ok=True);protocol=output/'TRAIN_BINDING.json'
    if resume and not protocol.is_file():raise ValueError('Resume training binding missing')
    invocation=uuid.uuid4().hex[:12]
    if protocol.exists() and json.loads(protocol.read_text())!=bind:raise ValueError('Output contains a different experiment')
    if not resume:
        atomic_json(protocol,bind);atomic_json(output/'RUN_PROTOCOL.json',run_contract)
        if rd_selection:atomic_json(output/'VALIDATION_GT.json',val_gt)
        if train_gt:atomic_json(output/'TRAINING_GT.json',train_gt)
    elif rd_selection and json.loads((output/'VALIDATION_GT.json').read_text())!=val_gt:
        raise ValueError('Resume Validation GT coverage/identity differs')
    if resume and train_gt and json.loads((output/'TRAINING_GT.json').read_text())!=train_gt:
        raise ValueError('Resume Training GT coverage/identity differs')
    torch.set_num_threads(1);torch.manual_seed(seed)
    model=ActorCritic(state_version);ppo=make_learner(model,ppo_config);prices=RatePrices();iteration=episodes=0;best=None if rd_selection else 0.;pending=False
    if resume:
        state=load_checkpoint(resume,model,ppo,bind);iteration=state['iteration'];episodes=state['episodes'];seed=state['seed'];best=state['best_validation']
        if seed!=run_contract['seed']:raise ValueError('Checkpoint seed differs from run protocol')
        prices=RatePrices(**state['prices']);pending=resume_progress(output,state)
        if pending and iteration%val_every:raise ValueError('Unexpected pending validation')
    catalog=VideoCatalog(input_root,mode=dataset_mode,seed=20261111);catalog.check_available(('train','val'))
    allow_multi=is_d51(state_version)
    needed_eps=episodes+clips_per_update*updates
    schedule=epoch_train_schedule(catalog.selected['train'],total_episodes=needed_eps,train_schedule=train_schedule,seed=seed) if allow_multi else (mixed_train_schedule(catalog.selected['train'],seed=seed) if train_schedule=='mixed' else list(itertools.product(catalog.selected['train'],RATES)))
    check_update_budget(iteration,episodes,updates,len(schedule),pending,clips_per_update=clips_per_update,allow_multi_epoch=allow_multi)
    deadline=time.monotonic()+hours*3600
    def specs(items,split,snapshot,tag,seed_offset=0):
        return [dict(input=str(input_root),output=str(output),tools=str(tools),encoder=str(toolchain['encoder']),decoder=str(toolchain['decoder']),
          snapshot=str(snapshot),model_sha256=model_hash(model),profile=asdict(profile),reward_config=asdict(reward_config),reward_scale=ppo_config.reward_scale,state_version=state_version,video=v,split=split,rate=r,price=prices.values[str(r)],
          seed=seed+episodes+seed_offset+i,device=f'cuda:{i}',episode_id=f'{invocation}_{tag}_{i}',validation_gt=val_gt.get(v) if split=='val' else None,
          training_gt=train_gt.get(v) if split=='train' else None,importance_checkpoint=str(importance_checkpoint) if importance_checkpoint else None,
          importance_sha256=imp_sha,dataset_mode=dataset_mode) for i,(v,r) in enumerate(items)]
    latest=output/'checkpoints/latest.pt'
    def publish(pending):
        save_checkpoint(latest,model,ppo,prices,iteration,episodes,bind,best,seed)
        atomic_json(output/'PROGRESS.json',{'iteration':iteration,'episodes':episodes,'checkpoint':'checkpoints/latest.pt',**selection_progress(best,bind),'checkpoint_sha256':digest(latest),'validation_pending':pending})
    def finish_validation():
        nonlocal best
        val_snapshot=output/'snapshots'/f'validation_{iteration:06}.pt'
        val_snapshot.parent.mkdir(exist_ok=True)
        torch.save({'model':model.state_dict(),'state_version':state_version},val_snapshot)
        val_items=list(itertools.product(catalog.selected['val'],RATES if rd_selection else (50,120,200)));validation=[];before=model_hash(model)
        for j in range(0,len(val_items),2):
            if time.monotonic()>deadline-900:break
            validation+=collect(specs(val_items[j:j+2],'val',val_snapshot,f'val_update{iteration:06}_batch{j:03}'))
        if model_hash(model)!=before:raise ValueError('Validation changed model')
        bal_rd=rd_selection and is_d8_v4(state_version)
        report=(rd_validation_summary(validation,val_items,reward_config,balanced=bal_rd) if rd_selection else validation_summary(validation,val_items,reward_config))
        score=report['macro_delta_quality']
        val_batch=load_batches(validation,expected_split='val',state_version=state_version,reward_config=reward_config,reward_scale=ppo_config.reward_scale,expected_model=before) if validation else None
        report.update(model_unchanged=True,model_sha256=before,rollout_diagnostics=rollout_summary(validation),
                      ppo_config=asdict(ppo.config),train_schedule=train_schedule,
                      policy_head_state_diagnostics=policy_state_diagnostics(model,val_batch) if validation else {})
        if state_version in D_STATES and validation:
            report['state_sensitivity']=validation_policy_diagnostics(model,val_batch,validation,reward_config)
            if model_hash(model)!=before:raise ValueError('State diagnostics modified policy')
        atomic_json(output/'validations'/f'{iteration:06}.json',report)
        if not report['complete']:return False
        if not rd_selection and state_version in D_STATES and report['eligible_utility_checkpoint']:
            # Secondary diagnostic checkpoint; F1 remains the preregistered
            # primary criterion and resume always uses latest. Exclude current
            # iteration so a pending validation can be safely rerun.
            previous=[json.loads(p.read_text()) for p in (output/'validations').glob('*.json') if int(p.stem)<iteration]
            prior_best=max([0.]+[r['macro_delta_utility'] for r in previous if r.get('eligible_utility_checkpoint')])
            if report['macro_delta_utility']>prior_best:
                save_checkpoint(output/'checkpoints/best_utility.pt',model,ppo,prices,iteration,episodes,bind,best,seed)
        if rd_selection and better_rd_checkpoint(report,best,balanced=bal_rd):
            best={**(report['bd_balanced'] if bal_rd else report['bd_ap50_95']),'iteration':iteration}
            save_checkpoint(output/'checkpoints/best_validation.pt',model,ppo,prices,iteration,episodes,bind,best,seed)
        elif not rd_selection and report['eligible_checkpoint'] and score>best:
            best=score;save_checkpoint(output/'checkpoints/best_validation.pt',model,ppo,prices,iteration,episodes,bind,best,seed)
        publish(False)
        return True
    try:
        if pending:
            # Never advance the train schedule past an incomplete selection point.
            pending=not finish_validation()
            if pending:return {'iteration':iteration,'episodes':episodes,**selection_progress(best,bind),'validation_pending':True}
        do_val0=is_d51(state_version) if validate_initial is None else bool(validate_initial)
        if do_val0 and not resume and iteration==0 and not pending:
            if not finish_validation():
                return {'iteration':iteration,'episodes':episodes,**selection_progress(best,bind),'validation_pending':True}
            export_training_run(output,invocation)
        for _ in range(updates):
            if time.monotonic()>deadline-900:break
            snapshot=output/'snapshots'/f'collector_{iteration:06}.pt';snapshot.parent.mkdir(exist_ok=True)
            torch.save({'model':model.state_dict(),'state_version':state_version},snapshot)
            items=schedule[episodes:episodes+clips_per_update]
            rows=[]
            for chunk in range(0,len(items),2):
                rows+=collect(specs(items[chunk:chunk+2],'train',snapshot,f'train_update{iteration:06}_c{chunk:02}',seed_offset=chunk))
            stats=ppo.update(load_batches(rows,expected_split='train',state_version=state_version,reward_config=reward_config,reward_scale=ppo_config.reward_scale,expected_model=model_hash(model)),diagnostics_path=output/'updates'/f'{iteration+1:06}_signals.npz');episodes+=len(items);iteration+=1
            prices.update([r['result'] for r in rows],training=True,config=reward_config)
            atomic_json(output/'updates'/f'{iteration:06}.json',{'iteration':iteration,'episodes':episodes,'stats':stats,'prices':prices.state(),'rollout_diagnostics':rollout_summary(rows),
              'schedule_mode':train_schedule,'ppo_config':asdict(ppo_config),'completed':[{'video':r['video'],'rate':r['result']['rate'],'bits':r['result']['bits'],'budget':r['result']['budget'],'quality':r['result']['task_retention_f1_v2'],'task_utility':r['result']['task_utility'],'utility_version':r['result']['utility_version']} for r in rows]})
            pending=iteration%val_every==0
            publish(pending)
            # Publish a resumable boundary before an expensive validation.
            if pending:export_training_run(output,invocation)
            if pending:pending=not finish_validation()
            export_training_run(output,invocation)
            print('MINI_UPDATE_COMPLETE',iteration,episodes,stats,'validation_pending',pending,flush=True)
            if pending:break
        return {'iteration':iteration,'episodes':episodes,**selection_progress(best,bind),'validation_pending':pending}
    finally:
        if sys.exc_info()[0] is None:export_training_run(output,invocation)
        else:
            try:export_training_run(output,invocation,failed=True)
            except Exception as export_error:print('FAILURE_EXPORT_ERROR',repr(export_error),flush=True)

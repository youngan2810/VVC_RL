from dataclasses import asdict
from pathlib import Path
import hashlib,json,time,shutil,gzip
import numpy as np
from .config import FB,W,H,DELTAS,TASK,GT_TASK,RewardConfig,atomic_json,digest,canonical,LEGACY_STATE,FEEDBACK_STATE,state_shape,UTILITY_SCHEMA,uses_feedback,D_STATES,validate_experiment,D4_STATE,D5_STATE,BUDGET_STATES,BUDGET_VALUE_SCALE,resolve_reward_config,TRAINING_REWARD_PROTOCOL,VALIDATION_SELECTION,uses_prior,critic_prior_size,REFERENCE_BASELINES
from .engine import NativeProcess,verify_decode,audit_trace
from .state import StateBuilder,CausalTaskContext
from .metrics import task,summary
from .reward import reward,clip_objective,ProgressiveBudget
from .model import model_hash

def cache_identity(source,profile,rate,encoder,detector_identity,boxes,reward_config=None):
    teacher_sha=hashlib.sha256(canonical(boxes).encode()).hexdigest()
    return {'source_pixel_sha256':digest(source),'source_teacher_sha256':teacher_sha,'profile':asdict(profile),'rate':rate,'encoder_sha256':digest(encoder),'detector':detector_identity,'task':GT_TASK if reward_config is not None and reward_config.gt_ap else TASK,'utility_schema':UTILITY_SCHEMA}

def run_episode(*,encoder,decoder,source,boxes,detector,detector_identity,profile,rate,folder,model=None,anchor=None,price=1.,deterministic=False,fixed=None,split='train',verify=True,reward_config=None,state_version=LEGACY_STATE,reward_scale=100.,validation_gt=None,training_gt=None):
    # No-op references have no Actor schema but use the explicitly bound reward.
    reward_config=resolve_reward_config(state_version,reward_config) if model is not None or state_version in D_STATES else (reward_config or RewardConfig()).validate()
    if not np.isfinite(reward_scale) or reward_scale<=0:raise ValueError('Invalid reward scale')
    if state_version in BUDGET_STATES and reward_scale!=BUDGET_VALUE_SCALE:raise ValueError('Analytic value requires reward_scale=100')
    reward_config.validate();state_shape(state_version)
    if model is not None or state_version in D_STATES:validate_experiment(state_version,reward_config)
    if model is not None and fixed is not None:raise ValueError('Choose a policy or fixed control, not both')
    if model is not None and model.state_version!=state_version:raise ValueError('Episode/model state schema mismatch')
    if split not in ('train','val'):raise ValueError('This research runner does not select from Test')
    if not verify:raise ValueError('Independent decoder verification cannot be disabled')
    if validation_gt is not None and split!='val':raise ValueError('Validation GT never enters Train')
    if training_gt is not None and (split!='train' or not reward_config.gt_ap):raise ValueError('Training GT requires the explicit GT task reward')
    gt=training_gt if split=='train' else validation_gt
    ap_key='training_ap' if split=='train' else 'validation_ap'
    if reward_config.gt_ap and gt is None:raise ValueError('GT AP reward requires authenticated labels for the same split; never fall back to teacher')
    if gt is not None:
        expected_protocol=TRAINING_REWARD_PROTOCOL if split=='train' else VALIDATION_SELECTION
        if gt['protocol']!=expected_protocol:raise ValueError('GT task protocol/split differs')
        if hashlib.sha256(canonical(gt['frames']).encode()).hexdigest()!=gt['gt_sha256']:raise ValueError('GT task identity differs')
        ap_frames={f['poc']:f for f in gt['frames']}
        if len(ap_frames)!=len(gt['frames']) or not ap_frames or not set(ap_frames)<=set(range(profile.frames)):
            raise ValueError('Invalid GT task coverage')
        if reward_config.gt_ap and not any(f['boxes'] for f in gt['frames']):raise ValueError('Undefined AP reward: no annotated car in clip')
    else:ap_frames={}
    ap_predictions=[];ap_metrics=None
    identity=cache_identity(source,profile,rate,encoder,detector_identity,boxes,reward_config)
    if anchor is not None and anchor['identity']!=identity:raise ValueError('Anchor cache identity mismatch')
    if anchor is not None and ('matched_iou_f1_v1' not in anchor or any('matched_iou_f1_v1' not in v for v in anchor['by_poc'].values())):raise ValueError('Anchor utility schema missing; regenerate paired anchor')
    if anchor is not None and anchor.get('split')!=split:raise ValueError('Anchor split mismatch')
    if reward_config.gt_ap and anchor is not None:
        proof=anchor.get(ap_key)
        if proof is None or any(proof[k]!=gt[v] for k,v in (('protocol','protocol'),('gt_sha256','gt_sha256'),('ground_truth','frames'))):
            raise ValueError('GT reward anchor is missing or uses different labels')
    if len(boxes)!=profile.frames:raise ValueError('Teacher POC count mismatch')
    if split!='train' and not deterministic and fixed is None:raise ValueError('Validation policy must be deterministic')
    progress=ProgressiveBudget(profile.frames,rate*1000*profile.frames/30,reward_config,anchor) if reward_config.progressive else None
    before=model_hash(model) if model is not None else None
    interval=model.decision_interval if model is not None else 1
    decisions=[];held=None
    learned_prior=model is not None and uses_prior(model.baseline_mode)
    causal=CausalTaskContext(profile.frames,paired_ap=learned_prior) if state_version==D5_STATE and model is not None and split=='train' else None
    if causal and anchor is None:raise ValueError('Causal task critic requires the exact paired Train anchor')
    if causal:
        anchor_predictions={f['image_id']:f['boxes'] for f in anchor['training_ap']['predictions']} if anchor is not None else {}
    state=StateBuilder(source,boxes,profile.frames,rate,price,state_version,reward_config)
    try:proc=NativeProcess(encoder,source,folder,profile,rate,feedback=uses_feedback(state_version))
    except BaseException:state.close();raise
    batch={k:[] for k in ('x','g','actions','log_prob','value','reward','done','aux_target','aux_weight')};records=[];by_poc={};occupancies=[];timing={'state':0.,'decision':0.,'encode_handshake':0.,'decoded_detector':0.}
    try:
        for k in range(profile.frames):
            obs=proc.observation();started=time.perf_counter();x,g=state.build(obs);poc=obs['poc'];occupancies.append(x[0].ravel().copy());timing['state']+=time.perf_counter()-started;started=time.perf_counter()
            critic_context=causal.before(k) if causal else np.zeros(CausalTaskContext.size,np.float32)
            if learned_prior:
                from .reward import bitrate_cap
                cap=bitrate_cap(state.budget,anchor['bits'],reward_config) if causal else None
                reference_cost=max(0.,(anchor['bits']-cap)/state.budget) if causal and model.baseline_mode in REFERENCE_BASELINES else None
                critic_prior=causal.prior(k,state.used,state.budget,cap,reference_cost=reference_cost) if causal else np.zeros(critic_prior_size(model.baseline_mode),np.float32)
            if fixed is not None:
                requested=np.asarray(fixed(obs))
                if requested.size!=12 or requested.dtype.kind not in 'iu' or (requested< -2).any() or (requested>2).any():raise ValueError('Fixed control requires legal integer residuals')
                delta=requested.astype(np.int64).reshape(12);actions=delta+2;lp=value=0.
            elif model is None:actions=np.full(12,2,np.int64);delta=actions-2;lp=value=0.
            else:
                if k%interval==0:
                    if state_version==D5_STATE:held=model.act(x,g,deterministic,critic_context=critic_context if causal else None,actor_only=not bool(causal),critic_prior=critic_prior if learned_prior and causal else None)
                    else:held=model.act(x,g,deterministic)
                    decisions.append(held['factor_actions'].copy())
                out=held
                actions=(np.where(x[0].reshape(-1)>0,out['factor_actions'][0],out['factor_actions'][1]) if interval>1 else out['actions'])
                delta=actions-2;lp=float(out['log_prob']) if k%interval==0 else 0.;value=float(out['value']) if k%interval==0 else 0.
            timing['decision']+=time.perf_counter()-started;started=time.perf_counter();outcome,recon=proc.step(delta);timing['encode_handshake']+=time.perf_counter()-started
            started=time.perf_counter();yuv8=np.minimum(255,(recon.astype(np.uint32)+2)>>2).astype(np.uint8);pred=detector(yuv8);timing['decoded_detector']+=time.perf_counter()-started;metrics=task(boxes[poc],pred)
            if poc in ap_frames:
                from .data import validation_ap_prediction
                ap_started=time.perf_counter()
                ap_predictions.append({'image_id':ap_frames[poc]['image_id'],'boxes':validation_ap_prediction(detector,yuv8)})
                timing['validation_ap_detector']=timing.get('validation_ap_detector',0.)+time.perf_counter()-ap_started
            if causal:
                label=ap_frames.get(poc)
                causal.advance(k,poc,label['boxes'] if label else None,
                    ap_predictions[-1]['boxes'] if label else None,anchor_predictions[label['image_id']] if label else None)
            baseline=anchor['by_poc'][str(poc)] if anchor is not None else {'score':metrics['score'],'matched_iou_f1_v1':metrics['matched_iou_f1_v1'],'bits':outcome['bits']}
            if reward_config.gt_ap:
                score=anchor_score=0.
                if k==profile.frames-1:
                    from .metrics import coco_ap
                    ap_predictions.sort(key=lambda f:f['image_id'])
                    ap_metrics=coco_ap(gt['frames'],ap_predictions)
                    score=ap_metrics['ap50_95']
                    anchor_score=anchor[ap_key]['metrics']['ap50_95'] if anchor is not None else score
                    if score is None or anchor_score is None:raise ValueError('Undefined GT AP reward')
            else:
                utility_key='score' if reward_config.utility==TASK else reward_config.utility
                score,anchor_score=metrics[utility_key],baseline[utility_key]
            context=progress.step(poc,outcome['bits'],outcome['bits_total']) if progress is not None else None
            rew=reward(score,anchor_score,outcome['bits'],baseline['bits'],profile.frames,state.budget,price,scale=reward_scale,config=reward_config,terminal=k==profile.frames-1,
              total_bits=outcome['bits_total'] if progress is not None or k==profile.frames-1 else None,
              anchor_total_bits=(anchor['bits'] if anchor is not None else outcome['bits_total']) if k==profile.frames-1 else None,progress=context)
            ref=state.raw[poc,:W*H].astype(np.float64)*4;mse=float(np.mean((recon[:W*H].astype(np.float64)-ref)**2))
            record={k:metrics[k] for k in ('score','matched_iou_f1_v1','legacy_f1','tp','fp','fn')}
            record.update(k=k,poc=poc,bits=outcome['bits'],bits_total=outcome['bits_total'],reward=rew,
              source_boxes=np.asarray(boxes[poc]).tolist(),decoded_boxes=np.asarray(pred).tolist(),requested_delta=delta.tolist(),actions=actions.tolist(),
              state_sha256=hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest(),mse_y_10bit=mse,reconstruction_sha256=hashlib.sha256(recon.tobytes()).hexdigest())
            if model is not None:
                routed=np.where((x[0].reshape(-1)>0)[:,None],out['factor_logits'][0],out['factor_logits'][1]) if interval>1 else out['logits']
                record.update(log_probability=lp if k%interval==0 else None,value=value if k%interval==0 else None,
                              entropy_mean=float(out['entropy_mean']),logits=routed.tolist(),
                              decision_index=k//interval,decision_start=k%interval==0,held_factor_actions=out['factor_actions'].tolist())
                if k%interval==0 and state_version in BUDGET_STATES and (state_version!=D5_STATE or causal):
                    expected_offset=reward_scale*price*rew['previous_excess_bits']/state.budget
                    value_offset=float(out['value_budget_offset'])
                    if not np.isclose(value_offset,expected_offset,rtol=2e-6,atol=2e-5):
                        raise ValueError('D4 value offset differs from causal reward budget context')
                    record.update(value_residual=float(out['value_residual']),value_budget_offset=value_offset,
                                  value_budget_identity_error=abs(value_offset-expected_offset))
            if uses_feedback(state_version):record['native_feedback']={'poc':poc,'winning_qp':outcome['winning_qp'],'pre_action_ctu_qp':obs['qp']}
            records.append(record);by_poc[str(poc)]={'score':metrics['score'],'matched_iou_f1_v1':metrics['matched_iou_f1_v1'],'bits':outcome['bits']}
            for key,val in [('x',x),('g',g),('actions',actions),('log_prob',lp),('value',value),('reward',rew['train']),('done',k==profile.frames-1),('aux_target',metrics['aux_target']),('aux_weight',metrics['aux_weight'])]:batch[key].append(val)
            if state_version==D5_STATE:batch.setdefault('critic_context',[]).append(critic_context)
            if learned_prior:batch.setdefault('critic_prior',[]).append(critic_prior)
            state.advance(obs,delta,outcome)
            if (k+1)%16==0:print('PICTURE_PROGRESS',split,k+1,'/',profile.frames,'poc',poc,'bits',outcome['bits_total'],flush=True)
        result=proc.finish();result['decoder_native_parity']=verify_decode(folder,decoder,profile.frames)
        result['action_audit']=audit_trace(folder);result.update(summary(records))
        result['timing_ms_per_frame']={k:v*1000/profile.frames for k,v in timing.items()};result['timing_note']='Decision includes Actor for PPO or map construction for controls; encode_handshake includes native computation and IPC, excludes source preprocessing and independent decode'
        cats=np.concatenate([np.asarray(r['actions']) for r in records]);result['requested_action_distribution']={str(d):float(np.mean(cats==d+2)) for d in DELTAS}
        actions=np.asarray([r['requested_delta'] for r in records]);occ=np.asarray(occupancies)
        result['spatial_action_diagnostics']={'fraction_frames_nonuniform':float(np.mean(np.ptp(actions,axis=1)>0)),
          'mean_delta_object_ctus':float(actions[occ>0].mean()) if (occ>0).any() else None,
          'mean_delta_background_ctus':float(actions[occ==0].mean()) if (occ==0).any() else None,
          'per_ctu_distribution':[{str(d):float(np.mean(actions[:,i]==d)) for d in DELTAS} for i in range(12)]}
        result['mean_action_entropy']=float(np.mean([r['entropy_mean'] for r in records])) if model is not None else None
        if state_version in BUDGET_STATES and model is not None and (state_version!=D5_STATE or causal):
            result['value_budget_identity_error']=max(r['value_budget_identity_error'] for r in records if 'value_budget_identity_error' in r)
        result.update(identity=identity,state_version=state_version,split=split,rate=rate,budget=state.budget,by_poc=by_poc,coding_order=[r['poc'] for r in records],model_sha256=before,deterministic=deterministic,
          anchor_bits=anchor['bits'] if anchor is not None else result['bits'],anchor_quality=anchor['task_retention_f1_v2'] if anchor is not None else result['task_retention_f1_v2'],
          psnr_y_10bit=10*np.log10(1023**2/max(np.mean([r['mse_y_10bit'] for r in records]),1e-30)))
        if gt is not None:
            from .metrics import coco_ap
            ap_predictions.sort(key=lambda f:f['image_id'])
            gt_frames=gt['frames']
            ap={'protocol':gt['protocol'],'gt_sha256':gt['gt_sha256'],
                'ground_truth':gt_frames,'predictions':ap_predictions,'metrics':ap_metrics if ap_metrics is not None else coco_ap(gt_frames,ap_predictions)}
            if anchor is not None:
                baseline_ap=anchor.get(ap_key)
                if baseline_ap is None or any(baseline_ap[k]!=ap[k] for k in ('protocol','gt_sha256','ground_truth')):
                    raise ValueError('Anchor Validation AP protocol/GT mismatch')
            else:baseline_ap=ap
            result.update({ap_key:ap,'anchor_'+ap_key:baseline_ap})
            if reward_config.gt_ap:result['gt_ap50_95']=ap['metrics']['ap50_95']
        # Mechanical accounting identity, not a claim of learned usefulness.
        raw=sum(r['reward']['raw'] for r in records)
        result['utility_version']=reward_config.utility
        result['task_utility']=result[reward_config.utility]
        result['anchor_task_utility']=anchor[reward_config.utility] if anchor is not None else result['task_utility']
        result['anchor_matched_iou_f1_v1']=anchor['matched_iou_f1_v1'] if anchor is not None else result['matched_iou_f1_v1']
        objective=clip_objective(result['task_utility'],result['anchor_task_utility'],result['bits'],result['anchor_bits'],state.budget,price,reward_config)
        expected=objective['raw']
        result.update(reward_config=asdict(reward_config),reward_price=price,reward_scale=float(reward_scale),clip_objective=objective,
          task_reward_source=reward_config.utility,task_reward_terminal_only=reward_config.gt_ap,
          rate_reward_nonzero_steps=sum(r['reward']['bit_component']!=0 for r in records),
          budget_schedule=('online-target-terminal-correction-v1' if reward_config.online else ('anchor-coding-order-v1' if anchor is not None else 'target-linear-final-correction-v1')) if progress is not None else None)
        if not np.isclose(raw,expected,rtol=0,atol=1e-10):raise ValueError('Reward sum does not equal clip objective')
        if not np.isclose(sum(r['reward']['train'] for r in records),reward_scale*expected,rtol=0,atol=1e-8):raise ValueError('Scaled reward sum does not equal clip objective')
        result['raw_return']=raw;result['reward_identity_error']=abs(raw-expected)
        if state_version==D5_STATE:
            result['critic_mode']='causal-task-prefix' if causal else 'actor-only-no-training-value'
            batch['task_return']=[reward_scale*objective['task_component']]*profile.frames
            batch['cost_return']=[reward_scale*objective['overshoot_fraction']]*profile.frames
        if state_version in D_STATES and progress is not None:
            phase={}
            for rec,g in zip(records,batch['g']):
                key=str(int(round(float(g[6])*7)));z=rec['reward'];v=phase.setdefault(key,{'frames':0,'penalty_steps':0,'refund_steps':0,'bit_component_sum':0.,'excess_bits_max':0.})
                v['frames']+=1;v['penalty_steps']+=int(z['bit_component']<0);v['refund_steps']+=int(z['bit_component']>0)
                v['bit_component_sum']+=z['bit_component'];v['excess_bits_max']=max(v['excess_bits_max'],z['excess_bits'])
            result['reward_by_temporal_layer']=phase
        terminal_only=not reward_config.progressive and reward_config.version!='paired-linear-v1'
        result['terminal_rate_penalty_count']=sum(r['reward']['bit_component']!=0 for r in records) if terminal_only else None
        if terminal_only and any(r['reward']['bit_component']!=0 for r in records[:-1]):raise ValueError('V2 bitrate penalty must occur only at the final coding step')
        if model is not None and model_hash(model)!=before:raise ValueError('Collection/validation changed model weights')
        folder=Path(folder);atomic_json(folder/'frames.json',records);atomic_json(folder/'result.json',result)
        packed={k:np.asarray(v) for k,v in batch.items()}
        result['decision_interval']=interval
        result['baseline_mode']=model.baseline_mode if model is not None else 'frozen'
        result['policy_transitions']=(profile.frames+interval-1)//interval
        result['rollout_schema']='coding-group-policy/1' if interval>1 else 'picture-policy/1'
        atomic_json(folder/'result.json',result)
        if interval>1:
            from .rollout import group_rollout
            np.savez_compressed(folder/'pictures.npz',**packed)
            packed=group_rollout(packed,np.asarray(decisions,dtype=np.int64),interval)
        np.savez_compressed(folder/'rollout.npz',**packed)
        files={p.relative_to(folder).as_posix():digest(p) for p in folder.rglob('*') if p.is_file() and 'recon' not in p.relative_to(folder).parts and p.name!='SEAL.json'}
        atomic_json(folder/'SEAL.json',files)
        # Every raw reconstructed picture was independently verified and hashed.
        # Keep streams/POC hashes/traces, release large raw images between episodes.
        shutil.rmtree(folder/'recon')
        print('EPISODE_VERIFIED',split,profile.frames,rate,result['actual_kbps'],result['task_retention_f1_v2'],flush=True)
        return result,packed
    finally:state.close();proc.close()

def verified_result(folder):
    folder=Path(folder);seal=folder/'SEAL.json'
    if not seal.exists():return None
    manifest=json.loads(seal.read_text())
    required={'result.json','frames.json','rollout.npz','stream.266','trace.csv','command.json','encoder.log','decoder.log'}
    if not isinstance(manifest,dict) or not required<=set(manifest):raise ValueError('Episode seal lacks mandatory evidence')
    if (folder/'collector.json').exists() and 'collector.json' not in manifest:raise ValueError('Unsealed collector metadata')
    for n,h in manifest.items():
        p=(folder/n).resolve()
        if not p.is_relative_to(folder.resolve()) or not p.is_file() or digest(p)!=h:raise ValueError('Episode evidence corrupted: '+str(p))
    result=json.loads((folder/'result.json').read_text())
    if 'coding_order' in result:
        frames=json.loads((folder/'frames.json').read_text())
        if result['coding_order']!=[r['poc'] for r in frames] or set(map(str,result['coding_order']))!=set(result['by_poc']):raise ValueError('Explicit coding order differs from sealed frame trace')
    if result['bitstream_sha256']!=manifest['stream.266'] or result['bits']!=(folder/'stream.266').stat().st_size*8:raise ValueError('Episode bitstream evidence/accounting mismatch')
    if result.get('decoder_native_parity') is not True or result.get('action_audit',{}).get('qg_mapping_verified') is not True or result.get('action_audit',{}).get('winning_coverage_verified') is not True:raise ValueError('Episode native verification missing')
    return result

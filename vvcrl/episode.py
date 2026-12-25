from dataclasses import asdict
from pathlib import Path
import hashlib,json,time,shutil,gzip
import numpy as np
from .config import (FB,W,H,CTU,QG_SIZE,QG_NY,QG_NX,QG_N,DELTAS,D5_DELTAS,D8_V4_DELTAS,TASK,GT_TASK,D5_TASK,D51_TASK,D51B_TASK,D8_V4_TASK,
                     D8_V4_AP95_WEIGHT,D8_V4_AP50_WEIGHT,
                     RewardConfig,atomic_json,digest,canonical,LEGACY_STATE,FEEDBACK_STATE,state_shape,
                     UTILITY_SCHEMA,uses_feedback,D_STATES,validate_experiment,D4_STATE,D5_STATE,D51_STATE,is_d5,is_d7,is_d8,is_d8_v4,is_d8_wm_v3,is_pergop,uses_wide_qg64,
                     D7_PBG_BINS,D7_PROI_BINS,D8_PROI_LO_BINS,D8_PBG_HI_BINS,D8_FILT_BINS,D8_FILT_NAMES,D8_V4_FILT_NAMES,d8_action_bins,d8_filter_bins_pair,d8_uses_partition,d8_uses_filter,
                     BUDGET_VALUE_SCALE,resolve_reward_config,TRAINING_REWARD_PROTOCOL,D5_REWARD_PROTOCOL,D51_REWARD_PROTOCOL,D51B_REWARD_PROTOCOL,D8_V4_REWARD_PROTOCOL,
                     VALIDATION_SELECTION,action_grid_size,grid_dims,uses_budget_offset,uses_disjoint_critic)
from .engine import NativeProcess,verify_decode,audit_trace
from .state import StateBuilder
from .controls import d8_frame_controls
from .metrics import task,summary,gt_multi_iou_f1,gt_gop_ap50_95,gt_gop_dual_ap
from .reward import reward,clip_objective,ProgressiveBudget
from .model import model_hash

def cache_identity(source,profile,rate,encoder,detector_identity,boxes,reward_config=None):
    teacher_sha=hashlib.sha256(canonical(boxes).encode()).hexdigest()
    tname=D8_V4_TASK if reward_config is not None and reward_config.gop_gt_dual_ap else (D51B_TASK if reward_config is not None and reward_config.relative_train_cap else (D51_TASK if reward_config is not None and reward_config.gop_gt_ap else (D5_TASK if reward_config is not None and reward_config.gop_gt_rate else (GT_TASK if reward_config is not None and reward_config.gt_ap else TASK))))
    return {'source_pixel_sha256':digest(source),'source_teacher_sha256':teacher_sha,'profile':asdict(profile),'rate':rate,'encoder_sha256':digest(encoder),'detector':detector_identity,'task':tname,'utility_schema':UTILITY_SCHEMA}

def run_episode(*,encoder,decoder,source,boxes,detector,detector_identity,profile,rate,folder,model=None,anchor=None,price=1.,deterministic=False,fixed=None,split='train',verify=True,reward_config=None,state_version=LEGACY_STATE,reward_scale=100.,validation_gt=None,training_gt=None,action_grid=None,importance_model=None):
    # No-op references have no Actor schema but use the explicitly bound reward.
    reward_config=resolve_reward_config(state_version,reward_config) if model is not None or uses_disjoint_critic(state_version) else (reward_config or RewardConfig()).validate()
    if not np.isfinite(reward_scale) or reward_scale<=0:raise ValueError('Invalid reward scale')
    if uses_budget_offset(state_version) and reward_scale!=BUDGET_VALUE_SCALE:raise ValueError('Analytic budget value requires reward_scale=100')
    reward_config.validate();state_shape(state_version)
    if model is not None or uses_disjoint_critic(state_version):validate_experiment(state_version,reward_config)
    if model is not None and fixed is not None:raise ValueError('Choose a policy or fixed control, not both')
    if model is not None and model.state_version!=state_version:raise ValueError('Episode/model state schema mismatch')
    if split not in ('train','val'):raise ValueError('This research runner does not select from Test')
    if not verify:raise ValueError('Independent decoder verification cannot be disabled')
    if validation_gt is not None and split!='val':raise ValueError('Validation GT never enters Train')
    if training_gt is not None and (split!='train' or not reward_config.uses_train_gt):raise ValueError('Training GT requires an explicit GT task reward')
    grid=action_grid if action_grid is not None else action_grid_size(state_version)
    if grid not in (CTU,QG_SIZE):raise ValueError('Unsupported action grid: '+str(grid))
    if model is not None and grid!=action_grid_size(state_version):raise ValueError('Model/action_grid mismatch')
    ny,nx,n_cells=(QG_NY,QG_NX,QG_N) if grid==QG_SIZE else (3,4,12)
    wide_qg64=uses_wide_qg64(state_version) and grid==QG_SIZE
    min_d,max_d=((-6,6) if wide_qg64 else (-4,6)) if grid==QG_SIZE else (-2,2)
    delta_bins=(D8_V4_DELTAS if wide_qg64 else D5_DELTAS) if grid==QG_SIZE else DELTAS
    gt=training_gt if split=='train' else validation_gt
    ap_key='training_ap' if split=='train' else 'validation_ap'
    if reward_config.uses_train_gt and gt is None:raise ValueError('GT reward requires authenticated labels for the same split; never fall back to teacher')
    if gt is not None:
        expected_protocols=(TRAINING_REWARD_PROTOCOL,D5_REWARD_PROTOCOL,D51_REWARD_PROTOCOL,D51B_REWARD_PROTOCOL,D8_V4_REWARD_PROTOCOL) if split=='train' else (VALIDATION_SELECTION,)
        if gt['protocol'] not in expected_protocols:raise ValueError('GT task protocol/split differs')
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
    if reward_config.uses_train_gt and anchor is not None:
        proof=anchor.get(ap_key)
        if proof is None or any(proof[k]!=gt[v] for k,v in (('gt_sha256','gt_sha256'),('ground_truth','frames'))):
            raise ValueError('GT reward anchor is missing or uses different labels')
        if reward_config.gop_gt_rate and 'by_gop' not in anchor:
            raise ValueError('D5 GOP GT anchor missing by_gop scores')
    if len(boxes)!=profile.frames:raise ValueError('Teacher POC count mismatch')
    if split!='train' and not deterministic and fixed is None:raise ValueError('Validation policy must be deterministic')
    progress=ProgressiveBudget(profile.frames,rate*1000*profile.frames/30,reward_config,anchor) if reward_config.progressive else None
    before=model_hash(model) if model is not None else None
    fb_enabled=uses_feedback(state_version) and (model is not None or grid==action_grid_size(state_version))
    state_ver_env=state_version if (model is not None or grid==action_grid_size(state_version)) else LEGACY_STATE
    pergop=is_pergop(state_version)
    filter_enabled=is_d8(state_version) and d8_uses_filter(state_version) and model is not None
    state=StateBuilder(source,boxes,profile.frames,rate,price,state_ver_env,reward_config,importance_model=importance_model)
    try:proc=NativeProcess(encoder,source,folder,profile,rate,feedback=fb_enabled,action_grid=grid,**({'enable_filter':True} if filter_enabled else {}),**({'wide_delta':True} if wide_qg64 else {}))
    except BaseException:state.close();raise
    batch={k:[] for k in ('x','g','actions','log_prob','value','reward','done','aux_target','aux_weight')};records=[];by_poc={};occupancies=[];timing={'state':0.,'decision':0.,'encode_handshake':0.,'decoded_detector':0.}
    n_gops=profile.frames//profile.gop;gop_scores=[[] for _ in range(n_gops)];gop_ap_pairs=[[] for _ in range(n_gops)];by_gop={}
    gop_state=None
    try:
        for k in range(profile.frames):
            obs=proc.observation();started=time.perf_counter();x,g=state.build(obs);poc=obs['poc'];occupancies.append(x[0].ravel().copy());timing['state']+=time.perf_counter()-started;started=time.perf_counter()
            part_modes=None;filter_action=None
            if pergop:
                if k%profile.gop==0:
                    if fixed is not None:
                        raise ValueError('Per-GOP state_version does not support per-frame fixed delta lambda')
                    elif model is None:
                        gop_actions=np.zeros(7,np.int64);lp=value=val_res=val_off=ent=0.0
                    else:
                        gop_out=model.act(x,g,deterministic)
                        gop_actions=gop_out['actions']
                        lp=float(gop_out['log_prob']);value=float(gop_out['value'])
                        val_res=float(gop_out['value_residual']);val_off=float(gop_out['value_budget_offset'])
                        ent=float(gop_out['entropy_mean'])
                    gop_state={
                        'x':x.copy(),'g':g.copy(),'actions':gop_actions.copy(),'log_prob':lp,'value':value,
                        'value_residual':val_res,'value_budget_offset':val_off,'entropy_mean':ent,
                        'reward':0.0,'aux_num':np.zeros((QG_NY,QG_NX),np.float32),
                        'aux_den':np.zeros((QG_NY,QG_NX),np.float32),
                    }
                actions=gop_state['actions'];lp=gop_state['log_prob'];value=gop_state['value']
                if model is None:
                    delta=np.zeros(n_cells,np.int64)
                else:
                    delta,part_modes,filter_action=d8_frame_controls(actions,x[0],obs['temporal_layer'],obs['reference'],state_version=state_version)
                    if not d8_uses_partition(state_version):part_modes=None
                    if not d8_uses_filter(state_version):filter_action=None
            elif fixed is not None:
                requested=np.asarray(fixed(obs))
                if requested.size!=n_cells or requested.dtype.kind not in 'iu' or (requested<min_d).any() or (requested>max_d).any():
                    raise ValueError(f'Fixed control requires {n_cells} legal integer residuals in [{min_d},{max_d}]')
                delta=requested.astype(np.int64).reshape(n_cells);actions=delta-min_d;lp=value=0.
            elif model is None:
                delta=np.zeros(n_cells,np.int64);actions=(np.zeros(5,np.int64) if is_d7(state_version) else (np.zeros(3,np.int64) if is_d5(state_version) else np.full(n_cells,2,np.int64)));lp=value=0.
            else:
                out=model.act(x,g,deterministic)
                actions=out['actions']
                delta=out['deltas'] if is_d5(state_version) else (actions-2)
                part_modes=out.get('part_modes')
                lp=float(out['log_prob']);value=float(out['value'])
            timing['decision']+=time.perf_counter()-started;started=time.perf_counter()
            step_kw={}
            if part_modes is not None:step_kw['part_modes']=part_modes
            if filter_action is not None:step_kw['filter_action']=filter_action
            outcome,recon=proc.step(delta,**step_kw)
            timing['encode_handshake']+=time.perf_counter()-started
            started=time.perf_counter();yuv8=np.minimum(255,(recon.astype(np.uint32)+2)>>2).astype(np.uint8);pred=detector(yuv8);timing['decoded_detector']+=time.perf_counter()-started;metrics=task(boxes[poc],pred)
            aux_t=metrics['aux_target'];aux_w=metrics['aux_weight']
            if is_d5(state_version):
                aux_t=np.zeros((QG_NY,QG_NX),np.float32);aux_w=np.zeros((QG_NY,QG_NX),np.float32)
            if poc in ap_frames:
                from .data import validation_ap_prediction
                ap_started=time.perf_counter()
                ap_boxes=validation_ap_prediction(detector,yuv8)
                ap_predictions.append({'image_id':ap_frames[poc]['image_id'],'boxes':ap_boxes})
                timing['validation_ap_detector']=timing.get('validation_ap_detector',0.)+time.perf_counter()-ap_started
                if reward_config.gop_gt_rate or is_d5(state_version):
                    miou_f1,gt_at,gt_aw=gt_multi_iou_f1(ap_frames[poc]['boxes'],pred)
                    gop_scores[k//profile.gop].append(miou_f1)
                    gop_ap_pairs[k//profile.gop].append((ap_frames[poc]['boxes'],ap_boxes))
                    if is_d5(state_version):aux_t,aux_w=gt_at,gt_aw
            baseline=anchor['by_poc'][str(poc)] if anchor is not None else {'score':metrics['score'],'matched_iou_f1_v1':metrics['matched_iou_f1_v1'],'bits':outcome['bits']}
            gop_weight=None
            if reward_config.gop_gt_rate:
                score=anchor_score=0.0;gop_weight=0.0
                if (k+1)%profile.gop==0:
                    gidx=k//profile.gop
                    if reward_config.gop_gt_dual_ap:
                        cur_g=gt_gop_dual_ap(gop_ap_pairs[gidx],D8_V4_AP95_WEIGHT,D8_V4_AP50_WEIGHT) if gop_ap_pairs[gidx] else 1.0
                    elif reward_config.gop_gt_ap:
                        cur_g=gt_gop_ap50_95(gop_ap_pairs[gidx]) if gop_ap_pairs[gidx] else 1.0
                    else:
                        cur_g=float(np.mean(gop_scores[gidx])) if gop_scores[gidx] else 1.0
                    by_gop[str(gidx)]=cur_g
                    score=cur_g
                    anchor_score=float(anchor['by_gop'][str(gidx)]) if anchor is not None else cur_g
                    gop_weight=1.0/n_gops
            elif reward_config.gt_ap:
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
              anchor_total_bits=(anchor['bits'] if anchor is not None else outcome['bits_total']) if k==profile.frames-1 else None,progress=context,gop_weight=gop_weight)
            ref=state.raw[poc,:W*H].astype(np.float64)*4;mse=float(np.mean((recon[:W*H].astype(np.float64)-ref)**2))
            record={k:metrics[k] for k in ('score','matched_iou_f1_v1','legacy_f1','tp','fp','fn')}
            record.update(k=k,poc=poc,temporal_layer=int(obs['temporal_layer']),bits=outcome['bits'],bits_total=outcome['bits_total'],reward=rew,
              source_boxes=np.asarray(boxes[poc]).tolist(),decoded_boxes=np.asarray(pred).tolist(),requested_delta=delta.tolist(),actions=actions.tolist(),
              state_sha256=hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest(),mse_y_10bit=mse,reconstruction_sha256=hashlib.sha256(recon.tobytes()).hexdigest())
            if model is not None:
                rec_extra=dict(log_probability=lp,value=value,entropy_mean=gop_state['entropy_mean'] if pergop else float(out['entropy_mean']))
                if is_d5(state_version):
                    rec_extra['factor_actions']=actions.tolist() if pergop else out['factor_actions'].tolist()
                    if part_modes is not None:rec_extra['requested_part_modes']=part_modes.tolist()
                    if filter_action is not None:rec_extra['requested_filter_action']=filter_action
                else:
                    rec_extra['logits']=out['logits'].tolist()
                record.update(**rec_extra)
                if uses_budget_offset(state_version) and (not pergop or k%profile.gop==0):
                    expected_offset=reward_scale*price*rew['previous_excess_bits']/state.budget
                    value_offset=gop_state['value_budget_offset'] if pergop else float(out['value_budget_offset'])
                    value_residual=gop_state['value_residual'] if pergop else float(out['value_residual'])
                    if not np.isclose(value_offset,expected_offset,rtol=2e-6,atol=2e-5):
                        raise ValueError('Analytic budget value offset differs from causal reward budget context')
                    record.update(value_residual=value_residual,value_budget_offset=value_offset,
                                  value_budget_identity_error=abs(value_offset-expected_offset))
            if fb_enabled:record['native_feedback']={'poc':poc,'winning_qp':outcome['winning_qp'],'pre_action_ctu_qp':obs['qp']}
            records.append(record);by_poc[str(poc)]={'score':metrics['score'],'matched_iou_f1_v1':metrics['matched_iou_f1_v1'],'bits':outcome['bits']}
            if pergop:
                gop_state['reward']+=float(rew['train'])
                gop_state['aux_num']+=aux_w*aux_t
                gop_state['aux_den']+=aux_w
                if (k+1)%profile.gop==0:
                    den=gop_state['aux_den']
                    g_aux_t=np.clip(np.where(den>1e-8,gop_state['aux_num']/np.maximum(den,1e-8),0.0),0.0,1.0).astype(np.float32)
                    g_aux_w=den.astype(np.float32)
                    for key,val in [('x',gop_state['x']),('g',gop_state['g']),('actions',gop_state['actions']),
                                    ('log_prob',gop_state['log_prob']),('value',gop_state['value']),
                                    ('reward',gop_state['reward']),('done',k==profile.frames-1),
                                    ('aux_target',g_aux_t),('aux_weight',g_aux_w)]:
                        batch[key].append(val)
            else:
                for key,val in [('x',x),('g',g),('actions',actions),('log_prob',lp),('value',value),('reward',rew['train']),('done',k==profile.frames-1),('aux_target',aux_t),('aux_weight',aux_w)]:batch[key].append(val)
            state.advance(obs,delta,outcome)
            if (k+1)%16==0:print('PICTURE_PROGRESS',split,k+1,'/',profile.frames,'poc',poc,'bits',outcome['bits_total'],flush=True)
        result=proc.finish();result['decoder_native_parity']=verify_decode(folder,decoder,profile.frames)
        result['action_audit']=audit_trace(folder);result.update(summary(records))
        result['timing_ms_per_frame']={k:v*1000/profile.frames for k,v in timing.items()};result['timing_note']='Decision includes Actor for PPO or map construction for controls; encode_handshake includes native computation and IPC, excludes source preprocessing and independent decode'
        req_deltas=np.concatenate([np.asarray(r['requested_delta']) for r in records]);result['requested_action_distribution']={str(d):float(np.mean(req_deltas==d)) for d in delta_bins}
        actions_mat=np.asarray([r['requested_delta'] for r in records]);occ=np.asarray(occupancies)
        if occ.shape[1]!=actions_mat.shape[1]:
            from .importance import ctu128_to_qg64
            if occ.shape[1]==12 and actions_mat.shape[1]==QG_N:
                occ=np.stack([ctu128_to_qg64(o).ravel() for o in occ])
            elif occ.shape[1]==QG_N and actions_mat.shape[1]==12:
                occ=np.stack([np.array([[o.reshape(QG_NY,QG_NX)[y*2:min(QG_NY,(y+1)*2),x*2:min(QG_NX,(x+1)*2)].max() for x in range(4)] for y in range(3)]).ravel() for o in occ])
        occ_thresh=0.3 if is_d5(state_ver_env) else 0.0
        result['spatial_action_diagnostics']={'fraction_frames_nonuniform':float(np.mean(np.ptp(actions_mat,axis=1)>0)),
          'mean_delta_object_ctus':float(actions_mat[occ>occ_thresh].mean()) if (occ>occ_thresh).any() else None,
          'mean_delta_background_ctus':float(actions_mat[occ<=occ_thresh].mean()) if (occ<=occ_thresh).any() else None,
          'per_ctu_distribution':[{str(d):float(np.mean(actions_mat[:,i]==d)) for d in delta_bins} for i in range(n_cells)]}
        result['mean_action_entropy']=float(np.mean([r['entropy_mean'] for r in records])) if model is not None else None
        if uses_budget_offset(state_version) and model is not None:
            result['value_budget_identity_error']=max(r['value_budget_identity_error'] for r in records if 'value_budget_identity_error' in r)
        psnr_y=10*np.log10(1023**2/max(np.mean([r['mse_y_10bit'] for r in records]),1e-30))
        result.update(identity=identity,state_version=state_version,action_grid=grid,split=split,rate=rate,budget=state.budget,by_poc=by_poc,coding_order=[r['poc'] for r in records],model_sha256=before,deterministic=deterministic,
          anchor_bits=anchor['bits'] if anchor is not None else result['bits'],anchor_quality=anchor['task_retention_f1_v2'] if anchor is not None else result['task_retention_f1_v2'],
          psnr_y_10bit=psnr_y,
          anchor_psnr_y_10bit=anchor.get('psnr_y_10bit') if anchor is not None else psnr_y,
          anchor_native_encode_ms_total=anchor.get('native_encode_ms_total') if anchor is not None else result.get('native_encode_ms_total'))
        if is_d8(state_version) and model is not None:
            gop_fa=np.asarray([r['factor_actions'] for r in records[::profile.gop]],np.int64)
            pm_all=np.concatenate([np.asarray(r.get('requested_part_modes',np.zeros(QG_N,np.int64)),np.int64) for r in records])
            roi_lo_bins,bg_lo_bins,bg_hi_bins,proi_bins,pbg_bins,_=d8_action_bins(state_version)
            f_lo_bins,f_hi_bins=d8_filter_bins_pair(state_version)
            f_hi_vals=np.asarray(f_hi_bins,np.int64)[gop_fa[:,6]]
            if is_d8_v4(state_version):
                f_lo_vals=f_hi_vals
                filt_names=D8_V4_FILT_NAMES
                gamma_vals=np.asarray(proi_bins,np.float32)[gop_fa[:,3]]
                result['partition_action_diagnostics']={
                    'fraction_p_bg_on':0.0,
                    'fraction_p_roi_on':0.0,
                    'joint_mode_fractions':{'(0,0)':1.0},
                    'cell_mode_histogram':{'0':1.0},
                }
                result['filter_action_diagnostics']={
                    'filt_lo_fractions':{filt_names[b]:float(np.mean(f_lo_vals==b)) for b in D8_FILT_BINS},
                    'filt_hi_fractions':{filt_names[b]:float(np.mean(f_hi_vals==b)) for b in D8_FILT_BINS},
                    'joint_filter_fractions':{f'({filt_names[lo]},{filt_names[hi]})':float(np.mean((f_lo_vals==lo)&(f_hi_vals==hi))) for lo in D8_FILT_BINS for hi in D8_FILT_BINS},
                    'gamma_fractions':{f'{float(gv):.2f}':float(np.mean(np.isclose(gamma_vals,gv))) for gv in proi_bins},
                    'mean_qp_bins':{
                        'roi_lo':float(np.mean(np.asarray(roi_lo_bins,np.float32)[gop_fa[:,0]])),
                        'bg_lo':float(np.mean(np.asarray(bg_lo_bins,np.float32)[gop_fa[:,1]])),
                        'bg_hi':float(np.mean(np.asarray(bg_hi_bins,np.float32)[gop_fa[:,2]])),
                        'gamma':float(np.mean(gamma_vals)),
                    },
                }
            else:
                p_roi_vals=np.asarray(proi_bins,np.int64)[gop_fa[:,3]]
                p_bg_vals=np.asarray(pbg_bins,np.int64)[gop_fa[:,4]]
                f_lo_vals=f_hi_vals if is_d8_wm_v3(state_version) else np.asarray(f_lo_bins,np.int64)[gop_fa[:,5]]
                mode_keys=(-1,0,1,2) if 1 in pbg_bins else (-1,0,2)
                result['partition_action_diagnostics']={
                    'fraction_p_bg_on':float(np.mean(p_bg_vals>0)),
                    'fraction_p_roi_on':float(np.mean(p_roi_vals>0)),
                    'joint_mode_fractions':{f'({b},{r})':float(np.mean((p_bg_vals==b)&(p_roi_vals==r))) for b in pbg_bins for r in proi_bins},
                    'cell_mode_histogram':{str(m):float(np.mean(pm_all==m)) for m in mode_keys},
                }
                result['filter_action_diagnostics']={
                    'filt_lo_fractions':{D8_FILT_NAMES[b]:float(np.mean(f_lo_vals==b)) for b in D8_FILT_BINS},
                    'filt_hi_fractions':{D8_FILT_NAMES[b]:float(np.mean(f_hi_vals==b)) for b in D8_FILT_BINS},
                    'joint_filter_fractions':{f'({D8_FILT_NAMES[lo]},{D8_FILT_NAMES[hi]})':float(np.mean((f_lo_vals==lo)&(f_hi_vals==hi))) for lo in D8_FILT_BINS for hi in D8_FILT_BINS},
                    'mean_qp_bins':{
                        'roi_lo':float(np.mean(np.asarray(roi_lo_bins,np.float32)[gop_fa[:,0]])),
                        'bg_lo':float(np.mean(np.asarray(bg_lo_bins,np.float32)[gop_fa[:,1]])),
                        'bg_hi':float(np.mean(np.asarray(bg_hi_bins,np.float32)[gop_fa[:,2]])),
                    },
                }
        elif is_d7(state_version) and model is not None:
            fa=np.asarray([r['factor_actions'] for r in records],np.int64)
            pm_all=np.concatenate([np.asarray(r.get('requested_part_modes',np.zeros(QG_N,np.int64)),np.int64) for r in records])
            pbg_vals=np.asarray(D7_PBG_BINS,np.int64)[fa[:,3]]
            proi_vals=np.asarray(D7_PROI_BINS,np.int64)[fa[:,4]]
            result['partition_action_diagnostics']={
                'fraction_p_bg_on':float(np.mean(pbg_vals>0)),
                'fraction_p_roi_on':float(np.mean(proi_vals>0)),
                'joint_mode_fractions':{f'({b},{r})':float(np.mean((pbg_vals==b)&(proi_vals==r))) for b in D7_PBG_BINS for r in D7_PROI_BINS},
                'cell_mode_histogram':{str(m):float(np.mean(pm_all==m)) for m in (-1,0,2)},
            }
        if by_gop:
            result['by_gop']=by_gop
            if reward_config.gop_gt_dual_ap:
                result['gop_gt_dual_ap']=float(np.mean([by_gop[str(g)] for g in range(n_gops)]))
                result['gop_gt_ap50_95']=float(np.mean([gt_gop_ap50_95(gop_ap_pairs[g]) if gop_ap_pairs[g] else 1.0 for g in range(n_gops)]))
                result['gop_gt_miou_f1']=float(np.mean([float(np.mean(gs)) if gs else 1.0 for gs in gop_scores]))
            elif reward_config.gop_gt_ap:
                result['gop_gt_ap50_95']=float(np.mean([by_gop[str(g)] for g in range(n_gops)]))
                result['gop_gt_miou_f1']=float(np.mean([float(np.mean(gs)) if gs else 1.0 for gs in gop_scores]))
            else:
                result['gop_gt_miou_f1']=float(np.mean([by_gop[str(g)] for g in range(n_gops)]))
        if gt is not None:
            from .metrics import coco_ap
            ap_predictions.sort(key=lambda f:f['image_id'])
            gt_frames=gt['frames']
            ap={'protocol':gt['protocol'],'gt_sha256':gt['gt_sha256'],
                'ground_truth':gt_frames,'predictions':ap_predictions,'metrics':ap_metrics if ap_metrics is not None else coco_ap(gt_frames,ap_predictions)}
            if anchor is not None:
                baseline_ap=anchor.get(ap_key)
                if baseline_ap is None or any(baseline_ap[k]!=ap[k] for k in ('gt_sha256','ground_truth')):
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
        if not np.isclose(float(np.sum(batch['reward'])),reward_scale*expected,rtol=0,atol=1e-6):raise ValueError('Per-GOP batch reward sum does not equal clip objective')
        result['raw_return']=raw;result['reward_identity_error']=abs(raw-expected)
        if uses_disjoint_critic(state_version) and progress is not None:
            phase={}
            for rec in records:
                key=str(rec['temporal_layer']);z=rec['reward'];v=phase.setdefault(key,{'frames':0,'penalty_steps':0,'refund_steps':0,'bit_component_sum':0.,'excess_bits_max':0.})
                v['frames']+=1;v['penalty_steps']+=int(z['bit_component']<0);v['refund_steps']+=int(z['bit_component']>0)
                v['bit_component_sum']+=z['bit_component'];v['excess_bits_max']=max(v['excess_bits_max'],z['excess_bits'])
            result['reward_by_temporal_layer']=phase
        terminal_only=not reward_config.progressive and reward_config.version!='paired-linear-v1'
        result['terminal_rate_penalty_count']=sum(r['reward']['bit_component']!=0 for r in records) if terminal_only else None
        if terminal_only and any(r['reward']['bit_component']!=0 for r in records[:-1]):raise ValueError('V2 bitrate penalty must occur only at the final coding step')
        if model is not None and model_hash(model)!=before:raise ValueError('Collection/validation changed model weights')
        folder=Path(folder);atomic_json(folder/'frames.json',records);atomic_json(folder/'result.json',result)
        packed={k:np.asarray(v) for k,v in batch.items()};np.savez_compressed(folder/'rollout.npz',**packed)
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

from dataclasses import asdict
from pathlib import Path
import os,subprocess
import numpy as np
import torch
from .config import (Profile,FB,W,H,QG_SIZE,QG_N,atomic_json,digest,LEGACY_STATE,FEEDBACK_STATE,
                     RewardConfig,D1_STATE,D2_STATE,D3_STATE,D5_STATE,D8_STATE,COMBINED_REWARD,ONLINE_REWARD,
                     D5_REWARD,D51B_REWARD,D5_RATE_SAVE_COEF,D8_RATE_SAVE_COEF)
from .episode import run_episode
from .model import ActorCritic,model_hash
from .ppo import PPO,residual_mechanics_ok
from .controls import roi_action

class FixtureDetector:
    """Only tests mechanics. Never accepted as a real detector by the training gate."""
    def __call__(self,yuv):
        y=np.asarray(yuv)[:W*H].reshape(H,W);yy,xx=np.where(y>160)
        if len(xx)<36:return np.empty((0,5),np.float64)
        return np.array([[xx.min(),yy.min(),xx.max()+1,yy.max()+1,.9]],np.float64)

def fixture(path,frames=32):
    rng=np.random.default_rng(81);yy,xx=np.indices((H,W));det=FixtureDetector();boxes=[]
    with Path(path).open('wb') as f:
        for k in range(frames):
            y=np.clip(80+((xx//12+yy//12)%2)*45+rng.integers(-4,5,size=(H,W)),16,235).astype(np.uint8)
            left=20+(k*4)%300;y[100:170,left:left+70]=180
            raw=np.concatenate([y.ravel(),np.full(FB-W*H,128,np.uint8)]);f.write(raw.tobytes());boxes.append(det(raw).tolist())
    return boxes

def run_smoke(toolchain,output):
    torch.set_num_threads(1)
    root=Path(output);root.mkdir(parents=True,exist_ok=False);source=root/'fixture.yuv';boxes=fixture(source);detector=FixtureDetector();profile=Profile(frames=32)
    identity={'name':'SYNTHETIC_BRIGHTNESS_FIXTURE_NOT_YOLO'};results={}
    def case(name,fixed=None,model=None,anchor=None,state_version=LEGACY_STATE,reward_config=RewardConfig()):
        r,b=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=identity,
          profile=profile,rate=120,folder=root/name,model=model,fixed=fixed,anchor=anchor,deterministic=True,split='train',state_version=state_version,reward_config=reward_config)
        results[name]=r;return r,b
    anchor,_=case('noop')
    env=os.environ.copy()
    if os.name=='nt' and Path('C:/msys64/ucrt64/bin').is_dir():env['PATH']='C:/msys64/ucrt64/bin;'+env.get('PATH','')
    env={k:v for k,v in env.items() if not k.startswith(('VVCRL_','VVENC_QPA_PROBE_'))}
    vanilla=root/'vanilla.266'
    with (root/'vanilla.log').open('wb') as f:subprocess.run(profile.command(toolchain['vanilla'],source,vanilla,120),stdout=f,stderr=subprocess.STDOUT,env=env,check=True,timeout=300)
    if digest(vanilla)!=anchor['bitstream_sha256']:raise ValueError('Online no-op differs from vanilla bitstream')
    for d in (-2,-1,1,2):
        r,_=case('fixed_'+str(d),fixed=lambda obs,d=d:np.full(12,d),anchor=anchor)
        hist=r['action_audit']['effective_delta_histogram']
        if r['bitstream_sha256']==anchor['bitstream_sha256'] or not hist.get(str(d)):raise ValueError('Native dummy action had no QP/bitstream effect: '+str(d))
    spatial=np.array([-2,0,0,2]*3)
    r,_=case('spatial',fixed=lambda obs:spatial,anchor=anchor)
    if not all(r['action_audit']['effective_delta_histogram'].get(str(d)) for d in (-2,0,2)):raise ValueError('Spatial mapping failed')
    probe=ActorCritic().eval()
    # A deliberately forced, untrained probe tests wiring, never learned quality.
    with torch.no_grad():probe.actor.weight.zero_();probe.actor.bias.zero_();probe.actor.bias[[3,8]]=10
    r,_=case('actor_forced_plus1',model=probe,anchor=anchor)
    if r['bitstream_sha256']!=results['fixed_1']['bitstream_sha256']:raise ValueError('Actor categories do not reproduce the fixed +1 native action')
    # The same 12-CTU encoder API must also reproduce a coherent two-region map.
    roi,_=case('roi_control',fixed=lambda obs:roi_action(boxes[obs['poc']],True),anchor=anchor)
    with torch.no_grad():probe.actor.bias.zero_();probe.actor.bias[[0,8]]=10
    r,_=case('actor_forced_roi',model=probe,anchor=anchor)
    if r['bitstream_sha256']!=roi['bitstream_sha256']:raise ValueError('Semantic factors do not reproduce ROI -2 / background +1')
    # C1 is observation only: the same forced action must produce the same stream.
    feedback_model=ActorCritic(FEEDBACK_STATE).eval()
    with torch.no_grad():feedback_model.actor.weight.zero_();feedback_model.actor.bias.zero_();feedback_model.actor.bias[[3,8]]=10
    r,b=case('feedback_forced_plus1',model=feedback_model,anchor=anchor,state_version=FEEDBACK_STATE)
    if r['bitstream_sha256']!=results['fixed_1']['bitstream_sha256'] or b['x'].shape[1]!=11 or not np.any(b['x'][1:,8]):raise ValueError('C1 observation/bitstream parity failed')
    if np.any(b['x'][0,8:]) or np.any(b['g'][0,15:]):raise ValueError('C1 feedback leaked into initial state')
    progressive,_=case('progressive_fixed_plus1',fixed=lambda obs:np.ones(12,int),anchor=anchor,reward_config=RewardConfig('task-budget-v3-progressive'))
    if progressive['bitstream_sha256']!=results['fixed_1']['bitstream_sha256'] or abs(progressive['raw_return']-results['fixed_1']['raw_return'])>1e-10:raise ValueError('C2 reward/bitstream identity failed')
    for name,version in (('soft_iou_fixed_plus1','task-budget-v2-soft-iou'),('combined_fixed_plus1','task-budget-v3-progressive-soft-iou')):
        soft,_=case(name,fixed=lambda obs:np.ones(12,int),anchor=anchor,reward_config=RewardConfig(version))
        if soft['bitstream_sha256']!=results['fixed_1']['bitstream_sha256'] or soft['task_retention_f1_v2']!=results['fixed_1']['task_retention_f1_v2'] or soft['reward_identity_error']>1e-10:raise ValueError('C3 soft utility changed native stream or legacy F1')
    # One synthetic real-codec mechanical PPO update with all three changes.
    # This is not useful learning or a real-data training gate.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(721);mechanical=ActorCritic(FEEDBACK_STATE)
        result,batch=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=identity,
          profile=profile,rate=120,folder=root/'combined_ppo_mechanics',model=mechanical,anchor=anchor,split='train',state_version=FEEDBACK_STATE,reward_config=RewardConfig('task-budget-v3-progressive-soft-iou'))
        before=model_hash(mechanical);optimizer=PPO(mechanical);stats=optimizer.update(batch)
        if model_hash(mechanical)==before or stats['actor_head_change']<=0 or stats['critic_head_change']<=0 or stats['policy_head_gradient_norm']<=0:raise ValueError('Combined native PPO mechanics failed')
        results['combined_ppo_mechanics']=result
        atomic_json(root/'COMBINED_PPO_MECHANICS.json',{'training_ready':False,'synthetic_only':True,'stats':stats})
        print('COMBINED_PPO_MECHANICS',stats,flush=True)
    for version in (D1_STATE,D2_STATE,D3_STATE):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(721);m=ActorCritic(version)
            cfg=RewardConfig(ONLINE_REWARD if version==D3_STATE else COMBINED_REWARD)
            result,batch=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=identity,
                profile=profile,rate=120,folder=root/version,model=m,anchor=anchor,split='train',state_version=version,reward_config=cfg)
            before=model_hash(m);stats=PPO(m).update(batch)
            if model_hash(m)==before or stats['actor_head_change']<=0 or stats['critic_head_change']<=0:raise ValueError('D-series native PPO mechanics failed: '+version)
            results[version]=result
            atomic_json(root/version/'MECHANICS_ONLY.json',{'training_ready':False,'synthetic_only':True,'stats':stats})
    # Verify QG64 (5x8) wider [-4, +6] native action path + D5 detector-free 3-factor PPO update
    qg_spatial=np.tile(np.array([-4,-2,0,2,4,6,0,-2],dtype=np.int64),5)
    qg_res,_=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=identity,
        profile=profile,rate=120,folder=root/'qg64_spatial',fixed=lambda obs:qg_spatial,anchor=anchor,deterministic=True,split='train',action_grid=QG_SIZE)
    if qg_res['bitstream_sha256']==anchor['bitstream_sha256'] or qg_res['action_audit'].get('action_grid')!=QG_SIZE:
        raise ValueError('QG64 native action path failed')
    if not any(qg_res['action_audit']['effective_delta_histogram'].get(str(d)) for d in (-4,4,6)):
        raise ValueError('QG64 wider delta bins [-4, +6] had no native QP effect')
    results['qg64_spatial']=qg_res
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(721);m5=ActorCritic(D5_STATE)
        from .config import D5_REWARD_PROTOCOL,canonical
        import hashlib
        syn_gt_frames=[{'image_id':k+1,'video_id':'fixture','poc':k,'boxes':[b[:4] for b in boxes[k]]} for k in range(0,profile.frames,6)]
        syn_gt={'protocol':D5_REWARD_PROTOCOL,'frames':syn_gt_frames,'gt_sha256':hashlib.sha256(canonical(syn_gt_frames).encode()).hexdigest()}
        cfg5=RewardConfig(D5_REWARD,rate_save_coef=D5_RATE_SAVE_COEF)
        anc5,_=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=identity,
            profile=profile,rate=120,folder=root/'d5_anchor',deterministic=True,split='train',state_version=D5_STATE,reward_config=cfg5,training_gt=syn_gt)
        res5,batch5=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=source,boxes=boxes,detector=detector,detector_identity=identity,
            profile=profile,rate=120,folder=root/'d5_ppo_mechanics',model=m5,anchor=anc5,split='train',state_version=D5_STATE,reward_config=cfg5,training_gt=syn_gt)
        before5=model_hash(m5);stats5=PPO(m5).update(batch5)
        if model_hash(m5)==before5 or stats5['actor_head_change']<=0 or stats5['critic_head_change']<=0 or res5['reward_identity_error']>1e-10:
            raise ValueError('D5 native QG64 PPO mechanics failed')
        results[D5_STATE]=res5
        atomic_json(root/D5_STATE/'MECHANICS_ONLY.json',{'training_ready':False,'synthetic_only':True,'stats':stats5})
    # Verify D8 Per-GOP 3-Action (QP + Partition + In-Loop Filter) native path & PPO update
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(721);m8=ActorCritic(D8_STATE);prof64=Profile(frames=64)
        src64=root/'fixture64.yuv';boxes64=fixture(src64,frames=64)
        from .config import D51B_REWARD_PROTOCOL
        syn64_frames=[{'image_id':k+1,'video_id':'fixture','poc':k,'boxes':[b[:4] for b in boxes64[k]]} for k in range(0,prof64.frames,6)]
        syn64={'protocol':D51B_REWARD_PROTOCOL,'frames':syn64_frames,'gt_sha256':hashlib.sha256(canonical(syn64_frames).encode()).hexdigest()}
        cfg8=RewardConfig(D51B_REWARD,rate_save_coef=D8_RATE_SAVE_COEF)
        anc8,_=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=src64,boxes=boxes64,detector=detector,detector_identity=identity,
            profile=prof64,rate=120,folder=root/'d8_anchor',deterministic=True,split='train',state_version=D8_STATE,reward_config=cfg8,training_gt=syn64)
        res8,batch8=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=src64,boxes=boxes64,detector=detector,detector_identity=identity,
            profile=prof64,rate=120,folder=root/'d8_ppo_mechanics',model=m8,anchor=anc8,split='train',state_version=D8_STATE,reward_config=cfg8,training_gt=syn64)
        if batch8['x'].shape[0]!=2 or res8['reward_identity_error']>1e-10 or res8['value_budget_identity_error']>2e-5:
            raise ValueError('D8 Per-GOP rollout/identity check failed')
        before8=model_hash(m8);stats8=PPO(m8).update(batch8)
        if model_hash(m8)==before8 or not residual_mechanics_ok(m8,stats8):
            raise ValueError('D8 native Per-GOP 3-Action PPO mechanics failed')
        results[D8_STATE]=res8
        atomic_json(root/D8_STATE/'MECHANICS_ONLY.json',{'training_ready':False,'synthetic_only':True,'stats':stats8})
    summary={'status':'PASS_NATIVE_MECHANICS_ONLY','synthetic_only':True,'training_ready':False,
      'checks':{'native_noop_parity':True,'all_five_integer_bins':True,'spatial_mapping':True,'actor_to_encoder':True,'au_bit_accounting':True,'independent_decode':True,'live_state_causality':True},
      'cases':{n:{k:r[k] for k in ('bits','actual_kbps','psnr_y_10bit','bitstream_sha256','decoder_native_parity','action_audit')} for n,r in results.items()}}
    atomic_json(root/'NATIVE_SMOKE.json',summary);return summary

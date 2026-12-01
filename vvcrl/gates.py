from dataclasses import asdict
from pathlib import Path
import json,platform
import numpy as np
import torch
from .config import SCHEMA,TASK,GT_TASK,PPOConfig,RewardConfig,atomic_json,canonical,digest,fingerprint,LEGACY_STATE,state_shape,UTILITY_SCHEMA,validate_experiment,D4_STATE,D5_STATE,BUDGET_STATES,CRITIC_CONTEXT_SIZE,BUDGET_VALUE_SCALE,resolve_ppo_config,resolve_reward_config,TRAINING_REWARD_PROTOCOL,uses_prior,critic_prior_size,REFERENCE_BASELINES
from .data import DETECTOR_ID

MANDATORY=('unit_contracts','rgb_protocol','native_noop_parity','all_five_integer_bins','spatial_mapping','actor_to_encoder',
 'au_bit_accounting','independent_decode','live_state_causality','two_gpu_collectors','real_train_rollout',
 'logprob_value_replay','actor_head_updated','critic_head_updated','reward_identity','validation_no_update','checkpoint_reload')

def environment():return {'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__}
def binding(root,toolchain,profile,workers=2,reward_config=None,ppo_config=None,train_schedule='mixed',state_version=LEGACY_STATE):
    ppo_config=resolve_ppo_config(state_version,ppo_config)
    reward_config=resolve_reward_config(state_version,reward_config)
    profile.validate()
    if reward_config.gt_ap and ppo_config.gae_lambda!=1.:raise ValueError('GT clip AP reward requires full-clip credit lambda=1')
    if state_version in BUDGET_STATES and ppo_config.reward_scale!=BUDGET_VALUE_SCALE:raise ValueError('Analytic value requires reward_scale=100')
    if train_schedule not in ('blocked','mixed'):raise ValueError('Unknown training schedule')
    result={'schema':SCHEMA,'task':TASK,'source_sha256':fingerprint(root),'profile':asdict(profile),'ppo':asdict(ppo_config),'train_schedule':train_schedule,'reward':asdict(reward_config),'detector':DETECTOR_ID,
      'binary_sha256':{k:digest(toolchain[k]) for k in ('encoder','vanilla','decoder')},'workers':workers,'environment':environment(),'state_version':state_version,'utility_schema':UTILITY_SCHEMA,'optimization_utility':reward_config.utility}
    if state_version in BUDGET_STATES:
        from .config import VALIDATION_SELECTION
        import importlib.metadata
        if importlib.metadata.version('pycocotools')!='2.0.11':raise ValueError('COCO AP engine must be pycocotools==2.0.11')
        result['validation_selection']=VALIDATION_SELECTION
        result['metric_environment']={k:importlib.metadata.version(k) for k in ('pycocotools','scipy')}
    if reward_config.gt_ap:
        result['task']=GT_TASK
        result['training_reward_protocol']=TRAINING_REWARD_PROTOCOL
    if state_version==D5_STATE:result['critic_observation']={'schema':'causal-paired-task-prefix/1','channels':CRITIC_CONTEXT_SIZE,'actor_receives_gt':False,'validation':'actor-only','targets':'scaled terminal GT AP gain and unpriced terminal overshoot','prefix':'strictly completed coding pictures; task head only'}
    result['decision_semantics']={'interval':ppo_config.decision_interval,'order':'coding pictures','rollout_schema':'coding-group-policy/1' if ppo_config.decision_interval>1 else 'picture-policy/1',
        'sampled_factors':'both at group start without future masks' if ppo_config.decision_interval>1 else 'present regions only',
        'mapping':'current picture source ROI','auxiliary':'per-picture targets and executed CTU map',
        'picture_minibatch':ppo_config.minibatch,'decision_minibatch':ppo_config.minibatch//ppo_config.decision_interval}
    result['baseline_estimator']={'mode':ppo_config.baseline_mode,'conditional_on_current_action':False,
        'prior_schema':'completed-paired-AP-and-incurred-cost/1' if uses_prior(ppo_config.baseline_mode) else None,
        'AP_refresh':'every 32 completed coding pictures','critic_optimizer':'persistent Adam; unchanged coefficients'}
    if ppo_config.baseline_mode in REFERENCE_BASELINES:
        result['baseline_estimator'].update(prior_schema='completed-prefix-and-fixed-QPA-cost/1',prior_channels=4,
            cost_target='100*(RL terminal overshoot - fixed QPA terminal overshoot)',
            task_prior='feature-only' if ppo_config.baseline_mode=='reference' else 'additive-prefix-ablation',
            cost_reconstruction='Vcost=100*QPA_cost+signed_learned_residual',
            reward_changed=False,actor_receives_reference=False)
    return result
def required_checks(bind):
    return (*MANDATORY,*(('validation_gt_ap',) if 'validation_selection' in bind else ()),
            *(('training_gt_ap',) if 'training_reward_protocol' in bind else ()),
            *(('causal_critic_context',) if 'critic_observation' in bind else ()),
            *(('grouped_decision_contract','picture_auxiliary_evidence') if bind.get('ppo',{}).get('decision_interval',1)>1 else ()),
            *(('causal_baseline_contract',) if uses_prior(bind.get('ppo',{}).get('baseline_mode')) else ()),
            *(('reference_baseline_contract',) if bind.get('ppo',{}).get('baseline_mode') in REFERENCE_BASELINES else ()))

def write_gate(folder,bind,checks,evidence):
    folder=Path(folder)
    if set(checks)!=set(required_checks(bind)):raise ValueError('Preflight checklist incomplete')
    all_ok=all(v is True for v in checks.values())
    report={'schema':SCHEMA,'status':'PASS_READY_FOR_MINI' if all_ok else 'FAIL_TRAINING_BLOCKED','binding':bind,'checks':checks,
      'evidence':{str(Path(p).relative_to(folder)):digest(p) for p in evidence},'training_performed':'one mechanical PPO update on train only; no mini training'}
    atomic_json(folder/'PREFLIGHT_GATE.json',report);return report
def require_gate(folder,expected):
    folder=Path(folder);p=folder/'PREFLIGHT_GATE.json'
    if not p.exists():raise RuntimeError('Training blocked: run the full real-data preflight first')
    r=json.loads(p.read_text())
    if r.get('status')!='PASS_READY_FOR_MINI' or set(r.get('checks',{}))!=set(required_checks(expected)) or not all(v is True for v in r['checks'].values()):raise RuntimeError('Training blocked: incomplete/failed preflight')
    if r['binding']!=expected:raise RuntimeError('Training blocked: source/profile/optimizer/toolchain/environment differs from preflight')
    for n,h in r['evidence'].items():
        p=(folder/n).resolve()
        if not p.is_relative_to(folder.resolve()) or not p.is_file() or digest(p)!=h:raise RuntimeError('Training blocked: preflight evidence missing/corrupt')
    if not r['evidence']:raise RuntimeError('Training blocked: empty preflight evidence')
    return r

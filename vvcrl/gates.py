from dataclasses import asdict
from pathlib import Path
import json,platform
import numpy as np
import torch
from .config import (SCHEMA,TASK,GT_TASK,D5_TASK,D51_TASK,D51B_TASK,PPOConfig,RewardConfig,atomic_json,canonical,digest,fingerprint,
                     LEGACY_STATE,state_shape,UTILITY_SCHEMA,validate_experiment,D4_STATE,D5_STATE,D51_STATE,
                     BUDGET_VALUE_SCALE,resolve_ppo_config,resolve_reward_config,TRAINING_REWARD_PROTOCOL,
                     D5_REWARD_PROTOCOL,D51_REWARD_PROTOCOL,D51B_REWARD_PROTOCOL,uses_budget_offset,uses_rd_selection,collector_mode)
from .data import DETECTOR_ID

MANDATORY=('unit_contracts','rgb_protocol','native_noop_parity','all_five_integer_bins','spatial_mapping','actor_to_encoder',
 'au_bit_accounting','independent_decode','live_state_causality','two_gpu_collectors','real_train_rollout',
 'logprob_value_replay','actor_head_updated','critic_head_updated','reward_identity','validation_no_update','checkpoint_reload')

def environment():return {'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__}
def binding(root,toolchain,profile,workers=2,reward_config=None,ppo_config=None,train_schedule='mixed',state_version=LEGACY_STATE,importance_sha256=None,clips_per_update=2,dataset_mode='mini'):
    ppo_config=resolve_ppo_config(state_version,ppo_config)
    reward_config=resolve_reward_config(state_version,reward_config)
    profile.validate()
    if reward_config.gt_ap and ppo_config.gae_lambda!=1.:raise ValueError('GT clip AP reward requires full-clip credit lambda=1')
    if uses_budget_offset(state_version) and ppo_config.reward_scale!=BUDGET_VALUE_SCALE:raise ValueError('Analytic budget value requires reward_scale=100')
    if train_schedule not in ('blocked','mixed'):raise ValueError('Unknown training schedule')
    if dataset_mode not in ('mini','full'):raise ValueError('Unknown dataset_mode')
    if type(clips_per_update) is not int or clips_per_update<2 or clips_per_update%2:raise ValueError('clips_per_update must be a positive even integer')
    result={'schema':SCHEMA,'task':TASK,'source_sha256':fingerprint(root),'profile':asdict(profile),'ppo':asdict(ppo_config),'train_schedule':train_schedule,'reward':asdict(reward_config),'detector':DETECTOR_ID,
      'binary_sha256':{k:digest(toolchain[k]) for k in ('encoder','vanilla','decoder')},'workers':workers,'environment':environment(),'state_version':state_version,'utility_schema':UTILITY_SCHEMA,'optimization_utility':reward_config.utility}
    if collector_mode(state_version)=='single-gpu-sequential':
        result['workers']=1
        result['collector_execution']={'mode':'single-gpu-sequential','physical_devices':['cuda:0'],
            'fresh_process_per_clip':True,'logical_collection_batch':2}
    if clips_per_update!=2:result['clips_per_update']=clips_per_update
    if dataset_mode!='mini':result['dataset_mode']=dataset_mode
    if importance_sha256 is not None:result['importance_sha256']=importance_sha256
    if uses_rd_selection(state_version):
        from .config import VALIDATION_SELECTION
        import importlib.metadata
        if importlib.metadata.version('pycocotools')!='2.0.11':raise ValueError('COCO AP engine must be pycocotools==2.0.11')
        result['validation_selection']=VALIDATION_SELECTION
        result['metric_environment']={k:importlib.metadata.version(k) for k in ('pycocotools','scipy')}
    if reward_config.gt_ap:
        result['task']=GT_TASK
        result['training_reward_protocol']=TRAINING_REWARD_PROTOCOL
    elif reward_config.relative_train_cap:
        result['task']=D51B_TASK
        result['training_reward_protocol']=D51B_REWARD_PROTOCOL
    elif reward_config.gop_gt_ap:
        result['task']=D51_TASK
        result['training_reward_protocol']=D51_REWARD_PROTOCOL
    elif reward_config.gop_gt_rate:
        result['task']=D5_TASK
        result['training_reward_protocol']=D5_REWARD_PROTOCOL
    return result
def required_checks(bind):
    mandatory=tuple('single_gpu_collectors' if k=='two_gpu_collectors' and bind.get('collector_execution',{}).get('mode')=='single-gpu-sequential' else k for k in MANDATORY)
    return (*mandatory,*(('validation_gt_ap',) if 'validation_selection' in bind else ()),
            *(('training_gt_ap',) if 'training_reward_protocol' in bind else ()))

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

from pathlib import Path
from dataclasses import replace
import argparse,json
from .config import Profile,RewardConfig,PPOConfig,STATE_SHAPES,LEGACY_STATE,D5_STATE,D5_REWARD,D5_RATE_SAVE_COEF,REWARD_VERSIONS,resolve_ppo_config,resolve_reward_config

def main():
    p=argparse.ArgumentParser(description='VVC QPA residual PPO; training is opt-in and full-preflight gated')
    p.add_argument('command',choices=['native-smoke','preflight','train-mini','diagnose','export','import','train-importance','headroom-probe'])
    p.add_argument('--output',required=True);p.add_argument('--toolchain');p.add_argument('--input',default='/kaggle/input');p.add_argument('--tools',default='/kaggle/working/vvc_rl_tools')
    p.add_argument('--frames',type=int,default=256);p.add_argument('--preflight');p.add_argument('--updates',type=int,default=10);p.add_argument('--val-every',type=int,default=5);p.add_argument('--hours',type=float,default=10)
    p.add_argument('--reward-version',choices=REWARD_VERSIONS,default=None,help='D4 defaults to GT clip AP50:95; D5 defaults to dense per-GOP GT multi-IoU + rate-saving')
    p.add_argument('--rate-tolerance',type=float,default=.02);p.add_argument('--rate-save-coef',type=float,default=None,help='Bitrate-saving weight for D5 task-budget-v6-gop-gt-rate (default 0.08)')
    p.add_argument('--seed',type=int,default=20261120)
    p.add_argument('--gamma',type=float,default=1.0)
    p.add_argument('--gae-lambda',type=float,default=None,help='D4 defaults to 1.0; D5 and historical states default to 0.95')
    p.add_argument('--state-version',choices=tuple(STATE_SHAPES),default=LEGACY_STATE)
    p.add_argument('--train-schedule',choices=['blocked','mixed'],default='mixed')
    p.add_argument('--clips-per-update',type=int,default=2,help='Number of train clips collected per PPO update (positive even integer; e.g. 2 or 4)')
    p.add_argument('--importance-checkpoint',default=None,help='Path to Stage-1 trained ImportanceNet checkpoint (importance.pt) for D5 / headroom-probe')
    p.add_argument('--importance-epochs',type=int,default=30);p.add_argument('--device',default='cuda:0')
    p.add_argument('--diagnostic-mode',choices=['auto','legacy','compact','rd'],default='auto')
    p.add_argument('--max-diagnostic-encodes',type=int,default=0,help='Explicit upper budget for RD controls/headroom-probe, including uncached QPA anchors')
    p.add_argument('--resume');p.add_argument('--package');p.add_argument('--start-mini-training',action='store_true');a=p.parse_args()
    if a.command=='export':
        from .artifacts import export_run
        export_run(a.output);return
    if a.command=='import':
        from .artifacts import import_run
        if not a.package:p.error('--package required')
        import_run(a.package,a.output);return
    if a.command=='train-importance':
        from .importance import train_importance_model
        train_importance_model(a.input,a.output,frames=a.frames,epochs=a.importance_epochs,seed=a.seed,device=a.device);return
    if not a.toolchain:p.error('--toolchain required')
    t=json.loads(Path(a.toolchain).read_text());root=Path(__file__).resolve().parents[1]
    if a.command=='native-smoke':
        from .native_smoke import run_smoke
        print(json.dumps(run_smoke(t,a.output),indent=2));return
    profile=Profile(frames=a.frames).validate()
    if a.command=='headroom-probe':
        from .headroom import run_headroom_probe
        run_headroom_probe(a.output,t,a.input,a.tools,profile=profile,importance_checkpoint=a.importance_checkpoint,max_encodes=a.max_diagnostic_encodes,device=a.device,rate_tolerance=a.rate_tolerance);return
    reward_default=resolve_reward_config(a.state_version)
    rv=a.reward_version or reward_default.version
    rsc=(D5_RATE_SAVE_COEF if rv==D5_REWARD else 0.0) if a.rate_save_coef is None else a.rate_save_coef
    reward_config=resolve_reward_config(a.state_version,RewardConfig(rv,a.rate_tolerance,rate_save_coef=rsc))
    defaults=resolve_ppo_config(a.state_version)
    ppo_config=replace(defaults,gamma=a.gamma,gae_lambda=defaults.gae_lambda if a.gae_lambda is None else a.gae_lambda).validate()
    if a.command=='preflight':
        from .preflight import full_preflight
        full_preflight(root,a.output,t,a.input,a.tools,profile,seed=a.seed,reward_config=reward_config,ppo_config=ppo_config,train_schedule=a.train_schedule,state_version=a.state_version,importance_checkpoint=a.importance_checkpoint,clips_per_update=a.clips_per_update);return
    if not a.preflight:p.error('--preflight required')
    if a.command=='diagnose':
        if not a.resume:p.error('--resume requires a trained checkpoint')
        from .diagnose import diagnose
        diagnose(root,a.output,a.preflight,t,a.input,a.tools,a.resume,profile,reward_config=reward_config,ppo_config=ppo_config,train_schedule=a.train_schedule,state_version=a.state_version,mode=a.diagnostic_mode,max_encodes=a.max_diagnostic_encodes,importance_checkpoint=a.importance_checkpoint,clips_per_update=a.clips_per_update);return
    if not 0<a.hours<=11.75:p.error('--hours must be in (0,11.75]')
    from .train import mini_train
    print(mini_train(root,a.output,a.preflight,t,a.input,a.tools,profile=profile,updates=a.updates,val_every=a.val_every,resume=a.resume,authorized=a.start_mini_training,hours=a.hours,seed=a.seed,reward_config=reward_config,ppo_config=ppo_config,train_schedule=a.train_schedule,state_version=a.state_version,importance_checkpoint=a.importance_checkpoint,clips_per_update=a.clips_per_update))

if __name__=='__main__':main()

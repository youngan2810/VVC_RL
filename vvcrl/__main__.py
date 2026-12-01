from pathlib import Path
from dataclasses import replace
import argparse,json
from .config import Profile,RewardConfig,PPOConfig,STATE_SHAPES,LEGACY_STATE,REWARD_VERSIONS,resolve_ppo_config,resolve_reward_config

def main():
    p=argparse.ArgumentParser(description='VVC QPA residual PPO; training is opt-in and full-preflight gated')
    p.add_argument('command',choices=['native-smoke','preflight','train-mini','diagnose','export','import'])
    p.add_argument('--output',required=True);p.add_argument('--toolchain');p.add_argument('--input',default='/kaggle/input');p.add_argument('--tools',default='/kaggle/working/vvc_rl_tools')
    p.add_argument('--frames',type=int,default=256);p.add_argument('--preflight');p.add_argument('--updates',type=int,default=10);p.add_argument('--val-every',type=int,default=5);p.add_argument('--hours',type=float,default=10)
    p.add_argument('--reward-version',choices=REWARD_VERSIONS,default=None,help='D4 defaults to GT clip AP50:95/budget; historical proxy rewards require their explicit version')
    p.add_argument('--rate-tolerance',type=float,default=.02);p.add_argument('--seed',type=int,default=20261120)
    p.add_argument('--gamma',type=float,default=1.0)
    p.add_argument('--clips-per-update',type=int,choices=(2,4),default=None,help='Complete fresh clips per frozen policy; D5 defaults to four, two GPU workers in waves')
    p.add_argument('--decision-interval',type=int,choices=(1,8),default=1,help='Hold two sampled ROI/background factors across coding pictures; one PPO transition per group')
    p.add_argument('--baseline-mode',choices=('frozen','causal','reference-cost','reference'),default='frozen',help='Baseline ablation: frozen, causal, reference-cost (QPA cost residual), reference (also learn prefix AP as a feature)')
    p.add_argument('--gae-lambda',type=float,default=None,help='D4 defaults to full-clip credit (1.0); historical states to 0.95. Explicit 0.95 remains a controlled comparison.')
    p.add_argument('--state-version',choices=tuple(STATE_SHAPES),default=LEGACY_STATE)
    p.add_argument('--train-schedule',choices=['blocked','mixed'],default='mixed')
    p.add_argument('--diagnostic-mode',choices=['auto','legacy','compact','rd'],default='auto')
    p.add_argument('--max-diagnostic-encodes',type=int,default=0,help='Explicit upper budget for D4 RD controls, including uncached QPA anchors; zero blocks live RD diagnostics')
    p.add_argument('--resume');p.add_argument('--package');p.add_argument('--start-mini-training',action='store_true');a=p.parse_args()
    if a.command=='export':
        from .artifacts import export_run
        export_run(a.output);return
    if a.command=='import':
        from .artifacts import import_run
        if not a.package:p.error('--package required')
        import_run(a.package,a.output);return
    if not a.toolchain:p.error('--toolchain required')
    t=json.loads(Path(a.toolchain).read_text());root=Path(__file__).resolve().parents[1]
    if a.command=='native-smoke':
        from .native_smoke import run_smoke
        print(json.dumps(run_smoke(t,a.output),indent=2));return
    profile=Profile(frames=a.frames).validate()
    reward_default=resolve_reward_config(a.state_version)
    reward_config=resolve_reward_config(a.state_version,RewardConfig(a.reward_version or reward_default.version,a.rate_tolerance))
    defaults=resolve_ppo_config(a.state_version)
    ppo_config=resolve_ppo_config(a.state_version,replace(defaults,gamma=a.gamma,gae_lambda=defaults.gae_lambda if a.gae_lambda is None else a.gae_lambda,clips_per_update=defaults.clips_per_update if a.clips_per_update is None else a.clips_per_update,decision_interval=a.decision_interval,baseline_mode=a.baseline_mode))
    if a.command=='preflight':
        from .preflight import full_preflight
        full_preflight(root,a.output,t,a.input,a.tools,profile,seed=a.seed,reward_config=reward_config,ppo_config=ppo_config,train_schedule=a.train_schedule,state_version=a.state_version);return
    if not a.preflight:p.error('--preflight required')
    if a.command=='diagnose':
        if not a.resume:p.error('--resume requires a trained checkpoint')
        from .diagnose import diagnose
        diagnose(root,a.output,a.preflight,t,a.input,a.tools,a.resume,profile,reward_config=reward_config,ppo_config=ppo_config,train_schedule=a.train_schedule,state_version=a.state_version,mode=a.diagnostic_mode,max_encodes=a.max_diagnostic_encodes);return
    if not 0<a.hours<=11.75:p.error('--hours must be in (0,11.75]')
    from .train import mini_train
    print(mini_train(root,a.output,a.preflight,t,a.input,a.tools,profile=profile,updates=a.updates,val_every=a.val_every,resume=a.resume,authorized=a.start_mini_training,hours=a.hours,seed=a.seed,reward_config=reward_config,ppo_config=ppo_config,train_schedule=a.train_schedule,state_version=a.state_version))

if __name__=='__main__':main()

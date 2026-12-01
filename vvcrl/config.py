from dataclasses import dataclass, asdict
import hashlib,json,math
from pathlib import Path

SCHEMA='vvc-rl-qpa-ppo/5'
CHECKPOINT_SCHEMA='vvc-rl-checkpoint/5'
TASK='task_retention_f1_v2'
GT_TASK='car_detection_gt_ap50_95'
UPSTREAM='1a4f83bd9feeb91c6792fb8e0676b1c8f3683d4f'
DELTAS=(-2,-1,0,1,2)
RATES=(50,80,120,160,200)
W,H,FPS,CTU=480,320,30,128
NY,NX,N=3,4,12
FB=W*H*3//2
LEGACY_STATE='legacy-v1'
FEEDBACK_STATE='encoder-feedback-v1'
# The version binds the observation AND policy architecture through every
# collector, gate and checkpoint. Existing C-series identifiers stay unchanged.
D1_STATE='d1-decoupled-v1'
D1_ISOLATED_STATE='d1-isolated-v1'
D2_STATE='d2-region-v1'
D2_NEUTRAL_STATE='d2-region-neutral-v1'
D3_STATE='d3-online-budget-v1'
D4_STATE='d4-budget-value-v1'
D5_STATE='d5-causal-task-value-v1'
BUDGET_STATES=(D4_STATE,D5_STATE)
CRITIC_CONTEXT_SIZE=14
BASELINE_MODES=('frozen','causal','reference-cost','reference')
REFERENCE_BASELINES=('reference-cost','reference')

def uses_prior(mode):return mode in ('causal',*REFERENCE_BASELINES)
def critic_prior_size(mode):return 4 if mode in REFERENCE_BASELINES else 3
ONLINE_STATES=(D3_STATE,*BUDGET_STATES)
D_STATES=(D1_STATE,D1_ISOLATED_STATE,D2_STATE,D2_NEUTRAL_STATE,*ONLINE_STATES)
REGION_STATES=(D2_STATE,D2_NEUTRAL_STATE,*ONLINE_STATES)
ISOLATED_STATES=(D1_ISOLATED_STATE,*REGION_STATES)
STATE_SHAPES={LEGACY_STATE:(8,15),FEEDBACK_STATE:(11,18),
              **{v:(11,18) for v in D_STATES},**{v:(11,20) for v in ONLINE_STATES}}
# D4's analytic value offset is in these scaled reward units. Keep the
# historical PPOConfig unchanged; reject a different scale rather than silently
# changing collector/critic conventions.
BUDGET_VALUE_SCALE=100.

def uses_feedback(version):
    state_shape(version)
    return version!=LEGACY_STATE

ONLINE_REWARD='task-budget-v4-online-soft-iou'
GT_REWARD='task-budget-v5-online-gt-ap50-95'
COMBINED_REWARD='task-budget-v3-progressive-soft-iou'

def validate_experiment(state_version,reward_config):
    state_shape(state_version);reward_config.validate()
    if state_version in D_STATES:
        expected=ONLINE_REWARD if state_version in ONLINE_STATES else COMBINED_REWARD
        if reward_config.version!=expected and not (state_version in BUDGET_STATES and reward_config.version==GT_REWARD):raise ValueError('D-series state/reward binding mismatch')
        if state_version==D5_STATE and reward_config.version!=GT_REWARD:raise ValueError('Causal task critic requires authenticated Train GT AP reward')
    elif reward_config.online:
        raise ValueError('Online reward requires an online-budget state for policy experiments')

def state_shape(version=LEGACY_STATE):
    if version not in STATE_SHAPES:raise ValueError('Unknown state schema: '+str(version))
    return STATE_SHAPES[version]

REWARD_VERSIONS=('task-budget-v2','paired-linear-v1','task-budget-v3-progressive','task-budget-v2-soft-iou','task-budget-v3-progressive-soft-iou',ONLINE_REWARD,GT_REWARD)
UTILITY_SCHEMA='teacher-f1-and-matched-iou/1'

@dataclass(frozen=True)
class RewardConfig:
    version:str='task-budget-v2'
    rate_tolerance:float=.02
    @property
    def progressive(self):return self.version in ('task-budget-v3-progressive','task-budget-v3-progressive-soft-iou',ONLINE_REWARD,GT_REWARD)
    @property
    def online(self):return self.version in (ONLINE_REWARD,GT_REWARD)
    @property
    def gt_ap(self):return self.version==GT_REWARD
    @property
    def utility(self):return 'gt_ap50_95' if self.gt_ap else ('matched_iou_f1_v1' if self.version.endswith('-soft-iou') else TASK)
    def validate(self):
        if self.version not in REWARD_VERSIONS or not 0<=self.rate_tolerance<=.1:
            raise ValueError('Unknown reward version or invalid bitrate tolerance')
        return self

def resolve_reward_config(state_version=LEGACY_STATE,config=None):
    state_shape(state_version)
    if config is None:
        config=RewardConfig(GT_REWARD if state_version in BUDGET_STATES else
            ONLINE_REWARD if state_version==D3_STATE else COMBINED_REWARD if state_version in D_STATES else 'task-budget-v2')
    if not isinstance(config,RewardConfig):raise ValueError('Expected a RewardConfig or None')
    validate_experiment(state_version,config)
    return config

@dataclass(frozen=True)
class PPOConfig:
    learning_rate:float=1e-4
    epochs:int=3
    minibatch:int=64
    clip:float=.2
    gamma:float=1.
    gae_lambda:float=.95
    value_coef:float=.5
    entropy_coef:float=.01
    auxiliary_coef:float=.1
    max_grad:float=.5
    target_kl:float=.05
    reward_scale:float=100.
    clips_per_update:int=2
    decision_interval:int=1
    baseline_mode:str='frozen'
    def validate(self):
        if not all(math.isfinite(float(v)) for k,v in asdict(self).items() if k!='baseline_mode'):
            raise ValueError('PPO configuration must be finite')
        if self.gamma!=1.0 or self.gae_lambda not in (0.95,1.0):
            raise ValueError('Locked experiment supports gamma=1 and GAE lambda in {0.95, 1.0}')
        if self.learning_rate<=0 or self.epochs<1 or self.minibatch<1 or not 0<self.clip<1 or self.max_grad<=0 or self.target_kl<=0 or self.reward_scale<=0:
            raise ValueError('Invalid PPO optimizer configuration')
        if type(self.clips_per_update) is not int or self.clips_per_update not in (2,4):raise ValueError('Choose two or four complete clips per update')
        if type(self.decision_interval) is not int or self.decision_interval not in (1,8):raise ValueError('Decision interval must be 1 or 8 coding pictures')
        if self.minibatch%self.decision_interval:raise ValueError('Picture minibatch must be divisible by decision interval')
        if self.baseline_mode not in BASELINE_MODES:raise ValueError('Unknown value baseline estimator')
        return self

def resolve_ppo_config(state_version=LEGACY_STATE,config=None):
    """One experiment default for CLI, optimizer, gates and Python entry points.

    PPOConfig() itself retains the historical .95 specification. Omitting a
    config for D4 selects full-clip credit; an explicit .95 config is preserved
    as a separate, source/gate/checkpoint-bound controlled experiment.
    """
    state_shape(state_version)
    if config is None:config=PPOConfig(gae_lambda=1. if state_version in BUDGET_STATES else .95,clips_per_update=4 if state_version==D5_STATE else 2)
    if not isinstance(config,PPOConfig):raise ValueError('Expected a PPOConfig or None')
    if state_version==D5_STATE and config.gae_lambda!=1.:raise ValueError('Causal task/cost targets require full-clip credit lambda=1')
    if (config.decision_interval!=1 or config.baseline_mode!='frozen') and (state_version!=D5_STATE or config.gamma!=1. or config.gae_lambda!=1.):raise ValueError('Grouped decisions and causal baseline require D5 full-clip task/cost credit')
    return config.validate()

@dataclass(frozen=True)
class Profile:
    frames:int=256
    preset:str='medium'
    threads:int=2
    ctu:int=128
    width:int=480
    height:int=320
    fps:int=30
    qpa:bool=True
    gop:int=32
    lookahead:int=1
    bitdepth:int=10
    def validate(self):
        if self.frames<32 or self.frames%32 or (self.width,self.height,self.fps,self.ctu,self.gop,self.lookahead,self.bitdepth)!=(480,320,30,128,32,1,10) or not self.qpa or self.threads!=2 or self.preset!='medium':
            raise ValueError('V1 supports only the locked medium/CTU128/QPA/serial-picture profile and full GOP windows')
        return self
    def command(self,encoder,source,stream,rate):
        self.validate()
        if rate not in RATES:raise ValueError('Unknown locked rate')
        return list(map(str,[encoder,'-i',source,'-s','480x320','-r','30','-f',self.frames,'-c','yuv420','--preset',self.preset,
          '--internal-bitdepth','10','--bitrate',rate*1000,'--passes','1','--qpa','1','--intraperiod','32','--refreshtype','cra',
          '--sdr','sdr_709','--threads','2','--mtprofile','0','--additional','GOPSize=32:LookAhead=1:CTUSize=128:MaxCuDQPSubdiv=2:MaxParallelFrames=0','-o',stream]))

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(root):
    root=Path(root);h=hashlib.sha256()
    for directory in ('vvcrl','native','vendor/vvenc/source','vendor/vvenc/include','configs','scripts','tests'):
        # Path ordering is case-folded on Windows but case-sensitive on POSIX.
        # Sort portable relative path strings, never OS-specific Path objects.
        for p in sorted((root/directory).rglob('*'),key=lambda p:p.relative_to(root).as_posix()):
            if p.is_file() and p.suffix in ('.py','.h','.cpp','.json'):
                h.update(p.relative_to(root).as_posix().encode());h.update(p.read_bytes())
    h.update((root/'vendor/vvenc/CMakeLists.txt').read_bytes())
    return h.hexdigest()
def atomic_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)


VALIDATION_SELECTION={
    'schema':'val-gt-rd-selection/1',
    'primary':'min_pooled_bd_rate_ap50_95',
    'tie_break':'max_pooled_bd_ap50_95_pp_then_earlier_update',
    'rates':list(RATES),'videos':4,'split':'val','class':'car',
    'confidence':.001,'nms_iou':.45,'max_dets':300,'fp32':True,
    'ap':'COCO bbox area-all, 101 recalls, IoU .50:.05:.95',
    'ap_engine':'pycocotools==2.0.11',
    'bd':'PCHIP Pareto frontier, actual pooled kbps, common domain only',
    'annotation_sha256':'e296934ebba47f360fb49a61060d5dfc6027f91a8655b96b565ece7ac1599e02',
    'mapping':'MOT frameIndex * 6 = normalized 30fps POC, offset 0',
    'cap':'all 20 pairs <= (1+tolerance)*min(target_bits,QPA_bits)',
    'eligible':'BD-rate AP50:95 < 0 and BD-AP50:95 > 0, both defined',
    'reward_unchanged':True,'test_used':False,
}

# Ground truth belongs to the learner, never the Actor's observation. This is
# a supervised task-reward experiment; legacy teacher-only rewards stay named.
TRAINING_REWARD_PROTOCOL={
    **{k:VALIDATION_SELECTION[k] for k in ('class','confidence','nms_iou','max_dets','fp32','ap','ap_engine','annotation_sha256','mapping')},
    'schema':'train-gt-ap50-95-budget/1','split':'train','videos':16,
    'objective':'clip GT AP50:95 minus paired QPA clip GT AP50:95 under original cap',
    'task_reward':'terminal only; no per-frame AP averaging or teacher mixture',
    'actor_receives_gt':False,'test_used':False,
}

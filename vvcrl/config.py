from dataclasses import dataclass, asdict
import hashlib,json,math
from pathlib import Path

SCHEMA='vvc-rl-qpa-ppo/3'
CHECKPOINT_SCHEMA='vvc-rl-checkpoint/3'
TASK='task_retention_f1_v2'
GT_TASK='car_detection_gt_ap50_95'
D5_TASK='car_detection_gop_gt_miou_rate'
D51_TASK='car_detection_gop_gt_ap_rate'
D51B_TASK='car_detection_gop_gt_ap_relcap'
D8_V4_TASK='car_detection_gop_gt_dual_ap_rate'
UPSTREAM='1a4f83bd9feeb91c6792fb8e0676b1c8f3683d4f'
DELTAS=(-2,-1,0,1,2)
D5_DELTAS=(-4,-3,-2,-1,0,1,2,3,4,5,6)
D8_V4_DELTAS=(-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6)
D5_BASE_BINS=(-2,-1,0,1,2,3)
D5_ROI_BINS=(-4,-3,-2,-1,0,1)
D5_BG_BINS=(0,1,2,3,4,5,6)
D51_ROI_BINS=(-4,-3,-2,-1,0)
D51_BG_BINS=(1,2,3,4,5,6)
D51_GAMMA_BINS=(0.5,1.0,1.5)
D7_PBG_BINS=(0,2)
D7_PROI_BINS=(0,1)
D7_BG_THRESH=0.25
D7_ROI_THRESH=0.35
# D8 Per-GOP Joint 3-Action (QP + QTMT Partition + In-Loop Filter) bins
# Calibrated from D8 + D8b Val4 Filter Headroom Probes (17 configs):
# DBF locked at 0 (unimodal optimum); ALF/SAO controlled via 3 clean states per tier.
D8_ROI_LO_BINS=(-4,-3,-2,-1,0)
D8_BG_LO_BINS=(3,4,5,6)
D8_BG_HI_BINS=(4,5,6)
D8_PROI_LO_BINS=(0,1)
D8_PBG_HI_BINS=(0,2)
D8_V3_PBG_HI_BINS=(0,)
D8_V3_BG_THRESH=0.15
D8_FILT_BINS=(0,1,2)
D8_FILT_NAMES=('default','alf_off','alf_sao_off')
D8_CS_ROI_LO_BINS=(-4,-3,-2,-1,0)
D8_CS_BG_LO_BINS=(0,2,4,6)
D8_CS_BG_HI_BINS=(0,3,6)
D8_V4_ROI_LO_BINS=(-6,-4,-3,-2,0)
D8_V4_GAMMA_BINS=(0.65,1.0)
D8_V4_FILT_NAMES=('default','alf_off','asym_ilf')
RATES=(50,80,120,160,200)
W,H,FPS,CTU=480,320,30,128
NY,NX,N=3,4,12
QG_SIZE,QG_NY,QG_NX,QG_N=64,5,8,40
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
D5_STATE='d5-qg64-detector-free-v1'
D51_STATE='d51-qg64-ortho-focus-v1'
D51B_STATE='d51b-qg64-ortho-split-v1'
D7_STATE='d7-qg64-joint-qp-part-v1'
D8_STATE='d8-qg64-pergop-3act-v1'
D8_SAC_STATE='d8-sac-pergop-3act-v1'
D8_WM_STATE='d8-wm-mpc-pergop-3act-v1'
D8_WM2_STATE='d8-wm-mpc-v2-pergop-3act-v1'
D8_PPO_CS_STATE='d8-ppo-cs-pergop-3act-v1'
D8_SAC_CS_STATE='d8-sac-cs-pergop-3act-v1'
D8_WM_CS_STATE='d8-wm-mpc-cs-pergop-3act-v1'
D8_WM_V2OPT_STATE='d8-wm-mpc-v2opt-pergop-3act-v1'
D8_WM_V3_STATE='d8-wm-mpc-v3-pergop-3act-v1'
D8_WM_V3_PART_STATE='d8-wm-mpc-v3-part-v1'
D8_WM_V3_ILF_STATE='d8-wm-mpc-v3-ilf-v1'
D8_WM_V3_QPILF_STATE='d8-wm-mpc-v3-qpilf-v1'
D8_WM_V3_FAMILY=(D8_WM_V3_STATE,D8_WM_V3_PART_STATE,D8_WM_V3_ILF_STATE,D8_WM_V3_QPILF_STATE)
D8_WM_V4_QPILF_STATE='d8-wm-mpc-v4-qpilf-v1'
D8_WM_V4B_QPILF_STATE='d8-wm-mpc-v4b-qpilf-v1'
D8_PPO_V4_QPILF_STATE='d8-ppo-v4-qpilf-v1'
D8_SAC_V4_QPILF_STATE='d8-sac-v4-qpilf-v1'
D8_V4_FAMILY=(D8_WM_V4_QPILF_STATE,D8_WM_V4B_QPILF_STATE,D8_PPO_V4_QPILF_STATE,D8_SAC_V4_QPILF_STATE)
D8_WM_CS_QP_STATE='d8-wm-mpc-cs-qp-v1'
D8_WM_CS_QPPART_STATE='d8-wm-mpc-cs-qppart-v1'
D8_SAC_FAMILY=(D8_SAC_STATE,D8_SAC_CS_STATE,D8_SAC_V4_QPILF_STATE)
D8_WM_FAMILY=(D8_WM_STATE,D8_WM2_STATE,D8_WM_CS_STATE,D8_WM_V2OPT_STATE,*D8_WM_V3_FAMILY,D8_WM_V4_QPILF_STATE,D8_WM_V4B_QPILF_STATE,D8_WM_CS_QP_STATE,D8_WM_CS_QPPART_STATE)
D8_CS_FAMILY=(D8_PPO_CS_STATE,D8_SAC_CS_STATE,D8_WM_CS_STATE,D8_WM_V2OPT_STATE,*D8_WM_V3_FAMILY,*D8_V4_FAMILY,D8_WM_CS_QP_STATE,D8_WM_CS_QPPART_STATE)
D8_FAMILY=(D8_STATE,D8_PPO_CS_STATE,D8_PPO_V4_QPILF_STATE,*D8_SAC_FAMILY,*D8_WM_FAMILY)
D5_FAMILY=(D5_STATE,D51_STATE,D51B_STATE,D7_STATE,*D8_FAMILY)
D51_FAMILY=(D51_STATE,D51B_STATE,D7_STATE,*D8_FAMILY)
ONLINE_STATES=(D3_STATE,D4_STATE)
D_STATES=(D1_STATE,D1_ISOLATED_STATE,D2_STATE,D2_NEUTRAL_STATE,*ONLINE_STATES)
REGION_STATES=(D2_STATE,D2_NEUTRAL_STATE,*ONLINE_STATES)
ISOLATED_STATES=(D1_ISOLATED_STATE,*REGION_STATES)
STATE_SHAPES={LEGACY_STATE:(8,15),FEEDBACK_STATE:(11,18),
              **{v:(11,18) for v in D_STATES},**{v:(11,20) for v in ONLINE_STATES},
              D5_STATE:(9,23),D51_STATE:(9,23),D51B_STATE:(9,23),D7_STATE:(9,23),D8_STATE:(9,23),
              D8_SAC_STATE:(9,23),D8_WM_STATE:(9,23),D8_WM2_STATE:(9,23),
              D8_PPO_CS_STATE:(9,23),D8_SAC_CS_STATE:(9,23),D8_WM_CS_STATE:(9,23),D8_WM_V2OPT_STATE:(9,23),D8_WM_V3_STATE:(9,23),
              D8_WM_V3_PART_STATE:(9,23),D8_WM_V3_ILF_STATE:(9,23),D8_WM_V3_QPILF_STATE:(9,23),
              D8_WM_V4_QPILF_STATE:(9,23),D8_WM_V4B_QPILF_STATE:(9,23),D8_PPO_V4_QPILF_STATE:(9,23),D8_SAC_V4_QPILF_STATE:(9,23),
              D8_WM_CS_QP_STATE:(9,23),D8_WM_CS_QPPART_STATE:(9,23)}
BUDGET_VALUE_SCALE=100.
D5_RATE_SAVE_COEF=0.08
D51_RATE_SAVE_COEF=0.015
D51B_RATE_SAVE_COEF=0.025
D7_RATE_SAVE_COEF=0.08
D8_RATE_SAVE_COEF=0.08
D51_PPO_LR=3e-4
D7_PPO_LR=1.5e-4
D8_PPO_LR=5e-4
D8_PPO_EPOCHS=6
D8_PPO_MINIBATCH=32
D8_GAE_LAMBDA=0.95
D8_ENTROPY_COEF=0.005
D8_TARGET_KL=0.03
D8_MLP_RESIDUAL_SCALE=0.15
D8_SKIP_LR_MULT=3.0
D8_MLP_LR_MULT=0.3
D8_MLP_WEIGHT_DECAY=1e-2
D8_WM_ENSEMBLE_SIZE=5
D8_WM_BUFFER_CAPACITY=2048
D8_WM_BATCH_SIZE=64
D8_WM_TRAIN_STEPS=24
D8_WM_INIT_TRAIN_STEPS=32
D8_WM_LR=1e-3
D8_WM_SKIP_LR_MULT=2.0
D8_WM_SKIP_WEIGHT_DECAY=2e-3
D8_WM_MLP_WEIGHT_DECAY=1e-2
D8_WM_BETA_NLL=0.5
D8_WM_WARMUP_GOPS=192
D8_WM_UNCERTAINTY_BETA=0.75
D8_WM_MPC_TEMP=0.35
D8_WM_DU_CLIP=8.0
D8_WM_DR_CLIP=1.5
D8_WM2_BUFFER_CAPACITY=4096
D8_WM2_R_LOSS_WEIGHT=2.0
D8_WM2_R_TARGET_CLIP=2.5
D8_WM2_PRIOR_MIN=0.70
D8_WM2_ANNEAL_GOPS=960
D8_WM2_UNCERTAINTY_BETA=1.50
D8_WM2_MPC_TEMP=0.25
D8_WM2_PAIR_RANK=4
D8_WM2_PAIR_SCALE=0.06
D8_WM2_SKIP_WEIGHT_DECAY=0.02
D8_WM2_R_SKIP_SCALE=0.25
D8_WM_CS_R_LOSS_WEIGHT=2.5
D8_WM_CS_PRIOR_MIN=0.0
D8_WM_CS_ANNEAL_GOPS=256
D8_WM_CS_UNCERTAINTY_BETA=0.50
D8_WM_CS_MPC_TEMP=0.15
D8_WM_CS_R_SKIP_SCALE=0.50
D8_WM_V2OPT_LR_MIN_MULT=0.20
D8_WM_V2OPT_COSINE_UPDATES=20
D8_WM_V4_COSINE_UPDATES=30
D8_WM_V4B_PAIR_SCALE=0.22
D8_WM_V4B_R_SKIP_SCALE=0.40
D8_WM_V4B_SKIP_WEIGHT_DECAY=0.05
D8_WM_V4B_UNCERTAINTY_BETA=0.65
D8_WM_V4B_TRAIN_MPC_TEMP=0.22
D8_WM_V3_UNCERTAINTY_BETA=0.50
D8_WM_V3_MLP_WEIGHT_DECAY=1e-2
D8_V4_AP95_WEIGHT=0.65
D8_V4_AP50_WEIGHT=0.35
D8_SAC_BUFFER_CAPACITY=2048
D8_SAC_BATCH_SIZE=64
D8_SAC_CRITIC_STEPS=8
D8_SAC_ACTOR_STEPS=4
D8_SAC_INIT_CRITIC_STEPS=16
D8_SAC_INIT_ACTOR_STEPS=2
D8_SAC_TAU=0.02
D8_SAC_Q_LR=5e-4
D8_SAC_ALPHA_INIT=0.05
D8_SAC_ALPHA_MIN=0.01
D8_SAC_ALPHA_MAX=0.20
D8_SAC_ALPHA_LR=3e-4
D8_SAC_TARGET_ENTROPY=0.75
D8_SAC_KL_COEF=0.30
D8_SAC_SKIP_LR_MULT=3.0
D8_SAC_ADV_CLIP=1.5
D51_PPO_EPOCHS=4
D51_GAE_LAMBDA=0.985
D51B_ENTROPY_COEF=0.001

def is_d5(version):return version in D5_FAMILY
def is_d51(version):return version in D51_FAMILY
def is_d51b(version):return version in (D51B_STATE,D7_STATE)
def is_d7(version):return version==D7_STATE
def is_d8(version):return version in D8_FAMILY
def is_d8_sac(version):return version in D8_SAC_FAMILY
def is_d8_wm(version):return version in D8_WM_FAMILY
def is_d8_wm2(version):return version==D8_WM2_STATE
def is_d8_wm_cs(version):return version in (D8_WM_CS_STATE,D8_WM_V2OPT_STATE,*D8_WM_V3_FAMILY,D8_WM_V4_QPILF_STATE,D8_WM_V4B_QPILF_STATE,D8_WM_CS_QP_STATE,D8_WM_CS_QPPART_STATE)
def is_d8_wm_v2opt(version):return version==D8_WM_V2OPT_STATE
def is_d8_wm_v3(version):return version in D8_WM_V3_FAMILY
def is_d8_v4(version):return version in D8_V4_FAMILY
def is_d8_wm_v4(version):return version in (D8_WM_V4_QPILF_STATE,D8_WM_V4B_QPILF_STATE)
def is_d8_wm_v4b(version):return version==D8_WM_V4B_QPILF_STATE
def is_d8_wm_v2opt_or_v3(version):return version in (D8_WM_V2OPT_STATE,*D8_WM_V3_FAMILY)
def uses_wide_qg64(version):return version in D8_V4_FAMILY
def is_d8_cs(version):return version in D8_CS_FAMILY
def is_pergop(version):return version in D8_FAMILY
def d8_uses_partition(version):return is_d8(version) and version not in (D8_WM_CS_QP_STATE,D8_WM_V3_ILF_STATE,D8_WM_V3_QPILF_STATE,*D8_V4_FAMILY)
def d8_uses_filter(version):return is_d8(version) and version not in (D8_WM_CS_QP_STATE,D8_WM_CS_QPPART_STATE,D8_WM_V3_PART_STATE)
def d8_action_bins(version=D8_STATE):
    if is_d8_v4(version):
        return (D8_V4_ROI_LO_BINS,D8_CS_BG_LO_BINS,D8_CS_BG_HI_BINS,D8_V4_GAMMA_BINS,(0,),D8_FILT_BINS)
    if version==D8_WM_CS_QP_STATE:
        return (D8_CS_ROI_LO_BINS,D8_CS_BG_LO_BINS,D8_CS_BG_HI_BINS,(0,),(0,),(0,))
    if version==D8_WM_CS_QPPART_STATE:
        return (D8_CS_ROI_LO_BINS,D8_CS_BG_LO_BINS,D8_CS_BG_HI_BINS,D8_PROI_LO_BINS,D8_PBG_HI_BINS,(0,))
    if version==D8_WM_V3_PART_STATE:
        return ((0,),(0,),(0,),D8_PROI_LO_BINS,D8_V3_PBG_HI_BINS,(0,))
    if version==D8_WM_V3_ILF_STATE:
        return ((0,),(0,),(0,),(0,),(0,),D8_FILT_BINS)
    if version==D8_WM_V3_QPILF_STATE:
        return (D8_CS_ROI_LO_BINS,D8_CS_BG_LO_BINS,D8_CS_BG_HI_BINS,(0,),(0,),D8_FILT_BINS)
    if version==D8_WM_V3_STATE:
        return (D8_CS_ROI_LO_BINS,D8_CS_BG_LO_BINS,D8_CS_BG_HI_BINS,D8_PROI_LO_BINS,D8_V3_PBG_HI_BINS,D8_FILT_BINS)
    if is_d8_cs(version):
        return (D8_CS_ROI_LO_BINS,D8_CS_BG_LO_BINS,D8_CS_BG_HI_BINS,D8_PROI_LO_BINS,D8_PBG_HI_BINS,D8_FILT_BINS)
    return (D8_ROI_LO_BINS,D8_BG_LO_BINS,D8_BG_HI_BINS,D8_PROI_LO_BINS,D8_PBG_HI_BINS,D8_FILT_BINS)
def d8_filter_bins_pair(version=D8_STATE):
    """Return (filt_lo_bins, filt_hi_bins) allowing asymmetric reference-frame protection or unified GOP filter."""
    if not d8_uses_filter(version):
        return ((0,),(0,))
    if version==D8_WM_V2OPT_STATE or is_d8_wm_v3(version) or is_d8_v4(version):
        return ((0,),D8_FILT_BINS)
    filt_bins=d8_action_bins(version)[5]
    return (filt_bins,filt_bins)
def transitions_per_episode(version,profile):
    frames=profile['frames'] if isinstance(profile,dict) else profile.frames
    if not is_pergop(version):return frames
    gop=profile.get('gop',32) if isinstance(profile,dict) else profile.gop
    return frames//gop
def action_grid_size(version):return QG_SIZE if version in D5_FAMILY else CTU
def grid_dims(version):return (QG_NY,QG_NX,QG_N) if version in D5_FAMILY else (NY,NX,N)
def uses_online_budget(version):return version in ONLINE_STATES or version in D5_FAMILY
def uses_budget_offset(version):return version in (D4_STATE,*D5_FAMILY)
def uses_disjoint_critic(version):return version in D_STATES or version in D5_FAMILY
def uses_isolated_clipping(version):return version in ISOLATED_STATES or version in D5_FAMILY
def uses_rd_selection(version):return version in (D4_STATE,*D5_FAMILY)

def uses_feedback(version):
    state_shape(version)
    return version!=LEGACY_STATE

ONLINE_REWARD='task-budget-v4-online-soft-iou'
GT_REWARD='task-budget-v5-online-gt-ap50-95'
D5_REWARD='task-budget-v6-gop-gt-rate'
D51_REWARD='task-budget-v7-gop-ap-rate'
D51B_REWARD='task-budget-v8-gop-ap-relcap'
D8_V4_REWARD='task-budget-v9-gop-dual-ap-rate'
COMBINED_REWARD='task-budget-v3-progressive-soft-iou'

def validate_experiment(state_version,reward_config):
    state_shape(state_version);reward_config.validate()
    if state_version in (D51B_STATE,D7_STATE,*D8_FAMILY):
        if reward_config.version not in (D8_V4_REWARD,D51B_REWARD,D51_REWARD,D5_REWARD,GT_REWARD):raise ValueError('D5.1b/D7/D8 requires a D5.1b/D5.1/D5/GT task reward')
    elif state_version==D51_STATE:
        if reward_config.version not in (D51_REWARD,D5_REWARD,GT_REWARD):raise ValueError('D5.1 requires task-budget-v7-gop-ap-rate, task-budget-v6-gop-gt-rate or task-budget-v5-online-gt-ap50-95')
    elif state_version==D5_STATE:
        if reward_config.version not in (D5_REWARD,GT_REWARD):raise ValueError('D5 requires task-budget-v6-gop-gt-rate or task-budget-v5-online-gt-ap50-95')
    elif state_version in D_STATES:
        expected=ONLINE_REWARD if state_version in ONLINE_STATES else COMBINED_REWARD
        if reward_config.version!=expected and not (state_version==D4_STATE and reward_config.version==GT_REWARD):raise ValueError('D-series state/reward binding mismatch')
    elif reward_config.online:
        raise ValueError('Online reward requires an online-budget state for policy experiments')

def state_shape(version=LEGACY_STATE):
    if version not in STATE_SHAPES:raise ValueError('Unknown state schema: '+str(version))
    return STATE_SHAPES[version]

REWARD_VERSIONS=('task-budget-v2','paired-linear-v1','task-budget-v3-progressive','task-budget-v2-soft-iou','task-budget-v3-progressive-soft-iou',ONLINE_REWARD,GT_REWARD,D5_REWARD,D51_REWARD,D51B_REWARD,D8_V4_REWARD)
UTILITY_SCHEMA='teacher-f1-and-matched-iou/1'

@dataclass(frozen=True)
class RewardConfig:
    version:str='task-budget-v2'
    rate_tolerance:float=.02
    rate_save_coef:float=0.0
    @property
    def progressive(self):return self.version in ('task-budget-v3-progressive','task-budget-v3-progressive-soft-iou',ONLINE_REWARD,GT_REWARD,D5_REWARD,D51_REWARD,D51B_REWARD,D8_V4_REWARD)
    @property
    def online(self):return self.version in (ONLINE_REWARD,GT_REWARD,D5_REWARD,D51_REWARD,D51B_REWARD,D8_V4_REWARD)
    @property
    def gt_ap(self):return self.version==GT_REWARD
    @property
    def gop_gt_rate(self):return self.version in (D5_REWARD,D51_REWARD,D51B_REWARD,D8_V4_REWARD)
    @property
    def gop_gt_ap(self):return self.version in (D51_REWARD,D51B_REWARD,D8_V4_REWARD)
    @property
    def gop_gt_dual_ap(self):return self.version==D8_V4_REWARD
    @property
    def relative_train_cap(self):return self.version==D51B_REWARD
    @property
    def uses_train_gt(self):return self.version in (GT_REWARD,D5_REWARD,D51_REWARD,D51B_REWARD,D8_V4_REWARD)
    @property
    def utility(self):return 'gop_gt_dual_ap' if self.gop_gt_dual_ap else ('gop_gt_ap50_95' if self.gop_gt_ap else ('gop_gt_miou_f1' if self.gop_gt_rate else ('gt_ap50_95' if self.gt_ap else ('matched_iou_f1_v1' if self.version.endswith('-soft-iou') else TASK))))
    def validate(self):
        if self.version not in REWARD_VERSIONS or not 0<=self.rate_tolerance<=.1:
            raise ValueError('Unknown reward version or invalid bitrate tolerance')
        if not math.isfinite(float(self.rate_save_coef)) or not 0.0<=self.rate_save_coef<=1.0:
            raise ValueError('Invalid rate_save_coef; expected finite value in [0, 1]')
        if self.rate_save_coef>0 and self.version not in (D5_REWARD,D51_REWARD,D51B_REWARD,D8_V4_REWARD):
            raise ValueError('rate_save_coef>0 is supported only for D5/D5.1/D5.1b/D8-v4 GOP-GT rate rewards')
        return self

def resolve_reward_config(state_version=LEGACY_STATE,config=None):
    state_shape(state_version)
    if config is None:
        if is_d8_v4(state_version):config=RewardConfig(D8_V4_REWARD,rate_save_coef=D8_RATE_SAVE_COEF)
        elif state_version in D8_FAMILY:config=RewardConfig(D51_REWARD,rate_save_coef=D8_RATE_SAVE_COEF)
        elif state_version==D7_STATE:config=RewardConfig(D51B_REWARD,rate_save_coef=D7_RATE_SAVE_COEF)
        elif state_version==D51B_STATE:config=RewardConfig(D51B_REWARD,rate_save_coef=D51B_RATE_SAVE_COEF)
        elif state_version==D51_STATE:config=RewardConfig(D51_REWARD,rate_save_coef=D51_RATE_SAVE_COEF)
        elif state_version==D5_STATE:config=RewardConfig(D5_REWARD,rate_save_coef=D5_RATE_SAVE_COEF)
        else:config=RewardConfig(GT_REWARD if state_version==D4_STATE else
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
    def validate(self):
        if not all(math.isfinite(float(v)) for v in asdict(self).values()):
            raise ValueError('PPO configuration must be finite')
        if self.gamma!=1.0 or self.gae_lambda not in (0.95,0.985,1.0):
            raise ValueError('Locked experiment supports gamma=1 and GAE lambda in {0.95, 0.985, 1.0}')
        if self.learning_rate<=0 or self.epochs<1 or self.minibatch<1 or not 0<self.clip<1 or self.max_grad<=0 or self.target_kl<=0 or self.reward_scale<=0:
            raise ValueError('Invalid PPO optimizer configuration')
        return self

def resolve_ppo_config(state_version=LEGACY_STATE,config=None):
    """One experiment default for CLI, optimizer, gates and Python entry points.

    PPOConfig() itself retains the historical .95 specification. Omitting a
    config for D4 selects full-clip credit; D5.1 selects lr=3e-4, epochs=4,
    gae_lambda=0.985; an explicit config is preserved as a bound controlled run.
    """
    state_shape(state_version)
    if config is None:
        if state_version in D8_WM_FAMILY:
            config=PPOConfig(learning_rate=D8_WM_LR,epochs=D8_WM_TRAIN_STEPS,minibatch=D8_WM_BATCH_SIZE,gae_lambda=D8_GAE_LAMBDA,entropy_coef=D8_ENTROPY_COEF,target_kl=D8_TARGET_KL)
        elif state_version in D8_SAC_FAMILY:
            config=PPOConfig(learning_rate=D8_PPO_LR,epochs=D8_SAC_CRITIC_STEPS,minibatch=D8_SAC_BATCH_SIZE,gae_lambda=D8_GAE_LAMBDA,entropy_coef=D8_ENTROPY_COEF,target_kl=D8_TARGET_KL)
        elif state_version in (D8_STATE,D8_PPO_CS_STATE,D8_PPO_V4_QPILF_STATE):
            config=PPOConfig(learning_rate=D8_PPO_LR,epochs=D8_PPO_EPOCHS,minibatch=D8_PPO_MINIBATCH,gae_lambda=D8_GAE_LAMBDA,entropy_coef=D8_ENTROPY_COEF,target_kl=D8_TARGET_KL)
        elif state_version==D7_STATE:
            config=PPOConfig(learning_rate=D7_PPO_LR,epochs=D51_PPO_EPOCHS,gae_lambda=D51_GAE_LAMBDA,entropy_coef=D51B_ENTROPY_COEF)
        elif state_version==D51B_STATE:
            config=PPOConfig(learning_rate=D51_PPO_LR,epochs=D51_PPO_EPOCHS,gae_lambda=D51_GAE_LAMBDA,entropy_coef=D51B_ENTROPY_COEF)
        elif state_version==D51_STATE:
            config=PPOConfig(learning_rate=D51_PPO_LR,epochs=D51_PPO_EPOCHS,gae_lambda=D51_GAE_LAMBDA)
        else:
            config=PPOConfig(gae_lambda=1. if state_version==D4_STATE else .95)
    if not isinstance(config,PPOConfig):raise ValueError('Expected a PPOConfig or None')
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

D5_REWARD_PROTOCOL={
    **{k:VALIDATION_SELECTION[k] for k in ('class','confidence','nms_iou','max_dets','fp32','ap','ap_engine','annotation_sha256','mapping')},
    'schema':'train-gop-gt-miou-rate/1','split':'train','videos':16,
    'objective':'dense per-GOP GT multi-IoU F1 (0.50:0.05:0.95) minus asymmetric rate-saving and cap-overshoot cost',
    'task_reward':'per-GOP32 dense GT multi-IoU F1 over annotated frames; telescopes to clip objective',
    'actor_receives_gt':False,'actor_detector_free':True,'test_used':False,
}

D51_REWARD_PROTOCOL={
    **{k:VALIDATION_SELECTION[k] for k in ('class','confidence','nms_iou','max_dets','fp32','ap','ap_engine','annotation_sha256','mapping')},
    'schema':'train-gop-gt-ap50-95-rate/1','split':'train','videos':16,
    'objective':'dense per-GOP GT COCO-101 AP50:95 (conf>=0.001) minus mild rate-saving and cap-overshoot cost',
    'task_reward':'per-GOP32 exact 101-point multi-IoU AP50:95 over annotated frames; telescopes to clip objective',
    'actor_receives_gt':False,'actor_detector_free':True,'test_used':False,
}

D51B_REWARD_PROTOCOL={
    **{k:VALIDATION_SELECTION[k] for k in ('class','confidence','nms_iou','max_dets','fp32','ap','ap_engine','annotation_sha256','mapping')},
    'schema':'train-gop-gt-ap50-95-relcap/1','split':'train','videos':16,
    'objective':'dense per-GOP GT COCO-101 AP50:95 (conf>=0.001) with anchor-safe train cap max(strict_cap, anchor_bits) and strict validation cap',
    'task_reward':'per-GOP32 exact 101-point multi-IoU AP50:95; eliminates phantom train penalty when QPA anchor overshoots target',
    'actor_receives_gt':False,'actor_detector_free':True,'test_used':False,
}

D8_V4_REWARD_PROTOCOL={
    **{k:VALIDATION_SELECTION[k] for k in ('class','confidence','nms_iou','max_dets','fp32','ap','ap_engine','annotation_sha256','mapping')},
    'schema':'train-gop-gt-dual-ap-rate/1','split':'train','videos':16,
    'objective':'dense per-GOP GT dual-IoU COCO-101 (0.65*AP50:95 + 0.35*AP50, conf>=0.001) minus mild rate-saving and strict cap-overshoot cost',
    'task_reward':'per-GOP32 exact 101-point 0.65*AP50:95 + 0.35*AP50 over annotated frames; balances small/distant car recall (AP50) and tight localization (AP50:95)',
    'actor_receives_gt':False,'actor_detector_free':True,'test_used':False,
}

import hashlib,io,copy,math
import torch
from torch import nn
from torch.distributions import Categorical
from .config import (NY,NX,N,QG_NY,QG_NX,QG_N,LEGACY_STATE,state_shape,D_STATES,REGION_STATES,
                     D2_NEUTRAL_STATE,D4_STATE,D5_STATE,D51_STATE,D51B_STATE,D7_STATE,D8_STATE,
                     d8_action_bins,d8_filter_bins_pair,is_d5,is_d51,is_d51b,is_d7,is_d8,is_d8_cs,is_d8_v4,is_d8_wm,is_d8_wm2,is_d8_wm_cs,is_d8_wm_v2opt,is_d8_wm_v3,is_d8_wm_v4,is_d8_wm_v4b,is_d8_wm_v2opt_or_v3,BUDGET_VALUE_SCALE,
                     D5_BASE_BINS,D5_ROI_BINS,D5_BG_BINS,D51_ROI_BINS,D51_BG_BINS,D51_GAMMA_BINS,
                     D7_PBG_BINS,D7_PROI_BINS,D7_BG_THRESH,D7_ROI_THRESH,
                     D8_MLP_RESIDUAL_SCALE,D8_WM_ENSEMBLE_SIZE,D8_WM2_UNCERTAINTY_BETA,D8_WM2_MPC_TEMP,
                     D8_WM_CS_UNCERTAINTY_BETA,D8_WM_CS_MPC_TEMP,D8_WM_V3_UNCERTAINTY_BETA,
                     D8_WM_V4B_PAIR_SCALE,D8_WM_V4B_R_SKIP_SCALE,D8_WM_V4B_UNCERTAINTY_BETA,D8_WM_V4B_TRAIN_MPC_TEMP,
                     uses_budget_offset,uses_disjoint_critic)
from .world_model import ProbabilisticDynamicsNet,build_d8_joint_prior,d8_skip_features,joint_mpc_evaluate

class ActorCritic(nn.Module):
    def __init__(self,state_version=LEGACY_STATE):
        super().__init__()
        self.state_version=state_version
        spatial_channels,global_channels=state_shape(state_version)
        if state_version==D5_STATE:
            self._init_d5(spatial_channels,global_channels)
            return
        if is_d8_wm(state_version):
            self._init_d8_wm(spatial_channels,global_channels)
            return
        if is_d8(state_version):
            self._init_d8(spatial_channels,global_channels)
            return
        if is_d51(state_version):
            self._init_d51(spatial_channels,global_channels)
            return
        self.spatial=nn.Sequential(nn.Conv2d(8,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.global_net=nn.Sequential(nn.Linear(15,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh())
        # Source-ROI/background factors coordinate residuals under a frame
        # reward. The native action stays 12 integer CTU QPs.
        self.actor=nn.Conv2d(64,5,1)
        self.critic=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        self.auxiliary=nn.Sequential(nn.Conv2d(69,32,1),nn.Tanh(),nn.Conv2d(32,1,1))
        nn.init.orthogonal_(self.actor.weight,gain=.01);nn.init.zeros_(self.actor.bias)
        with torch.no_grad():self.actor.bias[2]=.15
        # Duplicate the old initialized head into independently trainable region
        # heads without shifting shared/Critic/Aux initialization or CPU RNG.
        original=self.actor
        with torch.random.fork_rng(devices=[]):
            self.actor=nn.Conv2d(64,10,1)
            with torch.no_grad():
                self.actor.weight.copy_(original.weight.repeat(2,1,1,1))
                self.actor.bias.copy_(original.bias.repeat(2))
        # Keep all common parameters and RNG identical to C0 at the same seed.
        # New input weights start at zero, remain trainable, and cannot change
        # initial action preference just because the state dimension changed.
        if state_version!=LEGACY_STATE:
            with torch.random.fork_rng(devices=[]):
                conv=nn.Conv2d(spatial_channels,32,3,padding=1);linear=nn.Linear(global_channels,32)
                with torch.no_grad():
                    conv.weight.zero_();conv.weight[:,:8].copy_(self.spatial[0].weight);conv.bias.copy_(self.spatial[0].bias)
                    linear.weight.zero_();linear.weight[:,:15].copy_(self.global_net[0].weight);linear.bias.copy_(self.global_net[0].bias)
                self.spatial[0]=conv;self.global_net[0]=linear
        # D1 starts with identical outputs and CPU RNG as Combined. Copy,
        # never alias, the shared representation for the value/auxiliary path.
        if state_version in D_STATES:
            self.critic_spatial=copy.deepcopy(self.spatial)
            self.critic_global=copy.deepcopy(self.global_net)
        if state_version in REGION_STATES:
            # Residual head: preserve the exact initial baseline policy,
            # then learn nonlinear cross-region corrections. Raw regional
            # features and global inputs bypass the learned encoders.
            context_size=64+32+2*spatial_channels+global_channels+4
            with torch.random.fork_rng(devices=[]):
                self.region_heads=nn.ModuleList([nn.Sequential(
                    nn.Linear(context_size,64),nn.Tanh(),nn.Linear(64,5))
                    for _ in range(2)])
                for head in self.region_heads:
                    nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
            if state_version==D2_NEUTRAL_STATE:
                with torch.no_grad():self.actor.bias.zero_()

    def _init_d5(self,spatial_channels,global_channels):
        """Detector-free QG64 (5x8) 3-factor temporal-aware Actor + disjoint Critic/Aux."""
        self.spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.global_net=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        # Context = imp-pooled(32) + bg-pooled(32) + global(64) + raw-imp(9) + raw-bg(9) + raw-global(23) = 169
        ctx=32*2+64+spatial_channels*2+global_channels
        self.actor=nn.Sequential(nn.Linear(ctx,96),nn.Tanh())
        self.base_head=nn.Linear(96,len(D5_BASE_BINS))
        self.roi_head=nn.Linear(96,len(D5_ROI_BINS))
        self.bg_head=nn.Linear(96,len(D5_BG_BINS))
        for head,zero_idx in ((self.base_head,D5_BASE_BINS.index(0)),
                              (self.roi_head,D5_ROI_BINS.index(0)),
                              (self.bg_head,D5_BG_BINS.index(0))):
            nn.init.orthogonal_(head.weight,gain=.01);nn.init.zeros_(head.bias)
            with torch.no_grad():head.bias[zero_idx]=.15
        # Completely disjoint Critic & action-conditioned QG64 Auxiliary retention head
        self.critic_spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.critic_global=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.critic=nn.Sequential(nn.Linear(32+64,64),nn.Tanh(),nn.Linear(64,1))
        # Auxiliary sees critic spatial(32) + critic global(64) + executed QG delta/6 (1) = 97 channels
        self.auxiliary=nn.Sequential(nn.Conv2d(97,32,1),nn.Tanh(),nn.Conv2d(32,1,1))
        self.register_buffer('_d5_base',torch.tensor(D5_BASE_BINS,dtype=torch.float32),persistent=False)
        self.register_buffer('_d5_roi',torch.tensor(D5_ROI_BINS,dtype=torch.float32),persistent=False)
        self.register_buffer('_d5_bg',torch.tensor(D5_BG_BINS,dtype=torch.float32),persistent=False)

    def _init_d51(self,spatial_channels,global_channels):
        """D5.1 orthogonal 3-head (roi, bg, gamma) Actor with state skip-connection & soft warm-start."""
        self.spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.global_net=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        ctx=32*2+64+spatial_channels*2+global_channels
        self.actor=nn.Sequential(nn.Linear(ctx,96),nn.Tanh())
        if is_d51b(self.state_version):
            # Fully decoupled temporal-layer heads (lo: T0..2 ref, hi: T3..5/non-ref)
            # so 87.5% leaf frames cannot overwrite 12.5% reference-frame heads via trunk heads
            # and Adam normalizes step scale independently for each temporal tier.
            self.roi_head=nn.Linear(96,len(D51_ROI_BINS))
            self.bg_head=nn.Linear(96,len(D51_BG_BINS))
            self.gamma_head=nn.Linear(96,len(D51_GAMMA_BINS))
            self.roi_head_lo=nn.Linear(96,len(D51_ROI_BINS))
            self.bg_head_lo=nn.Linear(96,len(D51_BG_BINS))
            self.gamma_head_lo=nn.Linear(96,len(D51_GAMMA_BINS))
            for head in (self.roi_head,self.bg_head,self.gamma_head,self.roi_head_lo,self.bg_head_lo,self.gamma_head_lo):
                nn.init.orthogonal_(head.weight,gain=.08);nn.init.zeros_(head.bias)
            self.skip_roi=nn.Linear(16,len(D51_ROI_BINS),bias=False)
            self.skip_bg=nn.Linear(16,len(D51_BG_BINS),bias=False)
            self.skip_gamma=nn.Linear(16,len(D51_GAMMA_BINS),bias=False)
            with torch.no_grad():
                self.skip_roi.weight.zero_();self.skip_bg.weight.zero_();self.skip_gamma.weight.zero_()
                def _gap(p,k):return math.log((p/(1.0-p))*(k-1))
                self.skip_roi.weight[D51_ROI_BINS.index(-3),0]=_gap(0.50,len(D51_ROI_BINS))
                self.skip_roi.weight[D51_ROI_BINS.index(0),8]=_gap(0.65,len(D51_ROI_BINS))
                self.skip_bg.weight[D51_BG_BINS.index(4),0]=_gap(0.50,len(D51_BG_BINS))
                self.skip_bg.weight[D51_BG_BINS.index(6),8]=_gap(0.65,len(D51_BG_BINS))
                self.skip_gamma.weight[D51_GAMMA_BINS.index(1.0),0]=_gap(0.55,len(D51_GAMMA_BINS))
                self.skip_gamma.weight[D51_GAMMA_BINS.index(1.0),8]=_gap(0.65,len(D51_GAMMA_BINS))
            if is_d7(self.state_version):
                # D7.1: crowded-scene safe lo BG (+5 flips 60%-ROI net dQP from -0.20 to +0.20
                # while keeping d_roi=-3 intact), residual-init (gain=0.01) binary Partition heads
                # to prevent 2-bin softmax overfitting on 16 clips, and Update-5 optimal warm-start.
                self.pbg_head=nn.Linear(96,len(D7_PBG_BINS))
                self.proi_head=nn.Linear(96,len(D7_PROI_BINS))
                self.pbg_head_lo=nn.Linear(96,len(D7_PBG_BINS))
                self.proi_head_lo=nn.Linear(96,len(D7_PROI_BINS))
                for head in (self.pbg_head,self.proi_head,self.pbg_head_lo,self.proi_head_lo):
                    nn.init.orthogonal_(head.weight,gain=.01);nn.init.zeros_(head.bias)
                self.skip_pbg=nn.Linear(16,len(D7_PBG_BINS),bias=False)
                self.skip_proi=nn.Linear(16,len(D7_PROI_BINS),bias=False)
                with torch.no_grad():
                    self.skip_bg.weight[:,0]=0.0
                    self.skip_bg.weight[D51_BG_BINS.index(5),0]=_gap(0.55,len(D51_BG_BINS))
                    self.skip_pbg.weight.zero_();self.skip_proi.weight.zero_()
                    # D7.1 warm-start (calibrated from Val4 Probe + D7 Update 5):
                    # lo (T0..2 ref): clean Inter BG (p_bg=0, 0.70) + unlock ROI RDO (p_roi=1, 0.70)
                    # hi (T3..5 leaf): prune BG MTT (p_bg=2, 0.70) + ROI unlock OFF (p_roi=0, 0.65)
                    self.skip_pbg.weight[D7_PBG_BINS.index(0),0]=_gap(0.70,len(D7_PBG_BINS))
                    self.skip_proi.weight[D7_PROI_BINS.index(1),0]=_gap(0.70,len(D7_PROI_BINS))
                    self.skip_pbg.weight[D7_PBG_BINS.index(2),8]=_gap(0.70,len(D7_PBG_BINS))
                    self.skip_proi.weight[D7_PROI_BINS.index(0),8]=_gap(0.65,len(D7_PROI_BINS))
        else:
            self.roi_head=nn.Linear(96,len(D51_ROI_BINS))
            self.bg_head=nn.Linear(96,len(D51_BG_BINS))
            self.gamma_head=nn.Linear(96,len(D51_GAMMA_BINS))
            for head in (self.roi_head,self.bg_head,self.gamma_head):
                nn.init.orthogonal_(head.weight,gain=.08);nn.init.zeros_(head.bias)
            self.skip_roi=nn.Linear(8,len(D51_ROI_BINS),bias=False)
            self.skip_bg=nn.Linear(8,len(D51_BG_BINS),bias=False)
            self.skip_gamma=nn.Linear(8,len(D51_GAMMA_BINS),bias=False)
            with torch.no_grad():
                self.skip_roi.weight.zero_();self.skip_bg.weight.zero_();self.skip_gamma.weight.zero_()
                def _gap(p,k):return math.log((p/(1.0-p))*(k-1))
                roi_gap=_gap(0.60,len(D51_ROI_BINS))
                bg_gap=_gap(0.60,len(D51_BG_BINS))
                gamma_gap=_gap(0.60,len(D51_GAMMA_BINS))
                self.skip_roi.weight[D51_ROI_BINS.index(-3),0]=roi_gap
                self.skip_roi.weight[D51_ROI_BINS.index(0),1]=roi_gap
                self.skip_bg.weight[D51_BG_BINS.index(4),0]=bg_gap
                self.skip_bg.weight[D51_BG_BINS.index(6),1]=bg_gap
                self.skip_gamma.weight[D51_GAMMA_BINS.index(1.0),0]=gamma_gap
                self.skip_gamma.weight[D51_GAMMA_BINS.index(1.0),1]=gamma_gap
        # Disjoint Critic & action-conditioned QG64 Auxiliary retention head
        self.critic_spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.critic_global=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.critic=nn.Sequential(nn.Linear(32+64,64),nn.Tanh(),nn.Linear(64,1))
        aux_in=98 if is_d7(self.state_version) else 97
        self.auxiliary=nn.Sequential(nn.Conv2d(aux_in,32,1),nn.Tanh(),nn.Conv2d(32,1,1))
        self.register_buffer('_d51_roi',torch.tensor(D51_ROI_BINS,dtype=torch.float32),persistent=False)
        self.register_buffer('_d51_bg',torch.tensor(D51_BG_BINS,dtype=torch.float32),persistent=False)
        self.register_buffer('_d51_gamma',torch.tensor(D51_GAMMA_BINS,dtype=torch.float32),persistent=False)
        if is_d7(self.state_version):
            self.register_buffer('_d7_pbg',torch.tensor(D7_PBG_BINS,dtype=torch.long),persistent=False)
            self.register_buffer('_d7_proi',torch.tensor(D7_PROI_BINS,dtype=torch.long),persistent=False)

    @staticmethod
    def _d8_specs_for(state_version):
        roi_bins,bg_lo_bins,bg_hi_bins,proi_bins,pbg_bins,_=d8_action_bins(state_version)
        f_lo_bins,f_hi_bins=d8_filter_bins_pair(state_version)
        if is_d8_v4(state_version):
            specs = (
                ('roi_lo',roi_bins,0,0.25),
                ('bg_lo',bg_lo_bins,0,0.30),
                ('bg_hi',bg_hi_bins,0,0.38),
                ('gamma',proi_bins,1.0,0.55),
                ('pbg_hi',pbg_bins,0,1.0),
                ('filt_lo',f_lo_bins,0,1.0),
                ('filt_hi',f_hi_bins,0,0.38),
            )
            return tuple((n,b,v,1.0 if len(b)<=1 else p) for n,b,v,p in specs)
        if is_d8_cs(state_version):
            specs = (
                ('roi_lo',roi_bins,0,0.25),
                ('bg_lo',bg_lo_bins,0,0.30),
                ('bg_hi',bg_hi_bins,0,0.38),
                ('proi_lo',proi_bins,0,0.55),
                ('pbg_hi',pbg_bins,0,0.55),
                ('filt_lo',f_lo_bins,0,0.38),
                ('filt_hi',f_hi_bins,0,0.38),
            )
            return tuple((n,b,v,1.0 if len(b)<=1 else p) for n,b,v,p in specs)
        return (
            ('roi_lo',roi_bins,-3,0.55),
            ('bg_lo',bg_lo_bins,5,0.45),
            ('bg_hi',bg_hi_bins,6,0.55),
            ('proi_lo',proi_bins,1,0.65),
            ('pbg_hi',pbg_bins,2,0.65),
            ('filt_lo',f_lo_bins,0,0.45),
            ('filt_hi',f_hi_bins,1,0.55),
        )

    @staticmethod
    def d8_skip_features(g):
        return d8_skip_features(g)

    def _init_d8(self,spatial_channels,global_channels):
        """D8 Per-GOP Joint 3-Action Actor (QP + Partition + In-Loop Filter) + disjoint Critic/Aux."""
        self.spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.global_net=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        ctx=32*2+64+spatial_channels*2+global_channels
        self.actor=nn.Sequential(nn.Linear(ctx,96),nn.Tanh())
        self._d8_head_specs=self._d8_specs_for(self.state_version)
        roi_bins,bg_lo_bins,bg_hi_bins,*_=d8_action_bins(self.state_version)
        def _gap(p,k):return math.log((p/(1.0-p))*(k-1))
        for name,bins,ws_val,ws_prob in self._d8_head_specs:
            h_lin=nn.Linear(96,len(bins))
            nn.init.orthogonal_(h_lin.weight,gain=.05);nn.init.zeros_(h_lin.bias)
            setattr(self,f'd8_{name}_head',h_lin)
            s_lin=nn.Linear(7,len(bins),bias=False)
            with torch.no_grad():
                s_lin.weight.zero_()
                if len(bins)>1:
                    s_lin.weight[bins.index(ws_val),0]=_gap(ws_prob,len(bins))
            setattr(self,f'd8_skip_{name}',s_lin)
        self.critic_spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.critic_global=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.critic=nn.Sequential(nn.Linear(32+64,64),nn.Tanh(),nn.Linear(64,1))
        self.auxiliary=nn.Sequential(nn.Conv2d(98,32,1),nn.Tanh(),nn.Conv2d(32,1,1))
        self.register_buffer('_d8_roi_lo',torch.tensor(roi_bins,dtype=torch.float32),persistent=False)
        self.register_buffer('_d8_bg_lo',torch.tensor(bg_lo_bins,dtype=torch.float32),persistent=False)
        self.register_buffer('_d8_bg_hi',torch.tensor(bg_hi_bins,dtype=torch.float32),persistent=False)
        if is_d8_v4(self.state_version):
            self.register_buffer('_d8_gamma',torch.tensor(d8_action_bins(self.state_version)[3],dtype=torch.float32),persistent=False)

    def _init_d8_wm(self,spatial_channels,global_channels):
        """D8-WM: PETS Probabilistic Ensemble World Model + Exact Joint MPC + disjoint Critic/Aux."""
        self._d8_head_specs=self._d8_specs_for(self.state_version)
        roi_bins,bg_lo_bins,bg_hi_bins,*_=d8_action_bins(self.state_version)
        wm_ver='cs' if is_d8_wm_cs(self.state_version) else ('v2' if is_d8_wm2(self.state_version) else 'v1')
        v4b=is_d8_wm_v4b(self.state_version)
        self.wm_ensemble=nn.ModuleList([
            ProbabilisticDynamicsNet(
                self._d8_head_specs,
                version=wm_ver,
                pair_scale=(D8_WM_V4B_PAIR_SCALE if v4b else None),
                r_skip_scale=(D8_WM_V4B_R_SKIP_SCALE if v4b else None),
            )
            for _ in range(D8_WM_ENSEMBLE_SIZE)
        ])
        self.register_buffer('wm_confidence',torch.tensor(0.0,dtype=torch.float32))
        if wm_ver in ('v2','cs'):
            self.register_buffer('wm_prior_weight',torch.tensor(1.0,dtype=torch.float32))
        joint_table,strides,prior_logp=build_d8_joint_prior(self._d8_head_specs)
        self.register_buffer('_wm_joint_table',joint_table,persistent=False)
        self.register_buffer('_wm_strides',strides,persistent=False)
        self.register_buffer('_wm_prior_logp',prior_logp,persistent=False)
        self.critic_spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.critic_global=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.critic=nn.Sequential(nn.Linear(32+64,64),nn.Tanh(),nn.Linear(64,1))
        self.auxiliary=nn.Sequential(nn.Conv2d(98,32,1),nn.Tanh(),nn.Conv2d(32,1,1))
        self.register_buffer('_d8_roi_lo',torch.tensor(roi_bins,dtype=torch.float32),persistent=False)
        self.register_buffer('_d8_bg_lo',torch.tensor(bg_lo_bins,dtype=torch.float32),persistent=False)
        self.register_buffer('_d8_bg_hi',torch.tensor(bg_hi_bins,dtype=torch.float32),persistent=False)
        if is_d8_v4(self.state_version):
            self.register_buffer('_d8_gamma',torch.tensor(d8_action_bins(self.state_version)[3],dtype=torch.float32),persistent=False)

    def d8_wm_param_groups(self):
        if not is_d8_wm(self.state_version):raise ValueError('d8_wm_param_groups requires D8_WM_STATE')
        skip_mods=[];mlp_mods=[]
        extra_pair_params=[]
        is_v2_arch=is_d8_wm2(self.state_version) or is_d8_wm_cs(self.state_version)
        for m in self.wm_ensemble:
            for name,bins,_,_ in self._d8_head_specs:
                if len(bins)<=1:continue
                skip_mods.extend([getattr(m,f'u_skip_{name}'),getattr(m,f'r_skip_{name}')])
                mlp_mods.extend([getattr(m,f'u_head_{name}'),getattr(m,f'r_head_{name}')])
                if is_v2_arch:
                    extra_pair_params.extend([getattr(m,f'u_pair_{name}'),getattr(m,f'r_pair_{name}')])
            mlp_mods.extend([m.spatial,m.global_net,m.trunk,m.u_base,m.r_base,m.logvar_u_head,m.logvar_r_head])
        return [p for mod in skip_mods for p in mod.parameters()],[p for mod in mlp_mods for p in mod.parameters()]+extra_pair_params

    def d8_actor_param_groups(self):
        if not is_d8(self.state_version) or is_d8_wm(self.state_version):raise ValueError('d8_actor_param_groups requires D8 PPO state_version')
        skip_mods=[getattr(self,f'd8_skip_{name}') for name,_,_,_ in self._d8_head_specs]
        mlp_mods=[self.spatial,self.global_net,self.actor]+[getattr(self,f'd8_{name}_head') for name,_,_,_ in self._d8_head_specs]
        return [p for m in skip_mods for p in m.parameters()],[p for m in mlp_mods for p in m.parameters()]

    def actor_parameters(self):
        if is_d8_wm(self.state_version):
            return list(self.wm_ensemble.parameters())
        if is_d8(self.state_version):
            mods=[self.spatial,self.global_net,self.actor]
            for name,_,_,_ in self._d8_head_specs:
                mods.append(getattr(self,f'd8_{name}_head'))
                mods.append(getattr(self,f'd8_skip_{name}'))
            return [p for m in mods for p in m.parameters()]
        if is_d7(self.state_version):
            return [p for m in (self.spatial,self.global_net,self.actor,
                                self.roi_head,self.bg_head,self.gamma_head,self.pbg_head,self.proi_head,
                                self.roi_head_lo,self.bg_head_lo,self.gamma_head_lo,self.pbg_head_lo,self.proi_head_lo,
                                self.skip_roi,self.skip_bg,self.skip_gamma,self.skip_pbg,self.skip_proi) for p in m.parameters()]
        if is_d51b(self.state_version):
            return [p for m in (self.spatial,self.global_net,self.actor,self.roi_head,self.bg_head,self.gamma_head,self.roi_head_lo,self.bg_head_lo,self.gamma_head_lo,self.skip_roi,self.skip_bg,self.skip_gamma) for p in m.parameters()]
        if is_d51(self.state_version):
            return [p for m in (self.spatial,self.global_net,self.actor,self.roi_head,self.bg_head,self.gamma_head,self.skip_roi,self.skip_bg,self.skip_gamma) for p in m.parameters()]
        if self.state_version==D5_STATE:
            return [p for m in (self.spatial,self.global_net,self.actor,self.base_head,self.roi_head,self.bg_head) for p in m.parameters()]
        modules=[self.spatial,self.global_net,self.actor]
        if self.state_version in REGION_STATES:modules.append(self.region_heads)
        return [p for module in modules for p in module.parameters()]

    def critic_parameters(self):
        if not uses_disjoint_critic(self.state_version):raise ValueError('Shared representation has no disjoint critic partition')
        return [p for module in (self.critic_spatial,self.critic_global,self.critic,self.auxiliary) for p in module.parameters()]

    def _features(self,x,g,spatial,global_net):
        ny,nx=(QG_NY,QG_NX) if is_d5(self.state_version) else (NY,NX)
        area_ch=6 if is_d5(self.state_version) else 7
        z=spatial(x);global_z=global_net(g)
        joined=torch.cat([z,global_z[:,:,None,None].expand(-1,-1,ny,nx)],1)
        weights=x[:,area_ch:area_ch+1].clamp_min(1e-8);pooled=(z*weights).sum((2,3))/weights.sum((2,3))
        return joined,torch.cat([pooled,global_z],1)

    def features(self,x,g):
        sc,gc=state_shape(self.state_version)
        ny,nx=(QG_NY,QG_NX) if is_d5(self.state_version) else (NY,NX)
        if x.ndim!=4 or x.shape[1:]!=(sc,ny,nx) or g.shape!=(len(x),gc):raise ValueError('State schema/model shape mismatch')
        return self._features(x,g,self.spatial,self.global_net)

    def value_budget_offset(self,g):
        """Known pre-action refund potential, in scaled reward units.

        D3/D4/D5 state contains price/10 (14) and signed current budget
        pressure (18). Phi_t=-scale*price*max(pressure,0); V_shaped=U-Phi_t.
        """
        if not uses_budget_offset(self.state_version):return g.new_zeros(len(g))
        return (BUDGET_VALUE_SCALE*10*g[:,14]*g[:,18].clamp_min(0)).detach()

    def _evaluate_d5(self,x,g,actions=None,deterministic=False):
        sc,gc=state_shape(D5_STATE)
        if x.ndim!=4 or x.shape[1:]!=(sc,QG_NY,QG_NX) or g.shape!=(len(x),gc):raise ValueError('D5 state shape mismatch')
        batch=len(x)
        z=self.spatial(x);gz=self.global_net(g)
        p_imp=x[:,0].clamp(0.0,1.0) # (B, 5, 8)
        area=x[:,6].clamp_min(1e-8)
        w_hi=(p_imp*area).reshape(batch,QG_N);w_lo=((1.0-p_imp)*area).reshape(batch,QG_N)
        def wpool(feat,w):
            f=feat.reshape(batch,feat.shape[1],QG_N)
            return (f*w[:,None,:]).sum(-1)/w.sum(-1,keepdim=True).clamp_min(1e-8)
        ctx=torch.cat([wpool(z,w_hi),wpool(z,w_lo),gz,wpool(x,w_hi),wpool(x,w_lo),g],dim=1)
        h=self.actor(ctx)
        lb=self.base_head(h);lr=self.roi_head(h);lg=self.bg_head(h)
        db=Categorical(logits=lb);dr=Categorical(logits=lr);dg=Categorical(logits=lg)
        if actions is None:
            ib=lb.argmax(-1) if deterministic else db.sample()
            ir=lr.argmax(-1) if deterministic else dr.sample()
            ig=lg.argmax(-1) if deterministic else dg.sample()
            actions=torch.stack([ib,ir,ig],dim=-1)
        else:
            if actions.dtype!=torch.long or actions.shape!=(batch,3):raise ValueError('D5 requires (B, 3) integer factor actions')
            ib,ir,ig=actions[:,0],actions[:,1],actions[:,2]
            if ((ib<0)|(ib>=len(D5_BASE_BINS))|(ir<0)|(ir>=len(D5_ROI_BINS))|(ig<0)|(ig>=len(D5_BG_BINS))).any():
                raise ValueError('D5 factor action index out of range')
        logp=db.log_prob(ib)+dr.log_prob(ir)+dg.log_prob(ig)
        ent_joint=db.entropy()+dr.entropy()+dg.entropy()
        d_base=self._d5_base.to(x.device)[ib][:,None,None]
        d_roi=self._d5_roi.to(x.device)[ir][:,None,None]
        d_bg=self._d5_bg.to(x.device)[ig][:,None,None]
        deltas=torch.round(d_base+p_imp*d_roi+(1.0-p_imp)*d_bg).clamp(-4.0,6.0).to(torch.long).reshape(batch,QG_N)
        cz,cpool=self._features(x,g,self.critic_spatial,self.critic_global)
        delta_map=(deltas.to(x.dtype)/6.0).reshape(batch,1,QG_NY,QG_NX)
        aux=self.auxiliary(torch.cat([cz,delta_map],dim=1)).squeeze(1)
        value_residual=self.critic(cpool).squeeze(-1);value_offset=self.value_budget_offset(g)
        return {
            'actions':actions,'deltas':deltas,'log_prob':logp,'value':value_residual+value_offset,
            'value_residual':value_residual,'value_budget_offset':value_offset,
            'entropy_joint':ent_joint,'entropy_mean':ent_joint/3.0,
            'base_logits':lb,'roi_logits':lr,'bg_logits':lg,
            'factor_actions':actions,'aux_logits':aux,
        }

    def _evaluate_d51(self,x,g,actions=None,deterministic=False):
        sc,gc=state_shape(self.state_version)
        if x.ndim!=4 or x.shape[1:]!=(sc,QG_NY,QG_NX) or g.shape!=(len(x),gc):raise ValueError('D5.1 state shape mismatch')
        batch=len(x)
        z=self.spatial(x);gz=self.global_net(g)
        p_imp=x[:,0].clamp(0.0,1.0)
        area=x[:,6].clamp_min(1e-8)
        w_hi=(p_imp*area).reshape(batch,QG_N);w_lo=((1.0-p_imp)*area).reshape(batch,QG_N)
        def wpool(feat,w):
            f=feat.reshape(batch,feat.shape[1],QG_N)
            return (f*w[:,None,:]).sum(-1)/w.sum(-1,keepdim=True).clamp_min(1e-8)
        ctx=torch.cat([wpool(z,w_hi),wpool(z,w_lo),gz,wpool(x,w_hi),wpool(x,w_lo),g],dim=1)
        h=self.actor(ctx)
        low_t_ref=((g[:,6]<=2.5/7.0)&(g[:,7]>0.5)).to(g.dtype)
        if is_d51b(self.state_version):
            m_lo=low_t_ref[:,None];m_hi=1.0-m_lo
            f8=torch.stack([torch.ones_like(low_t_ref),g[:,0],g[:,18],g[:,19],g[:,20],g[:,21],g[:,22],g[:,5]],dim=1)
            s_ctrl=torch.cat([m_lo*f8,m_hi*f8],dim=1)
            lr=m_lo*self.roi_head_lo(h)+m_hi*self.roi_head(h)+self.skip_roi(s_ctrl)
            lg=m_lo*self.bg_head_lo(h)+m_hi*self.bg_head(h)+self.skip_bg(s_ctrl)
            lm=m_lo*self.gamma_head_lo(h)+m_hi*self.gamma_head(h)+self.skip_gamma(s_ctrl)
        else:
            s_ctrl=torch.stack([low_t_ref,1.0-low_t_ref,g[:,0],g[:,18],g[:,19],g[:,20],g[:,21],g[:,22]],dim=1)
            lr=self.roi_head(h)+self.skip_roi(s_ctrl)
            lg=self.bg_head(h)+self.skip_bg(s_ctrl)
            lm=self.gamma_head(h)+self.skip_gamma(s_ctrl)
        dr=Categorical(logits=lr);dg=Categorical(logits=lg);dm=Categorical(logits=lm)
        if is_d7(self.state_version):
            lpb=m_lo*self.pbg_head_lo(h)+m_hi*self.pbg_head(h)+self.skip_pbg(s_ctrl)
            lpr=m_lo*self.proi_head_lo(h)+m_hi*self.proi_head(h)+self.skip_proi(s_ctrl)
            dpb=Categorical(logits=lpb);dpr=Categorical(logits=lpr)
            if actions is None:
                ir=lr.argmax(-1) if deterministic else dr.sample()
                ig=lg.argmax(-1) if deterministic else dg.sample()
                im=lm.argmax(-1) if deterministic else dm.sample()
                ipb=lpb.argmax(-1) if deterministic else dpb.sample()
                ipr=lpr.argmax(-1) if deterministic else dpr.sample()
                actions=torch.stack([ir,ig,im,ipb,ipr],dim=-1)
            else:
                if actions.dtype!=torch.long or actions.shape!=(batch,5):raise ValueError('D7 requires (B, 5) integer factor actions')
                ir,ig,im,ipb,ipr=actions[:,0],actions[:,1],actions[:,2],actions[:,3],actions[:,4]
                if ((ir<0)|(ir>=len(D51_ROI_BINS))|(ig<0)|(ig>=len(D51_BG_BINS))|(im<0)|(im>=len(D51_GAMMA_BINS))|
                    (ipb<0)|(ipb>=len(D7_PBG_BINS))|(ipr<0)|(ipr>=len(D7_PROI_BINS))).any():
                    raise ValueError('D7 factor action index out of range')
            logp=dr.log_prob(ir)+dg.log_prob(ig)+dm.log_prob(im)+dpb.log_prob(ipb)+dpr.log_prob(ipr)
            ent_joint=dr.entropy()+dg.entropy()+dm.entropy()+dpb.entropy()+dpr.entropy()
            d_roi=self._d51_roi.to(x.device)[ir][:,None,None]
            d_bg=self._d51_bg.to(x.device)[ig][:,None,None]
            d_gamma=self._d51_gamma.to(x.device)[im][:,None,None]
            p_eff=torch.where(p_imp>0.0,p_imp.clamp_min(1e-6).pow(d_gamma),torch.zeros_like(p_imp))
            deltas=torch.round(p_eff*d_roi+(1.0-p_eff)*d_bg).clamp(-4.0,6.0).to(torch.long).reshape(batch,QG_N)
            p_bg_val=self._d7_pbg.to(x.device)[ipb][:,None,None]
            p_roi_val=self._d7_proi.to(x.device)[ipr][:,None,None]
            pm=torch.zeros((batch,QG_NY,QG_NX),dtype=torch.long,device=x.device)
            pm=torch.where(p_eff<D7_BG_THRESH,p_bg_val.expand_as(pm),pm)
            pm=torch.where(p_eff>=D7_ROI_THRESH,-p_roi_val.expand_as(pm),pm)
            part_modes=pm.reshape(batch,QG_N)
            cz,cpool=self._features(x,g,self.critic_spatial,self.critic_global)
            delta_map=(deltas.to(x.dtype)/6.0).reshape(batch,1,QG_NY,QG_NX)
            part_map=(part_modes.to(x.dtype)/2.0).reshape(batch,1,QG_NY,QG_NX)
            aux=self.auxiliary(torch.cat([cz,delta_map,part_map],dim=1)).squeeze(1)
            value_residual=self.critic(cpool).squeeze(-1);value_offset=self.value_budget_offset(g)
            return {
                'actions':actions,'deltas':deltas,'part_modes':part_modes,'log_prob':logp,'value':value_residual+value_offset,
                'value_residual':value_residual,'value_budget_offset':value_offset,
                'entropy_joint':ent_joint,'entropy_mean':ent_joint/5.0,
                'roi_logits':lr,'bg_logits':lg,'gamma_logits':lm,'pbg_logits':lpb,'proi_logits':lpr,
                'factor_actions':actions,'aux_logits':aux,
            }
        if actions is None:
            ir=lr.argmax(-1) if deterministic else dr.sample()
            ig=lg.argmax(-1) if deterministic else dg.sample()
            im=lm.argmax(-1) if deterministic else dm.sample()
            actions=torch.stack([ir,ig,im],dim=-1)
        else:
            if actions.dtype!=torch.long or actions.shape!=(batch,3):raise ValueError('D5.1 requires (B, 3) integer factor actions')
            ir,ig,im=actions[:,0],actions[:,1],actions[:,2]
            if ((ir<0)|(ir>=len(D51_ROI_BINS))|(ig<0)|(ig>=len(D51_BG_BINS))|(im<0)|(im>=len(D51_GAMMA_BINS))).any():
                raise ValueError('D5.1 factor action index out of range')
        logp=dr.log_prob(ir)+dg.log_prob(ig)+dm.log_prob(im)
        ent_joint=dr.entropy()+dg.entropy()+dm.entropy()
        d_roi=self._d51_roi.to(x.device)[ir][:,None,None]
        d_bg=self._d51_bg.to(x.device)[ig][:,None,None]
        d_gamma=self._d51_gamma.to(x.device)[im][:,None,None]
        p_eff=torch.where(p_imp>0.0,p_imp.clamp_min(1e-6).pow(d_gamma),torch.zeros_like(p_imp))
        deltas=torch.round(p_eff*d_roi+(1.0-p_eff)*d_bg).clamp(-4.0,6.0).to(torch.long).reshape(batch,QG_N)
        cz,cpool=self._features(x,g,self.critic_spatial,self.critic_global)
        delta_map=(deltas.to(x.dtype)/6.0).reshape(batch,1,QG_NY,QG_NX)
        aux=self.auxiliary(torch.cat([cz,delta_map],dim=1)).squeeze(1)
        value_residual=self.critic(cpool).squeeze(-1);value_offset=self.value_budget_offset(g)
        return {
            'actions':actions,'deltas':deltas,'log_prob':logp,'value':value_residual+value_offset,
            'value_residual':value_residual,'value_budget_offset':value_offset,
            'entropy_joint':ent_joint,'entropy_mean':ent_joint/3.0,
            'roi_logits':lr,'bg_logits':lg,'gamma_logits':lm,
            'factor_actions':actions,'aux_logits':aux,
        }

    def _evaluate_d8(self,x,g,actions=None,deterministic=False):
        sc,gc=state_shape(self.state_version)
        if x.ndim!=4 or x.shape[1:]!=(sc,QG_NY,QG_NX) or g.shape!=(len(x),gc):raise ValueError('D8 state shape mismatch')
        batch=len(x)
        z=self.spatial(x);gz=self.global_net(g)
        p_imp=x[:,0].clamp(0.0,1.0)
        area=x[:,6].clamp_min(1e-8)
        w_hi=(p_imp*area).reshape(batch,QG_N);w_lo=((1.0-p_imp)*area).reshape(batch,QG_N)
        def wpool(feat,w):
            f=feat.reshape(batch,feat.shape[1],QG_N)
            return (f*w[:,None,:]).sum(-1)/w.sum(-1,keepdim=True).clamp_min(1e-8)
        ctx=torch.cat([wpool(z,w_hi),wpool(z,w_lo),gz,wpool(x,w_hi),wpool(x,w_lo),g],dim=1)
        h=self.actor(ctx)
        s_ctrl=d8_skip_features(g)
        logits_map={};dists=[]
        for name,bins,_,_ in self._d8_head_specs:
            lg=getattr(self,f'd8_skip_{name}')(s_ctrl)+D8_MLP_RESIDUAL_SCALE*torch.tanh(getattr(self,f'd8_{name}_head')(h))
            logits_map[name]=lg
            dists.append((name,len(bins),lg,Categorical(logits=lg)))
        if actions is None:
            chosen=[lg.argmax(-1) if deterministic else d.sample() for _,_,lg,d in dists]
            actions=torch.stack(chosen,dim=-1)
        else:
            if actions.dtype!=torch.long or actions.shape!=(batch,7):raise ValueError('D8 requires (B, 7) integer factor actions')
            chosen=[actions[:,i] for i in range(7)]
            for idx,(name,nbins,_,_) in enumerate(dists):
                if ((chosen[idx]<0)|(chosen[idx]>=nbins)).any():
                    raise ValueError(f'D8 factor action index out of range for {name}')
        logp=sum(d.log_prob(c) for (_,_,_,d),c in zip(dists,chosen))
        ent_joint=sum(d.entropy() for _,_,_,d in dists)
        d_roi_lo=self._d8_roi_lo.to(x.device)[chosen[0]][:,None,None]
        d_bg_lo=self._d8_bg_lo.to(x.device)[chosen[1]][:,None,None]
        d_bg_hi=self._d8_bg_hi.to(x.device)[chosen[2]][:,None,None]
        if is_d8_v4(self.state_version):
            d_gamma=self._d8_gamma.to(x.device)[chosen[3]][:,None,None]
            p_eff=torch.where(p_imp>0.0,p_imp.clamp_min(1e-6).pow(d_gamma),torch.zeros_like(p_imp))
            deltas_lo=torch.round(p_eff*d_roi_lo+(1.0-p_eff)*d_bg_lo).clamp(-6.0,6.0)
            deltas_hi=torch.round((1.0-p_eff)*d_bg_hi).clamp(-6.0,6.0)
        else:
            deltas_lo=torch.round(p_imp*d_roi_lo+(1.0-p_imp)*d_bg_lo).clamp(-4.0,6.0)
            deltas_hi=torch.round((1.0-p_imp)*d_bg_hi).clamp(-4.0,6.0)
        cz,cpool=self._features(x,g,self.critic_spatial,self.critic_global)
        aux=self.auxiliary(torch.cat([cz,(deltas_lo/6.0).unsqueeze(1),(deltas_hi/6.0).unsqueeze(1)],dim=1)).squeeze(1)
        value_residual=self.critic(cpool).squeeze(-1);value_offset=self.value_budget_offset(g)
        n_active=max(sum(1 for _,bins,_,_ in self._d8_head_specs if len(bins)>1),1)
        out={
            'actions':actions,'log_prob':logp,'value':value_residual+value_offset,
            'value_residual':value_residual,'value_budget_offset':value_offset,
            'entropy_joint':ent_joint,'entropy_mean':ent_joint/float(n_active),
            'factor_actions':actions,'aux_logits':aux,
        }
        for name,lg in logits_map.items():
            out[f'{name}_logits']=lg
        return out

    def _evaluate_d8_wm(self,x,g,actions=None,deterministic=False):
        sc,gc=state_shape(self.state_version)
        if x.ndim!=4 or x.shape[1:]!=(sc,QG_NY,QG_NX) or g.shape!=(len(x),gc):raise ValueError('D8-WM state shape mismatch')
        batch=len(x)
        p_imp=x[:,0].clamp(0.0,1.0)
        if is_d8_wm_cs(self.state_version):
            v4=is_d8_wm_v4(self.state_version)
            v4b=is_d8_wm_v4b(self.state_version)
            joint_logits,logits_map,q_mean,q_std,budget_flip=joint_mpc_evaluate(
                self.wm_ensemble,x,g,self.wm_confidence,self._wm_prior_logp,
                wm_prior_weight=self.wm_prior_weight,video_calibrated_lookahead=True,
                anchor_relative_lcb=False,rd_lagrangian=True,
                relaxed_budget_margin=is_d8_wm_v2opt(self.state_version),
                calibrated_v3_rd=is_d8_wm_v3(self.state_version),
                calibrated_v4_rd=(v4 and not v4b),
                calibrated_v4b_rd=v4b,
                generalized_horizon=is_d8_wm_v2opt_or_v3(self.state_version) or v4,
                beta=(D8_WM_V4B_UNCERTAINTY_BETA if v4b else (D8_WM_V3_UNCERTAINTY_BETA if (is_d8_wm_v3(self.state_version) or v4) else D8_WM_CS_UNCERTAINTY_BETA)),
                temp=((D8_WM_CS_MPC_TEMP if deterministic else D8_WM_V4B_TRAIN_MPC_TEMP) if v4b else D8_WM_CS_MPC_TEMP))
        elif is_d8_wm2(self.state_version):
            joint_logits,logits_map,q_mean,q_std,budget_flip=joint_mpc_evaluate(
                self.wm_ensemble,x,g,self.wm_confidence,self._wm_prior_logp,
                wm_prior_weight=self.wm_prior_weight,video_calibrated_lookahead=True,
                anchor_relative_lcb=True,beta=D8_WM2_UNCERTAINTY_BETA,temp=D8_WM2_MPC_TEMP)
        else:
            joint_logits,logits_map,q_mean,q_std,budget_flip=joint_mpc_evaluate(
                self.wm_ensemble,x,g,self.wm_confidence,self._wm_prior_logp)
        dist=Categorical(logits=joint_logits)
        if actions is None:
            flat_idx=joint_logits.argmax(dim=-1) if deterministic else dist.sample()
            actions=self._wm_joint_table.to(x.device)[flat_idx]
        else:
            if actions.dtype!=torch.long or actions.shape!=(batch,7):raise ValueError('D8-WM requires (B, 7) integer factor actions')
            for idx,(name,bins,_,_) in enumerate(self._d8_head_specs):
                if ((actions[:,idx]<0)|(actions[:,idx]>=len(bins))).any():
                    raise ValueError(f'D8-WM factor action index out of range for {name}')
            flat_idx=(actions*self._wm_strides.to(x.device)).sum(dim=-1)
        chosen=[actions[:,i] for i in range(7)]
        logp=dist.log_prob(flat_idx)
        ent_joint=dist.entropy()
        d_roi_lo=self._d8_roi_lo.to(x.device)[chosen[0]][:,None,None]
        d_bg_lo=self._d8_bg_lo.to(x.device)[chosen[1]][:,None,None]
        d_bg_hi=self._d8_bg_hi.to(x.device)[chosen[2]][:,None,None]
        if is_d8_v4(self.state_version):
            d_gamma=self._d8_gamma.to(x.device)[chosen[3]][:,None,None]
            p_eff=torch.where(p_imp>0.0,p_imp.clamp_min(1e-6).pow(d_gamma),torch.zeros_like(p_imp))
            deltas_lo=torch.round(p_eff*d_roi_lo+(1.0-p_eff)*d_bg_lo).clamp(-6.0,6.0)
            deltas_hi=torch.round((1.0-p_eff)*d_bg_hi).clamp(-6.0,6.0)
        else:
            deltas_lo=torch.round(p_imp*d_roi_lo+(1.0-p_imp)*d_bg_lo).clamp(-4.0,6.0)
            deltas_hi=torch.round((1.0-p_imp)*d_bg_hi).clamp(-4.0,6.0)
        cz,cpool=self._features(x,g,self.critic_spatial,self.critic_global)
        aux=self.auxiliary(torch.cat([cz,(deltas_lo/6.0).unsqueeze(1),(deltas_hi/6.0).unsqueeze(1)],dim=1)).squeeze(1)
        value_residual=self.critic(cpool).squeeze(-1);value_offset=self.value_budget_offset(g)
        n_active=max(sum(1 for _,bins,_,_ in self._d8_head_specs if len(bins)>1),1)
        out={
            'actions':actions,'log_prob':logp,'value':value_residual+value_offset,
            'value_residual':value_residual,'value_budget_offset':value_offset,
            'entropy_joint':ent_joint,'entropy_mean':ent_joint/float(n_active),
            'factor_actions':actions,'aux_logits':aux,
            'joint_logits':joint_logits,'wm_q_mean':q_mean,'wm_q_std':q_std,
            'wm_budget_coupling_flip_rate':torch.full((batch,),budget_flip,device=x.device,dtype=torch.float32),
        }
        for name,lg in logits_map.items():
            out[f'{name}_logits']=lg
        return out

    def evaluate(self,x,g,actions=None,deterministic=False):
        if self.state_version==D5_STATE:
            return self._evaluate_d5(x,g,actions,deterministic)
        if is_d8_wm(self.state_version):
            return self._evaluate_d8_wm(x,g,actions,deterministic)
        if is_d8(self.state_version):
            return self._evaluate_d8(x,g,actions,deterministic)
        if is_d51(self.state_version):
            return self._evaluate_d51(x,g,actions,deterministic)
        z,pool=self.features(x,g);batch=len(x)
        roi=(x[:,0]>0).reshape(batch,N)
        masks=torch.stack([roi,~roi],1)
        area=x[:,7].reshape(batch,N).clamp_min(1e-8)
        weights=masks.to(z.dtype)*area[:,None,:]
        active=masks.any(-1)
        raw=self.actor(z).reshape(batch,2,5,N)
        factor_logits=(raw*weights[:,:,None,:]).sum(-1)/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        base_logits=factor_logits
        residual_logits=torch.zeros_like(base_logits)
        if self.state_version in REGION_STATES:
            def region_pool(v):
                return torch.einsum('bcn,bhn->bhc',v.reshape(batch,v.shape[1],N),weights)/weights.sum(-1,keepdim=True).clamp_min(1e-8)
            learned=region_pool(z[:,:32]).flatten(1)
            raw_context=region_pool(x).flatten(1)
            global_context=z[:,32:,0,0]
            fractions=weights.sum(-1)/area.sum(-1,keepdim=True)
            context=torch.cat([learned,global_context,raw_context,g,fractions,active.to(z.dtype)],1)
            residual_logits=torch.stack([head(context) for head in self.region_heads],1)
            factor_logits=base_logits+residual_logits
        dist=Categorical(logits=factor_logits)
        if actions is None:
            factors=factor_logits.argmax(-1) if deterministic else dist.sample()
            factors=torch.where(active,factors,torch.full_like(factors,2))
            actions=torch.where(roi,factors[:,0,None],factors[:,1,None])
        else:
            if actions.dtype!=torch.long or actions.shape!=(batch,N) or ((actions<0)|(actions>4)).any():raise ValueError('Invalid categorical actions')
            first=masks.to(torch.int64).argmax(-1)
            factors=actions.gather(1,first)
            factors=torch.where(active,factors,torch.full_like(factors,2))
            expected=torch.where(roi,factors[:,0,None],factors[:,1,None])
            if not torch.equal(actions,expected):raise ValueError('Actions are not coherent ROI/background factors; never replay independent-CTU rollouts')
        # Inactive factors are marginalized, not counted once per CTU. CTU maps
        # uniquely encode the active factors; no rounding/projection enters PPO.
        logp=(dist.log_prob(factors)*active).sum(-1)
        entropy=dist.entropy()*active
        logits=torch.where(roi[:,:,None],factor_logits[:,0,None,:],factor_logits[:,1,None,:])
        onehot=nn.functional.one_hot(actions,5).reshape(-1,NY,NX,5).permute(0,3,1,2).to(z.dtype)
        if self.state_version in D_STATES:
            z,pool=self._features(x,g,self.critic_spatial,self.critic_global)
        aux=self.auxiliary(torch.cat([z,onehot],1)).squeeze(1)
        value_residual=self.critic(pool).squeeze(-1);value_offset=self.value_budget_offset(g)
        return {'actions':actions,'log_prob':logp,'value':value_residual+value_offset,
          'value_residual':value_residual,'value_budget_offset':value_offset,
          'entropy_joint':entropy.sum(-1),'entropy_mean':entropy.sum(-1)/active.sum(-1).clamp_min(1),
          'logits':logits,'factor_logits':factor_logits,'base_factor_logits':base_logits,'residual_factor_logits':residual_logits,'factor_actions':factors,'active_factors':active,'aux_logits':aux}
    def act(self,x,g,deterministic=False):
        with torch.inference_mode():
            result=self.evaluate(torch.as_tensor(x).unsqueeze(0),torch.as_tensor(g).unsqueeze(0),deterministic=deterministic)
        return {k:v[0].cpu().numpy() for k,v in result.items()}

def state_dict_hash(weights):
    h=hashlib.sha256()
    for k,v in sorted(weights.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def model_hash(model):return state_dict_hash(model.state_dict())

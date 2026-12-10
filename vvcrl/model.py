import hashlib,io,copy,math
import torch
from torch import nn
from torch.distributions import Categorical
from .config import (NY,NX,N,QG_NY,QG_NX,QG_N,LEGACY_STATE,state_shape,D_STATES,REGION_STATES,
                     D2_NEUTRAL_STATE,D4_STATE,D5_STATE,D51_STATE,D51B_STATE,D7_STATE,D72_STATE,
                     is_d5,is_d51,is_d51b,is_d7,is_d72,BUDGET_VALUE_SCALE,
                     D5_BASE_BINS,D5_ROI_BINS,D5_BG_BINS,D51_ROI_BINS,D51_BG_BINS,D51_GAMMA_BINS,
                     D7_PBG_BINS,D7_PROI_BINS,D7_BG_THRESH,D7_ROI_THRESH,D72_BG_BINS,D72_PART_MODES,
                     uses_budget_offset,uses_disjoint_critic)

class ActorCritic(nn.Module):
    def __init__(self,state_version=LEGACY_STATE):
        super().__init__()
        self.state_version=state_version
        spatial_channels,global_channels=state_shape(state_version)
        if state_version==D5_STATE:
            self._init_d5(spatial_channels,global_channels)
            return
        if is_d72(state_version):
            self._init_d72(spatial_channels,global_channels)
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

    def _init_d72(self,spatial_channels,global_channels):
        """D7.2 3-head split-temporal Autoregressive Actor: (d_roi, d_bg) -> Joint 4-mode Partition.

        Eliminates redundant gamma head, adds d_bg=0 for high-rate/crowded scenes, exposes
        temporal_layer & is_reference to linear skip heads, and uses soft ordinal warm-start
        so skip heads can cleanly adapt across bitrates/scenes without MLP overfitting.
        """
        self.spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.global_net=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        ctx=32*2+64+spatial_channels*2+global_channels
        self.actor=nn.Sequential(nn.Linear(ctx,96),nn.Tanh())
        # Step 1: QP heads (lo: T0..2 ref, hi: T3..5)
        self.roi_head=nn.Linear(96,len(D51_ROI_BINS))
        self.bg_head=nn.Linear(96,len(D72_BG_BINS))
        self.roi_head_lo=nn.Linear(96,len(D51_ROI_BINS))
        self.bg_head_lo=nn.Linear(96,len(D72_BG_BINS))
        # Step 2: Autoregressive Joint 4-mode Partition head conditioned on (h, d_roi/4, d_bg/6)
        self.part_head=nn.Linear(98,len(D72_PART_MODES))
        self.part_head_lo=nn.Linear(98,len(D72_PART_MODES))
        for head in (self.roi_head,self.bg_head,self.roi_head_lo,self.bg_head_lo,self.part_head,self.part_head_lo):
            nn.init.orthogonal_(head.weight,gain=.02);nn.init.zeros_(head.bias)
        # Compact linear skips: f10 (lo+hi = 20) for QP, f12 (f10 + d_roi/4, d_bg/6; lo+hi = 24) for Partition
        self.skip_roi=nn.Linear(20,len(D51_ROI_BINS),bias=False)
        self.skip_bg=nn.Linear(20,len(D72_BG_BINS),bias=False)
        self.skip_part=nn.Linear(24,len(D72_PART_MODES),bias=False)
        with torch.no_grad():
            self.skip_roi.weight.zero_();self.skip_bg.weight.zero_();self.skip_part.weight.zero_()
            def _ordinal(bins,center,peak,slope):
                return torch.tensor([max(0.0,peak-slope*abs(b-center)) for b in bins],dtype=torch.float32)
            # Soft ordinal warm-start: starts at D7.1 operating point with gentle ~0.25-0.35 margin
            self.skip_roi.weight[:,0]=_ordinal(D51_ROI_BINS,-3,0.70,0.35)
            self.skip_bg.weight[:,0]=_ordinal(D72_BG_BINS,5,0.80,0.25)
            self.skip_part.weight[:,0]=torch.tensor([0.15,0.45,0.0,0.10],dtype=torch.float32)
            self.skip_roi.weight[:,10]=_ordinal(D51_ROI_BINS,0,0.80,0.35)
            self.skip_bg.weight[:,10]=_ordinal(D72_BG_BINS,6,0.90,0.25)
            self.skip_part.weight[:,12]=torch.tensor([0.15,0.0,0.45,0.0],dtype=torch.float32)
        # Disjoint Critic & action-conditioned QG64 Auxiliary retention head
        self.critic_spatial=nn.Sequential(
            nn.Conv2d(spatial_channels,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh(),
            nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.Tanh())
        self.critic_global=nn.Sequential(nn.Linear(global_channels,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.critic=nn.Sequential(nn.Linear(32+64,64),nn.Tanh(),nn.Linear(64,1))
        self.auxiliary=nn.Sequential(nn.Conv2d(98,32,1),nn.Tanh(),nn.Conv2d(32,1,1))
        self.register_buffer('_d51_roi',torch.tensor(D51_ROI_BINS,dtype=torch.float32),persistent=False)
        self.register_buffer('_d72_bg',torch.tensor(D72_BG_BINS,dtype=torch.float32),persistent=False)
        self.register_buffer('_d72_part_bg',torch.tensor([m[0] for m in D72_PART_MODES],dtype=torch.long),persistent=False)
        self.register_buffer('_d72_part_roi',torch.tensor([m[1] for m in D72_PART_MODES],dtype=torch.long),persistent=False)

    def actor_skip_parameters(self):
        if is_d72(self.state_version):
            return [p for m in (self.skip_roi,self.skip_bg,self.skip_part) for p in m.parameters()]
        return []

    def actor_trunk_parameters(self):
        if is_d72(self.state_version):
            return [p for m in (self.spatial,self.global_net,self.actor,
                                self.roi_head,self.bg_head,self.part_head,
                                self.roi_head_lo,self.bg_head_lo,self.part_head_lo) for p in m.parameters()]
        return self.actor_parameters()

    def actor_parameters(self):
        if is_d72(self.state_version):
            return self.actor_trunk_parameters()+self.actor_skip_parameters()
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

    def _evaluate_d72(self,x,g,actions=None,deterministic=False):
        sc,gc=state_shape(D72_STATE)
        if x.ndim!=4 or x.shape[1:]!=(sc,QG_NY,QG_NX) or g.shape!=(len(x),gc):raise ValueError('D7.2 state shape mismatch')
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
        m_lo=low_t_ref[:,None];m_hi=1.0-m_lo
        f10=torch.stack([torch.ones_like(low_t_ref),g[:,0],g[:,18],g[:,19],g[:,20],g[:,21],g[:,22],g[:,5],g[:,6],g[:,7]],dim=1)
        s_qp=torch.cat([m_lo*f10,m_hi*f10],dim=1)
        lr=m_lo*self.roi_head_lo(h)+m_hi*self.roi_head(h)+self.skip_roi(s_qp)
        lg=m_lo*self.bg_head_lo(h)+m_hi*self.bg_head(h)+self.skip_bg(s_qp)
        dr=Categorical(logits=lr);dg=Categorical(logits=lg)
        if actions is None:
            ir=lr.argmax(-1) if deterministic else dr.sample()
            ig=lg.argmax(-1) if deterministic else dg.sample()
        else:
            if actions.dtype!=torch.long or actions.shape!=(batch,3):raise ValueError('D7.2 requires (B, 3) integer factor actions')
            ir,ig,ipart=actions[:,0],actions[:,1],actions[:,2]
            if ((ir<0)|(ir>=len(D51_ROI_BINS))|(ig<0)|(ig>=len(D72_BG_BINS))|(ipart<0)|(ipart>=len(D72_PART_MODES))).any():
                raise ValueError('D7.2 factor action index out of range')
        d_roi_1d=self._d51_roi.to(x.device)[ir]
        d_bg_1d=self._d72_bg.to(x.device)[ig]
        qp_cond=torch.stack([d_roi_1d/4.0,d_bg_1d/6.0],dim=1)
        h_part=torch.cat([h,qp_cond],dim=1)
        f12=torch.cat([f10,qp_cond],dim=1)
        s_part=torch.cat([m_lo*f12,m_hi*f12],dim=1)
        lpart=m_lo*self.part_head_lo(h_part)+m_hi*self.part_head(h_part)+self.skip_part(s_part)
        dpart=Categorical(logits=lpart)
        if actions is None:
            ipart=lpart.argmax(-1) if deterministic else dpart.sample()
            actions=torch.stack([ir,ig,ipart],dim=-1)
        logp=dr.log_prob(ir)+dg.log_prob(ig)+dpart.log_prob(ipart)
        # Partition entropy is conditional on the sampled/replayed QP pair,
        # matching the requested three-head entropy regularizer (not an exact
        # enumeration of the autoregressive joint distribution entropy).
        ent_joint=dr.entropy()+dg.entropy()+dpart.entropy()
        d_roi=d_roi_1d[:,None,None];d_bg=d_bg_1d[:,None,None]
        deltas=torch.round(p_imp*d_roi+(1.0-p_imp)*d_bg).clamp(-4.0,6.0).to(torch.long).reshape(batch,QG_N)
        p_bg_val=self._d72_part_bg.to(x.device)[ipart][:,None,None]
        p_roi_val=self._d72_part_roi.to(x.device)[ipart][:,None,None]
        pm=torch.zeros((batch,QG_NY,QG_NX),dtype=torch.long,device=x.device)
        pm=torch.where(p_imp<D7_BG_THRESH,p_bg_val.expand_as(pm),pm)
        pm=torch.where(p_imp>=D7_ROI_THRESH,-p_roi_val.expand_as(pm),pm)
        part_modes=pm.reshape(batch,QG_N)
        cz,cpool=self._features(x,g,self.critic_spatial,self.critic_global)
        delta_map=(deltas.to(x.dtype)/6.0).reshape(batch,1,QG_NY,QG_NX)
        part_map=(part_modes.to(x.dtype)/2.0).reshape(batch,1,QG_NY,QG_NX)
        aux=self.auxiliary(torch.cat([cz,delta_map,part_map],dim=1)).squeeze(1)
        value_residual=self.critic(cpool).squeeze(-1);value_offset=self.value_budget_offset(g)
        return {
            'actions':actions,'deltas':deltas,'part_modes':part_modes,'log_prob':logp,'value':value_residual+value_offset,
            'value_residual':value_residual,'value_budget_offset':value_offset,
            'entropy_joint':ent_joint,'entropy_mean':ent_joint/3.0,
            'roi_logits':lr,'bg_logits':lg,'part_logits':lpart,
            'factor_actions':actions,'aux_logits':aux,
        }

    def evaluate(self,x,g,actions=None,deterministic=False):
        if self.state_version==D5_STATE:
            return self._evaluate_d5(x,g,actions,deterministic)
        if is_d72(self.state_version):
            return self._evaluate_d72(x,g,actions,deterministic)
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

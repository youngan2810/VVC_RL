import hashlib,io,copy
import torch
from torch import nn
from torch.distributions import Categorical
from .config import NY,NX,N,LEGACY_STATE,state_shape,D_STATES,REGION_STATES,D2_NEUTRAL_STATE,D4_STATE,D5_STATE,BUDGET_STATES,CRITIC_CONTEXT_SIZE,BUDGET_VALUE_SCALE,uses_prior,critic_prior_size,REFERENCE_BASELINES,BASELINE_MODES

class ActorCritic(nn.Module):
    def __init__(self,state_version=LEGACY_STATE,decision_interval=1,baseline_mode='frozen'):
        super().__init__()
        self.state_version=state_version
        if type(decision_interval) is not int or decision_interval not in (1,8) or (decision_interval!=1 and state_version!=D5_STATE):raise ValueError('Unsupported policy decision semantics')
        self.decision_interval=decision_interval
        if baseline_mode not in BASELINE_MODES or (baseline_mode!='frozen' and state_version!=D5_STATE):raise ValueError('Unsupported Critic prior')
        self.baseline_mode=baseline_mode
        spatial_channels,global_channels=state_shape(state_version)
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
        if state_version==D5_STATE:
            # Preserve seeded Actor AND initial legacy value exactly. New heads
            # are residuals; prefix information is task-only (CPU probe did not
            # support giving it to the bitrate predictor).
            with torch.random.fork_rng(devices=[]):
                self.critic_task_context=nn.Sequential(nn.Linear(context_size+CRITIC_CONTEXT_SIZE,64),nn.Tanh(),nn.Linear(64,1))
                self.critic_cost=nn.Sequential(nn.Linear(context_size,64),nn.Tanh(),nn.Linear(64,1))
                for head in (self.critic_task_context,self.critic_cost):
                    nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
            if uses_prior(baseline_mode):
                # Preserve all existing coefficients and RNG. The new learner-
                # only prior/cap inputs start at zero, Actor architecture unchanged.
                with torch.random.fork_rng(devices=[]):
                    for head in (self.critic_task_context,self.critic_cost):
                        extra=2 if head is self.critic_cost and baseline_mode in REFERENCE_BASELINES else 1
                        old=head[0];new=nn.Linear(old.in_features+extra,old.out_features)
                        with torch.no_grad():
                            new.weight.zero_();new.weight[:,:old.in_features].copy_(old.weight);new.bias.copy_(old.bias)
                        head[0]=new

    def actor_parameters(self):
        modules=[self.spatial,self.global_net,self.actor]
        if self.state_version in REGION_STATES:modules.append(self.region_heads)
        return [p for module in modules for p in module.parameters()]

    def critic_parameters(self):
        if self.state_version not in D_STATES:raise ValueError('Shared representation has no disjoint critic partition')
        modules=[self.critic_spatial,self.critic_global,self.critic,self.auxiliary]
        if self.state_version==D5_STATE:modules.extend((self.critic_task_context,self.critic_cost))
        return [p for module in modules for p in module.parameters()]

    def _features(self,x,g,spatial,global_net):
        z=spatial(x);global_z=global_net(g)
        joined=torch.cat([z,global_z[:,:,None,None].expand(-1,-1,NY,NX)],1)
        weights=x[:,7:8].clamp_min(1e-8);pooled=(z*weights).sum((2,3))/weights.sum((2,3))
        return joined,torch.cat([pooled,global_z],1)

    def features(self,x,g):
        sc,gc=state_shape(self.state_version)
        if x.ndim!=4 or x.shape[1:]!=(sc,NY,NX) or g.shape!=(len(x),gc):raise ValueError('State schema/model shape mismatch')
        return self._features(x,g,self.spatial,self.global_net)

    def value_budget_offset(self,g):
        """Known pre-action refund potential, in scaled reward units.

        D3 state already contains price/10 (14) and signed current budget
        pressure (18). Phi_t=-scale*price*max(pressure,0); V_shaped=U-Phi_t.
        U learns task-to-go plus terminal bitrate cost. No future action,
        anchor total, or terminal outcome is used. The terminal potential is
        zero via the existing done mask in GAE, never a next-episode offset.
        """
        if self.state_version not in BUDGET_STATES:return g.new_zeros(len(g))
        return (BUDGET_VALUE_SCALE*10*g[:,14]*g[:,18].clamp_min(0)).detach()
    def auxiliary_logits(self,x,g,actions):
        sc,gc=state_shape(self.state_version)
        if x.shape[1:]!=(sc,NY,NX) or g.shape!=(len(x),gc) or actions.shape!=(len(x),N) or actions.dtype!=torch.long or ((actions<0)|(actions>4)).any():raise ValueError('Invalid per-picture auxiliary inputs')
        spatial=self.critic_spatial if self.state_version in D_STATES else self.spatial
        global_net=self.critic_global if self.state_version in D_STATES else self.global_net
        z,_=self._features(x,g,spatial,global_net)
        onehot=nn.functional.one_hot(actions,5).reshape(-1,NY,NX,5).permute(0,3,1,2).to(z.dtype)
        return self.auxiliary(torch.cat([z,onehot],1)).squeeze(1)

    def evaluate(self,x,g,actions=None,deterministic=False,*,critic_context=None,actor_only=False,factor_actions=None,critic_prior=None):
        z,pool=self.features(x,g);batch=len(x)
        roi=(x[:,0]>0).reshape(batch,N)
        masks=torch.stack([roi,~roi],1)
        area=x[:,7].reshape(batch,N).clamp_min(1e-8)
        weights=masks.to(z.dtype)*area[:,None,:]
        present=masks.any(-1)
        active=torch.ones((batch,2),dtype=torch.bool,device=x.device) if self.decision_interval>1 else present
        raw=self.actor(z).reshape(batch,2,5,N)
        factor_logits=(raw*weights[:,:,None,:]).sum(-1)/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        if self.decision_interval>1:
            # An absent region has no spatial pool, but its latent action still
            # needs a causal distribution for possible later appearances.
            # Retain the existing learned intercept instead of erasing it into
            # five tied zeros (whose deterministic argmax would default to -2).
            factor_logits=torch.where(present[:,:,None],factor_logits,self.actor.bias.reshape(1,2,5))
        base_logits=factor_logits
        residual_logits=torch.zeros_like(base_logits)
        if self.state_version in REGION_STATES:
            def region_pool(v):
                return torch.einsum('bcn,bhn->bhc',v.reshape(batch,v.shape[1],N),weights)/weights.sum(-1,keepdim=True).clamp_min(1e-8)
            learned=region_pool(z[:,:32]).flatten(1)
            raw_context=region_pool(x).flatten(1)
            global_context=z[:,32:,0,0]
            fractions=weights.sum(-1)/area.sum(-1,keepdim=True)
            context=torch.cat([learned,global_context,raw_context,g,fractions,present.to(z.dtype)],1)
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
            if self.decision_interval>1:
                if factor_actions is None or factor_actions.shape!=(batch,2) or factor_actions.dtype!=torch.long or ((factor_actions<0)|(factor_actions>4)).any():raise ValueError('Grouped replay requires both sampled latent factors')
                factors=factor_actions
            else:factors=actions.gather(1,first)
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
        value_task=value_residual;value_cost=torch.zeros_like(value_residual)
        reference_cost=torch.zeros_like(value_residual)
        if self.state_version==D5_STATE:
            if actor_only:
                # Validation/Test needs only Actor. No GT requirement, and these
                # explicit placeholders are never accepted as training values.
                value_task=torch.zeros_like(value_residual);value_offset=torch.zeros_like(value_residual)
            else:
                if critic_context is None or critic_context.shape!=(batch,CRITIC_CONTEXT_SIZE) or not torch.isfinite(critic_context).all():raise ValueError('Training requires finite causal critic context')
                def critic_pool(v):
                    return torch.einsum('bcn,bhn->bhc',v.reshape(batch,v.shape[1],N),weights)/weights.sum(-1,keepdim=True).clamp_min(1e-8)
                context=torch.cat([critic_pool(z[:,:32]).flatten(1),z[:,32:,0,0],critic_pool(x).flatten(1),g,
                    weights.sum(-1)/area.sum(-1,keepdim=True),present.to(z.dtype)],1)
                task_context=torch.cat([context,critic_context.detach()],1);cost_context=context
                if uses_prior(self.baseline_mode):
                    if critic_prior is None or critic_prior.shape!=(batch,critic_prior_size(self.baseline_mode)) or not torch.isfinite(critic_prior).all() or (critic_prior[:,1]<0).any() or (critic_prior[:,2]<=0).any():raise ValueError('Training requires authenticated causal task/cost priors')
                    prior=critic_prior.detach()
                    task_context=torch.cat([task_context,prior[:,0:1]],1)
                    cost_context=torch.cat([cost_context,prior[:,2:]],1)
                    if self.baseline_mode in REFERENCE_BASELINES:
                        if (prior[:,3]<0).any():raise ValueError('Negative QPA reference cost')
                        reference_cost=BUDGET_VALUE_SCALE*prior[:,3]
                value_task=value_residual+self.critic_task_context(task_context).squeeze(-1)
                value_cost=self.critic_cost(cost_context).squeeze(-1)
                if uses_prior(self.baseline_mode):
                    # Prefix AP is not additive over time. The reference arm
                    # learns its use as a feature; legacy/isolated-cost arms
                    # retain the old extrapolation for a controlled ablation.
                    if self.baseline_mode!='reference':value_task=value_task+BUDGET_VALUE_SCALE*prior[:,0]
                    value_cost=value_cost+(reference_cost if self.baseline_mode in REFERENCE_BASELINES else BUDGET_VALUE_SCALE*prior[:,1])
            value_residual=value_task-(10*g[:,14]).detach()*value_cost
        return {'actions':actions,'log_prob':logp,'value':value_residual+value_offset,
          'value_residual':value_residual,'value_budget_offset':value_offset,
          'value_task':value_task,'value_cost':value_cost,'value_cost_residual':value_cost-reference_cost,'value_reference_cost':reference_cost,
          'entropy_joint':entropy.sum(-1),'entropy_mean':entropy.sum(-1)/active.sum(-1).clamp_min(1),
          'logits':logits,'factor_logits':factor_logits,'base_factor_logits':base_logits,'residual_factor_logits':residual_logits,'factor_actions':factors,'active_factors':active,'aux_logits':aux}
    def act(self,x,g,deterministic=False,*,critic_context=None,actor_only=False,critic_prior=None):
        actor_only=actor_only or (self.state_version==D5_STATE and deterministic and critic_context is None)
        with torch.inference_mode():
            result=self.evaluate(torch.as_tensor(x).unsqueeze(0),torch.as_tensor(g).unsqueeze(0),deterministic=deterministic,
                critic_context=None if critic_context is None else torch.as_tensor(critic_context).unsqueeze(0),actor_only=actor_only,
                critic_prior=None if critic_prior is None else torch.as_tensor(critic_prior).unsqueeze(0))
        return {k:v[0].cpu().numpy() for k,v in result.items()}

def state_dict_hash(weights):
    h=hashlib.sha256()
    for k,v in sorted(weights.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def model_hash(model):return state_dict_hash(model.state_dict())

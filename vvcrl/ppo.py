from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from .config import PPOConfig,D_STATES,ISOLATED_STATES,REGION_STATES,D4_STATE,D5_STATE,BUDGET_STATES,CRITIC_CONTEXT_SIZE,BUDGET_VALUE_SCALE,resolve_ppo_config,uses_prior,critic_prior_size,REFERENCE_BASELINES
from .rollout import picture_indices

def auxiliary_loss(model,batch,idx,out=None):
    if 'picture_x' not in batch:
        logits=out['aux_logits'] if out is not None else model.auxiliary_logits(torch.as_tensor(batch['x'][idx]),torch.as_tensor(batch['g'][idx]),torch.as_tensor(batch['actions'][idx],dtype=torch.long))
        target=torch.as_tensor(batch['aux_target'][idx]);weight=torch.as_tensor(batch['aux_weight'][idx])
    else:
        p=picture_indices(batch,idx)
        logits=model.auxiliary_logits(torch.as_tensor(batch['picture_x'][p]),torch.as_tensor(batch['picture_g'][p]),torch.as_tensor(batch['picture_actions'][p],dtype=torch.long))
        target=torch.as_tensor(batch['picture_aux_target'][p]);weight=torch.as_tensor(batch['picture_aux_weight'][p])
    return (nn_bce(logits,target)*weight).sum()/weight.sum().clamp_min(1)


def gae(rewards,values,terminated,gamma=1.,lam=.95,last_value=0.):
    r=np.asarray(rewards,np.float32);v=np.asarray(values,np.float32);d=np.asarray(terminated,bool)
    if r.ndim!=1 or not len(r) or r.shape!=v.shape or r.shape!=d.shape:raise ValueError('GAE shapes differ')
    if not np.isfinite(r).all() or not np.isfinite(v).all() or not np.isfinite([gamma,lam,last_value]).all():raise ValueError('Nonfinite GAE input')
    flags=np.asarray(terminated)
    if flags.dtype.kind not in 'biu' or not np.isin(flags,[0,1]).all():raise ValueError('Invalid GAE terminal flags')
    if not 0<=gamma<=1 or not 0<=lam<=1:raise ValueError('Invalid GAE discount or lambda')
    if lam==1.:
        # Complete-clip PPO: compute reward-to-go directly. Telescoping TD
        # residuals is mathematically equivalent but needlessly cancels large
        # intermediate shaped values, especially D4's known budget refund.
        # The return target must not depend on intermediate Critic predictions.
        returns=np.empty(len(r),np.float64);carry=float(last_value)
        for t in reversed(range(len(r))):
            carry=float(r[t])+gamma*carry*(not d[t]);returns[t]=carry
        adv=returns-v.astype(np.float64)
        bound=np.finfo(np.float32).max
        if not np.isfinite(adv).all() or not np.isfinite(returns).all() or (abs(adv)>bound).any() or (abs(returns)>bound).any():raise ValueError('Nonfinite GAE result')
        return adv.astype(np.float32),returns.astype(np.float32)
    adv=np.zeros_like(r);carry=0.
    for t in reversed(range(len(r))):
        next_v=last_value if t==len(r)-1 else v[t+1];nonterminal=1-float(d[t])
        delta=r[t]+gamma*next_v*nonterminal-v[t]
        carry=delta+gamma*lam*nonterminal*carry;adv[t]=carry
    returns=adv+v
    if not np.isfinite(adv).all() or not np.isfinite(returns).all():raise ValueError('Nonfinite GAE result')
    return adv,returns

def joint_diagnostics(out,advantage=None):
    """Observed joint decisions, not counterfactual action values.

    Report the 25 pairs only when both regions exist. One-region pictures
    remain in per-head diagnostics; their inactive no-op is not a decision.
    Conditional advantages are confounded by state/trajectory and must never
    be used as an action-ranking target or a policy-diversity reward.
    """
    active=out['active_factors'].detach().cpu().numpy().astype(bool)
    selection=active.all(1);n=int(selection.sum())
    result={'both_active_frames':n,'single_active_frames':int((active.sum(1)==1).sum()),
            'deltas':[-2,-1,0,1,2],'sampled_counts':None,'argmax_counts':None,
            'mean_probabilities':None,'std_probabilities_across_states':None,
            'mean_advantage_by_sampled_pair':None,
            'constant_pair_from_mean_probabilities':None,'constant_pair_argmax_agreement':None,
            'adaptation_proven':False,
            'scope':'Observed both-active states; conditional advantage is not causal Q(s,a).'}
    if not n:return result
    p=out['factor_logits'].softmax(-1).detach().cpu().numpy()[selection]
    a=out['factor_actions'].detach().cpu().numpy()[selection]
    joint=p[:,0,:,None]*p[:,1,None,:]
    index=a[:,0]*5+a[:,1];mode=p.argmax(-1)
    counts=np.bincount(index,minlength=25)
    result.update(sampled_counts=counts.reshape(5,5).tolist(),
        argmax_counts=np.bincount(mode[:,0]*5+mode[:,1],minlength=25).reshape(5,5).tolist(),
        mean_probabilities=joint.mean(0).tolist(),std_probabilities_across_states=joint.std(0).tolist())
    constant=p.mean(0).argmax(-1)
    result.update(constant_pair_from_mean_probabilities=(constant-2).tolist(),
        constant_pair_argmax_agreement=float((mode==constant).all(1).mean()))
    if advantage is not None:
        adv=np.asarray(advantage)
        if adv.shape!=(len(active),) or not np.isfinite(adv).all():raise ValueError('Invalid joint diagnostic advantage')
        sums=np.bincount(index,weights=adv[selection],minlength=25)
        result['mean_advantage_by_sampled_pair']=[[float(sums[i*5+j]/counts[i*5+j]) if counts[i*5+j] else None for j in range(5)] for i in range(5)]
    return result

def head_diagnostics(out):
    """Per-head pre-update on-policy behavior; categorical order is -2..+2.

    Variation across observed states is diagnostic, not proof of causal
    state dependence. Inactive ROI/background factors are excluded.
    """
    result={}
    probabilities=out['factor_logits'].softmax(-1).detach().cpu().numpy()
    active=out['active_factors'].detach().cpu().numpy().astype(bool)
    executed=out['factor_actions'].detach().cpu().numpy()
    for i,name in enumerate(('roi','background')):
        selection=active[:,i]
        if not selection.any():
            result[name]={'active_frames':0,'mean_probabilities':None,'std_probabilities_across_states':None,
                          'argmax_fraction':None,'sampled_fraction':None,'mean_l1_probability_deviation':None}
            continue
        p=probabilities[selection,i,:]
        chosen=executed[selection,i]
        mean=p.mean(axis=0)
        result[name]={'active_frames':int(selection.sum()),
            'mean_probabilities':mean.tolist(),
            'std_probabilities_across_states':p.std(axis=0).tolist(),
            'argmax_fraction':(np.bincount(p.argmax(axis=1),minlength=5)/len(p)).tolist(),
            'sampled_fraction':(np.bincount(chosen,minlength=5)/len(chosen)).tolist(),
            'mean_l1_probability_deviation':float(np.abs(p-mean).sum(axis=1).mean())}
    return result

def policy_state_diagnostics(model,batch):
    """Read-only assessment of policy behavior on the supplied stored states."""
    with torch.no_grad():
        x=torch.as_tensor(batch['x'],dtype=torch.float32)
        g=torch.as_tensor(batch['g'],dtype=torch.float32)
        actions=torch.as_tensor(batch['actions'],dtype=torch.long)
        out=model.evaluate(x,g,actions,actor_only=model.state_version==D5_STATE,factor_actions=torch.as_tensor(batch['factor_actions'],dtype=torch.long) if 'factor_actions' in batch else None)
        return {**head_diagnostics(out),'joint':joint_diagnostics(out)}

def diagnostic_groups(model):
    groups={'actor_spatial':model.spatial,'actor_global':model.global_net,'original_head':model.actor,
            'critic_spatial':model.critic_spatial,'critic_global':model.critic_global,
            'value_head':model.critic,'auxiliary':model.auxiliary}
    if model.state_version in REGION_STATES:
        groups.update(roi_residual=model.region_heads[0],bg_residual=model.region_heads[1])
    if model.state_version==D5_STATE:groups.update(critic_task_context=model.critic_task_context,critic_cost=model.critic_cost)
    return {k:list(v.parameters()) for k,v in groups.items()}

def norm_of(grads):
    return sum(float(g.detach().square().sum()) for g in grads if g is not None)**.5

def residual_mechanics_ok(model,stats):
    """Check policy-loss signal and parameter change, not useful learning."""
    if model.state_version not in REGION_STATES:return True
    for name,region in (('roi_residual','roi'),('bg_residual','background')):
        if stats['learning_diagnostics']['head_behavior_before_update'][region]['active_frames']:
            if not (stats['module_diagnostics'][name]['policy_loss_grad_norm_mean']>0 and
                    stats['module_diagnostics'][name]['parameter_max_change']>0):return False
    return True

class PPO:
    def __init__(self,model,config=None):
        config=resolve_ppo_config(model.state_version,config);self.model,self.config=model,config
        if model.decision_interval!=config.decision_interval or model.baseline_mode!=config.baseline_mode:raise ValueError('Model/PPO decision semantics differ')
        if model.state_version in BUDGET_STATES and config.reward_scale!=BUDGET_VALUE_SCALE:raise ValueError('Analytic value requires reward_scale=100')
        self.isolated=model.state_version in ISOLATED_STATES
        if model.state_version in D_STATES:
            ap,cp=model.actor_parameters(),model.critic_parameters()
            if set(map(id,ap)) & set(map(id,cp)) or set(map(id,ap+cp))!=set(map(id,model.parameters())):
                raise ValueError('Actor/critic parameter partition is not disjoint and exhaustive')
        # Separate Adam parameter groups have independent per-parameter moments.
        # D1 retains the original joint clipping to isolate representation;
        # D1-isolated and later variants use separate clipping budgets.
        params=[{'params':ap,'name':'actor'},{'params':cp,'name':'critic'}] if self.isolated else model.parameters()
        self.optimizer=torch.optim.Adam(params,lr=config.learning_rate)
    def update(self,batch,diagnostics_path=None):
        c=self.config;m=self.model
        done_flags=np.asarray(batch['done'])
        if done_flags.ndim!=1 or done_flags.size<2 or done_flags.dtype.kind not in 'biu' or not np.isin(done_flags,[0,1]).all() or not done_flags[-1]:raise ValueError('Update requires complete finite clips')
        n=len(done_flags)
        grouped=c.decision_interval>1
        if uses_prior(c.baseline_mode) and ('critic_prior' not in batch or batch['critic_prior'].shape!=(n,critic_prior_size(c.baseline_mode)) or not np.isfinite(batch['critic_prior']).all()):raise ValueError('Causal baseline evidence missing')
        if grouped and ('factor_actions' not in batch or batch['factor_actions'].shape!=(n,2)):raise ValueError('Grouped latent decisions missing')
        if grouped:
            from .rollout import validate_group
            ends=np.flatnonzero(done_flags)+1;starts=np.r_[0,ends[:-1]];picture_offset=0
            for start,end in zip(starts,ends):
                count=int(np.sum(batch['picture_count'][start:end]));part={}
                for key,value in batch.items():
                    part[key]=value[picture_offset:picture_offset+count] if key.startswith('picture_') and key not in ('picture_count','picture_start') else value[start:end]
                part['picture_start']=part['picture_start']-picture_offset
                validate_group(part,count,c.decision_interval);picture_offset+=count
            if picture_offset!=len(batch['picture_x']):raise ValueError('Unassigned auxiliary pictures')
        for key in ('x','g','actions','log_prob','value','reward','aux_target','aux_weight'):
            arr=np.asarray(batch[key])
            if len(arr)!=n or not np.isfinite(arr).all():raise ValueError('Nonfinite or mismatched PPO rollout: '+key)
        for key in ('log_prob','value','reward'):
            if np.asarray(batch[key]).shape!=(n,):raise ValueError('PPO vector shape mismatch: '+key)
        if np.asarray(batch['aux_target']).shape!=(n,3,4) or np.asarray(batch['aux_weight']).shape!=(n,3,4) or (np.asarray(batch['aux_target'])<0).any() or (np.asarray(batch['aux_target'])>1).any() or (np.asarray(batch['aux_weight'])<0).any():raise ValueError('Invalid auxiliary target or weight')
        if np.asarray(batch['actions']).dtype.kind not in 'iu':raise ValueError('PPO requires original categorical integer indices, never rounded actions')
        x=torch.as_tensor(batch['x'],dtype=torch.float32);g=torch.as_tensor(batch['g'],dtype=torch.float32)
        a=torch.as_tensor(batch['actions'],dtype=torch.long);old_log=torch.as_tensor(batch['log_prob'],dtype=torch.float32)
        adv,ret=gae(batch['reward'],batch['value'],batch['done'],c.gamma,c.gae_lambda)
        raw_advantage=adv.copy();raw_returns=ret.copy()
        old_values=np.asarray(batch['value'],dtype=np.float32)
        rewards=np.asarray(batch['reward'],dtype=np.float32)
        done=np.asarray(batch['done'],dtype=bool)
        next_values=np.concatenate((old_values[1:],np.zeros(1,dtype=np.float32)))
        td_error=rewards+c.gamma*next_values*(~done)-old_values
        variance=float(np.var(ret))
        learning={'ppo_config':asdict(c),
                  'advantage_raw_mean':float(np.mean(adv)),'advantage_raw_std':float(np.std(adv)),
                  'return_mean':float(np.mean(ret)),'return_std':float(np.std(ret)),
                  'td_error_mean':float(np.mean(td_error)),'td_error_std':float(np.std(td_error)),
                  'critic_explained_variance':(float(1-np.var(ret-old_values)/variance) if variance>1e-12 else None),
                  'terminal_total_reward_nonzero':int(np.count_nonzero(rewards[done]))}
        adv=torch.as_tensor(adv);ret=torch.as_tensor(ret)
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        if not torch.isfinite(adv).all() or not torch.isfinite(ret).all() or not np.isfinite(td_error).all() or not np.isfinite(variance):raise ValueError('Nonfinite PPO return/advantage')
        target=torch.as_tensor(batch['aux_target'],dtype=torch.float32);weight=torch.as_tensor(batch['aux_weight'],dtype=torch.float32)
        context=task_return=cost_return=None
        if m.state_version==D5_STATE:
            for key,shape in (('critic_context',(n,CRITIC_CONTEXT_SIZE)),('task_return',(n,)),('cost_return',(n,))):
                if key not in batch or np.asarray(batch[key]).shape!=shape or not np.isfinite(batch[key]).all():raise ValueError('Missing/invalid causal critic rollout: '+key)
            context=torch.as_tensor(batch['critic_context'],dtype=torch.float32)
            task_return=torch.as_tensor(batch['task_return'],dtype=torch.float32);cost_return=torch.as_tensor(batch['cost_return'],dtype=torch.float32)
            if (cost_return<0).any():raise ValueError('Negative terminal cost target')
            ends=np.flatnonzero(done)+1;starts=np.r_[0,ends[:-1]]
            for start,end in zip(starts,ends):
                if (task_return[start:end]!=task_return[start]).any() or (cost_return[start:end]!=cost_return[start]).any():raise ValueError('Task/cost targets must be complete-clip constants')
                if c.baseline_mode in REFERENCE_BASELINES:
                    fixed=batch['critic_prior'][start:end,3]
                    if (fixed<0).any() or not np.all(fixed==fixed[0]):raise ValueError('QPA reference cost must be a fixed nonnegative clip baseline')
        with torch.no_grad():
            replay=m.evaluate(x,g,a,critic_context=context,critic_prior=torch.as_tensor(batch['critic_prior'],dtype=torch.float32) if uses_prior(c.baseline_mode) else None,factor_actions=torch.as_tensor(batch['factor_actions'],dtype=torch.long) if grouped else None)
            replay_error=float((replay['log_prob']-old_log).abs().max())
            value_error=float((replay['value']-torch.as_tensor(batch['value'])).abs().max())
            learning['head_behavior_before_update']=head_diagnostics(replay)
            learning['joint_behavior_before_update']=joint_diagnostics(replay,raw_advantage)
            factor_probabilities=replay['factor_logits'].softmax(-1).cpu().numpy()
            factor_actions=replay['factor_actions'].cpu().numpy()
            factor_active=replay['active_factors'].cpu().numpy()
            value_offset=replay['value_budget_offset'].cpu().numpy()
            value_residual=replay['value_residual'].cpu().numpy()
        extra_signals={}
        if m.state_version in BUDGET_STATES:
            # References use this SAME sampled trajectory and frozen values.
            # Do not infer stochastic Q from deterministic intervention runs.
            mc_advantage,_=gae(rewards,old_values,done,c.gamma,1.)
            short_advantage,_=gae(rewards,old_values,done,c.gamma,.95)
            learning['credit_assignment']={
                'selected':'full_clip_return' if c.gae_lambda==1. else 'gae_lambda_0.95',
                'gamma':c.gamma,'lambda':c.gae_lambda,'complete_clips':int(done.sum()),
                'lambda095_advantage_std':float(short_advantage.std()),
                'full_return_advantage_std':float(mc_advantage.std()),
                'lambda095_full_return_sign_disagreement':float(np.mean(np.sign(short_advantage)!=np.sign(mc_advantage))),
                'interpretation':'Estimator sensitivity on sampled Train data; no useful-policy or causal-action claim.'}
            residual_returns=raw_returns-value_offset
            residual_variance=float(np.var(residual_returns))
            learning['value_decomposition']={
                'convention':'V_shaped=V_residual+scale*price*positive_pre_action_pressure',
                'budget_offset_mean':float(value_offset.mean()),'budget_offset_max':float(value_offset.max()),
                'residual_return_std':float(residual_returns.std()),
                'residual_explained_variance':float(1-np.var(residual_returns-value_residual)/residual_variance) if residual_variance>1e-12 else None,
                'gae_mc_sign_disagreement':float(np.mean(np.sign(raw_advantage)!=np.sign(mc_advantage))),
                'interpretation':'Estimator sensitivity only; MC is not a counterfactual Q-value or a learning-quality claim.'}
            extra_signals=dict(value_budget_offset=value_offset,value_residual=value_residual,
                returns_residual=residual_returns,advantage_monte_carlo=mc_advantage,
                advantage_gae095=short_advantage)
        if m.state_version==D5_STATE:
            expected=task_return-(10*g[:,14])*cost_return+torch.as_tensor(value_offset)
            if not torch.allclose(ret,expected,rtol=2e-5,atol=3e-5):raise ValueError('Task/cost/offset targets differ from the unchanged return')
            def explained(y,p):
                variance=float(y.var(unbiased=False))
                return float(1-(y-p).var(unbiased=False)/variance) if variance>1e-12 else None
            learning['task_cost_baseline']={'task_explained_variance':explained(task_return,replay['value_task']),
                'cost_explained_variance':explained(cost_return,replay['value_cost']),
                'task_MSE':float((task_return-replay['value_task']).square().mean()),
                'cost_MSE':float((cost_return-replay['value_cost']).square().mean()),
                'zero_task_MSE':float(task_return.square().mean()),'zero_cost_MSE':float(cost_return.square().mean()),
                'scope':'Pre-update current on-policy clips; not held-out predictor accuracy or useful-policy evidence'}
            extra_signals.update(task_return=task_return.numpy(),cost_return=cost_return.numpy(),
                value_task=replay['value_task'].numpy(),value_cost=replay['value_cost'].numpy())
        if not np.isfinite([replay_error,value_error]).all() or replay_error>2e-5 or value_error>2e-5:raise ValueError('Collector policy/value differs from optimizer before update')
        if uses_prior(c.baseline_mode):
            prior=torch.as_tensor(batch['critic_prior'],dtype=torch.float32)
            learning['causal_baseline']={'scope':'strictly completed paired AP prefix, known incurred cost and learned residual; no future RL outcome inputs',
                'task_prior_MSE':float((task_return-100*prior[:,0]).square().mean()),
                'cost_prior_MSE':float((cost_return-100*prior[:,1]).square().mean())}
            extra_signals.update(causal_task_prior=100*batch['critic_prior'][:,0],causal_cost_prior=100*batch['critic_prior'][:,1],constraint_ratio=batch['critic_prior'][:,2])
            if c.baseline_mode in REFERENCE_BASELINES:
                reference=100*prior[:,3]
                residual_target=cost_return-reference
                learning['reference_baseline']={'schema':'paired-QPA-cost-residual/1','task_prior':'feature-only' if c.baseline_mode=='reference' else 'additive-prefix-ablation',
                    'reference_cost_mean':float(reference.mean()),'cost_residual_target_mean':float(residual_target.mean()),
                    'cost_residual_target_min':float(residual_target.min()),'cost_residual_target_max':float(residual_target.max()),
                    'reference_only_cost_MSE':float(residual_target.square().mean()),
                    'learned_cost_residual_MSE':float((replay['value_cost_residual']-residual_target).square().mean()),
                    'scope':'same pre-update on-policy batch; not held-out accuracy or policy improvement'}
                extra_signals.update(reference_cost=reference.numpy(),cost_residual_target=residual_target.numpy(),value_cost_residual=replay['value_cost_residual'].numpy())
        if m.state_version==D5_STATE:
            # Exact decomposition of the first frozen joint policy gradient.
            # This is a diagnostic, never a per-clip centering transformation.
            probe=m.evaluate(x,g,a,critic_context=context,critic_prior=torch.as_tensor(batch['critic_prior'],dtype=torch.float32) if uses_prior(c.baseline_mode) else None,factor_actions=torch.as_tensor(batch['factor_actions'],dtype=torch.long) if grouped else None)
            ends=np.flatnonzero(done)+1;starts=np.r_[0,ends[:-1]];between=torch.empty_like(adv)
            for start,end in zip(starts,ends):between[start:end]=adv[start:end].mean()
            def vector(weights):
                gs=torch.autograd.grad(-(probe['log_prob']*weights).mean(),m.actor_parameters(),retain_graph=True,allow_unused=True)
                return torch.cat([(torch.zeros_like(p) if v is None else v).detach().flatten() for p,v in zip(m.actor_parameters(),gs)])
            all_grad=vector(adv);between_grad=vector(between);within_grad=vector(adv-between)
            learning['gradient_credit']={'between_norm':float(between_grad.norm()),'within_norm':float(within_grad.norm()),
                'sum_error':float((all_grad-between_grad-within_grad).abs().max()),'scope':'pre-update full-batch joint gradient; not historical Adam steps'}
            del probe
        before_actor=m.actor.weight.detach().clone();before_critic=m.critic[-1].weight.detach().clone();metrics=[];stopped=False
        groups=diagnostic_groups(m) if m.state_version in D_STATES else {}
        group_before={k:[p.detach().clone() for p in ps] for k,ps in groups.items()}
        group_metrics={k:[] for k in groups}
        policy_params=m.actor_parameters() if groups else list(m.actor.parameters())
        for epoch in range(c.epochs):
            for idx in torch.randperm(len(x)).split(c.minibatch//c.decision_interval):
                out=m.evaluate(x[idx],g[idx],a[idx],critic_context=None if context is None else context[idx],critic_prior=torch.as_tensor(batch['critic_prior'][idx.numpy()],dtype=torch.float32) if uses_prior(c.baseline_mode) else None,factor_actions=torch.as_tensor(batch['factor_actions'][idx.numpy()],dtype=torch.long) if grouped else None);log_ratio=out['log_prob']-old_log[idx];ratio=log_ratio.exp()
                kl=((ratio-1)-log_ratio).mean()
                if not torch.isfinite(kl):raise ValueError('Nonfinite PPO KL')
                if float(kl.detach())>c.target_kl:stopped=True;break
                policy=-torch.minimum(ratio*adv[idx],ratio.clamp(1-c.clip,1+c.clip)*adv[idx]).mean()
                if m.state_version==D5_STATE:
                    if c.baseline_mode in REFERENCE_BASELINES:
                        reference=100*torch.as_tensor(batch['critic_prior'][idx.numpy(),3],dtype=torch.float32)
                        cost_error=out['value_cost_residual']-(cost_return[idx]-reference)
                    else:cost_error=out['value_cost']-cost_return[idx]
                    value=.5*((out['value_task']-task_return[idx]).square().mean()+cost_error.square().mean())
                elif m.state_version==D4_STATE:
                    # Same value error, but make the neural target explicitly
                    # exclude the known refund. Actor uses the SAME selected
                    # shaped-return convention; no double refund/subtraction.
                    target_residual=ret[idx]-out['value_budget_offset']
                    value=.5*(out['value_residual']-target_residual).square().mean()
                else:value=.5*(out['value']-ret[idx]).square().mean()
                aux=auxiliary_loss(m,batch,idx.numpy(),out)
                entropy=out['entropy_mean'].mean()
                loss=policy+c.value_coef*value-c.entropy_coef*entropy+c.auxiliary_coef*aux
                if not torch.isfinite(loss):raise ValueError('Nonfinite PPO objective')
                policy_grads=torch.autograd.grad(policy,policy_params,retain_graph=True,allow_unused=True)
                pg=dict(zip(map(id,policy_params),policy_grads))
                policy_grad_norm=norm_of(pg.get(id(p)) for p in m.actor.parameters())
                # Measure entropy separately, before clipping; no optimizer mutation.
                eg={}
                if groups:
                    eg=dict(zip(map(id,policy_params),torch.autograd.grad(-c.entropy_coef*entropy,policy_params,retain_graph=True,allow_unused=True)))
                self.optimizer.zero_grad(set_to_none=True);loss.backward()
                for name,ps in groups.items():
                    group_metrics[name].append((norm_of(pg.get(id(p)) for p in ps),
                        norm_of(eg.get(id(p)) for p in ps),norm_of(p.grad for p in ps)))
                actor_grad=critic_grad=None
                if self.isolated:
                    actor_grad=float(torch.nn.utils.clip_grad_norm_(m.actor_parameters(),c.max_grad,error_if_nonfinite=True))
                    critic_grad=float(torch.nn.utils.clip_grad_norm_(m.critic_parameters(),c.max_grad,error_if_nonfinite=True))
                    grad=(actor_grad**2+critic_grad**2)**.5
                else:
                    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),c.max_grad,error_if_nonfinite=True)
                self.optimizer.step()
                if not np.isfinite(policy_grad_norm) or any(not torch.isfinite(p).all() for p in m.parameters()):raise ValueError('Nonfinite optimizer result')
                metrics.append({'policy_loss':float(policy.detach()),'value_loss':float(value.detach()),'aux_loss':float(aux.detach()),'entropy_mean':float(entropy.detach()),'approx_kl_joint':float(kl.detach()),
                  'clip_fraction':float(((ratio-1).abs()>c.clip).float().mean().detach()),'grad_norm':float(grad),'policy_head_gradient_norm':policy_grad_norm})
                if self.isolated:metrics[-1].update(actor_preclip_grad_norm=actor_grad,critic_preclip_grad_norm=critic_grad)
            if stopped:break
        if not metrics:raise ValueError('PPO made no optimizer steps')
        stats={k:float(np.mean([r[k] for r in metrics])) for k in metrics[0]}
        if m.state_version in D_STATES:
            stats['independent_gradient_clipping']=self.isolated
            stats['module_diagnostics']={name:{
                'policy_loss_grad_norm_mean':float(np.mean([r[0] for r in group_metrics[name]])),
                'weighted_entropy_grad_norm_mean':float(np.mean([r[1] for r in group_metrics[name]])),
                'total_preclip_grad_norm_mean':float(np.mean([r[2] for r in group_metrics[name]])),
                'parameter_max_change':max(float((p.detach()-old).abs().max()) for p,old in zip(ps,group_before[name]))
                } for name,ps in groups.items()}
        stats.update(optimizer_steps=len(metrics),early_stop=stopped,replay_logprob_error=replay_error,replay_value_error=value_error,
          actor_head_change=float((m.actor.weight-before_actor).abs().max().detach()),critic_head_change=float((m.critic[-1].weight-before_critic).abs().max().detach()),learning_diagnostics=learning)
        stats.update(decision_interval=c.decision_interval,policy_transitions=n,native_pictures=int(np.sum(batch['picture_count'])) if grouped else n,
            decision_minibatch=c.minibatch//c.decision_interval,critic_optimizer_steps=len(metrics),critic_optimizer_convention='persistent Adam; unchanged task/cost residual loss')
        if diagnostics_path is not None:
            path=Path(diagnostics_path);path.parent.mkdir(parents=True,exist_ok=True)
            # Saved in Kaggle run artifacts, never in the repository or Test split.
            np.savez_compressed(path,advantage_raw=raw_advantage,returns=raw_returns,
                td_error=td_error,reward=rewards,done=done,
                old_value=old_values,advantage_normalized=adv.cpu().numpy(),
                factor_probabilities=factor_probabilities,factor_actions=factor_actions,
                factor_active=factor_active,**extra_signals)
            stats['learning_diagnostics']['transition_signals_file']=path.name
        return stats

def nn_bce(logits,target):return torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')

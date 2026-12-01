"""Coding-order decisions, causal priors and picture-level auxiliary contracts."""
import copy,json,tempfile,unittest
from pathlib import Path
from dataclasses import replace,asdict
from unittest.mock import patch
import numpy as np
import torch
from vvcrl.config import D5_STATE,GT_REWARD,TRAINING_REWARD_PROTOCOL,Profile,PPOConfig,RewardConfig,digest,canonical,uses_prior,REFERENCE_BASELINES
from vvcrl.model import ActorCritic,model_hash
from vvcrl.ppo import PPO,gae,auxiliary_loss
from vvcrl.rollout import group_rollout,concatenate,validate_group
from vvcrl.train import save_checkpoint,load_checkpoint
from vvcrl.reward import RatePrices

torch.set_num_threads(1)

def config(interval=8,mode='causal',minibatch=8):
    return PPOConfig(gae_lambda=1.,clips_per_update=4,decision_interval=interval,baseline_mode=mode,minibatch=minibatch)

def batch_fixture(interval=8,pictures=32,mode='frozen'):
    torch.manual_seed(19);m=ActorCritic(D5_STATE,interval,mode);records=[]
    for clip in range(4):
        x=np.random.default_rng(clip).random((pictures,11,3,4),dtype=np.float32)
        x[:,7]=1;x[:,0,:,2:]=0
        # Latent ROI starts absent and appears later. BG also disappears/reappears.
        x[0,0]=0;x[8:10,0]=1
        g=np.zeros((pictures,20),np.float32);g[:,14]=.1;g[:,1]=np.arange(pictures)/pictures
        ctx=np.zeros((pictures,14),np.float32);ctx[:,0]=np.arange(pictures)/pictures
        priors=np.c_[np.linspace(0,.002,pictures),np.zeros(pictures),np.ones(pictures)].astype(np.float32)
        if mode in REFERENCE_BASELINES:priors=np.c_[priors,np.full(pictures,.003 if clip%2==0 else .0005,np.float32)]
        actions=[];log=[];value=[];factors=[]
        with torch.no_grad():
            for k in range(pictures):
                if k%interval==0:
                    out=m.evaluate(torch.tensor(x[k:k+1]),torch.tensor(g[k:k+1]),critic_context=torch.tensor(ctx[k:k+1]),critic_prior=torch.tensor(priors[k:k+1]) if uses_prior(mode) else None);held=out['factor_actions'][0].numpy();factors.append(held.copy())
                actions.append(np.where(x[k,0].reshape(-1)>0,held[0],held[1]))
                log.append(float(out['log_prob']) if k%interval==0 else 0.)
                value.append(float(out['value']) if k%interval==0 else 0.)
        task=float(clip-1)*.2;cost=float(clip==3)*.1;rewards=np.zeros(pictures,np.float32);rewards[-1]=task-cost
        done=np.zeros(pictures,bool);done[-1]=True
        r=dict(x=x,g=g,actions=np.asarray(actions,np.int64),log_prob=np.asarray(log,np.float32),value=np.asarray(value,np.float32),
            reward=rewards,done=done,aux_target=np.random.default_rng(clip+10).random((pictures,3,4),dtype=np.float32),
            aux_weight=np.ones((pictures,3,4),np.float32),critic_context=ctx,
            task_return=np.full(pictures,task,np.float32),cost_return=np.full(pictures,cost,np.float32))
        if uses_prior(mode):r['critic_prior']=priors
        records.append(group_rollout(r,np.asarray(factors),interval) if interval>1 else r)
    return m,concatenate(records),records

class GroupContracts(unittest.TestCase):
    def test_256_pictures_give_32_decisions_and_aux_keeps_256_labels(self):
        m,b,rr=batch_fixture(pictures=256)
        self.assertEqual(len(rr[0]['reward']),32);self.assertEqual(len(rr[0]['picture_aux_target']),256)
        self.assertEqual(len(b['done']),128);self.assertEqual(len(b['picture_x']),1024)
        self.assertEqual(b['picture_start'][32],256)

    def test_partial_last_group_terminal_and_mc_conservation(self):
        m,b,rr=batch_fixture(pictures=10)
        for r in rr:
            np.testing.assert_array_equal(r['picture_count'],[8,2]);np.testing.assert_array_equal(r['done'],[False,True])
            a,ret=gae(r['reward'],r['value'],r['done'],1.,1.)
            np.testing.assert_allclose(ret,r['task_return']-r['cost_return'],atol=2e-6)
            self.assertTrue(validate_group(r,10,8))
        self.assertEqual(b['done'].sum(),4)

    def test_group_reward_keeps_intermediate_budget_refunds_and_final_correction(self):
        _,_,rr=batch_fixture(interval=1,pictures=10)
        raw=rr[0];raw['reward']=np.array([-3,1,0,-2,2,0,0,1,4,-1],np.float32)
        # Literal categorical pair matches the original per-picture route.
        raw['actions'][:]=2
        grouped=group_rollout(raw,np.full((2,2),2,np.int64),8)
        np.testing.assert_array_equal(grouped['reward'],[-1,3])
        _,returns=gae(grouped['reward'],grouped['value'],grouped['done'],1.,1.)
        np.testing.assert_allclose(returns,[2,3],atol=1e-6)

    def test_group_gae_does_not_double_count_analytic_budget_offset(self):
        m,_,records=batch_fixture()
        for r in records:
            pressure=np.linspace(0,.2,len(r['picture_g']),dtype=np.float32)
            r['picture_g'][:,18]=pressure;r['g']=r['picture_g'][r['picture_start']].copy()
            offset=100*10*r['picture_g'][:,14]*pressure
            rewards=offset-np.r_[offset[1:],np.float32(0)]
            rewards[-1]+=r['task_return'][0]-10*r['g'][0,14]*r['cost_return'][0]
            r['reward']=np.array([rewards[s:s+c].astype(np.float64).sum() for s,c in zip(r['picture_start'],r['picture_count'])],np.float32)
            with torch.no_grad():
                out=m.evaluate(torch.tensor(r['x']),torch.tensor(r['g']),torch.tensor(r['actions']),critic_context=torch.tensor(r['critic_context']),factor_actions=torch.tensor(r['factor_actions']))
            r['value']=out['value'].numpy();r['log_prob']=out['log_prob'].numpy()
            _,returns=gae(r['reward'],r['value'],r['done'],1.,1.)
            expected=r['task_return']-10*r['g'][:,14]*r['cost_return']+offset[r['picture_start']]
            np.testing.assert_allclose(returns,expected,atol=2e-6)
        PPO(m,config(mode='frozen')).update(concatenate(records))

    def test_absent_factor_sampled_once_and_replay_uses_latent_decision(self):
        m,b,rr=batch_fixture()
        r=rr[0];self.assertFalse((r['x'][0,0]>0).any());f=torch.tensor(r['factor_actions'],dtype=torch.long)
        out=m.evaluate(torch.tensor(r['x']),torch.tensor(r['g']),torch.tensor(r['actions']),critic_context=torch.tensor(r['critic_context']),factor_actions=f)
        self.assertTrue(out['active_factors'].all())
        dist=torch.distributions.Categorical(logits=out['factor_logits'])
        torch.testing.assert_close(out['log_prob'],dist.log_prob(f).sum(-1))
        np.testing.assert_allclose(out['log_prob'].detach(),r['log_prob'],atol=2e-6)
        self.assertTrue(np.array_equal(r['picture_actions'][4],np.where(r['picture_x'][4,0].reshape(-1)>0,r['factor_actions'][0,0],r['factor_actions'][0,1])))
        with self.assertRaises(ValueError):m.evaluate(torch.tensor(r['x']),torch.tensor(r['g']),torch.tensor(r['actions']),critic_context=torch.tensor(r['critic_context']))

    def test_interval_one_marginalizes_absent_head(self):
        m,b,rr=batch_fixture(interval=1);r=rr[0]
        out=m.evaluate(torch.tensor(r['x']),torch.tensor(r['g']),torch.tensor(r['actions']),critic_context=torch.tensor(r['critic_context']))
        self.assertFalse(out['active_factors'][0,0]);self.assertEqual(int(out['factor_actions'][0,0]),2)
        np.testing.assert_allclose(out['log_prob'].detach(),r['log_prob'],atol=2e-6)

    def test_absent_group_region_retains_existing_intercept_not_argmax_tie(self):
        m,_,rr=batch_fixture();r=rr[0]
        out=m.evaluate(torch.tensor(r['x'][:1]),torch.tensor(r['g'][:1]),deterministic=True,actor_only=True)
        self.assertFalse((r['x'][0,0]>0).any())
        self.assertEqual(int(out['factor_actions'][0,0]),2)
        torch.testing.assert_close(out['base_factor_logits'][0,0],m.actor.bias.reshape(2,5)[0],atol=0,rtol=0)

    def test_invalid_aux_picture_and_changed_mapping_rejected(self):
        m,b,rr=batch_fixture();r=copy.deepcopy(rr[0]);r['picture_aux_target'][3,0,0]=2
        with self.assertRaises(ValueError):validate_group(r,32,8)
        r=copy.deepcopy(rr[0]);r['picture_actions'][3,0]=(r['picture_actions'][3,0]+1)%5
        with self.assertRaises(ValueError):validate_group(r,32,8)

    def test_auxiliary_loss_is_per_picture_not_group_start(self):
        m,b,rr=batch_fixture();idx=np.arange(len(b['done']))
        actual=auxiliary_loss(m,b,idx)
        logits=m.auxiliary_logits(torch.tensor(b['picture_x']),torch.tensor(b['picture_g']),torch.tensor(b['picture_actions']))
        expected=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(b['picture_aux_target']))
        torch.testing.assert_close(actual,expected)

    def test_causal_prior_has_no_actor_or_task_to_cost_gradient_path(self):
        m,b,rr=batch_fixture(mode='causal');r=rr[0]
        x=torch.tensor(r['x']);g=torch.tensor(r['g']);a=torch.tensor(r['actions']);f=torch.tensor(r['factor_actions']);ctx=torch.tensor(r['critic_context']);prior=torch.tensor(r['critic_prior'])
        first=m.evaluate(x,g,a,critic_context=ctx,critic_prior=prior,factor_actions=f)
        changed=prior.clone();changed[:,0]+=.2
        second=m.evaluate(x,g,a,critic_context=ctx,critic_prior=changed,factor_actions=f)
        torch.testing.assert_close(first['log_prob'],second['log_prob'],atol=0,rtol=0)
        torch.testing.assert_close(first['value_cost'],second['value_cost'],atol=0,rtol=0)
        torch.testing.assert_close(second['value_task']-first['value_task'],torch.full_like(first['value_task'],20.),atol=2e-6,rtol=0)
        gradients=torch.autograd.grad(second['value'].sum(),m.actor_parameters(),allow_unused=True)
        self.assertTrue(all(v is None or torch.count_nonzero(v)==0 for v in gradients))
        with self.assertRaises(ValueError):m.evaluate(x,g,a,critic_context=ctx,factor_actions=f)

    def test_estimator_ablation_preserves_seeded_actor_and_rng(self):
        torch.manual_seed(719);old=ActorCritic(D5_STATE,1,'frozen');rng=torch.get_rng_state()
        torch.manual_seed(719);new=ActorCritic(D5_STATE,8,'causal')
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for a,b in zip(old.actor_parameters(),new.actor_parameters()):
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_matched_state_baseline_is_independent_of_current_joint_action(self):
        m,_,rr=batch_fixture(mode='causal');r=rr[0]
        x=torch.tensor(r['x'][1:2]).repeat(25,1,1,1);g=torch.tensor(r['g'][1:2]).repeat(25,1)
        ctx=torch.tensor(r['critic_context'][1:2]).repeat(25,1);prior=torch.tensor(r['critic_prior'][1:2]).repeat(25,1)
        factors=torch.cartesian_prod(torch.arange(5),torch.arange(5))
        roi=x[:,0].reshape(25,12)>0;actions=torch.where(roi,factors[:,0,None],factors[:,1,None])
        out=m.evaluate(x,g,actions,critic_context=ctx,critic_prior=prior,factor_actions=factors)
        torch.testing.assert_close(out['value'],out['value'][:1].expand(25),atol=1e-6,rtol=0)
        probability=out['log_prob'].detach().exp()
        torch.testing.assert_close(probability.sum(),torch.tensor(1.),atol=1e-6,rtol=0)
        # Enumerate all 25 outcomes to check the conditional score identity;
        # only score gradients flow, not the detached pre-action baseline.
        loss=(probability*out['value'].detach()*out['log_prob']).sum()
        gradients=torch.autograd.grad(loss,m.actor_parameters(),allow_unused=True)
        self.assertLess(max(float(v.abs().max()) for v in gradients if v is not None),2e-6)

    def test_prefix_prior_is_strictly_completed_and_cost_is_known_lower_bound(self):
        from vvcrl.state import CausalTaskContext
        c=CausalTaskContext(64,paired_ap=True)
        np.testing.assert_array_equal(c.prior(0,0,1000,900),np.array([0,0,.9],np.float32))
        with self.assertRaises(ValueError):c.prior(1,0,1000,900)
        for k in range(32):
            c.advance(k,k,[[0,0,20,20]],[[0,0,20,20,.9]],[])
        prior=c.prior(32,950,1000,900)
        self.assertGreater(prior[0],0);self.assertAlmostEqual(float(prior[1]),.05)
        self.assertEqual(len(c.ap_gt),32)
        # A current/future label cannot be read through the prior API.
        with self.assertRaises(ValueError):c.prior(33,950,1000,900)

    def test_real_update_and_checkpoint_resume_for_both_intervals_and_estimators(self):
        for interval in (1,8):
            for mode in ('frozen','causal'):
                with self.subTest(interval=interval,mode=mode),tempfile.TemporaryDirectory() as d:
                    m,b,rr=batch_fixture(interval,mode=mode);cfg=config(interval,mode);ppo=PPO(m,cfg);before=model_hash(m)
                    stats=ppo.update(b,Path(d)/'signals.npz')
                    self.assertNotEqual(before,model_hash(m));self.assertLess(stats['replay_logprob_error'],2e-5)
                    self.assertLess(stats['learning_diagnostics']['gradient_credit']['sum_error'],2e-5)
                    self.assertEqual(stats['optimizer_steps'],stats['critic_optimizer_steps'])
                    self.assertEqual(stats['optimizer_steps'],48)
                    self.assertGreater(stats['actor_head_change'],0);self.assertGreater(stats['critic_head_change'],0)
                    bind=dict(state_version=D5_STATE,ppo=asdict(cfg),reward=asdict(RewardConfig(GT_REWARD)),source_sha256='CPU_FIXTURE')
                    path=Path(d)/'latest.pt';save_checkpoint(path,m,ppo,RatePrices(),1,4,bind,None,19)
                    restored=ActorCritic(D5_STATE,interval,mode);rp=PPO(restored,cfg);load_checkpoint(path,restored,rp,bind)
                    self.assertEqual(model_hash(m),model_hash(restored))
                    # Fresh on-policy decisions after the first optimizer update.
                    # A resumed Adam must produce the same SECOND update, not
                    # merely reload the same weight tensors.
                    next_batch=copy.deepcopy(b)
                    with torch.no_grad():
                        draw=m.evaluate(torch.tensor(b['x']),torch.tensor(b['g']),critic_context=torch.tensor(b['critic_context']),critic_prior=torch.tensor(b['critic_prior']) if mode=='causal' else None)
                    for key in ('actions','log_prob','value'):
                        next_batch[key]=draw[key].numpy()
                    if interval>1:
                        next_batch['factor_actions']=draw['factor_actions'].numpy()
                        for j,(start,count) in enumerate(zip(b['picture_start'],b['picture_count'])):
                            roi=b['picture_x'][start:start+count,0].reshape(count,12)>0
                            next_batch['picture_actions'][start:start+count]=np.where(roi,next_batch['factor_actions'][j,0],next_batch['factor_actions'][j,1])
                    torch.manual_seed(82);ppo.update(next_batch)
                    torch.manual_seed(82);rp.update(next_batch)
                    self.assertEqual(model_hash(m),model_hash(restored))
                    wrong=replace(cfg,decision_interval=8 if interval==1 else 1)
                    with self.assertRaises(ValueError):load_checkpoint(path,ActorCritic(D5_STATE,wrong.decision_interval,mode),PPO(ActorCritic(D5_STATE,wrong.decision_interval,mode),wrong),bind)


class GroupEpisodeIntegration(unittest.TestCase):
    def test_real_episode_journal_and_loader_on_mock_native_boundary(self):
        self._episode_case('causal')

    def test_reference_episode_journal_and_loader_on_mock_native_boundary(self):
        for mode in REFERENCE_BASELINES:
            with self.subTest(mode=mode):self._episode_case(mode)

    def _episode_case(self,mode):
        from vvcrl.config import FB
        from vvcrl.episode import run_episode
        from vvcrl.collect import load_batches
        from vvcrl.policy_diagnostics import validation_policy_diagnostics
        class NativeFixture:
            applied=[]
            def __init__(self,encoder,source,folder,profile,rate,**kw):
                self.folder=Path(folder);self.folder.mkdir();(self.folder/'recon').mkdir();self.k=self.bits=0;self.frames=profile.frames
                for name in ('trace.csv','command.json','encoder.log','decoder.log'):(self.folder/name).write_text('MOCK_NATIVE_ONLY')
            def observation(self):return dict(schema='vvc-rl-online/1',k=self.k,poc=self.frames-1-self.k,bits_before=self.bits,width=480,height=320,ctu=128,qp=[30]*12,activity=[1]*12,slice_qp=30,temporal_layer=1,reference=True,slice_type=1)
            def step(self,d):
                NativeFixture.applied.append(np.asarray(d).copy());poc=self.frames-1-self.k;self.bits+=1000
                out=dict(k=self.k,poc=poc,bits=1000,bits_total=self.bits,winning_qp=(30+np.asarray(d).reshape(3,4)).tolist());self.k+=1
                return out,np.full(FB,512,np.uint16)
            def finish(self):
                p=self.folder/'stream.266';p.write_bytes(bytes(self.bits//8));return dict(bits=self.bits,actual_kbps=self.bits*30/self.frames/1000,bitstream_sha256=digest(p))
            def close(self):pass
        audit=dict(qg_mapping_verified=True,winning_coverage_verified=True,nonzero_requests_zeroed=0,effective_delta_histogram={'0':1})
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);n=256;source=root/'source.yuv'
            with source.open('wb') as f:f.truncate(FB*n)
            encoder=root/'encoder';encoder.write_bytes(b'CPU_FIXTURE')
            boxes=[[[0,0,64,64,.9]] for _ in range(n)]
            boxes[n-1]=[];boxes[n-17]=[[0,0,480,320,.9]]
            labels=[dict(image_id=p+1,video_id='fixture',poc=p,boxes=[[0,0,64,64]]) for p in range(0,n,6)]
            import hashlib
            gt=dict(protocol=TRAINING_REWARD_PROTOCOL,gt_sha256=hashlib.sha256(canonical(labels).encode()).hexdigest(),frames=labels)
            kwargs=dict(encoder=encoder,decoder=None,source=source,boxes=boxes,detector=lambda yuv:[[0,0,64,64,.9]],detector_identity={'CPU_FIXTURE':True},profile=Profile(),rate=120,reward_config=RewardConfig(GT_REWARD),training_gt=gt)
            m=ActorCritic(D5_STATE,8,mode)
            with torch.no_grad():
                # Residual context heads also define distributions for regions
                # absent at the start (their spatial pool is empty).
                m.actor.weight.zero_();m.actor.bias.zero_()
                m.region_heads[0][-1].bias[0]=80;m.region_heads[1][-1].bias[4]=80
            with patch('vvcrl.episode.NativeProcess',NativeFixture),patch('vvcrl.episode.verify_decode',return_value=True),patch('vvcrl.episode.audit_trace',return_value=audit),patch('vvcrl.data.validation_ap_prediction',return_value=[[0,0,64,64,.9]]):
                anchor,_=run_episode(folder=root/'anchor',deterministic=True,**kwargs)
                r,b=run_episode(folder=root/'policy',model=m,anchor=anchor,state_version=D5_STATE,deterministic=False,**kwargs)
            self.assertEqual(len(b['done']),32);self.assertEqual(r['policy_transitions'],32)
            self.assertEqual(len(b['picture_aux_target']),256);self.assertEqual(r['decision_interval'],8)
            result=dict(folder=str(root/'policy'),result=r,video='fixture')
            loaded=load_batches([result],expected_split='train',state_version=D5_STATE,expected_model=model_hash(m),decision_interval=8)
            with self.assertRaisesRegex(ValueError,'baseline semantics'):
                load_batches([result],baseline_mode='reference' if mode!='reference' else 'causal')
            np.testing.assert_array_equal(loaded['actions'],b['actions'])
            self.assertAlmostEqual(float(b['reward'].sum()),r['raw_return']*100,places=5)
            frames=json.loads((root/'policy/frames.json').read_text())
            self.assertEqual(sum(row['decision_start'] for row in frames),32)
            self.assertIsNone(frames[1]['log_probability'])
            self.assertEqual(frames[0]['held_factor_actions'],frames[4]['held_factor_actions'])
            self.assertEqual(b['factor_actions'][0,0],0) # ROI absent initially, sampled and later used.
            self.assertEqual(b['picture_actions'][4,0],0)
            self.assertEqual(b['picture_actions'][17,1],4) # BG absent at step16 but sampled there.

class ReferenceBaselineContracts(unittest.TestCase):
    def _out(self,m,r,prior=None):
        return m.evaluate(torch.tensor(r['x']),torch.tensor(r['g']),torch.tensor(r['actions']),
            factor_actions=torch.tensor(r['factor_actions']),critic_context=torch.tensor(r['critic_context']),
            critic_prior=torch.tensor(r['critic_prior'] if prior is None else prior))

    def test_seeded_actor_and_rng_unchanged_in_all_baseline_arms(self):
        models=[];states=[]
        for mode in ('causal',*REFERENCE_BASELINES):
            torch.manual_seed(721);m=ActorCritic(D5_STATE,8,mode);models.append(m);states.append(torch.get_rng_state().clone())
        for m,rng in zip(models[1:],states[1:]):
            self.assertTrue(torch.equal(states[0],rng))
            for p,q in zip(models[0].actor_parameters(),m.actor_parameters()):self.assertTrue(torch.equal(p,q))

    def test_reference_cost_reconstruction_and_prior_never_change_actor(self):
        for mode in REFERENCE_BASELINES:
            m,_,rr=batch_fixture(mode=mode);r=rr[0];out=self._out(m,r)
            changed=r['critic_prior'].copy();changed[:,0]+=1;changed[:,3]+=.02
            other=self._out(m,r,changed)
            self.assertTrue(torch.equal(out['log_prob'],other['log_prob']))
            self.assertTrue(torch.equal(out['factor_logits'],other['factor_logits']))
            torch.testing.assert_close(other['value_cost']-out['value_cost'],torch.full_like(out['value_cost'],2.))
            if mode=='reference':torch.testing.assert_close(other['value_task'],out['value_task'])
            else:torch.testing.assert_close(other['value_task']-out['value_task'],torch.full_like(out['value_task'],100.))
            torch.testing.assert_close(out['value'],out['value_task']-10*torch.tensor(r['g'][:,14])*out['value_cost']+out['value_budget_offset'])

    def test_cost_target_can_be_negative_and_update_uses_real_reward(self):
        for mode in REFERENCE_BASELINES:
            m,b,rr=batch_fixture(mode=mode);before=[p.detach().clone() for p in m.actor_parameters()]
            target=b['cost_return']-100*b['critic_prior'][:,3]
            self.assertTrue((target<0).any() and (target>0).any())
            stats=PPO(m,config(mode=mode)).update(b)
            self.assertLess(stats['learning_diagnostics']['reference_baseline']['cost_residual_target_min'],0)
            self.assertGreater(stats['learning_diagnostics']['reference_baseline']['cost_residual_target_max'],0)
            self.assertLess(stats['replay_logprob_error'],2e-5)
            self.assertGreater(stats['policy_head_gradient_norm'],0)
            self.assertTrue(any(not torch.equal(p,q) for p,q in zip(m.actor_parameters(),before)))

    def test_exact_joint_expected_gradient_is_invariant_to_reference_baseline(self):
        for mode in REFERENCE_BASELINES:
            m,_,records=batch_fixture(mode=mode);r=records[0]
            factors=torch.tensor([(i,j) for i in range(5) for j in range(5)],dtype=torch.long)
            x=torch.tensor(r['x'][:1]).repeat(25,1,1,1);g=torch.tensor(r['g'][:1]).repeat(25,1)
            roi=x[:,0].reshape(25,12)>0;actions=torch.where(roi,factors[:,0,None],factors[:,1,None])
            out=m.evaluate(x,g,actions,factor_actions=factors,critic_context=torch.tensor(r['critic_context'][:1]).repeat(25,1),critic_prior=torch.tensor(r['critic_prior'][:1]).repeat(25,1))
            self.assertLess(float((out['value']-out['value'][0]).abs().max().detach()),1e-6)
            p=out['log_prob'].detach().exp();utility=torch.sin(torch.arange(25,dtype=torch.float32))
            def grad(adv):
                values=torch.autograd.grad((p*adv.detach()*out['log_prob']).sum(),m.actor_parameters(),retain_graph=True,allow_unused=True)
                return torch.cat([(torch.zeros_like(q) if v is None else v).flatten() for q,v in zip(m.actor_parameters(),values)])
            torch.testing.assert_close(grad(utility),grad(utility-out['value']),atol=2e-6,rtol=2e-5)

    def test_critic_and_auxiliary_gradient_are_disjoint_from_actor(self):
        m,_,rr=batch_fixture(mode='reference');out=self._out(m,rr[0])
        loss=out['value_task'].square().mean()+out['value_cost_residual'].square().mean()+out['aux_logits'].square().mean()
        grads=torch.autograd.grad(loss,m.actor_parameters(),allow_unused=True)
        self.assertTrue(all(g is None or not g.any() for g in grads))

    def test_wrong_prior_schema_negative_or_time_varying_reference_rejected(self):
        m,b,rr=batch_fixture(mode='reference');r=rr[0]
        with self.assertRaises(ValueError):self._out(m,r,r['critic_prior'][:,:3])
        bad=r['critic_prior'].copy();bad[:,3]=-.01
        with self.assertRaises(ValueError):self._out(m,r,bad)
        b['critic_prior'][1,3]+=.01
        with self.assertRaisesRegex(ValueError,'fixed nonnegative'):PPO(m,config(mode='reference')).update(b)

    def test_reference_is_fixed_anchor_information_not_future_rl_outcome(self):
        from vvcrl.state import CausalTaskContext
        context=CausalTaskContext(256,paired_ap=True)
        prior=context.prior(0,0,160000,163200,reference_cost=.096)
        np.testing.assert_array_equal(prior,np.array([0,0,1.02,.096],np.float32))
        with self.assertRaises(ValueError):context.prior(1,0,160000,163200,reference_cost=.096)

    def test_checkpoint_roundtrip_and_baseline_mode_mismatch_rejected(self):
        for interval in (1,8):
            for mode in REFERENCE_BASELINES:
                m,b,_=batch_fixture(interval=interval,mode=mode);c=config(interval=interval,mode=mode);ppo=PPO(m,c);ppo.update(b)
                bind={'ppo':asdict(c),'state_version':D5_STATE}
                with tempfile.TemporaryDirectory() as d:
                    p=Path(d)/'latest.pt';save_checkpoint(p,m,ppo,RatePrices(),1,4,bind,None,19)
                    restored=ActorCritic(D5_STATE,interval,mode);load_checkpoint(p,restored,PPO(restored,c),bind)
                    self.assertEqual(model_hash(m),model_hash(restored))
                    other=ActorCritic(D5_STATE,interval,'causal')
                    with self.assertRaises(ValueError):load_checkpoint(p,other,PPO(other,config(interval=interval)),bind)

    def test_cost_centering_does_not_change_objective_or_offset_identity(self):
        # Exact task/cost decomposition, including QPA above cap and RL recovery.
        for reference_cost,actual_cost in ((9.6,9.2),(.8,0.),(0.,.4),(0.,0.)):
            for task,price,offset in ((.1,1.,0.),(-.3,2.,3.)):
                signed=actual_cost-reference_cost
                old=task-price*actual_cost+offset
                centered=task-price*(reference_cost+signed)+offset
                self.assertAlmostEqual(old,centered,places=12)

    def test_gate_binds_reference_schema_and_requires_reference_contract(self):
        from vvcrl.gates import binding,required_checks,write_gate,require_gate
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);binary=p/'binary';binary.write_bytes(b'CPU_FIXTURE')
            tools={k:binary for k in ('encoder','vanilla','decoder')}
            ref=binding(root,tools,Profile(),2,RewardConfig(GT_REWARD),config(mode='reference'),'mixed',D5_STATE)
            self.assertEqual(ref['baseline_estimator']['prior_channels'],4)
            self.assertIn('reference_baseline_contract',required_checks(ref))
            evidence=p/'proof.json';evidence.write_text('{}')
            checks={k:True for k in required_checks(ref)}
            write_gate(p,ref,checks,[evidence]);self.assertEqual(require_gate(p,ref)['status'],'PASS_READY_FOR_MINI')
            old=binding(root,tools,Profile(),2,RewardConfig(GT_REWARD),config(mode='causal'),'mixed',D5_STATE)
            with self.assertRaises(RuntimeError):require_gate(p,old)
            checks['reference_baseline_contract']=False
            write_gate(p,ref,checks,[evidence])
            with self.assertRaises(RuntimeError):require_gate(p,ref)

    def test_distribution_verifier_checks_interval_and_baseline_not_stale_config(self):
        import re
        from scripts.verify_notebook import verify_d_series
        actual=Path(__file__).resolve().parents[1]/'notebooks'
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'notebooks').mkdir()
            paths=list(actual.glob('VVC_RL_D_Series*.ipynb'));self.assertEqual(len(paths),4)
            for path in paths:
                nb=json.loads(path.read_text(encoding='utf8'))
                for c in nb['cells']:
                    c['source']=re.sub(r"EXPECTED_SOURCE_SHA256 = '[0-9a-f]{64}'","EXPECTED_SOURCE_SHA256 = '"+'0'*64+"'",''.join(c['source']))
                (root/'notebooks'/path.name).write_text(json.dumps(nb),encoding='utf8')
            with patch('scripts.verify_notebook.fingerprint',return_value='0'*64):
                self.assertEqual(verify_d_series(root),'0'*64)
                p=root/'notebooks'/paths[0].name;nb=json.loads(p.read_text(encoding='utf8'))
                for c in nb['cells']:c['source']=c['source'].replace("'--baseline-mode',BASELINE_MODE",'')
                p.write_text(json.dumps(nb),encoding='utf8')
                with self.assertRaisesRegex(ValueError,'CLI binding'):verify_d_series(root)

if __name__=='__main__':unittest.main()

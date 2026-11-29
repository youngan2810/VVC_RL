import json,tempfile,unittest,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
from vvcrl.config import D2_STATE,D3_STATE,D4_STATE,ONLINE_STATES,RewardConfig,COMBINED_REWARD,ONLINE_REWARD
from vvcrl.model import ActorCritic,model_hash
from vvcrl.ppo import PPO,residual_mechanics_ok,gae,joint_diagnostics
from vvcrl.config import PPOConfig,resolve_ppo_config,LEGACY_STATE,VALIDATION_SELECTION,RATES
from vvcrl.policy_diagnostics import validation_policy_diagnostics
from vvcrl.artifacts import export_run,import_run
from vvcrl.diagnose import rate_conditioned_fixed

class DiagnosticsTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(43)
    def batch(self,m):
        n=16;x=torch.rand(n,11,3,4);x[:,0]=0;x[:,0,0,0]=.5;x[:,7]=1
        g=torch.zeros(n,20 if m.state_version in ONLINE_STATES else 18);g[:,1]=torch.arange(n)%8/8;g[:,3]=g[:,1]*.8
        with torch.no_grad():o=m.evaluate(x,g)
        b={k:o[k].numpy() for k in ('actions','log_prob','value')}
        b.update(x=x.numpy(),g=g.numpy(),reward=np.linspace(-1,1,n,dtype=np.float32),done=np.array(([False]*7+[True])*2),aux_target=np.zeros((n,3,4),np.float32),aux_weight=np.ones((n,3,4),np.float32))
        return b
    def test_all_module_diagnostics(self):
        m=ActorCritic(D2_STATE);stats=PPO(m).update(self.batch(m));d=stats['module_diagnostics']
        self.assertEqual(set(d),{'actor_spatial','actor_global','original_head','critic_spatial','critic_global','value_head','auxiliary','roi_residual','bg_residual'})
        self.assertTrue(residual_mechanics_ok(m,stats))
        for key in ('critic_spatial','critic_global','value_head','auxiliary'):
            self.assertEqual(d[key]['policy_loss_grad_norm_mean'],0.)
            self.assertEqual(d[key]['weighted_entropy_grad_norm_mean'],0.)
        for key in ('roi_residual','bg_residual'):
            self.assertGreater(d[key]['parameter_max_change'],0.)
    def test_validation_probes_no_mutation(self):
        m=ActorCritic(D3_STATE);b=self.batch(m)
        rows=[dict(video='v',result=dict(split='val',rate=r,identity={'profile':{'frames':8}},coding_order=o)) for r,o in ((50,list(range(8))),(200,list(reversed(range(8)))))]
        before=model_hash(m);rng=torch.get_rng_state().clone()
        result=validation_policy_diagnostics(m,b,rows,RewardConfig(ONLINE_REWARD))
        self.assertEqual(before,model_hash(m));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(len(result['episodes']),2);self.assertEqual(len(result['observed_cross_rate_pairs']),1)
        self.assertEqual(result['observed_cross_rate_pairs'][0]['same_roi_mask_frames'],8)
        self.assertEqual(result['episodes'][0]['logit_decomposition']['roi']['residual_factor_logits']['centered_rms'],0.)
        json.dumps(result,allow_nan=False)
    def test_streaming_import_and_atomic_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=root/'run';src.mkdir();(src/'a').write_bytes(b'a'*2200000)
            pkg=export_run(src,root/'safe.zip')
            import_run(pkg,root/'restored');self.assertEqual((root/'restored/a').read_bytes(),(src/'a').read_bytes())
            corrupt=root/'bad.bin'
            with zipfile.ZipFile(corrupt,'w') as z:
                z.writestr('a',b'bad');z.writestr('EXPORT_MANIFEST.json',json.dumps({'schema':'vvc-rl-safe/1','files':{'a':'0'*64}}))
            with self.assertRaises(ValueError):import_run(corrupt,root/'failed')
            self.assertFalse((root/'failed').exists())

    def test_d4_diagnostics_do_not_change_policy_or_rng(self):
        m=ActorCritic(D4_STATE);b=self.batch(m);before=model_hash(m);rng=torch.get_rng_state().clone()
        rows=[dict(video='v',result=dict(split='val',rate=r,identity={'profile':{'frames':8}},coding_order=list(range(8)))) for r in (50,200)]
        result=validation_policy_diagnostics(m,b,rows,RewardConfig(ONLINE_REWARD))
        self.assertEqual(before,model_hash(m));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(len(result['episodes']),2);json.dumps(result,allow_nan=False)
    def test_rate_fixed_selection(self):
        def row(gain,ok):
            return dict(rate=50,task_retention_f1_v2=.6+gain,anchor_quality=.6,anchor_bits=100,clip_objective={'within_cap':ok,'budget_cap_bits':102})
        got=rate_conditioned_fixed({'ppo':[row(.2,True)],'roi_m1_bg_p1':[row(.1,True)],'roi_m2_bg_p1':[row(.3,False)]},[50,200])
        self.assertEqual(got['50']['control'],'roi_m1_bg_p1');self.assertIsNone(got['200']['control'])

    def test_full_clip_credit_keeps_delayed_reward_and_ignores_future_values(self):
        # Exact delayed-credit arithmetic, NOT a claim about real encoder Q.
        r=np.zeros(256,np.float32);r[-1]=1.;v=np.zeros_like(r)
        done=np.zeros(256,bool);done[-1]=True
        short,_=gae(r,v,done,1.,.95);full,ret=gae(r,v,done,1.,1.)
        self.assertLess(short[0],3e-6);np.testing.assert_array_equal(ret,np.ones(256,np.float32))
        np.testing.assert_array_equal(full,ret)
        v[1:]=np.linspace(-100,100,255)
        a,target=gae(r,v,done,1.,1.)
        np.testing.assert_array_equal(target,ret);self.assertEqual(a[0],full[0])
        # No return/terminal cost may leak into the preceding clip.
        _,ret=gae([0,1,0,-2],[7,8,9,10],[False,True,False,True],1.,1.,999)
        np.testing.assert_array_equal(ret,[1,1,-2,-2])
        _,ret=gae([1,2],[9,8],[False,False],.5,1.,4)
        np.testing.assert_array_equal(ret,[3,4])
        for gamma,lam in ((-1,1),(1,2)):
            with self.assertRaises(ValueError):gae([1],[0],[True],gamma,lam)
        with self.assertRaises(ValueError):gae([3e38,3e38],[0,0],[False,True],1.,1.)

    def test_joint_diagnostics_exclude_inactive_heads_and_preserve_gradient_rng(self):
        m=ActorCritic(D4_STATE);b=self.batch(m);x=torch.tensor(b['x']);g=torch.tensor(b['g'])
        x[0,0]=0;x[1,0]=1 # background-only, then ROI-only
        out=m.evaluate(x,g);rng=torch.get_rng_state().clone()
        d=joint_diagnostics(out,np.arange(len(x),dtype=np.float32))
        self.assertEqual(d['both_active_frames'],14);self.assertEqual(d['single_active_frames'],2)
        self.assertEqual(np.sum(d['sampled_counts']),14)
        self.assertAlmostEqual(np.sum(d['mean_probabilities']),1.,places=6)
        self.assertFalse(d['adaptation_proven']);json.dumps(d,allow_nan=False)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        out['log_prob'].sum().backward();self.assertGreater(m.actor.weight.grad.abs().sum(),0)
        none=joint_diagnostics(m.evaluate(x[:1],g[:1],deterministic=True))
        self.assertIsNone(none['sampled_counts'])
        with self.assertRaises(ValueError):joint_diagnostics(out,np.zeros(3))

    def test_full_return_d4_optimizer_uses_saved_target_and_joint_action(self):
        m=ActorCritic(D4_STATE);b=self.batch(m);cfg=PPOConfig(gae_lambda=1.)
        before=model_hash(m)
        with tempfile.TemporaryDirectory() as tmp:
            stats=PPO(m,cfg).update(b,Path(tmp)/'signals.npz')
            with np.load(Path(tmp)/'signals.npz',allow_pickle=False) as z:
                a,target=gae(b['reward'],b['value'],b['done'],1.,1.)
                np.testing.assert_array_equal(z['returns'],target)
                np.testing.assert_array_equal(z['advantage_raw'],a)
                np.testing.assert_allclose(z['advantage_normalized'].std(),1.,atol=1e-6)
                np.testing.assert_array_equal(z['old_value'],b['value'])
                self.assertEqual(z['advantage_gae095'].shape,(16,))
            credit=stats['learning_diagnostics']['credit_assignment']
            self.assertEqual(credit['selected'],'full_clip_return');self.assertEqual(credit['complete_clips'],2)
            self.assertEqual(stats['learning_diagnostics']['joint_behavior_before_update']['both_active_frames'],16)
            self.assertTrue(residual_mechanics_ok(m,stats));self.assertNotEqual(before,model_hash(m))

    def test_cli_binds_d4_full_credit_and_explicit_legacy_control(self):
        from unittest.mock import patch
        from vvcrl.__main__ import main
        with tempfile.TemporaryDirectory() as tmp:
            tools=Path(tmp)/'tools.json';tools.write_text('{}')
            for extra,wanted in (([],1.),(['--gae-lambda','.95'],.95)):
                args=['vvcrl','preflight','--output',str(Path(tmp)/'out'),'--toolchain',str(tools),
                      '--state-version',D4_STATE,'--reward-version',ONLINE_REWARD,*extra]
                with patch('sys.argv',args),patch('vvcrl.preflight.full_preflight') as run:
                    main()
                    self.assertEqual(run.call_args.kwargs['ppo_config'].gae_lambda,wanted)
            args=['vvcrl','diagnose','--output',str(Path(tmp)/'diag'),'--toolchain',str(tools),
                  '--preflight',str(Path(tmp)/'gate'),'--resume',str(Path(tmp)/'model.pt'),
                  '--state-version',D4_STATE,'--reward-version',ONLINE_REWARD,'--max-diagnostic-encodes','120']
            with patch('sys.argv',args),patch('vvcrl.diagnose.diagnose') as run:
                main()
                self.assertEqual(run.call_args.kwargs['max_encodes'],120)
                self.assertEqual(run.call_args.kwargs['mode'],'auto')
                self.assertEqual(run.call_args.kwargs['ppo_config'].gae_lambda,1.)

    def test_shared_ppo_defaults_and_explicit_control_across_python_entries(self):
        from unittest.mock import patch
        from dataclasses import asdict
        from vvcrl.config import Profile
        from vvcrl.gates import binding
        from vvcrl.preflight import full_preflight
        from vvcrl.train import mini_train
        self.assertEqual(resolve_ppo_config(LEGACY_STATE).gae_lambda,.95)
        self.assertEqual(resolve_ppo_config(D3_STATE).gae_lambda,.95)
        self.assertEqual(PPO(ActorCritic(D4_STATE)).config.gae_lambda,1.)
        explicit=PPOConfig(gae_lambda=.95)
        self.assertIs(resolve_ppo_config(D4_STATE,explicit),explicit)
        with self.assertRaises(ValueError):resolve_ppo_config(D4_STATE,{'gae_lambda':1.})
        class StopProbe(Exception):pass
        for supplied,wanted in ((None,1.),(explicit,.95)):
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)
                with patch('vvcrl.gates.fingerprint',return_value='fixture'),patch('vvcrl.gates.digest',return_value='fixture'):
                    b=binding(p,dict(encoder='fixture',vanilla='fixture',decoder='fixture'),Profile(),
                        reward_config=RewardConfig(ONLINE_REWARD),state_version=D4_STATE,ppo_config=supplied)
                self.assertEqual(b['ppo']['gae_lambda'],wanted)
                with patch('vvcrl.preflight.binding',side_effect=StopProbe) as bound:
                    with self.assertRaises(StopProbe):full_preflight(p,p/'gate',{},p,p,state_version=D4_STATE,ppo_config=supplied)
                    self.assertEqual(bound.call_args.args[5].gae_lambda,wanted)
                with patch('vvcrl.train.binding',side_effect=StopProbe) as bound:
                    with self.assertRaises(StopProbe):mini_train(p,p/'train',p/'gate',{},p,p,authorized=True,state_version=D4_STATE,ppo_config=supplied)
                    self.assertEqual(bound.call_args.args[5].gae_lambda,wanted)
        from vvcrl.train import save_checkpoint,load_checkpoint
        from vvcrl.reward import RatePrices
        with tempfile.TemporaryDirectory() as tmp:
            old=ActorCritic(D4_STATE);old_ppo=PPO(old,explicit)
            bind=dict(state_version=D4_STATE,ppo=asdict(explicit),source_sha256='CPU_FIXTURE')
            path=Path(tmp)/'latest.pt';save_checkpoint(path,old,old_ppo,RatePrices(),0,0,bind,None,43)
            new=ActorCritic(D4_STATE);before=model_hash(new)
            with self.assertRaisesRegex(ValueError,'PPO/GAE'):
                load_checkpoint(path,new,PPO(new),dict(bind,ppo=asdict(resolve_ppo_config(D4_STATE))))
            self.assertEqual(before,model_hash(new))

    def test_d4_rd_controls_require_budget_before_collection(self):
        from unittest.mock import patch
        from vvcrl.diagnose import diagnose
        with tempfile.TemporaryDirectory() as tmp,patch('vvcrl.diagnose.collect') as native:
            p=Path(tmp)
            for mode,budget in (('auto',0),('rd',119),('legacy',120),('compact',120)):
                with self.assertRaises(ValueError):diagnose(p,p/'out',p/'gate',{},p,p,p/'model',state_version=D4_STATE,mode=mode,max_encodes=budget)
            self.assertFalse((p/'out').exists());native.assert_not_called()

    def test_d4_rd_controls_use_gt_all_rates_and_never_select(self):
        from unittest.mock import patch
        from copy import deepcopy
        from test_task_utility import GroundTruthRDTests
        from vvcrl.diagnose import diagnose
        fixture,pairs=GroundTruthRDTests.rd_rows();lookup={(r['video'],r['result']['rate']):r for r in fixture}
        cfg=RewardConfig(ONLINE_REWARD)
        class Catalog:
            selected={'val':['v0','v1','v2','v3']}
            def __init__(self,*a,**kw):pass
        gt={r['video']:{'frames':r['result']['validation_ap']['ground_truth']} for r in fixture}
        seen=[]
        def collect(specs):
            rows=[]
            for s in specs:
                self.assertEqual(s['validation_gt'],gt[s['video']]);self.assertEqual(s['split'],'val')
                row=deepcopy(lookup[(s['video'],s['rate'])]);r=row['result']
                r.update(utility_version=cfg.utility,task_utility=.6,anchor_task_utility=.8)
                rows.append(row);seen.append(s)
            return rows
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with patch('vvcrl.diagnose.VideoCatalog',Catalog),patch('vvcrl.diagnose.binding',return_value={'validation_selection':VALIDATION_SELECTION}) as bound,patch('vvcrl.diagnose.require_gate'),patch('vvcrl.diagnose.load_checkpoint',return_value={'prices':{'values':{str(r):1. for r in RATES}}}),patch('vvcrl.data.validation_ground_truth',return_value=gt),patch('vvcrl.diagnose.collect',side_effect=collect):
                report=diagnose(p,p/'out',p/'gate',dict(encoder='fixture',decoder='fixture'),p,p,'fixture.pt',state_version=D4_STATE,reward_config=cfg,max_encodes=120)
            self.assertEqual(bound.call_args.kwargs['ppo_config'].gae_lambda,1.)
            self.assertEqual(report['schema'],'vvc-rl-policy-controls/2')
            self.assertEqual(report['binding']['validation_selection'],VALIDATION_SELECTION)
            self.assertEqual(len(seen),100);self.assertEqual(set(report['rates']),set(RATES))
            self.assertFalse(report['checkpoint_selection_performed']);self.assertFalse(report['fixed_control_selection_performed'])
            self.assertNotIn('development_rate_conditioned_fixed',report)
            for summary in report['summaries'].values():
                self.assertTrue(summary['complete']);self.assertFalse(summary['eligible_checkpoint'])
                self.assertEqual(summary['selection_metric'],VALIDATION_SELECTION)
                self.assertLess(summary['bd_ap50_95']['bd_rate_percent'],0)
            self.assertEqual(len(report['ppo_vs_fixed']),4)
            for compare in report['ppo_vs_fixed'].values():self.assertAlmostEqual(compare['bd_ap50_95']['bd_rate_percent'],0)
            self.assertTrue((p/'VVC_RL_POLICY_CONTROLS_KAGGLE_SAFE.zip').is_file())

    def test_d4_missing_gt_never_encodes_or_overwrites_completed_report(self):
        from unittest.mock import patch
        from vvcrl.diagnose import diagnose
        class Catalog:
            selected={'val':['v0','v1','v2','v3']}
            def __init__(self,*a,**kw):pass
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);previous=p/'VVC_RL_POLICY_CONTROLS_KAGGLE_SAFE.zip';previous.write_bytes(b'KEEP_PREVIOUS')
            with patch('vvcrl.diagnose.VideoCatalog',Catalog),patch('vvcrl.diagnose.binding',return_value={'validation_selection':VALIDATION_SELECTION}),patch('vvcrl.diagnose.require_gate'),patch('vvcrl.diagnose.load_checkpoint',return_value={}),patch('vvcrl.data.validation_ground_truth',side_effect=FileNotFoundError('Missing real labels')),patch('vvcrl.diagnose.collect') as collect:
                with self.assertRaises(FileNotFoundError):diagnose(p,p/'out',p/'gate',{},p,p,'fixture.pt',state_version=D4_STATE,max_encodes=120)
                collect.assert_not_called()
            self.assertEqual(previous.read_bytes(),b'KEEP_PREVIOUS')
            self.assertEqual(len(list(p.glob('VVC_RL_POLICY_CONTROLS_FAILED_*_KAGGLE_SAFE.zip'))),1)

    def test_runtime_verifier_ignores_publication_pins_but_checks_source_bytes(self):
        import subprocess
        from scripts.verify_notebook import verify_runtime
        from vvcrl.config import fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'vendor/vvenc').mkdir(parents=True);(p/'vvcrl').mkdir();(p/'notebooks').mkdir()
            (p/'vendor/vvenc/CMakeLists.txt').write_bytes(b'# fixture\n')
            source=p/'vvcrl/fixture.py';source.write_bytes(b'pass\n')
            (p/'notebooks/stale.ipynb').write_bytes(b'{"historical_pin":"old"}\n')
            def git(*args):subprocess.run(['git','-C',str(p),*args],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            git('init','-q','-b','main');git('config','core.autocrlf','false');git('add','.')
            git('-c','user.name=CPU fixture','-c','user.email=fixture@example.invalid','-c','commit.gpgsign=false','commit','-qm','fixture')
            expected=fingerprint(p);self.assertEqual(verify_runtime(p,expected),expected)
            with self.assertRaises(ValueError):verify_runtime(p,'0'*64)
            extra=p/'vvcrl/untracked.py';extra.write_bytes(b'pass\n')
            with self.assertRaises(ValueError):verify_runtime(p,expected)
            extra.unlink();source.write_bytes(b'raise RuntimeError\n')
            with self.assertRaises(ValueError):verify_runtime(p,expected)


class CausalCriticTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(20261120)
    def batch(self):
        from vvcrl.config import D5_STATE
        m=ActorCritic(D5_STATE);n=16;x=torch.rand(n,11,3,4);x[:,0]=0;x[:,0,0,0]=.5;x[:,7]=1
        g=torch.zeros(n,20);g[:,14]=.1;g[:,18]=torch.arange(n).remainder(8)*.001
        context=torch.zeros(n,14)
        with torch.no_grad():out=m.evaluate(x,g,critic_context=context)
        done=np.asarray(([False]*7+[True])*2);offset=out['value_budget_offset'].numpy()
        task=np.repeat([.3,-.2],8).astype(np.float32);cost=np.repeat([0.,.1],8).astype(np.float32)
        rewards=offset-np.r_[offset[1:],0.]*(~done);rewards[done]+=np.asarray([.3,-.3])
        b={k:out[k].numpy() for k in ('actions','log_prob','value')}
        b.update(x=x.numpy(),g=g.numpy(),critic_context=context.numpy(),task_return=task,cost_return=cost,reward=rewards.astype(np.float32),done=done,aux_target=np.zeros((n,3,4),np.float32),aux_weight=np.ones((n,3,4),np.float32))
        return m,b
    def test_seeded_actor_and_initial_value_match_d4(self):
        from vvcrl.config import D4_STATE,D5_STATE
        torch.manual_seed(11);old=ActorCritic(D4_STATE);torch.manual_seed(11);new=ActorCritic(D5_STATE)
        for a,b in zip(old.actor_parameters(),new.actor_parameters()):self.assertTrue(torch.equal(a,b))
        x=torch.rand(3,11,3,4);x[:,7]=1;g=torch.zeros(3,20);g[:,14]=.1
        with torch.no_grad():a=old.evaluate(x,g,deterministic=True);b=new.evaluate(x,g,deterministic=True,critic_context=torch.zeros(3,14))
        self.assertTrue(torch.equal(a['factor_logits'],b['factor_logits']));self.assertTrue(torch.equal(a['value'],b['value']))
    def test_prefix_changes_cannot_change_actor_or_cost(self):
        m,b=self.batch()
        with torch.no_grad():m.critic_task_context[-1].weight.fill_(.05)
        x=torch.tensor(b['x']);g=torch.tensor(b['g']);a=torch.tensor(b['actions'],dtype=torch.long)
        first=m.evaluate(x,g,a,critic_context=torch.zeros(16,14));second=m.evaluate(x,g,a,critic_context=torch.ones(16,14))
        self.assertTrue(torch.equal(first['factor_logits'],second['factor_logits']));self.assertTrue(torch.equal(first['log_prob'],second['log_prob']))
        self.assertTrue(torch.equal(first['value_cost'],second['value_cost']));self.assertFalse(torch.equal(first['value_task'],second['value_task']))
        gradients=torch.autograd.grad(second['value'].sum()+second['aux_logits'].sum(),m.actor_parameters(),allow_unused=True)
        self.assertTrue(all(g is None or torch.count_nonzero(g)==0 for g in gradients))
    def test_training_requires_context_actor_only_needs_no_gt(self):
        m,b=self.batch();x=torch.tensor(b['x']);g=torch.tensor(b['g'])
        with self.assertRaises(ValueError):m.evaluate(x,g)
        with torch.no_grad():out=m.evaluate(x,g,deterministic=True,actor_only=True)
        self.assertTrue(torch.equal(out['value'],torch.zeros(16)))
        inference=m.act(b['x'][0],b['g'][0],deterministic=True)
        np.testing.assert_array_equal(inference['actions'],out['actions'][0].numpy())
        self.assertTrue(torch.equal(out['factor_logits'],m.evaluate(x,g,deterministic=True,critic_context=torch.zeros(16,14))['factor_logits']))
    def test_ppo_uses_unchanged_return_and_separate_targets(self):
        from dataclasses import replace
        m,b=self.batch();stats=PPO(m,replace(resolve_ppo_config(m.state_version),epochs=1,minibatch=8)).update(b)
        self.assertEqual(stats['learning_diagnostics']['credit_assignment']['selected'],'full_clip_return')
        self.assertGreater(stats['module_diagnostics']['critic_cost']['parameter_max_change'],0)
        self.assertGreater(stats['module_diagnostics']['critic_task_context']['parameter_max_change'],0)
        self.assertLess(stats['replay_value_error'],2e-5)
    def test_malformed_or_wrong_targets_are_rejected(self):
        for key in ('critic_context','task_return','cost_return'):
            m,b=self.batch();b.pop(key)
            with self.assertRaises(ValueError):PPO(m).update(b)
        m,b=self.batch();b['task_return'][0]+=1
        with self.assertRaises(ValueError):PPO(m).update(b)
        m,b=self.batch();b['cost_return'][:8]=-.1
        with self.assertRaises(ValueError):PPO(m).update(b)
    def test_context_is_strictly_previous_coding_picture(self):
        from vvcrl.state import CausalTaskContext
        c=CausalTaskContext(4);np.testing.assert_array_equal(c.before(0),np.zeros(14))
        c.advance(0,3);np.testing.assert_array_equal(c.before(1),np.zeros(14))
        with self.assertRaises(ValueError):c.before(2)
        c.advance(1,0,[[0,0,100,100]],[[0,0,100,100,.9]],[])
        v=c.before(2);self.assertEqual(v[1],1.);self.assertEqual(v[2],1.);self.assertEqual(v[5],1.)
        with self.assertRaises(ValueError):c.advance(2,0)
        c.advance(2,1,[],[],[]);self.assertTrue(np.isfinite(c.before(3)).all())
    def test_new_batch_default_and_sample_budget(self):
        from vvcrl.config import D4_STATE,D5_STATE
        from vvcrl.train import check_update_budget
        self.assertEqual(resolve_ppo_config(D4_STATE).clips_per_update,2)
        self.assertEqual(resolve_ppo_config(D5_STATE).clips_per_update,4)
        check_update_budget(5,20,15,80,False,4)
        with self.assertRaises(ValueError):check_update_budget(5,10,1,80,False,4)
        with self.assertRaises(ValueError):check_update_budget(20,80,1,80,False,4)

    def test_causal_binding_rejects_old_gate_and_batch_mismatch(self):
        from unittest.mock import patch
        from vvcrl.config import D5_STATE,Profile,GT_REWARD
        from vvcrl.gates import binding,required_checks,write_gate,require_gate
        with patch('vvcrl.gates.fingerprint',return_value='fixture'),patch('vvcrl.gates.digest',return_value='fixture'):
            b=binding('.',dict(encoder='fixture',vanilla='fixture',decoder='fixture'),Profile(),state_version=D5_STATE)
        self.assertEqual(len(required_checks(b)),20);self.assertEqual(b['ppo']['clips_per_update'],4);self.assertEqual(b['reward']['version'],GT_REWARD)
        self.assertFalse(b['critic_observation']['actor_receives_gt'])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'proof').write_bytes(b'fixture');write_gate(p,b,{k:True for k in required_checks(b)},[p/'proof'])
            require_gate(p,b)
            other=json.loads(json.dumps(b));other['ppo']['clips_per_update']=2
            with self.assertRaises(RuntimeError):require_gate(p,other)


class CombinedLauncherTests(unittest.TestCase):
    """Exercise the published launcher boundaries without GPU work or optimization."""
    def cells(self):
        p=Path(__file__).resolve().parents[1]/'notebooks/VVC_RL_D_Series_Training_Kaggle.ipynb'
        return [''.join(c['source']) for c in json.loads(p.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    def resolver(self):
        import ast
        source=next(s for s in self.cells() if s.startswith('def live('))
        function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='resolve_resume_package')
        namespace={'Path':Path};exec(compile(ast.Module(body=[function],type_ignores=[]),'<resume resolver>','exec'),namespace)
        return namespace['resolve_resume_package']
    def package(self,root):
        source=root/'source';source.mkdir();(source/'proof.txt').write_bytes(b'CPU-only launcher contract')
        (source/'checkpoints').mkdir();(source/'checkpoints/latest.pt').write_bytes(b'not a real model')
        (source/'PROGRESS.json').write_text(json.dumps({'iteration':5,'validation_pending':True}))
        archive=root/'safe.zip';export_run(source,archive)
        expanded=root/'expanded';expanded.mkdir()
        with zipfile.ZipFile(archive) as z:
            for name in ('VVC_RL_payload.bin','payload_sha256.txt'):(expanded/name).write_bytes(z.read(name))
        return archive,expanded
    def test_resume_zip_payload_and_expanded_directory(self):
        resolve=self.resolver()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive,expanded=self.package(root)
            for i,path in enumerate((archive,expanded/'VVC_RL_payload.bin',expanded)):
                package=resolve(path);destination=root/f'restored{i}';import_run(package,destination)
                self.assertEqual((destination/'proof.txt').read_bytes(),b'CPU-only launcher contract')
    def test_resume_rejects_missing_sidecar_corruption_and_failed_wrapper(self):
        resolve=self.resolver()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive,expanded=self.package(root);side=expanded/'payload_sha256.txt'
            side.write_bytes(b'0'*64)
            with self.assertRaisesRegex(ValueError,'digest mismatch'):resolve(expanded)
            side.unlink()
            with self.assertRaisesRegex(ValueError,'payload_sha256'):resolve(expanded)
            failed=root/'run_FAILED_fixture.zip';failed.write_bytes(archive.read_bytes())
            with self.assertRaisesRegex(ValueError,'non-FAILED'):resolve(failed)
            with self.assertRaises(FileNotFoundError):resolve(root/'missing')
    def control_namespace(self,root,variant,budget):
        import sys,time
        checkpoint=root/'train/checkpoints/best_validation.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True);checkpoint.write_bytes(b'not a real model')
        calls=[]
        return {'RUN_FIXED_DIAGNOSTICS':True,'VARIANT':variant,'MAX_DIAGNOSTIC_ENCODES':budget,
            'verify_source':lambda:None,'gate_check':lambda:None,'TRAIN':root/'train','WORK':root,'TAG':'CPU','time':time,'sys':sys,
            'live':lambda command,*args:calls.append(command),'common_args':lambda:[],'REPO':root,'PREFLIGHT':root/'gate'},calls
    def test_control_mode_and_budget_match_runtime_planner(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from vvcrl.diagnose import diagnose
        from vvcrl.config import D5_STATE
        code=next(s for s in self.cells() if s.startswith('if RUN_FIXED_DIAGNOSTICS:'))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for variant,version,mode,needed in (('D4',D4_STATE,'rd',120),('D5',D5_STATE,'rd',120),('D3',D3_STATE,'compact',60)):
                namespace,calls=self.control_namespace(root,variant,needed);exec(code,namespace)
                self.assertEqual(len(calls),1);command=calls[0]
                self.assertEqual(command[command.index('--diagnostic-mode')+1],mode)
                self.assertEqual(command[command.index('--max-diagnostic-encodes')+1],needed)
                with patch('vvcrl.diagnose.VideoCatalog',return_value=SimpleNamespace(selected={'val':['a','b','c','d']})):
                    with self.assertRaisesRegex(ValueError,'need up to '+str(needed)):
                        diagnose(root,root/'unused',root/'gate',{},root,root,root/'checkpoint',state_version=version,mode=mode,max_encodes=needed-1)
    def test_controls_are_disabled_or_require_explicit_sufficient_budget(self):
        code=next(s for s in self.cells() if s.startswith('if RUN_FIXED_DIAGNOSTICS:'))
        exec(code,{'RUN_FIXED_DIAGNOSTICS':False})
        with tempfile.TemporaryDirectory() as d:
            for budget in (0,119,True):
                namespace,calls=self.control_namespace(Path(d),'D5',budget)
                with self.assertRaisesRegex(ValueError,'Explicitly authorize'):exec(code,namespace)
                self.assertEqual(calls,[])
    def test_training_cell_imports_expanded_safe_before_dispatching_resume(self):
        import sys,time
        code=next(s for s in self.cells() if s.startswith('if RUN_MINI_TRAINING:'))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,expanded=self.package(root);calls=[];train=root/'restored'
            def live(command,*unused):
                calls.append(command)
                if 'import' in command:import_run(command[command.index('--package')+1],command[command.index('--output')+1])
            namespace=dict(RUN_MINI_TRAINING=True,verify_source=lambda:None,gate_check=lambda:None,
                RESUME_PACKAGE=str(expanded),RESUME_EXISTING=True,resolve_resume_package=self.resolver(),
                TRAIN=train,Path=Path,sys=sys,json=json,live=live,REPO=root,ADDITIONAL_UPDATES=0,FINAL_TARGET=20,
                time=time,SESSION_HOURS=1.,STARTED=time.monotonic(),PREFLIGHT=root/'gate',VAL_EVERY=5,common_args=lambda:[])
            exec(code,namespace)
            self.assertEqual(len(calls),2);self.assertIn('import',calls[0]);self.assertIn('train-mini',calls[1])
            self.assertEqual(calls[1][calls[1].index('--resume')+1],train/'checkpoints/latest.pt')

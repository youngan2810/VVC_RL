"""D5 contracts. Fixtures are not native/BDD effectiveness evidence."""
import ast
from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from vvcrl.d5 import (OptionPolicy, features, categorical, proposal, random_plan,
                     policy_hash, D5Config, Learner, method_contract, prepare_batch,
                     surrogate_terms, save_checkpoint, load_checkpoint, EPISODE_SCHEMA)
from vvcrl.d5_episode import Controller, object_hash, verify_gt
from vvcrl.config import Profile, RewardConfig, GT_REWARD, D4_STATE
from vvcrl.state import areas
from vvcrl.model import ActorCritic, model_hash
from vvcrl.reward import reward, clip_objective, ProgressiveBudget
from vvcrl.d5_run import locked_plan, main, report_rd
from vvcrl.d5_run import Run, References, source_binding


def observation():
    x = np.zeros((11, 3, 4), np.float32)
    x[7] = areas()/128**2
    g = np.zeros(20, np.float32)
    return x, g


def batch_fixture(policy, varied=True):
    bases, branches = [], []
    for i in range(4):
        phi = np.zeros((32, 15)); phi[:, 0] = (i+1)/4
        phi[:, 1] = np.linspace(0, 1, 32)
        p = policy.probabilities(phi)
        decisions = [{'phi': x.tolist(), 'probabilities': y.tolist(), 'option': (t+i)%4,
                      'index': t, 'k': t*8, 'execution': 'on-policy',
                      'log_probability': math.log(y[(t+i)%4])}
                     for t, (x, y) in enumerate(zip(phi, p))]
        ret = float(i+1) if varied else 2.
        bases.append({'schema': EPISODE_SCHEMA, 'split': 'train',
                      'policy_sha256': policy_hash(policy), 'decisions': decisions,
                      'scaled_return': ret, 'episode_identity': str(i)})
        for t in (2, 20):
            a = (i+t)%4
            branches.append({'base_index': i, 'decision_index': t, 'alternative': a,
                             'proposal_probability': float(proposal(p[t])[a]),
                             'scaled_return': ret + (1. if varied else 0.),
                             'continuation_sha256': policy_hash(policy), 'base_identity': str(i)})
    return bases, branches


class FeaturesPolicyTests(unittest.TestCase):
    def test_parameter_count_initial_distribution(self):
        p = OptionPolicy()
        self.assertEqual(sum(v.numel() for v in p.parameters()), 33)
        np.testing.assert_allclose(p.probabilities(np.zeros(15)), [.4, .2, .2, .2], atol=1e-15)
        self.assertEqual(int(p.probabilities(np.zeros(15)).argmax()), 0)
        self.assertEqual(float(p.logits(np.ones(15))[0].detach()), 0)

    def test_empty_roi(self):
        x, g = observation(); x[3] = .6; x[4] = -.4; x[5] = 2
        g[[0, 1, 6, 7, 15, 18, 19]] = [-.5, .25, .6, 1, 4, -3, .75]
        f = features(x, g)
        np.testing.assert_allclose(f, [-.5, 0, 0, 0, 0, 1, 0, .6, .2, .6, 1, .75, -1, .75, 1], atol=1e-7)

    def test_full_roi_and_first_feedback(self):
        x, g = observation(); x[0] = 1; x[1] = .3; x[2] = .8; x[3] = .7; x[5] = .4
        f = features(x, g)
        np.testing.assert_allclose(f[[1, 2, 3, 4, 5, 6, 7, 11, 14]], [1, .3, .8, .4, 0, .7, 0, 1, 0], atol=1e-7)

    def test_boundary_area_not_ctu_count(self):
        x, g = observation(); x[0, 2, 3] = .01
        f = features(x, g)
        self.assertAlmostEqual(f[1], (64*96)/(480*320))
        x[3] = np.arange(12).reshape(3, 4)/12
        self.assertAlmostEqual(features(x, g)[6], 11/12, places=6)

    def test_exact_indexing_and_activity_contrast(self):
        x, g = observation(); x[0, 0] = 1; x[4, 0] = 1; x[4, 1:] = -1
        g[:] = np.arange(20)/20
        f = features(x, g)
        np.testing.assert_allclose(f[8:], [1, g[6], g[7], 1-g[1], g[18], g[19], g[15]], atol=1e-7)

    def test_reject_bad_geometry_and_nonfinite(self):
        x, g = observation(); x[7, 2, 3] = 1
        with self.assertRaises(ValueError): features(x, g)
        x, g = observation(); g[0] = np.nan
        with self.assertRaises(ValueError): features(x, g)

    def test_categorical_and_proposal(self):
        p = np.array([.4, .2, .2, .2]); q = proposal(p)
        np.testing.assert_allclose(q, [.325, .225, .225, .225])
        self.assertLessEqual(float((p/q).max()), 2)
        self.assertEqual(categorical(p, .4), 1)
        self.assertEqual(categorical(p, .999999), 3)
        with self.assertRaises(ValueError): categorical(p, 1)

    def test_random_domains_and_schedule(self):
        p = random_plan(20261202, 1)
        self.assertEqual(p, random_plan(20261202, 1))
        self.assertEqual(len(set(p['contexts'])), 2)
        self.assertNotEqual(p['proposal_uniforms'], p['tape'][:2])
        plan = locked_plan(); self.assertEqual(len({x['video'] for x in plan['schedule']}), 16)
        self.assertEqual(len({x['rate'] for x in plan['schedule']}), 5)
        self.assertEqual(len(plan['validation']), 20)
        self.assertFalse(plan['test_used'])


class EstimatorTests(unittest.TestCase):
    def test_sampling_factor_loo_and_single_scale(self):
        p = OptionPolicy(); bases, branches = batch_fixture(p)
        batch = prepare_batch(p, bases, branches)
        on, paired, mixture, kl = surrogate_terms(p, *batch)
        self.assertAlmostEqual(float(on.detach()), 0., places=12)  # LOO advantages sum to zero at incumbent.
        # Every delta=1. Proposal ratios are not generally one.
        expected = 32/8*sum(p.probabilities(batch[0][i, t])[a]/q
                            for i, t, a, q in zip(*batch[4:8]))
        self.assertAlmostEqual(float(paired.detach()), expected, places=10)
        self.assertAlmostEqual(float(mixture.detach()), .5*expected, places=10)
        self.assertAlmostEqual(float(kl.detach()), 0., places=12)

    def test_reject_wrong_proposal_and_continuation(self):
        p=OptionPolicy(); b, r=batch_fixture(p); r[0]['proposal_probability'] *= 2
        with self.assertRaises(ValueError): prepare_batch(p,b,r)
        b,r=batch_fixture(p); r[0]['continuation_sha256']='wrong'
        with self.assertRaises(ValueError): prepare_batch(p,b,r)

    def test_no_current_batch_advantage_standardization(self):
        p=OptionPolicy(); b,r=batch_fixture(p); args=prepare_batch(p,b,r)
        value=surrogate_terms(p,*args)[2]
        grad=torch.autograd.grad(value,tuple(p.parameters()))
        b2,r2=deepcopy(b),deepcopy(r)
        for x in b2: x['scaled_return']*=7
        for x in r2: x['scaled_return']*=7
        grad2=torch.autograd.grad(surrogate_terms(p,*prepare_batch(p,b2,r2))[2],tuple(p.parameters()))
        for x,y in zip(grad,grad2): torch.testing.assert_close(y,7*x)

    def test_optimizer_kl_and_frozen_incumbent_data(self):
        p=OptionPolicy(); learner=Learner(p); b,r=batch_fixture(p)
        report=learner.update(b,r)
        self.assertGreater(report['accepted_steps'],0)
        self.assertNotEqual(report['before'],report['after'])
        self.assertTrue(all(0 <= s['mean_kl'] <= .05 for s in report['steps']))
        with self.assertRaises(ValueError): prepare_batch(p,b,r)

    def test_zero_signal_does_not_move_adam_momentum(self):
        p=OptionPolicy(); learner=Learner(p); learner.update(*batch_fixture(p))
        before=policy_hash(p); optimizer=deepcopy(learner.optimizer.state_dict())
        report=learner.update(*batch_fixture(p,varied=False))
        self.assertEqual(report['accepted_steps'],0)
        self.assertEqual(policy_hash(p),before)
        for k,v in optimizer['state'].items():
            for name,x in v.items():
                torch.testing.assert_close(x,learner.optimizer.state_dict()['state'][k][name])

    def test_exact_gradient_in_enumerable_environment(self):
        """T=2, four actions, two clips, action-dependent next observation.

        On-policy enumerates every independent base-trajectory pair. Paired
        enumerates base path, sampled time, proposal and stochastic suffix.
        Enumeration weights are detached, as in actual sampled data.
        """
        p=OptionPolicy()
        with torch.no_grad(): p.w_roi[0]=.17; p.w_bg[0]=-.11
        params=tuple(p.parameters())
        def phi(first=None):
            z=np.zeros(15); z[0]=1 if first is None else 1+.2*first
            return z
        def score(i,a,b): return (i+1)*.23 + .13*a-.21*b+.19*(a==b)
        paths=[]
        exact=torch.zeros((),dtype=torch.float64)
        for i in range(2):
            own=[]
            for a,b in itertools.product(range(4),repeat=2):
                probs=torch.stack((p(phi()),p(phi(a))))
                probability=probs[0,a]*probs[1,b]
                ret=score(i,a,b)
                exact=exact+.5*probability*ret
                own.append((a,b,np.stack((phi(),phi(a))),probs.detach().numpy(),float(probability.detach()),ret))
            paths.append(own)
        exact_grad=torch.autograd.grad(exact,params)
        expected_on=torch.zeros((),dtype=torch.float64)
        for x,y in itertools.product(paths[0],paths[1]):
            data=np.stack((x[2],y[2]));old=np.stack((x[3],y[3]))
            acts=np.array([[x[0],x[1]],[y[0],y[1]]]);ret=[x[5],y[5]]
            args=(data,old,acts,ret,[0,1],[0,0],[0,0],[proposal(old[0,0])[0],proposal(old[1,0])[0]],ret)
            expected_on=expected_on+x[4]*y[4]*surrogate_terms(p,*args)[0]
        on_grad=torch.autograd.grad(expected_on,params)
        for actual,want in zip(on_grad,exact_grad): torch.testing.assert_close(actual,want,atol=1e-11,rtol=1e-10)
        expected_pair=torch.zeros((),dtype=torch.float64)
        for i in range(2):
            other=paths[1-i][0]
            for base in paths[i]:
                for t in (0,1):
                    q=proposal(base[3][t])
                    for a in range(4):
                        suffix=range(4) if t==0 else (None,)
                        for tail in suffix:
                            branch_probability=float(p.probabilities(phi(a))[tail]) if t==0 else 1.
                            branch_ret=score(i,a,tail) if t==0 else score(i,base[0],a)
                            bs=[other,other];bs[i]=base
                            data=np.stack([b[2] for b in bs]);old=np.stack([b[3] for b in bs])
                            acts=np.array([[b[0],b[1]] for b in bs]);ret=[b[5] for b in bs]
                            pairret=list(ret);pairret[i]=branch_ret
                            times=[0,0];times[i]=t
                            aa=[0,0];aa[i]=a
                            qq=[float(proposal(old[j,times[j]])[aa[j]]) for j in range(2)]
                            term=surrogate_terms(p,data,old,acts,ret,[0,1],times,aa,qq,pairret)[1]
                            expected_pair=expected_pair+base[4]*.5*q[a]*branch_probability*term
        pair_grad=torch.autograd.grad(expected_pair,params)
        for actual,want in zip(pair_grad,exact_grad): torch.testing.assert_close(actual,want,atol=1e-11,rtol=1e-10)
        for a,b,want in zip(on_grad,pair_grad,exact_grad): torch.testing.assert_close(.5*a+.5*b,want,atol=1e-11,rtol=1e-10)


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(9);cls.d4=ActorCritic(D4_STATE).eval().requires_grad_(False)

    def test_o0_exact_action_equivalence(self):
        x,g=observation(); x[0,0,0]=.1
        p=OptionPolicy(); c=Controller(p,self.d4,constant=0,deterministic=True)
        for k in range(16):
            g[1]=k/256; x[6]=(k%5-2)/2
            want=self.d4.act(x,g,deterministic=True)['actions']-2
            np.testing.assert_array_equal(c.action(k,x,g),want)
        self.assertEqual(len(c.decisions),2)
        self.assertTrue(all(d['log_probability'] is None for d in c.decisions))

    def test_duration_and_picture_roi_refresh(self):
        x,g=observation(); p=OptionPolicy();c=Controller(p,self.d4,constant=2)
        for k in range(16):
            x[0]=0;x[0,k%3,k%4]=.2
            delta=c.action(k,x,g).reshape(3,4)
            self.assertEqual(delta[k%3,k%4],-1)
            self.assertEqual(int((delta==1).sum()),11)
        self.assertEqual([d['k'] for d in c.decisions],[0,8])

    def test_common_tape_recomputes_branch_distribution(self):
        x,g=observation();p=OptionPolicy();
        with torch.no_grad():p.w_roi[0]=2
        tape=[.31]*32;c=Controller(p,self.d4,tape=tape)
        first=c.action(0,x,g);g[0]=1
        second=c.action(8,x,g)
        self.assertNotEqual(c.decisions[0]['probabilities'],c.decisions[1]['probabilities'])
        for d in c.decisions:self.assertEqual(d['option'],categorical(d['probabilities'],.31))

    def test_branch_prefix_and_own_state_suffix(self):
        x,g=observation();p=OptionPolicy();tape=[.1]*32
        c=Controller(p,self.d4,tape=tape);c.action(0,x,g);c.action(8,x,g)
        base={'result':{'policy_sha256':policy_hash(p),'random_tape':tape,
                        'decisions':c.decisions,'episode_identity':'base'},'frames':[]}
        branch=Controller(p,self.d4,tape=tape,base=base,intervention=(1,2))
        branch.action(0,x,g);branch.action(8,x,g)
        self.assertEqual(branch.active,2)
        g[18]=.7;branch.action(16,x,g)  # changed actual state accepted after intervention
        self.assertEqual(branch.decisions[-1]['phi'][12],float(g[18]))
        wrong=Controller(p,self.d4,tape=tape,base=base,intervention=(1,2))
        with self.assertRaises(ValueError):wrong.action(0,x,g)

    def test_option_zero_after_prior_option_uses_actual_state(self):
        x,g=observation();p=OptionPolicy(); c=Controller(p,self.d4,constant=2)
        c.action(0,x,g);c.constant=0
        x[6]=-1; x[8]=.8;g[18]=.2
        np.testing.assert_array_equal(c.action(8,x,g),self.d4.act(x,g,deterministic=True)['actions']-2)


class PersistenceAccountingTests(unittest.TestCase):
    def test_checkpoint_resume_optimizer_rng_and_binding(self):
        p=OptionPolicy();learner=Learner(p);learner.update(*batch_fixture(p))
        rng=np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            save_checkpoint(td,learner,{'source':'same'}, {'updates':1},rng)
            expected=rng.random();p2=OptionPolicy();l2=Learner(p2);r2=np.random.default_rng(100)
            progress=load_checkpoint(td,l2,{'source':'same'},r2)
            self.assertEqual(progress,{'updates':1});self.assertEqual(policy_hash(p),policy_hash(p2))
            self.assertEqual(r2.random(),expected)
            # Subsequent updates must match an uninterrupted run exactly.
            data=batch_fixture(p);a=learner.update(*data);b=l2.update(*deepcopy(data))
            self.assertEqual(a,b);self.assertEqual(policy_hash(p),policy_hash(p2))
            with self.assertRaises(ValueError):load_checkpoint(td,l2,{'source':'changed'},r2)

    def test_reward_identity_and_original_cap(self):
        cfg=RewardConfig(GT_REWARD);frames=256;budget=10000
        anchor={'bits':9000,'coding_order':list(range(frames)),
                'by_poc':{str(i):{'bits':35 if i<255 else 75} for i in range(frames)}}
        progress=ProgressiveBudget(frames,budget,cfg,anchor);total=0;records=[]
        for k in range(frames):
            bits=40;total+=bits
            records.append(reward(.4 if k==255 else 0,.35 if k==255 else 0,bits,
                anchor['by_poc'][str(k)]['bits'],frames,budget,1.,scale=100,config=cfg,
                terminal=k==255,total_bits=total,anchor_total_bits=9000 if k==255 else None,
                progress=progress.step(k,bits,total)))
        objective=clip_objective(.4,.35,total,9000,budget,1.,cfg)
        self.assertEqual(objective['budget_cap_bits'],9180)
        self.assertFalse(objective['within_cap'])
        self.assertAlmostEqual(sum(r['train'] for r in records),100*objective['raw'],places=10)

    def test_method_and_cache_identity_changes(self):
        a={'method':method_contract(),'policy':'one','source':'same'}
        b=deepcopy(a);b['method']['config']['horizon']=1
        self.assertNotEqual(object_hash(a),object_hash(b))
        b=deepcopy(a);b['policy']='two';self.assertNotEqual(object_hash(a),object_hash(b))
        with self.assertRaises(ValueError):D5Config(max_kl=.1).validate()

    def test_dry_run_has_no_native_or_training(self):
        with patch('vvcrl.d5_run.Run',side_effect=AssertionError('must not instantiate')):
            with patch('builtins.print'):
                main(['--dry-run'])
        with self.assertRaises(SystemExit):main(['--config','missing','--train'])

    def test_no_test_gt(self):
        with self.assertRaises(ValueError):verify_gt({},'test',256)

    def test_encode_ledger_counts_failed_attempts_and_conditional_budget(self):
        with tempfile.TemporaryDirectory() as td:
            run=Run.__new__(Run);run.output=Path(td);run.cfg={'max_new_encodes':145}
            for i in range(48):run.begin_encode('train'+str(i),'train')
            with self.assertRaises(RuntimeError):run.begin_encode('train48','train')
            with self.assertRaises(RuntimeError):run.begin_encode('train0','train')
            for i in range(80):run.begin_encode('val'+str(i),'d5')
            with self.assertRaises(RuntimeError):run.begin_encode('val80','d5')
            for i in range(17):run.begin_encode('ref'+str(i),'reference')
            with self.assertRaises(RuntimeError):run.begin_encode('reference','reference')
            for i in range(20):run.begin_encode('constant'+str(i),'unconditional')
            with self.assertRaises(RuntimeError):run.begin_encode('constant20','unconditional')
            ledger=json.loads((run.output/'ENCODES.json').read_text())
            self.assertEqual(len(ledger),165)
            self.assertTrue(all(r['status']=='started' for r in ledger))

    def test_bundle_source_identity_and_notebook_dry_run(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from d5_bundle import extract
        from make_d5_notebook import make
        from vvcrl.config import digest
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'fixture';root.mkdir()
            for d in ('vvcrl','native','scripts','tests','vendor/vvenc','notebooks'):(root/d).mkdir(parents=True)
            (root/'vvcrl/fixture.py').write_text('value=1\n')
            (root/'vendor/vvenc/CMakeLists.txt').write_text('# fixture\n')
            for name in ('requirements.txt','AGENTS.md','PROBLEM.md','EVIDENCE.md'):(root/name).write_text('test fixture\n')
            archive=Path(td)/'source.zip';notebook=make(root,archive,'1'*40)
            data=json.loads(notebook.read_text());constants={}
            self.assertEqual(len({c['id'] for c in data['cells']}),len(data['cells']))
            for cell in data['cells']:
                if cell['cell_type']!='code':continue
                tree=ast.parse(cell['source']);compile(tree,'D5 notebook cell','exec')
                for node in tree.body:
                    if isinstance(node,ast.Assign):
                        for target in node.targets:
                            if isinstance(target,ast.Name):
                                try:constants[target.id]=ast.literal_eval(node.value)
                                except (ValueError,TypeError):pass
            for key in ('RUN_TRAINING','RUN_VALIDATION'):self.assertIs(constants[key],True)
            self.assertIs(constants['RUN_UNCONDITIONAL'],False)
            self.assertEqual(constants['MAX_NEW_ENCODES'],137)
            self.assertEqual(constants['EXPECTED_BUNDLE_SHA256'],digest(archive))
            dest=Path(td)/'runtime';extract(archive,dest,digest(archive))
            source_binding(dest,dest/'D5_SOURCE.json',archive,digest(archive))
            # Execute actual launcher staging (stop before dependency/network setup).
            bootstrap=data['cells'][2]['source'].split('# Preserve the Kaggle')[0]
            bootstrap=bootstrap.replace('/kaggle/working',Path(td).as_posix()+'/kaggle')
            (Path(td)/'kaggle').mkdir()
            env={**constants,'SOURCE_BUNDLE':str(dest)}
            exec(bootstrap,env)
            self.assertFalse(env['SOURCE_ORIGINAL_SHA_VERIFIED'])
            first=env['RUNTIME_BUNDLE_SHA256'];exec(bootstrap,{**constants,'SOURCE_BUNDLE':str(dest)})
            self.assertEqual(digest(Path(td)/'kaggle/VVC_RL_D5_TRAIN16_SOURCE_REPACKED.zip'),first)
            source_binding(env['runtime'],env['runtime']/'D5_SOURCE.json',env['archive'],first)
            (dest/'vvcrl/fixture.py').write_text('value=2\n')
            with self.assertRaises(ValueError):source_binding(dest,dest/'D5_SOURCE.json',archive,digest(archive))
            with self.assertRaises(AssertionError):exec(bootstrap,{**constants,'SOURCE_BUNDLE':str(dest)})

    def test_git_fingerprint_exact_raw_bytes(self):
        from scripts.verify_d5 import fingerprint_at_ref
        from vvcrl.config import fingerprint
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'vvcrl').mkdir();(root/'vendor/vvenc').mkdir(parents=True)
            (root/'vvcrl/A.py').write_bytes(b'A=1\r\n')
            (root/'vvcrl/a.py').write_bytes(b'a=2\n')
            (root/'vendor/vvenc/CMakeLists.txt').write_bytes(b'#fixture\n')
            (root/'.gitattributes').write_text('* -text\n')
            subprocess.run(['git','init','-q',str(root)],check=True)
            subprocess.run(['git','-C',str(root),'add','.'],check=True)
            subprocess.run(['git','-C',str(root),'-c','user.name=Unit fixture',
                            '-c','user.email=fixture@example.invalid','commit','-qm','fixture'],check=True)
            self.assertEqual(fingerprint(root),fingerprint_at_ref(root,'HEAD'))
            (root/'vvcrl/A.py').write_bytes(b'A=3\n')
            self.assertNotEqual(fingerprint(root),fingerprint_at_ref(root,'HEAD'))

    def test_actual_toolchain_manifest_shape(self):
        from vvcrl.d5_run import load_toolchain
        from vvcrl.config import digest
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ('encoder','decoder'):(root/name).write_bytes(b'test fixture executable')
            hashes={n:digest(root/n) for n in ('encoder','decoder')}
            manifest=root/'manifest.json';manifest.write_text(json.dumps({'source_commit':'original','binding':{'binary_sha256':hashes}}))
            tools=load_toolchain(manifest,hashes)
            self.assertEqual({n:digest(p) for n,p in tools.items()},hashes)

    def test_fixed_cache_alias_requires_every_executed_map(self):
        from vvcrl.controls import roi_pair_action
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);(folder/'SEAL.json').write_text('{}')
            boxes=[[20.,20.,50.,50.,.9]]
            frames=[{'source_boxes':boxes,'requested_delta':roi_pair_action(boxes,0,1).tolist()} for _ in range(256)]
            (folder/'frames.json').write_text(json.dumps(frames))
            gt={'protocol':{'fixture':True},'gt_sha256':'gt','frames':[{'video_id':'v'}]}
            r={'identity':{'fixture':True},'validation_ap':{'protocol':gt['protocol'],'gt_sha256':'gt','ground_truth':gt['frames']}}
            refs=References.__new__(References);refs.frozen_model=None
            refs.entries=[{'method':'fixed_candidate','video':'v','rate':50,'split':'val',
                           'folder':folder,'result':r,'environment':{},'metric_environment':{}}]
            with patch('vvcrl.d5_run.verified_result',return_value=r):
                self.assertEqual(refs.find('fixed','v',50,'val',r['identity'],gt,1)['reuse_proof'],'all256maps-equal-fixed01')
                frames[-1]['requested_delta'][-1]=2
                (folder/'frames.json').write_text(json.dumps(frames))
                self.assertIsNone(refs.find('fixed','v',50,'val',r['identity'],gt,1))

    def test_real_coco_pooled_rd_report_and_domains(self):
        from vvcrl.config import VALIDATION_SELECTION
        videos=sorted({p['video'] for p in locked_plan()['validation']})
        rows={name:[] for name in ('qpa','d4','fixed','d5')}
        for vi,video in enumerate(videos):
            gt=[{'image_id':vi+1,'poc':0,'video_id':video,'boxes':[[20.,20.,60.,60.]]}]
            for ri,rate in enumerate((50,80,120,160,200)):
                d=(8,6,4,2,0)[ri]
                pred=[{'image_id':vi+1,'boxes':[[20.+d,20.,60.+d,60.,.9]]}]
                ap={'protocol':VALIDATION_SELECTION,'gt_sha256':object_hash(gt),'ground_truth':gt,'predictions':pred}
                qbits=round(rate*1000*256/30/8)*8
                for name in rows:
                    bits=round(qbits*(.9 if name=='d5' else 1)/8)*8
                    r={'split':'val','rate':rate,'bits':bits,'actual_kbps':bits*30/256/1000,
                       'budget':rate*1000*256/30,'anchor_bits':qbits,'validation_ap':deepcopy(ap),
                       'identity':{'profile':{'frames':256,'fps':30}}}
                    rows[name].append({'video':video,'result':r})
        expected=[(v,r) for v in videos for r in (50,80,120,160,200)]
        report=report_rd(rows,expected)
        self.assertTrue(report['eligible_for_unconditional']);self.assertFalse(report['adaptation_proven'])
        self.assertTrue(report['methods']['d5']['all_caps_pass'])
        self.assertAlmostEqual(report['comparisons']['qpa']['ap50_95']['bd_rate_percent'],-10,delta=.01)
        self.assertIsNotNone(report['comparisons']['qpa']['ap50_95']['ap_integration_domain'])
        with self.assertRaises(ValueError):report_rd(rows,expected[:-1])
        bad=deepcopy(rows);bad['d5'][0]['result']['validation_ap']['ground_truth'][0]['boxes'][0][0]=21
        with self.assertRaises(ValueError):report_rd(bad,expected)

    def test_reference_rescore_is_derived_no_encode_and_current_runtime_bound(self):
        from vvcrl.d5_reference import rescore
        from vvcrl.config import FB
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);original=td/'original';original.mkdir();(original/'stream.266').write_bytes(b'fixture')
            decoder=td/'decoder';decoder.write_text('fixture')
            gt=[{'poc':0,'image_id':1,'boxes':[[20.,20.,50.,50.]]}]
            proof={'ground_truth':gt,'metrics':{'ap50_95':0.},'predictions':[]}
            r={'split':'val','rate':50,'validation_ap':proof,'bits':8,'anchor_bits':8,
               'raw_return':7.,'clip_objective':{'raw':7.}}
            ref={'folder':str(original),'seal_sha256':'fixture-seal','result':r,
                 'frames':[{'poc':0,'reconstruction_sha256':hashlib.sha256(bytes(FB*2)).hexdigest()}]}
            def decode(cmd,**kwargs):
                with Path(cmd[cmd.index('-o')+1]).open('wb') as f:f.truncate(256*FB*2)
            with patch('vvcrl.d5_reference.subprocess.run',side_effect=decode) as process,\
                 patch('vvcrl.d5_reference.validation_ap_prediction',return_value=[[20.,20.,50.,50.,.9]]),\
                 patch('builtins.print'):
                updated=rescore(ref,decoder,None,td/'derived',{'torch':'current'})
                again=rescore(ref,decoder,None,td/'derived',{'torch':'current'})
                self.assertEqual(process.call_count,1)
            self.assertTrue(updated['result']['evaluation_reference_only'])
            self.assertNotIn('raw_return',updated['result'])
            self.assertEqual(updated['result']['historical_reward_fields']['raw_return'],7.)
            self.assertEqual(ref['result']['validation_ap']['metrics']['ap50_95'],0.)
            self.assertAlmostEqual(updated['result']['validation_ap']['metrics']['ap50_95'],1.)
            self.assertEqual(updated,again)

    def test_four_updates_collect_fresh_incumbent_and_immutable_snapshots(self):
        run=Run.__new__(Run);run.policy=OptionPolicy();run.learner=Learner(run.policy)
        run.d4=ActorCritic(D4_STATE).eval().requires_grad_(False)
        run.plan=locked_plan();run.progress={'updates':0,'trained':False,'unconditional_option':None}
        run.context=lambda *a:None;run.reference=lambda *a:{};run.save=lambda *a,**k:None
        run.binding={'fixture':True};run.rng=np.random.default_rng(3)
        collected=[]
        with tempfile.TemporaryDirectory() as td:
            run.output=Path(td)
            def episode(key,category,video,rate,split,context,anchor,controller):
                if key.endswith('_base'):
                    collected.append((key,policy_hash(run.policy)))
                    i=int(key.split('_c')[1].split('_')[0]);decisions=[]
                    for t in range(32):
                        phi=np.zeros(15);phi[0]=i/4;phi[1]=t/32
                        p=run.policy.probabilities(phi);a=categorical(p,controller.tape[t])
                        decisions.append({'phi':phi.tolist(),'probabilities':p.tolist(),'option':a,
                                          'index':t,'k':t*8,'execution':'on-policy','log_probability':math.log(p[a])})
                    return {'folder':key,'frames':[], 'result':{'schema':EPISODE_SCHEMA,'split':'train',
                        'policy_sha256':policy_hash(run.policy),'random_tape':controller.tape,'decisions':decisions,
                        'scaled_return':float(i),'episode_identity':key}}
                result=deepcopy(controller.base['result']);t,a=controller.intervention
                result['scaled_return']+=float(a-controller.base['result']['decisions'][t]['option'])
                return {'folder':key,'frames':[],'result':result}
            run.episode=episode
            with patch('builtins.print'):run.train()
            self.assertEqual(set(run.progress['snapshots']),{'1','2','3','4'})
            for update,entry in run.progress['snapshots'].items():
                from vvcrl.config import digest
                path=run.output/entry['file'];self.assertEqual(digest(path),entry['sha256'])
                c=torch.load(path,weights_only=True)
                self.assertEqual(c['progress']['updates'],int(update))
        self.assertEqual(len(collected),16);self.assertTrue(run.progress['trained'])
        self.assertEqual(len({p for _,p in collected[:4]}),1)
        for start in range(0,16,4):self.assertEqual(len({p for _,p in collected[start:start+4]}),1)
        self.assertNotEqual(collected[0][1],collected[4][1])

    def test_run_initialization_resume_and_fixed_binding_without_encoder(self):
        from types import SimpleNamespace
        from vvcrl.d5_run import BEST30_FILE_SHA256
        frozen=ActorCritic(D4_STATE).eval().requires_grad_(False)
        prices={str(r):1. for r in (50,80,120,160,200)}
        catalog=SimpleNamespace(check_available=lambda splits:None)
        references=SimpleNamespace(roots=[],entries=[])
        original_load=torch.load
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);checkpoint=td/'frozen.pt';checkpoint.write_bytes(b'fixture')
            cfg={'input':str(td),'tools':str(td),'toolchain':str(td/'toolchain.json'),
                 'd4_checkpoint':str(checkpoint),'d4_checkpoint_sha256':BEST30_FILE_SHA256,
                 'source_manifest':str(td/'source.json'),'source_bundle':str(td/'source.zip'),
                 'source_bundle_sha256':'fixture','output':str(td/'run'),
                 'reference_roots':[],'max_new_encodes':44,'device':'cpu'}
            def load(path,*args,**kwargs):
                if Path(path)==checkpoint:return {'binding':{'binary_sha256':{'encoder':'fixture','decoder':'fixture'}}}
                return original_load(path,*args,**kwargs)
            with patch('vvcrl.d5_run.source_binding',return_value={'source':'fixture'}),\
                 patch('vvcrl.d5_run.load_frozen_d4',return_value=(frozen,prices)),\
                 patch('vvcrl.d5_run.load_toolchain',return_value={}),\
                 patch('vvcrl.d5_run.detector_tools_identity',return_value={}),\
                 patch('vvcrl.d5_run.VideoCatalog',return_value=catalog),\
                 patch('vvcrl.d5_run.training_ground_truth',return_value={'train':{'gt_sha256':'train'}}),\
                 patch('vvcrl.d5_run.validation_ground_truth',return_value={'val':{'gt_sha256':'val'}}),\
                 patch('vvcrl.d5_run.References',return_value=references),\
                 patch('vvcrl.d5_run.torch.load',side_effect=load):
                run=Run(cfg);restored=Run(cfg,resume=True)
                self.assertEqual(run.binding,restored.binding)
                self.assertEqual(policy_hash(run.policy),policy_hash(restored.policy))
                self.assertFalse(restored.progress['trained'])
                self.assertFalse((td/'run/ENCODES.json').exists())
                bad={**cfg,'max_new_encodes':53}
                with self.assertRaises(ValueError):Run(bad,resume=True)


class Train16SelectionTests(unittest.TestCase):
    @staticmethod
    def report(update, rate=-10., ap=1., cap=True):
        return {'update':update,'checkpoint':{'file':str(update)},'policy_sha256':str(update),
                'methods':{'d5':{'all_caps_pass':cap}},
                'comparisons':{'qpa':{'ap50_95':{'bd_rate_percent':rate,'bd_ap_pp':ap}}}}

    def test_selection_cap_domains_ties_and_no_eligible(self):
        from vvcrl.d5_run import select_checkpoint
        reports=[self.report(1),self.report(2,-12.),self.report(3,-50.,cap=False),self.report(4,None)]
        self.assertEqual(select_checkpoint(reports)['selected_update'],2)
        reports=[self.report(i) for i in range(1,5)]
        self.assertEqual(select_checkpoint(reports)['selected_update'],1)
        reports[2]['comparisons']['qpa']['ap50_95']['bd_ap_pp']=2.
        self.assertEqual(select_checkpoint(reports)['selected_update'],3)
        for r in reports:r['methods']['d5']['all_caps_pass']=False
        self.assertIsNone(select_checkpoint(reports)['selected_update'])
        with self.assertRaises(ValueError):select_checkpoint(reports[:-1])

    def test_evaluation_all_checkpoints_resume_and_training_latest_is_preserved(self):
        from vvcrl.config import digest
        with tempfile.TemporaryDirectory() as td:
            run=Run.__new__(Run);run.output=Path(td);run.source={'pin':'fixture'}
            run.binding={'fixture':True};run.rng=np.random.default_rng(2)
            run.policy=OptionPolicy();run.learner=Learner(run.policy)
            run.progress={'updates':4,'trained':True,'snapshots':{},'unconditional_option':1}
            for update in range(1,5):
                with torch.no_grad():run.policy.bias[0]=update
                progress={'updates':update,'trained':update==4}
                path=save_checkpoint(run.output/'snapshots'/str(update),run.learner,run.binding,progress,run.rng)
                run.progress['snapshots'][str(update)]={'file':path.relative_to(run.output).as_posix(),
                    'sha256':digest(path),'policy_sha256':policy_hash(run.policy)}
            final_hash=policy_hash(run.policy);calls=[]
            def save():save_checkpoint(run.output/'checkpoints',run.learner,run.binding,run.progress,run.rng)
            run.save=save
            def evaluate(unconditional=False):
                update=int(run.policy.bias[0].item());calls.append(update)
                self.assertEqual(policy_hash(run.learner.policy),final_hash)
                save()
                restored=Learner(OptionPolicy())
                load_checkpoint(run.output/'checkpoints',restored,run.binding,np.random.default_rng())
                self.assertEqual(policy_hash(restored.policy),final_hash)
                return {**self.report(update,[-8.,-12.,-9.,-7.][update-1]),
                        'policy_sha256':policy_hash(run.policy)}
            run._evaluate_policy=evaluate
            with patch('builtins.print'):
                selected=run.evaluate();again=run.evaluate()
            self.assertEqual(selected['selected_update'],2);self.assertEqual(again,selected)
            self.assertEqual(calls,[1,2,3,4])
            self.assertEqual(policy_hash(run.policy),final_hash)
            self.assertEqual(json.loads((run.output/'VALIDATION.json').read_text())['update'],2)
            snapshot=run.output/run.progress['snapshots']['2']['file']
            snapshot.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):run.evaluate()


class EpisodeFixtureTests(unittest.TestCase):
    def test_runner_schema_accounting_and_paired_prefix(self):
        """Mock native IO tests runner logic only, separate from native smoke."""
        from vvcrl.config import FB,TRAINING_REWARD_PROTOCOL,canonical,digest
        from vvcrl.episode import cache_identity
        from vvcrl.d5_episode import run_episode,verified_episode
        from vvcrl.metrics import coco_ap
        import hashlib
        class FakeNative:
            def __init__(self,encoder,source,folder,profile,rate,feedback):
                self.folder=Path(folder);self.folder.mkdir(parents=True)
                (self.folder/'recon').mkdir()
                self.k=0;self.bits=0;self.profile=profile
                self.stream=self.folder/'stream.266';self.stream.write_bytes(b'')
                for n in ('encoder.log','decoder.log','trace.csv'):(self.folder/n).write_text('unit fixture, not native evidence\n')
                (self.folder/'command.json').write_text('["unit fixture"]')
            def observation(self):
                poc=(self.k//32)*32+31-self.k%32
                return {'schema':'vvc-rl-online/1','k':self.k,'poc':poc,'width':480,'height':320,'ctu':128,
                        'bits_before':self.bits,'qp':[40]*12,'activity':[1.]*12,
                        'slice_qp':40,'temporal_layer':poc%4,'reference':poc%2==0,'slice_type':0}
            def step(self,delta):
                poc=self.observation()['poc'];bits=8*(44+int(delta.sum()));self.bits+=bits
                with self.stream.open('ab') as f:f.write(bytes(bits//8))
                result={'k':self.k,'poc':poc,'bits':bits,'bits_total':self.bits,
                        'winning_qp':(40+delta.reshape(3,4)).tolist()}
                self.k+=1;return result,np.zeros(FB,np.uint16)
            def finish(self):
                return {'bits':self.bits,'actual_kbps':self.bits*30/256/1000,'bitstream_sha256':digest(self.stream)}
            def close(self):pass
        detector=lambda image:np.array([[20.,20.,50.,50.,.9]])
        torch.manual_seed(1);d4=ActorCritic(D4_STATE).eval().requires_grad_(False);policy=OptionPolicy()
        with torch.no_grad():policy.w_roi[14]=2
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);source=td/'source.yuv'
            with source.open('wb') as f:f.truncate(FB*256)
            for name in ('encoder','decoder'):(td/name).write_text('unit fixture')
            boxes=[[[20.,20.,50.,50.,.9]]]*256
            frames=[{'image_id':i+1,'poc':i*6,'video_id':'synthetic_fixture','boxes':[[20.,20.,50.,50.]]} for i in range(3)]
            gt={'protocol':TRAINING_REWARD_PROTOCOL,'frames':frames,
                'gt_sha256':hashlib.sha256(canonical(frames).encode()).hexdigest()}
            predictions=[{'image_id':f['image_id'],'boxes':[[20.,20.,50.,50.,.9]]} for f in frames]
            proof={'protocol':gt['protocol'],'gt_sha256':gt['gt_sha256'],'ground_truth':frames,
                   'predictions':predictions,'metrics':coco_ap(frames,predictions)}
            anchor={'identity':cache_identity(source,Profile(),120,td/'encoder',{},boxes,RewardConfig(GT_REWARD)),
                    'split':'train','training_ap':proof,'bits':256*400,'coding_order':[j*32+31-k for j in range(8) for k in range(32)],
                    'by_poc':{str(i):{'bits':400} for i in range(256)},'task_retention_f1_v2':1.}
            kwargs=dict(encoder=td/'encoder',decoder=td/'decoder',source=source,boxes=boxes,detector=detector,
                        detector_identity={},profile=Profile(),rate=120,gt=gt,anchor=anchor,price=1.,split='train',source_binding={'fixture':True})
            tape=random_plan(5,0)['tape']
            with patch('vvcrl.d5_episode.NativeProcess',FakeNative),patch('vvcrl.d5_episode.verify_decode',return_value=True),\
                 patch('vvcrl.d5_episode.audit_trace',return_value={'qg_mapping_verified':True,'winning_coverage_verified':True}),\
                 patch('vvcrl.d5_episode.validation_ap_prediction',side_effect=lambda d,y:d(y).tolist()),patch('builtins.print'):
                base=run_episode(**kwargs,folder=td/'base',controller=Controller(policy,d4,tape=tape))
                alternative=(base['result']['decisions'][4]['option']+1)%4
                branch=run_episode(**kwargs,folder=td/'branch',controller=Controller(policy,d4,tape=tape,base=base,intervention=(4,alternative)))
            self.assertEqual(base['frames'][:32],branch['frames'][:32])
            self.assertEqual(len(branch['result']['decisions']),32)
            self.assertFalse(any('value' in f or 'log_probability' in f for f in branch['frames']))
            self.assertAlmostEqual(branch['result']['scaled_return'],100*branch['result']['clip_objective']['raw'])
            verified_episode(td/'branch',branch['result']['d5_identity'])
            wrong=deepcopy(branch['result']['d5_identity']);wrong['controller']['intervention'][1]=(alternative+1)%4
            with self.assertRaises(ValueError):verified_episode(td/'branch',wrong)


if __name__=='__main__':unittest.main()

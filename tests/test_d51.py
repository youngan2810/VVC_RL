"""D5.1 mathematical and workflow tests; fixtures are not native RD evidence."""
from copy import deepcopy
import itertools
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from vvcrl import d5, d51
from vvcrl.d51_episode import Controller, object_hash
from vvcrl.d51_run import locked_plan, Run, main

torch.set_num_threads(1)


def fixture(varied=True):
    p = d51.OptionPolicy(); bases, branches = [], []
    for i in range(4):
        phi = np.zeros((32, 15)); phi[:, 0] = (i+1)/4; phi[:, 1] = np.linspace(0, 1, 32)
        probs = p.probabilities(phi); tape = np.linspace(.01, .99, 32)
        decisions = []
        for t, (x, q, u) in enumerate(zip(phi, probs, tape)):
            a = d51.categorical(q, u)
            decisions.append(dict(index=t, k=t*8, phi=x.tolist(), probabilities=q.tolist(),
                                  option=a, execution='on-policy', log_probability=math.log(q[a])))
        ret = float(i) if varied else 2.
        bases.append({'result': dict(schema=d51.EPISODE_SCHEMA, split='train', policy_sha256=d51.policy_hash(p),
                                     decisions=decisions, random_tape=tape.tolist(), scaled_return=ret,
                                     episode_identity=str(i))})
        for t in (2, 20):
            a0 = decisions[t]['option']; q = d51.conditional_proposal(probs[t], a0)
            a = d51.conditional_sample(q, a0, .7)
            branches.append(dict(base_index=i, decision_index=t, alternative=a,
                                 base_identity=str(i), continuation_sha256=d51.policy_hash(p),
                                 conditional_proposal=q.tolist(), proposal_probability=q[a], proposal_uniform=.7,
                                 scaled_return=ret+(i-1.2 if varied else 0.)))
    return p, bases, branches


class ConditionalEstimatorTests(unittest.TestCase):
    def test_two_step_causal_policy_gradient_and_mixture_exact(self):
        p = d51.OptionPolicy()
        with torch.no_grad(): p.w_roi[0] = .17; p.w_bg[1] = -.11
        def state(a=None):
            x = np.zeros(15); x[0] = .4; x[1] = .2 if a is None else (a+1)/5
            return x
        returns = np.asarray([[.2*a-.3*b+.08*a*b for b in range(4)] for a in range(4)])
        old0 = p.probabilities(state()); old1 = np.stack([p.probabilities(state(a)) for a in range(4)])
        exact_objective = sum(p(state())[a]*p(state(a))[b]*returns[a,b] for a,b in itertools.product(range(4),repeat=2))
        exact = d51.flat_gradient(exact_objective, p)
        # Exact on-policy expectation with any action-independent clip baseline.
        on = sum(old0[a]*old1[a,b]*(returns[a,b]+.83)*
                 (p(state())[a]/old0[a]+p(state(a))[b]/old1[a,b])
                 for a,b in itertools.product(range(4),repeat=2))
        # Integrate a common suffix uniform over the UNION of causal CDF breaks.
        breaks = sorted(set([0., 1., *np.cumsum(old1,axis=1).ravel().tolist()]))
        paired = torch.tensor(0.,dtype=torch.float64)
        for A in range(4):
            q = d51.conditional_proposal(old0,A)
            for lo,hi in zip(breaks[:-1],breaks[1:]):
                if hi<=lo: continue
                u=(lo+hi)/2
                suffix=[d51.categorical(old1[a],min(u,np.nextafter(1.,0.))) for a in range(4)]
                baseline=returns[A,suffix[A]]
                for alt in range(4):
                    if alt!=A:
                        paired += old0[A]*(hi-lo)*q[alt]*p(state())[alt]/q[alt]*(returns[alt,suffix[alt]]-baseline)
            for B in range(4):
                q=d51.conditional_proposal(old1[A],B)
                for alt in range(4):
                    if alt!=B:
                        paired += old0[A]*old1[A,B]*q[alt]*p(state(A))[alt]/q[alt]*(returns[A,alt]-returns[A,B])
        gon=d51.flat_gradient(on,p); gp=d51.flat_gradient(paired,p)
        torch.testing.assert_close(gon,exact,rtol=0,atol=1e-14)
        torch.testing.assert_close(gp,exact,rtol=0,atol=1e-14)
        torch.testing.assert_close(.5*(gon+gp),exact,rtol=0,atol=1e-14)

    def test_boundaries_and_excluded_support(self):
        for A in range(4):
            q = d51.conditional_proposal([.4, .2, .2, .2], A)
            self.assertEqual(q[A], 0.)
            self.assertEqual(d51.conditional_sample(q, A, 0.), next(a for a in range(4) if a != A))
            self.assertEqual(d51.conditional_sample(q, A, np.nextafter(1., 0.)), max(a for a in range(4) if a != A))
            for u in np.linspace(0, .999, 100): self.assertNotEqual(d51.conditional_sample(q, A, u), A)
        with self.assertRaises(ValueError): d51.conditional_sample(q, 3, 1.)

    def test_conditional_gradient_and_second_moment_exact(self):
        p = np.array([.4, .1, .3, .2]); q0 = d51.proposal(p)
        outcomes = np.array([-.7, .8, -.1, 1.4])
        score = np.eye(4)-p[None, :]
        exact = (p[:, None]*score*outcomes[:, None]).sum(0)
        for A in range(4):
            qm = d51.conditional_proposal(p, A)
            old = p[:, None]/q0[:, None]*score*(outcomes-outcomes[A])[:, None]
            new = np.zeros_like(old)
            for a in range(4):
                if a != A: new[a] = p[a]/qm[a]*score[a]*(outcomes[a]-outcomes[A])
            np.testing.assert_allclose((qm[:, None]*new).sum(0), exact, atol=1e-15)
            m0 = np.einsum('a,ai,aj->ij', q0, old, old)
            mn = np.einsum('a,ai,aj->ij', qm, new, new)
            np.testing.assert_allclose(mn, (1-q0[A])*m0, atol=1e-15)
            self.assertGreaterEqual(np.linalg.eigvalsh(m0-mn).min(), -1e-14)

    def test_residual_baseline_is_action_independent_exact(self):
        p = np.array([.4, .2, .2, .2]); c = np.array([-.6, -.3])
        values = np.array([[1., -.3, .4, .7], [0., 1., -.5, .2]])
        expected, raw = np.zeros(4), np.zeros(4)
        for a, b in itertools.product(range(4), repeat=2):
            g = np.array([values[0, a], values[1, b]])
            _, adv = d51.residual_baseline(g, c)
            scores = np.eye(4)[[a, b]]-p
            expected += p[a]*p[b]*(adv[:, None]*scores).mean(0)
            raw += p[a]*p[b]*(g[:, None]*scores).mean(0)
        np.testing.assert_allclose(expected, raw, atol=1e-15)

    def test_factor_32_over_m_and_zero_negative_retained(self):
        p, bases, branches = fixture()
        batch = d51.prepare_batch(p, bases, branches, [0., -.1, -.2, -.3])
        on, pair, mix, kl = d51.surrogate_terms(p, *batch)
        expected = 4*sum(p.probabilities(batch[0][b['base_index'], b['decision_index']])[b['alternative']]
                         /b['proposal_probability']*(b['scaled_return']-batch[3][b['base_index']]) for b in branches)
        self.assertAlmostEqual(float(pair.detach()), expected)
        self.assertAlmostEqual(float(mix.detach()), .5*float((on+pair).detach()))
        self.assertAlmostEqual(float(kl.detach()), 0.)
        self.assertEqual(len(batch[-1]), 8)

    def test_reject_wrong_denominator_self_and_historical_schema(self):
        for mutation in ('q', 'self', 'schema'):
            p, bases, branches = fixture()
            if mutation == 'q': branches[0]['proposal_probability'] *= .9
            elif mutation == 'self': branches[0]['alternative'] = bases[0]['result']['decisions'][2]['option']
            else: bases[0]['result']['schema'] = d5.EPISODE_SCHEMA
            with self.assertRaises(ValueError): d51.prepare_batch(p, bases, branches, [0.]*4)


class OptimizerTests(unittest.TestCase):
    def test_line_search_exhaustion_restores_parameters(self):
        p,bases,branches=fixture();batch=d51.prepare_batch(p,bases,branches,[0.]*4)
        initial=d51.policy_hash(p); original=d51.surrogate_terms; calls=[0]
        def reject(*args):
            values=original(*args);calls[0]+=1
            if calls[0]>1: return values[0],values[1],values[2],values[3]+1.
            return values
        with patch('vvcrl.d51.surrogate_terms',side_effect=reject): r=d51.optimize(p,batch)
        self.assertEqual(r['status'],'line-search-exhausted');self.assertEqual(len(r['steps']),21)
        self.assertEqual(initial,d51.policy_hash(p))

    def test_fisher_geometry_armijo_and_actual_kl(self):
        p, bases, branches = fixture(); batch = d51.prepare_batch(p, bases, branches, [0.]*4)
        f = d51.fisher_matrix(p, batch[0])
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(f).min()), -1e-13)
        original = d51.policy_hash(p)
        r = d51.optimize(p, batch)
        self.assertEqual(r['accepted_steps'], 1); self.assertNotEqual(d51.policy_hash(p), original)
        step = r['steps'][-1]
        self.assertLessEqual(step['mean_kl'], .05)
        self.assertGreaterEqual(step['surrogate']-r['surrogate_before']['mixture'], step['armijo_required_gain'])
        self.assertGreater(r['ascent'], 0.)
        np.testing.assert_allclose(r['mixture_gradient'], .5*(np.array(r['on_policy_gradient'])+r['paired_gradient']), atol=1e-13)

    def test_zero_gradient_never_moves(self):
        p, bases, branches = fixture(False); old = d51.policy_hash(p)
        r = d51.Learner(p).update(bases, branches, [0.]*4)
        self.assertEqual(r['status'], 'zero-gradient'); self.assertEqual(old, d51.policy_hash(p))

    def test_nonfinite_fisher_stops_and_zero_curvature_diagnosed(self):
        p, bases, branches = fixture(); batch = d51.prepare_batch(p, bases, branches, [0.]*4)
        old = d51.policy_hash(p)
        with patch('vvcrl.d51.fisher_matrix', return_value=torch.full((33, 33), float('nan'))):
            with self.assertRaises(ValueError): d51.optimize(p, batch)
        self.assertEqual(old, d51.policy_hash(p))
        with patch('vvcrl.d51.fisher_matrix', return_value=torch.zeros((33, 33), dtype=torch.float64)):
            r = d51.optimize(p, batch)
        self.assertEqual(r['status'], 'unreliable-curvature'); self.assertEqual(old, d51.policy_hash(p))

    def test_resume_is_stateless_and_rejects_d5_or_binding_changes(self):
        p = d51.OptionPolicy(); learner = d51.Learner(p); rng = np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as tmp:
            path = d51.save_checkpoint(tmp, learner, {'source': 'a'}, {'updates': 1}, rng)
            self.assertEqual(d51.load_checkpoint(tmp, learner, {'source': 'a'}, rng), {'updates': 1})
            c = torch.load(path, weights_only=True)
            self.assertEqual(c['optimizer'], {'kind': 'stateless-diagonal-Fisher', 'state': {}})
            with self.assertRaises(ValueError): d51.load_checkpoint(tmp, learner, {'source': 'b'}, rng)
            with self.assertRaises(ValueError): d5.load_checkpoint(tmp, d5.Learner(d5.OptionPolicy()), {'source': 'a'}, rng)


class WorkflowTests(unittest.TestCase):
    def test_source_bundle_round_trip_and_tamper_rejection(self):
        import importlib.util
        from vvcrl.config import digest
        from vvcrl.d51_run import source_binding
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('d51_bundle_test',root/'scripts/d51_bundle.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)/'source';target.mkdir()
            for directory in ('vvcrl','native','scripts','tests','vendor/vvenc','docs'): (target/directory).mkdir(parents=True,exist_ok=True)
            (target/'vendor/vvenc/CMakeLists.txt').write_text('fixture')
            for name in ('AGENTS.md','PROBLEM.md','EVIDENCE.md','requirements.txt'): (target/name).write_text('fixture')
            for name in ('D51_FINAL_DESIGN.md','D51_IMPLEMENTATION.md'): (target/'docs'/name).write_bytes((root/'docs'/name).read_bytes())
            (target/'vvcrl/fixture.py').write_text('value=1\n')
            archive=Path(temp)/'source.zip';mod.bundle(target,archive,'a'*40)
            extracted=Path(temp)/'runtime';mod.extract(archive,extracted,digest(archive))
            binding=source_binding(extracted,extracted/'D51_SOURCE.json',archive,digest(archive))
            self.assertEqual(binding['functional_commit'],'a'*40)
            # Exercise the actual notebook source bootstrap for ZIP AND folder,
            # stopping before pip/setup/native work; this is IO, not a Kaggle run.
            import sys
            bootstrap=(root/'scripts/d51_kaggle_bootstrap.py').read_text().split('# Preserve the Kaggle PyTorch/CUDA build.')[0]
            original_path=list(sys.path)
            try:
                for kind,package in (('zip',archive),('folder',extracted)):
                    runtime=Path(temp)/('runtime_'+kind);repacked=Path(temp)/(kind+'_repacked.zip')
                    code=bootstrap.replace('/kaggle/working/d51_runtime',runtime.as_posix()).replace('/kaggle/working/VVC_RL_D51_SOURCE_REPACKED.zip',repacked.as_posix())
                    scope=dict(SOURCE_BUNDLE=str(package),EXPECTED_BUNDLE_SHA256=digest(archive),
                               EXPECTED_SOURCE_MANIFEST_SHA256=digest(extracted/'D51_SOURCE.json'),
                               SOURCE_COMMIT='a'*40,EXPECTED_SOURCE_FINGERPRINT=binding['functional_fingerprint'])
                    exec(code,scope)
                    self.assertEqual(scope['SOURCE_ORIGINAL_SHA_VERIFIED'],kind=='zip')
                    self.assertEqual((runtime/'vvcrl/fixture.py').read_text(),'value=1\n')
            finally:sys.path[:]=original_path
            (extracted/'vvcrl/fixture.py').write_text('value=2\n')
            with self.assertRaises(ValueError): source_binding(extracted,extracted/'D51_SOURCE.json',archive,digest(archive))

    def test_alias_requires_all_eight_actual_controls_and_full_state(self):
        from vvcrl.d51_evidence import exact_alias_certificate,frozen_d4_replay
        from vvcrl.config import FB,Profile,D4_STATE,RewardConfig,GT_REWARD,atomic_json
        from vvcrl.state import StateBuilder
        class FrozenFixture(torch.nn.Module):
            def act(self,x,g,deterministic=True): return {'actions':np.full(12,3,dtype=np.int64)}
        p=d51.OptionPolicy();d4=FrozenFixture()
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'bridge').mkdir();source=folder/'source.yuv'
            with source.open('wb') as f: f.seek(256*FB-1);f.write(b'\0')
            boxes=[[] for _ in range(256)];physical={'fixture':'synthetic-native-history-only'}
            control=Controller(p,d4,tape=[.1]*32);state=StateBuilder(source,boxes,256,160,1.,D4_STATE,RewardConfig(GT_REWARD))
            frames=[]
            try:
                for k in range(256):
                    obs=dict(schema='vvc-rl-online/1',episode='fixture',k=k,poc=k,width=480,height=320,ctu=128,
                             bits_before=k*100,qp=[30]*12,activity=[1.]*12,slice_type=1,slice_qp=30,temporal_layer=0,reference=True)
                    x,g=state.build(obs);delta=control.action(k,x,g)
                    out=dict(episode='fixture',k=k,poc=k,bits=100,bits_total=(k+1)*100,winning_qp=[[31]*4]*3)
                    frame=dict(k=k,poc=k,bits=100,bits_total=(k+1)*100,winning_qp=out['winning_qp'],
                               state_sha256=hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest(),requested_delta=delta.tolist())
                    frames.append(frame);state.advance(obs,delta,out)
                    atomic_json(folder/'bridge'/f'obs_{k}.json',obs);atomic_json(folder/'bridge'/f'out_{k}.json',out)
                    atomic_json(folder/'bridge'/f'action_{k}.json',dict(episode='fixture',k=k,poc=k,deltas=delta.tolist()))
            finally:state.close()
            atomic_json(folder/'command.json',Profile().command('/encoder',str(source),'/stream',160))
            atomic_json(folder/'SEAL.json',{'fixture':True})
            result=dict(identity=physical,policy_sha256=d51.policy_hash(p),random_tape=[.1]*32,split='train',rate=160,
                        decisions=control.decisions,episode_identity='fixture')
            base=dict(result=result,frames=frames,folder=str(folder));context=(source,boxes,{'gt_sha256':'fixture'},physical)
            certificate=exact_alias_certificate(base,0,1,context,p,d4,1.)
            self.assertEqual(certificate['replayed_pictures'],8)
            self.assertEqual(len(certificate['control_inputs']),8)
            old_frames=[{**f,'native_feedback':{'winning_qp':f['winning_qp']},'state_sha256':'old-runtime'} for f in frames]
            for f in old_frames: f.pop('winning_qp')
            proof=frozen_d4_replay({**base,'frames':old_frames},context,d4,1.)
            self.assertEqual(proof['pictures'],256);self.assertEqual(len(proof['current_phi']),32)
            # Equal first seven maps is insufficient; the last request differs.
            frames[7]['requested_delta']=[2]*12
            atomic_json(folder/'bridge/action_7.json',dict(episode='fixture',k=7,poc=7,deltas=[2]*12))
            self.assertIsNone(exact_alias_certificate(base,0,1,context,p,d4,1.))

    def test_notebook_cells_compile_and_experiments_default_off(self):
        import importlib.util
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('d51_notebook_builder',root/'scripts/make_d51_notebook.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        n=module.notebook(root,{'functional_fingerprint':'f'*64},'a'*64,'b'*64,'c'*40)
        for cell in n['cells'][1:]: compile(cell['source'],'D51 cell','exec')
        scope={};exec(n['cells'][1]['source'],scope)
        for flag in ('RUN_TRAINING','RUN_VALIDATION','RUN_UNCONDITIONAL','RUN_TEST30'): self.assertFalse(scope[flag])
        self.assertNotIn('main(args)',n['cells'][3]['source'])
        self.assertIn('--authorize-training',n['cells'][4]['source'])
        self.assertNotIn('--validate',n['cells'][4]['source'])

    def test_test_entry_points_refuse_without_approval(self):
        from vvcrl.d51_test import evaluate_test,test_plan
        from vvcrl.d51_test_data import prepared_test_clip,test_ground_truth
        with self.assertRaises(PermissionError): evaluate_test(None)
        with self.assertRaises(PermissionError): test_plan()
        with self.assertRaises(PermissionError): prepared_test_clip('', '', '', 256, None)
        with self.assertRaises(PermissionError): test_ground_truth('',256)

    def test_controller_preserves_full_d4_actions_and_option_clock(self):
        from vvcrl.model import ActorCritic
        from vvcrl.config import D4_STATE
        from vvcrl.state import areas
        from vvcrl.d5_episode import Controller as OldController
        d4=ActorCritic(D4_STATE).eval().requires_grad_(False); p=d51.OptionPolicy()
        old=OldController(p,d4,constant=0,deterministic=True); new=Controller(p,d4,constant=0,deterministic=True)
        for k in range(32):
            x=np.zeros((11,3,4),np.float32);x[7]=areas()/128**2;x[0,0]=1
            g=np.zeros(20,np.float32);g[1]=k/256;g[18]=(k-4)/256
            if k%8==0: old.constant=new.constant=(0,2,3,1)[k//8]
            np.testing.assert_array_equal(old.action(k,x,g),new.action(k,x,g))
        self.assertEqual([d['k'] for d in new.decisions],[0,8,16,24])
        self.assertEqual(len(new.observations),32)

    def test_schedule_matches_d5_and_validation_is_post_training(self):
        from vvcrl.d5_run import locked_plan as old_plan
        plan = locked_plan()
        self.assertEqual(plan['schedule'], old_plan()['schedule'])
        self.assertEqual(len({i['video'] for i in plan['schedule']}), 16)
        self.assertEqual(plan['maximum_unconditional_encodes'], 40)
        self.assertEqual(plan['maximum_test_encodes'], 150)
        run = object.__new__(Run); run.progress = {'trained': False}
        with self.assertRaises(ValueError): run.evaluate()

    def test_dry_run_no_agent_update(self):
        with patch('vvcrl.d51_run.Run', side_effect=AssertionError('must not construct training Run')):
            with patch('builtins.print'): main(['--dry-run'])

    def test_ledger_counts_failed_attempts_and_separate_control_budget(self):
        run = object.__new__(Run); run.cfg = {'max_new_encodes': 1}
        exports=[]
        run.save=lambda: exports.append(json.loads((run.output/'ENCODES.json').read_text()))
        with tempfile.TemporaryDirectory() as tmp:
            run.output = Path(tmp)
            run.begin_encode('a', 'train')
            self.assertEqual(exports[0][0]['status'],'reserved-before-native-launch')
            with self.assertRaises(RuntimeError): run.begin_encode('a', 'train')
            with self.assertRaises(RuntimeError): run.begin_encode('b', 'train')
            run.begin_encode('u2', 'unconditional')


if __name__ == '__main__': unittest.main()

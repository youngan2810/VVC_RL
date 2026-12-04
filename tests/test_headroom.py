"""Focused deterministic experiment tests. No native encode or Agent training."""
import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import zipfile,hashlib,importlib.util
import torch
from vvcrl.headroom import locked_plan,Ledger,alias_certificate,execute,Run
from vvcrl.headroom_episode import Controller,object_hash
from vvcrl.headroom_analysis import ranking_loss,nested_lovo,analyze
from vvcrl.state import areas
from vvcrl.headroom_inputs import stage_headroom_references,verify_reference_containers,selected_references

class D4:
    def act(self,x,g,deterministic=False):
        assert deterministic
        return {'actions':np.where(x[0].ravel()>0,2,3)}

def states():
    x=np.zeros((11,3,4));x[7]=areas()/128**2;x[0,0,0]=1;g=np.zeros(20)
    return x,g

class Tests(unittest.TestCase):
    def test_plan_is_fixed_without_outcome_access(self):
        p=locked_plan();self.assertEqual(p,locked_plan());self.assertFalse(p['outcome_selection'])
        self.assertEqual(p['cases'],[
            {'video':'00ca8821-db8033d5','rate':50,'contexts':[5,23]},
            {'video':'00de601c-cfa2404b','rate':80,'contexts':[13,19]},
            {'video':'00e8c106-e197c4b1','rate':120,'contexts':[3,17]},
            {'video':'00a395fe-d60c0b47','rate':200,'contexts':[0,29]}])
        self.assertEqual(p['maximum_new_native_attempts'],28)

    def test_o0_equivalence_and_no_fake_probability_records(self):
        d4=D4();c=Controller(d4);x,g=states()
        for k in range(256):np.testing.assert_array_equal(c.action(k,x,g),d4.act(x,g,deterministic=True)['actions']-2)
        self.assertEqual(len(c.decisions),32)
        self.assertNotIn('probabilities',c.decisions[0]);self.assertNotIn('log_probability',c.decisions[0])

    def test_duration_current_roi_and_live_d4_suffix(self):
        d4=D4();base={'result':{'episode_identity':'base','headroom_identity':{'controller':{'intervention':None,'d4_model_sha256':'d4'}}}}
        with patch('vvcrl.headroom_episode.model_hash',return_value='d4'):
            c=Controller(d4,base=base,intervention=(2,2))
        x,g=states();forced=[]
        for k in range(256):
            if k==18:x[0]=1
            delta=c.action(k,x,g)
            if 16<=k<24:
                forced.append(k);np.testing.assert_array_equal(delta,np.where(x[0].ravel()>0,-1,1))
            else:np.testing.assert_array_equal(delta,d4.act(x,g,deterministic=True)['actions']-2)
        self.assertEqual(forced,list(range(16,24)))
        x[0]=0;np.testing.assert_array_equal(c.action(256,x,g),np.ones(12))

    def test_prefix_state_and_feedback_mismatch_rejected(self):
        c=Controller(D4());c.base={'frames':[{'poc':3,'state_sha256':'good','bits_total':14,'bits':4}]};c.intervention=(1,2)
        c.check_state_prefix(0,3,'good',10)
        with self.assertRaises(ValueError):c.check_state_prefix(0,3,'bad',10)
        with self.assertRaises(ValueError):c.check_state_prefix(0,3,'good',11)

    def test_alias_does_not_accept_stochastic_labels(self):
        with self.assertRaises(ValueError):alias_certificate({'result':{'schema':'d5-native-episode/1'}},2,1,(None,None,None,None),D4(),1.)

    def test_ledger_durable_before_launch_and_no_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);saved=[];l=Ledger(p,lambda:saved.append(json.loads((p/'ENCODES.json').read_text())))
            for i in range(28):l.reserve(str(i),{'id':i})
            self.assertEqual(len(saved[-1]),28)
            with self.assertRaises(RuntimeError):l.reserve('28',{})
            with self.assertRaises(RuntimeError):l.reserve('0',{})
            self.assertEqual(len(Ledger(p,lambda:None).read()),28)

    def test_ranking_gradient_finite_difference(self):
        rng=np.random.default_rng(1);m=rng.normal(size=(3,4,7));q=rng.normal(size=(3,4));w=rng.normal(size=7)
        loss,g=ranking_loss(w,m,q,.1);num=[]
        for j in range(7):
            e=np.eye(7)[j]*1e-6;num.append((ranking_loss(w+e,m,q,.1)[0]-ranking_loss(w-e,m,q,.1)[0])/2e-6)
        np.testing.assert_allclose(g,num,rtol=1e-6,atol=1e-7)

    def test_zero_signal_does_not_force_nonzero_option(self):
        x=np.zeros((8,15));q=np.zeros((8,4));videos=np.repeat(['a','b','c','d'],2)
        p,f=nested_lovo(x,q,videos)
        for actions in p.values():np.testing.assert_array_equal(actions,0)

    def test_nested_preprocessing_and_selection_do_not_leak_outer_labels(self):
        rng=np.random.default_rng(3);x=rng.normal(size=(8,15));q=rng.normal(size=(8,4));v=np.repeat(['a','b','c','d'],2)
        pred,folds=nested_lovo(x,q,v)
        other=q.copy();other[v=='a']+=np.array([100,-40,50,-90])
        pred2,folds2=nested_lovo(x,other,v)
        for name in pred:np.testing.assert_array_equal(pred[name][v=='a'],pred2[name][v=='a'])
        self.assertEqual(folds[0],folds2[0])
        for model in folds[0]['models'].values():np.testing.assert_allclose(model['mean'],x[v!='a'].mean(0))

    def test_incomplete_action_table_rejected(self):
        with self.assertRaises(ValueError):analyze([],Path('.'))

    def test_complete_zero_table_regret_and_no_bd_claim(self):
        table=[]
        for i in range(8):
            actions=[dict(option=a,return_value=0.,within_cap=True,ap50=0.5,ap50_95=.25,actual_kbps=50.,
                          delta_ap50_95_pp=0.,delta_bits=0,bits=400000,cap_bits=435200,
                          advantage=0.,regret=0.,pareto_ap50_95=True,alias_certificate=None) for a in range(4)]
            for a in actions:a['return']=a.pop('return_value')
            table.append({'video':str(i//2),'rate':50,'context':i,'phi':[0.]*15,'actions':actions,'best_options':[0,1,2,3]})
        with tempfile.TemporaryDirectory() as temp:
            r=analyze(table,Path(temp));self.assertEqual(r['recommendation'],'NO_MATCHED_REWARD_HEADROOM')
            self.assertEqual(r['comparisons']['contextual']['mean_regret'],0)
            self.assertIsNone(r['bd_rate']);self.assertFalse(r['automatic_training_authorized'])

    def test_zip_stages_only_locked_refs_and_verifies_container_at_use_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'refs.zip';bind=b'{}';entries=[];cases=[]
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('TRAIN_BINDING.json',bind)
                for i in range(5):
                    entries.append({'method':'qpa','split':'train','video':str(i),'rate':50,'folder':'ref'+str(i)})
                    z.writestr('ref'+str(i)+'/tiny',str(i))
                    if i<4:cases.append({'video':str(i),'rate':50})
                z.writestr('D5_CACHE_INVENTORY.json',json.dumps({'verified':entries}))
            expected=hashlib.sha256(p.read_bytes()).hexdigest()
            staged=stage_headroom_references(p,root/'staged',cases,hashlib.sha256(bind).hexdigest(),expected)
            self.assertFalse((staged/'ref4').exists())
            import vvcrl.headroom_inputs as inputs
            with patch.object(inputs,'sha',wraps=inputs.sha) as spy:
                verify_reference_containers([staged]);verify_reference_containers([staged]);self.assertEqual(spy.call_count,1)
            p.write_bytes(p.read_bytes()+b'changed')
            with self.assertRaises(ValueError):verify_reference_containers([staged])

    def test_selected_metadata_never_opens_unused_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'TRAIN_BINDING.json').write_text(json.dumps({'binary_sha256':{'decoder':'decoder'}}))
            index=[]
            for i in range(5):
                index.append({'method':'qpa','split':'train','video':str(i),'rate':50,'folder':'ref'+str(i)})
                if i==0:
                    (root/'ref0').mkdir();(root/'ref0/result.json').write_text(json.dumps({'model_sha256':None,'requested_action_distribution':{'0':1.}}))
            (root/'D5_CACHE_INVENTORY.json').write_text(json.dumps({'verified':index}))
            refs=selected_references(SimpleNamespace(References=type('References',(),{})),SimpleNamespace(VerifiedMap=lambda k:{}),
                [root],[{'video':'0','rate':50}],None,{'decoder':'decoder'},None)
            self.assertEqual(len(refs.entries),1)

    def test_notebook_embeds_bound_extension_no_training_entry(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('headroom_builder',root/'scripts/make_headroom_notebook.py')
        b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
        n=json.loads(b.build().read_text())
        for c in n['cells'][1:]:compile(c['source'],'Headroom cell','exec')
        env={};exec(n['cells'][1]['source'],env)
        self.assertTrue(env['RUN_HEADROOM']);self.assertFalse(env['RUN_TRAINING']);self.assertFalse(env['RUN_NATIVE_SMOKE']);self.assertFalse(env['RUN_TEST30'])
        self.assertEqual(env['MAX_NEW_ENCODES'],28)
        self.assertIn('experiment.execute(',n['cells'][3]['source'])

    def test_launcher_complete_and_failure_safe_exports_without_native(self):
        from vvcrl.d51_launch import error_export
        for fail in (False,True):
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);out=root/'run';events=[]
                class FixtureRun:
                    def __init__(self,*args,**kwargs):
                        out.mkdir();self.progress={'completed':[]};self.ledger=SimpleNamespace(read=lambda:[])
                    def collect(self):
                        events.append('collect')
                        if fail:raise ValueError('fixture interrupted before completion')
                        return []
                    def close(self):events.append('close')
                layer=SimpleNamespace(pack_recovery=lambda *a:events.append('recovery'),final_export=error_export)
                with patch('vvcrl.headroom.Run',FixtureRun),patch('vvcrl.headroom_analysis.analyze',return_value={'fixture':True}):
                    if fail:
                        with self.assertRaises(RuntimeError):execute({'output':str(out)},layer,{},authorized=True,destination=root/'safe.zip')
                    else:execute({'output':str(out)},layer,{},authorized=True,destination=root/'safe.zip')
                self.assertEqual(events,['collect','close','recovery']);self.assertTrue((root/'safe.zip').is_file())
                self.assertEqual(json.loads((out/'SUMMARY.json').read_text())['status'],'FAIL' if fail else 'COMPLETED')

    def test_launcher_requires_explicit_experiment_flag(self):
        with self.assertRaises(PermissionError):execute({},None,{})

    def test_another_frozen_checkpoint_is_not_an_allowed_override(self):
        with self.assertRaisesRegex(ValueError,'original frozen D4 best30'):
            Run({'max_new_encodes':28,'donor_roots':[],'d4_checkpoint_sha256':'other'},None,{})

    def test_collector_covers_exact_four_bases_and_24_alternatives(self):
        with tempfile.TemporaryDirectory() as temp:
            run=object.__new__(Run);run.output=Path(temp);run.plan=locked_plan();run.d4=D4()
            run.progress={};run.cfg={'reference_roots':[]};run.prices={str(r):1. for r in (50,80,120,200)}
            run.context=lambda *a:();run.qpa=lambda *a:{};run.save=lambda:None;seen=[]
            def episode(key,case,context,anchor,controller):
                seen.append((key,controller.intervention))
                return {'result':{'episode_identity':key,'headroom_identity':{'controller':{'intervention':None,'d4_model_sha256':'d4'}}}}
            run.episode=episode
            with patch('vvcrl.headroom.alias_certificate',return_value=None),patch('vvcrl.headroom_episode.model_hash',return_value='d4'),\
                 patch('vvcrl.headroom_analysis.context_record',return_value={'actions':[{'return':0.}]*4}):
                table=run.collect()
            self.assertEqual(len(seen),28);self.assertEqual(sum(v is None for _,v in seen),4)
            self.assertEqual(len(table),8);self.assertTrue(run.progress['collection_complete'])

    def test_alias_full_prefix_and_final_window_control_are_required(self):
        # Synthetic recorded history fixture, never a native encode or outcome claim.
        from vvcrl.config import FB,Profile,D4_STATE,RewardConfig,GT_REWARD,atomic_json
        from vvcrl.state import StateBuilder
        from vvcrl.model import model_hash
        class FixtureD4(torch.nn.Module):
            def act(self,x,g,deterministic=True):return {'actions':np.full(12,3,np.int64)}
        d4=FixtureD4()
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'bridge').mkdir();source=folder/'source.yuv'
            with source.open('wb') as stream:stream.seek(256*FB-1);stream.write(b'\0')
            boxes=[[] for _ in range(256)];physical={'fixture':'history-only'}
            controller=Controller(d4);state=StateBuilder(source,boxes,256,80,1.,D4_STATE,RewardConfig(GT_REWARD));frames=[]
            try:
                for k in range(256):
                    obs=dict(schema='vvc-rl-online/1',episode='fixture',k=k,poc=k,width=480,height=320,ctu=128,bits_before=k*100,
                        qp=[30]*12,activity=[1.]*12,slice_type=1,slice_qp=30,temporal_layer=0,reference=True)
                    x,g=state.build(obs);delta=controller.action(k,x,g)
                    out=dict(episode='fixture',k=k,poc=k,bits=100,bits_total=(k+1)*100,winning_qp=[[31]*4]*3)
                    frames.append(dict(k=k,poc=k,bits=100,bits_total=(k+1)*100,winning_qp=out['winning_qp'],
                        state_sha256=hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest(),requested_delta=delta.tolist()))
                    atomic_json(folder/'bridge'/f'obs_{k}.json',obs);atomic_json(folder/'bridge'/f'out_{k}.json',out)
                    atomic_json(folder/'bridge'/f'action_{k}.json',dict(episode='fixture',k=k,poc=k,deltas=delta.tolist()));state.advance(obs,delta,out)
            finally:state.close()
            atomic_json(folder/'command.json',Profile().command('/encoder',str(source),'/stream',80));atomic_json(folder/'SEAL.json',{'fixture':True})
            result=dict(schema='deterministic-headroom-native/1',identity=physical,rate=80,reward_price=1.,episode_identity='fixture',
                headroom_identity={'controller':controller.identity(),'source_binding':{'fixture':True}},training_ap={'gt_sha256':'fixture','ground_truth':[]})
            base={'result':result,'frames':frames,'folder':str(folder)};context=(source,boxes,{'gt_sha256':'fixture','frames':[]},physical)
            proof=alias_certificate(base,2,1,context,d4,1.);self.assertEqual(proof['prefix_and_window_replayed'],24)
            frames[23]['requested_delta']=[2]*12
            atomic_json(folder/'bridge/action_23.json',dict(episode='fixture',k=23,poc=23,deltas=[2]*12))
            self.assertIsNone(alias_certificate(base,2,1,context,d4,1.))

if __name__=='__main__':unittest.main()

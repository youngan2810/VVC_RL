"""D7.2 mathematical, causal-state, PPO and checkpoint contracts; no codec training."""
from dataclasses import asdict
from pathlib import Path
import tempfile, unittest
from unittest.mock import patch
import numpy as np
import torch
from torch.distributions import Categorical
from vvcrl.config import (D72_STATE,D7_STATE,D51B_STATE,D51_ROI_BINS,D72_BG_BINS,
    D72_PART_MODES,FB,W,H,CTU,QG_N,QG_NY,QG_NX,state_shape,resolve_ppo_config,
    resolve_reward_config,canonical)
from vvcrl.importance import luma_local_activity_qg64
from vvcrl.model import ActorCritic,model_hash
from vvcrl.ppo import PPO,residual_mechanics_ok
from vvcrl.state import StateBuilder
from vvcrl.train import save_checkpoint,load_checkpoint
from vvcrl.reward import RatePrices,ProgressiveBudget,reward,clip_objective
from vvcrl.collect import load_batches

def _single_gpu_transport_fixture(spec):
    # CPU-only transport probe: does not claim detector/native/GPU verification.
    import os,time
    start=time.monotonic();time.sleep(.02)
    return {'pid':os.getpid(),'device':spec['device'],'seed':spec['seed'],
            'video':spec['video'],'start':start,'end':time.monotonic()}

class D72Contracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(72)

    def states(self,n=32):
        rng=np.random.default_rng(72)
        x=torch.tensor(rng.uniform(0,1,(n,10,QG_NY,QG_NX)),dtype=torch.float32)
        x[:,6]=1.;x[:,6,:,-1]=.5
        g=torch.zeros(n,23);g[:,0]=torch.linspace(np.log(50/120),np.log(200/120),n)
        g[:,5]=.5;g[:,6]=5/7;g[:,7]=0;g[::2,6]=0;g[::2,7]=1
        return x,g

    def batch(self,m,n=64):
        x,g=self.states(n)
        with torch.no_grad():o=m.evaluate(x,g)
        rng=np.random.default_rng(72)
        b={k:o[k].numpy() for k in ("actions","log_prob","value")}
        b.update(x=x.numpy(),g=g.numpy(),reward=rng.normal(0,1,n).astype(np.float32),
            done=np.arange(n)%32==31,aux_target=np.full((n,5,8),.5,np.float32),
            aux_weight=np.ones((n,5,8),np.float32))
        return b

    def test_defaults_are_versioned_and_old_defaults_unchanged(self):
        self.assertEqual(state_shape(D72_STATE),(10,23))
        self.assertEqual(state_shape(D7_STATE),(9,23))
        for v,c in ((D72_STATE,.03),(D7_STATE,.08),(D51B_STATE,.025)):
            self.assertEqual(resolve_reward_config(v).rate_save_coef,c)
        self.assertEqual(resolve_ppo_config(D72_STATE).entropy_coef,.005)
        self.assertEqual(resolve_ppo_config(D7_STATE).entropy_coef,.001)

    def test_vectorized_activity_exact_at_partial_right_edge(self):
        rng=np.random.default_rng(9)
        for y in (rng.integers(0,256,(H,W),dtype=np.uint8),np.full((H,W),120,np.uint8),
                  np.tile(np.arange(W)%256,(H,1)).astype(np.uint8),
                  np.pad(np.ones((H,32),np.uint8)*255,((0,0),(448,0)))):
            a=y.astype(np.float32)
            old=np.asarray([[a[r:r+64,c:c+64].var() for c in range(0,W,64)] for r in range(0,H,64)],np.float32)
            expected=np.clip(np.log((old+1e-6)/(float(np.median(old))+1e-6)),-4,4)/4
            np.testing.assert_allclose(luma_local_activity_qg64(y),expected,rtol=0,atol=1e-6)

    def test_soft_warmstart_guard_band_and_all_zero_one_importance(self):
        m=ActorCritic(D72_STATE);x,g=self.states(10)
        x[:,0]=torch.tensor([.0,.249,.25,.30,.349,.35,.7,1.]).repeat(5,1)
        o=m.evaluate(x,g,deterministic=True)
        for i,a in enumerate(o["actions"].tolist()):
            expected=(-3,5,(0,1)) if i%2==0 else (0,6,(2,0))
            self.assertEqual((D51_ROI_BINS[a[0]],D72_BG_BINS[a[1]],D72_PART_MODES[a[2]]),expected)
        pm=o["part_modes"].reshape(10,5,8)
        self.assertTrue((pm[:,:,2:5]==0).all())
        for k in ("roi_logits","bg_logits","part_logits"):
            top=o[k].topk(2).values;gap=top[:,0]-top[:,1]
            self.assertTrue(((gap>.20)&(gap<.40)).all())
        for val in (0.,1.):
            x[:,0]=val;o=m.evaluate(x,g)
            self.assertTrue(torch.isfinite(o["value"]).all())
            self.assertTrue(torch.isfinite(o["log_prob"]).all())

    def test_ar_chain_rule_normalization_replay_and_qp_conditioning(self):
        m=ActorCritic(D72_STATE);x,g=self.states(140)
        actions=torch.cartesian_prod(torch.arange(5),torch.arange(7),torch.arange(4))
        x=x[:1].repeat(140,1,1,1);g=g[:1].repeat(140,1)
        o=m.evaluate(x,g,actions)
        expected=sum(Categorical(logits=o[k]).log_prob(actions[:,j]) for j,k in enumerate(("roi_logits","bg_logits","part_logits")))
        torch.testing.assert_close(o["log_prob"],expected,rtol=0,atol=1e-6)
        self.assertAlmostEqual(float(o["log_prob"].exp().sum()),1.,places=6)
        self.assertGreater(float((o["part_logits"][0]-o["part_logits"][-1]).abs().max()),1e-6)
        expected_h=sum(Categorical(logits=o[k]).entropy() for k in ("roi_logits","bg_logits","part_logits"))/3
        torch.testing.assert_close(o["entropy_mean"],expected_h)
        for det in (False,True):
            a=m.evaluate(x,g,deterministic=det);b=m.evaluate(x,g,a["actions"])
            for k in ("value","log_prob"):torch.testing.assert_close(a[k],b[k],rtol=0,atol=1e-6)
        with self.assertRaises(ValueError):m.evaluate(x,g,torch.zeros(140,5,dtype=torch.long))
        with self.assertRaises(ValueError):m.evaluate(x,g,torch.full((140,3),9,dtype=torch.long))

    def test_optimizer_partition_and_all_nine_heads_learn(self):
        m=ActorCritic(D72_STATE);p=PPO(m)
        self.assertIsInstance(p.optimizer,torch.optim.AdamW)
        groups=p.optimizer.param_groups
        self.assertEqual([q["name"] for q in groups],["actor_skip","actor_trunk","critic"])
        np.testing.assert_allclose([q["lr"] for q in groups],[.0015,.00015,.0003],rtol=1e-12)
        self.assertEqual([q["weight_decay"] for q in groups],[0.,.0002,0.])
        ids=[id(t) for q in groups for t in q["params"]]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(set(ids),set(map(id,m.parameters())))
        stats=p.update(self.batch(m))
        self.assertTrue(residual_mechanics_ok(m,stats))
        self.assertEqual(set(stats["learning_diagnostics"]["head_behavior_before_update"]),{"roi","bg","part"})
        for name in ("roi_head","bg_head","part_head","roi_head_lo","bg_head_lo","part_head_lo","skip_roi","skip_bg","skip_part"):
            self.assertGreater(stats["module_diagnostics"][name]["policy_loss_grad_norm_mean"],0,name)
            self.assertGreater(stats["module_diagnostics"][name]["parameter_max_change"],0,name)

    def test_state_partition_feedback_causal_and_copied(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"clip.yuv";f.write_bytes(bytes([120])*FB*2)
            s=StateBuilder(f,None,2,120,1.,D72_STATE)
            ev=dict(schema="vvc-rl-online/1",k=0,poc=0,bits_before=0,width=W,height=H,ctu=CTU,
                qp=[32]*12,activity=[100]*12,slice_qp=32,temporal_layer=0,reference=True,slice_type=2)
            try:
                x,g=s.build(ev);self.assertEqual(x.shape,(10,5,8));self.assertTrue((x[9]==0).all())
                pm=np.tile([-1,0,2,0,0,0,0,0],5)
                s.advance(ev,np.zeros(40),dict(k=0,poc=0,bits=10,bits_total=10,winning_qp=np.full((5,8),32)),part_modes=pm)
                pm[:]=0
                x2,_=s.build(dict(ev,k=1,poc=1,bits_before=10))
                np.testing.assert_array_equal(x2[9],np.tile([-.5,0,1,0,0,0,0,0],(5,1)))
                np.testing.assert_array_equal(x2[6,:,-1],.5)
                self.assertIsNone(s.boxes)
            finally:s.close()

    def test_resume_exact_and_reject_d7_before_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            m=ActorCritic(D72_STATE);p=PPO(m);p.update(self.batch(m))
            bind=dict(state_version=D72_STATE,ppo=asdict(p.config),reward=asdict(resolve_reward_config(D72_STATE)))
            path=Path(d)/"val_update000005.pt"
            save_checkpoint(path,m,p,RatePrices(),5,40,bind,None,72)
            restored=ActorCritic(D72_STATE);rp=PPO(restored);load_checkpoint(path,restored,rp,bind)
            self.assertEqual(model_hash(m),model_hash(restored))
            self.assertTrue(path.with_suffix(".identity.json").is_file())
            b=self.batch(m);rng=torch.get_rng_state();p.update(b);torch.set_rng_state(rng);rp.update(b)
            self.assertEqual(model_hash(m),model_hash(restored))
            old=ActorCritic(D7_STATE);before=model_hash(old)
            with self.assertRaises(ValueError):load_checkpoint(path,old,PPO(old),dict(bind,state_version=D7_STATE))
            self.assertEqual(before,model_hash(old))

    def test_reward_conservation_with_d72_coefficient(self):
        c=resolve_reward_config(D72_STATE);n=64;budget=120000*n/30;price=1.5
        anchor=dict(bits=256000,coding_order=list(range(n)),by_poc={str(i):dict(bits=4000) for i in range(n)},by_gop={"0":.6,"1":.7})
        for bits in (3000,4500):
            pb=ProgressiveBudget(n,budget,c,anchor);total=0;rs=0.
            for k in range(n):
                total+=bits;ctx=pb.step(k,bits,total);end=(k+1)%32==0
                sc=(.65 if k<32 else .75) if end else 0
                asc=(.6 if k<32 else .7) if end else 0
                rs+=reward(sc,asc,bits,4000,n,budget,price,config=c,terminal=k==n-1,total_bits=total,
                    anchor_total_bits=anchor["bits"],progress=ctx,gop_weight=.5 if end else 0)["raw"]
            self.assertAlmostEqual(rs,clip_objective(.7,.65,total,anchor["bits"],budget,price,c)["raw"],places=10)

    def test_rollout_loader_new_schema(self):
        m=ActorCritic(D72_STATE);b=self.batch(m,32);c=resolve_reward_config(D72_STATE)
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d)/"rollout.npz",**b)
            proof=dict(split="train",state_version=D72_STATE,reward_config=asdict(c),reward_scale=100.,model_sha256=model_hash(m),deterministic=False,identity={"profile":{"frames":32}})
            rows=[dict(folder=d,result=proof)]
            with patch("vvcrl.collect.verified_result",return_value=proof):
                out=load_batches(rows,expected_split="train",state_version=D72_STATE,expected_model=model_hash(m))
                self.assertEqual(out["actions"].shape,(32,3))
                with self.assertRaises(ValueError):load_batches(rows,state_version=D7_STATE)

    def test_rate_dependent_argmax_can_flip_under_synthetic_ppo(self):
        # A controlled one-step bandit checks trainability, not video coding gains.
        m=ActorCritic(D72_STATE);p=PPO(m);x,g=self.states(256)
        g[:,6]=5/7;g[:,7]=0;g[::2,0]=np.log(50/120);g[1::2,0]=np.log(200/120)
        target=torch.where(g[:,0]<0,6,5)
        # Isolate skip adaptation while keeping the actual PPO loss, clipping and AdamW.
        for group in p.optimizer.param_groups:
            if group["name"]!="actor_skip":group["lr"]=0.
        before=m.skip_bg.weight.detach().clone()
        for _ in range(20):
            with torch.no_grad():o=m.evaluate(x,g)
            b={k:o[k].numpy() for k in ("actions","log_prob","value")}
            b.update(x=x.numpy(),g=g.numpy(),reward=(o["actions"][:,1]==target).float().numpy(),
                done=np.ones(256,bool),aux_target=np.zeros((256,5,8),np.float32),aux_weight=np.zeros((256,5,8),np.float32))
            p.update(b)
            with torch.no_grad():act=m.evaluate(x,g,deterministic=True)["actions"][:,1]
            if torch.equal(act,target):break
        self.assertTrue(torch.equal(act,target),"Synthetic content/rate-dependent target never became argmax")
        self.assertGreater(float((m.skip_bg.weight-before).abs().max()),0)

    def test_picture_episode_partition_history_and_ppo_transport(self):
        # Native/detector transport is mocked; real state/action/reward/rollout/PPO run.
        import hashlib,json
        from types import SimpleNamespace
        from vvcrl.episode import run_episode
        from vvcrl.config import Profile,D51B_REWARD_PROTOCOL,digest
        class Native:
            def __init__(self,encoder,source,folder,profile,rate,**kw):
                self.folder=Path(folder);self.folder.mkdir();(self.folder/"recon").mkdir()
                self.k=self.bits=0;self.modes=[]
            def observation(self):
                return dict(schema="vvc-rl-online/1",k=self.k,bits_before=self.bits,width=W,height=H,ctu=128,
                    poc=31-self.k,qp=[30]*12,activity=[1]*12,slice_qp=30,
                    temporal_layer=0 if self.k%2==0 else 5,reference=self.k%2==0,slice_type=2)
            def step(self,d,part_modes=None):
                if part_modes is not None:
                    assert np.asarray(part_modes).shape==(40,)
                    assert np.isin(part_modes,[-1,0,2]).all()
                    self.modes.append(np.asarray(part_modes).copy())
                self.bits+=1000
                out=dict(k=self.k,poc=31-self.k,bits=1000,bits_total=self.bits,winning_qp=np.full((5,8),30.).tolist())
                self.k+=1;return out,np.full(FB,512,np.uint16)
            def finish(self):
                stream=self.folder/"stream.266";stream.write_bytes(bytes(self.bits//8))
                return dict(bits=self.bits,actual_kbps=self.bits*30/32/1000,bitstream_sha256=digest(stream))
            def close(self):pass
        class Detector:
            model=SimpleNamespace(conf=.25,iou=.45,max_det=300,classes=[2],amp=False)
            def __call__(self,picture):return np.array([[0,0,100,100,.9]])
        frames=[dict(image_id=10000001+k,video_id="train_fixture",poc=k,boxes=[[0,0,100,100]]) for k in (0,6,12,18,24,30)]
        gt=dict(protocol=D51B_REWARD_PROTOCOL,frames=frames,gt_sha256=hashlib.sha256(canonical(frames).encode()).hexdigest())
        cfg=resolve_reward_config(D72_STATE);m=ActorCritic(D72_STATE)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/"source.yuv";source.write_bytes(bytes([128])*FB*32)
            encoder=root/"encoder";encoder.write_bytes(b"CPU_TRANSPORT_FIXTURE")
            args=dict(encoder=encoder,decoder=None,source=source,boxes=[[[0,0,100,100,.9]]]*32,
                detector=Detector(),detector_identity={"fixture":True},profile=Profile(frames=32),rate=120,
                split="train",reward_config=cfg,training_gt=gt,state_version=D72_STATE)
            with patch("vvcrl.episode.NativeProcess",Native),patch("vvcrl.episode.verify_decode",return_value=True),patch("vvcrl.episode.audit_trace",return_value={"fixture":True}):
                anchor,_=run_episode(**args,folder=root/"anchor")
                result,b=run_episode(**args,folder=root/"policy",model=m,anchor=anchor)
            self.assertEqual(b["actions"].shape,(32,3));self.assertEqual(b["x"].shape,(32,10,5,8))
            self.assertEqual(b["done"].sum(),1);self.assertLess(result["reward_identity_error"],1e-10)
            rec=json.loads((root/"policy/frames.json").read_text())
            for k in range(1,32):
                np.testing.assert_array_equal(b["x"][k,9],np.asarray(rec[k-1]["requested_part_modes"]).reshape(5,8)/2)
            stats=PPO(m).update(b)
            self.assertLess(stats["replay_logprob_error"],1e-6)
            self.assertTrue(residual_mechanics_ok(m,stats))

    def test_single_gpu_collection_is_sequential_fresh_and_ordered(self):
        import os
        from vvcrl.collect import collect
        specs=[dict(video=f'video{i}',rate=50,split='train',device=f'cuda:{i}',state_version=D72_STATE,seed=100+i) for i in range(2)]
        original=[dict(s) for s in specs]
        with patch.dict(os.environ,{'VVCRL_COLLECTOR_MODE':'single-gpu-sequential'}),patch('vvcrl.collect._worker',_single_gpu_transport_fixture):
            rows=collect(specs)
        self.assertEqual(specs,original)
        self.assertEqual([r['seed'] for r in rows],[100,101])
        self.assertEqual({r['device'] for r in rows},{'cuda:0'})
        self.assertEqual(len({r['pid'] for r in rows}),2)
        self.assertLessEqual(rows[0]['end'],rows[1]['start'])

    def test_single_gpu_binding_and_gate_are_distinct(self):
        import os
        from vvcrl.gates import binding,required_checks,write_gate,require_gate
        from vvcrl.config import Profile,collector_mode
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);binary=root/'binary';binary.write_bytes(b'fixture')
            tools={k:str(binary) for k in ('encoder','vanilla','decoder')}
            with patch('vvcrl.gates.fingerprint',return_value='fixture'):
                with patch.dict(os.environ,{'VVCRL_COLLECTOR_MODE':'two-gpu'}):
                    dual=binding(root,tools,Profile(),state_version=D72_STATE,clips_per_update=8)
                with patch.dict(os.environ,{'VVCRL_COLLECTOR_MODE':'single-gpu-sequential'}):
                    single=binding(root,tools,Profile(),state_version=D72_STATE,clips_per_update=8)
                    self.assertEqual(collector_mode(D7_STATE),'two-gpu')
            self.assertEqual(dual['workers'],2);self.assertNotIn('collector_execution',dual)
            self.assertEqual(single['workers'],1)
            self.assertIn('single_gpu_collectors',required_checks(single))
            self.assertNotIn('two_gpu_collectors',required_checks(single))
            for key in ('reward','ppo','profile','training_reward_protocol','validation_selection','clips_per_update'):
                self.assertEqual(single[key],dual[key])
            gate=root/'gate';gate.mkdir();proof=gate/'proof';proof.write_text('CPU unit fixture only')
            write_gate(gate,single,{k:True for k in required_checks(single)},[proof])
            require_gate(gate,single)
            with self.assertRaises(RuntimeError):require_gate(gate,dual)
            with patch.dict(os.environ,{'VVCRL_COLLECTOR_MODE':'invalid'}):
                with self.assertRaises(ValueError):collector_mode(D72_STATE)

if __name__=="__main__":unittest.main()

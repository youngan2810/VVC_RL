"""Unit contracts for D5 (Detector-Free QG64 Temporal-Aware VVC-RL)."""
from dataclasses import asdict
from pathlib import Path
import tempfile,unittest
import numpy as np
import torch

from vvcrl.config import (W,H,FB,CTU,QG_SIZE,QG_NY,QG_NX,QG_N,D5_STATE,D5_REWARD,D5_RATE_SAVE_COEF,
                          D5_BASE_BINS,D5_ROI_BINS,D5_BG_BINS,RewardConfig,PPOConfig,state_shape,
                          resolve_reward_config,resolve_ppo_config,validate_experiment)
from vvcrl.controls import qg64_roi_pair_action,qg64_temporal_action,qg64_importance_action
from vvcrl.feedback import winning_map
from vvcrl.importance import (ImportanceNet,ctu128_to_qg64,downsample_luma_pair,
                              gt_boxes_to_qg64_target,save_importance,load_importance,importance_hash)
from vvcrl.metrics import gt_multi_iou_f1
from vvcrl.model import ActorCritic,model_hash
from vvcrl.ppo import PPO,residual_mechanics_ok
from vvcrl.reward import reward,clip_objective,ProgressiveBudget,bitrate_cap
from vvcrl.state import StateBuilder
from vvcrl.train import save_checkpoint,load_checkpoint
from vvcrl.reward import RatePrices


class TestD5DetectorFree(unittest.TestCase):
    def test_config_and_validation(self):
        self.assertEqual(state_shape(D5_STATE),(9,23))
        rc=resolve_reward_config(D5_STATE)
        self.assertEqual(rc.version,D5_REWARD)
        self.assertAlmostEqual(rc.rate_save_coef,D5_RATE_SAVE_COEF)
        self.assertTrue(rc.gop_gt_rate and rc.online and rc.progressive and rc.uses_train_gt)
        pc=resolve_ppo_config(D5_STATE)
        self.assertEqual(pc.gae_lambda,0.95)
        with self.assertRaises(ValueError):
            validate_experiment(D5_STATE,RewardConfig('task-budget-v2'))
        with self.assertRaises(ValueError):
            RewardConfig('task-budget-v2',rate_save_coef=0.05).validate()

    def test_importance_net_and_checkpoint_binding(self):
        torch.manual_seed(7)
        net=ImportanceNet().eval()
        y=np.full((H,W),120,np.uint8);prev=np.full((H,W),110,np.uint8)
        qp=np.full((3,4),32.0,np.float32);act=np.zeros((3,4),np.float32)
        p=net.predict(y,prev,qp,act)
        self.assertEqual(p.shape,(QG_NY,QG_NX))
        self.assertTrue(np.isfinite(p).all() and (p>0).all() and (p<1).all())
        tgt,wgt=gt_boxes_to_qg64_target([[10,10,40,30],[200,140,350,250]])
        self.assertEqual(tgt.shape,(QG_NY,QG_NX))
        self.assertEqual(tgt[0,0],1.0)
        # Small box should receive higher priority weight than large box
        self.assertGreater(wgt[0,0],wgt[2,4])
        with tempfile.TemporaryDirectory() as td:
            ckpt=Path(td)/'importance.pt'
            save_importance(ckpt,net,{'split':'train16'})
            loaded,ident=load_importance(ckpt)
            self.assertEqual(importance_hash(loaded),importance_hash(net))
            np.testing.assert_allclose(net.predict(y,prev,qp,act),loaded.predict(y,prev,qp,act),atol=1e-6)
            with self.assertRaises(ValueError):
                load_importance(ckpt,expected_sha256='0'*64)

    def test_qg64_controls_and_winning_map(self):
        boxes=[[70,70,120,120,0.9]]
        m=qg64_roi_pair_action(boxes,-2,4)
        self.assertEqual(m.shape,(QG_N,))
        self.assertEqual(m.reshape(QG_NY,QG_NX)[1,1],-2)
        self.assertEqual(m.reshape(QG_NY,QG_NX)[0,0],4)
        t0=qg64_temporal_action(boxes,0,True).reshape(QG_NY,QG_NX)
        t5=qg64_temporal_action(boxes,5,False).reshape(QG_NY,QG_NX)
        self.assertEqual((t0[1,1],t0[0,0]),(-3,4))
        self.assertEqual((t5[1,1],t5[0,0]),(0,6))
        p_imp=np.zeros((QG_NY,QG_NX),np.float32);p_imp[2,3]=1.0
        q=qg64_importance_action(p_imp,0,-3,5).reshape(QG_NY,QG_NX)
        self.assertEqual((q[2,3],q[0,0]),(-3,5))
        # Winning CU map on QG64 grid
        rows=[{'stage':'winning_cu','poc':'0','x':'0','y':'0','w':str(W),'h':str(H),'qp_after':'34'}]
        wm=winning_map(rows,0,grid=QG_SIZE)
        self.assertEqual(wm.shape,(QG_NY,QG_NX))
        np.testing.assert_allclose(wm,34.0)

    def test_gt_multi_iou_f1(self):
        # Empty GT + empty pred = 1.0
        s,t,w=gt_multi_iou_f1([],[])
        self.assertEqual(s,1.0);self.assertEqual(t.shape,(QG_NY,QG_NX));self.assertEqual(w.sum(),0.0)
        # Exact match = 1.0 across all 10 IoU thresholds
        s,t,w=gt_multi_iou_f1([[100,100,160,160]],[[100,100,160,160,0.9]])
        self.assertAlmostEqual(s,1.0,places=6)
        self.assertEqual(w.sum(),1.0);self.assertEqual(t[2,2],1.0)
        # Partial IoU ~ 0.72 -> matches 0.50, 0.55, 0.60, 0.65, 0.70 (5 of 10 thresholds) -> 0.5
        s2,_,_=gt_multi_iou_f1([[0,0,100,100]],[[0,0,100,72,0.8]])
        self.assertAlmostEqual(s2,0.5,places=6)

    def test_d5_state_is_strictly_detector_free(self):
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'clip.yuv'
            rng=np.random.default_rng(11)
            raw=rng.integers(16,235,(4,FB),dtype=np.uint8)
            src.write_bytes(raw.tobytes())
            cfg=resolve_reward_config(D5_STATE)
            imp=ImportanceNet().eval()
            s1=StateBuilder(src,None,4,120,1.5,D5_STATE,cfg,importance_model=imp)
            s2=StateBuilder(src,[[[10,10,200,200,0.99]]]*4,4,120,1.5,D5_STATE,cfg,importance_model=imp)
            try:
                ev={'schema':'vvc-rl-online/1','k':0,'poc':0,'width':W,'height':H,'ctu':CTU,'action_grid':QG_SIZE,
                    'bits_before':0,'qp':[32]*12,'activity':[100.0]*12,'slice_qp':32,'temporal_layer':0,'reference':True,'slice_type':2}
                x1,g1=s1.build(ev);x2,g2=s2.build(ev)
                self.assertEqual(x1.shape,(9,QG_NY,QG_NX))
                self.assertEqual(g1.shape,(23,))
                np.testing.assert_array_equal(x1,x2)
                np.testing.assert_array_equal(g1,g2)
                self.assertIsNone(s1.boxes);self.assertIsNone(s2.boxes)
                # Advance with QG64 winning_qp feedback
                out={'k':0,'poc':0,'bits':4000,'bits_total':4000,'winning_qp':np.full((QG_NY,QG_NX),33.0,np.float32).tolist()}
                s1.advance(ev,np.zeros(QG_N,np.int64),out)
                ev1={**ev,'k':1,'poc':1,'bits_before':4000,'temporal_layer':3,'reference':False,'slice_type':0}
                x_next,g_next=s1.build(ev1)
                self.assertGreater(float(x_next[7].mean()),0.0) # previous_qp populated
            finally:
                s1.close();s2.close()

    def test_d5_reward_telescopes_and_rewards_bit_savings(self):
        cfg=resolve_reward_config(D5_STATE)
        frames=64;gop=32;n_gops=2;budget=120*1000*frames/30;price=1.5
        anc_bits=[4000]*frames;anc_total=sum(anc_bits)
        anchor={'bits':anc_total,'coding_order':list(range(frames)),
                'by_poc':{str(k):{'bits':anc_bits[k]} for k in range(frames)},
                'by_gop':{'0':0.60,'1':0.70}}
        # Case A: saves 15% bits AND improves GOP GT multi-IoU F1 -> positive reward > Case B (same AP, no bit savings)
        for label,step_bits in (('save',3400),('same',4000),('over',4500)):
            pb=ProgressiveBudget(frames,budget,cfg,anchor)
            tot=0;raw_sum=0.0
            for k in range(frames):
                tot+=step_bits
                ctx=pb.step(k,step_bits,tot)
                is_gop_end=(k+1)%gop==0
                gidx=k//gop
                sc=(0.65 if gidx==0 else 0.75) if is_gop_end else 0.0
                asc=(0.60 if gidx==0 else 0.70) if is_gop_end else 0.0
                gw=(1.0/n_gops) if is_gop_end else 0.0
                r=reward(sc,asc,step_bits,anc_bits[k],frames,budget,price,config=cfg,
                         terminal=(k==frames-1),total_bits=tot,anchor_total_bits=anc_total,progress=ctx,gop_weight=gw)
                raw_sum+=r['raw']
            expected=clip_objective(0.70,0.65,tot,anc_total,budget,price,cfg)['raw']
            self.assertAlmostEqual(raw_sum,expected,places=10)
            if label=='save':r_save=raw_sum
            elif label=='same':r_same=raw_sum
            else:r_over=raw_sum
        self.assertGreater(r_save,r_same)
        self.assertGreater(r_same,r_over)

    def test_d5_actor_critic_ppo_update_and_checkpoint(self):
        torch.manual_seed(19)
        model=ActorCritic(D5_STATE)
        ppo=PPO(model)
        self.assertEqual(ppo.config.gae_lambda,0.95)
        n=64
        x=np.random.default_rng(3).uniform(0.0,1.0,(n,9,QG_NY,QG_NX)).astype(np.float32)
        g=np.zeros((n,23),np.float32);g[:,14]=0.15;g[:,18]=0.05
        acts=[];lps=[];vals=[]
        for i in range(n):
            out=model.act(x[i],g[i],deterministic=False)
            self.assertEqual(out['actions'].shape,(3,))
            self.assertEqual(out['deltas'].shape,(QG_N,))
            self.assertTrue((out['deltas']>=-4).all() and (out['deltas']<=6).all())
            acts.append(out['actions']);lps.append(float(out['log_prob']));vals.append(float(out['value']))
        done=np.zeros(n,dtype=bool);done[31]=True;done[63]=True
        rew=np.random.default_rng(5).normal(0.5,1.0,n).astype(np.float32)
        batch={
            'x':x,'g':g,'actions':np.asarray(acts,np.int64),'log_prob':np.asarray(lps,np.float32),
            'value':np.asarray(vals,np.float32),'reward':rew,'done':done,
            'aux_target':np.full((n,QG_NY,QG_NX),0.5,np.float32),
            'aux_weight':np.ones((n,QG_NY,QG_NX),np.float32),
        }
        before=model_hash(model)
        stats=ppo.update(batch)
        self.assertNotEqual(model_hash(model),before)
        self.assertLess(stats['replay_logprob_error'],1e-5)
        self.assertLess(stats['replay_value_error'],1e-5)
        self.assertGreater(stats['actor_head_change'],0.0)
        self.assertGreater(stats['critic_head_change'],0.0)
        self.assertTrue(residual_mechanics_ok(model,stats))
        with tempfile.TemporaryDirectory() as td:
            ckpt=Path(td)/'d5.pt'
            bind={'state_version':D5_STATE,'ppo':asdict(ppo.config),'source_sha256':'fixture'}
            save_checkpoint(ckpt,model,ppo,RatePrices(),1,2,bind,None,20261120)
            restored=ActorCritic(D5_STATE);r_ppo=PPO(restored)
            load_checkpoint(ckpt,restored,r_ppo,bind)
            self.assertEqual(model_hash(restored),model_hash(model))

    def test_cross_grid_fixed_control_and_fixture_ap(self):
        from vvcrl.config import LEGACY_STATE
        from vvcrl.data import validation_ap_prediction
        from vvcrl.native_smoke import FixtureDetector
        det=FixtureDetector()
        yuv=np.full(FB,128,np.uint8)
        self.assertEqual(validation_ap_prediction(det,yuv),[])
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'clip.yuv'
            src.write_bytes(np.full((4,FB),128,np.uint8).tobytes())
            ev={'schema':'vvc-rl-online/1','k':0,'poc':0,'width':W,'height':H,'ctu':CTU,'action_grid':QG_SIZE,
                'bits_before':0,'qp':[32]*12,'activity':[100.0]*12,'slice_qp':32,'temporal_layer':0,'reference':True,'slice_type':2}
            # Legacy StateBuilder accepting 40 QG64 fixed deltas (headroom-probe / native-smoke path)
            s_leg=StateBuilder(src,[[]]*4,4,120,1.,LEGACY_STATE,RewardConfig('task-budget-v2'))
            try:
                s_leg.build(ev)
                s_leg.advance(ev,np.full(QG_N,4,np.int64),{'k':0,'poc':0,'bits':4000,'bits_total':4000})
                self.assertEqual(s_leg.last_action.shape,(3,4))
                np.testing.assert_allclose(s_leg.last_action,4.0)
            finally:s_leg.close()
            # D5 StateBuilder accepting 12 CTU128 fixed deltas
            s_d5=StateBuilder(src,None,4,120,1.,D5_STATE,resolve_reward_config(D5_STATE))
            try:
                s_d5.build(ev)
                s_d5.advance(ev,np.full(12,1,np.int64),{'k':0,'poc':0,'bits':4000,'bits_total':4000,'winning_qp':np.full((QG_NY,QG_NX),32.0,np.float32).tolist()})
                self.assertEqual(s_d5.last_action.shape,(QG_NY,QG_NX))
                np.testing.assert_allclose(s_d5.last_action,1.0)
            finally:s_d5.close()


if __name__=='__main__':
    unittest.main(verbosity=2)

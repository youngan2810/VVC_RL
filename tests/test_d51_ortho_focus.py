"""Unit contracts for D5.1 (Orthogonal QG64 Focus Actor + Soft Warm-Start + Per-GOP AP50:95)."""
from dataclasses import asdict
from pathlib import Path
import tempfile,unittest
import numpy as np
import torch

from vvcrl.config import (W,H,FB,CTU,QG_SIZE,QG_NY,QG_NX,QG_N,D51_STATE,D51_REWARD,D51B_STATE,D51B_REWARD,
                          D51_RATE_SAVE_COEF,D51B_RATE_SAVE_COEF,D51_PPO_LR,D51_PPO_EPOCHS,D51_GAE_LAMBDA,D51B_ENTROPY_COEF,
                          D51_ROI_BINS,D51_BG_BINS,D51_GAMMA_BINS,
                          RewardConfig,PPOConfig,state_shape,is_d5,is_d51,is_d51b,
                          resolve_reward_config,resolve_ppo_config,validate_experiment)
from vvcrl.controls import qg64_importance_action,qg64_ortho_action,qg64_detector_free_temporal_action
from vvcrl.importance import ImportanceNet
from vvcrl.metrics import gt_gop_ap50_95,gt_multi_iou_f1,coco_ap
from vvcrl.model import ActorCritic,model_hash
from vvcrl.ppo import PPO,residual_mechanics_ok,d5_head_diagnostics
from vvcrl.reward import reward,clip_objective,ProgressiveBudget,RatePrices,strict_bitrate_cap,bitrate_cap
from vvcrl.state import StateBuilder
from vvcrl.train import save_checkpoint,load_checkpoint,mixed_train_schedule,epoch_train_schedule,check_update_budget


class TestD51OrthoFocus(unittest.TestCase):
    def test_config_and_defaults(self):
        self.assertTrue(is_d5(D51_STATE) and is_d51(D51_STATE))
        self.assertEqual(state_shape(D51_STATE),(9,23))
        rc=resolve_reward_config(D51_STATE)
        self.assertEqual(rc.version,D51_REWARD)
        self.assertAlmostEqual(rc.rate_save_coef,D51_RATE_SAVE_COEF)
        self.assertEqual(rc.utility,'gop_gt_ap50_95')
        self.assertTrue(rc.gop_gt_rate and rc.gop_gt_ap and rc.online and rc.progressive and rc.uses_train_gt)
        pc=resolve_ppo_config(D51_STATE)
        self.assertAlmostEqual(pc.learning_rate,D51_PPO_LR)
        self.assertEqual(pc.epochs,D51_PPO_EPOCHS)
        self.assertAlmostEqual(pc.gae_lambda,D51_GAE_LAMBDA)
        with self.assertRaises(ValueError):
            validate_experiment(D51_STATE,RewardConfig('task-budget-v2'))

    def test_orthogonal_action_space_invariants(self):
        # Strictly non-positive ROI, strictly positive BG, 90 combinations total
        self.assertTrue(all(v<=0 for v in D51_ROI_BINS))
        self.assertTrue(all(v>=1 for v in D51_BG_BINS))
        self.assertEqual(len(D51_ROI_BINS)*len(D51_BG_BINS)*len(D51_GAMMA_BINS),90)
        # Endpoint decoupling: p=0 -> d_bg, p=1 -> d_roi for all gamma
        p=np.full((QG_NY,QG_NX),0.3,np.float32)
        p[0,0]=0.0;p[2,3]=1.0
        for g in D51_GAMMA_BINS:
            q=qg64_ortho_action(p,-3,4,g).reshape(QG_NY,QG_NX)
            self.assertEqual(int(q[0,0]),4)
            self.assertEqual(int(q[2,3]),-3)
        # Focus curvature gamma=0.5 protects border cars (p=0.3) vs gamma=1.0 and 1.5
        q05=int(qg64_ortho_action(p,-3,4,0.5).reshape(QG_NY,QG_NX)[1,1])
        q10=int(qg64_ortho_action(p,-3,4,1.0).reshape(QG_NY,QG_NX)[1,1])
        q15=int(qg64_ortho_action(p,-3,4,1.5).reshape(QG_NY,QG_NX)[1,1])
        self.assertLess(q05,q10)
        self.assertLess(q10,q15)
        self.assertEqual((q05,q10,q15),(0,2,3))
        # Exact algebraic equivalence to Stage-0 detector_free_temporal rule
        rng=np.random.default_rng(42)
        p_rand=rng.uniform(0.0,1.0,(QG_NY,QG_NX)).astype(np.float32)
        np.testing.assert_array_equal(qg64_detector_free_temporal_action(p_rand,1,True),
                                      qg64_importance_action(p_rand,0.0,-3.0,4.0))
        np.testing.assert_array_equal(qg64_detector_free_temporal_action(p_rand,4,False),
                                      qg64_importance_action(p_rand,1.0,-1.0,5.0))

    def test_analytic_soft_warmstart_matches_stage0_and_is_state_dependent(self):
        rng=np.random.default_rng(7)
        x_batch=rng.uniform(0.0,1.0,(16,9,QG_NY,QG_NX)).astype(np.float32)
        x_batch[:,6]=1.0 # cell area
        g_batch=np.zeros((16,23),np.float32)
        # First 8 frames: T0..T2 reference; next 8 frames: T3..T5 / non-reference
        for i in range(8):
            g_batch[i,6]=(i%3)/7.0;g_batch[i,7]=1.0
        for i in range(8,16):
            g_batch[i,6]=(3+(i%3))/7.0;g_batch[i,7]=float(i%2)
        for seed in range(5):
            torch.manual_seed(seed)
            model=ActorCritic(D51_STATE).eval()
            out=model.evaluate(torch.from_numpy(x_batch),torch.from_numpy(g_batch),deterministic=True)
            acts=out['actions'].numpy()
            deltas=out['deltas'].numpy()
            for i in range(8):
                self.assertEqual(tuple(acts[i].tolist()),(D51_ROI_BINS.index(-3),D51_BG_BINS.index(4),D51_GAMMA_BINS.index(1.0)))
                expected=qg64_detector_free_temporal_action(x_batch[i,0],i%3,True)
                np.testing.assert_array_equal(deltas[i],expected)
            for i in range(8,16):
                self.assertEqual(tuple(acts[i].tolist()),(D51_ROI_BINS.index(0),D51_BG_BINS.index(6),D51_GAMMA_BINS.index(1.0)))
                expected=qg64_detector_free_temporal_action(x_batch[i,0],3+(i%3),bool(i%2))
                np.testing.assert_array_equal(deltas[i],expected)
            diag=d5_head_diagnostics(out)
            # Soft warm-start keeps healthy exploration (not collapsed to 0.99) AND real state dependence!
            p_roi=out['roi_logits'].softmax(-1).detach().numpy()
            self.assertTrue((p_roi.max(-1)>0.45).all() and (p_roi.max(-1)<0.75).all())
            self.assertGreater(diag['roi']['mean_l1_probability_deviation'],0.40)
            self.assertGreater(diag['bg']['mean_l1_probability_deviation'],0.40)

    def test_gt_gop_ap50_95_matches_coco_and_low_conf_sensitivity(self):
        self.assertEqual(gt_gop_ap50_95([([],[]),([],[])]),1.0)
        self.assertEqual(gt_gop_ap50_95([([[10,10,50,50]],[])]),0.0)
        self.assertAlmostEqual(gt_gop_ap50_95([([[10,10,50,50]],[[10,10,50,50,0.9]])]),1.0,places=6)
        # Low-confidence box (0.10) is invisible to F1@0.25 but scored by AP50:95
        gt_b=[[10,10,60,60]]
        pr_low=[[10,10,60,60,0.10]]
        f1_low,_,_=gt_multi_iou_f1(gt_b,pr_low,conf_thres=0.25)
        ap_low=gt_gop_ap50_95([(gt_b,pr_low)])
        self.assertEqual(f1_low,0.0)
        self.assertAlmostEqual(ap_low,1.0,places=6)
        # Agreement with pycocotools coco_ap on a 3-frame synthetic GOP
        frames=[
            {'image_id':1,'boxes':[[10,10,60,60],[120,80,200,150]]},
            {'image_id':2,'boxes':[[20,20,70,70]]},
            {'image_id':3,'boxes':[]},
        ]
        preds=[
            {'image_id':1,'boxes':[[10,10,58,59,0.92],[122,82,195,148,0.65],[250,10,300,60,0.40]]},
            {'image_id':2,'boxes':[[22,22,68,69,0.80],[5,5,25,25,0.15]]},
            {'image_id':3,'boxes':[[100,100,140,140,0.20]]},
        ]
        pairs=[(f['boxes'],p['boxes']) for f,p in zip(frames,preds)]
        ours=gt_gop_ap50_95(pairs)
        ref=coco_ap(frames,preds)['ap50_95']
        self.assertAlmostEqual(ours,ref,places=4)

    def test_d51_state_detector_free_reward_and_ppo_update(self):
        # Detector-free state contract
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'clip.yuv'
            src.write_bytes(np.random.default_rng(11).integers(16,235,(4,FB),dtype=np.uint8).tobytes())
            cfg=resolve_reward_config(D51_STATE)
            imp=ImportanceNet().eval()
            s1=StateBuilder(src,None,4,120,1.0,D51_STATE,cfg,importance_model=imp)
            s2=StateBuilder(src,[[[10,10,200,200,0.99]]]*4,4,120,1.0,D51_STATE,cfg,importance_model=imp)
            try:
                ev={'schema':'vvc-rl-online/1','k':0,'poc':0,'width':W,'height':H,'ctu':CTU,'action_grid':QG_SIZE,
                    'bits_before':0,'qp':[32]*12,'activity':[100.0]*12,'slice_qp':32,'temporal_layer':0,'reference':True,'slice_type':2}
                x1,g1=s1.build(ev);x2,g2=s2.build(ev)
                np.testing.assert_array_equal(x1,x2);np.testing.assert_array_equal(g1,g2)
                self.assertIsNone(s1.boxes);self.assertIsNone(s2.boxes)
            finally:s1.close();s2.close()
        # Reward telescoping identity for D5.1
        cfg=resolve_reward_config(D51_STATE)
        frames=64;gop=32;n_gops=2;budget=120*1000*frames/30;price=1.0
        anc_bits=[4000]*frames;anc_total=sum(anc_bits)
        anchor={'bits':anc_total,'coding_order':list(range(frames)),
                'by_poc':{str(k):{'bits':anc_bits[k]} for k in range(frames)},
                'by_gop':{'0':0.20,'1':0.24}}
        pb=ProgressiveBudget(frames,budget,cfg,anchor)
        tot=0;raw_sum=0.0
        for k in range(frames):
            step_bits=3800;tot+=step_bits;ctx=pb.step(k,step_bits,tot)
            is_end=(k+1)%gop==0;gidx=k//gop
            sc=(0.24 if gidx==0 else 0.28) if is_end else 0.0
            asc=(0.20 if gidx==0 else 0.24) if is_end else 0.0
            r=reward(sc,asc,step_bits,anc_bits[k],frames,budget,price,config=cfg,
                     terminal=(k==frames-1),total_bits=tot,anchor_total_bits=anc_total,progress=ctx,gop_weight=(1.0/n_gops if is_end else 0.0))
            raw_sum+=r['raw']
        expected=clip_objective(0.26,0.22,tot,anc_total,budget,price,cfg)['raw']
        self.assertAlmostEqual(raw_sum,expected,places=10)
        # Full PPO update + skip & trunk gradients + checkpoint reload
        torch.manual_seed(23)
        model=ActorCritic(D51_STATE)
        ppo=PPO(model)
        self.assertAlmostEqual(ppo.config.learning_rate,3e-4)
        self.assertEqual(ppo.config.epochs,4)
        self.assertAlmostEqual(ppo.config.gae_lambda,0.985)
        n=64
        x=np.random.default_rng(9).uniform(0.0,1.0,(n,9,QG_NY,QG_NX)).astype(np.float32)
        g=np.zeros((n,23),np.float32)
        g[:,0]=np.linspace(-0.8,0.5,n);g[:,6]=np.tile([0,1,2,3,4,5,3,4],8)/7.0;g[:,7]=np.tile([1,1,1,1,0,0,1,0],8)
        g[:,14]=0.10;g[:,18]=0.02;g[:,19]=0.1;g[:,20]=0.25;g[:,21]=0.8;g[:,22]=0.3
        acts=[];lps=[];vals=[]
        for i in range(n):
            out=model.act(x[i],g[i],deterministic=False)
            self.assertEqual(out['actions'].shape,(3,))
            self.assertTrue((out['deltas']>=-4).all() and (out['deltas']<=6).all())
            acts.append(out['actions']);lps.append(float(out['log_prob']));vals.append(float(out['value']))
        done=np.zeros(n,dtype=bool);done[31]=True;done[63]=True
        rew=np.random.default_rng(13).normal(0.5,1.0,n).astype(np.float32)
        batch={'x':x,'g':g,'actions':np.asarray(acts,np.int64),'log_prob':np.asarray(lps,np.float32),
               'value':np.asarray(vals,np.float32),'reward':rew,'done':done,
               'aux_target':np.full((n,QG_NY,QG_NX),0.5,np.float32),'aux_weight':np.ones((n,QG_NY,QG_NX),np.float32)}
        before=model_hash(model)
        stats=ppo.update(batch)
        self.assertNotEqual(model_hash(model),before)
        self.assertLess(stats['replay_logprob_error'],1e-5)
        self.assertLess(stats['replay_value_error'],1e-5)
        self.assertTrue(residual_mechanics_ok(model,stats))
        self.assertGreater(stats['module_diagnostics']['actor_trunk']['policy_loss_grad_norm_mean'],0.0)
        self.assertGreater(stats['module_diagnostics']['skip_roi']['parameter_max_change'],0.0)
        with tempfile.TemporaryDirectory() as td:
            ckpt=Path(td)/'d51.pt'
            bind={'state_version':D51_STATE,'ppo':asdict(ppo.config),'source_sha256':'fixture'}
            save_checkpoint(ckpt,model,ppo,RatePrices(),1,8,bind,None,20261120)
            restored=ActorCritic(D51_STATE);r_ppo=PPO(restored)
            load_checkpoint(ckpt,restored,r_ppo,bind)
            self.assertEqual(model_hash(restored),model_hash(model))

    def test_multi_epoch_schedule_and_budget(self):
        vids=[f'v{i:02d}' for i in range(16)]
        s0=mixed_train_schedule(vids,seed=20261120)
        sm=epoch_train_schedule(vids,total_episodes=160,train_schedule='mixed',seed=20261120)
        self.assertEqual(len(sm),160)
        self.assertEqual(sm[:80],s0)
        for i in range(0,len(sm),2):
            self.assertNotEqual(sm[i],sm[i+1])
        # Odd video count (full=65) works cleanly too
        vids65=[f'v{i:02d}' for i in range(65)]
        s65=epoch_train_schedule(vids65,total_episodes=325,train_schedule='mixed',seed=20261120)
        self.assertEqual(len(s65),325)
        # Budget checks
        check_update_budget(0,0,20,80,False,clips_per_update=8,allow_multi_epoch=True)
        with self.assertRaises(ValueError):
            check_update_budget(0,0,20,80,False,clips_per_update=8,allow_multi_epoch=False)

    def test_d51b_relative_train_cap_eliminates_anchor_overshoot_penalty(self):
        self.assertTrue(is_d5(D51B_STATE) and is_d51(D51B_STATE) and is_d51b(D51B_STATE))
        rc_b=resolve_reward_config(D51B_STATE)
        rc_old=resolve_reward_config(D51_STATE)
        pc_b=resolve_ppo_config(D51B_STATE)
        self.assertEqual(rc_b.version,D51B_REWARD)
        self.assertAlmostEqual(rc_b.rate_save_coef,D51B_RATE_SAVE_COEF)
        self.assertAlmostEqual(pc_b.entropy_coef,D51B_ENTROPY_COEF)
        self.assertTrue(rc_b.relative_train_cap and not rc_old.relative_train_cap)
        # Exact 00ce8219 120k scenario: QPA anchor overshoots target budget by +11.4%, RL saves -1.3% vs QPA
        frames=64;gop=32;n_gops=2;budget=256000.0;price=1.0
        anc_step=4456;anc_total=anc_step*frames # 285184 = 1.114 * budget
        rl_step=4400;rl_total=rl_step*frames    # 281600 < anchor_bits!
        obj_old=clip_objective(0.25,0.24,rl_total,anc_total,budget,price,rc_old)
        obj_new=clip_objective(0.25,0.24,rl_total,anc_total,budget,price,rc_b)
        self.assertLess(obj_old['bit_component'],-0.07) # phantom penalty in D5.1!
        self.assertGreater(obj_new['bit_component'],0.0) # clean mild saving bonus in D5.1b!
        self.assertEqual(obj_new['overshoot_fraction'],0.0)
        # Strict validation cap remains completely unchanged (never relaxed!)
        self.assertAlmostEqual(strict_bitrate_cap(budget,anc_total,rc_b),budget*1.02,places=6)
        self.assertAlmostEqual(bitrate_cap(budget,anc_total,rc_b),float(anc_total),places=6)
        # ProgressiveBudget telescoping identity holds exactly on anchor-overshoot clips
        anchor={'bits':anc_total,'coding_order':list(range(frames)),
                'by_poc':{str(k):{'bits':anc_step} for k in range(frames)},'by_gop':{'0':0.24,'1':0.24}}
        pb=ProgressiveBudget(frames,budget,rc_b,anchor)
        tot=0;raw_sum=0.0
        for k in range(frames):
            tot+=rl_step;ctx=pb.step(k,rl_step,tot)
            is_end=(k+1)%gop==0
            r=reward(0.25 if is_end else 0.0,0.24 if is_end else 0.0,rl_step,anc_step,frames,budget,price,
                     config=rc_b,terminal=(k==frames-1),total_bits=tot,anchor_total_bits=anc_total,
                     progress=ctx,gop_weight=(1.0/n_gops if is_end else 0.0))
            raw_sum+=r['raw']
        self.assertAlmostEqual(raw_sum,obj_new['raw'],places=10)

    def test_d51b_split_temporal_skip_zero_gradient_interference_and_ppo(self):
        rng=np.random.default_rng(17)
        x_b=rng.uniform(0.0,1.0,(16,9,QG_NY,QG_NX)).astype(np.float32);x_b[:,6]=1.0
        g_b=np.zeros((16,23),np.float32)
        g_b[:,0]=np.linspace(-0.8,0.5,16);g_b[:,5]=0.5;g_b[:,14]=0.1;g_b[:,18]=0.01;g_b[:,19]=0.1
        g_b[:,20]=0.25;g_b[:,21]=0.8;g_b[:,22]=0.3
        for i in range(8):g_b[i,6]=(i%3)/7.0;g_b[i,7]=1.0
        for i in range(8,16):g_b[i,6]=(3+(i%3))/7.0;g_b[i,7]=float(i%2)
        for seed in range(5):
            torch.manual_seed(seed)
            m=ActorCritic(D51B_STATE).eval()
            self.assertEqual(m.skip_roi.weight.shape,(len(D51_ROI_BINS),16))
            out=m.evaluate(torch.from_numpy(x_b),torch.from_numpy(g_b),deterministic=True)
            acts=out['actions'].numpy()
            for i in range(8):
                self.assertEqual(tuple(acts[i].tolist()),(D51_ROI_BINS.index(-3),D51_BG_BINS.index(4),D51_GAMMA_BINS.index(1.0)))
            for i in range(8,16):
                self.assertEqual(tuple(acts[i].tolist()),(D51_ROI_BINS.index(0),D51_BG_BINS.index(6),D51_GAMMA_BINS.index(1.0)))
            # T0..2 prior is looser (~0.50) than T3..5 prior (~0.65)
            p_bg=out['bg_logits'].softmax(-1).detach().numpy()
            self.assertLess(float(p_bg[:8].max(-1).mean()),float(p_bg[8:].max(-1).mean())-0.08)
        # Zero gradient interference between T0..2 (cols 0..7 + *_lo heads) and T3..5 (cols 8..15 + *_hi heads)
        torch.manual_seed(3)
        m=ActorCritic(D51B_STATE)
        m.zero_grad()
        out_hi=m.evaluate(torch.from_numpy(x_b[8:]),torch.from_numpy(g_b[8:]))
        (out_hi['roi_logits'].sum()+out_hi['bg_logits'].sum()+out_hi['gamma_logits'].sum()).backward()
        self.assertEqual(float(m.skip_roi.weight.grad[:,:8].abs().max()),0.0)
        self.assertEqual(float(m.skip_bg.weight.grad[:,:8].abs().max()),0.0)
        self.assertEqual(float(m.roi_head_lo.weight.grad.abs().max()),0.0)
        self.assertEqual(float(m.bg_head_lo.weight.grad.abs().max()),0.0)
        self.assertEqual(float(m.gamma_head_lo.weight.grad.abs().max()),0.0)
        self.assertGreater(float(m.skip_roi.weight.grad[:,8:].abs().max()),0.0)
        self.assertGreater(float(m.roi_head.weight.grad.abs().max()),0.0)
        m.zero_grad()
        out_lo=m.evaluate(torch.from_numpy(x_b[:8]),torch.from_numpy(g_b[:8]))
        (out_lo['roi_logits'].sum()+out_lo['bg_logits'].sum()+out_lo['gamma_logits'].sum()).backward()
        self.assertEqual(float(m.skip_roi.weight.grad[:,8:].abs().max()),0.0)
        self.assertEqual(float(m.roi_head.weight.grad.abs().max()),0.0)
        self.assertEqual(float(m.bg_head.weight.grad.abs().max()),0.0)
        self.assertEqual(float(m.gamma_head.weight.grad.abs().max()),0.0)
        self.assertGreater(float(m.skip_roi.weight.grad[:,:8].abs().max()),0.0)
        self.assertGreater(float(m.roi_head_lo.weight.grad.abs().max()),0.0)
        # Full PPO update & checkpoint round-trip
        ppo=PPO(m)
        self.assertAlmostEqual(ppo.config.entropy_coef,0.001)
        n=64
        x=np.tile(x_b,(4,1,1,1));g=np.tile(g_b,(4,1))
        acts=[];lps=[];vals=[]
        for i in range(n):
            o=m.act(x[i],g[i],deterministic=False)
            acts.append(o['actions']);lps.append(float(o['log_prob']));vals.append(float(o['value']))
        done=np.zeros(n,dtype=bool);done[31]=True;done[63]=True
        batch={'x':x,'g':g,'actions':np.asarray(acts,np.int64),'log_prob':np.asarray(lps,np.float32),
               'value':np.asarray(vals,np.float32),'reward':rng.normal(0.3,0.8,n).astype(np.float32),'done':done,
               'aux_target':np.full((n,QG_NY,QG_NX),0.5,np.float32),'aux_weight':np.ones((n,QG_NY,QG_NX),np.float32)}
        stats=ppo.update(batch)
        self.assertLess(stats['replay_logprob_error'],1e-5)
        self.assertTrue(residual_mechanics_ok(m,stats))
        with tempfile.TemporaryDirectory() as td:
            ckpt=Path(td)/'d51b.pt'
            bind={'state_version':D51B_STATE,'ppo':asdict(ppo.config),'source_sha256':'fixture'}
            save_checkpoint(ckpt,m,ppo,RatePrices(),1,8,bind,None,20261120)
            restored=ActorCritic(D51B_STATE);r_ppo=PPO(restored)
            load_checkpoint(ckpt,restored,r_ppo,bind)
            self.assertEqual(model_hash(restored),model_hash(m))


if __name__=='__main__':
    unittest.main(verbosity=2)

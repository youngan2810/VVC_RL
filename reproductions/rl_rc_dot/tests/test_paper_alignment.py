"""CPU learning contracts plus real native impulse/decoder contracts; no dataset."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import gymnasium as gym
from gymnasium import spaces
import torch
torch.set_num_threads(1)
from policy import StatsCNNExtractor
from ppo_aux import AuxPPO, BlockRewardVecWrapper
from stable_baselines3.common.vec_env import DummyVecEnv
from protocol import SCHEMA, checkpoint_binding, source_binding
from env import RLRCEncoderEnv
from tasks import precision_recall, detection_reward_per_block

class Tiny(gym.Env):
    observation_space = spaces.Dict({"mb":spaces.Box(-10,10,(4,20,30),np.float32),
                                     "global":spaces.Box(-10,10,(16,),np.float32)})
    action_space = spaces.Box(-10,10,(35,),np.float32)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self.t=0
        return {"mb":np.zeros((4,20,30),np.float32),"global":np.zeros(16,np.float32)},{}
    def step(self,a):
        self.t+=1
        obs={"mb":np.full((4,20,30),self.t/10,np.float32),"global":np.full(16,self.t/10,np.float32)}
        return obs,float(a[0]),self.t==8,False,{"block_reward":np.full((20,30),self.t%2,np.float32)}

def model():
    e=BlockRewardVecWrapper(DummyVecEnv([Tiny]),(20,30))
    m=AuxPPO("MultiInputPolicy",e,n_steps=8,batch_size=4,n_epochs=1,device="cpu",seed=19,
        policy_kwargs={"features_extractor_class":StatsCNNExtractor,
            "net_arch":{"pi":[64,64],"vf":[64,64]}})
    m.paper_binding={"schema":SCHEMA,"source":source_binding(),"test_fixture":True}
    return m


class BuilderCheckoutContracts(unittest.TestCase):
    def fixture(self, root):
        import importlib.util
        spec=importlib.util.spec_from_file_location("pinned_builder",ROOT/"scripts/build_native.py")
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        remote=root/"remote";remote.mkdir()
        def git(*args):
            return subprocess.check_output(["git",*args],cwd=remote,text=True,stderr=subprocess.DEVNULL).strip()
        git("init");git("config","user.name","Fixture");git("config","user.email","fixture@example.invalid")
        git("config","core.autocrlf","false")
        # Reproduce Linux byte semantics even under a Windows core.autocrlf setting.
        (remote/".gitattributes").write_bytes(b"* -text\n")
        (remote/"file.txt").write_bytes(b"first\n");git("add","file.txt",".gitattributes");git("commit","-m","first")
        pin=git("rev-parse","HEAD");tree=git("rev-parse","HEAD^{tree}")
        (remote/"file.txt").write_bytes(b"second\n");git("commit","-am","second")
        return builder,remote,pin,tree

    def test_exact_pin_fetched_into_fresh_directory_and_rerun_preserves_patch(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);builder,remote,pin,tree=self.fixture(root);source=root/"source"
            builder.prepare_source(source,pin,remote.as_uri(),tree)
            self.assertEqual((source/"file.txt").read_bytes(),b"first\n")
            (source/"file.txt").write_bytes(b"local patch\n")
            builder.prepare_source(source,pin,remote.as_uri(),tree)
            self.assertEqual((source/"file.txt").read_bytes(),b"local patch\n")

    def test_missing_pin_in_shallow_clone_is_fetched_but_dirty_checkout_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);builder,remote,pin,tree=self.fixture(root);source=root/"source"
            subprocess.run(["git","clone","--depth=1",remote.as_uri(),str(source)],check=True,capture_output=True)
            self.assertNotEqual(subprocess.run(["git","cat-file","-e",pin+"^{commit}"],cwd=source,capture_output=True).returncode,0)
            (source/"file.txt").write_bytes(b"keep my work\n")
            with self.assertRaises(ValueError):builder.prepare_source(source,pin,remote.as_uri(),tree)
            self.assertEqual((source/"file.txt").read_bytes(),b"keep my work\n")
            (source/"file.txt").write_bytes(b"second\n")
            builder.prepare_source(source,pin,remote.as_uri(),tree)
            self.assertEqual((source/"file.txt").read_bytes(),b"first\n")

    def test_wrong_tree_identity_is_rejected_before_checkout(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);builder,remote,pin,tree=self.fixture(root);source=root/"source"
            with self.assertRaises(ValueError):builder.prepare_source(source,pin,remote.as_uri(),"0"*40)
            self.assertFalse((source/"file.txt").exists())

class LearningContracts(unittest.TestCase):
    def test_gradient_diagnostics_do_not_modify_gradients(self):
        from ppo_aux import gradient_diagnostics
        shared=torch.nn.Linear(2,3);actor=torch.nn.Linear(3,1)
        hidden=shared(torch.ones(4,2));policy=actor(hidden).square().mean()
        losses={"policy":policy,"weighted_value":hidden.square().mean(),
                "weighted_auxiliary":hidden.abs().mean()}
        params=list(shared.parameters())+list(actor.parameters())
        result=gradient_diagnostics(losses,list(shared.parameters()),list(actor.parameters()))
        self.assertTrue(all(p.grad is None for p in params))
        self.assertGreater(result["policy_actor_norm"],0)
        self.assertEqual(result["weighted_value_actor_norm"],0)
        self.assertEqual(result["weighted_auxiliary_actor_norm"],0)
        policy.backward();self.assertTrue(all(p.grad is not None for p in params))

    def test_state_semantics_without_arbitrary_clip_saturation(self):
        env=RLRCEncoderEnv([np.zeros(480*320*3//2,np.uint8)]*1200,480,320,
                            target_bitrate_kbps=200,task="roi")
        env.total_bits=8_000_000
        st=dict(next_frame_type=3,i_frame_count=600,next_qp=30,qp_current=30,
            pct_i=0,pct_p=1,pct_skip=0,psnr=30,ssim=.9,pct_bits_mv=.1,
            pct_bits_coef=.9,bitrate_error=0,next_complexity=6000)
        a=env._global_vec(st);st["next_complexity"]=60000;b=env._global_vec(st)
        self.assertAlmostEqual(float(a[2]),np.log(2),places=6)
        self.assertAlmostEqual(float(a[15]),np.log(11)/8.0,places=6)
        self.assertAlmostEqual(float(a[1]),np.log1p(600)/8.0,places=6)
        self.assertGreater(b[15],a[15]);self.assertNotEqual(a[1],a[12])
        self.assertLessEqual(float(np.abs(a).max()),1.5)
        self.assertTrue(np.isfinite(b).all())

    def test_limited_range_color_endpoints_and_roundtrip(self):
        from yuv import i420_to_rgb,rgb_to_i420
        for level,expected in ((16,0),(235,255)):
            raw=np.concatenate([np.full(16,level,np.uint8),np.full(8,128,np.uint8)])
            np.testing.assert_array_equal(i420_to_rgb(raw,4,4),np.full((4,4,3),expected,np.uint8))
        for color in ((0,0,0),(255,255,255),(255,0,0),(0,255,0),(0,0,255)):
            rgb=np.full((4,4,3),color,np.uint8)
            np.testing.assert_allclose(i420_to_rgb(rgb_to_i420(rgb),4,4),rgb,atol=2)

    def test_architecture_and_global_path(self):
        m=model();fe=m.policy.features_extractor
        # CNN kernel sequence 3x3 / 4x4 / 3x3 + LayerNorm + Tanh latent
        convs=[layer for layer in fe.cnn if isinstance(layer,torch.nn.Conv2d)]
        self.assertEqual([c.kernel_size for c in convs],[(3,3),(4,4),(3,3)])
        self.assertIsInstance(fe.fc[-1],torch.nn.Tanh)
        self.assertIsInstance(fe.fc[-2],torch.nn.LayerNorm)
        self.assertIsInstance(fe.spatial_fc[-2],torch.nn.LayerNorm)
        self.assertEqual(fe.spatial_fc[0].in_features,16*19*29)
        self.assertIsInstance(m.policy.action_net,torch.nn.Linear)
        x={"mb":torch.zeros(2,4,20,30),"global":torch.zeros(2,16)}
        a=fe(x);x["global"][1]=1;b=fe(x)
        self.assertFalse(torch.equal(b[0],b[1]));self.assertTrue(torch.all(b.abs()<=1))
        extreme={"mb":np.ones((1,4,20,30),np.float32),"global":np.full((1,16),50.0,np.float32)}
        act,_=m.predict(extreme,deterministic=True)
        self.assertEqual(act.shape,(1,35))
        self.assertTrue(np.all(np.isfinite(act)))
        m.env.close()

    def test_v5_mb_zscore_smooth_tanh_and_tp_over_raw_reward(self):
        rng=np.random.default_rng(42)
        env=RLRCEncoderEnv([np.zeros(480*320*3//2,np.uint8)]*4,480,320,
                           target_bitrate_kbps=120,task="car",lambda_task=20.0)
        self.assertEqual((env.act_h,env.act_w),(5,7))
        self.assertEqual(env.max_qp_delta,10.0)
        self.assertEqual(env.action_space.shape,(35,))
        # Realistic C-level scale disparity: energy up to 30k vs inv_qscale ~100..400.
        st={
            "energy":rng.uniform(0.0,30000.0,(20,30)).astype(np.float32),
            "intra_cost":rng.uniform(50.0,8000.0,(20,30)).astype(np.float32),
            "propagate_cost":rng.uniform(0.0,5000.0,(20,30)).astype(np.float32),
            "inv_qscale":rng.uniform(100.0,400.0,(20,30)).astype(np.float32),
        }
        mb=env._mb_maps(st)
        self.assertEqual(mb.shape,(4,20,30))
        self.assertTrue(np.isfinite(mb).all())
        # All 4 channels stay balanced (std ~ 1.0), preventing energy from drowning inv_qscale.
        for c in range(4):
            self.assertAlmostEqual(float(mb[c].std()),1.0,places=2)
        # Smooth tanh + bilinear upsampling preserves constants and stays strictly in (-10, 10)
        up_const=env._upsample_action(np.full(35,np.arctanh(0.5),np.float32))
        self.assertEqual(up_const.shape,(20,30))
        np.testing.assert_allclose(up_const,5.0,atol=1e-5)
        grid=np.linspace(-3.0,3.0,35,dtype=np.float32)
        up_grad=env._upsample_action(grid)
        self.assertEqual(up_grad.shape,(20,30))
        self.assertTrue(np.all(up_grad>-10.0) and np.all(up_grad<10.0))
        self.assertGreater(float(up_grad[-1,-1]),float(up_grad[0,0]))
        up_ext=env._upsample_action(np.linspace(-10.0,10.0,35,dtype=np.float32))
        self.assertTrue(np.all(up_ext>=-10.0) and np.all(up_ext<=10.0))
        # Paper Sec. 5.1 reward: r_task = TP / #raw_boxes (= recall), no precision-hacking loophole.
        b1=np.array([[0,0,20,20,.9,2]],np.float32)
        b2=np.array([[160,160,180,180,.9,2]],np.float32)
        raw_two=np.concatenate([b1,b2])
        class HalfMissDetector:
            def __init__(self):self.n=0
            def detect(self,rgb):
                self.n+=1
                return raw_two if self.n==1 else b1  # 2 raw cars, only 1 survives compression
        env._detector=HalfMissDetector()
        frame=np.full(480*320*3//2,128,np.uint8)
        env.coded=1;env.total_bits=4000
        r,blk,info=env._compute_reward(frame,frame,{"i_frame_count":0,"frame_size":4000})
        self.assertAlmostEqual(info["precision"],1.0,places=6)
        self.assertAlmostEqual(info["recall"],0.5,places=6)
        self.assertAlmostEqual(info["r_task"],0.5,places=6)
        self.assertAlmostEqual(r,info["r_bitrate"]+20.0*0.5,places=5)
        np.testing.assert_allclose(blk[0:2,0:2],1.0)
        np.testing.assert_allclose(blk[10:12,10:12],0.0)

    def test_high_return_scale_preserves_tanh_gradients_across_updates(self):
        """Regression guard for the Kaggle V2 Update-2 shared-trunk Tanh collapse."""
        from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
        from train import _export_vecnorm, _restore_vecnorm
        class HighReturnEnv(gym.Env):
            observation_space = spaces.Dict({"mb":spaces.Box(-10,10,(4,20,30),np.float32),
                                             "global":spaces.Box(-10,10,(16,),np.float32)})
            action_space = spaces.Box(-10,10,(35,),np.float32)
            def reset(self,seed=None,options=None):
                super().reset(seed=seed);self.t=0;self.rng=np.random.default_rng(7)
                return self._obs(),{}
            def _obs(self):
                return {"mb":self.rng.normal(0.0,1.0,(4,20,30)).astype(np.float32),
                        "global":np.linspace(0.1,0.9,16,dtype=np.float32)}
            def step(self,a):
                self.t+=1
                # Realistic Kaggle scale: r ~ 14/step over long episodes (G_t ~ 1000).
                r = 14.0 - 0.1 * float(np.mean(np.square(np.tanh(a))))
                br = np.zeros((20,30),np.float32); br[8:12,10:18] = 1.0
                return self._obs(),r,self.t==256,False,{"block_reward":br}
        base = DummyVecEnv([HighReturnEnv])
        vn = VecNormalize(VecMonitor(base),norm_obs=False,norm_reward=True,clip_reward=10.0,gamma=0.99)
        env = BlockRewardVecWrapper(vn,(20,30))
        m = AuxPPO("MultiInputPolicy",env,n_steps=128,batch_size=32,n_epochs=10,device="cpu",seed=11,
            policy_kwargs={"features_extractor_class":StatsCNNExtractor,
                "features_extractor_kwargs":{"latent_dim":64},
                "net_arch":{"pi":[64,64],"vf":[64,64]}},
            aux_loss_coef=0.1,mb_shape=(20,30))
        try:
            m.learn(384)  # 3 full 10-epoch PPO updates
            vals = m.logger.name_to_value
            self.assertLess(vals["train/latent_tanh_sat_frac"], 0.25)
            self.assertGreater(vals["train/latent_std"], 0.05)
            self.assertGreater(vals["gradient/policy_shared_norm"], 1e-3)
            self.assertGreater(vals["gradient/weighted_auxiliary_shared_norm"], 1e-4)
            exported = _export_vecnorm(env)
            self.assertGreater(exported["var"], 10.0)
            vn2 = VecNormalize(DummyVecEnv([HighReturnEnv]),norm_obs=False,norm_reward=True)
            _restore_vecnorm(vn2, exported)
            self.assertAlmostEqual(vn2.ret_rms.var, exported["var"])
            vn2.close()
        finally:
            env.close()

    def test_log_probability_and_save_reload(self):
        m=model();o=m.env.reset();x,_=m.policy.obs_to_tensor(o)
        with torch.no_grad():
            actions,values,lp=m.policy(x)
            v,again,entropy=m.policy.evaluate_actions(x,actions)
        torch.testing.assert_close(lp,again);torch.testing.assert_close(values,v)
        self.assertEqual(tuple(actions.shape),(1,35));self.assertTrue(torch.isfinite(entropy).all())
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"model.zip";m.save(p)
            self.assertEqual(checkpoint_binding(p),m.paper_binding)
            n=AuxPPO.load(p,device="cpu")
            np.testing.assert_array_equal(m.predict(o,deterministic=True)[0],n.predict(o,deterministic=True)[0])
        m.env.close()

    def test_real_short_ppo_updates_actor_and_auxiliary(self):
        m=model();actor=m.policy.action_net.weight.detach().clone();aux=m.policy.reward_head[0].weight.detach().clone()
        from train import RolloutDiagnostics
        class LoggedRollout(RolloutDiagnostics):
            def _on_rollout_end(self):
                super()._on_rollout_end()
                self.recorded=dict(self.logger.name_to_value)
        callback=LoggedRollout()
        m.learn(16,callback=callback)  # CPU fixture, not video training.
        self.assertFalse(torch.equal(actor,m.policy.action_net.weight))
        self.assertFalse(torch.equal(aux,m.policy.reward_head[0].weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in m.policy.parameters()))
        self.assertIn("gradient/policy_shared_norm",m.logger.name_to_value)
        self.assertIn("train/latent_tanh_sat_frac",m.logger.name_to_value)
        # SB3 dumps/clears rollout metrics BEFORE train(); inspect at that boundary.
        self.assertIn("state/g15_std",callback.recorded)
        self.assertIn("state/mb3_std",callback.recorded)
        m.env.close()

    def test_old_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"old.zip"
            with zipfile.ZipFile(p,"w") as z:z.writestr("data",json.dumps({"num_timesteps":1000000}))
            with self.assertRaises(ValueError):checkpoint_binding(p)

    def test_update_boundary_stop_and_bound_resume(self):
        from train import save_model,load_model
        m=model();m.session_stop_iteration=1;seen=[]
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"latest.zip"
            def saved(net):
                seen.append(net.num_timesteps)
                save_model(net,path)
            m.on_update=saved;m.learn(100)
            self.assertEqual(seen,[8]);self.assertEqual(m.num_timesteps,8)
            self.assertEqual(m.paper_iterations,1)
            n=load_model(path,env=m.env,device="cpu")
            self.assertFalse(hasattr(n,"session_stop_iteration"))
            self.assertEqual(n.paper_iterations,1)
            before=n.policy.optimizer.state_dict()["state"]
            self.assertTrue(before)
            n.session_stop_iteration=2;n.learn(8,reset_num_timesteps=False)
            self.assertEqual(n.num_timesteps,16);self.assertEqual(n.paper_iterations,2)
            ident=path.with_suffix(".identity.json");d=json.loads(ident.read_text());d["model_sha256"]="bad"
            ident.write_text(json.dumps(d))
            with self.assertRaises(ValueError):load_model(path,device="cpu")
        m.env.close()

    def test_continue_from_preserves_weights_vecnorm_counters_and_resets_optimizer(self):
        from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
        from train import (
            _eval_cache_key, _legacy_eval_cache_key, _export_vecnorm,
            continue_from_parent, load_model, save_model,
            seed_caches_from_parent, validate_continue_parent,
        )
        src_now = source_binding()
        parent_src = dict(src_now)
        parent_src["src/train.py"] = "0" * 64  # Simulate prior Phase-1 train.py commit
        base_invariants = {
            "schema": SCHEMA,
            "runtime": {"python": "3.11"},
            "binary_sha256": "b" * 64,
            "pixel_tools": {"ffmpeg_sha256": "f" * 64},
            "state_transform": "st-v5",
            "action_mapping": "am-v5",
            "detector_weights_sha256": "w" * 64,
            "dataset": {"videos": {"train": [], "val": []}, "missing": {"train": [], "val": []}},
            "reward": "paper-r-v5",
            "reward_normalization": "vecnorm-r",
            "architecture": "arch-v5",
            "x264_commit": "c" * 40,
        }
        parent_binding = {
            **base_invariants,
            "source": parent_src,
            "settings": {"timesteps": 20_000_000, "n_envs": 8, "seed": 0,
                         "act_h": 5, "act_w": 7, "max_qp_delta": 10.0,
                         "allow_incomplete_val": False, "val_every": 200_000},
        }
        child_binding = {
            **base_invariants,
            "source": src_now,
            "settings": {"timesteps": 20_000_000, "n_envs": 8, "seed": 0,
                         "act_h": 5, "act_w": 7, "max_qp_delta": 10.0,
                         "allow_incomplete_val": False, "val_every": 200_000,
                         "lr": 1e-4, "batch_size": 4, "target_kl": 0.05},
        }
        vn1 = VecNormalize(VecMonitor(DummyVecEnv([Tiny])), norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
        env1 = BlockRewardVecWrapper(vn1, (20, 30))
        vn2 = VecNormalize(VecMonitor(DummyVecEnv([Tiny])), norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
        env2 = BlockRewardVecWrapper(vn2, (20, 30))
        try:
            parent = AuxPPO("MultiInputPolicy", env1, n_steps=8, batch_size=4, n_epochs=2,
                            learning_rate=3e-4, device="cpu", seed=19,
                            policy_kwargs={"features_extractor_class": StatsCNNExtractor,
                                           "net_arch": {"pi": [64, 64], "vf": [64, 64]}})
            parent.paper_binding = parent_binding
            parent.learn(8)
            parent.num_timesteps = 2_555_904
            parent.paper_iterations = 156
            parent._n_updates = 1560
            parent.paper_selection = {"best_score": -8.81, "last_validation": 2_555_904}
            vn1.ret_rms.mean = 1255.25
            vn1.ret_rms.var = 223244.0
            vn1.ret_rms.count = 2_555_904.0

            with tempfile.TemporaryDirectory() as td:
                parent_dir = Path(td) / "parent_run"
                child_dir = Path(td) / "child_run"
                parent_dir.mkdir()
                child_dir.mkdir()
                parent_ckpt = parent_dir / "best_validation.zip"
                save_model(parent, parent_ckpt)

                # Seed dummy raw_det_cache and legacy eval_cache in parent_dir
                raw_key = "abcd1234abcd1234"
                (parent_dir / "raw_det_cache" / raw_key).mkdir(parents=True)
                (parent_dir / "raw_det_cache" / raw_key / "vid1.npz").write_bytes(b"npz-bytes")
                legacy_eval = parent_dir / "eval_cache" / _legacy_eval_cache_key(parent_binding)
                legacy_eval.mkdir(parents=True)
                (legacy_eval / "baseline_1.json").write_text('{"kbps": 120.0}', encoding="utf8")

                # Compatible parent passes; mismatched non-train.py source or binary fails
                pb, pident, _ = validate_continue_parent(parent_ckpt, child_binding)
                self.assertEqual(pb, parent_binding)

                bad_binding = json.loads(json.dumps(child_binding))
                bad_binding["source"]["src/policy.py"] = "1" * 64
                with self.assertRaises(ValueError):
                    validate_continue_parent(parent_ckpt, bad_binding)

                bad_bin = json.loads(json.dumps(child_binding))
                bad_bin["binary_sha256"] = "9" * 64
                with self.assertRaises(ValueError):
                    validate_continue_parent(parent_ckpt, bad_bin)

                # Seed caches from parent -> child (also verify eval_cache skipped on mismatched binary)
                seed_caches_from_parent(parent_dir, pb, child_dir, child_binding, raw_key)
                self.assertTrue((child_dir / "raw_det_cache" / raw_key / "vid1.npz").is_file())
                self.assertTrue((child_dir / "eval_cache" / _eval_cache_key(child_binding) / "baseline_1.json").is_file())
                child_bad_bin = Path(td) / "child_bad_bin"
                child_bad_bin.mkdir()
                seed_caches_from_parent(parent_dir, pb, child_bad_bin, bad_bin, raw_key)
                self.assertFalse((child_bad_bin / "eval_cache").exists())

                # Construct fresh child model with stabilized PPO settings & load parent state
                child = AuxPPO("MultiInputPolicy", env2, n_steps=8, batch_size=4, n_epochs=2,
                               learning_rate=1e-4, target_kl=0.05, device="cpu", seed=7,
                               policy_kwargs={"features_extractor_class": StatsCNNExtractor,
                                              "net_arch": {"pi": [64, 64], "vf": [64, 64]}})
                child.paper_binding = child_binding
                sel = continue_from_parent(child, env2, parent_ckpt, pident, "cpu")

                # Bit-exact predictions + restored counters/selection/vecnorm + clean Adam optimizer
                obs = env2.reset()
                np.testing.assert_array_equal(
                    parent.predict(obs, deterministic=True)[0],
                    child.predict(obs, deterministic=True)[0],
                )
                self.assertEqual(child.num_timesteps, 2_555_904)
                self.assertEqual(child.paper_iterations, 156)
                self.assertEqual(child._n_updates, 1560)
                self.assertEqual(sel, {"best_score": -8.81, "last_validation": 2_555_904})
                self.assertAlmostEqual(_export_vecnorm(env2)["var"], 223244.0)
                self.assertEqual(child.policy.optimizer.state_dict()["state"], {})
                self.assertAlmostEqual(child.policy.optimizer.param_groups[0]["lr"], 1e-4)
                self.assertAlmostEqual(child.target_kl, 0.05)

                # Step forward without resetting num_timesteps, save, and strict-reload
                child.learn(8, reset_num_timesteps=False)
                self.assertEqual(child.num_timesteps, 2_555_912)
                self.assertEqual(child.paper_iterations, 157)
                child_ckpt = child_dir / "latest.zip"
                save_model(child, child_ckpt)
                reloaded = load_model(child_ckpt, env=env2, device="cpu")
                self.assertEqual(reloaded.num_timesteps, 2_555_912)
                self.assertAlmostEqual(reloaded.target_kl, 0.05)
                self.assertEqual(reloaded.batch_size, 4)
        finally:
            env1.close()
            env2.close()

    def test_target_kl_early_stops_before_kl_explosion(self):
        env = BlockRewardVecWrapper(DummyVecEnv([Tiny]), (20, 30))
        try:
            m = AuxPPO("MultiInputPolicy", env, n_steps=16, batch_size=8, n_epochs=25,
                       learning_rate=5e-2, target_kl=0.05, device="cpu", seed=13, verbose=0,
                       policy_kwargs={"features_extractor_class": StatsCNNExtractor,
                                      "net_arch": {"pi": [64, 64], "vf": [64, 64]}})
            m.learn(16)
            self.assertLess(m._n_updates, 25)
            self.assertLess(m.logger.name_to_value["train/approx_kl"], 1.0)
        finally:
            env.close()

    def test_auxiliary_has_no_zero_target_downweight(self):
        with self.assertRaises(ValueError):
            AuxPPO("MultiInputPolicy",DummyVecEnv([Tiny]),aux_empty_weight=.05)

    def test_detection_matching_and_empty_conventions(self):
        b=np.array([[0,0,20,20,.8,2]],np.float32);duplicate=np.concatenate([b,b])
        self.assertEqual(precision_recall(b,duplicate),(.5,1.))
        self.assertEqual(precision_recall(np.empty((0,6)),np.empty((0,6))),(1.,1.))
        br=detection_reward_per_block(b,duplicate,30,20,480,320)
        # Local TP / #raw_boxes: the single raw box [0,0,20,20] matched -> 1.0 on its 2x2 MBs.
        np.testing.assert_allclose(br[0:2,0:2],1.0)
        self.assertEqual(np.count_nonzero(br),4)
        # Missed raw car carries 0 on its MBs while matched raw car carries 1.0.
        b2=np.array([[160,160,180,180,.8,2]],np.float32);two=np.concatenate([b,b2])
        self.assertEqual(precision_recall(two,b),(1.0,0.5))
        br2=detection_reward_per_block(two,b,30,20,480,320)
        np.testing.assert_allclose(br2[0:2,0:2],1.0)
        np.testing.assert_allclose(br2[10:12,10:12],0.0)
        self.assertEqual(np.count_nonzero(br2),4)

@unittest.skipUnless((ROOT/"src/librlxd.so").is_file(),"Native x264 not built")
class CausalNativeContracts(unittest.TestCase):
    def test_raw_cache_preserves_rewards_bits_and_does_not_cache_recons(self):
        class Detector:
            def __init__(self):self.calls=0
            def detect(self,rgb):
                self.calls+=1;return np.array([[5,5,20,20,.9,2]],np.float32)
        frames=[np.concatenate([np.full(480*320,64+i%3,np.uint8),np.full(480*320//2,128,np.uint8)]) for i in range(12)]
        outputs=[]
        for cache_size in (0,100):
            det=Detector();env=RLRCEncoderEnv(frames,480,320,task="car",detector=det,
                act_res=(5,7),lambda_task=20,raw_cache_max_frames=cache_size)
            episodes=[]
            try:
                for repeat in range(2):
                    env.reset();done=False;rewards=[]
                    while not done:
                        _,r,done,_,info=env.step(np.zeros(35,np.float32));rewards.append(r)
                    episodes.append((rewards,env.total_bits))
                self.assertEqual(det.calls,48 if cache_size==0 else 27)
                self.assertLessEqual(len(env._raw_cache),cache_size)
                outputs.append(episodes)
            finally:env.close()
        self.assertEqual(outputs[0],outputs[1])

    def test_shared_disk_raw_cache_hits_on_fresh_worker(self):
        class Detector:
            def __init__(self):self.calls=0
            def detect(self,rgb):
                self.calls+=1;return np.array([[5,5,20,20,.9,2]],np.float32)
        frames=[np.concatenate([np.full(480*320,64+i,np.uint8),np.full(480*320//2,128,np.uint8)]) for i in range(12)]
        with tempfile.TemporaryDirectory() as td:
            d1=Detector();e1=RLRCEncoderEnv(frames,480,320,task="car",detector=d1,act_res=(5,7),lambda_task=20,raw_cache_dir=td)
            try:
                e1.reset();done=False;r1=[]
                while not done:_,r,done,_,_=e1.step(np.zeros(35,np.float32));r1.append(r)
                self.assertEqual(d1.calls,24)
            finally:e1.close()
            d2=Detector();e2=RLRCEncoderEnv(frames,480,320,task="car",detector=d2,act_res=(5,7),lambda_task=20,raw_cache_dir=td)
            try:
                e2.reset();done=False;r2=[];hits=[]
                while not done:_,r,done,_,info=e2.step(np.zeros(35,np.float32));r2.append(r);hits.append(info["raw_cache_hit"])
                self.assertEqual(d2.calls,12)  # recon only; 100% raw hits from disk
                self.assertTrue(all(h==1.0 for h in hits))
                self.assertEqual(r1,r2)
            finally:e2.close()

    def test_raw_cache_limits_are_enforced(self):
        class Detector:
            def detect(self,rgb):return np.array([[5,5,20,20,.9,2]],np.float32)
        frames=[np.concatenate([np.full(480*320,64+i,np.uint8),np.full(480*320//2,128,np.uint8)]) for i in range(12)]
        env=RLRCEncoderEnv(frames,480,320,task="car",detector=Detector(),act_res=(5,7),
            raw_cache_max_frames=2,raw_cache_max_bytes=24)
        try:
            env.reset();done=False
            while not done:_,_,done,_,_=env.step(np.zeros(35,np.float32))
            self.assertLessEqual(len(env._raw_cache),1);self.assertLessEqual(env._raw_cache_bytes,24)
        finally:env.close()

    def test_actual_selected_complexity_and_post_picture_budget(self):
        rng=np.random.default_rng(73);base=rng.integers(16,236,(320,480),dtype=np.uint8)
        frames=[np.concatenate([np.roll(base,i,axis=1).ravel(),np.full(480*320//2,128,np.uint8)]) for i in range(24)]
        env=RLRCEncoderEnv(frames,480,320,task="roi",act_res=(5,7));env.keep_recons=True
        values=[];original=env._observe_decision
        def observe(st):values.append(st["next_complexity"]);return original(st)
        env._observe_decision=observe
        try:
            obs,_=env.reset();done=False
            while not done:
                obs,_,done,_,info=env.step(np.zeros(35,np.float32))
                st=env.recon_history[info["picture"]][0]
                self.assertAlmostEqual(st["bitrate_error"],info["bitrate_error"],places=5)
            self.assertEqual(len(values),24);self.assertTrue(all(x>0 for x in values))
            self.assertGreater(np.std(values),1)
        finally:env.close()

    def test_video_conversion_honours_bt709_metadata(self):
        import shutil
        from video import load_video_i420,pixel_filter
        from yuv import i420_to_rgb
        ffmpeg=os.environ.get("RLRC_FFMPEG") or shutil.which("ffmpeg")
        if ffmpeg is None:
            import imageio_ffmpeg
            ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
        os.environ["RLRC_FFMPEG"]=ffmpeg
        w,h=16,16
        raw=np.concatenate([np.full(w*h,100,np.uint8),np.full(w*h//4,90,np.uint8),np.full(w*h//4,200,np.uint8)])
        with tempfile.TemporaryDirectory() as td:
            video=Path(td)/"color.mkv"
            subprocess.run([ffmpeg,"-v","error","-f","rawvideo","-pix_fmt","yuv420p","-s",f"{w}x{h}",
                "-r","30","-i","-","-frames:v","4","-c:v","ffv1","-colorspace","bt709","-color_range","tv",str(video)],input=raw.tobytes()*4,check=True)
            frames=load_video_i420(str(video),w,h)
            reference=subprocess.check_output([ffmpeg,"-v","error","-i",str(video),"-vf",pixel_filter(w,h,30),
                "-pix_fmt","rgb24","-f","rawvideo","-"])
            expected=np.frombuffer(reference,np.uint8).reshape(-1,h,w,3)
            self.assertGreater(len(frames),0);self.assertEqual(len(frames),len(expected))
            np.testing.assert_allclose(i420_to_rgb(frames[0],w,h),expected[0],atol=2)
            self.assertFalse(np.array_equal(frames[0],raw))

    def test_two_paused_encoder_owners_are_isolated(self):
        frames=[np.full(480*320*3//2,128,np.uint8) for _ in range(12)]
        a=RLRCEncoderEnv(frames,480,320,task="roi",act_res=(5,7))
        b=RLRCEncoderEnv(frames,480,320,task="roi",act_res=(5,7))
        try:
            a.reset();b.reset()
            for i in range(12):
                _,_,da,_,ia=a.step(np.full(35,.3,np.float32))
                _,_,db,_,ib=b.step(np.full(35,-.3,np.float32))
                self.assertEqual(ia["picture"],i);self.assertEqual(ib["picture"],i)
                self.assertEqual(da,i==11);self.assertEqual(db,i==11)
        finally:a.close();b.close()
    def test_actual_evaluator_and_decoder_with_synthetic_detector(self):
        import evaluate, shutil
        ffmpeg=shutil.which("ffmpeg")
        if ffmpeg is None:
            import imageio_ffmpeg
            ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
        os.environ["RLRC_FFMPEG"]=ffmpeg
        class Detector:
            def __init__(self):self.calls=0
            def detect(self,rgb):self.calls+=1;return np.array([[5,5,20,20,.9,2]],np.float32)
        class Policy:
            def predict(self,obs,deterministic=True):return np.zeros(35,np.float32),None
        frames=[np.concatenate([np.full(480*320,64+i,np.uint8),np.full(480*320//2,128,np.uint8)]) for i in range(16)]
        for policy in (None,Policy()):
            det=Detector()
            r=evaluate.encode_collect(frames,480,320,120,"car",det,model=policy,act_res=(5,7),max_qp_delta=10.0,device="cpu")
            self.assertEqual(det.calls,32)  # raw + recon once; no discarded env reward
            self.assertTrue(r["independent_decode_verified"])
            self.assertEqual(r["n_frames"],16)
            self.assertEqual((r["precision"],r["recall"]),(1.,1.))
            self.assertEqual(r["tp"],16)
            self.assertAlmostEqual(r["kbps"],r["bits"]*30/16/1000)

    def test_impulse_covers_buffering_and_terminal_pictures(self):
        w,h,n=480,320,37;rng=np.random.default_rng(31)
        base=rng.integers(16,236,(h,w),np.uint8)
        frames=[np.concatenate([np.roll(base,i,axis=1).ravel(),np.full(w*h//2,128,np.uint8)]) for i in range(n)]
        env=RLRCEncoderEnv(frames,w,h,task="roi",act_res=(5,7),max_qp_delta=10.0,lambda_task=1)
        env.keep_recons=True;packets=[];rewards=[];targets={3,35};done=False
        try:
            obs,_=env.reset()
            for i in range(n):
                self.assertAlmostEqual(float(obs["global"][1]),np.log1p(i)/8.0,places=6)
                self.assertAlmostEqual(float(obs["global"][12]),i/n,places=6)
                action=np.full(35,np.arctanh(0.5) if i in targets else 0.0,np.float32)
                obs,r,done,_,info=env.step(action)
                self.assertEqual(info["picture"],i);self.assertEqual(done,i==n-1)
                expected=5.0 if i in targets else 0.0
                np.testing.assert_allclose(env.recon_history[i][0]["qp_map"],expected,atol=1e-5)
                packets.append(info["stream_bytes"]);rewards.append(r)
                self.assertEqual(info["block_reward"].shape,(20,30))
            self.assertEqual(sum(map(len,packets))*8,env.total_bits)
            self.assertAlmostEqual(sum(rewards),env.episode_reward)
            with self.assertRaises(RuntimeError):env.step(np.zeros(35,np.float32))
            import shutil
            ffmpeg=shutil.which("ffmpeg")
            if ffmpeg is None:
                import imageio_ffmpeg
                ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
            with tempfile.TemporaryDirectory() as td:
                stream=Path(td)/"stream.h264";stream.write_bytes(b"".join(packets))
                raw=subprocess.check_output([ffmpeg,"-v","error","-i",str(stream),"-f","rawvideo","-pix_fmt","yuv420p","-"])
                size=w*h*3//2;self.assertEqual(len(raw),n*size)
                for i in range(n):self.assertEqual(raw[i*size:(i+1)*size],env.recon_history[i][1].tobytes())
        finally:env.close()

    def test_cancel_while_waiting_for_action_and_reset(self):
        frames=[np.full(480*320*3//2,128,np.uint8) for _ in range(12)]
        env=RLRCEncoderEnv(frames,480,320,task="roi",act_res=(5,7))
        env.reset();env.close();self.assertIsNone(env._worker)
        env.reset();env.step(np.zeros(35,np.float32));env.close();self.assertIsNone(env.enc)

if __name__=="__main__":unittest.main(verbosity=2)

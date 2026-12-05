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
        policy_kwargs={"features_extractor_class":StatsCNNExtractor,"net_arch":[]})
    m.paper_binding={"schema":SCHEMA,"source":source_binding(),"test_fixture":True}
    return m

class LearningContracts(unittest.TestCase):
    def test_architecture_and_global_path(self):
        m=model();fe=m.policy.features_extractor
        self.assertIsInstance(fe.fc[-1],torch.nn.Tanh)
        self.assertEqual(fe.spatial_fc[0].in_features,32*19*29)
        x={"mb":torch.zeros(2,4,20,30),"global":torch.zeros(2,16)}
        a=fe(x);x["global"][1]=1;b=fe(x)
        self.assertFalse(torch.equal(b[0],b[1]));self.assertTrue(torch.all(b.abs()<=1))
        m.env.close()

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
        m.learn(16)  # CPU unit fixture: 16 transitions, not video training.
        self.assertFalse(torch.equal(actor,m.policy.action_net.weight))
        self.assertFalse(torch.equal(aux,m.policy.reward_head[0].weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in m.policy.parameters()))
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

    def test_auxiliary_has_no_zero_target_downweight(self):
        with self.assertRaises(ValueError):
            AuxPPO("MultiInputPolicy",DummyVecEnv([Tiny]),aux_empty_weight=.05)

    def test_detection_matching_and_empty_conventions(self):
        b=np.array([[0,0,20,20,.8,2]],np.float32);duplicate=np.concatenate([b,b])
        self.assertEqual(precision_recall(b,duplicate),(.5,1.))
        self.assertEqual(precision_recall(np.empty((0,6)),np.empty((0,6))),(1.,1.))
        br=detection_reward_per_block(b,duplicate,30,20,480,320)
        self.assertEqual(br[0,0],.5);self.assertEqual(np.count_nonzero(br),1)

@unittest.skipUnless((ROOT/"src/librlxd.so").is_file(),"Native x264 not built")
class CausalNativeContracts(unittest.TestCase):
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
            def detect(self,rgb):return np.array([[5,5,20,20,.9,2]],np.float32)
        class Policy:
            def predict(self,obs,deterministic=True):return np.zeros(35,np.float32),None
        frames=[np.concatenate([np.full(480*320,64+i,np.uint8),np.full(480*320//2,128,np.uint8)]) for i in range(16)]
        for policy in (None,Policy()):
            r=evaluate.encode_collect(frames,480,320,120,"car",Detector(),model=policy,device="cpu")
            self.assertTrue(r["independent_decode_verified"])
            self.assertEqual(r["n_frames"],16)
            self.assertEqual((r["precision"],r["recall"]),(1.,1.))
            self.assertEqual(r["tp"],16)
            self.assertAlmostEqual(r["kbps"],r["bits"]*30/16/1000)

    def test_impulse_covers_buffering_and_terminal_pictures(self):
        w,h,n=480,320,37;rng=np.random.default_rng(31)
        base=rng.integers(16,236,(h,w),np.uint8)
        frames=[np.concatenate([np.roll(base,i,axis=1).ravel(),np.full(w*h//2,128,np.uint8)]) for i in range(n)]
        env=RLRCEncoderEnv(frames,w,h,task="roi",act_res=(5,7),lambda_task=1)
        env.keep_recons=True;packets=[];rewards=[];targets={3,35};done=False
        try:
            obs,_=env.reset()
            for i in range(n):
                self.assertAlmostEqual(float(obs["global"][1]),i/n,places=6)
                action=np.full(35,np.arctanh(.5) if i in targets else 0,np.float32)
                obs,r,done,_,info=env.step(action)
                self.assertEqual(info["picture"],i);self.assertEqual(done,i==n-1)
                expected=6. if i in targets else 0.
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

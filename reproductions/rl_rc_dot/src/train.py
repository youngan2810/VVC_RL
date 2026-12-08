"""Paper-aligned car reproduction. Fixed global horizon, update-boundary saves.

Unknown author choices are declared in README, not silently called exact.
No VVC modules, GT labels, Test selection, observation normalization or LR schedule.
"""
import argparse
import hashlib
import json
import os
os.environ["MPLBACKEND"]="Agg"
os.environ["YOLOv5_AUTOINSTALL"]="false"
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"src"))
from protocol import SCHEMA, X264, RATES, sha, atomic, source_binding, runtime_binding, data_binding, checkpoint_binding, pixel_binding
from env import RLRCEncoderEnv
from policy import StatsCNNExtractor
from ppo_aux import AuxPPO, BlockRewardVecWrapper
from video import StreamWindowSampler
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback


class RolloutDiagnostics(BaseCallback):
    """Observe existing transition metrics; never change rewards or actions."""
    KEYS=("precision","recall","r_bitrate","r_task","bitrate_error",
          "action_abs_mean","action_sat_frac","raw_cache_hit")

    def _on_rollout_start(self):
        self.sums={k:0. for k in self.KEYS};self.counts={k:0 for k in self.KEYS}

    def _on_step(self):
        for info in self.locals.get("infos",[]):
            for key in self.KEYS:
                if key in info:self.sums[key]+=float(info[key]);self.counts[key]+=1
        return True

    def _on_rollout_end(self):
        import numpy as np
        for key in self.KEYS:
            if self.counts[key]:self.logger.record("rollout/"+key,self.sums[key]/self.counts[key])
        states=self.model.rollout_buffer.observations["global"].reshape(-1,16)
        for i in range(16):
            column=states[:,i]
            self.logger.record(f"state/g{i}_min",float(column.min()))
            self.logger.record(f"state/g{i}_max",float(column.max()))
            self.logger.record(f"state/g{i}_std",float(column.std()))
        mb_states=self.model.rollout_buffer.observations["mb"]
        for c in range(mb_states.shape[-3]):
            ch=mb_states[...,c,:,:]
            self.logger.record(f"state/mb{c}_std",float(ch.std()))


def parser():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True,help="Root containing paper train/ and val/ MOV files")
    ap.add_argument("--detector-repo",required=True)
    ap.add_argument("--detector-weights",required=True)
    ap.add_argument("--preflight",required=True)
    ap.add_argument("--ffmpeg",default="ffmpeg")
    ap.add_argument("--out",required=True)
    ap.add_argument("--resume",default="",help="Matching run's latest.zip; full run directory required")
    ap.add_argument("--continue-from",default="",help="Compatible schema/5 checkpoint (e.g. best_validation.zip) to warm-continue into a fresh --out dir with new PPO optimizer settings")
    ap.add_argument("--seed-cache-from",default="",help="Optional prior run directory (e.g. V3/V4 run/) to reuse verified raw_det_cache & baseline eval_cache for a fresh V5 run; never loads weights")
    ap.add_argument("--timesteps",type=int,default=20_000_000,help="Fixed TOTAL horizon, including resumed steps")
    ap.add_argument("--n-envs",type=int,default=8)
    ap.add_argument("--env-devices",nargs="+",default=["cuda:0"])
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--act-h",type=int,default=5)
    ap.add_argument("--act-w",type=int,default=7)
    ap.add_argument("--max-qp-delta",type=float,default=10.0,help="Delta-QP scale applied to tanh-squashed action grid")
    ap.add_argument("--lr",type=float,default=3e-4,help="PPO Adam learning rate (paper/SB3 default 3e-4)")
    ap.add_argument("--batch-size",type=int,default=128,help="PPO minibatch size (128 balances update count and variance on 16384-step rollouts)")
    ap.add_argument("--target-kl",type=float,default=0.30,help="Optional PPO KL early-stop threshold (0.30 allows full epochs while blocking KL explosions); <=0 disables")
    ap.add_argument("--allow-incomplete-val",action="store_true")
    ap.add_argument("--val-every",type=int,default=200_000)
    ap.add_argument("--checkpoint-every-updates",type=int,default=25)
    ap.add_argument("--session-updates",type=int,default=0,help="Bound session to complete PPO updates; 0=global horizon")
    ap.add_argument("--session-hours",type=float,default=0,help="Soft limit between COMPLETE updates, excluding current validation")
    ap.add_argument("--yuv-cache-dir",default="",help="Optional directory to cache decoded I420 .yuv streams across episodes")
    return ap


def make_env(args,rank,raw_cache_dir=""):
    sampler=StreamWindowSampler(args.data,split="train",width=480,height=320,
        seed=args.seed*1000+rank,mode="full",yuv_cache_dir=args.yuv_cache_dir)
    device=args.env_devices[rank%len(args.env_devices)]
    def create():
        return RLRCEncoderEnv(None,480,320,target_bitrate_kbps=120,task="car",
            lambda_task=20,act_res=(args.act_h,args.act_w),max_qp_delta=args.max_qp_delta,
            frames_provider=sampler.sample,
            bitrate_range=(50,200),device=device,reward_mode="paper",
            raw_cache_dir=raw_cache_dir)
    return create


def _find_vecnorm(venv):
    cur = venv
    while cur is not None:
        if isinstance(cur, VecNormalize):
            return cur
        cur = getattr(cur, "venv", None)
    return None


def _export_vecnorm(venv):
    vn = _find_vecnorm(venv)
    if vn is None or vn.ret_rms is None:
        return None
    return {
        "mean": float(vn.ret_rms.mean),
        "var": float(vn.ret_rms.var),
        "count": float(vn.ret_rms.count),
        "clip_reward": float(vn.clip_reward),
        "gamma": float(vn.gamma),
        "epsilon": float(vn.epsilon),
    }


def _restore_vecnorm(venv, state):
    vn = _find_vecnorm(venv)
    if vn is None or not state:
        return
    vn.ret_rms.mean = float(state["mean"])
    vn.ret_rms.var = float(state["var"])
    vn.ret_rms.count = float(state["count"])


def save_model(model,path):
    path=Path(path);tmp=path.with_name(path.stem+".tmp.zip")
    model.paper_vecnorm=_export_vecnorm(model.get_env())
    model.save(tmp);tmp.replace(path)
    atomic(path.with_suffix(".identity.json"),{"schema":SCHEMA,"model_sha256":sha(path),
        "timesteps":model.num_timesteps,"updates":model.paper_iterations,
        "binding":model.paper_binding,"at_update_boundary":True})


def load_model(path,**kwargs):
    b=checkpoint_binding(path)
    ident=Path(path).with_suffix(".identity.json")
    if not ident.is_file(): raise ValueError("Missing checkpoint identity")
    ident=json.loads(ident.read_text())
    if ident["model_sha256"]!=sha(path) or ident["binding"]!=b or not ident["at_update_boundary"]:
        raise ValueError("Checkpoint hash/binding/boundary mismatch")
    model=AuxPPO.load(path,**kwargs)
    if model.num_timesteps!=ident["timesteps"]: raise ValueError("Checkpoint step identity mismatch")
    return model


def _eval_cache_key(binding):
    """Baseline x264 RD + raw Val detections depend only on codec/pixel/detector invariants."""
    invariant = {
        "binary_sha256": binding["binary_sha256"],
        "pixel_tools": binding["pixel_tools"],
        "detector_weights_sha256": binding["detector_weights_sha256"],
        "x264_commit": binding["x264_commit"],
    }
    return hashlib.sha256(json.dumps(invariant, sort_keys=True).encode()).hexdigest()


def _legacy_eval_cache_key(binding):
    return hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()


def validate_continue_parent(path, expected_binding):
    """Verify parent checkpoint integrity and exact env/codec/model/data invariants."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Continue-from checkpoint not found: {path}")
    ident_path = path.with_suffix(".identity.json")
    if not ident_path.is_file():
        raise ValueError(f"Missing checkpoint identity for continue-from: {ident_path}")
    ident = json.loads(ident_path.read_text())
    with zipfile.ZipFile(path) as z:
        data = json.loads(z.read("data"))
    parent_binding = data.get("paper_binding")
    if not isinstance(parent_binding, dict) or parent_binding.get("schema") != SCHEMA:
        raise ValueError("Continue-from requires matching schema checkpoint")
    if ident.get("model_sha256") != sha(path) or ident.get("binding") != parent_binding or not ident.get("at_update_boundary"):
        raise ValueError("Continue-from checkpoint hash/binding/boundary mismatch")
    if data.get("num_timesteps") != ident.get("timesteps"):
        raise ValueError("Continue-from checkpoint step identity mismatch")
    for key in (
        "schema", "runtime", "binary_sha256", "pixel_tools",
        "state_transform", "action_mapping", "detector_weights_sha256", "dataset",
        "reward", "reward_normalization", "architecture", "x264_commit",
    ):
        if parent_binding.get(key) != expected_binding.get(key):
            raise ValueError(f"Continue-from incompatible on '{key}'")
    for skey in ("act_h", "act_w", "max_qp_delta", "allow_incomplete_val"):
        if parent_binding.get("settings", {}).get(skey) != expected_binding["settings"][skey]:
            raise ValueError(f"Continue-from incompatible on settings['{skey}']")
    parent_non_train = {k: v for k, v in parent_binding.get("source", {}).items() if k != "src/train.py"}
    current_non_train = {k: v for k, v in expected_binding["source"].items() if k != "src/train.py"}
    if parent_non_train != current_non_train:
        raise ValueError("Continue-from requires identical codec, env, policy, PPO, and eval source files")
    return parent_binding, ident, data


def seed_caches_from_parent(parent_dir, parent_binding, out, binding, raw_cache_key):
    """Copy verified raw_det_cache and baseline eval_cache into a fresh run.

    raw_det_cache is keyed strictly by (detector_weights_sha256, pixel_tools).
    baseline eval_cache is copied only when (binary_sha256, pixel_tools,
    detector_weights_sha256, x264_commit) match identically.
    """
    parent_dir = Path(parent_dir)
    out = Path(out)
    src_raw = parent_dir / "raw_det_cache" / raw_cache_key
    if src_raw.is_dir():
        dst_raw = out / "raw_det_cache" / raw_cache_key
        dst_raw.mkdir(parents=True, exist_ok=True)
        for item in src_raw.glob("*.npz"):
            dst = dst_raw / item.name
            if not dst.exists():
                shutil.copy2(item, dst)
    if parent_binding is not None and all(
        parent_binding.get(k) == binding.get(k)
        for k in ("binary_sha256", "pixel_tools", "detector_weights_sha256", "x264_commit")
    ):
        dst_eval = out / "eval_cache" / _eval_cache_key(binding)
        for cand_key in (_eval_cache_key(parent_binding), _legacy_eval_cache_key(parent_binding)):
            src_eval = parent_dir / "eval_cache" / cand_key
            if src_eval.is_dir():
                dst_eval.mkdir(parents=True, exist_ok=True)
                for item in src_eval.glob("*.json"):
                    dst = dst_eval / item.name
                    if not dst.exists():
                        shutil.copy2(item, dst)
                break


def continue_from_parent(model, venv, parent_path, parent_ident, device):
    """Load policy weights, VecNormalize stats, counters, and selection with a fresh optimizer."""
    parent_model = AuxPPO.load(parent_path, device=device)
    try:
        if parent_model.num_timesteps != parent_ident["timesteps"]:
            raise ValueError("Continue-from parent step mismatch")
        model.policy.load_state_dict(parent_model.policy.state_dict(), strict=True)
        _restore_vecnorm(venv, getattr(parent_model, "paper_vecnorm", None))
        model.num_timesteps = int(parent_model.num_timesteps)
        model.paper_iterations = int(getattr(parent_model, "paper_iterations", parent_ident["updates"]))
        model._n_updates = int(getattr(parent_model, "_n_updates", 0))
        parent_sel = getattr(parent_model, "paper_selection", None) or {}
        selection = {
            "best_score": parent_sel.get("best_score"),
            "last_validation": int(parent_sel.get("last_validation", model.num_timesteps)),
        }
        model.paper_selection = dict(selection)
        return selection
    finally:
        del parent_model


def validation(model,args,out):
    from evaluate import encode_collect,load_frames,EvalCache
    from tasks import CarDetector
    from bdrate import bd_rate,nanmean_sem
    import numpy as np
    detector=CarDetector(device=args.device)
    cache_dir=out/"eval_cache"/_eval_cache_key(model.paper_binding)
    legacy_dir=out/"eval_cache"/_legacy_eval_cache_key(model.paper_binding)
    if not cache_dir.is_dir() and legacy_dir.is_dir():
        cache_dir=legacy_dir
    cache=EvalCache(str(cache_dir))
    points=[];per_video=[]
    for record in model.paper_binding["dataset"]["videos"]["val"]:
        video=record["video"]
        matches=[Path(args.data)/"val"/(video+ext) for ext in (".mov",".mp4")]
        path=next(p for p in matches if p.is_file())
        frames=load_frames(str(path),480,320,None)
        rows={"x264":[],"h264_rl":[]}
        for rate in RATES:
            for name,policy in (("x264",None),("h264_rl",model)):
                r=encode_collect(frames,480,320,rate,"car",detector,model=policy,
                    act_res=(args.act_h,args.act_w),max_qp_delta=args.max_qp_delta,
                    device=args.device,cache=cache,
                    stream_path=str(path),max_frames=None)
                if r["n_frames"]!=len(frames): raise RuntimeError("Validation picture coverage differs")
                rows[name].append(r);points.append({"video":video,"target_kbps":rate,"method":name,**r})
        per_video.append({"video":video,**{metric:bd_rate(
            [r["kbps"] for r in rows["x264"]],[r[metric] for r in rows["x264"]],
            [r["kbps"] for r in rows["h264_rl"]],[r[metric] for r in rows["h264_rl"]])
            for metric in ("precision","recall","psnr")}})
    summary={m:dict(zip(("mean","sem","valid","NA"),nanmean_sem([r[m] for r in per_video]))) for m in ("precision","recall","psnr")}
    # Selection follows the training task objective (TP / #raw_boxes = Recall,
    # paper Sec. 5.1 "true positives divided by total positives"): finite mean
    # Validation Recall BD-rate and a computable curve for EVERY declared
    # available validation video. Precision and PSNR BD-rates are also saved.
    score=summary["recall"]["mean"]
    eligible=summary["recall"]["valid"]==len(per_video) and np.isfinite(score)
    report={"timesteps":model.num_timesteps,"updates":model.paper_iterations,
        "metrics":summary,"eligible":bool(eligible),
        "selection":"minimum mean Validation Recall BD-rate (TP/#raw, paper Sec. 5.1 'TP / total positives'); no Test",
        "points":points,"per_video":per_video}
    # Preserve NA as JSON null, never silently discard it in selection.
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    atomic(out/f"validation_{model.num_timesteps:09}.json",clean(report))
    return score,bool(eligible)


def main():
    args=parser().parse_args();out=Path(args.out)
    if min(args.timesteps,args.n_envs,args.act_h,args.act_w,args.val_every,args.checkpoint_every_updates)<=0:
        raise ValueError("Invalid positive configuration")
    if args.session_updates<0 or args.session_hours<0:raise ValueError("Negative session limit")
    if args.resume and args.continue_from:
        raise ValueError("--resume and --continue-from are mutually exclusive")
    if args.lr<=0 or args.batch_size<=0 or args.max_qp_delta<=0:
        raise ValueError("Invalid positive PPO lr/batch_size/max_qp_delta")
    if args.target_kl<0:
        raise ValueError("Negative target_kl")
    os.environ["RLRC_YOLO_REPO"]=str(Path(args.detector_repo).resolve())
    os.environ["RLRC_YOLO_WEIGHTS"]=str(Path(args.detector_weights).resolve())
    os.environ["RLRC_FFMPEG"]=args.ffmpeg
    source=source_binding();runtime=runtime_binding();binary=ROOT/"src/librlxd.so"
    gate=json.loads(Path(args.preflight).read_text())
    if gate.get("status")!="PASS_NATIVE_AND_DETECTOR" or gate["source"]!=source or gate["binary_sha256"]!=sha(binary) or gate["runtime"]!=runtime:
        raise ValueError("Native/detector preflight is missing or incompatible")
    if gate["detector_weights_sha256"]!=sha(args.detector_weights):raise ValueError("Detector identity differs")
    if gate["pixel_tools"]!=pixel_binding():raise ValueError("FFmpeg differs from preflight")
    dataset=data_binding(args.data)
    if dataset["missing"]["val"] and not args.allow_incomplete_val:
        raise ValueError("Missing paper Validation IDs: "+repr(dataset["missing"]["val"])+"; explicitly declare --allow-incomplete-val")
    if not dataset["videos"]["val"]:raise ValueError("No validation data")
    target_kl=float(args.target_kl) if args.target_kl>0 else None
    settings={k:v for k,v in vars(args).items() if k in (
        "timesteps","n_envs","seed","act_h","act_w","max_qp_delta",
        "allow_incomplete_val","val_every","lr","batch_size")}
    settings["target_kl"]=target_kl
    binding={"schema":SCHEMA,"source":source,"runtime":runtime,"binary_sha256":sha(binary),
        "pixel_tools":pixel_binding(),
        "state_transform":"mb-log1p-zscore(energy,intra_cost,propagate_cost,inv_qscale);global-ordinal-log1p-div8;bits-log1p-relative-clip-budget;SATD-log1p-per-MB-div8/1",
        "action_mapping":f"sb3-gaussian-env-tanh;grid-{args.act_h}x{args.act_w};scale-{args.max_qp_delta};bilinear-upsample-to-20x30",
        "detector_weights_sha256":sha(args.detector_weights),"dataset":dataset,"settings":settings,
        "reward":"-|log(cumulative_average_kbps/target)|+20*(TP/total_raw_positives)",
        "reward_normalization":"VecNormalize(norm_obs=False,norm_reward=True,clip_reward=10.0,gamma=0.99)",
        "architecture":"Figure7-CNN-16-32-16(3x3,4x4,3x3)-LN-spatialFC128-concat-global-LN-FC64-Tanh-SB3-default-pi64x64-vf64x64-aux128",
        "x264_commit":X264,
        "horizon_rounding":"SB3 complete rollouts may exceed requested horizon by < n_envs*2048",
        "resume":"post-update model/optimizer/vecnorm, fresh encoder episodes; not bit-exact uninterrupted trajectory"}
    parent_path=None;parent_binding=None;parent_ident=None
    if args.resume:
        previous_path=out/"RUN_BINDING.json"
        if not previous_path.is_file():
            raise ValueError("Resume requires exact source/runtime/config/data and complete original run directory")
        previous=json.loads(previous_path.read_text())
        if "continued_from" in previous:
            binding["continued_from"]=previous["continued_from"]
        if previous!=binding or checkpoint_binding(args.resume)!=binding:
            raise ValueError("Resume requires exact source/runtime/config/data and complete original run directory")
    elif args.continue_from:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Continue-from output directory must be empty")
        parent_path=Path(args.continue_from).resolve()
        parent_binding,parent_ident,parent_data=validate_continue_parent(parent_path,binding)
        parent_sel=parent_data.get("paper_selection") or {}
        binding["continued_from"]={
            "parent_checkpoint":parent_path.name,
            "parent_checkpoint_sha256":sha(parent_path),
            "parent_schema":parent_binding["schema"],
            "parent_timesteps":int(parent_ident["timesteps"]),
            "parent_updates":int(parent_ident["updates"]),
            "parent_train_py_sha256":parent_binding["source"].get("src/train.py"),
            "parent_best_score":parent_sel.get("best_score"),
        }
    elif out.exists() and any(out.iterdir()):raise ValueError("New run output must be empty")
    out.mkdir(parents=True,exist_ok=True);atomic(out/"RUN_BINDING.json",binding)
    raw_cache_key=hashlib.sha256(json.dumps({"weights":binding["detector_weights_sha256"],
        "pixel_tools":binding["pixel_tools"]},sort_keys=True).encode()).hexdigest()[:16]
    if args.continue_from:
        seed_caches_from_parent(parent_path.parent,parent_binding,out,binding,raw_cache_key)
    elif args.seed_cache_from and not args.resume:
        cache_src=Path(args.seed_cache_from).resolve()
        src_bind_path=cache_src/"RUN_BINDING.json"
        src_bind=json.loads(src_bind_path.read_text()) if src_bind_path.is_file() else None
        seed_caches_from_parent(cache_src,src_bind,out,binding,raw_cache_key)
    raw_cache_dir=str(out/"raw_det_cache"/raw_cache_key)
    envs=[make_env(args,i,raw_cache_dir=raw_cache_dir) for i in range(args.n_envs)]
    base=SubprocVecEnv(envs,start_method="spawn") if args.n_envs>1 else DummyVecEnv(envs)
    monitored=VecMonitor(base)
    normalized=VecNormalize(monitored,norm_obs=False,norm_reward=True,clip_reward=10.0,gamma=0.99)
    venv=BlockRewardVecWrapper(normalized,(20,30))
    try:
        if args.resume:
            model=load_model(args.resume,env=venv,device=args.device)
            _restore_vecnorm(venv,getattr(model,"paper_vecnorm",None))
            if model.num_timesteps>=args.timesteps:raise ValueError("Fixed global horizon already reached")
        else:
            # Figure 7 + Appendix 7.1.2 + 7.7: 3-layer CNN (3x3/4x4/3x3) +
            # SB3 default MultiInputPolicy (pi=[64,64], vf=[64,64], smooth env
            # tanh) + auxiliary per-MB task-reward head.
            model=AuxPPO("MultiInputPolicy",venv,device=args.device,seed=args.seed,verbose=1,
                learning_rate=args.lr,batch_size=args.batch_size,target_kl=target_kl,
                policy_kwargs={"features_extractor_class":StatsCNNExtractor,
                    "features_extractor_kwargs":{"latent_dim":64},
                    "net_arch":{"pi":[64,64],"vf":[64,64]}},
                aux_loss_coef=.1,mb_shape=(20,30))
            model.paper_iterations=0;model.paper_binding=binding
            if args.continue_from:
                seed_sel=continue_from_parent(model,venv,parent_path,parent_ident,args.device)
                if model.num_timesteps>=args.timesteps:raise ValueError("Fixed global horizon already reached")
                if seed_sel["best_score"] is not None:
                    save_model(model,out/"best_validation.zip")
                atomic(out/"SELECTION.json",seed_sel)
        state_path=out/"SELECTION.json"
        selection=json.loads(state_path.read_text()) if state_path.is_file() else {"best_score":None,"last_validation":0}
        # Selection state is inside latest checkpoint too: stale external state
        # after a crash must not change future model selection.
        selection=getattr(model,"paper_selection",selection)
        if (out/"best_validation.zip").is_file():
            best=out/"best_validation.zip"
            if checkpoint_binding(best)!=binding:raise ValueError("Existing best has a different binding")
            identity=json.loads(best.with_suffix(".identity.json").read_text())
            if identity["model_sha256"]!=sha(best):raise ValueError("Existing best checkpoint is corrupt")
            with zipfile.ZipFile(best) as z: best_state=json.loads(z.read("data"))["paper_selection"]
            if selection["best_score"] is None or best_state["best_score"]<selection["best_score"]:
                selection["best_score"]=best_state["best_score"]
        if args.session_updates:model.session_stop_iteration=model.paper_iterations+args.session_updates
        if args.session_hours:model.session_deadline=time.monotonic()+args.session_hours*3600
        def after_update(m):
            if m.num_timesteps-selection["last_validation"]>=args.val_every:
                score,eligible=validation(m,args,out);selection["last_validation"]=m.num_timesteps
                if eligible and (selection["best_score"] is None or score<selection["best_score"]):
                    selection["best_score"]=float(score);m.paper_selection=dict(selection)
                    save_model(m,out/"best_validation.zip")
                atomic(state_path,selection)
            m.paper_selection=dict(selection)
            save_model(m,out/"latest.zip")
            if m.paper_iterations%args.checkpoint_every_updates==0:
                save_model(m,out/f"update_{m.paper_iterations:06}.zip")
            atomic(out/"PROGRESS.json",{"updates":m.paper_iterations,"timesteps":m.num_timesteps,
                "global_horizon":args.timesteps,"latest_sha256":sha(out/"latest.zip")})
            m.logger.dump(m.num_timesteps)
        from stable_baselines3.common.logger import configure
        metrics=out/"metrics"/f"session_{time.time_ns()}"
        model.set_logger(configure(str(metrics),["stdout","csv","json"]))
        model.on_update=after_update
        resuming_or_continuing=bool(args.resume or args.continue_from)
        remaining=args.timesteps-(model.num_timesteps if resuming_or_continuing else 0)
        model.learn(total_timesteps=remaining,reset_num_timesteps=not resuming_or_continuing,callback=RolloutDiagnostics())
        print("SESSION_COMPLETE",model.num_timesteps,"GLOBAL_HORIZON",args.timesteps,flush=True)
    finally:venv.close()

if __name__=="__main__":main()

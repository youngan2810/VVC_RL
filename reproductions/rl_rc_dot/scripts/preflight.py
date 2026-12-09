"""Bounded codec/detector gate; tests include tiny synthetic optimizer fixtures.
No video-policy training or checkpoint update is performed.
"""
import argparse
import hashlib
import os
os.environ["MPLBACKEND"]="Agg"
os.environ["YOLOv5_AUTOINSTALL"]="false"
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from protocol import atomic, sha, source_binding, runtime_binding, pixel_binding
from env import RLRCEncoderEnv
from tasks import CarDetector
from yuv import i420_to_rgb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector-repo", required=True)
    ap.add_argument("--detector-weights", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    os.environ["RLRC_FFMPEG"]=args.ffmpeg
    # An old PASS cannot survive a failed rerun.
    atomic(args.output, {"status": "RUNNING"})
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT/"tests"), "-v"], check=True)
    os.environ["RLRC_YOLO_REPO"] = str(Path(args.detector_repo).resolve())
    os.environ["RLRC_YOLO_WEIGHTS"] = str(Path(args.detector_weights).resolve())
    detector = CarDetector(device=args.device)
    w,h,n = 480,320,32
    rng = np.random.default_rng(73)
    base = rng.integers(16,236,(h,w),dtype=np.uint8)
    frames = [np.concatenate([np.roll(base,i,axis=1).ravel(),np.full(w*h//2,128,np.uint8)]) for i in range(n)]
    cases = []
    for native in (True, False):
        env = RLRCEncoderEnv(frames,w,h,target_bitrate_kbps=120,task="car",
            lambda_task=20,detector=detector,act_res=(5,7),max_qp_delta=10.0,bypass_hook=native)
        env.keep_recons = True
        obs,_ = env.reset(); packets=[]; done=False; pictures=[]; total_reward=0.
        try:
            while not done:
                a = np.zeros(35,np.float32) if native else np.full(35,(-1.0 if env.t%2 else 1.0),np.float32)
                obs,r,done,_,info=env.step(a)
                packets.append(info["stream_bytes"]);pictures.append(info["picture"]);total_reward+=r
            stream=b"".join(packets)
            assert pictures==list(range(n)) and len(stream)*8==env.total_bits
            assert np.isclose(total_reward,env.episode_reward)
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/"stream.h264";path.write_bytes(stream)
                raw=subprocess.check_output([args.ffmpeg,"-v","error","-i",str(path),"-f","rawvideo","-pix_fmt","yuv420p","-"])
                size=w*h*3//2;assert len(raw)==n*size
                for i in range(n):
                    assert raw[i*size:(i+1)*size]==env.recon_history[i][1].tobytes(), "Independent decode differs"
            cases.append({"native":native,"pictures":n,"bits":env.total_bits,
                "bitstream_sha256":hashlib.sha256(stream).hexdigest(),"independent_decode":True})
        finally: env.close()
    atomic(args.output,{"status":"PASS_NATIVE_AND_DETECTOR","source":source_binding(),
        "runtime":runtime_binding(),"binary_sha256":sha(ROOT/"src/librlxd.so"),
        "pixel_tools":pixel_binding(),
        "detector_weights_sha256":sha(args.detector_weights),"device":args.device,
        "cases":cases,"video_training_performed":False,"synthetic_optimizer_fixture":True,"proves_learning":False})

if __name__ == "__main__": main()

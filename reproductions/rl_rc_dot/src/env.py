"""Gymnasium environment for RL-RC-DoT (Schema /5 — V3 proven core + Sec. 5.1 TP/total-positives reward).

MDP formulation (one time-step = one frame):
  * state : dict with
      - "mb"      : (4, mb_h, mb_w) per-MB lookahead statistics
                    (energy, intra_cost, propagate_cost, inv_qscale),
                    log1p + per-frame z-scored (proven in V3 vs V4 ablation to
                    keep all 4 channels balanced regardless of C-level scale).
      - "global"  : (16,) global encoder statistics (QP, bit-rate error, frame
                    type, MB-type percentages, PSNR, SSIM, bit split, ...)
  * action: (act_h, act_w) continuous map in Box(-10, 10) (default 5x7),
            smoothly tanh-squashed to (-1, 1), scaled by max_qp_delta (default
            10.0), and bilinearly upsampled to (20, 30).
  * reward: r = r_bitrate + lambda * r_task [+ optional action regularisers]
      Modes:
        - paper  : r_task = TP / #raw_boxes (= Recall, matching paper Sec. 5.1
                   "true positives divided by total positives" and Table 1
                   baseline parity: 0.25/0.47 vs paper 0.22/0.45 at 50 kbps,
                   0.66/0.73 vs paper 0.66/0.81 at 200 kbps).
        - robust : r_task = (1-alpha)*precision + alpha*recall + action regularisers
"""
import gymnasium as gym
import numpy as np
import os
import queue
import threading
import hashlib
from collections import OrderedDict
from pathlib import Path
from gymnasium import spaces

from x264_rl import X264RLEncoder
from yuv import i420_to_rgb
from tasks import (CarDetector, precision_recall, detection_reward_per_block,
                   psnr_y, saliency_weighted_psnr, saliency_per_block)

# x264 frame-type constants (common/x264.h)
X264_TYPE_I = 0x0002
X264_TYPE_IDR = 0x0001
X264_TYPE_P = 0x0003
X264_TYPE_KEYFRAME = 0x0006
X264_TYPE_B = 0x0005

N_MB_FEATURES = 4          # energy, inter/lowres cost, propagate cost, inv qscale
N_GLOBAL = 16              # see _global_vec()


def squash_action(raw_action):
    """Smoothly map unbounded policy output -> (-1, 1) with tanh (zero hard-clip bias)."""
    a = np.asarray(raw_action, dtype=np.float32)
    return np.tanh(a).astype(np.float32)


class RLRCEncoderEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self,
                 frames,                 # list of I420 uint8 arrays (the video)
                 width, height,
                 target_bitrate_kbps=100,
                 task="car",             # "car" or "roi"
                 lambda_task=1.0,
                 act_res=(5, 7),         # proven coarse action resolution (h, w)
                 fps=30,
                 preset="medium",
                 detector=None,          # shared CarDetector (optional)
                 saliency_maps=None,     # list of (H,W) saliency for "roi"
                 max_qp_delta=10.0,
                 device="cuda",
                 frames_provider=None,   # callable -> fresh list of frames
                 bitrate_range=None,     # (lo, hi) kbps; sample per episode
                 use_baseline=False,    # deprecated (reward is now absolute)
                 bypass_hook=False,     # True => vanilla x264 (native AQ/MB-tree)
                 reward_mode="paper",   # "paper" | "robust"
                 recall_weight=0.5,     # robust: mix precision/recall
                 action_l2_coef=0.0,    # robust: penalise |delta-QP|
                 action_smooth_coef=0.0,# robust: penalise spatial QP roughness
                 normalize_progress=True,
                 compute_reward=True,
                 raw_cache_max_frames=100000,
                 raw_cache_max_bytes=32*1024*1024,
                 raw_cache_dir=""):
        super().__init__()
        assert frames is not None or frames_provider is not None
        assert reward_mode in ("paper", "robust")
        self.use_baseline = use_baseline
        self.bypass_hook = bypass_hook
        self.frames = frames if frames is not None else frames_provider()
        self.frames_provider = frames_provider
        self.bitrate_range = bitrate_range
        self.width, self.height = width, height
        self.target_bitrate = target_bitrate_kbps
        self.task = task
        self.lambda_task = lambda_task
        self.act_h, self.act_w = act_res
        self.fps = fps
        self.preset = preset
        self.max_qp_delta = float(max_qp_delta)
        self.device = device
        self._detector = detector
        self.saliency_maps = saliency_maps
        self.reward_mode = reward_mode
        self.recall_weight = float(recall_weight)
        self.action_l2_coef = float(action_l2_coef)
        self.action_smooth_coef = float(action_smooth_coef)
        self.normalize_progress = bool(normalize_progress)
        self.compute_reward = bool(compute_reward)
        if raw_cache_max_frames < 0 or raw_cache_max_bytes < 0:
            raise ValueError("Negative raw detector cache limit")
        self.raw_cache_max_frames = int(raw_cache_max_frames)
        self.raw_cache_max_bytes = int(raw_cache_max_bytes)
        # Process-local, bound to this detector instance and pixel protocol.
        # Survives episode resets; reconstructions are NEVER cached as raw labels.
        self._raw_cache = OrderedDict()
        self._raw_cache_bytes = 0
        self.raw_cache_dir = str(raw_cache_dir) if raw_cache_dir else ""
        self._ep_frame_keys = None
        self._ep_stream_key = None

        self.mb_w = (width + 15) // 16
        self.mb_h = (height + 15) // 16

        self.observation_space = spaces.Dict({
            "mb": spaces.Box(-np.inf, np.inf,
                             shape=(N_MB_FEATURES, self.mb_h, self.mb_w),
                             dtype=np.float32),
            "global": spaces.Box(-np.inf, np.inf, shape=(N_GLOBAL,),
                                 dtype=np.float32),
        })
        # Wide finite Box required by SB3; smooth tanh in _upsample_action
        # avoids hard-clip gradient bias during PPO sampling.
        self.action_space = spaces.Box(-10.0, 10.0,
                                       shape=(self.act_h * self.act_w,),
                                       dtype=np.float32)
        self.keep_recons = False
        self._worker = None
        self._cancel = threading.Event()
        self._reset_state()

    # ------------------------------------------------------------------ utils
    def _get_detector(self):
        if self._detector is None:
            self._detector = CarDetector(device=self.device)
        return self._detector

    def _reset_state(self):
        self.enc = None
        self.t = 0                     # next input frame index
        self.coded = 0                 # number of coded (output) frames
        self.raw_by_idx = {}
        self.pending = {}              # coded_idx -> stats/recon
        self.total_bits = 0
        self.last_mb = np.zeros((N_MB_FEATURES, self.mb_h, self.mb_w),
                                dtype=np.float32)
        self.last_global = np.zeros(N_GLOBAL, dtype=np.float32)
        self.last_block_reward = np.zeros((self.mb_h, self.mb_w), dtype=np.float32)
        self.episode_reward = 0.0
        self.bitrate_err = 0.0
        self.qp_sum = 0.0
        self.recon_history = {}
        self._last_action_flat = None  # squashed [-1,1] action for regularisers
        self._ep_len = max(len(self.frames), 1)

    def _global_vec(self, st):
        """Build the 16-dim global-statistics vector (paper Table 4)."""
        ft = st["next_frame_type"]
        is_i = 1.0 if ft in (X264_TYPE_I, X264_TYPE_IDR, X264_TYPE_KEYFRAME) else 0.0
        # Actual analysed picture ordinal and fractional progress are distinct.
        # log1p preserves magnitude without an arbitrary dataset-fitted scale.
        # These transforms are declared reproduction choices, not author settings.
        if self.normalize_progress:
            prog = st["i_frame_count"] / float(self._ep_len)
            frame_no = np.log1p(st["i_frame_count"]) / 8.0  # scaled absolute ordinal in [0, ~1], distinct from progress
        else:
            prog = self.t / max(len(self.frames), 1)
            frame_no = self.t / 1000.0
        avg_qp = self.qp_sum / max(self.coded, 1)
        g = np.array([
            st["next_qp"] / 51.0,                       # next frame QP
            frame_no,                                   # log1p(picture ordinal) / 8
            np.log1p(self.total_bits / max(self.target_bitrate*1000*self._ep_len/self.fps,1.0)), # clip-budget ratio
            st["qp_current"] / 51.0,                    # current frame QP
            avg_qp / 51.0,                              # average QP (running)
            st["pct_i"],                                # % I MB
            st["pct_p"],                                # % P MB
            st["pct_skip"],                             # % skip MB
            st["psnr"] / 60.0,                          # PSNR
            st["ssim"],                                 # SSIM
            st["pct_bits_mv"],                          # % bits MV
            st["pct_bits_coef"],                        # % bits coef
            prog,                                       # progress
            np.tanh(st["bitrate_error"]),               # bit-rate error
            is_i,                                       # next frame is I
            np.log1p(max(st["next_complexity"],0.0) / (self.mb_w*self.mb_h)) / 8.0,
        ], dtype=np.float32)
        return g

    def _mb_maps(self, st):
        """(4, mb_h, mb_w) per-MB features, log1p + per-frame z-scored (balanced scale)."""
        e = st["energy"]
        ic = st["intra_cost"]
        p = st["propagate_cost"]
        q = st["inv_qscale"]
        def norm(x):
            x = np.log1p(np.maximum(x, 0))
            return (x - x.mean()) / (x.std() + 1e-6)
        mb = np.stack([
            norm(e), norm(ic), norm(p), (q - q.mean()) / (q.std() + 1e-6),
        ], axis=0).astype(np.float32)
        return mb

    def _upsample_action(self, action):
        """Tanh-squash + bilinear upsample flat action -> (mb_h, mb_w) delta-QP."""
        a = squash_action(action).reshape(self.act_h, self.act_w)
        self._last_action_flat = a.ravel().copy()
        a = a * self.max_qp_delta
        ys = (np.arange(self.mb_h) + 0.5) * self.act_h / self.mb_h - 0.5
        xs = (np.arange(self.mb_w) + 0.5) * self.act_w / self.mb_w - 0.5
        y0 = np.clip(np.floor(ys).astype(int), 0, self.act_h - 1)
        y1 = np.clip(y0 + 1, 0, self.act_h - 1)
        x0 = np.clip(np.floor(xs).astype(int), 0, self.act_w - 1)
        x1 = np.clip(x0 + 1, 0, self.act_w - 1)
        wy = (ys - y0).clip(0, 1)[:, None]
        wx = (xs - x0).clip(0, 1)[None, :]
        Ia, Ib = a[y0], a[y1]
        top = Ia[:, x0] * (1 - wx) + Ia[:, x1] * wx
        bot = Ib[:, x0] * (1 - wx) + Ib[:, x1] * wx
        up = top * (1 - wy) + bot * wy
        return up.astype(np.float32)

    def _action_regulariser(self):
        """Optional robust-mode penalties on the squashed action map."""
        if self._last_action_flat is None:
            return 0.0
        a = self._last_action_flat.reshape(self.act_h, self.act_w)
        pen = 0.0
        if self.action_l2_coef > 0:
            pen += self.action_l2_coef * float(np.mean(a * a))
        if self.action_smooth_coef > 0 and self.act_h > 1 and self.act_w > 1:
            dh = np.diff(a, axis=0)
            dw = np.diff(a, axis=1)
            pen += self.action_smooth_coef * float(
                np.mean(dh * dh) + np.mean(dw * dw))
        return -pen

    # ------------------------------------------------------------------ gym
    def _observe_decision(self, st):
        self.last_mb = self._mb_maps(st)
        self.last_global = self._global_vec(st)
        return {"mb": self.last_mb.copy(), "global": self.last_global.copy()}

    def _decision(self, st):
        if self._cancel.is_set(): return False
        self._events.put(("decision", st))
        action = self._actions.get()
        if action is None or self._cancel.is_set(): return False
        self.enc.set_delta_qp(action)
        return True

    def _pump(self):
        try:
            for raw in self.frames:
                if self._cancel.is_set(): return
                out, st, recon = self.enc.encode(raw)
                if st is not None: self._events.put(("encoded", (out, st, recon)))
            for out, st, recon in self.enc.iter_flush():
                if self._cancel.is_set(): return
                self._events.put(("encoded", (out, st, recon)))
            self._events.put(("terminal", None))
        except BaseException as exc:
            self._events.put(("error", exc))

    def _event(self):
        try: kind, payload = self._events.get(timeout=120)
        except queue.Empty as exc:
            self.close()
            raise RuntimeError("Native decision pump timed out") from exc
        if kind == "error":
            self.close()
            raise RuntimeError("Native decision pump failed") from payload
        return kind, payload

    def _cache_put_raw(self, key, boxes):
        if self.raw_cache_max_frames <= 0 or boxes.nbytes > self.raw_cache_max_bytes:
            return
        if key in self._raw_cache:
            self._raw_cache.move_to_end(key)
            return
        b = np.asarray(boxes, np.float32).copy()
        b.setflags(write=False)
        self._raw_cache[key] = b
        self._raw_cache_bytes += b.nbytes
        while (len(self._raw_cache) > self.raw_cache_max_frames or
               self._raw_cache_bytes > self.raw_cache_max_bytes):
            _, old = self._raw_cache.popitem(last=False)
            self._raw_cache_bytes -= old.nbytes

    def _load_shared_raw_cache(self):
        self._ep_frame_keys = None
        self._ep_stream_key = None
        if not self.raw_cache_dir or self.task != "car" or not self.compute_reward:
            return
        keys = [hashlib.sha256(np.ascontiguousarray(f).tobytes()).digest() for f in self.frames]
        stream_key = hashlib.sha256(b"".join(keys)).hexdigest()[:24]
        self._ep_frame_keys = keys
        self._ep_stream_key = stream_key
        cache_path = Path(self.raw_cache_dir) / f"{stream_key}.npz"
        if not cache_path.is_file():
            return
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                stored_keys = data["keys"]
                counts = data["counts"]
                boxes = data["boxes"]
            if len(stored_keys) != len(keys):
                return
            offset = 0
            for idx, (k, cnt) in enumerate(zip(keys, counts)):
                if bytes(stored_keys[idx]) != k:
                    return
                n = int(cnt)
                arr = boxes[offset:offset + n] if n > 0 else np.empty((0, 6), np.float32)
                self._cache_put_raw(k, arr)
                offset += n
        except Exception:
            return

    def _save_shared_raw_cache(self):
        if not self.raw_cache_dir or not self._ep_stream_key or not self._ep_frame_keys:
            return
        cache_dir = Path(self.raw_cache_dir)
        cache_path = cache_dir / f"{self._ep_stream_key}.npz"
        if cache_path.is_file():
            return
        arrays = []
        counts = []
        for k in self._ep_frame_keys:
            b = self._raw_cache.get(k)
            if b is None:
                return
            arrays.append(b)
            counts.append(len(b))
        cache_dir.mkdir(parents=True, exist_ok=True)
        packed = np.concatenate(arrays, axis=0) if any(counts) else np.empty((0, 6), np.float32)
        key_arr = np.frombuffer(b"".join(self._ep_frame_keys), dtype=np.uint8).reshape(len(self._ep_frame_keys), 32)
        tmp = cache_dir / f"{self._ep_stream_key}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        try:
            np.savez(tmp, keys=key_arr, counts=np.asarray(counts, np.int32), boxes=packed.astype(np.float32))
            os.replace(tmp, cache_path)
        except OSError:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        if self.frames_provider is not None: self.frames = self.frames_provider()
        if not self.frames: raise ValueError("Empty video")
        self._reset_state()
        self._load_shared_raw_cache()
        if self.bitrate_range is not None:
            lo, hi = self.bitrate_range
            self.target_bitrate = int(self.np_random.integers(lo, hi + 1))
        self.enc = X264RLEncoder(self.width, self.height, self.fps, 1,
                                 self.target_bitrate, self.preset,
                                 hook=not self.bypass_hook)
        self._events = queue.Queue(); self._actions = queue.Queue()
        self._cancel.clear()
        self.enc.set_decision_callback(self._decision)
        self._worker = threading.Thread(target=self._pump, daemon=True)
        self._worker.start()
        kind, st = self._event()
        if kind != "decision" or st["i_frame_count"] != 0:
            self.close(); raise RuntimeError("Expected first native picture decision")
        return self._observe_decision(st), {"target_bitrate": self.target_bitrate,
            "ep_frames": self._ep_len, "reward_mode": self.reward_mode}

    def step(self, action):
        if self.t >= len(self.frames): raise RuntimeError("Episode finished; reset required")
        self._actions.put(self._upsample_action(action))
        self.t += 1
        kind, output = self._event()
        if kind != "encoded":
            self.close(); raise RuntimeError("A decision must produce exactly one coded picture")
        out, st, recon = output
        idx = st["i_frame_count"]
        if idx != self.coded or recon is None:
            self.close(); raise RuntimeError("Missing/reordered reconstruction")
        self.total_bits += st["frame_size"]
        self.qp_sum += st["qp_current"]; self.coded += 1
        self.bitrate_err = np.log((self.total_bits / 1000) / (self.coded / self.fps) / self.target_bitrate)
        if self.compute_reward:
            reward, block_reward, extra = self._compute_reward(self.frames[idx], recon, st)
        else:
            # Evaluation computes metrics once from recon_history; no discarded YOLO work.
            reward, block_reward, extra = 0.0, np.zeros_like(self.last_block_reward), {}
        if self.compute_reward and self.reward_mode == "robust": reward += self._action_regulariser()
        self.last_block_reward = block_reward
        self.episode_reward += reward
        if self.keep_recons: self.recon_history[idx] = (st, recon)
        kind, pending = self._event()
        terminated = kind == "terminal"
        if terminated:
            if self.coded != len(self.frames): raise RuntimeError("Incomplete terminal accounting")
            self._save_shared_raw_cache()
            obs = {"mb": np.zeros_like(self.last_mb), "global": np.zeros_like(self.last_global)}
        elif kind == "decision" and pending["i_frame_count"] == self.coded:
            obs = self._observe_decision(pending)
        else:
            self.close(); raise RuntimeError("Invalid next-picture decision")
        return obs, float(reward), terminated, False, {
            "coded": self.coded, "picture": idx, "bits": st["frame_size"],
            "bitrate_error": self.bitrate_err, "block_reward": block_reward.copy(),
            "task": self.task, "flush_reward": 0.0, "reward_mode": self.reward_mode,
            "stream_bytes": out, "action_abs_mean": float(np.abs(self._last_action_flat).mean()),
            "action_sat_frac": float((np.abs(self._last_action_flat) > .99).mean()), **extra}

    def _compute_reward(self, raw_yuv, recon_yuv, st):
        """r = r_bitrate + lambda * r_task (+ optional action regularisers)."""
        info = {}
        if self.coded > 0 and self.target_bitrate > 0:
            avg_kbps = (self.total_bits / 1000.0) / (self.coded / self.fps)
            r_bitrate = -abs(np.log(avg_kbps / self.target_bitrate))
            info["avg_kbps"] = float(avg_kbps)
        else:
            r_bitrate = 0.0

        if self.task == "car":
            det = self._get_detector()
            rgb_rec = i420_to_rgb(recon_yuv, self.width, self.height)
            if self._ep_frame_keys is not None and st["i_frame_count"] < len(self._ep_frame_keys):
                key = self._ep_frame_keys[st["i_frame_count"]]
            else:
                key = hashlib.sha256(np.ascontiguousarray(raw_yuv).tobytes()).digest()
            b_raw = self._raw_cache.get(key)
            info["raw_cache_hit"] = float(b_raw is not None)
            if b_raw is None:
                b_raw = np.asarray(det.detect(i420_to_rgb(raw_yuv,self.width,self.height)),np.float32).copy()
                self._cache_put_raw(key, b_raw)
            else:
                self._raw_cache.move_to_end(key)
            b_rec = det.detect(rgb_rec)
            precision, recall = precision_recall(b_raw, b_rec, 0.5)
            info["precision"] = float(precision)
            info["recall"] = float(recall)
            if self.reward_mode == "robust":
                a = self.recall_weight
                r_task = (1.0 - a) * precision + a * recall
            else:
                # Paper Sec. 5.1: "true positives divided by total positives"
                # (= TP / #raw_boxes = recall; matches Table 1 baseline parity
                # and prevents precision reward-hacking by blurring hard cars).
                r_task = recall
            block = detection_reward_per_block(
                b_raw, b_rec, self.mb_w, self.mb_h, self.width, self.height)
        else:  # roi
            sal = None
            if self.saliency_maps is not None and st["i_frame_count"] < len(self.saliency_maps):
                sal = self.saliency_maps[st["i_frame_count"]]
            if sal is None:
                yy, xx = np.mgrid[0:self.height, 0:self.width]
                sal = np.exp(-(((xx - self.width/2)/(self.width/3))**2 +
                               ((yy - self.height/2)/(self.height/3))**2))
            r_task = saliency_weighted_psnr(raw_yuv, recon_yuv, sal,
                                            self.width, self.height) / 60.0
            block = saliency_per_block(sal, self.mb_w, self.mb_h)

        reward = r_bitrate + self.lambda_task * r_task
        info["r_bitrate"] = float(r_bitrate)
        info["r_task"] = float(r_task)
        return float(reward), block.astype(np.float32), info

    def close(self):
        worker = getattr(self, "_worker", None)
        if worker is not None:
            self._cancel.set()
            self._actions.put(None)
            worker.join(timeout=30)
            if worker.is_alive(): raise RuntimeError("Encoder worker did not stop; refusing unsafe close")
            self._worker = None
        if getattr(self, "enc", None) is not None:
            self.enc.close(); self.enc = None

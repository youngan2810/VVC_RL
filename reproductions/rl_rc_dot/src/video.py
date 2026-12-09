"""Video loading utilities: decode any video to a list of I420 frames."""
import glob
import hashlib
import json
import os
import subprocess
from pathlib import Path
import numpy as np

COLOR_PROTOCOL = "ffmpeg-source-metadata-to-bt601-limited-I420/1"


def pixel_filter(width, height, fps):
    # Auto input matrix/range uses decoder metadata (including BT.709 HD).
    # Unspecified input metadata retains FFmpeg's fallback; not author-confirmed.
    return (f"scale={width}:{height}:in_color_matrix=auto:out_color_matrix=bt601:"
            f"in_range=auto:out_range=tv,fps={fps}")


def load_video_i420(path, width=480, height=320, max_frames=None, fps=30, yuv_cache_dir=""):
    """Decode `path` with ffmpeg, scale to (width, height), return list of
    flat I420 uint8 arrays. When `yuv_cache_dir` is provided, caches the exact
    decoded I420 bytes on disk keyed by file identity and colour protocol."""
    fsz = width * height * 3 // 2
    raw = None
    cache_path = None
    if yuv_cache_dir and max_frames is None:
        from protocol import sha
        key = hashlib.sha256(
            f"{sha(path)}|{COLOR_PROTOCOL}|{width}x{height}@{fps}".encode()
        ).hexdigest()[:24]
        cache_dir = Path(yuv_cache_dir)
        cache_path = cache_dir / f"{key}.yuv"
        if cache_path.is_file():
            raw = cache_path.read_bytes()
    if raw is None:
        cmd = [
            os.environ.get("RLRC_FFMPEG","ffmpeg"), "-v", "error", "-i", path,
            "-vf", pixel_filter(width, height, fps),
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.yuv")
            try:
                tmp.write_bytes(raw)
                os.replace(tmp, cache_path)
            except OSError:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
    n = len(raw) // fsz
    if max_frames:
        n = min(n, max_frames)
    frames = [np.frombuffer(raw[i * fsz:(i + 1) * fsz], dtype=np.uint8)
              for i in range(n)]
    return frames


def load_window_i420(path, start_sec, n_frames, width=480, height=320, fps=30):
    """Decode a window of `n_frames` starting at `start_sec` (fast keyframe
    seek before -i; exact frame alignment is not required for training)."""
    cmd = [
        os.environ.get("RLRC_FFMPEG","ffmpeg"), "-v", "error", "-ss", f"{start_sec:.3f}", "-i", path,
        "-vf", pixel_filter(width, height, fps),
        "-frames:v", str(n_frames),
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fsz = width * height * 3 // 2
    n = len(raw) // fsz
    return [np.frombuffer(raw[i * fsz:(i + 1) * fsz], dtype=np.uint8)
            for i in range(n)]


def probe_duration(path):
    """Container duration in seconds (float)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


class StreamWindowSampler:
    """Samples episodes from a directory of videos.

    Modes:
      - window (smoke): random (stream, start) of fixed ``n_frames``
      - full (default for formal training): whole stream each episode, so
        progress/frame_no/bitrate-average match full-stream evaluation

    Picklable (safe for SubprocVecEnv spawn). Each env instance should be
    constructed with a distinct `seed`.
    """

    def __init__(self, data_dir, split="train", n_frames=240,
                 width=480, height=320, fps=30, seed=0, streams_json=None,
                 mode="full", max_frames=0, yuv_cache_dir=""):
        self.data_dir = os.path.join(data_dir, split)
        self.n_frames = n_frames
        self.width, self.height, self.fps = width, height, fps
        self.seed = seed
        self.mode = mode
        self.max_frames = int(max_frames) if max_frames else 0
        self.yuv_cache_dir = str(yuv_cache_dir) if yuv_cache_dir else ""
        self._rng = np.random.default_rng(seed)
        all_files = sorted(glob.glob(f"{self.data_dir}/*.mov") +
                           glob.glob(f"{self.data_dir}/*.mp4"))
        if streams_json is None:
            streams_json = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "bdd100k_streams.json")
        keep = None
        if os.path.exists(streams_json):
            with open(streams_json) as f:
                lists = json.load(f)
            if split in lists:
                keep = set(lists[split])
        self.streams = [p for p in all_files
                        if keep is None or os.path.splitext(os.path.basename(p))[0] in keep]
        if not self.streams:
            raise RuntimeError(f"no streams found in {self.data_dir}")
        self._dur = {}

    def _duration(self, path):
        d = self._dur.get(path)
        if d is None:
            d = probe_duration(path)
            self._dur[path] = d
        return d

    def sample(self):
        """Return a fresh list of I420 frames for one episode."""
        path = self.streams[self._rng.integers(len(self.streams))]
        if self.mode == "full":
            frames = load_video_i420(
                path, self.width, self.height,
                self.max_frames or None, self.fps,
                yuv_cache_dir=self.yuv_cache_dir)
            if len(frames) < 16:
                raise RuntimeError(f"stream too short: {path}")
            return frames
        # smoke / window mode
        dur = self._duration(path)
        win = self.n_frames / self.fps
        hi = max(dur - win - 1.0, 0.0)
        start = float(self._rng.uniform(0.0, hi)) if hi > 0 else 0.0
        frames = load_window_i420(path, start, self.n_frames,
                                  self.width, self.height, self.fps)
        if len(frames) < 16:
            frames = load_window_i420(path, 0.0, self.n_frames,
                                      self.width, self.height, self.fps)
        return frames


def load_image_dir_i420(directory, width=480, height=320, max_frames=None,
                        pattern="*.png"):
    """Load a directory of images (KITTI-style) as I420 frames."""
    from yuv import rgb_to_i420
    import cv2
    files = sorted(glob.glob(f"{directory}/{pattern}"))
    if max_frames:
        files = files[:max_frames]
    frames = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        img = cv2.resize(img, (width, height))[:, :, ::-1]
        frames.append(rgb_to_i420(img))
    return frames


def load_video_frames_rgb(path, width=480, height=320, max_frames=None, fps=30):
    """Use exactly the same colour path as detector training/evaluation."""
    from yuv import i420_to_rgb
    return [i420_to_rgb(f,width,height) for f in
            load_video_i420(path,width,height,max_frames,fps)]


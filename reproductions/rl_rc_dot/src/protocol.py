"""Bindings for this independent reproduction; never claim author identity."""
import hashlib
import json
import platform
from pathlib import Path
import zipfile

SCHEMA = "rl-rc-dot-paper-aligned/3"
UPSTREAM = "04b4f5acc264a78e8abbc1dd622edcf67ae8636d"
X264 = "0480cb05fa188d37ae87e8f4fd8f1aea3711f7ee"
YOLO = "915bbf294bb74c859f0b41f1c23bc395014ea679"
YOLO_WEIGHTS = "4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3"
RATES = (50, 80, 120, 160, 200)  # Chosen knots; paper only specifies range.

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf8")
    tmp.replace(path)

def source_binding():
    root = Path(__file__).resolve().parent.parent
    files = sorted((root / "src").glob("*.py")) + [root / "src/x264_rl.c", root / "patches/x264_hook.patch"]
    return {p.relative_to(root).as_posix(): sha(p) for p in files}

def checkpoint_binding(path):
    with zipfile.ZipFile(path) as z:
        b = json.loads(z.read("data")).get("paper_binding")
    if not isinstance(b, dict) or b.get("schema") != SCHEMA:
        raise ValueError("Incompatible checkpoint: upstream/VVC checkpoints cannot resume this schema")
    if b["source"] != source_binding():
        raise ValueError("Functional source differs from checkpoint")
    return b

def data_binding(data):
    """Use explicit paper IDs; missing val ID stays explicit, never replaced."""
    root = Path(data)
    lists = json.loads((Path(__file__).resolve().parent.parent / "data/bdd100k_streams.json").read_text())
    rows = {}; missing = {}
    for split in ("train", "val"):
        rows[split] = []; missing[split] = []
        for video in lists[split]:
            files = [root / split / (video + ext) for ext in (".mov", ".mp4")]
            files = [p for p in files if p.is_file()]
            if not files: missing[split].append(video); continue
            if len(files) != 1: raise ValueError("Ambiguous video: " + video)
            rows[split].append({"video": video, "sha256": sha(files[0])})
    if missing["train"]: raise ValueError("Missing paper Train videos: " + repr(missing["train"]))
    return {"videos": rows, "missing": missing}

def runtime_binding():
    import numpy, torch, stable_baselines3, gymnasium, torchvision, scipy, cv2, PIL
    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "torch": torch.__version__, "sb3": stable_baselines3.__version__,
            "gymnasium": gymnasium.__version__, "torchvision": torchvision.__version__,
            "scipy": scipy.__version__, "opencv": cv2.__version__, "Pillow": PIL.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}

def pixel_binding():
    import os, shutil, subprocess
    from video import COLOR_PROTOCOL
    name=os.environ.get("RLRC_FFMPEG","ffmpeg")
    path=Path(shutil.which(name) or name)
    return {"ffmpeg_sha256":sha(path),"color_protocol":COLOR_PROTOCOL,
        "version":subprocess.check_output([str(path),"-version"],text=True).splitlines()[0]}

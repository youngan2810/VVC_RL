"""Build the pinned x264 + wrapper on Linux; no training or model downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from protocol import X264, atomic, sha

def run(*cmd, cwd=None):
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    if not sys.platform.startswith("linux"): raise RuntimeError("Production build requires Linux")
    source = ROOT / "third_party/x264"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "https://github.com/mirror/x264.git", source)
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    # Never discard an existing checkout's work.
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    patch = ROOT / "patches/x264_hook.patch"
    if head != X264:
        if dirty: raise ValueError("Dirty x264 checkout; refusing checkout")
        run("git", "checkout", "--detach", X264, cwd=source)
    if subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=source, capture_output=True).returncode:
        run("git", "apply", "--check", patch, cwd=source)
        run("git", "apply", patch, cwd=source)
    # Compare all tracked bytes with a clean-index application of OUR patch.
    actual_paths = subprocess.check_output(["git", "diff", "--name-only"], cwd=source, text=True).splitlines()
    if set(actual_paths) != {"encoder/encoder.c", "encoder/ratecontrol.c"}:
        raise ValueError("Unexpected x264 source edits")
    # git apply --reverse only proves the patch is present, not absence of extra edits.
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(td) / "index"))
        subprocess.run(["git", "read-tree", X264], cwd=source, env=env, check=True)
        subprocess.run(["git", "apply", "--cached", str(patch)], cwd=source, env=env, check=True)
        if subprocess.run(["git", "diff", "--exit-code"], cwd=source, env=env, capture_output=True).returncode:
            raise ValueError("x264 tracked source differs from pin + declared patch")
    run("./configure", "--enable-static", "--disable-shared", "--enable-pic",
        "--disable-cli", "--disable-asm", "--disable-opencl", "--bit-depth=8", "--chroma-format=420", cwd=source)
    run("make", "-j", args.jobs, cwd=source)
    binary = ROOT / "src/librlxd.so"
    run("gcc", "-shared", "-fPIC", "-O2", "-DHIGH_BIT_DEPTH=0", "-DBIT_DEPTH=8",
        "-I" + str(source), ROOT / "src/x264_rl.c", source / "libx264.a",
        "-lpthread", "-lm", "-o", binary)
    atomic(ROOT / "third_party/TOOLCHAIN.json", {"x264_commit": X264,
        "patch_sha256": sha(patch), "wrapper_sha256": sha(ROOT / "src/x264_rl.c"),
        "binary_sha256": sha(binary), "asm": False, "bitdepth": 8})

if __name__ == "__main__": main()

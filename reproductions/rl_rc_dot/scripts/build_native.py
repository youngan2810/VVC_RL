"""Build the pinned x264 + wrapper on Linux; no training or model downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from protocol import X264, atomic, sha

X264_REMOTE = "https://github.com/mirror/x264.git"
X264_TREE = "0b8e15dd14ad8d2fb8905df7785003b475236315"

def run(*cmd, cwd=None):
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)


def prepare_source(source, pin=X264, remote=X264_REMOTE, expected_tree=X264_TREE):
    """Fetch the exact pinned object, which a default-branch clone may omit.

    A detached/unadvertised commit can be available on the server without being
    reachable from advertised branches. Never replace the pin with remote HEAD.
    """
    source=Path(source)
    if not source.exists() or not any(source.iterdir()):
        source.mkdir(parents=True,exist_ok=True)
        run("git","init",source)
    if not (source/".git").exists():raise ValueError("Refusing non-Git x264 source directory")
    current=subprocess.run(["git","rev-parse","--verify","HEAD"],cwd=source,
                           capture_output=True,text=True)
    head=current.stdout.strip() if current.returncode==0 else None
    dirty=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=source,text=True).strip()
    if head!=pin and dirty:raise ValueError("Dirty x264 checkout; refusing checkout")
    available=subprocess.run(["git","cat-file","-e",pin+"^{commit}"],cwd=source,capture_output=True)
    if available.returncode:
        run("git","fetch","--no-tags","--depth=1",remote,pin,cwd=source)
    tree=subprocess.check_output(["git","rev-parse",pin+"^{tree}"],cwd=source,text=True).strip()
    if tree!=expected_tree:raise ValueError("Pinned x264 tree identity differs")
    if head!=pin:run("git","checkout","--detach",pin,cwd=source)
    actual=subprocess.check_output(["git","rev-parse","HEAD"],cwd=source,text=True).strip()
    if actual!=pin:raise ValueError("x264 checkout did not reach the exact pin")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--disable-asm", action="store_true",
                    help="Force --disable-asm even when nasm is available")
    args = ap.parse_args()
    if not sys.platform.startswith("linux"): raise RuntimeError("Production build requires Linux")
    source = ROOT / "third_party/x264"
    prepare_source(source)
    patch = ROOT / "patches/x264_hook.patch"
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
    use_asm = (not args.disable_asm) and bool(shutil.which("nasm"))
    cfg = ["./configure", "--enable-static", "--disable-shared", "--enable-pic",
           "--disable-cli", "--disable-opencl", "--bit-depth=8", "--chroma-format=420"]
    if not use_asm:
        cfg.append("--disable-asm")
    run(*cfg, cwd=source)
    run("make", "-j", args.jobs, cwd=source)
    binary = ROOT / "src/librlxd.so"
    run("gcc", "-shared", "-fPIC", "-O2", "-DHIGH_BIT_DEPTH=0", "-DBIT_DEPTH=8",
        "-Wl,-Bsymbolic", "-I" + str(source), ROOT / "src/x264_rl.c", source / "libx264.a",
        "-lpthread", "-lm", "-o", binary)
    atomic(ROOT / "third_party/TOOLCHAIN.json", {"x264_commit": X264,
        "patch_sha256": sha(patch), "wrapper_sha256": sha(ROOT / "src/x264_rl.c"),
        "binary_sha256": sha(binary), "asm": bool(use_asm), "bitdepth": 8})

if __name__ == "__main__": main()

"""Build/verify an immutable D5.1 runtime bundle. Does not run experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vvcrl.config import canonical, digest, fingerprint, atomic_json
from vvcrl.d51 import method_contract, APPROVED_DESIGN_SHA256


def bundle(root, destination, commit=None):
    root, destination = Path(root), Path(destination)
    commit = commit or subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if len(commit) != 40: raise ValueError('Functional commit must be immutable')
    if (root/'.git').exists():
        from verify_d5 import fingerprint_at_ref
        if fingerprint_at_ref(root, commit) != fingerprint(root):
            raise ValueError('Commit functional bytes differ; commit tested source before bundling')
    files = {}
    for directory in ('vvcrl', 'native', 'vendor', 'scripts', 'tests'):
        for path in sorted((root/directory).rglob('*')):
            rel = path.relative_to(root)
            if path.is_file() and '__pycache__' not in rel.parts and path.suffix not in ('.pyc', '.exe', '.o', '.a', '.so'):
                files[rel.as_posix()] = digest(path)
    if digest(root/'docs/D51_FINAL_DESIGN.md') != APPROVED_DESIGN_SHA256:
        raise ValueError('Approved D5.1 design differs')
    for name in ('requirements.txt', 'AGENTS.md', 'PROBLEM.md', 'EVIDENCE.md',
                 'docs/D51_FINAL_DESIGN.md', 'docs/D51_IMPLEMENTATION.md'):
        files[name] = digest(root/name)
    manifest = {'schema': 'd51-source-bundle/1', 'functional_commit': commit,
                'functional_fingerprint': fingerprint(root), 'method': method_contract(), 'files': files}
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 2, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, (root/name).read_bytes())
        z.writestr('D51_SOURCE.json', json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    tmp.replace(destination)
    atomic_json(destination.with_suffix('.identity.json'), {'sha256': digest(destination),
                'functional_commit': commit, 'functional_fingerprint': manifest['functional_fingerprint']})
    return manifest


def extract(bundle_path, destination, expected_sha256):
    bundle_path, destination = Path(bundle_path), Path(destination)
    if digest(bundle_path) != expected_sha256: raise ValueError('Source bundle SHA256 mismatch')
    if destination.exists() and any(destination.iterdir()): raise ValueError('Source destination must be empty')
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path) as z:
        manifest = json.loads(z.read('D51_SOURCE.json'))
        if len(z.namelist()) != len(set(z.namelist())) or set(z.namelist()) != set(manifest['files']) | {'D51_SOURCE.json'}:
            raise ValueError('Bundle member manifest differs')
        for name in z.namelist():
            path = (destination/name).resolve()
            if '\\' in name or not path.is_relative_to(destination.resolve()): raise ValueError('Unsafe bundle path')
            b = z.read(name)
            if name != 'D51_SOURCE.json' and hashlib.sha256(b).hexdigest() != manifest['files'][name]:
                raise ValueError('Source member hash mismatch')
            path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True); p.add_argument('--commit')
    args = p.parse_args()
    result = bundle(ROOT, args.output, args.commit)
    print(json.dumps({'bundle': args.output, 'sha256': digest(args.output),
                      'functional_fingerprint': result['functional_fingerprint'],
                      'functional_commit': result['functional_commit']}, indent=2))


if __name__ == '__main__': main()

"""Kaggle ZIP/extracted input handling. No policy construction or encoder calls."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from .config import digest, atomic_json
from .artifacts import _safe_name
from .d51_evidence import DONOR_BINDING_SHA256

DONOR_PAYLOAD_SHA256 = '0c21c4490039cfbe9c39bc588217eaa61444bb86dea2b13ce9c5769e96c9b927'
DONOR_ZIP_SHA256 = 'cf06a7fa8df519d789b9f53471ff144ec1d65c685ed7e5b256647d82b05358a0'


def locate(path):
    p = Path(path)
    if not p.exists() and Path(str(p)+'.zip').is_file(): p = Path(str(p)+'.zip')
    if not p.exists(): raise FileNotFoundError('Attach input: '+str(p))
    return p


def stage_donor(package, destination):
    """Read extracted runs directly, or selectively extract original sealed episodes.

    Select by first-batch identity/reference role, never reward or contrast sign.
    Every selected byte is checked against the original authenticated SAFE manifest.
    On resume, selected existing files are verified, never silently overwritten.
    """
    package = locate(package); destination = Path(destination)
    if package.is_dir() and (package/'RUN_BINDING.json').is_file():
        if digest(package/'RUN_BINDING.json') != DONOR_BINDING_SHA256: raise ValueError('Wrong donor run')
        print('D51_DONOR_READ_ONLY', package, flush=True); return package
    destination.mkdir(parents=True, exist_ok=True)
    local_payload = destination.parent/'D51_DONOR_payload.bin'
    if package.is_dir():
        raw = package/'VVC_RL_payload.bin'
        if (package/'payload_sha256.txt').read_text().strip() != DONOR_PAYLOAD_SHA256:
            raise ValueError('Wrong extracted donor payload identity')
        if not local_payload.exists():
            tmp = local_payload.with_suffix('.tmp'); shutil.copyfile(raw, tmp); tmp.replace(local_payload)
    else:
        if digest(package) != DONOR_ZIP_SHA256: raise ValueError('Wrong original D5 SAFE ZIP')
        if not local_payload.exists():
            with zipfile.ZipFile(package) as z:
                if sorted(z.namelist()) != ['VVC_RL_payload.bin', 'payload_sha256.txt']: raise ValueError('Wrong SAFE envelope')
                tmp = local_payload.with_suffix('.tmp')
                with z.open('VVC_RL_payload.bin') as src, tmp.open('wb') as dst: shutil.copyfileobj(src, dst)
                tmp.replace(local_payload)
    if digest(local_payload) != DONOR_PAYLOAD_SHA256: raise ValueError('Corrupt donor payload')
    with zipfile.ZipFile(local_payload) as z:
        manifest_bytes = z.read('EXPORT_MANIFEST.json'); manifest = json.loads(manifest_bytes)
        if (manifest.get('schema') != 'vvc-rl-safe/1' or len(z.namelist()) != len(set(z.namelist()))
                or set(z.namelist()) != set(manifest['files'])|{'EXPORT_MANIFEST.json'}):
            raise ValueError('Donor SAFE manifest differs')
        selected = [n for n in manifest['files'] if n in ('RUN_BINDING.json', 'LOCKED_PLAN.json', 'ENCODES.json')
                    or (n.startswith('UPDATE_') and n.endswith('.json'))
                    or n.startswith('episodes/train_u0_')
                    or (n.startswith('episodes/reference_val_') and '_fixed/' in n)]
        for i, name in enumerate(selected, 1):
            if not _safe_name(name): raise ValueError('Unsafe donor member')
            target = (destination/name).resolve()
            if not target.is_relative_to(destination.resolve()): raise ValueError('Unsafe donor path')
            expected = manifest['files'][name]
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True); tmp = target.with_name(target.name+'.tmp')
                h = hashlib.sha256()
                with z.open(name) as src, tmp.open('wb') as dst:
                    for chunk in iter(lambda: src.read(1024*1024), b''): h.update(chunk); dst.write(chunk)
                if h.hexdigest() != expected: raise ValueError('Corrupt donor member')
                tmp.replace(target)
            elif digest(target) != expected: raise ValueError('Changed staged donor member')
            if i%500 == 0: print('D51_DONOR_STAGED', i, '/', len(selected), flush=True)
    atomic_json(destination/'DONOR_PACKAGE.json', {'original_payload_sha256': DONOR_PAYLOAD_SHA256,
                'original_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                'selected_files': {n: manifest['files'][n] for n in selected},
                'selection': 'first-original-batch-all-outcomes-and-fixed-validation-references'})
    return destination

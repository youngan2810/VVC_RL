"""Session I/O overlay for the immutable D5.1 release. No learning changes.

Installed outside the base source tree; its SHA is added to the source binding.
Verification is lazy, precedes use, and never persists trust across kernels.
Recovery commits content-addressed delta objects before publishing CURRENT.json.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

SCHEMA = 'd51-session-io/1'
_VERIFIED = {}
_DOMAINS = {}
_STORES = {}
_APPLIED = False


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        f.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode())
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def safe_path(root, name):
    from vvcrl.artifacts import _safe_name
    if not _safe_name(name): raise ValueError('Unsafe archive member: '+str(name))
    p = (Path(root)/name).resolve()
    if not p.is_relative_to(Path(root).resolve()): raise ValueError('Archive path escapes root')
    return p


def stamp(path):
    s = Path(path).stat()
    return s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino


class VerifiedMap(dict):
    """Guard even hits served by an original References/Donors instance cache."""
    def __init__(self, kind):
        super().__init__(); self.kind = kind

    def __getitem__(self, key):
        record = _VERIFIED.get((self.kind, str(Path(key).resolve())))
        if record and any(stamp(p) != token for p, token in record['guards']):
            raise ValueError('Verified immutable cache changed: '+str(key))
        return super().__getitem__(key)


def verified_once(kind, folder, verifier, *, stage_root=None):
    """One full verification per immutable episode/kernel; remote bytes read once.

    Kaggle Input cannot change during a kernel. Staged/local copies have local
    stat guards; mutations fail rather than silently reusing a stale trust entry.
    """
    original = Path(folder).resolve()
    if not (original/'SEAL.json').is_file(): return None
    key = kind, str(original)
    if key in _VERIFIED:
        record = _VERIFIED[key]
        if any(stamp(p) != token for p, token in record['guards']):
            raise ValueError('Verified immutable cache changed: '+str(original))
        return record['value']
    seal_bytes = (original/'SEAL.json').read_bytes(); seal = json.loads(seal_bytes)
    target = original
    remote = os.name != 'nt' and original.is_relative_to(Path('/kaggle/input'))
    if remote or stage_root is not None:
        cache = Path(stage_root or '/kaggle/working/d51_verified_cache')
        identity = hashlib.sha256((str(original)+hashlib.sha256(seal_bytes).hexdigest()).encode()).hexdigest()
        target = cache/identity
        target.mkdir(parents=True, exist_ok=True)
        total = len(seal)
        print('D51_REFERENCE_VERIFY_BEGIN', original.name, 'files', total, flush=True)
        for i, (name, expected) in enumerate(seal.items(), 1):
            dst = safe_path(target, name)
            if dst.exists():
                if sha(dst) != expected: raise ValueError('Changed staged reference: '+name)
            else:
                src = safe_path(original, name); dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name+'.tmp'); h = hashlib.sha256()
                with src.open('rb') as f, tmp.open('wb') as out:
                    for b in iter(lambda: f.read(1024*1024), b''): h.update(b); out.write(b)
                if h.hexdigest() != expected: raise ValueError('Reference integrity failure: '+name)
                tmp.replace(dst)
            if i%128 == 0 or i == total:
                print('D51_REFERENCE_VERIFY_FILES', original.name, i, '/', total, flush=True)
        if (target/'SEAL.json').exists() and (target/'SEAL.json').read_bytes() != seal_bytes:
            raise ValueError('Staged seal changed')
        (target/'SEAL.json').write_bytes(seal_bytes)
    value = verifier(target)
    if value is None: raise ValueError('Missing sealed episode after staging')
    guards = [(safe_path(target, n), stamp(safe_path(target, n))) for n in [*seal, 'SEAL.json']]
    # Read-only staged data is not written by any collector or exporter.
    if target != original and os.name != 'nt':
        for p, _ in guards: p.chmod(0o444)
        guards = [(p, stamp(p)) for p, _ in guards]
    _VERIFIED[key] = {'value': value, 'folder': str(target), 'guards': guards}
    print('D51_REFERENCE_VERIFIED_ONCE', original.name, flush=True)
    return value


class RecoveryStore:
    """Atomic, self-contained directory of compressed-once delta ZIP objects."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.folder = self.root.parent/(self.root.name+'_RECOVERY')
        self.objects = self.folder/'objects'; self.objects.mkdir(parents=True, exist_ok=True)
        pointer = self.folder/'CURRENT.json'
        self.index = json.loads(pointer.read_text()) if pointer.exists() else {
            'schema': 'd51-incremental-safe/1', 'generation': 0, 'files': {}, 'sealed': {}}
        if self.index['schema'] != 'd51-incremental-safe/1': raise ValueError('Recovery schema differs')
        self.tokens = {}; self.seal_tokens = {}; self.object_tokens = {}
        self.compressed_bytes = 0

    def object(self, members, hashes=None):
        hashes = hashes or {n: sha(p) for n, p in members.items()}
        tmp = self.folder/'object.tmp'
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
            for name, p in members.items():
                safe_path(self.root, name)
                # Check changed/new bytes during compression, not a second remote pass.
                h = hashlib.sha256()
                with Path(p).open('rb') as src, z.open(name, 'w', force_zip64=True) as out:
                    for b in iter(lambda: src.read(1024*1024), b''): h.update(b); out.write(b)
                if h.hexdigest() != hashes[name]: raise ValueError('Snapshot input changed: '+name)
            z.writestr('OBJECT_MANIFEST.json', json.dumps(hashes, sort_keys=True))
        with tmp.open('r+b') as f: os.fsync(f.fileno())
        identity = sha(tmp); target = self.objects/(identity+'.zip')
        if target.exists():
            if sha(target) != identity: raise ValueError('Corrupt recovery object')
            tmp.unlink()
        else: tmp.replace(target)
        self.compressed_bytes += sum(Path(p).stat().st_size for p in members.values())
        self.object_tokens[identity] = stamp(target)
        return identity, hashes

    def check_object(self, identity):
        path = self.objects/(identity+'.zip'); token = stamp(path)
        if self.object_tokens.get(identity) != token:
            if sha(path) != identity: raise ValueError('Recovery object corrupted: '+identity)
            self.object_tokens[identity] = token

    def save(self):
        # Existing committed objects are immutable; no historical evidence is
        # re-compressed. On kernel restart the source files are hashed afresh.
        next_index = {'schema': self.index['schema'], 'generation': self.index['generation']+1,
                      'files': {}, 'sealed': {}}
        loose = {}; new_bytes_before = self.compressed_bytes
        for base, dirs, names in os.walk(self.root):
            base = Path(base)
            dirs[:] = [d for d in dirs if d not in ('source_cache', 'recon', '__pycache__')]
            for d in list(dirs):
                episode = base/d; seal_path = episode/'SEAL.json'
                if not seal_path.is_file(): continue
                prefix = episode.relative_to(self.root).as_posix(); token = stamp(seal_path)
                seal_bytes = seal_path.read_bytes(); seal_sha = hashlib.sha256(seal_bytes).hexdigest()
                previous = self.index['sealed'].get(prefix)
                if previous and previous['seal_sha256'] == seal_sha:
                    self.check_object(previous['object'])
                    entry = previous
                else:
                    seal = json.loads(seal_bytes)
                    members = {prefix+'/'+n: safe_path(episode, n) for n in seal}
                    members[prefix+'/SEAL.json'] = seal_path
                    hashes = {prefix+'/'+n: h for n, h in seal.items()}
                    hashes[prefix+'/SEAL.json'] = seal_sha
                    obj, _ = self.object(members, hashes)
                    entry = {'object': obj, 'seal_sha256': seal_sha, 'files': len(members)}
                self.seal_tokens[prefix] = token
                next_index['sealed'][prefix] = entry; dirs.remove(d)
            for name in names:
                p = base/name
                if p.suffix in ('.yuv', '.tmp', '.pyc') or name == 'EXPORT_MANIFEST.json': continue
                rel = p.relative_to(self.root).as_posix(); token = stamp(p)
                previous = self.index['files'].get(rel)
                if previous and self.tokens.get(rel) == token:
                    next_index['files'][rel] = previous
                else: loose[rel] = p
                self.tokens[rel] = token
        if loose:
            obj, hashes = self.object(loose)
            for name, h in hashes.items(): next_index['files'][name] = {'object': obj, 'sha256': h}
        for identity in {e['object'] for group in ('files', 'sealed') for e in next_index[group].values()}:
            self.check_object(identity)
        # The pointer is published only after every referenced object is durable.
        write_json(self.folder/'CURRENT.json', next_index)
        self.index = next_index
        print('D51_RECOVERY_COMMIT', next_index['generation'], 'new_bytes_compressed',
              self.compressed_bytes-new_bytes_before, 'path', str(self.folder), flush=True)
        return self.folder


def recovery_store(root):
    key = str(Path(root).resolve())
    if key not in _STORES: _STORES[key] = RecoveryStore(root)
    return _STORES[key]


def pack_recovery(root, destination):
    folder = recovery_store(root).save(); index = json.loads((folder/'CURRENT.json').read_text())
    ids = {e['object'] for group in ('files', 'sealed') for e in index[group].values()}
    destination = Path(destination); tmp = destination.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        z.write(folder/'CURRENT.json', 'CURRENT.json')
        for identity in sorted(ids): z.write(folder/'objects'/(identity+'.zip'), 'objects/'+identity+'.zip')
    tmp.replace(destination)
    print('D51_RECOVERY_ZIP_READY', destination, flush=True)
    return destination


def restore_recovery(package, destination):
    package, destination = Path(package), Path(destination)
    if destination.is_symlink() or destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError('Recovery destination must be empty and not a symlink')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        temp = Path(temp); source = package
        if package.is_file():
            source = temp/'package'; source.mkdir()
            with zipfile.ZipFile(package) as z:
                if len(z.namelist()) != len(set(z.namelist())): raise ValueError('Duplicate recovery ZIP entries')
                for n in z.namelist():
                    p = safe_path(source, n)
                    if n.endswith('/'): continue
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(n) as f, p.open('wb') as out: shutil.copyfileobj(f, out)
        index = json.loads((source/'CURRENT.json').read_text())
        if index.get('schema') != 'd51-incremental-safe/1': raise ValueError('Wrong recovery schema')
        selected = {}
        for name, info in index['files'].items(): selected[name] = (info['object'], info['sha256'])
        objects = {i['object'] for group in ('files', 'sealed') for i in index[group].values()}
        stage = temp/'restored'; stage.mkdir()
        for identity in sorted(objects):
            if len(identity) != 64 or any(c not in '0123456789abcdef' for c in identity): raise ValueError('Invalid object ID')
            archive = source/'objects'/(identity+'.zip')
            if sha(archive) != identity: raise ValueError('Recovery object integrity failure')
            with zipfile.ZipFile(archive) as z:
                manifest = json.loads(z.read('OBJECT_MANIFEST.json'))
                if len(z.namelist()) != len(set(z.namelist())) or set(z.namelist()) != set(manifest)|{'OBJECT_MANIFEST.json'}:
                    raise ValueError('Recovery object manifest differs')
                for prefix, info in index['sealed'].items():
                    if info['object'] != identity: continue
                    if manifest.get(prefix+'/SEAL.json') != info['seal_sha256']: raise ValueError('Recovery seal differs')
                    if any(not n.startswith(prefix+'/') for n in manifest): raise ValueError('Sealed object escaped prefix')
                    for name, h in manifest.items():
                        if name in selected: raise ValueError('Recovery file overlap')
                        selected[name] = (identity, h)
                for name, h in manifest.items():
                    safe_path(stage, name)
                    if selected.get(name) != (identity, h): continue
                    dst = safe_path(stage, name); dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as src, dst.open('wb') as out:
                        digest = hashlib.sha256()
                        for b in iter(lambda: src.read(1024*1024), b''): digest.update(b); out.write(b)
                    if digest.hexdigest() != h: raise ValueError('Corrupt recovery member')
        if any(not safe_path(stage, n).is_file() for n in selected): raise ValueError('Missing recovery member')
        if destination.exists(): destination.rmdir()
        stage.replace(destination)
        # Carry compressed objects forward verbatim; first post-resume save must
        # not re-compress all the restored sealed episodes.
        recovery = destination.parent/(destination.name+'_RECOVERY')
        (recovery/'objects').mkdir(parents=True, exist_ok=True)
        for identity in objects:
            target = recovery/'objects'/(identity+'.zip')
            if target.exists():
                if sha(target) != identity: raise ValueError('Existing recovery object differs')
            else: shutil.copyfile(source/'objects'/(identity+'.zip'), target)
        write_json(recovery/'CURRENT.json', index)
    return destination


def fast_inventory(cfg, run_module, original_refs):
    """Metadata only: no sealed file verifier, native execution or Agent update."""
    import torch
    from vvcrl.config import RATES, Profile, TRAINING_REWARD_PROTOCOL, VALIDATION_SELECTION
    d4, prices = run_module.load_frozen_d4(cfg['d4_checkpoint'], cfg['d4_checkpoint_sha256'])
    checkpoint = torch.load(cfg['d4_checkpoint'], map_location='cpu', weights_only=True)
    native = run_module.load_toolchain(cfg['toolchain'], checkpoint['binding']['binary_sha256'])
    source = run_module.source_binding(run_module.ROOT, cfg['source_manifest'], cfg['source_bundle'], cfg['source_bundle_sha256'])
    refs = run_module.References(cfg['reference_roots'], run_module.model_hash(d4), checkpoint['binding']['binary_sha256'], d4)
    donors = run_module.Donors(cfg['donor_roots']); plan = run_module.locked_plan()
    requested = [('qpa','train',i['video'],i['rate']) for i in plan['schedule']]
    requested += [(m,'val',i['video'],i['rate']) for m in ('qpa','d4','fixed') for i in plan['validation']]
    available, missing, provisional = [], [], []
    for number, (method, split, video, rate) in enumerate(requested, 1):
        candidates = [e for e in refs.entries if (e['split'], e['video'], e['rate']) == (split, video, rate)
                      and (e['method'] == method or method == 'fixed' and e['method'] in ('d4','fixed_candidate'))]
        candidates = [e for e in candidates if e['result']['identity']['encoder_sha256'] == checkpoint['binding']['binary_sha256']['encoder']
                      and e['result']['identity']['profile'] == run_module.asdict(Profile())
                      and e['result']['training_ap' if split == 'train' else 'validation_ap']['protocol'] ==
                          (TRAINING_REWARD_PROTOCOL if split == 'train' else VALIDATION_SELECTION)]
        donor_candidate = any(r['split'] == split and r['rate'] == rate and
                r['d5_identity']['controller']['constant_option'] == 1 and
                {f['video_id'] for f in r['validation_ap']['ground_truth']} == {video}
                for _, r, _ in donors.entries if r['split'] == 'val') if method == 'fixed' else False
        row = [method, split, video, rate]
        (available if candidates or donor_candidate else missing).append(row)
        if method == 'fixed' and (donor_candidate or candidates and candidates[0]['method'] != 'fixed'): provisional.append(row)
        print('D51_INVENTORY_METADATA', number, '/', len(requested), method, video, rate,
              'candidate-unverified' if candidates or donor_candidate else 'missing', flush=True)
    return {'schema': run_module.SCHEMA, 'source': source, 'plan': plan,
            'prices': prices, 'native_files_verified': {k:sha(v) for k,v in native.items()},
            'donor_bindings': donors.binding, 'cache_metadata_candidates': available,
            'missing_reference_candidates': missing, 'conditional_fixed_candidates': provisional,
            'cache_status': 'METADATA ONLY; full integrity and action proofs required on first actual use',
            'train_native_upper_bound':48, 'candidate_native_upper_bound':80,
            'missing_reference_upper_bound':len(missing),
            'total_upper_bound_to_first_evaluation':128+len(missing),
            'budget_is_provisional_until_use_verification':True,
            'max_new_encodes':cfg['max_new_encodes'], 'experiment_executed':False}


def apply(*, output=None):
    global _APPLIED
    if _APPLIED: return {'schema':SCHEMA,'sha256':sha(__file__)}
    import vvcrl.d51_run as run
    import vvcrl.d51_evidence as evidence
    from vvcrl.d51 import method_contract
    original_refs = run.References
    original_result, original_donor = run._verified_result, evidence.verified_d5
    original_episode = run.verified_episode
    original_source = run.source_binding
    layer = {'schema':SCHEMA,'sha256':sha(__file__)}
    if output and (Path(output)/'RUN_BINDING.json').exists():
        binding = json.loads((Path(output)/'RUN_BINDING.json').read_text())
        if binding.get('source',{}).get('io_overlay') != layer:
            raise ValueError('Existing experiment has different source binding; no implicit checkpoint migration')

    class LazyReferences(original_refs):
        def __init__(self, roots, frozen_hash, binary_identity, frozen_model=None):
            # Replace only directory enumeration with the existing metadata index.
            self.entries=[];self.roots=[];self.frozen_hash=frozen_hash
            self.binary_identity=binary_identity;self.frozen_model=frozen_model
            domain=(tuple(str(Path(p).resolve()) for p in roots), frozen_hash, json.dumps(binary_identity,sort_keys=True),layer['sha256'])
            shared=_DOMAINS.setdefault(domain, {'verified':VerifiedMap('d4'),'maps':set()})
            self._verified=shared['verified'];self._map_verified=shared['maps']
            for root in map(Path,roots):
                binding=root/'TRAIN_BINDING.json'
                if not binding.exists():binding=root/'BINDING.json'
                bind=json.loads(binding.read_text())
                if bind.get('binary_sha256',{}).get('decoder')!=binary_identity['decoder']:raise ValueError('Reference decoder differs')
                self.roots.append({'binding_sha256':sha(binding),'binding':bind})
                index=root/'D5_CACHE_INVENTORY.json'
                paths=sorted({str(safe_path(root,e['folder'])/'result.json') for e in json.loads(index.read_text())['verified']}) if index.exists() else [str(p) for p in root.glob('episodes/*/result.json')]
                for name in paths:
                    path=Path(name);r=json.loads(path.read_text())
                    if r.get('split') not in ('train','val') or not (path.parent/'SEAL.json').is_file():continue
                    ap=r.get('training_ap' if r['split']=='train' else 'validation_ap')
                    if not ap:continue
                    videos={f['video_id'] for f in ap['ground_truth']}
                    if len(videos)!=1:continue
                    if r.get('model_sha256')==frozen_hash and r.get('deterministic') is True:method='d4'
                    elif r.get('model_sha256') is None and r.get('requested_action_distribution',{}).get('0')==1.:method='qpa'
                    elif r.get('model_sha256') is None:method='fixed'
                    elif r.get('deterministic') is True:method='fixed_candidate'
                    else:continue
                    self.entries.append({'video':next(iter(videos)),'rate':r['rate'],'split':r['split'],
                        'method':method,'folder':path.parent,'result':r,'environment':bind.get('environment',{}),
                        'metric_environment':bind.get('metric_environment',{})})

        def find(self,*args,**kwargs):
            result=super().find(*args,**kwargs)
            if result is not None:
                record=_VERIFIED[('d4',str(Path(result['folder']).resolve()))]
                result={**result,'folder':record['folder']}
            return result

    run.References=LazyReferences
    run._verified_result=lambda folder:verified_once('d4',folder,original_result)
    evidence.verified_d5=lambda folder:verified_once('d5',folder,original_donor)
    original_donor_init=evidence.Donors.__init__
    def donor_init(self,*a,**k):
        original_donor_init(self,*a,**k)
        self._verified=VerifiedMap('d5')
    evidence.Donors.__init__=donor_init
    def episode(folder, expected_identity=None):
        value=verified_once('d51',folder,original_episode)
        if value is not None and expected_identity is not None and value['result']['d51_identity']!=expected_identity:
            raise ValueError('Cached D51 source/continuation differs')
        return value
    run.verified_episode=episode
    run.source_binding=lambda *a,**k:{**original_source(*a,**k),'io_overlay':layer}
    run.inventory=lambda cfg:fast_inventory(cfg,run,original_refs)
    # Only the D51 module's exporter is redirected. D4/D5 artifacts stay unchanged.
    run.export_run=lambda root,destination=None:recovery_store(root).save()
    original_init=run.Run.__init__
    def init(self,*a,**k):
        original_init(self,*a,**k)
        domain=(self.d4_hash,json.dumps(self.binding['environment'],sort_keys=True),layer['sha256'])
        self._d4_replay_cache=_DOMAINS.setdefault(('d4-replay',domain),{})
    run.Run.__init__=init
    assert method_contract()==run.method_contract()
    _APPLIED=True
    print('D51_IO_OVERLAY_APPLIED',layer,'learning method unchanged',flush=True)
    return layer


def final_export(root, destination):
    from vvcrl.artifacts import export_run
    recovery_store(root).save()
    return export_run(root,destination)

"""Select only four preregistered QPA references; defer integrity to first use."""
import hashlib,json,shutil,zipfile
from pathlib import Path

_PACKAGES={}
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def stage_headroom_references(package,destination,cases,binding_sha,archive_sha):
    p=Path(package)
    if not p.exists() and Path(str(p)+'.zip').is_file():p=Path(str(p)+'.zip')
    if p.is_dir():
        if sha(p/'TRAIN_BINDING.json')!=binding_sha:raise ValueError('Wrong reference binding metadata')
        return p
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(p) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('Duplicate ZIP members')
        binding=z.read('TRAIN_BINDING.json')
        if hashlib.sha256(binding).hexdigest()!=binding_sha:raise ValueError('Wrong reference binding')
        index=json.loads(z.read('D5_CACHE_INVENTORY.json'));wanted={(c['video'],c['rate']) for c in cases}
        selected=[e for e in index['verified'] if e['split']=='train' and e['method']=='qpa' and (e['video'],e['rate']) in wanted]
        if {(e['video'],e['rate']) for e in selected}!=wanted:raise ValueError('Missing preregistered QPA references')
        (destination/'TRAIN_BINDING.json').write_bytes(binding)
        (destination/'D5_CACHE_INVENTORY.json').write_text(json.dumps({**index,'verified':selected}))
        for i,e in enumerate(selected,1):
            prefix=e['folder'].rstrip('/')+'/'
            for n in z.namelist():
                if not n.startswith(prefix) or n.endswith('/'):continue
                target=(destination/n).resolve()
                if '\\' in n or not target.is_relative_to(destination.resolve()):raise ValueError('Unsafe reference ZIP path')
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():
                    temp=target.with_name(target.name+'.tmp')
                    with z.open(n) as src,temp.open('wb') as dst:shutil.copyfileobj(src,dst)
                    temp.replace(target)
            print('HEADROOM_REFERENCE_ZIP_STAGED',i,'/4; selected references only; integrity pending first use',flush=True)
        (destination/'HEADROOM_PACKAGE.json').write_text(json.dumps({'path':str(p.resolve()),'sha256':archive_sha}))
    return destination


def verify_reference_containers(roots):
    for root in map(Path,roots):
        marker=root/'HEADROOM_PACKAGE.json'
        if not marker.is_file():continue
        spec=json.loads(marker.read_text());p=Path(spec['path']);st=p.stat();token=(str(p.resolve()),st.st_size,st.st_mtime_ns)
        if _PACKAGES.get(token)!=spec['sha256']:
            print('HEADROOM_VERIFY_REFERENCE_CONTAINER_ONCE',p,flush=True)
            if sha(p)!=spec['sha256']:raise ValueError('Reference ZIP container hash differs')
            _PACKAGES[token]=spec['sha256']


def selected_references(core,io_layer,roots,cases,frozen_hash,binary_identity,d4):
    # Reuse the existing find()/sealed verifier, replacing only the metadata index.
    obj=core.References.__new__(core.References)
    obj.entries=[];obj.roots=[];obj.frozen_hash=frozen_hash;obj.binary_identity=binary_identity;obj.frozen_model=d4
    obj._verified=io_layer.VerifiedMap('d4');obj._map_verified=set();wanted={(c['video'],c['rate']) for c in cases}
    for root in map(Path,roots):
        binding=root/'TRAIN_BINDING.json';bind=json.loads(binding.read_text())
        if bind.get('binary_sha256',{}).get('decoder')!=binary_identity['decoder']:raise ValueError('Reference decoder differs')
        obj.roots.append({'binding_sha256':sha(binding),'binding':bind})
        index=json.loads((root/'D5_CACHE_INVENTORY.json').read_text())
        entries=[e for e in index['verified'] if e['split']=='train' and e['method']=='qpa' and (e['video'],e['rate']) in wanted]
        for e in entries:
            folder=(root/e['folder']).resolve()
            if not folder.is_relative_to(root.resolve()):raise ValueError('Unsafe reference metadata path')
            r=json.loads((folder/'result.json').read_text())
            if r.get('model_sha256') is not None or r.get('requested_action_distribution',{}).get('0')!=1.:
                raise ValueError('Indexed QPA is not a no-op reference')
            obj.entries.append({'video':e['video'],'rate':e['rate'],'split':'train','method':'qpa','folder':folder,
                'result':r,'environment':bind.get('environment',{}),'metric_environment':bind.get('metric_environment',{})})
    return obj

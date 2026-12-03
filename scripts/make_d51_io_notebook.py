"""Build an embedded, hash-bound I/O patch for the existing D5.1 Kaggle kernel.

The original source ZIP and all dataset/native inputs remain usable unchanged.
"""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def build(root=ROOT):
    root=Path(root)
    source=(root/'vvcrl/d51_io.py').read_text(encoding='utf8')
    digest=hashlib.sha256(source.encode()).hexdigest()
    installer='''# Interrupt the old inventory cell first. DO NOT restart the kernel.
# This cell reuses cfg/cfg_path, libraries, toolchain and staged donor inputs.
import hashlib, importlib.util, json, pathlib, sys
'''+f'IO_SOURCE = {source!r}\nIO_SHA256 = {digest!r}\n'+'''
assert hashlib.sha256(IO_SOURCE.encode()).hexdigest()==IO_SHA256
overlay_folder=pathlib.Path('/kaggle/working/d51_io_overlay')
overlay_path=overlay_folder/'d51_io_overlay.py'
if 'd51_io_overlay' in sys.modules:
    io_layer=sys.modules['d51_io_overlay']
    assert io_layer._installed_sha==IO_SHA256, 'A different I/O overlay is already loaded; no silent migration'
else:
    overlay_folder.mkdir(exist_ok=True)
    overlay_path.write_bytes(IO_SOURCE.encode())
    spec=importlib.util.spec_from_file_location('d51_io_overlay',overlay_path)
    io_layer=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=io_layer
    spec.loader.exec_module(io_layer)
    io_layer._installed_sha=IO_SHA256
io_layer.apply(output=globals().get('OUTPUT',globals().get('cfg',{}).get('output')))
print('D51_IO_READY: metadata inventory; verify-before-use; session cache; incremental recovery',flush=True)
'''
    hotfix=installer+'''
from vvcrl.d51_run import main
if 'cfg_path' in globals() and pathlib.Path(cfg_path).is_file():
    active_config=str(cfg_path)
elif 'cfg' in globals():
    active_config='/kaggle/working/D51_CONFIG.json'
    pathlib.Path(active_config).write_text(json.dumps(cfg,indent=2))
else:
    raise RuntimeError('Run the existing configuration/bootstrap cells first; do not upload datasets again')
inventory=main(['--config',active_config,'--inventory'])
pathlib.Path('/kaggle/working/D51_PREFLIGHT_INVENTORY.json').write_text(json.dumps(inventory,indent=2))
print('METADATA PREFLIGHT COMPLETE. No native encode or Agent update ran.',flush=True)
print('Before use: full file/hash checks and action proofs still required.',flush=True)
'''
    template=json.loads((root/'notebooks/VVC_RL_D51_Train16_Kaggle.ipynb').read_text())
    def cell(code):
        compile(code,'D51 I/O cell','exec')
        return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':code}
    patch_notebook={'nbformat':4,'nbformat_minor':5,'metadata':template['metadata'],'cells':[
        {'cell_type':'markdown','metadata':{},'source':'# D5.1 current-session I/O patch\n\nInterrupt the slow inventory. Copy the single code cell below into the existing Kaggle notebook and run it without restarting or repeating bootstrap. It only patches I/O and runs metadata inventory. All learning/native settings remain untouched. No new input uploads are needed.\n'},cell(hotfix)]}
    for i,c in enumerate(patch_notebook['cells']):c['id']=f'd51-io-patch-{i}'
    full=json.loads(json.dumps(template))
    full['cells'][0]['source']+='\n\nI/O fix: metadata-only inventory, full verification on first use, local verified cache shared across stages, and compressed-once recovery objects. The original source pin remains the base; the embedded I/O SHA is appended to source binding.\n'
    full['cells'].insert(3,cell(installer))
    preflight=full['cells'][4]['source']
    start=preflight.index('if RESTORE_SAFE')
    end=preflight.index('cfg = dict(',start)
    preflight=preflight[:start]+'''if RESTORE_SAFE and not pathlib.Path(OUTPUT).exists():
    restore=pathlib.Path(RESTORE_SAFE)
    incremental=restore.is_dir() and (restore/'CURRENT.json').is_file()
    if restore.is_file():
        with zipfile.ZipFile(restore) as z: incremental='CURRENT.json' in z.namelist()
    if incremental: io_layer.restore_recovery(restore,OUTPUT)
    else:
        if restore.is_dir():
            payload=restore/'VVC_RL_payload.bin'
            assert file_sha(payload)==(restore/'payload_sha256.txt').read_text().strip()
            restore=payload
        import_run(restore,OUTPUT)
    RESUME=True
'''+preflight[end:]
    start=preflight.index('subprocess.run([sys.executable')
    end=preflight.index('import threading, time',start)
    preflight=preflight[:start]+'# Implementation tests are run during release verification, not every inventory.\n'+preflight[end:]
    preflight=preflight.replace('zero optimizer updates','no experiment Agent updates')
    preflight=preflight.replace("print('D51_PREFLIGHT_COMPLETE;", "print('D51_METADATA_PREFLIGHT_COMPLETE; full integrity verification deferred until actual use;")
    full['cells'][4]=cell(preflight)
    full['cells'][-1]=cell('''# Explicit export only: no repeated full-run ZIP compression during encodes.
if pathlib.Path(OUTPUT).exists():
    recovery_zip=io_layer.pack_recovery(OUTPUT,'/kaggle/working/D51_RECOVERY_SAFE.zip')
    print('Incremental recovery ZIP:',recovery_zip,flush=True)
    # Build the conventional complete SAFE exactly once on demand/completion.
    final_zip=io_layer.final_export(OUTPUT,'/kaggle/working/D51_RESULTS_SAFE.zip')
    print('Complete results ZIP:',final_zip,flush=True)
else: print('Metadata inventory only; no experiment output exists')
''')
    for i,c in enumerate(full['cells']):
        c['id']=f'd51-io-{i:02}'
        if c['cell_type']=='code':compile(c['source'],'D51 I/O notebook','exec')
    paths=[]
    for name,value in [('VVC_RL_D51_Current_Session_IO_Patch.ipynb',patch_notebook),('VVC_RL_D51_Train16_IOFix_Kaggle.ipynb',full)]:
        path=root/'notebooks'/name;path.write_bytes((json.dumps(value,indent=2)+'\n').encode());paths.append(path)
    hotfix_path=root/'dist/D51_CURRENT_SESSION_IO_PATCH.py'
    hotfix_path.parent.mkdir(exist_ok=True);hotfix_path.write_bytes(hotfix.encode());paths.append(hotfix_path)
    print('D51_IO_PATCH_SHA256',digest)
    return paths


if __name__=='__main__':
    for p in build():print(p)

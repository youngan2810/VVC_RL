"""Verify the D5 publication against its exact functional Git source.

Historical D4 launchers keep their own pins and are not re-published as D5.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from vvcrl.config import fingerprint


def fingerprint_at_ref(root,ref):
    root=Path(root)
    if subprocess.run(['git','-C',str(root),'cat-file','-e',ref+'^{commit}'],capture_output=True).returncode:
        subprocess.run(['git','-C',str(root),'fetch','--no-tags','origin',ref],check=True)
    entries={}
    for record in subprocess.check_output(['git','-C',str(root),'ls-tree','-rz','--full-tree',ref]).split(b'\0'):
        if not record:continue
        header,name=record.split(b'\t',1);mode,kind,sha=header.split()
        if kind==b'blob':entries[name.decode('utf-8')]=sha.decode()
    names=[]
    for directory in ('vvcrl','native','vendor/vvenc/source','vendor/vvenc/include','configs','scripts','tests'):
        names.extend(sorted(n for n in entries if n.startswith(directory+'/') and Path(n).suffix in ('.py','.h','.cpp','.json')))
    names.append('vendor/vvenc/CMakeLists.txt')
    data=subprocess.check_output(['git','-C',str(root),'cat-file','--batch'],input=''.join(entries[n]+'\n' for n in names).encode())
    h=hashlib.sha256();offset=0
    for name in names:
        end=data.index(b'\n',offset);header=data[offset:end].split();size=int(header[2]);offset=end+1
        if name!='vendor/vvenc/CMakeLists.txt':h.update(name.encode())
        h.update(data[offset:offset+size]);offset+=size+1
    return h.hexdigest()


def verify(root=ROOT):
    root=Path(root);path=root/'notebooks/VVC_RL_D5_Train16_BestVal_Kaggle.ipynb'
    full=path.exists()
    if not full:path=root/'notebooks/VVC_RL_D5_Temporal_Option_Mini_Kaggle.ipynb'
    notebook=json.loads(path.read_text(encoding='utf-8'));values={}
    for i,cell in enumerate(notebook['cells']):
        if cell['cell_type']!='code':continue
        source=cell['source'] if isinstance(cell['source'],str) else ''.join(cell['source'])
        tree=ast.parse(source);compile(tree,str(path)+':'+str(i),'exec')
        if cell.get('execution_count') is not None or cell.get('outputs'):raise ValueError('D5 launcher contains execution outputs')
        for node in tree.body:
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if isinstance(target,ast.Name):
                        try:values[target.id]=ast.literal_eval(node.value)
                        except (ValueError,TypeError):pass
    for name in ('RUN_TRAINING','RUN_VALIDATION','RUN_UNCONDITIONAL'):
        if values.get(name) is not (full and name!='RUN_UNCONDITIONAL'):
            raise ValueError('D5 launcher switches differ from the authorized schedule')
    if full and values.get('MAX_NEW_ENCODES')!=137:raise ValueError('Train16 budget differs')
    commit=values.get('SOURCE_COMMIT','')
    if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):raise ValueError('D5 requires immutable functional commit')
    expected=values.get('EXPECTED_SOURCE_FINGERPRINT')
    if fingerprint_at_ref(root,commit)!=expected or fingerprint(root)!=expected:
        raise ValueError('D5 source/notebook functional pin differs')
    sha=values.get('EXPECTED_BUNDLE_SHA256','')
    if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):raise ValueError('D5 requires a bundle SHA256 pin')
    print('D5_NOTEBOOK_PIN_PASS',commit,expected,sha,flush=True)
    return expected


if __name__=='__main__':verify()

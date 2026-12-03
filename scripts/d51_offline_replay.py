"""Independent one-step math replay at FOUR OLD D5 incumbents; not D5.1 training.

Historical branch draws KEEP their historical q0 denominator. This script cannot
manufacture outcomes for new conditional draws and makes no RD prediction.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile
import torch

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from vvcrl.d5 import OptionPolicy, prepare_batch, policy_hash
from vvcrl.d51 import optimize, qpa_control_variate
from vvcrl.config import atomic_json, digest
from vvcrl.d51_inputs import DONOR_PAYLOAD_SHA256


def replay(payload, output):
    torch.set_num_threads(1)
    if digest(payload) != DONOR_PAYLOAD_SHA256: raise ValueError('Wrong historical D5 payload')
    reports=[]
    with zipfile.ZipFile(payload) as z:
        read=lambda n: json.loads(z.read(n))
        load=lambda n: torch.load(io.BytesIO(z.read(n)), weights_only=True, map_location='cpu')
        latest=load('checkpoints/'+read('checkpoints/LATEST.json')['file'])
        for u in range(4):
            p=OptionPolicy()
            if u: p.load_state_dict(load(latest['progress']['snapshots'][str(u)]['file'])['policy'])
            bases=[read(f'episodes/train_u{u}_c{i}_base/result.json') for i in range(4)]
            branches=read(f'UPDATE_{u+1}.json')['branches']
            old=prepare_batch(p,bases,branches)
            controls=[qpa_control_variate({'training_ap': b['anchor_training_ap'], 'bits': b['anchor_bits'],
                                          'budget': b['budget']}, b['reward_price']) for b in bases]
            batch=(*old[:4],controls,*old[4:])
            report=optimize(p,batch); report['update']=u+1
            report['qpa_controls']=controls
            report['scope']='independent-old-incumbent; historical-q0-denominators; not-new-conditional-rollouts; not-RD'
            reports.append(report)
            print('D51_OFFLINE_MATH',u+1,report['status'],report['steps'][-1] if report['steps'] else None,flush=True)
    atomic_json(output, {'schema':'d51-offline-implementation-replay/1', 'payload_sha256':DONOR_PAYLOAD_SHA256,
                         'training_executed':False,'native_encodes':0,'test_used':False,'reports':reports})
    return reports


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--payload',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();replay(a.payload,a.output)

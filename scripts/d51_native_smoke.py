"""32-picture native/controller mechanics only. No training or task evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from vvcrl.config import Profile,RewardConfig,GT_REWARD,D4_STATE,atomic_json,digest
from vvcrl.d51 import OptionPolicy,load_frozen_d4,policy_hash
from vvcrl.d51_episode import Controller
from vvcrl.d51_run import BEST30_FILE_SHA256
from vvcrl.state import StateBuilder
from vvcrl.engine import NativeProcess,verify_decode,audit_trace
from vvcrl.model import model_hash


def run(encoder,decoder,checkpoint,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    d4,_=load_frozen_d4(checkpoint,BEST30_FILE_SHA256)
    policy=OptionPolicy();before=(model_hash(d4),policy_hash(policy))
    profile=Profile(frames=32)
    source=output/'source.yuv'
    yy,xx=np.indices((320,480))
    with source.open('wb') as f:
        for k in range(32):
            y=(32+(xx//4+yy//4+k)%180).astype(np.uint8)
            f.write(y.tobytes());f.write(bytes([128])*(480*320//2))
    # Explicit synthetic source-side detector cues, not BDD annotations or AP.
    boxes=[[[float((k*13)%350),80.,float((k*13)%350+70),150.,.8]] for k in range(32)]
    results={}
    for name in ('direct_d4','d51_all_o0','d51_mixed'):
        folder=output/name
        state=StateBuilder(source,boxes,32,160,1.,D4_STATE,RewardConfig(GT_REWARD))
        process=NativeProcess(encoder,source,folder,profile,160,feedback=True)
        control=Controller(policy,d4,constant=0,deterministic=True)
        records=[]
        try:
            for k in range(32):
                event=process.observation();x,g=state.build(event)
                if name=='direct_d4':delta=d4.act(x,g,deterministic=True)['actions']-2
                else:
                    if name=='d51_mixed' and k%8==0:control.constant=(2,0,3,1)[k//8]
                    delta=control.action(k,x,g)
                outcome,recon=process.step(delta)
                records.append({'k':k,'poc':event['poc'],'delta':delta.tolist(),
                                'state':hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest(),
                                'bits':outcome['bits'],'winning_qp':outcome['winning_qp'],
                                'recon':hashlib.sha256(recon.tobytes()).hexdigest()})
                state.advance(event,delta,outcome)
            result=process.finish();result['independent_decode']=verify_decode(folder,decoder,32)
            result['audit']=audit_trace(folder);result['records']=records
            atomic_json(folder/'MECHANICS.json',result);results[name]=result
        finally:state.close();process.close()
    a,b=results['direct_d4'],results['d51_all_o0']
    if a['bitstream_sha256']!=b['bitstream_sha256'] or a['records']!=b['records']:
        raise ValueError('Native D5 all-O0 is not equivalent to direct D4')
    if before!=(model_hash(d4),policy_hash(policy)):raise ValueError('Smoke modified weights')
    report={'schema':'d51-native-mechanics/1','cases':3,'pictures':96,
            'encoder_sha256':digest(encoder),'decoder_sha256':digest(decoder),
            'frozen_d4_sha256':digest(checkpoint),'all_o0_bit_exact':True,
            'independent_decode_all':True,'native_action_audit_all':True,
            'training_performed':False,'validation_performed':False,
            'scope':'Synthetic 32-picture native/controller mechanics. No BDD detector/GT/AP, Linux toolchain, or effectiveness claim.'}
    atomic_json(output/'D51_NATIVE_SMOKE.json',report);print(json.dumps(report,indent=2))
    return report


def run_paired(encoder,decoder,checkpoint,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);d4,_=load_frozen_d4(checkpoint,BEST30_FILE_SHA256);policy=OptionPolicy()
    source=output/'source.yuv'
    with source.open('wb') as f:
        for k in range(32):f.write(bytes([48+k])* (480*320));f.write(bytes([128])*(480*320//2))
    boxes=[[[20.+k*4,70.,90.+k*4,140.,.8]] for k in range(32)]
    tape=[.1,.65,.9,.2];base=None
    for name in ('base','branch'):
        state=StateBuilder(source,boxes,32,160,1.,D4_STATE,RewardConfig(GT_REWARD))
        control=Controller(policy,d4,tape=tape,base=base,intervention=(1,1) if base else None)
        proc=NativeProcess(encoder,source,output/name,Profile(frames=32),160,feedback=True);records=[]
        try:
            for k in range(32):
                obs=proc.observation();x,g=state.build(obs)
                sh=hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest()
                control.check_state_prefix(k,obs['poc'],sh,state.used)
                delta=control.action(k,x,g);out,recon=proc.step(delta)
                row={'k':k,'poc':obs['poc'],'requested_delta':delta.tolist(),'state_sha256':sh,
                     'bits':out['bits'],'bits_total':out['bits_total'],'winning_qp':out['winning_qp'],
                     'reconstruction_sha256':hashlib.sha256(recon.tobytes()).hexdigest()}
                control.check_frame_prefix(row);records.append(row);state.advance(obs,delta,out)
            result=proc.finish();verify_decode(output/name,decoder,32);audit_trace(output/name)
            result.update(policy_sha256=policy_hash(policy),random_tape=tape,decisions=control.decisions,
                          episode_identity=name,scope='native mechanics only')
            if name=='base':base={'result':result,'frames':records}
            else:
                assert records[:8]==base['frames'][:8]
                assert any(a['state_sha256']!=b['state_sha256'] for a,b in zip(records[16:],base['frames'][16:])), 'Expected actual branch-state divergence'
            atomic_json(output/name/'MECHANICS.json',{'result':result,'frames':records})
        finally:state.close();proc.close()
    report={'schema':'d51-native-paired-mechanics/1','cases':2,'pictures':64,
            'prefix_bit_and_state_exact':True,'common_random_tape':True,
            'suffix_live_state_diverged':True,'independent_decode_all':True,
            'training_performed':False,'validation_performed':False,
            'scope':'Synthetic native paired-prefix/controller test, not GT/AP effectiveness.'}
    atomic_json(output/'D51_PAIRED_NATIVE_SMOKE.json',report);print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('encoder','decoder','checkpoint','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--paired-only',action='store_true')
    a=p.parse_args()
    if a.paired_only:run_paired(a.encoder,a.decoder,a.checkpoint,a.output)
    else:
        run(a.encoder,a.decoder,a.checkpoint,a.output)
        run_paired(a.encoder,a.decoder,a.checkpoint,Path(a.output)/'paired')

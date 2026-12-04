"""Headroom native episodes: picture-level causal feedback, option-level records.

No PPO arrays, fabricated value estimates, or picture policy log probabilities.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .config import (D4_STATE, RewardConfig, GT_REWARD, TRAINING_REWARD_PROTOCOL,
                     canonical, digest, atomic_json)
from .d5 import H, OPTIONS, features

SCHEMA='deterministic-headroom/1'
EPISODE_SCHEMA='deterministic-headroom-native/1'

def method_contract():
    return {'schema':SCHEMA,'H':8,'pictures':256,'options':[None,[0,1],[-1,1],[1,2]],
        'base':'original-best30-deterministic-D4','suffix':'deterministic-D4-on-live-full-state',
        'reward':GT_REWARD,'scale':100.,'split':'train-only','maximum_new_native_attempts':28,
        'sampling':'prelocked-seeded-rate-stratified-videos-and-half-clip-contexts',
        'analysis':'complete-Q; reward-and-Pareto; nested-training-only-LOVO-regret'}
from .engine import NativeProcess, verify_decode, audit_trace
from .episode import cache_identity
from .state import StateBuilder
from .model import model_hash
from .data import validation_ap_prediction
from .metrics import task, summary, coco_ap
from .reward import ProgressiveBudget, reward, clip_objective


def object_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Controller:
    """Frozen deterministic D4; exactly one H8 intervention, never a sampled suffix."""
    def __init__(self, frozen_d4, *, base=None, intervention=None):
        self.d4=frozen_d4; self.base=base; self.intervention=intervention
        self.deterministic=True
        self.decisions=[]; self.observations=[]; self.active=0
        if intervention is not None:
            t,a=intervention
            if base is None or type(t) is not int or not 0<=t<32 or type(a) is not int or not 1<=a<4:
                raise ValueError('Expected one non-O0 deterministic intervention')
            c=base['result']['headroom_identity']['controller']
            if c['intervention'] is not None or c['d4_model_sha256']!=model_hash(frozen_d4):
                raise ValueError('Base must be the same pure deterministic frozen D4')

    def action(self,k,x,g):
        self.observations.append({'k':k,'x':x.tolist(),'g':g.tolist()})
        self.active=self.intervention[1] if self.intervention is not None and k//H==self.intervention[0] else 0
        if k%H==0:
            self.decisions.append({'index':k//H,'k':k,'phi':features(x,g).tolist(),
                'option':self.active,'execution':'deterministic-intervention' if self.active else 'frozen-D4'})
        if self.active==0:
            return np.asarray(self.d4.act(x,g,deterministic=True)['actions'],np.int64)-2
        rd,bd=OPTIONS[self.active]
        return np.where(x[0].ravel()>0,rd,bd).astype(np.int64)

    def check_state_prefix(self,k,poc,state_sha256,bits_before):
        if self.base is None or k>self.intervention[0]*H:return
        old=self.base['frames'][k]
        if (poc,state_sha256,bits_before)!=(old['poc'],old['state_sha256'],old['bits_total']-old['bits']):
            raise ValueError('Deterministic branch prefix state/bit accounting differs')

    def check_frame_prefix(self,frame):
        if self.base is None or frame['k']>=self.intervention[0]*H:return
        old=self.base['frames'][frame['k']]
        for key in ('poc','requested_delta','state_sha256','bits','bits_total','reconstruction_sha256','winning_qp'):
            if frame[key]!=old[key]:raise ValueError('Deterministic prefix differs: '+key)

    def identity(self):
        return {'d4_model_sha256':model_hash(self.d4),'deterministic':True,
            'continuation':'frozen-D4-on-live-full-state','base_identity':None if self.base is None else self.base['result']['episode_identity'],
            'intervention':None if self.intervention is None else list(self.intervention)}


def episode_identity(*, encoder, decoder, source, boxes, detector_identity,
                     profile, rate, split, gt, price, controller, source_binding):
    physical = cache_identity(source, profile, rate, encoder, detector_identity, boxes, RewardConfig(GT_REWARD))
    return {'schema': EPISODE_SCHEMA, 'method': method_contract(), 'physical': physical,
            'decoder_sha256': digest(decoder), 'split': split, 'gt_sha256': gt['gt_sha256'],
            'gt_protocol': gt['protocol'], 'price': price, 'controller': controller.identity(),
            'source_binding': source_binding}


def verify_gt(gt, split, frames):
    if split != 'train':
        raise ValueError('Headroom never tunes/selects from Test')
    protocol = TRAINING_REWARD_PROTOCOL
    if gt['protocol'] != protocol or object_hash(gt['frames']) != gt['gt_sha256']:
        raise ValueError('GT/AP split or identity differs')
    pocs = [f['poc'] for f in gt['frames']]
    if not pocs or len(pocs) != len(set(pocs)) or not set(pocs) <= set(range(frames)):
        raise ValueError('Invalid annotated POC coverage')
    if not any(f['boxes'] for f in gt['frames']):
        raise ValueError('Undefined car AP objective')


def run_episode(*, encoder, decoder, source, boxes, detector, detector_identity,
                profile, rate, folder, gt, anchor, price, controller, split,
                source_binding):
    if profile.frames != 256:
        raise ValueError('Headroom is locked to 256 pictures')
    profile.validate(); verify_gt(gt, split, profile.frames)
    if len(boxes) != profile.frames:
        raise ValueError('Source ROI POC coverage differs')
    config = RewardConfig(GT_REWARD)
    identity = episode_identity(encoder=encoder, decoder=decoder, source=source, boxes=boxes,
                               detector_identity=detector_identity, profile=profile, rate=rate,
                               split=split, gt=gt, price=price, controller=controller,
                               source_binding=source_binding)
    if anchor['identity'] != identity['physical'] or anchor['split'] != split:
        raise ValueError('QPA anchor physical identity/split mismatch')
    ap_key = 'training_ap'
    proof = anchor[ap_key]
    if any(proof[k] != gt[v] for k, v in (('protocol', 'protocol'), ('gt_sha256', 'gt_sha256'), ('ground_truth', 'frames'))):
        raise ValueError('QPA GT protocol/coverage differs')
    controller_before, d4_before = object_hash(controller.identity()), model_hash(controller.d4)
    state = StateBuilder(source, boxes, profile.frames, rate, price, D4_STATE, config)
    proc = None
    records, predictions = [], []
    by_poc = {}
    ap_frames = {f['poc']: f for f in gt['frames']}
    progress = ProgressiveBudget(profile.frames, state.budget, config, anchor)
    try:
        proc = NativeProcess(encoder, source, folder, profile, rate, feedback=True)
        for k in range(profile.frames):
            obs = proc.observation(); x, g = state.build(obs); poc = obs['poc']
            state_sha = hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest()
            controller.check_state_prefix(k, poc, state_sha, state.used)
            delta = controller.action(k, x, g)
            outcome, recon = proc.step(delta)
            yuv8 = np.minimum(255, (recon.astype(np.uint32)+2) >> 2).astype(np.uint8)
            pred = detector(yuv8); metrics = task(boxes[poc], pred)
            if poc in ap_frames:
                predictions.append({'image_id': ap_frames[poc]['image_id'],
                                    'boxes': validation_ap_prediction(detector, yuv8)})
            score = baseline_score = 0.
            if k == profile.frames-1:
                predictions.sort(key=lambda f: f['image_id'])
                ap = coco_ap(gt['frames'], predictions)
                score, baseline_score = ap['ap50_95'], proof['metrics']['ap50_95']
                if score is None or baseline_score is None:
                    raise ValueError('Undefined GT AP outcome')
            baseline = anchor['by_poc'][str(poc)]
            rew = reward(score, baseline_score, outcome['bits'], baseline['bits'],
                         profile.frames, state.budget, price, scale=100., config=config,
                         terminal=k == profile.frames-1, total_bits=outcome['bits_total'],
                         anchor_total_bits=anchor['bits'] if k == profile.frames-1 else None,
                         progress=progress.step(poc, outcome['bits'], outcome['bits_total']))
            record = {name: metrics[name] for name in ('score', 'matched_iou_f1_v1', 'legacy_f1', 'tp', 'fp', 'fn')}
            record.update(k=k, poc=poc, option=controller.active,
                          requested_delta=delta.tolist(), state_sha256=state_sha,
                          bits=outcome['bits'], bits_total=outcome['bits_total'], reward=rew,
                          reconstruction_sha256=hashlib.sha256(recon.tobytes()).hexdigest(),
                          winning_qp=outcome['winning_qp'], pre_action_qp=obs['qp'])
            controller.check_frame_prefix(record)
            records.append(record)
            by_poc[str(poc)] = {name: record[name] for name in ('score', 'matched_iou_f1_v1', 'bits')}
            state.advance(obs, delta, outcome)
            if (k+1) % 32 == 0:
                print('Headroom_PICTURE', split, k+1, 'poc', poc, 'bits', outcome['bits_total'], flush=True)
        result = proc.finish()
        result['decoder_native_parity'] = verify_decode(folder, decoder, profile.frames)
        result['action_audit'] = audit_trace(folder)
        result.update(summary(records))
        objective = clip_objective(ap['ap50_95'], proof['metrics']['ap50_95'], result['bits'],
                                   anchor['bits'], state.budget, price, config)
        raw = sum(r['reward']['raw'] for r in records)
        scaled = sum(r['reward']['train'] for r in records)
        if not np.isclose(raw, objective['raw'], rtol=0, atol=1e-10) or not np.isclose(scaled, 100*objective['raw'], rtol=0, atol=1e-8):
            raise ValueError('Headroom reward sum/clip objective mismatch')
        if len(controller.decisions) != 32:
            raise ValueError('Incomplete option trajectory')
        if object_hash(controller.identity()) != controller_before or model_hash(controller.d4) != d4_before:
            raise ValueError('Collection changed controller/frozen D4 weights')
        result.update(schema=EPISODE_SCHEMA, episode_identity=object_hash(identity),
                      headroom_identity=identity, identity=identity['physical'],
                      state_version=D4_STATE, controller_sha256=controller_before,
                      split=split, rate=rate, budget=state.budget, anchor_bits=anchor['bits'],
                      anchor_quality=anchor['task_retention_f1_v2'],
                      utility_version=config.utility, task_utility=ap['ap50_95'],
                      anchor_task_utility=proof['metrics']['ap50_95'],
                      reward_config=asdict(config), reward_scale=100., reward_price=price,
                      clip_objective=objective, raw_return=raw, scaled_return=scaled,
                      by_poc=by_poc, coding_order=[r['poc'] for r in records],
                      decisions=controller.decisions, deterministic=True)
        result[ap_key] = {'protocol': gt['protocol'], 'gt_sha256': gt['gt_sha256'],
                          'ground_truth': gt['frames'], 'predictions': predictions, 'metrics': ap}
        result['anchor_'+ap_key] = proof
        folder = Path(folder)
        atomic_json(folder/'result.json', result); atomic_json(folder/'pictures.json', records)
        atomic_json(folder/'observations.json', controller.observations)
        atomic_json(folder/'SEAL.json', {p.relative_to(folder).as_posix(): digest(p)
                    for p in folder.rglob('*') if p.is_file() and 'recon' not in p.relative_to(folder).parts and p.name != 'SEAL.json'})
        shutil.rmtree(folder/'recon')
        print('Headroom_EPISODE_VERIFIED', split, rate, result['actual_kbps'], ap, flush=True)
        return {'result': result, 'frames': records, 'folder': str(folder)}
    finally:
        state.close()
        if proc is not None: proc.close()


def verified_episode(folder, expected_identity=None):
    folder = Path(folder)
    if not (folder/'SEAL.json').exists():
        return None
    seal = json.loads((folder/'SEAL.json').read_text())
    required = {'result.json', 'pictures.json', 'stream.266', 'trace.csv', 'command.json', 'encoder.log', 'decoder.log', 'observations.json'}
    if not required <= set(seal):
        raise ValueError('Incomplete Headroom episode seal')
    for name, expected in seal.items():
        path = (folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError('Headroom episode artifact corrupted: '+name)
    result = json.loads((folder/'result.json').read_text())
    frames = json.loads((folder/'pictures.json').read_text())
    if result['schema'] != EPISODE_SCHEMA or object_hash(result['headroom_identity']) != result['episode_identity']:
        raise ValueError('Headroom episode identity mismatch')
    identity = result['headroom_identity']
    if (identity['physical'] != result['identity'] or identity['split'] != result['split']
            or object_hash(identity['controller']) != result['controller_sha256']
            or identity['method'] != method_contract()):
        raise ValueError('Headroom sealed result fields differ from bound episode identity')
    if expected_identity is not None and result['headroom_identity'] != expected_identity:
        raise ValueError('Headroom cached continuation/source/feature identity differs')
    if result['bits'] != (folder/'stream.266').stat().st_size*8 or result['bitstream_sha256'] != seal['stream.266']:
        raise ValueError('Headroom actual bitstream identity/accounting mismatch')
    if result.get('decoder_native_parity') is not True or not result.get('action_audit', {}).get('qg_mapping_verified') or not result['action_audit'].get('winning_coverage_verified'):
        raise ValueError('Missing independent native verification')
    if len(frames) != 256 or len(result['decisions']) != 32:
        raise ValueError('Incomplete Headroom picture/option coverage')
    if any(any(k in r for k in ('value', 'log_probability', 'aux_target')) for r in frames):
        raise ValueError('PPO-only fields must not appear in Headroom picture records')
    if not np.isclose(sum(r['reward']['train'] for r in frames), result['scaled_return'], rtol=0, atol=1e-8):
        raise ValueError('Headroom sealed reward accounting differs')
    if not np.isclose(result['scaled_return'], 100*result['clip_objective']['raw'], rtol=0, atol=1e-8):
        raise ValueError('Headroom objective scale/penalty accounting differs')
    return {'result': result, 'frames': frames, 'folder': str(folder)}

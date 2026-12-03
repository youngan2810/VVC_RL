"""D5.1 native episodes: picture-level causal feedback, option-level records.

No PPO arrays, fabricated value estimates, or picture policy log probabilities.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from .config import (D4_STATE, RewardConfig, GT_REWARD, TRAINING_REWARD_PROTOCOL,
                     VALIDATION_SELECTION, canonical, digest, atomic_json)
from .d51 import (SCHEMA, EPISODE_SCHEMA, H, OPTIONS, features, policy_hash,
                 categorical, method_contract)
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
    def __init__(self, policy, frozen_d4, *, tape=None, deterministic=False,
                 constant=None, base=None, intervention=None):
        self.policy, self.d4 = policy, frozen_d4
        self.deterministic, self.constant = deterministic, constant
        self.tape = None if tape is None else list(tape)
        self.base, self.intervention = base, intervention
        self.decisions = []
        self.active = None
        self.observations = []
        if constant is not None and (type(constant) is not int or not 0 <= constant < 4):
            raise ValueError('Invalid constant option')
        if intervention is not None:
            if deterministic or constant is not None or base is None or tape != base['result']['random_tape']:
                raise ValueError('Branch requires exact stochastic base random tape')
            t, a = intervention
            if type(t) is not int or type(a) is not int or not 0 <= t < 32 or not 0 <= a < 4:
                raise ValueError('Invalid branch option/index')
            if base['result']['policy_sha256'] != policy_hash(policy):
                raise ValueError('Branch continuation is not the base incumbent')
        if constant is None and not deterministic:
            if self.tape is None or any(not 0 <= u < 1 for u in self.tape):
                raise ValueError('Stochastic policy needs indexed uniform tape')

    def action(self, k, x, g):
        self.observations.append({'k': k, 'x': x.tolist(), 'g': g.tolist()})
        if k % H == 0:
            t = k // H
            phi = features(x, g)
            probabilities = self.policy.probabilities(phi)
            if self.constant is not None:
                option, execution = self.constant, 'constant'
            elif self.intervention is not None and t == self.intervention[0]:
                option, execution = self.intervention[1], 'proposal-intervention'
            elif self.deterministic:
                option, execution = int(probabilities.argmax()), 'argmax'
            else:
                if t >= len(self.tape): raise ValueError('Random tape exhausted')
                option, execution = categorical(probabilities, self.tape[t]), 'on-policy'
            self.active = option
            record = {'index': t, 'k': k, 'phi': phi.tolist(),
                      'probabilities': probabilities.tolist(), 'option': option,
                      'logits': self.policy.logits(phi).detach().cpu().tolist(),
                      'logit_margins_vs_o0': self.policy.logits(phi).detach().cpu()[1:].tolist(),
                      'execution': execution,
                      'log_probability': math.log(probabilities[option]) if execution == 'on-policy' else None}
            if self.base is not None and t <= self.intervention[0]:
                old = self.base['result']['decisions'][t]
                for name in ('phi', 'probabilities'):
                    if record[name] != old[name]:
                        raise ValueError('Branch prefix decision state differs: '+name)
                if t < self.intervention[0] and option != old['option']:
                    raise ValueError('Branch changed a prefix option')
            self.decisions.append(record)
        if self.active is None:
            raise ValueError('Option clock must start at coding picture zero')
        if self.active == 0:
            # The complete current D4 observation includes the actual previous
            # action and feedback even after a non-D4 option.
            return np.asarray(self.d4.act(x, g, deterministic=True)['actions'], np.int64) - 2
        rd, bd = OPTIONS[self.active]
        return np.where(x[0].ravel() > 0, rd, bd).astype(np.int64)

    def check_state_prefix(self, k, poc, state_sha256, bits_before):
        if self.base is None or k > self.intervention[0] * H:
            return
        old = self.base['frames'][k]
        if (poc != old['poc'] or state_sha256 != old['state_sha256']
                or bits_before != old['bits_total'] - old['bits']):
            raise ValueError('Branch prefix state/POC/bit accounting mismatch')

    def check_frame_prefix(self, frame):
        if self.base is None or frame['k'] >= self.intervention[0] * H:
            return
        old = self.base['frames'][frame['k']]
        for key in ('poc', 'requested_delta', 'state_sha256', 'bits', 'bits_total',
                    'reconstruction_sha256', 'winning_qp'):
            if frame[key] != old[key]:
                raise ValueError('Branch prefix differs: '+key)

    def identity(self):
        return {'policy_sha256': policy_hash(self.policy),
                'd4_model_sha256': model_hash(self.d4),
                'deterministic': self.deterministic, 'constant_option': self.constant,
                'random_tape': self.tape,
                'base_identity': None if self.base is None else self.base['result']['episode_identity'],
                'intervention': None if self.intervention is None else list(self.intervention)}


def episode_identity(*, encoder, decoder, source, boxes, detector_identity,
                     profile, rate, split, gt, price, controller, source_binding):
    physical = cache_identity(source, profile, rate, encoder, detector_identity, boxes, RewardConfig(GT_REWARD))
    return {'schema': EPISODE_SCHEMA, 'method': method_contract(), 'physical': physical,
            'decoder_sha256': digest(decoder), 'split': split, 'gt_sha256': gt['gt_sha256'],
            'gt_protocol': gt['protocol'], 'price': price, 'controller': controller.identity(),
            'source_binding': source_binding}


def verify_gt(gt, split, frames):
    if split not in ('train', 'val'):
        raise ValueError('D5.1 never tunes/selects from Test')
    protocol = TRAINING_REWARD_PROTOCOL if split == 'train' else VALIDATION_SELECTION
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
        raise ValueError('D5.1 training/evaluation is locked to 256 pictures')
    profile.validate(); verify_gt(gt, split, profile.frames)
    if len(boxes) != profile.frames:
        raise ValueError('Source ROI POC coverage differs')
    if split == 'val' and not (controller.deterministic or controller.constant is not None):
        raise ValueError('Validation policy must be deterministic')
    config = RewardConfig(GT_REWARD)
    identity = episode_identity(encoder=encoder, decoder=decoder, source=source, boxes=boxes,
                               detector_identity=detector_identity, profile=profile, rate=rate,
                               split=split, gt=gt, price=price, controller=controller,
                               source_binding=source_binding)
    if anchor['identity'] != identity['physical'] or anchor['split'] != split:
        raise ValueError('QPA anchor physical identity/split mismatch')
    ap_key = 'training_ap' if split == 'train' else 'validation_ap'
    proof = anchor[ap_key]
    if any(proof[k] != gt[v] for k, v in (('protocol', 'protocol'), ('gt_sha256', 'gt_sha256'), ('ground_truth', 'frames'))):
        raise ValueError('QPA GT protocol/coverage differs')
    policy_before, d4_before = policy_hash(controller.policy), model_hash(controller.d4)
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
                print('D5.1_PICTURE', split, k+1, 'poc', poc, 'bits', outcome['bits_total'], flush=True)
        result = proc.finish()
        result['decoder_native_parity'] = verify_decode(folder, decoder, profile.frames)
        result['action_audit'] = audit_trace(folder)
        result.update(summary(records))
        objective = clip_objective(ap['ap50_95'], proof['metrics']['ap50_95'], result['bits'],
                                   anchor['bits'], state.budget, price, config)
        raw = sum(r['reward']['raw'] for r in records)
        scaled = sum(r['reward']['train'] for r in records)
        if not np.isclose(raw, objective['raw'], rtol=0, atol=1e-10) or not np.isclose(scaled, 100*objective['raw'], rtol=0, atol=1e-8):
            raise ValueError('D5.1 reward sum/clip objective mismatch')
        if len(controller.decisions) != 32:
            raise ValueError('Incomplete option trajectory')
        if policy_hash(controller.policy) != policy_before or model_hash(controller.d4) != d4_before:
            raise ValueError('Collection changed policy/frozen D4 weights')
        result.update(schema=EPISODE_SCHEMA, episode_identity=object_hash(identity),
                      d51_identity=identity, identity=identity['physical'],
                      state_version=D4_STATE, policy_sha256=policy_before,
                      split=split, rate=rate, budget=state.budget, anchor_bits=anchor['bits'],
                      anchor_quality=anchor['task_retention_f1_v2'],
                      utility_version=config.utility, task_utility=ap['ap50_95'],
                      anchor_task_utility=proof['metrics']['ap50_95'],
                      reward_config=asdict(config), reward_scale=100., reward_price=price,
                      clip_objective=objective, raw_return=raw, scaled_return=scaled,
                      by_poc=by_poc, coding_order=[r['poc'] for r in records],
                      decisions=controller.decisions, random_tape=controller.tape,
                      deterministic=controller.deterministic or controller.constant is not None)
        result[ap_key] = {'protocol': gt['protocol'], 'gt_sha256': gt['gt_sha256'],
                          'ground_truth': gt['frames'], 'predictions': predictions, 'metrics': ap}
        result['anchor_'+ap_key] = proof
        folder = Path(folder)
        atomic_json(folder/'result.json', result); atomic_json(folder/'pictures.json', records)
        atomic_json(folder/'observations.json', controller.observations)
        atomic_json(folder/'SEAL.json', {p.relative_to(folder).as_posix(): digest(p)
                    for p in folder.rglob('*') if p.is_file() and 'recon' not in p.relative_to(folder).parts and p.name != 'SEAL.json'})
        shutil.rmtree(folder/'recon')
        print('D5.1_EPISODE_VERIFIED', split, rate, result['actual_kbps'], ap, flush=True)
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
        raise ValueError('Incomplete D5.1 episode seal')
    for name, expected in seal.items():
        path = (folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError('D5.1 episode artifact corrupted: '+name)
    result = json.loads((folder/'result.json').read_text())
    frames = json.loads((folder/'pictures.json').read_text())
    if result['schema'] != EPISODE_SCHEMA or object_hash(result['d51_identity']) != result['episode_identity']:
        raise ValueError('D5.1 episode identity mismatch')
    identity = result['d51_identity']
    if (identity['physical'] != result['identity'] or identity['split'] != result['split']
            or identity['controller']['policy_sha256'] != result['policy_sha256']
            or identity['method'] != method_contract()):
        raise ValueError('D5.1 sealed result fields differ from bound episode identity')
    if expected_identity is not None and result['d51_identity'] != expected_identity:
        raise ValueError('D5.1 cached continuation/source/feature identity differs')
    if result['bits'] != (folder/'stream.266').stat().st_size*8 or result['bitstream_sha256'] != seal['stream.266']:
        raise ValueError('D5.1 actual bitstream identity/accounting mismatch')
    if result.get('decoder_native_parity') is not True or not result.get('action_audit', {}).get('qg_mapping_verified') or not result['action_audit'].get('winning_coverage_verified'):
        raise ValueError('Missing independent native verification')
    if len(frames) != 256 or len(result['decisions']) != 32:
        raise ValueError('Incomplete D5.1 picture/option coverage')
    if any(any(k in r for k in ('value', 'log_probability', 'aux_target')) for r in frames):
        raise ValueError('PPO-only fields must not appear in D5.1 picture records')
    if not np.isclose(sum(r['reward']['train'] for r in frames), result['scaled_return'], rtol=0, atol=1e-8):
        raise ValueError('D5.1 sealed reward accounting differs')
    if not np.isclose(result['scaled_return'], 100*result['clip_objective']['raw'], rtol=0, atol=1e-8):
        raise ValueError('D5.1 objective scale/penalty accounting differs')
    return {'result': result, 'frames': frames, 'folder': str(folder)}

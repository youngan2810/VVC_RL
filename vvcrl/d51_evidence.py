"""Exact sequential alias proofs and immutable D5 donor imports.

Cache lookup occurs AFTER the new proposal draw. This module never samples an
action, changes a historical denominator, or rewrites a historical result.
"""
import hashlib
import json
import re
from pathlib import Path
import numpy as np

from .config import D4_STATE, RewardConfig, GT_REWARD, Profile, digest
from .state import StateBuilder
from .d5 import method_contract as original_contract, proposal
from .d5_episode import verified_episode as verified_d5
from .d51_episode import Controller, object_hash
from .d51 import H, policy_hash, FEATURES

DONOR_SOURCE = {
    'functional_commit': '20949fdc8b998f74d528828b113357910a3ebeab',
    'functional_fingerprint': 'b0752a3058d2a41bea63b42ec3ca1e59ca3e7aa87914c4b7e5e20fcca61675a9',
    'manifest_sha256': 'e745a2d6d9fcd223e72524aec445bc5133be6d08d7fbaf84f70789fdb5abf21f'}
DONOR_BINDING_SHA256 = '81eca79f42faffb83cb275492bbfad04f6d1edeae5b511ce38de438e58b3767a'


def replay(base, source, boxes, rate, price, controller, stop=None, require_recorded_state=True):
    """Rebuild FULL D4 observations from genuine source and recorded live feedback.

    Only an equal prefix licenses using the next baseline observation. A mismatch
    returns no proof. No comparison of final AP/bitrate can substitute for this.
    """
    result, frames, folder = base['result'], base['frames'], Path(base['folder'])
    state = StateBuilder(source, boxes, 256, rate, price, D4_STATE, RewardConfig(GT_REWARD))
    transcript = []
    try:
        command_path = folder/'command.json'
        if not command_path.is_file(): return None
        command = json.loads(command_path.read_text())
        if (command.count('-i') != 1 or command.count('-o') != 1 or command != Profile().command(
                command[0], command[command.index('-i')+1], command[command.index('-o')+1], rate)):
            raise ValueError('Native command/profile control inputs differ')
        for k, frame in enumerate(frames[:stop]):
            obs_path = folder/'bridge'/f'obs_{k}.json'
            out_path = folder/'bridge'/f'out_{k}.json'
            if not obs_path.is_file() or not out_path.is_file(): return None
            obs = json.loads(obs_path.read_text()); out = json.loads(out_path.read_text())
            action = json.loads((folder/'bridge'/f'action_{k}.json').read_text())
            if (action['deltas'] != frame['requested_delta'] or action['k'] != k
                    or action['poc'] != obs['poc'] or action['episode'] != obs['episode']
                    or out['episode'] != obs['episode']):
                raise ValueError('Actual native action/session differs from recorded control')
            x, g = state.build(obs)
            state_hash = hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest()
            if (frame['k'] != k or frame['poc'] != obs['poc']
                    or frame['bits_total']-frame['bits'] != state.used
                    or any(out[key] != frame[key] for key in ('k', 'poc', 'bits', 'bits_total'))):
                raise ValueError('Recorded native history/state accounting differs')
            if require_recorded_state and frame['state_sha256'] != state_hash:
                print('D51_CACHE_NOT_EQUIVALENT', folder.name, 'full-state', k, flush=True)
                return None
            delta = controller.action(k, x, g)
            if delta.tolist() != frame['requested_delta']: return None
            transcript.append({'k': k, 'observation': object_hash(obs), 'state': state_hash,
                               'request': delta.tolist(), 'feedback': object_hash(out),
                               'winning_qp': frame['winning_qp']})
            # WinningTrace supplies this field after each completed native AU.
            out['winning_qp'] = frame['winning_qp']
            state.advance(obs, delta, out)
        return transcript
    finally:
        state.close()


def frozen_d4_replay(reference, context, d4, price):
    """Prove cached D4 controls on CURRENT full causal states, not stale phi15.

    Historical state hashes need not match across runtimes: the actual current
    D4 decisions must match every cached native input. Current states/phi are then
    valid by induction and can certify an all-O0 candidate without an encode.
    """
    from .d51 import OptionPolicy
    from .model import model_hash
    r = reference['result']
    if r['identity'] != context[3]: raise ValueError('D4 reference physical identity differs')
    frames = [{**f, 'winning_qp': f.get('winning_qp', f.get('native_feedback', {}).get('winning_qp'))}
              for f in reference['frames']]
    if len(frames) != 256 or any(f['winning_qp'] is None for f in frames): return None
    control = Controller(OptionPolicy(), d4, deterministic=True, constant=0)
    transcript = replay({**reference, 'frames': frames}, context[0], context[1], r['rate'], price,
                        control, require_recorded_state=False)
    if transcript is None: return None
    return {'schema': 'd51-current-state-d4-reference/1',
            'reference_seal_sha256': digest(Path(reference['folder'])/'SEAL.json'),
            'physical': context[3], 'frozen_d4_model_sha256': model_hash(d4),
            'full_control_replay_sha256': object_hash(transcript), 'pictures': len(transcript),
            'current_phi': [d['phi'] for d in control.decisions],
            'native_encode_performed': False}


def exact_alias_certificate(base, t, alternative, context, policy, d4, price):
    source, boxes, gt, physical = context
    r = base['result']
    if (r['identity'] != physical or r['policy_sha256'] != policy_hash(policy)
            or r['random_tape'] is None or r['split'] != 'train'):
        raise ValueError('Alias prefix/physical/continuation mismatch')
    if len(base['frames']) != 256: raise ValueError('Incomplete baseline history')
    control = Controller(policy, d4, tape=r['random_tape'], base=base, intervention=(t, alternative))
    # Includes the ENTIRE prefix and eight intervention pictures, never phi15 only.
    transcript = replay(base, source, boxes, r['rate'], price, control, stop=(t+1)*H)
    if transcript is None: return None
    return {'schema': 'd51-exact-alias/1', 'base_identity': r['episode_identity'],
            'base_seal_sha256': digest(Path(base['folder'])/'SEAL.json'),
            'physical': physical, 'gt_sha256': gt['gt_sha256'], 'policy_sha256': policy_hash(policy),
            'decision_index': t, 'baseline_option': r['decisions'][t]['option'],
            'alternative': alternative, 'random_tape_sha256': object_hash(r['random_tape']),
            'replayed_pictures': len(transcript), 'transcript_sha256': object_hash(transcript),
            'control_inputs': transcript[t*H:],
            'proof': 'identical-full-prefix-and-eight-native-requests; StateBuilder-feedback-equal-by-induction; memoryless-option-policy-and-indexed-suffix-tape',
            'native_encode_performed': False, 'contrast': 0.}


class Donors:
    def __init__(self, roots):
        self.entries, self.binding = [], []
        self._verified = {}
        for root in map(Path, roots):
            path = root/'RUN_BINDING.json'
            if digest(path) != DONOR_BINDING_SHA256:
                raise ValueError('Donor run binding is not the approved original artifact')
            binding = json.loads(path.read_text())
            if (binding.get('method') != original_contract()
                    or any(binding['source'].get(k) != v for k, v in DONOR_SOURCE.items())):
                raise ValueError('Unapproved D5 donor source/method identity')
            self.binding.append({'run_binding_sha256': digest(path), 'source': binding['source'],
                                 'encode_ledger_sha256': digest(root/'ENCODES.json')})
            plan = json.loads((root/'LOCKED_PLAN.json').read_text())
            if plan != binding['plan']:
                raise ValueError('Donor locked plan differs from run binding')
            for episode in sorted((root/'episodes').glob('*/result.json')):
                r = json.loads(episode.read_text())
                if r.get('schema') != 'd5-native-episode/1' or r.get('split') not in ('train', 'val'): continue
                if r['d5_identity']['source_binding'] != binding['source']:
                    raise ValueError('Donor episode source differs from run binding')
                self.entries.append((episode.parent, r, binding))

    def find_fixed(self, physical, gt, boxes):
        """A constant native control is independent of historical Actor/runtime.

        Return a reference for current-runtime AP rescore, never a training return.
        """
        from .controls import roi_pair_action
        for folder, r, binding in self.entries:
            identity = r['d5_identity']; c = identity['controller']
            key = 'training_ap' if r['split'] == 'train' else 'validation_ap'
            if (r['identity'] != physical or c['constant_option'] != 1 or c['intervention'] is not None
                    or not c['deterministic'] or r[key]['gt_sha256'] != gt['gt_sha256']
                    or r[key]['protocol'] != gt['protocol'] or r[key]['ground_truth'] != gt['frames']): continue
            if str(folder) not in self._verified:
                print('D51_VERIFY_FIXED_DONOR', folder.name, flush=True)
                self._verified[str(folder)] = verified_d5(folder)
            ref = self._verified[str(folder)]
            if not all(f['requested_delta'] == roi_pair_action(boxes[f['poc']], 0, 1).tolist() for f in ref['frames']):
                raise ValueError('Donor constant control maps differ')
            return {**ref, 'seal_sha256': digest(folder/'SEAL.json'), 'environment': binding['environment'],
                    'metric_environment': {k: binding['environment'][k] for k in ('scipy', 'pycocotools')},
                    'reuse_proof': 'all256-native-control-maps-fixed01; immutable-D5-donor'}
        return None

    def find(self, expected, controller, context, anchor, binding):
        for folder, r, old_binding in self.entries:
            old = r['d5_identity']
            if old_binding['plan']['schedule'] != binding['plan']['schedule']:
                raise ValueError('Donor sampling schedule differs')
            if any(old[k] != expected[k] for k in ('physical', 'decoder_sha256', 'split', 'gt_sha256', 'gt_protocol', 'price')): continue
            if old_binding['environment'] != binding['environment']:
                print('D51_DONOR_ENVIRONMENT_INCOMPATIBLE', folder.name, flush=True)
                continue
            actual = controller.identity(); previous = old['controller']
            if any(actual[k] != previous[k] for k in actual if k != 'base_identity'): continue
            # Method changes only collection/learning, not physical controller.
            if (old_binding['d4_file_sha256'] != binding['d4_file_sha256']
                    or old_binding['d4_model_sha256'] != binding['d4_model_sha256']
                    or old_binding['binary_sha256'] != binding['binary_sha256']
                    or old_binding['dataset_lock_sha256'] != binding['dataset_lock_sha256']
                    or old_binding['detector'] != binding['detector']
                    or old_binding['prices'] != binding['prices']):
                raise ValueError('Donor frozen/physical identity differs')
            if r['anchor_bits'] != anchor['result']['bits'] or r['anchor_task_utility'] != anchor['result'][
                    'training_ap' if r['split'] == 'train' else 'validation_ap']['metrics']['ap50_95']: continue
            key = str(folder)
            if key not in self._verified:
                print('D51_VERIFY_DONOR', folder.name, flush=True)
                self._verified[key] = verified_d5(folder)
            donor = self._verified[key]
            # Use a fresh controller; do not consume the runner's live clock.
            fresh = Controller(controller.policy, controller.d4, tape=controller.tape,
                               deterministic=controller.deterministic, constant=controller.constant,
                               base=controller.base, intervention=controller.intervention)
            transcript = replay(donor, context[0], context[1], r['rate'], expected['price'], fresh)
            if transcript is None: continue
            if len(fresh.decisions) != 32: raise ValueError('Incomplete donor continuation')
            probabilities_match = True
            for new, recorded in zip(fresh.decisions, r['decisions']):
                if any(new[k] != recorded[k] for k in ('index', 'k', 'phi', 'probabilities', 'option', 'execution', 'log_probability')):
                    probabilities_match = False
                    break
            if not probabilities_match:
                print('D51_DONOR_NOT_EQUIVALENT', folder.name, 'decision-probability-or-continuation', flush=True)
                continue
            if controller.base is not None:
                # The ORIGINAL donor base remains immutable and must exist.
                old_base = next((x for x in self.entries if x[1]['episode_identity'] == previous['base_identity']), None)
                if old_base is None: raise ValueError('Missing original paired donor baseline')
                t, a = controller.intervention
                original = verified_d5(old_base[0])['result']
                if (original['random_tape'] != controller.tape or original['policy_sha256'] != policy_hash(controller.policy)
                        or original['decisions'][t]['phi'] != r['decisions'][t]['phi']):
                    raise ValueError('Original donor baseline mismatch')
                for k in range(t*H):
                    fresh.check_frame_prefix(donor['frames'][k])
                original_q = float(proposal(original['decisions'][t]['probabilities'])[a])
                root = folder.parents[1]
                sampling_records = []
                for update_file in root.glob('UPDATE_*.json'):
                    sampling_records.extend(json.loads(update_file.read_text())['branches'])
                sampled = [b for b in sampling_records if b['base_identity'] == original['episode_identity']
                           and b['decision_index'] == t and b['alternative'] == a]
                if len(sampled) != 1 or not np.isclose(sampled[0]['proposal_probability'], original_q, rtol=0, atol=1e-12):
                    raise ValueError('Original donor sampling denominator/provenance missing')
                if sampled[0]['continuation_sha256'] != policy_hash(controller.policy):
                    raise ValueError('Original donor continuation mismatch')
                match = re.fullmatch(r'train_u(\d+)_c(\d+)_base', old_base[0].name)
                if match is None: raise ValueError('Unknown donor collection identity')
                u, i = map(int, match.groups())
                plan = old_binding['plan']['schedule'][4*u+i]['plan']
                if plan['tape'] != original['random_tape'] or t not in plan['contexts']:
                    raise ValueError('Donor random-domain/context plan mismatch')
                j = plan['contexts'].index(t)
                from .d5 import categorical
                if categorical(proposal(original['decisions'][t]['probabilities']), plan['proposal_uniforms'][j]) != a:
                    raise ValueError('Donor original draw/proposal mismatch')
            else: original_q = None
            certificate = {'schema': 'd51-donor-import/1', 'expected_collection_identity': object_hash(expected),
                           'expected_identity': expected, 'original_episode_identity': r['episode_identity'],
                           'original_schema': r['schema'], 'original_source': old['source_binding'],
                           'original_seal_sha256': digest(folder/'SEAL.json'),
                           'original_run_binding_sha256': digest(folder.parents[1]/'RUN_BINDING.json'),
                           'original_proposal_probability': original_q,
                           'original_proposal_used_for_new_contribution': False,
                           'new_sampling_probability': 'recorded separately in D51 collection after independent conditional draw',
                           'full_controller_replay_sha256': object_hash(transcript),
                           'pictures_replayed': len(transcript), 'metadata_rewritten': False}
            return {**donor, 'donor_certificate': certificate}
        return None

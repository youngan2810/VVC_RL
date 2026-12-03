"""Held-out Test30 evaluation. Invoked ONLY with separate explicit authorization.

No checkpoint selection, optimizer, training reward or policy update lives here.
The selected Validation checkpoint is immutable throughout all 150 operating pairs.
"""
__test__ = False  # Production entry points must never be auto-collected as tests.
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from .config import Profile, D4_STATE, GT_REWARD, RewardConfig, RATES, digest, atomic_json
from .d51 import SCHEMA, OptionPolicy, policy_hash, method_contract
from .d51_episode import Controller, object_hash
from .d51_test_data import prepared_test_clip, test_ground_truth, TEST_PROTOCOL
from .data import open_detector, DETECTOR_ID, validation_ap_prediction
from .episode import cache_identity
from .engine import NativeProcess, verify_decode, audit_trace
from .state import StateBuilder
from .metrics import coco_ap


def test_plan(*, authorized=False):
    if not authorized: raise PermissionError('Separate Test30 approval is required')
    from .locked.data import ASSETS, select_locked_ids
    lock = json.loads((ASSETS/'dataset_lock.json').read_text())
    ids = select_locked_ids(lock, 'test', 'mini')
    if len(ids) != 30: raise ValueError('Locked Test30 coverage differs')
    return [{'video': v, 'rate': r} for v in ids for r in RATES]


def _episode(run, method, video, rate, source, boxes, gt, anchor, policy):
    key = f'test_{method}_{video}_{rate}'
    folder = run.output/'test_episodes'/key
    identity = {'schema': 'd51-held-out-native/1', 'method': method, 'source': run.source,
                'contract': method_contract(), 'physical': cache_identity(source, run.profile, rate,
                    run.tools['encoder'], DETECTOR_ID, boxes, RewardConfig(GT_REWARD)),
                'decoder_sha256': digest(run.tools['decoder']), 'gt_sha256': gt['gt_sha256'],
                'protocol': TEST_PROTOCOL, 'policy_sha256': policy_hash(policy),
                'frozen_d4_model_sha256': run.d4_hash, 'price': run.prices[str(rate)],
                'environment': run.binding['environment']}
    if (folder/'SEAL.json').is_file():
        seal = json.loads((folder/'SEAL.json').read_text())
        for name, sha in seal.items():
            p = (folder/name).resolve()
            if not p.is_relative_to(folder.resolve()) or digest(p) != sha: raise ValueError('Test artifact changed')
        result = json.loads((folder/'result.json').read_text())
        if result['test_identity'] != identity: raise ValueError('Test resume identity changed')
        run.complete_encode(key, folder); return result
    run.begin_encode(key, 'test')
    control = Controller(policy, run.d4, deterministic=True, constant={'d4': 0, 'fixed': 1}.get(method))
    state = StateBuilder(source, boxes, 256, rate, run.prices[str(rate)], D4_STATE, RewardConfig(GT_REWARD))
    process = None; predictions, frames = [], []
    annotations = {f['poc']: f for f in gt['frames']}
    try:
        process = NativeProcess(run.tools['encoder'], source, folder, run.profile, rate, feedback=True)
        for k in range(256):
            obs = process.observation(); x, g = state.build(obs)
            delta = np.zeros(12, dtype=np.int64) if method == 'qpa' else control.action(k, x, g)
            out, recon = process.step(delta)
            if obs['poc'] in annotations:
                yuv8 = np.minimum(255, (recon.astype(np.uint32)+2) >> 2).astype(np.uint8)
                predictions.append({'image_id': annotations[obs['poc']]['image_id'],
                                    'boxes': validation_ap_prediction(run.detector, yuv8)})
            frames.append({'k': k, 'poc': obs['poc'], 'requested_delta': delta.tolist(),
                           'bits': out['bits'], 'bits_total': out['bits_total'], 'winning_qp': out['winning_qp'],
                           'state_sha256': hashlib.sha256(x.tobytes()+g.tobytes()).hexdigest()})
            state.advance(obs, delta, out)
            if (k+1)%32 == 0: print('D51_TEST_PICTURE', method, video, rate, k+1, flush=True)
        result = process.finish()
        if not verify_decode(folder, run.tools['decoder'], 256): raise ValueError('Independent Test decode failed')
        result['action_audit'] = audit_trace(folder)
        predictions.sort(key=lambda f: f['image_id'])
        ap = coco_ap(gt['frames'], predictions)
        result.update(test_identity=identity, identity=identity['physical'], split='test', rate=rate,
                      budget=state.budget, anchor_bits=result['bits'] if anchor is None else anchor['bits'],
                      test_ap={'protocol': TEST_PROTOCOL, 'gt_sha256': gt['gt_sha256'],
                               'ground_truth': gt['frames'], 'predictions': predictions, 'metrics': ap},
                      decisions=control.decisions, decoder_native_parity=True)
        atomic_json(folder/'result.json', result); atomic_json(folder/'pictures.json', frames)
        atomic_json(folder/'SEAL.json', {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob('*')
                    if p.is_file() and 'recon' not in p.relative_to(folder).parts and p.name != 'SEAL.json'})
        shutil.rmtree(folder/'recon')
        run.complete_encode(key, folder); run.save()
        return result
    finally:
        state.close()
        if process is not None: process.close()


def evaluate_test(run, *, authorized=False):
    if not authorized: raise PermissionError('Test30 not approved')
    selection = json.loads((run.output/'BEST_VALIDATION.json').read_text())
    if not run.progress['trained'] or selection['selected_update'] is None:
        raise ValueError('Finish training and preregistered Validation selection before Test')
    path = run.output/'checkpoints/best_validation.pt'
    selected = selection['selected_checkpoint']
    if digest(path) != selected['sha256']: raise ValueError('Selected Test checkpoint changed')
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    if (checkpoint.get('schema') != SCHEMA or checkpoint['contract'] != method_contract()
            or checkpoint['binding'] != run.binding):
        raise ValueError('Test checkpoint source/method changed')
    policy = OptionPolicy(); policy.load_state_dict(checkpoint['policy'])
    if policy_hash(policy) != selection['selected_policy_sha256']: raise ValueError('Test policy changed')
    before = policy_hash(policy)
    plan = test_plan(authorized=True)
    gt = test_ground_truth(run.cfg['input'], 256, authorized=True)
    run.catalog.check_available(('test',))
    if run.detector is None: run.detector = open_detector(run.cfg['tools'], run.cfg['device'])
    rows = {m: [] for m in ('qpa', 'd4', 'fixed', 'd51')}
    atomic_json(run.output/'TEST_PLAN.json', {'checkpoint': selected, 'pairs': plan, 'protocol': TEST_PROTOCOL,
                                             'selection_permitted': False, 'maximum_new_encodes': 600})
    for item in plan:
        video, rate = item['video'], item['rate']
        source, boxes, _ = prepared_test_clip(run.cfg['input'], run.output/'source_cache', video, 256,
                                             run.detector, authorized=True)
        anchor = None
        for method in rows:
            result = _episode(run, method, video, rate, source, boxes, gt[video], anchor, policy)
            if method == 'qpa': anchor = result
            rows[method].append({'video': video, 'result': result})
    if policy_hash(policy) != before: raise ValueError('Test changed policy')
    from .d51_run import report_rd
    report = report_rd(rows, [(i['video'], i['rate']) for i in plan], split='test', protocol=TEST_PROTOCOL)
    report.update(selected_checkpoint=selected, selection_permitted=False)
    atomic_json(run.output/'TEST30.json', report); run.save()
    return report

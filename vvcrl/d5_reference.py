"""Derived reference AP when the current inference runtime differs from D4.

No encoder call. Original sealed artifacts remain read-only. The caller decides
whether re-scoring is needed from exact detector/metric environment identities.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from .config import FB, atomic_json, digest
from .d5_episode import object_hash
from .data import validation_ap_prediction
from .metrics import coco_ap


def rescore(reference, decoder, detector, output, runtime):
    original = Path(reference['folder']); result = reference['result']
    identity = {'schema': 'd5-reference-rescore/1', 'parent_seal': reference['seal_sha256'],
                'decoder_sha256': digest(decoder), 'runtime': runtime}
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    key = object_hash(identity); saved = output/(key+'.json')
    if saved.exists():
        value = json.loads(saved.read_text())
        if value['identity'] != identity or object_hash(value['result']) != value['result_sha256']:
            raise ValueError('Derived reference AP identity/hash differs')
        return {**reference, 'result': value['result'], 'rescore_identity': identity}
    raw = output/(key+'.yuv')
    env = os.environ.copy()
    if os.name == 'nt' and Path('C:/msys64/ucrt64/bin').is_dir():
        env['PATH'] = 'C:/msys64/ucrt64/bin;'+env.get('PATH', '')
    try:
        with (output/(key+'.decoder.log')).open('wb') as log:
            subprocess.run([str(decoder), '-b', str(original/'stream.266'), '-o', str(raw), '--threads', '2'],
                           check=True, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=600)
        if raw.stat().st_size != 256*FB*2: raise ValueError('Reference decode size differs')
        pixels = np.memmap(raw, dtype='<u2', mode='r', shape=(256, FB))
        ap_key = 'training_ap' if result['split'] == 'train' else 'validation_ap'
        proof = result[ap_key]
        frames = {f['poc']: f for f in reference['frames']}
        predictions = []
        try:
            for gt in proof['ground_truth']:
                poc = gt['poc']; recon = pixels[poc]
                if hashlib.sha256(recon.tobytes()).hexdigest() != frames[poc]['reconstruction_sha256']:
                    raise ValueError('Decoded reference differs from sealed reconstruction')
                yuv8 = np.minimum(255, (recon.astype(np.uint32)+2) >> 2).astype(np.uint8)
                predictions.append({'image_id': gt['image_id'], 'boxes': validation_ap_prediction(detector, yuv8)})
        finally: pixels._mmap.close()
        predictions.sort(key=lambda p: p['image_id'])
        updated = deepcopy(result)
        updated[ap_key] = {**proof, 'predictions': predictions,
                           'metrics': coco_ap(proof['ground_truth'], predictions)}
        # These were rewards under the historical detector runtime, not fresh
        # D5 returns. Keep provenance separately; never expose them as current
        # training returns after replacing AP predictions.
        reward_fields = ('raw_return', 'scaled_return', 'clip_objective',
                         'task_utility', 'anchor_task_utility', 'gt_ap50_95', 'reward_identity_error')
        updated['historical_reward_fields'] = {k: updated.pop(k) for k in reward_fields if k in updated}
        updated['evaluation_reference_only'] = True
        # Only QPA is consumed as an anchor by new episodes. Other references
        # use their own updated AP proof in the pooled RD evaluator.
        if result.get('model_sha256') is None and result['anchor_bits'] == result['bits'] and result.get('requested_action_distribution', {}).get('0') == 1.:
            updated['anchor_'+ap_key] = updated[ap_key]
        atomic_json(saved, {'identity': identity, 'result': updated,
                           'result_sha256': object_hash(updated), 'encoder_executed': False})
        print('D5_REFERENCE_RESCORED_CURRENT_RUNTIME', result['split'], result['rate'], flush=True)
        return {**reference, 'result': updated, 'rescore_identity': identity}
    finally:
        if raw.exists(): raw.unlink()

"""Bounded D5.1 orchestration and CLI. All native experiment stages require opt-in.

Read-only inventory/dry-run is the default. Test split is never enumerated for
candidate selection. Completed D4 artifacts are read-only references.
"""
from dataclasses import asdict
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

from .config import (Profile, RATES, RewardConfig, GT_REWARD, D4_STATE, atomic_json,
                     canonical, digest, fingerprint, TRAINING_REWARD_PROTOCOL,
                     VALIDATION_SELECTION, FB)
from .d51 import (D51Config, SCHEMA, EPISODE_SCHEMA, OptionPolicy, Learner, make_schedule, method_contract,
                 load_frozen_d4, policy_hash, proposal, categorical,
                 save_checkpoint, load_checkpoint, features)
from .d51_episode import (Controller, run_episode, verified_episode, episode_identity,
                         object_hash)
from .data import (DETECTOR_ID, prepared_clip, open_detector,
                   training_ground_truth, validation_ground_truth, validation_ap_prediction)
from .episode import verified_result as _verified_result, cache_identity
from .locked.data import VideoCatalog, ASSETS, select_locked_ids
from .model import model_hash
from .metrics import bd_metrics, coco_ap
from .reward import bitrate_cap
from .d51 import conditional_proposal, conditional_sample, qpa_control_variate, policy_diagnostics
from .d51_evidence import Donors, exact_alias_certificate, frozen_d4_replay
from .artifacts import export_run

ROOT = Path(__file__).resolve().parents[1]
BEST30_FILE_SHA256 = '9be3a90bb07f3975d95d77ebbe82f7d7780c0d5a015464c943a368348722a0c3'


def source_binding(root, manifest_path, bundle_path, expected_bundle_sha256):
    root, manifest_path, bundle_path = map(Path, (root, manifest_path, bundle_path))
    if digest(bundle_path) != expected_bundle_sha256:
        raise ValueError('Source bundle SHA256 differs from launcher pin')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 'd51-source-bundle/1' or manifest.get('method') != method_contract():
        raise ValueError('D5.1 source bundle method differs')
    files = manifest['files']
    for name, expected in files.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError('Pinned D5.1 source bytes differ: '+name)
    for directory in ('vvcrl', 'native', 'vendor', 'scripts', 'tests'):
        for path in (root/directory).rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.json', '.cpp', '.h') and path.relative_to(root).as_posix() not in files:
                raise ValueError('Unbound functional source: '+str(path))
    if fingerprint(root) != manifest['functional_fingerprint']:
        raise ValueError('D5.1 functional fingerprint differs')
    return {'bundle_sha256': expected_bundle_sha256,
            'manifest_sha256': digest(manifest_path),
            'functional_fingerprint': manifest['functional_fingerprint'],
            'functional_commit': manifest['functional_commit']}


def read_config(path):
    cfg = json.loads(Path(path).read_text())
    required = {'donor_roots', 'input', 'tools', 'toolchain', 'd4_checkpoint', 'd4_checkpoint_sha256',
                'source_manifest', 'source_bundle', 'source_bundle_sha256', 'output',
                'reference_roots', 'max_new_encodes', 'device'}
    if set(cfg) != required:
        raise ValueError('D5.1 config fields differ: '+repr(sorted(set(cfg)^required)))
    if cfg['d4_checkpoint_sha256'] != BEST30_FILE_SHA256:
        raise ValueError('Expected the verified original D4 best30 file')
    if type(cfg['max_new_encodes']) is not int or cfg['max_new_encodes'] < 0:
        raise ValueError('Explicit nonnegative core encode ceiling required')
    if not isinstance(cfg['reference_roots'], list) or not isinstance(cfg['donor_roots'], list):
        raise ValueError('reference_roots must be a list of unpacked manifest roots')
    return cfg


def locked_plan():
    lock = json.loads((ASSETS/'dataset_lock.json').read_text())
    train = select_locked_ids(lock, 'train', 'mini')
    val = select_locked_ids(lock, 'val', 'mini')
    schedule = make_schedule(train)
    return {'schema': SCHEMA, 'seed': D51Config().seed, 'method': method_contract(),
            'train_pool': train, 'schedule': schedule,
            'validation': [{'video': v, 'rate': r} for v in val for r in RATES],
            'unconditional_selection': method_contract()['unconditional_selection'],
            'test_used': False, 'maximum_train_encodes': 48,
            'maximum_candidate_validation_encodes': 80,
            'checkpoint_selection': 'all-caps-pass; min-QPA-BD-rate-AP50:95; max-BD-mAP; earlier-update',
            'validation_timing': 'after-all-four-training-updates; frozen-checkpoints-1-2-3-4',
            'maximum_unconditional_encodes': 40, 'maximum_test_encodes': 150,
            'maximum_test_reference_encodes': 450, 'test_authorization': 'separate-future-approval-required'}


def load_toolchain(path, expected):
    path = Path(path)
    manifest = json.loads(path.read_text())
    if 'binding' in manifest and 'binary_sha256' in manifest['binding']:
        tools = {k: path.parent/k for k in ('encoder', 'decoder')}
    else:
        tools = {k: Path(manifest[k]) for k in ('encoder', 'decoder')}
        tools = {k: p if p.is_absolute() else path.parent/p for k, p in tools.items()}
    for name, p in tools.items():
        if not p.is_file() or digest(p) != expected[name]:
            raise ValueError('Native toolchain differs from frozen D4: '+name)
        if os.name != 'nt' and not os.access(p, os.X_OK):
            # Kaggle inputs are read-only. Never chmod or overwrite D4 input
            # artifacts; stage byte-identical executable copies in /tmp.
            import shutil, tempfile
            stage = Path(tempfile.gettempdir())/'vvc_rl_d51_native'
            stage.mkdir(exist_ok=True)
            target = stage/(name+'_'+expected[name])
            if not target.exists(): shutil.copyfile(p, target)
            if digest(target) != expected[name]: raise ValueError('Staged native binary differs')
            target.chmod(0o755); tools[name] = target
    return tools


def detector_tools_identity(tools):
    tools = Path(tools); repo = tools/'yolov5'
    head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if head != DETECTOR_ID['source'] or digest(tools/'yolov5n.pt') != DETECTOR_ID['weights']:
        raise ValueError('Detector source/weights differ from the locked baseline')
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('Tracked YOLO source modified')
    return {'source': head, 'weights_sha256': digest(tools/'yolov5n.pt')}


class References:
    """Index metadata, verify only relevant Train/Val sealed episodes on demand."""
    def __init__(self, roots, frozen_hash, binary_identity, frozen_model=None):
        self.entries = []
        self._verified = {}
        self._map_verified = set()
        self.frozen_hash = frozen_hash
        self.binary_identity = binary_identity
        self.frozen_model = frozen_model
        self.roots = []
        for root in map(Path, roots):
            binding = root/'TRAIN_BINDING.json'
            if not binding.exists(): binding = root/'BINDING.json'
            if not binding.exists():
                raise ValueError('Reference root needs its original binding: '+str(root))
            bind = json.loads(binding.read_text())
            if bind.get('binary_sha256', {}).get('decoder') != binary_identity['decoder']:
                raise ValueError('Reference decoder identity differs')
            self.roots.append({'binding_sha256': digest(binding), 'binding': bind})
            # Only Train/Validation roots are supported. No test output reader.
            for path in sorted(root.rglob('result.json')):
                if any('test' in part.lower() for part in path.relative_to(root).parts): continue
                if not (path.parent/'SEAL.json').is_file(): continue
                r = json.loads(path.read_text())
                if r.get('split') not in ('train', 'val'): continue
                ap = r.get('training_ap' if r['split'] == 'train' else 'validation_ap')
                if not ap or not ap.get('ground_truth'): continue
                video_ids = {f['video_id'] for f in ap['ground_truth']}
                if len(video_ids) != 1: continue
                video = next(iter(video_ids))
                if r.get('model_sha256') == frozen_hash and r.get('deterministic') is True:
                    method = 'd4'
                elif r.get('model_sha256') is None and r.get('requested_action_distribution', {}).get('0') == 1.:
                    method = 'qpa'
                elif r.get('model_sha256') is None:
                    method = 'fixed'
                elif r.get('deterministic') is True:
                    # A historical actor is not the frozen D4 reference, but
                    # its stream can represent fixed01 IF every executed map
                    # is proved equal. Never select this cache by AP or bits.
                    method = 'fixed_candidate'
                else: continue
                self.entries.append({'video': video, 'rate': r['rate'], 'split': r['split'],
                                     'method': method, 'folder': path.parent, 'result': r,
                                     'environment': bind.get('environment', {}),
                                     'metric_environment': bind.get('metric_environment', {})})

    def find(self, method, video, rate, split, physical, gt, price):
        for entry in self.entries:
            if (entry['video'], entry['rate'], entry['split']) != (video, rate, split): continue
            if entry['method'] != method and not (method == 'fixed' and entry['method'] in ('d4', 'fixed_candidate')): continue
            r = entry['result']
            if r['identity'] != physical: continue
            ap_key = 'training_ap' if split == 'train' else 'validation_ap'
            ap = r[ap_key]
            if any(ap.get(k) != gt[v] for k, v in (('protocol', 'protocol'), ('gt_sha256', 'gt_sha256'), ('ground_truth', 'frames'))): continue
            if method == 'd4' and r.get('reward_price') != price: continue
            key = str(entry['folder'])
            if key not in self._verified:
                print('D51_VERIFY_REFERENCE', entry['folder'].name, flush=True)
                self._verified[key] = _verified_result(entry['folder'])
            r = self._verified[key]
            frames = json.loads((entry['folder']/'frames.json').read_text())
            map_key = (str(entry['folder']), method)
            if method == 'fixed' and map_key not in self._map_verified:
                from .controls import roi_pair_action
                if not all(f['requested_delta'] == roi_pair_action(f['source_boxes'], 0, 1).tolist() for f in frames): continue
            elif method == 'qpa' and not all(not any(f['requested_delta']) for f in frames):
                continue
            if method == 'd4' and self.frozen_model is not None and map_key not in self._map_verified:
                with np.load(entry['folder']/'rollout.npz', allow_pickle=False) as data:
                    if not all(np.array_equal(self.frozen_model.act(x, g, deterministic=True)['actions']-2,
                                               f['requested_delta'])
                               for x, g, f in zip(data['x'], data['g'], frames)):
                        continue  # Current inference must reproduce cached D4 actions.
            self._map_verified.add(map_key)
            return {'result': r, 'frames': frames, 'folder': str(entry['folder']),
                    'seal_sha256': digest(entry['folder']/'SEAL.json'),
                    'environment': entry['environment'], 'metric_environment': entry['metric_environment'],
                    'reuse_proof': 'all256maps-equal-fixed01' if method == 'fixed' else 'sealed-exact-identity'}
        return None


def report_rd(method_rows, expected_pairs, *, split='val', protocol=VALIDATION_SELECTION):
    """Pooled AP and real bits, explicit anchor labels and both overlap domains."""
    methods = {}; gt_by_video = {}
    expected_pairs = list(expected_pairs)
    videos = {v for v, _ in expected_pairs}
    if len(videos) != (4 if split == 'val' else 30) or set(expected_pairs) != {(v, r) for v in videos for r in RATES}:
        raise ValueError('D5.1 RD requires the complete locked four-video/five-rate grid')
    for name, rows in method_rows.items():
        if {(x['video'], x['result']['rate']) for x in rows} != set(expected_pairs) or len(rows) != len(expected_pairs):
            raise ValueError('Incomplete or duplicate RD grid: '+name)
        points, caps = [], []
        for row in rows:
            r = row['result']
            if r['split'] != split: raise ValueError('RD report accepts Validation only')
            proof = r['validation_ap' if split == 'val' else 'test_ap']
            if (proof['protocol'] != protocol
                    or object_hash(proof['ground_truth']) != proof['gt_sha256']
                    or {f['video_id'] for f in proof['ground_truth']} != {row['video']}):
                raise ValueError('RD GT/AP protocol/video differs')
            if row['video'] in gt_by_video and gt_by_video[row['video']] != proof['ground_truth']:
                raise ValueError('GT coverage differs across methods/rates')
            gt_by_video[row['video']] = proof['ground_truth']
            caps.append({'video': row['video'], 'rate': r['rate'], 'bits': r['bits'],
                         'cap_bits': bitrate_cap(r['budget'], r['anchor_bits'], RewardConfig(GT_REWARD)),
                         'within_cap': r['bits'] <= bitrate_cap(r['budget'], r['anchor_bits'], RewardConfig(GT_REWARD))})
        for rate in RATES:
            current = [r['result'] for r in rows if r['result']['rate'] == rate]
            gt = sum([r['validation_ap' if split == 'val' else 'test_ap']['ground_truth'] for r in current], [])
            pred = sum([r['validation_ap' if split == 'val' else 'test_ap']['predictions'] for r in current], [])
            duration = sum(r['identity']['profile']['frames']/r['identity']['profile']['fps'] for r in current)
            for r in current:
                if not np.isclose(r['actual_kbps'], r['bits']/ (r['identity']['profile']['frames']/r['identity']['profile']['fps'])/1000, atol=1e-8, rtol=0):
                    raise ValueError('Actual bitrate/duration mismatch')
            points.append({'target_kbps': rate, 'actual_kbps': sum(r['bits'] for r in current)/duration/1000,
                           **coco_ap(gt, pred)})
        methods[name] = {'points': points, 'caps': caps, 'all_caps_pass': all(c['within_cap'] for c in caps)}
    comparisons = {}
    for name in methods:
        if name == 'd51': continue
        comparison = {'anchor': name, 'candidate': 'd51'}
        for metric in ('ap50', 'ap50_95'):
            a = [(p['actual_kbps'], p[metric]) for p in methods[name]['points']]
            b = [(p['actual_kbps'], p[metric]) for p in methods['d51']['points']]
            bd = bd_metrics(a, b)
            from .metrics import frontier
            af, bf = frontier(a), frontier(b)
            aq = [max(af[0][1], bf[0][1]), min(af[-1][1], bf[-1][1])] if af and bf else None
            ar = [max(af[0][0], bf[0][0]), min(af[-1][0], bf[-1][0])] if af and bf else None
            bd['ap_integration_domain'] = aq if aq and aq[1] > aq[0] else None
            bd['bitrate_integration_domain_kbps'] = ar if ar and ar[1] > ar[0] else None
            comparison[metric] = bd
        comparisons[name] = comparison
    eligible = methods['d51']['all_caps_pass'] and all(
        c['ap50_95']['bd_rate_percent'] is not None and c['ap50_95']['bd_rate_percent'] < 0
        and c['ap50_95']['bd_ap_pp'] is not None and c['ap50_95']['bd_ap_pp'] > 0 for c in comparisons.values())
    return {'schema': SCHEMA, 'methods': methods, 'comparisons': comparisons,
            'eligible_for_unconditional': eligible, 'adaptation_proven': False,
            'test_used': split == 'test', 'interpretation': 'Mini Validation screening; not independent generalization or final research acceptance.'}


def select_checkpoint(reports):
    """Preregistered cap-feasible Validation ranking; no Train/Test metric selection."""
    if len(reports) != 4 or {r['update'] for r in reports} != {1, 2, 3, 4}:
        raise ValueError('Checkpoint selection requires all four Validation reports')
    ranked = []
    for r in reports:
        bd = r['comparisons']['qpa']['ap50_95']
        rate, ap = bd['bd_rate_percent'], bd['bd_ap_pp']
        eligible = (r['methods']['d51']['all_caps_pass'] and rate is not None and ap is not None
                    and np.isfinite(rate) and np.isfinite(ap))
        ranked.append({'update': r['update'], 'eligible': bool(eligible),
                       'bd_rate_percent': rate, 'bd_ap_pp': ap,
                       'checkpoint': r['checkpoint'], 'policy_sha256': r['policy_sha256']})
    valid = [r for r in ranked if r['eligible']]
    best = min(valid, key=lambda r: (r['bd_rate_percent'], -r['bd_ap_pp'], r['update'])) if valid else None
    return {'schema': 'd51-best-validation/1', 'rule': locked_plan()['checkpoint_selection'],
            'selected_update': best['update'] if best else None,
            'selected_checkpoint': best['checkpoint'] if best else None,
            'selected_policy_sha256': best['policy_sha256'] if best else None,
            'candidates': ranked, 'test_used': False,
            'improvement_over_qpa': bool(best and best['bd_rate_percent'] < 0 and best['bd_ap_pp'] > 0)}


class Run:
    def __init__(self, cfg, *, resume=False):
        D51Config().validate()
        self.cfg = cfg; self.output = Path(cfg['output']); self.profile = Profile()
        self.source = source_binding(ROOT, cfg['source_manifest'], cfg['source_bundle'], cfg['source_bundle_sha256'])
        self.d4, self.prices = load_frozen_d4(cfg['d4_checkpoint'], cfg['d4_checkpoint_sha256'])
        self.d4_hash = model_hash(self.d4)
        checkpoint = torch.load(cfg['d4_checkpoint'], map_location='cpu', weights_only=True)
        self.tools = load_toolchain(cfg['toolchain'], checkpoint['binding']['binary_sha256'])
        detector_tools = detector_tools_identity(cfg['tools'])
        if importlib.metadata.version('pycocotools') != '2.0.11':
            raise ValueError('D5.1 uses pycocotools==2.0.11')
        self.catalog = VideoCatalog(cfg['input'], mode='mini', seed=20261111)
        self.catalog.check_available(('train', 'val'))
        self.plan = locked_plan()
        self.train_gt = training_ground_truth(cfg['input'], 256)
        self.val_gt = validation_ground_truth(cfg['input'], 256)
        self.refs = References(cfg['reference_roots'], self.d4_hash, checkpoint['binding']['binary_sha256'], self.d4)
        # Same flags as FrozenDetector, set BEFORE recording resume identity.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Environment is part of exact resume binding; reference physics may be
        # reused across the historically recorded environment after validation.
        self.binding = {'schema': SCHEMA, 'source': self.source, 'method': method_contract(),
                        'plan': self.plan, 'prices': self.prices, 'd4_file_sha256': cfg['d4_checkpoint_sha256'],
                        'd4_model_sha256': self.d4_hash, 'binary_sha256': checkpoint['binding']['binary_sha256'],
                        'dataset_lock_sha256': digest(ASSETS/'dataset_lock.json'), 'detector': DETECTOR_ID,
                        'detector_tools': detector_tools,
                        'gt_train': {k: v['gt_sha256'] for k, v in self.train_gt.items()},
                        'gt_val': {k: v['gt_sha256'] for k, v in self.val_gt.items()},
                        'profile': asdict(self.profile), 'reference_bindings': self.refs.roots,
                        'environment': {'python': platform.python_version(), 'torch': str(torch.__version__),
                                        'numpy': np.__version__, 'scipy': importlib.metadata.version('scipy'),
                                        'pycocotools': importlib.metadata.version('pycocotools'),
                                        'detector_backend': {'device': cfg['device'], 'cuda': torch.version.cuda,
                                            'gpu': torch.cuda.get_device_name(cfg['device']) if cfg['device'].startswith('cuda') else None,
                                            'cudnn': torch.backends.cudnn.version(),
                                            'allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                                            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                                            'cudnn_deterministic': torch.backends.cudnn.deterministic,
                                            'cudnn_benchmark': torch.backends.cudnn.benchmark}},
                        'encode_ceiling': cfg['max_new_encodes'], 'device': cfg['device']}
        self.donors = Donors(cfg['donor_roots'])
        self.binding['donors'] = self.donors.binding
        self.policy = OptionPolicy(); self.learner = Learner(self.policy)
        self.rng = np.random.default_rng(D51Config().seed)
        if resume:
            if not self.output.is_dir(): raise ValueError('Missing resume directory')
            self.progress = load_checkpoint(self.output/'checkpoints', self.learner, self.binding, self.rng)
            if json.loads((self.output/'RUN_BINDING.json').read_text()) != self.binding:
                raise ValueError('Run manifest differs from checkpoint')
        else:
            self.output.mkdir(parents=True, exist_ok=False)
            atomic_json(self.output/'RUN_BINDING.json', self.binding)
            atomic_json(self.output/'LOCKED_PLAN.json', self.plan)
            self.progress = {'updates': 0, 'trained': False}
            save_checkpoint(self.output/'checkpoints', self.learner, self.binding, self.progress, self.rng)
        self.detector = None
        self._d4_replay_cache = {}

    def close(self):
        if self.detector is not None: self.detector.close(); self.detector = None

    def save(self, export=True):
        save_checkpoint(self.output/'checkpoints', self.learner, self.binding, self.progress, self.rng)
        if export: export_run(self.output, self.output.parent/(self.output.name+'_SAFE.zip'))

    def record_reuse(self, key, proof):
        path = self.output/'CACHE_USES.json'
        uses = json.loads(path.read_text()) if path.exists() else {}
        if key in uses and uses[key] != proof:
            raise ValueError('Resume cache provenance changed: '+key)
        uses[key] = proof
        atomic_json(path, uses)

    def begin_encode(self, key, category):
        ledger_path = self.output/'ENCODES.json'
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
        if any(e['key'] == key for e in ledger):
            raise RuntimeError('An incomplete native attempt exists; preserve it and reconcile budget explicitly: '+key)
        # Core, conditional controls and separately authorized Test have separate
        # accounting. Optional stages cannot borrow one another's remaining budget.
        core_count = sum(e['category'] not in ('unconditional', 'test') for e in ledger)
        ceiling = self.cfg['max_new_encodes']
        if category == 'test':
            if sum(e['category'] == 'test' for e in ledger) >= 600: raise RuntimeError('Test ceiling exhausted')
        elif category == 'unconditional':
            if sum(e['category'] == 'unconditional' for e in ledger) >= 40: raise RuntimeError('Control ceiling exhausted')
        if category not in ('test', 'unconditional') and core_count >= ceiling:
            raise RuntimeError('Native encode ceiling exhausted, including references/failed attempts')
        if category == 'train' and sum(e['category'] == 'train' for e in ledger) >= 48:
            raise RuntimeError('D5.1 Train16 ceiling is 48 native attempts')
        if category in ('d51', 'unconditional') and sum(e['category'] == category for e in ledger) >= (80 if category == 'd51' else 40):
            raise RuntimeError('D5.1 evaluation ceiling exhausted')
        ledger.append({'key': key, 'category': category, 'status': 'reserved-before-native-launch'})
        atomic_json(ledger_path, ledger)
        # Write-ahead reservation must survive restoring ONLY the SAFE archive.
        # A hard interruption cannot erase a possibly launched native attempt
        # and silently authorize another one outside the original budget.
        self.save()

    def complete_encode(self, key, folder):
        path = self.output/'ENCODES.json'; ledger = json.loads(path.read_text())
        row = next(e for e in ledger if e['key'] == key)
        row.update(status='sealed', episode_seal_sha256=digest(Path(folder)/'SEAL.json'))
        atomic_json(path, ledger)

    def context(self, video, rate, split):
        if self.detector is None: self.detector = open_detector(self.cfg['tools'], self.cfg['device'])
        self.seed_source_cache(video, split)
        source, boxes, _ = prepared_clip(self.cfg['input'], self.output/'source_cache', video, 256, self.detector, split)
        gt = (self.train_gt if split == 'train' else self.val_gt)[video]
        physical = cache_identity(source, self.profile, rate, self.tools['encoder'], DETECTOR_ID, boxes, RewardConfig(GT_REWARD))
        return source, boxes, gt, physical

    def seed_source_cache(self, video, split):
        """Reuse genuine source detector cues after recreating exact source pixels.

        This preserves the D4 semantic input for all methods across framework
        versions. No GT or decoded/future outcome enters the source boxes.
        """
        source = self.catalog.source(video)
        contract = {'video': video, 'split': split, 'mov': digest(source), 'frames': 256,
                    'start': 0, 'detector': DETECTOR_ID, 'preprocessing': self.catalog.lock['preprocessing']}
        key = object_hash(contract); folder = self.output/'source_cache'/key
        if (folder/'cache.json').exists(): return
        for entry in self.refs.entries:
            if entry['video'] != video or entry['split'] != split: continue
            key = str(entry['folder'])
            if key not in self.refs._verified:
                print('D51_VERIFY_REFERENCE', entry['folder'].name, flush=True)
                self.refs._verified[key] = _verified_result(entry['folder'])
            r = self.refs._verified[key]
            if r['identity'].get('detector') != DETECTOR_ID: continue
            rows = json.loads((entry['folder']/'frames.json').read_text())
            if len(rows) != 256 or {f['poc'] for f in rows} != set(range(256)): continue
            boxes = [f['source_boxes'] for f in sorted(rows, key=lambda f: f['poc'])]
            if object_hash(boxes) != r['identity']['source_teacher_sha256']:
                raise ValueError('Cached source detector boxes differ from physical identity')
            folder.mkdir(parents=True, exist_ok=True); pixels = folder/'source.yuv'
            if self.catalog.prepare(video, pixels, 256) != 256:
                raise ValueError('Source clip shorter than the locked 256 pictures')
            if digest(pixels) != r['identity']['source_pixel_sha256']:
                raise ValueError('Recreated source pixels differ from D4; cache cannot be reused')
            atomic_json(folder/'boxes.json', boxes)
            atomic_json(folder/'cache.json', {'contract': contract, 'video': video, 'split': split,
                        'source_sha256': digest(pixels), 'boxes_sha256': digest(folder/'boxes.json'),
                        'frames': 256, 'detector': DETECTOR_ID,
                        'source_cue_provenance': {'episode_seal_sha256': digest(entry['folder']/'SEAL.json'),
                                                  'recreated_pixels_verified': True}})
            return

    def current_reference(self, reference):
        """Re-score cached streams if detector/metric runtime differs, no encode.

        Original files are immutable. Derived AP is bound to parent seal and
        current runtime/source. This does not pretend historical GPU predictions
        are byte-identical across PyTorch versions.
        """
        env = self.binding['environment']
        same = all(reference['environment'].get(k) == env[k] for k in ('python', 'torch', 'numpy', 'detector_backend'))
        same &= all(reference['metric_environment'].get(k) == env[k] for k in ('scipy', 'pycocotools'))
        if same: return reference
        from .d5_reference import rescore
        return rescore(reference, self.tools['decoder'], self.detector,
                       self.output/'rescored_references', {'environment': env, 'source': self.source})

    def reference(self, method, video, rate, split, context):
        source, boxes, gt, physical = context; price = self.prices[str(rate)]
        reference = self.refs.find(method, video, rate, split, physical, gt, price)
        if reference is None and method == 'fixed':
            reference = self.donors.find_fixed(physical, gt, boxes)
        if reference is not None and method == 'd4':
            proof = self.current_d4_replay(reference, context)
            if proof is None:
                print('D51_D4_REFERENCE_NOT_EQUIVALENT_ON_CURRENT_STATES', video, rate, flush=True)
                reference = None
            else:
                atomic_json(self.output/'d4_reference_replay'/f'{video}_{rate}.json', proof)
        if reference is not None:
            print('D5.1_REFERENCE_REUSED', method, video, rate, flush=True)
            current = self.current_reference(reference)
            self.record_reuse(f'reference_{split}_{video}_{rate}_{method}',
                              {'kind': 'reference', 'parent_seal_sha256': reference['seal_sha256'],
                               'result_sha256': object_hash(current['result']), 'native_encode_performed': False})
            return current
        key = f'reference_{split}_{video}_{rate}_{method}'
        folder = self.output/'references'/key
        if method == 'qpa':
            cached = _verified_result(folder)
            if cached is not None:
                if cached['identity'] != physical or cached['split'] != split or cached['model_sha256'] is not None:
                    raise ValueError('Local QPA reference identity differs')
                return {'result': cached, 'frames': json.loads((folder/'frames.json').read_text()), 'folder': str(folder)}
            from .episode import run_episode as d4_episode
            self.begin_encode(key, 'reference')
            result, _ = d4_episode(encoder=self.tools['encoder'], decoder=self.tools['decoder'], source=source,
                                  boxes=boxes, detector=self.detector, detector_identity=DETECTOR_ID,
                                  profile=self.profile, rate=rate, folder=folder, price=price,
                                  deterministic=True, split=split, reward_config=RewardConfig(GT_REWARD),
                                  **({'training_gt': gt} if split == 'train' else {'validation_gt': gt}))
            self.complete_encode(key, folder); self.save()
            return {'result': result, 'frames': json.loads((folder/'frames.json').read_text()), 'folder': str(folder)}
        anchor = self.reference('qpa', video, rate, split, context)
        option = 0 if method == 'd4' else 1
        return self.episode(key, 'reference', video, rate, split, context, anchor,
                            Controller(OptionPolicy(), self.d4, deterministic=True, constant=option))

    def episode(self, key, category, video, rate, split, context, anchor, controller):
        source, boxes, gt, _ = context
        folder = self.output/'episodes'/key
        expected = episode_identity(encoder=self.tools['encoder'], decoder=self.tools['decoder'], source=source,
                                    boxes=boxes, detector_identity=DETECTOR_ID, profile=self.profile, rate=rate,
                                    split=split, gt=gt, price=self.prices[str(rate)], controller=controller,
                                    source_binding=self.source)
        cached = verified_episode(folder, expected)
        if cached is not None:
            # A crash after sealing but before ledger/checkpoint publication is
            # recoverable without another native attempt.
            self.complete_encode(key, folder)
            return cached
        donor = self.donors.find(expected, controller, context, anchor, self.binding) if category in ('train', 'reference') else None
        if donor is not None:
            atomic_json(self.output/'donor_imports'/(key+'.json'), donor['donor_certificate'])
            self.record_reuse(key, {'kind': 'donor', 'certificate_sha256': object_hash(donor['donor_certificate']),
                                    'native_encode_performed': False})
            return donor
        self.begin_encode(key, category)
        result = run_episode(encoder=self.tools['encoder'], decoder=self.tools['decoder'], source=source,
                             boxes=boxes, detector=self.detector, detector_identity=DETECTOR_ID,
                             profile=self.profile, rate=rate, folder=folder, gt=gt, anchor=anchor['result'],
                             price=self.prices[str(rate)], controller=controller, split=split,
                             source_binding=self.source)
        self.complete_encode(key, folder); self.save()
        return result

    def train(self):
        if self.progress['trained']: return
        for iteration in range(self.progress['updates'], D51Config().updates):
            bases, branch_records, controls = [], [], []
            incumbent = policy_hash(self.policy)
            for i, item in enumerate(self.plan['schedule'][iteration*4:(iteration+1)*4]):
                video, rate, plan = item['video'], item['rate'], item['plan']
                print('D51_COLLECTION', iteration+1, i+1, video, rate, flush=True)
                context = self.context(video, rate, 'train')
                anchor = self.reference('qpa', video, rate, 'train', context)
                controls.append(qpa_control_variate(anchor, self.prices[str(rate)]))
                base = self.episode(f'train_u{iteration}_c{i}_base', 'train', video, rate, 'train', context, anchor,
                                    Controller(self.policy, self.d4, tape=plan['tape']))
                bases.append(base)
                for j, t in enumerate(plan['contexts']):
                    decision = base['result']['decisions'][t]
                    distribution = conditional_proposal(decision['probabilities'], decision['option'])
                    uniform = plan['proposal_uniforms'][j]
                    alternative = conditional_sample(distribution, decision['option'], uniform)
                    certificate = exact_alias_certificate(base, t, alternative, context,
                                                          self.policy, self.d4, self.prices[str(rate)])
                    if certificate is not None:
                        branch = base
                        atomic_json(self.output/'aliases'/f'u{iteration}_c{i}_t{t}.json', certificate)
                        self.record_reuse(f'alias_u{iteration}_c{i}_t{t}',
                                          {'kind': 'exact-alias', 'certificate_sha256': object_hash(certificate),
                                           'native_encode_performed': False})
                    else:
                        branch = self.episode(f'train_u{iteration}_c{i}_branch{j}', 'train', video, rate, 'train', context, anchor,
                                              Controller(self.policy, self.d4, tape=plan['tape'], base=base,
                                                         intervention=(t, alternative)))
                    br = branch['result']; b = base['result']
                    branch_records.append({'base_index': i, 'decision_index': t, 'alternative': alternative,
                        'baseline_option': decision['option'], 'base_identity': b['episode_identity'],
                        'continuation_sha256': incumbent, 'proposal_uniform': uniform,
                        'conditional_proposal': distribution.tolist(),
                        'q0': proposal(decision['probabilities']).tolist(),
                        'proposal_probability': float(distribution[alternative]),
                        'incumbent_importance_ratio': decision['probabilities'][alternative]/distribution[alternative],
                        'scaled_return': br['scaled_return'], 'contrast': br['scaled_return']-b['scaled_return'],
                        'result_folder': branch['folder'], 'alias_certificate': certificate,
                        'donor_certificate': branch.get('donor_certificate'),
                        'outcome': {'ap': br['training_ap']['metrics'], 'bits': br['bits'],
                                    'actual_kbps': br['actual_kbps'], 'objective': br['clip_objective']}})
                    # Persist the actual draw/alias/donor provenance before updating.
                    atomic_json(self.output/'collection'/f'update_{iteration+1}.json',
                                {'incumbent': incumbent, 'branches': branch_records,
                                 'base_folders': [b['folder'] for b in bases], 'qpa_controls': controls})
            if policy_hash(self.policy) != incumbent: raise ValueError('Incumbent changed during collection')
            report = self.learner.update(bases, branch_records, controls)
            atomic_json(self.output/f'UPDATE_{iteration+1}.json', {'report': report, 'branches': branch_records})
            self.progress.update(updates=iteration+1, trained=iteration+1 == D51Config().updates)
            snapshot = save_checkpoint(self.output/'snapshots'/f'update_{iteration+1}',
                                       self.learner, self.binding, self.progress, self.rng)
            self.progress.setdefault('snapshots', {})[str(iteration+1)] = {
                'file': snapshot.relative_to(self.output).as_posix(), 'sha256': digest(snapshot),
                'policy_sha256': policy_hash(self.policy)}
            self.save()
            print('D51_UPDATE_COMPLETE', iteration+1, report['status'], flush=True)

    def current_d4_replay(self, reference, context):
        key = (str(Path(reference['folder']).resolve()), digest(Path(reference['folder'])/'SEAL.json'),
               object_hash(context[3]), self.prices[str(reference['result']['rate'])])
        if key not in self._d4_replay_cache:
            self._d4_replay_cache[key] = frozen_d4_replay(reference, context, self.d4, key[-1])
        return self._d4_replay_cache[key]

    def all_o0_on_reference(self, reference, context):
        proof = self.current_d4_replay(reference, context)
        if proof is None: return False
        phi = np.asarray(proof['current_phi'])
        return phi.shape == (32, 15) and bool((self.policy.probabilities(phi).argmax(-1) == 0).all())

    def evaluate(self, unconditional=False):
        """Evaluate immutable checkpoints only after training; never alter training state."""
        if not self.progress['trained']: raise ValueError('Complete all four Train16 updates before Validation')
        snapshots = self.progress.get('snapshots', {})
        if set(snapshots) != {'1', '2', '3', '4'}:
            raise ValueError('Missing one or more immutable update checkpoints')
        training_policy = self.policy
        reports = []
        try:
            for update in range(1, 5):
                snapshot = snapshots[str(update)]
                path = (self.output/snapshot['file']).resolve()
                if not path.is_relative_to(self.output.resolve()) or digest(path) != snapshot['sha256']:
                    raise ValueError('Validation checkpoint file/hash mismatch')
                checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                if (checkpoint.get('schema') != SCHEMA or checkpoint['binding'] != self.binding
                        or checkpoint['contract'] != method_contract()):
                    raise ValueError('Validation checkpoint source/method binding differs')
                candidate = OptionPolicy(); candidate.load_state_dict(checkpoint['policy'])
                candidate.validate_contract()
                if policy_hash(candidate) != snapshot['policy_sha256'] or checkpoint['progress']['updates'] != update:
                    raise ValueError('Validation checkpoint update/policy mismatch')
                self.policy = candidate
                report_path = self.output/'validations'/f'update_{update}.json'
                if report_path.exists():
                    report = json.loads(report_path.read_text())
                    if (report['checkpoint'] != snapshot or report['source'] != self.source
                            or report['policy_sha256'] != policy_hash(candidate)):
                        raise ValueError('Cached Validation checkpoint/source differs')
                else:
                    report = self._evaluate_policy()
                    report.update(update=update, checkpoint=snapshot, source=self.source)
                    atomic_json(report_path, report)
                    self.save()
                reports.append(report)
                print('D5.1_CHECKPOINT_VALIDATED', update, report['comparisons']['qpa']['ap50_95'], flush=True)
            selection = select_checkpoint(reports)
            atomic_json(self.output/'CHECKPOINT_SELECTION.json', selection)
            if selection['selected_update'] is None:
                print('D5.1_NO_CAP_FEASIBLE_CHECKPOINT', flush=True)
                return selection
            best = next(r for r in reports if r['update'] == selection['selected_update'])
            # Explicit best pointer; training LATEST remains the final training state.
            best_file = self.output/'checkpoints/best_validation.pt'
            temporary = best_file.with_suffix('.tmp')
            temporary.write_bytes((self.output/best['checkpoint']['file']).read_bytes())
            temporary.replace(best_file)
            if digest(best_file) != best['checkpoint']['sha256']:
                raise ValueError('Selected checkpoint export hash differs')
            atomic_json(self.output/'BEST_VALIDATION.json', selection)
            atomic_json(self.output/'VALIDATION.json', best)
            if unconditional:
                self.policy.load_state_dict(torch.load(self.output/best['checkpoint']['file'],
                                                      map_location='cpu', weights_only=True)['policy'])
                return self._evaluate_policy(unconditional=True)
            return selection
        finally:
            self.policy = training_policy
            self.save()

    def _evaluate_policy(self, unconditional=False):
        if unconditional:
            path = self.output/'VALIDATION.json'
            if not path.exists() or not json.loads(path.read_text())['eligible_for_unconditional']:
                raise ValueError('Unconditional stage requires candidate to pass the initial RD gate')
        rows = {name: [] for name in ('qpa', 'd4', 'fixed', 'd51')}
        if unconditional:
            rows['unconditional2'] = []; rows['unconditional3'] = []
        for item in self.plan['validation']:
            video, rate = item['video'], item['rate']; context = self.context(video, rate, 'val')
            refs = {name: self.reference(name, video, rate, 'val', context) for name in ('qpa', 'd4', 'fixed')}
            for name, ref in refs.items(): rows[name].append({'video': video, 'result': ref['result']})
            if self.all_o0_on_reference(refs['d4'], context):
                candidate = refs['d4']
                replay_proof = self.current_d4_replay(refs['d4'], context)
                atomic_json(self.output/'validation_reuse'/policy_hash(self.policy)/f'{video}_{rate}.json',
                            {'schema': 'd51-o0-equivalence/1', 'policy_sha256': policy_hash(self.policy),
                             'frozen_d4_model_sha256': self.d4_hash, 'source': self.source,
                             'reference_bitstream_sha256': candidate['result']['bitstream_sha256'],
                             'current_state_replay': replay_proof,
                             'policy_diagnostics': policy_diagnostics(self.policy, replay_proof['current_phi']),
                             'all_32_argmax_options_o0': True, 'native_encode_performed': False})
                print('D5.1_O0_EQUIVALENT_REUSED', video, rate, flush=True)
            else:
                candidate = self.episode(f'val_{policy_hash(self.policy)}_{video}_{rate}_d51', 'd51', video, rate, 'val', context, refs['qpa'],
                                         Controller(self.policy, self.d4, deterministic=True))
            rows['d51'].append({'video': video, 'result': candidate['result']})
            if unconditional:
                for option in (2, 3):
                    control = self.episode(f'val_{video}_{rate}_unconditional{option}', 'unconditional', video, rate, 'val', context,
                                           refs['qpa'], Controller(self.policy, self.d4, deterministic=True, constant=option))
                    rows[f'unconditional{option}'].append({'video': video, 'result': control['result']})
        report = report_rd(rows, [(i['video'], i['rate']) for i in self.plan['validation']])
        report.update(policy_sha256=policy_hash(self.policy), unconditional_options=[2, 3] if unconditional else [])
        if unconditional: atomic_json(self.output/'UNCONDITIONAL.json', report)
        self.save()
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--inventory', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--authorize-test', action='store_true')
    parser.add_argument('--unconditional', action='store_true')
    parser.add_argument('--authorize-training', action='store_true')
    parser.add_argument('--authorize-validation', action='store_true')
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps(locked_plan(), indent=2)); return
    if not args.config: parser.error('--config required except for --dry-run')
    if args.train and not args.authorize_training: parser.error('Training requires explicit --authorize-training')
    if (args.validate or args.unconditional) and not args.authorize_validation: parser.error('Validation requires explicit --authorize-validation')
    if not any((args.inventory, args.train, args.validate, args.unconditional, args.test)):
        parser.error('Select read-only --inventory or an explicitly authorized stage')
    if args.test and (not args.authorize_test or args.train or args.validate or args.unconditional or args.inventory):
        parser.error('Test requires separate explicit --authorize-test after checkpoint selection')
    cfg = read_config(args.config)
    torch.set_num_threads(1)
    if args.inventory:
        return inventory(cfg)
    run = Run(cfg, resume=args.resume)
    try:
        if args.test:
            from .d51_test import evaluate_test
            evaluate_test(run, authorized=args.authorize_test)
        if args.train: run.train()
        if args.validate: run.evaluate()
        if args.unconditional: run.evaluate(unconditional=True)
    finally:
        run.save(); run.close()


def inventory(cfg):
    """No NativeProcess, detector inference, training or Test metrics are invoked."""
    d4, prices = load_frozen_d4(cfg['d4_checkpoint'], cfg['d4_checkpoint_sha256'])
    c = torch.load(cfg['d4_checkpoint'], map_location='cpu', weights_only=True)
    native = load_toolchain(cfg['toolchain'], c['binding']['binary_sha256'])
    detector_tools = detector_tools_identity(cfg['tools'])
    source = source_binding(ROOT, cfg['source_manifest'], cfg['source_bundle'], cfg['source_bundle_sha256'])
    refs = References(cfg['reference_roots'], model_hash(d4), c['binding']['binary_sha256'], d4)
    donors = Donors(cfg['donor_roots'])
    plan = locked_plan()
    requested = [('qpa', 'train', p['video'], p['rate']) for p in plan['schedule']]
    requested += [(m, 'val', p['video'], p['rate']) for m in ('qpa', 'd4', 'fixed') for p in plan['validation']]
    available = set()
    for method, split, video, rate in requested:
        for entry in refs.entries:
            if (entry['split'], entry['video'], entry['rate']) != (split, video, rate): continue
            proof = entry['result']['training_ap' if split == 'train' else 'validation_ap']
            protocol = TRAINING_REWARD_PROTOCOL if split == 'train' else VALIDATION_SELECTION
            if proof['protocol'] != protocol or object_hash(proof['ground_truth']) != proof['gt_sha256']: continue
            gt = {'protocol': protocol, 'gt_sha256': proof['gt_sha256'], 'frames': proof['ground_truth']}
            physical = entry['result']['identity']
            if physical['profile'] != asdict(Profile()) or physical['encoder_sha256'] != c['binding']['binary_sha256']['encoder']: continue
            if refs.find(method, video, rate, split, physical, gt, prices[str(rate)]) is not None:
                available.add((method, split, video, rate)); break
    for method, split, video, rate in requested:
        if (method, split, video, rate) in available or method != 'fixed': continue
        # Source cues are checked against their sealed QPA source-teacher identity.
        for entry in refs.entries:
            if (entry['method'], entry['split'], entry['video'], entry['rate']) != ('qpa', split, video, rate): continue
            qpa = _verified_result(entry['folder'])
            frames = json.loads((entry['folder']/'frames.json').read_text())
            boxes = [f['source_boxes'] for f in sorted(frames, key=lambda f: f['poc'])]
            if object_hash(boxes) != qpa['identity']['source_teacher_sha256']: raise ValueError('Source cues differ')
            proof = qpa['validation_ap']
            gt = {'protocol': proof['protocol'], 'gt_sha256': proof['gt_sha256'], 'frames': proof['ground_truth']}
            if donors.find_fixed(qpa['identity'], gt, boxes) is not None: available.add((method, split, video, rate))
            break
    report = {'schema': SCHEMA, 'source': source, 'frozen_d4_sha256': cfg['d4_checkpoint_sha256'],
              'prices': prices, 'native_files_verified': {k: digest(v) for k, v in native.items()},
              'detector_tools': detector_tools,
              'donor_bindings': donors.binding,
              'donor_training_status': 'source-bound candidates only; full physical/state/environment replay required at actual reuse',
              'plan': plan, 'cache_metadata_candidates': [list(x) for x in requested if x in available],
              'missing_reference_candidates': [list(x) for x in requested if x not in available],
              'cache_status': 'Episode files/seals, GT protocol and cached action equivalence verified; recreated source pixels checked on actual reuse',
              'train_native_upper_bound': 48, 'candidate_native_upper_bound': 80,
              'missing_reference_upper_bound': sum(x not in available for x in requested),
              'total_upper_bound_to_first_evaluation': 128 + sum(x not in available for x in requested),
              'max_new_encodes': cfg['max_new_encodes'], 'experiment_executed': False}
    print(json.dumps(report, indent=2)); return report


if __name__ == '__main__': main()

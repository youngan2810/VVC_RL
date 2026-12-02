"""D5 temporal-option RL. Independent of D4's PPO records and optimizer.

The two surrogates have the same gradient at the collecting policy. Their
convex mixture is not a claim of independent samples or reduced variance.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import D4_STATE, GT_REWARD, Profile, canonical, digest, atomic_json
from .model import ActorCritic, model_hash
from .state import areas

SCHEMA = 'temporal-option-d5/1'
FEATURE_SCHEMA = 'd5-phi15/1'
EPISODE_SCHEMA = 'd5-native-episode/1'
H = 8
T = 32
OPTIONS = (None, (0, 1), (-1, 1), (1, 2))
FEATURES = ('log_rate', 'roi_ctu_area', 'roi_confidence', 'small_object_scale',
            'roi_motion', 'bg_motion', 'roi_qpa_qp', 'bg_qpa_qp',
            'activity_contrast', 'temporal_layer', 'reference', 'remaining',
            'budget_pressure', 'headroom', 'previous_winning_qp_gap')


@dataclass(frozen=True)
class D5Config:
    horizon: int = 8
    decisions: int = 32
    updates: int = 2
    batch_clips: int = 4
    interventions: int = 2
    learning_rate: float = .03
    optimization_steps: int = 20
    max_kl: float = .05
    on_policy_weight: float = .5
    paired_weight: float = .5
    proposal_policy_weight: float = .5
    reward_scale: float = 100.
    seed: int = 20261202

    def validate(self):
        if asdict(self) != asdict(D5Config()):
            raise ValueError('D5 method/config is locked; no silent overrides')
        return self


def method_contract():
    return {'schema': SCHEMA, 'feature_schema': FEATURE_SCHEMA,
            'features': list(FEATURES), 'config': asdict(D5Config()),
            'options': [None, *[list(p) for p in OPTIONS[1:]]],
            'observation_schema': D4_STATE, 'reward_version': GT_REWARD,
            'initial_probabilities': [.4, .2, .2, .2],
            'baseline': 'leave-one-base-clip-out',
            'sampling': 'two-uniform-distinct-option-indices-per-clip',
            'suffix': 'incumbent-on-live-branch-state; indexed-common-uniforms',
            'normalization': 'clip-average; on=sum32; pair=32/m; scale100-once',
            'regularization': 'incumbent-forward-KL-only',
            'unconditional_selection': 'argmax-last-Train-batch-mixture-surrogate; tie-lowest-option'}


def features(x, g):
    """Only causal D4 observation fields; no fitted preprocessing statistics."""
    x, g = np.asarray(x, np.float64), np.asarray(g, np.float64)
    if x.shape != (11, 3, 4) or g.shape != (20,) or not np.isfinite(x).all() or not np.isfinite(g).all():
        raise ValueError('Expected finite D4 observation (11,3,4), (20,)')
    a = areas().astype(np.float64)
    if not np.allclose(x[7], a / 128**2, rtol=0, atol=1e-7):
        raise ValueError('D4 CTU area channel differs from boundary geometry')
    roi = x[0] > 0

    def pool(channel, mask):
        weights = a * mask
        return float((weights * x[channel]).sum() / weights.sum()) if weights.sum() else 0.

    result = np.asarray([
        g[0], (a * roi).sum() / a.sum(), pool(1, roi), x[2].max(),
        np.clip(pool(5, roi), 0, 1), np.clip(pool(5, ~roi), 0, 1),
        pool(3, roi), pool(3, ~roi), (pool(4, roi) - pool(4, ~roi)) / 2,
        g[6], g[7], 1 - g[1], np.clip(g[18], -1, 1), g[19],
        np.clip(g[15], -1, 1)], dtype=np.float64)
    return result


class OptionPolicy(nn.Module):
    """33 learned scalars, fixed option embeddings, and O0 logit exactly zero."""
    def __init__(self):
        super().__init__()
        self.w_roi = nn.Parameter(torch.zeros(15, dtype=torch.float64))
        self.w_bg = nn.Parameter(torch.zeros(15, dtype=torch.float64))
        self.bias = nn.Parameter(torch.full((3,), -math.log(2), dtype=torch.float64))
        self.register_buffer('embedding', torch.tensor(OPTIONS[1:], dtype=torch.float64))

    def logits(self, phi):
        phi = torch.as_tensor(phi, dtype=torch.float64, device=self.w_roi.device)
        if phi.shape[-1:] != (15,) or not torch.isfinite(phi).all():
            raise ValueError('Invalid D5 feature vector')
        axes = torch.stack((phi @ self.w_roi, phi @ self.w_bg), -1)
        logits = axes @ self.embedding.T + self.bias
        return torch.cat((torch.zeros_like(logits[..., :1]), logits), -1)

    def validate_contract(self):
        expected = torch.tensor(OPTIONS[1:], dtype=torch.float64, device=self.embedding.device)
        if sum(p.numel() for p in self.parameters()) != 33 or not torch.equal(self.embedding, expected):
            raise ValueError('D5 fixed policy/option embedding contract differs')

    def forward(self, phi):
        return self.logits(phi).softmax(-1)

    def probabilities(self, phi):
        with torch.inference_mode():
            return self(phi).cpu().numpy()


def policy_hash(policy):
    value = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        value.update(name.encode()); value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def categorical(probabilities, uniform):
    p = np.asarray(probabilities, np.float64)
    if p.shape != (4,) or not np.isfinite(p).all() or (p <= 0).any() or not np.isclose(p.sum(), 1, atol=1e-12):
        raise ValueError('Invalid full-support option distribution')
    if not 0 <= float(uniform) < 1:
        raise ValueError('Uniform tape entries must be in [0,1)')
    return min(int(np.searchsorted(np.cumsum(p), uniform, side='right')), 3)


def proposal(probabilities):
    p = np.asarray(probabilities, np.float64)
    categorical(p, 0.)
    return .5 * p + .125


def random_plan(seed, case_index):
    """Independent domains: context/proposal draws never depend on base action."""
    streams = [np.random.default_rng(np.random.SeedSequence([seed, case_index, d])) for d in range(3)]
    return {'tape': streams[0].random(T).tolist(),
            'contexts': sorted(streams[1].choice(T, 2, replace=False).tolist()),
            'proposal_uniforms': streams[2].random(2).tolist()}


def make_schedule(train_ids, seed=D5Config().seed):
    from .config import RATES
    if len(train_ids) != 16 or len(set(train_ids)) != 16:
        raise ValueError('D5 uses the locked 16-video Train pool')
    rng = np.random.default_rng(seed)
    ids = [str(train_ids[i]) for i in rng.permutation(16)[:8]]
    offset = int(rng.integers(5))
    return [{'video': v, 'rate': RATES[(offset + i) % 5],
             'plan': random_plan(seed, i)} for i, v in enumerate(ids)]


def surrogate_terms(policy, phi, old_probabilities, actions, returns,
                    pair_base, pair_time, pair_actions, pair_q, pair_returns):
    """Generic T for exact finite-environment gradient tests; runtime enforces T=32.

    Returns already contain scale=100. No advantage standardization, clipping,
    extra bitrate term, or score normalization by correlated decision count.
    """
    dtype = torch.float64
    phi = torch.as_tensor(phi, dtype=dtype)
    old = torch.as_tensor(old_probabilities, dtype=dtype).detach()
    actions = torch.as_tensor(actions, dtype=torch.long)
    ret = torch.as_tensor(returns, dtype=dtype).detach()
    bi = torch.as_tensor(pair_base, dtype=torch.long)
    ti = torch.as_tensor(pair_time, dtype=torch.long)
    pa = torch.as_tensor(pair_actions, dtype=torch.long)
    q = torch.as_tensor(pair_q, dtype=dtype).detach()
    pr = torch.as_tensor(pair_returns, dtype=dtype).detach()
    batch, horizon, _ = phi.shape
    if batch < 2 or ret.shape != (batch,) or old.shape != (batch, horizon, 4) or actions.shape != (batch, horizon):
        raise ValueError('Incomplete on-policy batch')
    if len(bi) == 0 or any(t.shape != bi.shape for t in (ti, pa, q, pr)):
        raise ValueError('Incomplete paired batch')
    if ((bi < 0) | (bi >= batch) | (ti < 0) | (ti >= horizon) | (pa < 0) | (pa > 3)).any():
        raise ValueError('Paired index out of bounds')
    counts = torch.bincount(bi, minlength=batch)
    if (counts == 0).any() or (q <= 0).any() or (old <= 0).any():
        raise ValueError('Missing clip or proposal support')
    now = policy(phi)
    selected_old = old.gather(-1, actions[..., None]).squeeze(-1)
    loo = (ret.sum() - ret) / (batch - 1)
    on = ((now.gather(-1, actions[..., None]).squeeze(-1) / selected_old)
          * (ret - loo)[:, None]).sum(-1).mean()
    delta = pr - ret[bi]
    pair = (horizon / batch * (now[bi, ti, pa] / q * delta / counts[bi]).sum())
    kl = (old * (old.log() - now.log())).sum(-1).mean()
    return on, pair, .5 * on + .5 * pair, kl


def prepare_batch(policy, bases, branches):
    if len(bases) != 4 or len(branches) != 8:
        raise ValueError('D5 update needs four base clips and eight paired records')
    current = policy_hash(policy)
    for base in bases:
        if base['schema'] != EPISODE_SCHEMA or base['split'] != 'train' or base['policy_sha256'] != current:
            raise ValueError('Not current on-policy Train data')
        if len(base['decisions']) != T or not np.isfinite(base['scaled_return']):
            raise ValueError('Incomplete D5 trajectory')
        for t, decision in enumerate(base['decisions']):
            if decision.get('index') != t or decision.get('k') != t*H or decision.get('execution') != 'on-policy':
                raise ValueError('D5 training requires real on-policy option records')
            a = decision['option']
            if type(a) is not int or not 0 <= a < 4:
                raise ValueError('Invalid executed option')
            if not np.isclose(decision.get('log_probability', np.nan), math.log(decision['probabilities'][a]), rtol=0, atol=1e-12):
                raise ValueError('D5 option log-probability is not the actual sampling probability')
    phi = np.asarray([[d['phi'] for d in b['decisions']] for b in bases])
    old = np.asarray([[d['probabilities'] for d in b['decisions']] for b in bases])
    if not np.allclose(policy.probabilities(phi), old, rtol=0, atol=1e-12):
        raise ValueError('Stored probabilities differ from incumbent')
    actions = np.asarray([[d['option'] for d in b['decisions']] for b in bases])
    pair_base, times, acts, qs, rets = [], [], [], [], []
    seen = set()
    for branch in branches:
        i, t, a = branch['base_index'], branch['decision_index'], branch['alternative']
        if not 0 <= i < 4 or not 0 <= t < T or not 0 <= a < 4 or (i, t) in seen:
            raise ValueError('Invalid/duplicate intervention context')
        seen.add((i, t))
        if branch['base_identity'] != bases[i]['episode_identity'] or branch['continuation_sha256'] != current:
            raise ValueError('Paired baseline/continuation mismatch')
        q = float(proposal(old[i, t])[a])
        if not np.isclose(q, branch['proposal_probability'], rtol=0, atol=1e-12):
            raise ValueError('Incorrect proposal importance denominator')
        if not np.isfinite(branch['scaled_return']):
            raise ValueError('Nonfinite branch return')
        pair_base.append(i); times.append(t); acts.append(a); qs.append(q); rets.append(branch['scaled_return'])
    if [pair_base.count(i) for i in range(4)] != [2]*4:
        raise ValueError('Two intervention contexts required per clip')
    return (phi, old, actions, [b['scaled_return'] for b in bases],
            pair_base, times, acts, qs, rets)


class Learner:
    def __init__(self, policy):
        policy.validate_contract()
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=.03)

    def update(self, bases, branches):
        batch = prepare_batch(self.policy, bases, branches)
        before = policy_hash(self.policy)
        history = []
        returns = np.asarray(batch[3]); pair_returns = np.asarray(batch[-1])
        analytical_zero = bool((returns == returns[0]).all() and
                               (pair_returns == returns[np.asarray(batch[4])]).all())
        for _ in range(20):
            if analytical_zero: break
            on, paired, objective, kl = surrogate_terms(self.policy, *batch)
            if not all(torch.isfinite(v) for v in (on, paired, objective, kl)):
                raise ValueError('Nonfinite D5 loss')
            self.optimizer.zero_grad(set_to_none=True)
            (-objective).backward()
            if all(p.grad is None or not torch.count_nonzero(p.grad) for p in self.policy.parameters()):
                break  # Do not move because of Adam's accumulated momentum.
            old_weights = deepcopy(self.policy.state_dict())
            old_optimizer = deepcopy(self.optimizer.state_dict())
            previous = float(objective.detach())
            self.optimizer.step()
            trial = deepcopy(self.policy.state_dict())
            accepted = False
            for power in range(21):
                fraction = 2.**(-power)
                self.policy.load_state_dict({k: old_weights[k] + fraction * (trial[k] - old_weights[k])
                                             for k in old_weights})
                with torch.no_grad():
                    a, b, value, divergence = surrogate_terms(self.policy, *batch)
                if torch.isfinite(value) and torch.isfinite(divergence) and float(divergence) <= .05 and float(value) >= previous:
                    accepted = True
                    history.append({'surrogate': float(value), 'on_policy': float(a),
                                    'paired': float(b), 'mean_kl': float(divergence), 'step_fraction': fraction})
                    break
            if not accepted:
                self.policy.load_state_dict(old_weights); self.optimizer.load_state_dict(old_optimizer)
                break
        return {'schema': SCHEMA, 'before': before, 'after': policy_hash(self.policy),
                'accepted_steps': len(history), 'steps': history,
                'independent_base_clips': 4, 'correlated_base_decisions': 128,
                'paired_contexts': 8, 'last_train_unconditional_option': select_unconditional(self.policy, batch)}


def select_unconditional(policy, batch):
    """Train-only rollout surrogate proposal; actual full-control RD still required."""
    class Constant:
        def __init__(self, option): self.option = option
        def __call__(self, phi):
            p = torch.zeros((*phi.shape[:-1], 4), dtype=torch.float64)
            p[..., self.option] = 1
            return p
    values = []
    for option in range(4):
        # Constant distributions have zero entries: only the objective is used;
        # KL is intentionally infinite and does not enter this ranking.
        with torch.no_grad(): values.append(float(surrogate_terms(Constant(option), *batch)[2]))
    return int(np.argmax(values))


def load_frozen_d4(path, expected_sha256):
    if digest(path) != expected_sha256:
        raise ValueError('Frozen D4 checkpoint file hash differs')
    c = torch.load(path, map_location='cpu', weights_only=True)
    if c.get('state_version') != D4_STATE or c.get('iteration') != 30:
        raise ValueError('D5 requires frozen original D4 best30')
    if c.get('binding', {}).get('reward', {}).get('version') != GT_REWARD:
        raise ValueError('Frozen D4 is not the GT AP reward experiment')
    model = ActorCritic(D4_STATE); model.load_state_dict(c['model']); model.eval()
    if model_hash(model) != c['model_sha256']:
        raise ValueError('Frozen D4 weight hash differs')
    model.requires_grad_(False)
    prices = {str(k): float(v) for k, v in c['prices']['values'].items()}
    from .config import RATES
    if set(prices) != set(map(str, RATES)) or any(not math.isfinite(v) or not 0 <= v <= 10 for v in prices.values()):
        raise ValueError('Invalid frozen rate prices')
    return model, prices


def save_checkpoint(folder, learner, binding, progress, rng):
    """Immutable snapshots + atomic pointer: interrupted writes keep old snapshot."""
    import uuid
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    name = 'state_' + uuid.uuid4().hex + '.pt'
    path = folder/name; tmp = path.with_suffix('.tmp')
    torch.save({'schema': SCHEMA, 'binding': binding, 'contract': method_contract(),
                'policy': learner.policy.state_dict(), 'policy_sha256': policy_hash(learner.policy),
                'optimizer': learner.optimizer.state_dict(), 'progress': progress,
                'torch_rng': torch.get_rng_state(), 'numpy_rng': rng.bit_generator.state}, tmp)
    tmp.replace(path)
    atomic_json(folder/'LATEST.json', {'file': name, 'sha256': digest(path)})
    return path


def load_checkpoint(folder, learner, binding, rng):
    folder = Path(folder); pointer = json.loads((folder/'LATEST.json').read_text())
    path = (folder/pointer['file']).resolve()
    if not path.is_relative_to(folder.resolve()) or digest(path) != pointer['sha256']:
        raise ValueError('Checkpoint pointer/digest mismatch')
    c = torch.load(path, map_location='cpu', weights_only=True)
    if c.get('schema') != SCHEMA or c.get('binding') != binding or c.get('contract') != method_contract():
        raise ValueError('D5 resume source/data/config/continuation binding differs')
    learner.policy.load_state_dict(c['policy'])
    learner.policy.validate_contract()
    if policy_hash(learner.policy) != c['policy_sha256']:
        raise ValueError('D5 checkpoint policy hash differs')
    learner.optimizer.load_state_dict(c['optimizer'])
    torch.set_rng_state(c['torch_rng']); rng.bit_generator.state = c['numpy_rng']
    return c['progress']


if __name__ == '__main__':
    from .d5_run import main
    main()

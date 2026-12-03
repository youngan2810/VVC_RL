"""D5.1: residual-LOO control variate, conditional pairs, stateless Fisher ascent.

D5's policy/feature implementation is reused without modifying its behavior.
Returns are already scaled by 100. Neither estimator averages by option count.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import random
import uuid
import numpy as np
import torch

from .config import RewardConfig, GT_REWARD, atomic_json, digest
from .reward import clip_objective
from .d5 import (OptionPolicy, features, FEATURES, FEATURE_SCHEMA, H, T, OPTIONS,
                 policy_hash, categorical, proposal, random_plan, make_schedule,
                 load_frozen_d4, method_contract as d5_contract)

SCHEMA = 'temporal-option-d51/1'
EPISODE_SCHEMA = 'd51-native-episode/1'
APPROVED_DESIGN_SHA256 = 'ac6b9afbd96284953218ab8ba59f724f155eedf29fffb4b9f10222a3d7e0633c'


@dataclass(frozen=True)
class D51Config:
    horizon: int = 8
    decisions: int = 32
    updates: int = 4
    batch_clips: int = 4
    interventions: int = 2
    max_kl: float = .05
    fisher_floor: float = .1
    armijo: float = 1e-4
    backtracks: int = 20
    on_policy_weight: float = .5
    paired_weight: float = .5
    reward_scale: float = 100.
    seed: int = 20261202

    def validate(self):
        if asdict(self) != asdict(D51Config()):
            raise ValueError('D5.1 method is locked')
        return self


def method_contract():
    old = d5_contract()
    return {**old, 'schema': SCHEMA, 'config': asdict(D51Config()),
            'approved_design_sha256': APPROVED_DESIGN_SHA256,
            'baseline': 'QPA-objective-control-variate+leave-one-clip-out-residual',
            'proposal': 'q0=.5*pi+.125; qminus=q0/(1-q0[A]) on a!=A',
            'optimizer': 'stateless-diagonal-Fisher-floor-.1; one-Armijo-step; actual-forward-KL',
            'alias': 'exact-sequential-full-control-input-certificate-only',
            'donor': 'immutable-original-record; independent-new-draw; exact-controller-replay',
            'unconditional_selection': 'O2-and-O3-only-after-incremental-RD-gate; O0/O1-cached'}


def conditional_proposal(probabilities, baseline):
    if type(baseline) is not int or not 0 <= baseline < 4:
        raise ValueError('Invalid baseline label')
    q = proposal(probabilities)
    q[baseline] = 0.
    q /= q.sum()
    return q


def conditional_sample(q, baseline, uniform):
    if type(baseline) is not int or not 0 <= baseline < 4:
        raise ValueError('Invalid baseline label')
    q = np.asarray(q, np.float64)
    if (q.shape != (4,) or not np.isfinite(q).all() or q[baseline] != 0
            or not np.isclose(q.sum(), 1., rtol=0, atol=1e-12)
            or any(q[a] <= 0 for a in range(4) if a != baseline)
            or not 0 <= float(uniform) < 1):
        raise ValueError('Invalid conditional proposal or uniform')
    support = [a for a in range(4) if a != baseline]
    index = min(int(np.searchsorted(np.cumsum(q[support]), uniform, side='right')), 2)
    return support[index]


def qpa_control_variate(anchor, price):
    r = anchor['result'] if 'result' in anchor else anchor
    ap = r['training_ap']['metrics']['ap50_95']
    # Use the existing objective, cap and price; no independent reward formula.
    return 100. * clip_objective(ap, ap, r['bits'], r['bits'],
                                r['budget'], price, RewardConfig(GT_REWARD))['raw']


def residual_baseline(returns, controls):
    g, c = np.asarray(returns, np.float64), np.asarray(controls, np.float64)
    if g.ndim != 1 or len(g) < 2 or c.shape != g.shape or not np.isfinite([g, c]).all():
        raise ValueError('Invalid clip returns/control variates')
    residual = g-c
    loo = (residual.sum()-residual)/(len(g)-1)
    return c+loo, residual-loo


def surrogate_terms(policy, phi, old, actions, returns, controls,
                    pair_base, pair_time, pair_actions, pair_q, pair_returns):
    phi = torch.as_tensor(phi, dtype=torch.float64)
    old = torch.as_tensor(old, dtype=torch.float64).detach()
    actions = torch.as_tensor(actions, dtype=torch.long)
    bi, ti, pa = [torch.as_tensor(v, dtype=torch.long) for v in (pair_base, pair_time, pair_actions)]
    q = torch.as_tensor(pair_q, dtype=torch.float64).detach()
    ret = torch.as_tensor(returns, dtype=torch.float64).detach()
    pr = torch.as_tensor(pair_returns, dtype=torch.float64).detach()
    _, advantages = residual_baseline(returns, controls)
    adv = torch.as_tensor(advantages, dtype=torch.float64)
    batch, horizon, _ = phi.shape
    now_log = policy.logits(phi).log_softmax(-1)
    now = now_log.exp()
    on = ((now.gather(-1, actions[..., None]).squeeze(-1)
           /old.gather(-1, actions[..., None]).squeeze(-1))*adv[:, None]).sum(-1).mean()
    counts = torch.bincount(bi, minlength=batch)
    pair = horizon/batch * (now[bi, ti, pa]/q*(pr-ret[bi])/counts[bi]).sum()
    kl = (old*(old.log()-now_log)).sum(-1).mean()
    return on, pair, .5*(on+pair), kl


def prepare_batch(policy, bases, branches, controls):
    if len(bases) != 4 or len(branches) != 8:
        raise ValueError('D5.1 requires four clips and two contexts each')
    current = policy_hash(policy)
    results = [b['result'] for b in bases]
    for wrapper, result in zip(bases, results):
        if result['split'] != 'train' or result['policy_sha256'] != current:
            raise ValueError('Not incumbent on-policy Train data')
        if result['schema'] != EPISODE_SCHEMA and not wrapper.get('donor_certificate'):
            raise ValueError('Historical episodes require verified donor certificates')
        if result['schema'] != EPISODE_SCHEMA:
            c = wrapper['donor_certificate']
            if (c.get('schema') != 'd51-donor-import/1' or c.get('original_schema') != result['schema']
                    or c.get('original_episode_identity') != result['episode_identity']
                    or c.get('pictures_replayed') != 256 or c.get('metadata_rewritten') is not False
                    or c['expected_identity']['controller']['policy_sha256'] != current
                    or c['expected_identity']['method'] != method_contract()):
                raise ValueError('Invalid donor collection certificate')
        if len(result['decisions']) != T:
            raise ValueError('Incomplete option coverage')
        for t, d in enumerate(result['decisions']):
            if (d['index'] != t or d['k'] != t*H or d['execution'] != 'on-policy'
                    or categorical(d['probabilities'], result['random_tape'][t]) != d['option']
                    or not np.isclose(d['log_probability'], math.log(d['probabilities'][d['option']]), rtol=0, atol=1e-12)):
                raise ValueError('Invalid actual on-policy sampling record')
    phi = np.asarray([[d['phi'] for d in r['decisions']] for r in results])
    old = np.asarray([[d['probabilities'] for d in r['decisions']] for r in results])
    acts = np.asarray([[d['option'] for d in r['decisions']] for r in results])
    if not np.allclose(policy.probabilities(phi), old, rtol=0, atol=1e-12):
        raise ValueError('Stored probabilities differ from incumbent')
    bi, ti, pa, qs, rets, seen = [], [], [], [], [], set()
    for b in branches:
        i, t, a = b['base_index'], b['decision_index'], b['alternative']
        if not (0 <= i < 4 and 0 <= t < T and 0 <= a < 4) or (i, t) in seen:
            raise ValueError('Invalid/duplicate intervention context')
        seen.add((i, t))
        base_action = int(acts[i, t]); q = conditional_proposal(old[i, t], base_action)
        if (a == base_action or b['base_identity'] != results[i]['episode_identity']
                or b['continuation_sha256'] != current
                or not np.isclose(q[a], b['proposal_probability'], rtol=0, atol=1e-12)
                or not np.allclose(q, b['conditional_proposal'], rtol=0, atol=1e-12)
                or conditional_sample(q, base_action, b['proposal_uniform']) != a):
            raise ValueError('Conditional proposal/baseline/continuation mismatch')
        bi.append(i); ti.append(t); pa.append(a); qs.append(float(q[a])); rets.append(b['scaled_return'])
    if [bi.count(i) for i in range(4)] != [2]*4:
        raise ValueError('m=2 is fixed including zero/negative contrasts')
    returns = [r['scaled_return'] for r in results]
    if not np.isfinite([returns, controls]).all() or not np.isfinite(rets).all():
        raise ValueError('Nonfinite outcome')
    return phi, old, acts, returns, controls, bi, ti, pa, qs, rets


def flat_gradient(value, policy, retain_graph=False):
    parts = torch.autograd.grad(value, tuple(policy.parameters()), retain_graph=retain_graph)
    return torch.cat([p.reshape(-1) for p in parts]).detach()


def fisher_matrix(policy, phi):
    states = torch.as_tensor(phi, dtype=torch.float64).reshape(-1, 15)
    total = torch.zeros((33, 33), dtype=torch.float64)
    for x in states:
        logits = policy.logits(x)
        p = logits.softmax(-1).detach()
        jac = torch.stack([flat_gradient(logits[a], policy, retain_graph=True) for a in range(4)])
        total += jac.T @ (torch.diag(p)-p[:, None]*p[None, :]) @ jac
    return total/len(states)


def policy_diagnostics(policy, phi):
    with torch.no_grad():
        logits = policy.logits(phi); logp = logits.log_softmax(-1); p = logp.exp()
    options = p.argmax(-1).reshape(-1).cpu().numpy()
    return {'logits': logits.tolist(), 'probabilities': p.tolist(),
            'logit_margins_vs_o0': logits[..., 1:].tolist(),
            'entropy': (-(p*logp).sum(-1)).tolist(),
            'argmax_distribution': {str(a): int((options == a).sum()) for a in range(4)}}


class Learner:
    """No optimizer moments or hidden state; one accepted displacement per batch."""
    def __init__(self, policy):
        policy.validate_contract()
        self.policy = policy

    def update(self, bases, branches, controls):
        batch = prepare_batch(self.policy, bases, branches, controls)
        report = optimize(self.policy, batch)
        baseline, advantage = residual_baseline(batch[3], controls)
        report['clips'] = [{'episode_identity': b['result']['episode_identity'],
                            'original_return': b['result']['scaled_return'], 'qpa_control_variate': float(c),
                            'baseline': float(v), 'residual_advantage': float(a)}
                           for b, c, v, a in zip(bases, controls, baseline, advantage)]
        return report


def optimize(policy, batch):
    params = tuple(policy.parameters())
    theta = torch.nn.utils.parameters_to_vector(params).detach().clone()
    before = policy_hash(policy)
    on, pair, value, _ = surrogate_terms(policy, *batch)
    gon = flat_gradient(on, policy, retain_graph=True)
    gpair = flat_gradient(pair, policy, retain_graph=True)
    g = flat_gradient(value, policy)
    f = fisher_matrix(policy, batch[0]).detach()
    if not all(torch.isfinite(v).all() for v in (theta, value, gon, gpair, g, f)):
        raise ValueError('Nonfinite incumbent/gradient/Fisher; no fallback')
    norms = [float(v.norm()) for v in (gon, gpair)]
    cosine = float(gon@gpair/(gon.norm()*gpair.norm())) if min(norms) > 0 else None
    report = {'schema': SCHEMA, 'before': before, 'after': before, 'accepted_steps': 0,
              'policy_before': policy_diagnostics(policy, batch[0]),
              'sampled_action_distribution': {str(a): int((np.asarray(batch[2]) == a).sum()) for a in range(4)},
              'on_policy_gradient': gon.tolist(), 'paired_gradient': gpair.tolist(),
              'mixture_gradient': g.tolist(), 'gradient_norms': norms,
              'paired_on_norm_ratio': norms[1]/norms[0] if norms[0] else None,
              'gradient_cosine': cosine, 'fisher_diagonal': f.diag().tolist(),
              'fisher_matrix': f.tolist(), 'steps': [],
              'surrogate_before': {'on': float(on.detach()), 'paired': float(pair.detach()), 'mixture': float(value.detach())}}
    if not torch.count_nonzero(g):
        report['policy_after'] = report['policy_before']
        report['status'] = 'zero-gradient'; return report
    floor = .1*max(float(f.trace())/33, 1e-12)
    diagonal = f.diag()
    if (diagonal < -1e-12).any():
        raise ValueError('Invalid negative Fisher diagonal')
    d = g/diagonal.clamp_min(floor)
    if not torch.isfinite(d).all():
        raise ValueError('Nonfinite preconditioned direction')
    fallback = float(g@d) <= 0
    if fallback: d = g.clone()
    ascent, curvature = float(g@d), float(d@f@d)
    report.update(fisher_floor=floor, direction=d.tolist(), ascent=ascent,
                  curvature=curvature, fallback_gradient=fallback)
    if not math.isfinite(curvature) or not math.isfinite(ascent):
        raise ValueError('Nonfinite curvature/ascent')
    # Relative numerical reliability, independent of reward/gradient magnitude.
    tolerance = 64*torch.finfo(torch.float64).eps*float(f.norm())*float(d@d)
    if ascent <= 0 or curvature <= max(tolerance, np.finfo(np.float64).tiny):
        report['policy_after'] = report['policy_before']
        report['status'] = 'unreliable-curvature'; return report
    delta = math.sqrt(.1/curvature)*d
    slope = float(g@delta)
    if not torch.isfinite(delta).all() or not math.isfinite(slope) or slope <= 0:
        raise ValueError('Invalid scaled ascent proposal')
    report.update(proposal=delta.tolist(), armijo_slope=slope)
    accepted = False
    try:
        for power in range(21):
            alpha = 2.**(-power)
            torch.nn.utils.vector_to_parameters(theta+alpha*delta, params)
            with torch.no_grad(): a, b, s, kl = surrogate_terms(policy, *batch)
            finite = all(torch.isfinite(v).item() for v in (a, b, s, kl))
            row = {'fraction': alpha, 'finite': finite,
                   'on_policy': float(a) if finite else None, 'paired': float(b) if finite else None,
                   'surrogate': float(s) if finite else None, 'mean_kl': float(kl) if finite else None,
                   'armijo_required_gain': 1e-4*alpha*slope}
            accepted = bool(finite and float(kl) >= -1e-12 and float(kl) <= .05
                            and float(s-value.detach()) >= row['armijo_required_gain'])
            row['accepted'] = accepted; report['steps'].append(row)
            if accepted: break
    finally:
        if not accepted: torch.nn.utils.vector_to_parameters(theta, params)
    report.update(after=policy_hash(policy), accepted_steps=int(accepted),
                  policy_after=policy_diagnostics(policy, batch[0]),
                  status='accepted' if accepted else 'line-search-exhausted',
                  parameter_displacement=float((torch.nn.utils.parameters_to_vector(params).detach()-theta).norm()))
    return report


def save_checkpoint(folder, learner, binding, progress, rng):
    learner.policy.validate_contract()
    if not all(torch.isfinite(p).all() for p in learner.policy.parameters()):
        raise ValueError('Cannot save nonfinite D5.1 policy')
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    path = folder/('state_'+uuid.uuid4().hex+'.pt'); tmp = path.with_suffix('.tmp')
    torch.save({'schema': SCHEMA, 'contract': method_contract(), 'binding': binding,
                'policy': learner.policy.state_dict(), 'policy_sha256': policy_hash(learner.policy),
                'optimizer': {'kind': 'stateless-diagonal-Fisher', 'state': {}},
                'progress': progress, 'torch_rng': torch.get_rng_state(),
                'python_rng': random.getstate(),
                'torch_cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                'numpy_rng': rng.bit_generator.state}, tmp)
    tmp.replace(path)
    atomic_json(folder/'LATEST.json', {'file': path.name, 'sha256': digest(path)})
    return path


def load_checkpoint(folder, learner, binding, rng):
    folder = Path(folder); pointer = json.loads((folder/'LATEST.json').read_text())
    path = (folder/pointer['file']).resolve()
    if not path.is_relative_to(folder.resolve()) or digest(path) != pointer['sha256']:
        raise ValueError('D5.1 checkpoint pointer/hash mismatch')
    c = torch.load(path, map_location='cpu', weights_only=True)
    if (c.get('schema') != SCHEMA or c.get('contract') != method_contract() or c.get('binding') != binding
            or c.get('optimizer') != {'kind': 'stateless-diagonal-Fisher', 'state': {}}):
        raise ValueError('D5.1 resume identity/method differs; D5 resume forbidden')
    learner.policy.load_state_dict(c['policy']); learner.policy.validate_contract()
    if not all(torch.isfinite(p).all() for p in learner.policy.parameters()):
        raise ValueError('Nonfinite D5.1 checkpoint policy')
    if policy_hash(learner.policy) != c['policy_sha256']:
        raise ValueError('Checkpoint policy hash mismatch')
    torch.set_rng_state(c['torch_rng']); rng.bit_generator.state = c['numpy_rng']
    random.setstate(c['python_rng'])
    if c['torch_cuda_rng']:
        if len(c['torch_cuda_rng']) != torch.cuda.device_count(): raise ValueError('CUDA RNG topology differs')
        torch.cuda.set_rng_state_all(c['torch_cuda_rng'])
    return c['progress']


if __name__ == '__main__':
    from .d51_run import main
    main()

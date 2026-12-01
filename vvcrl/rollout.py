"""Policy decisions and picture evidence are different sampling units.

No pooling of auxiliary labels: every picture retains its own state, executed
CTU map and detection target. Rewards alone sum across a held-factor decision.
"""
import numpy as np

GROUP_SCHEMA='coding-group-policy/1'

def group_starts(n,interval):
    if type(n) is not int or n<=0 or type(interval) is not int or interval not in (1,8):raise ValueError('Invalid decision horizon')
    return np.arange(0,n,interval,dtype=np.int64)

def group_rollout(pictures,factors,interval):
    n=len(pictures['done']);starts=group_starts(n,interval)
    if pictures['done'][:-1].any() or not pictures['done'][-1]:raise ValueError('Aggregate one complete clip at a time')
    factors=np.asarray(factors)
    if factors.shape!=(len(starts),2) or factors.dtype.kind not in 'iu' or not np.isin(factors,range(5)).all():raise ValueError('Explicit latent factor decisions are required')
    counts=np.minimum(interval,n-starts)
    out={k:np.asarray(v)[starts].copy() for k,v in pictures.items()}
    out['reward']=np.array([np.asarray(pictures['reward'])[s:s+c].astype(np.float64).sum() for s,c in zip(starts,counts)],np.float32)
    out['done']=np.zeros(len(starts),bool);out['done'][-1]=True
    out.update(factor_actions=factors.copy(),picture_start=starts,picture_count=counts)
    for key in ('x','g','actions','aux_target','aux_weight'):
        out['picture_'+key]=np.asarray(pictures[key]).copy()
    validate_group(out,n,interval)
    return out

def validate_group(batch,n,interval):
    starts=group_starts(n,interval);d=len(starts)
    for key,value in batch.items():
        if not np.isfinite(value).all():raise ValueError('Nonfinite grouped evidence: '+key)
    if not np.array_equal(batch['picture_start'],starts) or not np.array_equal(batch['picture_count'],np.minimum(interval,n-starts)):
        raise ValueError('Decision coverage/order differs from native pictures')
    if batch['factor_actions'].shape!=(d,2) or batch['actions'].shape!=(d,12):raise ValueError('Grouped action shapes differ')
    for key in ('x','g','actions','aux_target','aux_weight'):
        a=batch['picture_'+key]
        if len(a)!=n or not np.array_equal(batch[key],a[starts]):raise ValueError('Decision state/target is not the exact group start: '+key)
    if batch['picture_actions'].dtype.kind not in 'iu' or not np.isin(batch['picture_actions'],range(5)).all():raise ValueError('Invalid executed picture categories')
    if batch['picture_aux_target'].shape!=(n,3,4) or batch['picture_aux_weight'].shape!=(n,3,4) or (batch['picture_aux_target']<0).any() or (batch['picture_aux_target']>1).any() or (batch['picture_aux_weight']<0).any():raise ValueError('Invalid per-picture auxiliary labels')
    if len(batch['done'])!=d or batch['done'][:-1].any() or not batch['done'][-1]:raise ValueError('Group terminal handling differs')
    if batch['factor_actions'].dtype.kind not in 'iu' or not np.isin(batch['factor_actions'],range(5)).all():raise ValueError('Invalid latent categorical factors')
    # No future mask is consulted. Both latent factors were sampled at the start,
    # then routed through each picture's CURRENT source ROI, even if absent before.
    for j,(s,c) in enumerate(zip(starts,batch['picture_count'])):
        roi=batch['picture_x'][s:s+c,0].reshape(c,12)>0
        expected=np.where(roi,batch['factor_actions'][j,0],batch['factor_actions'][j,1])
        if not np.array_equal(expected,batch['picture_actions'][s:s+c]):raise ValueError('Held factors/current ROI mapping mismatch')
    return True

def concatenate(records):
    if not records:raise ValueError('Empty rollout')
    if any(set(r)!=set(records[0]) for r in records):raise ValueError('Mixed rollout schemas')
    result={k:np.concatenate([r[k] for r in records]) for k in records[0]}
    if 'picture_start' in result:
        offset=0;parts=[]
        for r in records:
            parts.append(r['picture_start']+offset);offset+=len(r['picture_x'])
        result['picture_start']=np.concatenate(parts)
    return result

def picture_indices(batch,decisions):
    if 'picture_start' not in batch:return np.asarray(decisions)
    return np.concatenate([np.arange(batch['picture_start'][i],batch['picture_start'][i]+batch['picture_count'][i]) for i in np.asarray(decisions)])

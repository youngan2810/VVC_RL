"""Fixed semantic and temporal baselines for CTU128 and QG64 diagnostics.

These maps are not bitrate-matched by construction; compare actual bits and
task quality, never label zero-mean delta as a rate guarantee.
"""
import numpy as np
from .config import QG_SIZE,QG_NY,QG_NX,W,H
from .locked.method import boxes_checked

def roi_action(boxes,redistribute=False):
    roi=np.zeros((3,4),bool)
    for b in boxes_checked(boxes):
        left,top=int(np.floor(b[0]/128)),int(np.floor(b[1]/128))
        right,bottom=int(np.ceil(b[2]/128)),int(np.ceil(b[3]/128))
        roi[top:bottom,left:right]=True
    if not roi.any():return np.zeros(12,np.int64)
    return np.where(roi,-2,1 if redistribute else 0).astype(np.int64).ravel()

def roi_pair_action(boxes,roi_delta,bg_delta):
    """Exact two-region controls from frozen 72-case native Validation.

    Unlike the historical diagnostic roi_action, empty ROI applies BG delta
    to every CTU. Keep both definitions distinct for reproducibility.
    """
    if roi_delta not in (-2,-1,0,1,2) or bg_delta not in (-2,-1,0,1,2):raise ValueError('Invalid fixed residual')
    roi=np.zeros((3,4),bool)
    for b in boxes_checked(boxes):
        left,top=int(np.floor(b[0]/128)),int(np.floor(b[1]/128))
        right,bottom=int(np.ceil(b[2]/128)),int(np.ceil(b[3]/128))
        roi[top:bottom,left:right]=True
    return np.where(roi,roi_delta,bg_delta).astype(np.int64).ravel()

def qg64_roi_mask(boxes):
    """Binary car-presence mask on the 5x8 QG64 grid."""
    roi=np.zeros((QG_NY,QG_NX),bool)
    for b in boxes_checked(boxes):
        left=max(0,int(np.floor(b[0]/QG_SIZE)))
        top=max(0,int(np.floor(b[1]/QG_SIZE)))
        right=min(QG_NX,int(np.ceil(b[2]/QG_SIZE)))
        bottom=min(QG_NY,int(np.ceil(b[3]/QG_SIZE)))
        if right>left and bottom>top:roi[top:bottom,left:right]=True
    return roi

def qg64_roi_pair_action(boxes,roi_delta,bg_delta):
    """Fixed two-region QG64 control in [-4, 6] for headroom probes."""
    if not (-4<=int(roi_delta)<=6 and -4<=int(bg_delta)<=6):raise ValueError('Invalid QG64 fixed residual')
    roi=qg64_roi_mask(boxes)
    return np.where(roi,int(roi_delta),int(bg_delta)).astype(np.int64).ravel()

def qg64_temporal_action(boxes,temporal_layer,reference=True):
    """Hierarchical GOP32 temporal-aware QG64 heuristic for headroom probing.

    Protects ROI more strongly on low temporal-layer reference frames (T0..T2)
    and harvests more background bits on high-layer / non-reference leaf B frames.
    """
    t=int(temporal_layer)
    if t<=2 and reference:
        return qg64_roi_pair_action(boxes,-3,4)
    return qg64_roi_pair_action(boxes,0,6)

def qg64_importance_action(p_imp,delta_base,delta_roi,delta_bg):
    """Deterministic mapping from soft importance map p_imp (5,8) + 3 scalars -> 40 QG64 deltas in [-4, 6]."""
    p=np.asarray(p_imp,np.float32).reshape(QG_NY,QG_NX)
    raw=float(delta_base)+p*float(delta_roi)+(1.0-p)*float(delta_bg)
    return np.clip(np.rint(raw),-4,6).astype(np.int64).ravel()

def qg64_ortho_action(p_imp,delta_roi,delta_bg,gamma=1.0,*,min_delta=-4,max_delta=6):
    """D5.1 orthogonal mapping: p_eff = p^gamma -> round(p_eff*d_roi + (1-p_eff)*d_bg) in [min_delta, max_delta]."""
    p=np.clip(np.asarray(p_imp,np.float32).reshape(QG_NY,QG_NX),0.0,1.0)
    p_eff=np.where(p>0.0,np.power(np.maximum(p,1e-6),float(gamma)),0.0)
    raw=p_eff*float(delta_roi)+(1.0-p_eff)*float(delta_bg)
    return np.clip(np.rint(raw),int(min_delta),int(max_delta)).astype(np.int64).ravel()

def qg64_detector_free_temporal_action(p_imp,temporal_layer,reference=True):
    """Stage-0 detector-free temporal baseline (algebraically identical to headroom probe)."""
    if int(temporal_layer)<=2 and bool(reference):
        return qg64_ortho_action(p_imp,-3,4,1.0)
    return qg64_ortho_action(p_imp,0,6,1.0)

def qg64_partition_modes(p_imp,p_bg=0,p_roi=0,gamma=1.0,bg_thresh=0.25,roi_thresh=0.35):
    """Conflict-free two-sided semantic QTMT partition map on QG64 (40 cells in [-2, 3]).

    - p_eff >= roi_thresh: -p_roi (0, -1 unlock early-skip, -2 unlock + soft split bonus).
    - bg_thresh <= p_eff < roi_thresh: 0 (Guard Band -> Full VVenC RDO, zero edge pruning).
    - p_eff < bg_thresh: +p_bg (0 default, +1 soft 1.15 + prune TT, +2 soft 1.20 + prune MTT, +3 coarse >=32).
    """
    p_bg=int(p_bg);p_roi=int(p_roi)
    if p_bg not in (0,1,2,3) or p_roi not in (0,1,2):
        raise ValueError(f'Invalid partition levels p_bg={p_bg}, p_roi={p_roi}')
    if not (0.0<=bg_thresh<=roi_thresh<=1.0):
        raise ValueError('Expected 0 <= bg_thresh <= roi_thresh <= 1')
    p=np.clip(np.asarray(p_imp,np.float32).reshape(QG_NY,QG_NX),0.0,1.0)
    p_eff=np.where(p>0.0,np.power(np.maximum(p,1e-6),float(gamma)),0.0)
    modes=np.zeros((QG_NY,QG_NX),np.int64)
    if p_bg>0:modes=np.where(p_eff<bg_thresh,p_bg,modes)
    if p_roi>0:modes=np.where(p_eff>=roi_thresh,-p_roi,modes)
    return modes.ravel()

def qg64_alf_weights(p_imp,roi_weight=1.0,bg_weight=1.0,gamma=1.0,bg_thresh=0.25,roi_thresh=0.35,normalize_mean=True):
    """Mean-normalized QG64 ROI-weighted ALF covariance weights (40 floats in [0.05, 32.0]).

    Uses the exact same Guard Band [bg_thresh, roi_thresh) as qg64_partition_modes:
    - p_eff >= roi_thresh -> roi_weight (prioritize car edges in 7x7 Wiener solve)
    - bg_thresh <= p_eff < roi_thresh -> 1.0 (Guard Band)
    - p_eff < bg_thresh -> bg_weight (down-weight background; naturally prunes pure-BG ALF CTUs)
    Mean normalization keeps frame-average distortion scale = 1.0 so ALF RDO lambda*R stays calibrated.
    """
    rw=float(roi_weight);bw=float(bg_weight)
    if not (np.isfinite(rw) and np.isfinite(bw) and 0.05<=bw<=1.0 and 1.0<=rw<=32.0):
        raise ValueError(f'Invalid ALF weights roi_weight={rw}, bg_weight={bw}')
    if not (0.0<=bg_thresh<=roi_thresh<=1.0):
        raise ValueError('Expected 0 <= bg_thresh <= roi_thresh <= 1')
    if abs(rw-1.0)<=1e-6 and abs(bw-1.0)<=1e-6:
        return np.ones(QG_NY*QG_NX,np.float32)
    p=np.clip(np.asarray(p_imp,np.float32).reshape(QG_NY,QG_NX),0.0,1.0)
    p_eff=np.where(p>0.0,np.power(np.maximum(p,1e-6),float(gamma)),0.0)
    w=np.ones((QG_NY,QG_NX),np.float32)
    w=np.where(p_eff<bg_thresh,bw,w)
    w=np.where(p_eff>=roi_thresh,rw,w)
    if normalize_mean:
        mean_w=float(np.mean(w))
        if mean_w>1e-6:
            w=w/mean_w
    return np.clip(w,0.01,32.0).astype(np.float32).ravel()

def d71_base_controls(p_imp,temporal_layer,reference=True):
    """Exact D7.1 temporal QP + Partition policy (lo: -3/5/p_roi=1, hi: 0/6/p_bg=2)."""
    if int(temporal_layer)<=2 and bool(reference):
        deltas=qg64_ortho_action(p_imp,-3,5,1.0)
        part_modes=qg64_partition_modes(p_imp,p_bg=0,p_roi=1,gamma=1.0)
    else:
        deltas=qg64_ortho_action(p_imp,0,6,1.0)
        part_modes=qg64_partition_modes(p_imp,p_bg=2,p_roi=0,gamma=1.0)
    return deltas,part_modes

def d8_filter_dict(filt_code):
    """Map D8 filter action code {0: default, 1: alf_off, 2: alf_sao_off} to native filter_action dict."""
    code=int(filt_code)
    if code==0:return {'alf_disable':0,'sao_mode':0}
    if code==1:return {'alf_disable':1,'sao_mode':0}
    if code==2:return {'alf_disable':1,'sao_mode':2}
    raise ValueError(f'Invalid D8 filter code={code}; expected 0, 1, or 2')

def d8_frame_controls(actions_7,p_imp,temporal_layer,reference=True,state_version=None):
    """Decode D8 7-head Per-GOP integer indices into frame-level (deltas[40], part_modes[40], filter_action).

    - actions_7 = (i_roi_lo, i_bg_lo, i_bg_hi, i_proi_lo, i_pbg_hi, i_filt_lo, i_filt_hi)
    - QP + Partition tier split: lo = (T0..T2 and reference), hi = (T3..T5 or non-ref)
    - In-Loop Filter tier split:
      * WM-v3: unified GOP filter (f_hi applied to T0..T5) + physics-coupled BG partition (p_bg active iff d_bg_hi >= 3, bg_thresh=0.15)
      * WM-v2Opt: lo = T0 CRA anchor, hi = T1..T5
      * Legacy D8: lo = T0 CRA anchor, hi = T1..T5
    """
    from .config import QG_N,d8_action_bins,d8_filter_bins_pair,D8_STATE,D8_V3_BG_THRESH,is_d8_v4,is_d8_wm_v3
    sv=state_version if state_version is not None else D8_STATE
    roi_bins,bg_lo_bins,bg_hi_bins,proi_bins,pbg_bins,_=d8_action_bins(sv)
    f_lo_bins,f_hi_bins=d8_filter_bins_pair(sv)
    a=np.asarray(actions_7,np.int64).ravel()
    if a.size!=7:raise ValueError(f'Expected 7 D8 factor indices, got {a.size}')
    d_roi_lo=roi_bins[int(a[0])]
    d_bg_lo=bg_lo_bins[int(a[1])]
    d_bg_hi=bg_hi_bins[int(a[2])]
    t=int(temporal_layer)
    is_lo_tier=(t<=2 and bool(reference))
    if is_d8_v4(sv):
        gamma=float(proi_bins[int(a[3])])
        f_hi=f_hi_bins[int(a[6])]
        if is_lo_tier:
            deltas=qg64_ortho_action(p_imp,d_roi_lo,d_bg_lo,gamma,min_delta=-6,max_delta=6)
        else:
            deltas=qg64_ortho_action(p_imp,0,d_bg_hi,gamma,min_delta=-6,max_delta=6)
        part_modes=np.zeros(QG_N,np.int64)
        if f_hi==0:
            filter_action={'alf_disable':0,'sao_mode':0}
        elif f_hi==1:
            filter_action={'alf_disable':1,'sao_mode':0}
        elif f_hi==2:
            filter_action={'alf_disable':1,'sao_mode':0} if is_lo_tier else {'alf_disable':1,'sao_mode':2}
        else:
            raise ValueError(f'Invalid D8-v4 filter code={f_hi}; expected 0, 1, or 2')
        return deltas,part_modes,filter_action
    p_roi_lo=proi_bins[int(a[3])]
    p_bg_hi=pbg_bins[int(a[4])]
    f_lo=f_lo_bins[int(a[5])]
    f_hi=f_hi_bins[int(a[6])]
    v3=is_d8_wm_v3(sv)
    if is_lo_tier:
        deltas=qg64_ortho_action(p_imp,d_roi_lo,d_bg_lo,1.0)
        part_modes=qg64_partition_modes(p_imp,p_bg=0,p_roi=p_roi_lo,gamma=1.0)
    else:
        deltas=qg64_ortho_action(p_imp,0,d_bg_hi,1.0)
        if v3:
            eff_p_bg=p_bg_hi if d_bg_hi>=3 else 0
            part_modes=qg64_partition_modes(p_imp,p_bg=eff_p_bg,p_roi=0,gamma=1.0,bg_thresh=D8_V3_BG_THRESH)
        else:
            part_modes=qg64_partition_modes(p_imp,p_bg=p_bg_hi,p_roi=0,gamma=1.0)
    filt_code=f_hi if v3 else (f_lo if t==0 else f_hi)
    filter_action=d8_filter_dict(filt_code)
    return deltas,part_modes,filter_action

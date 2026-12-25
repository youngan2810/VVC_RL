import numpy as np
from .locked.method import detection_assignments,boxes_checked
from .config import CTU,NX,NY,QG_SIZE,QG_NY,QG_NX

def task(source,reconstructed):
    ref,pred,correct,matched=detection_assignments(source,reconstructed)
    tp=int(correct.sum());fp=len(pred)-tp;fn=len(ref)-tp
    denom=2*tp+fp+fn
    score=2*tp/denom if denom else 1.
    # Same frozen confidence-ordered one-to-one assignments and IoU>=.5.
    # Matched localization quality replaces the unit TP credit, not its count.
    # Unmatched and duplicate detections remain in the denominator.
    pairs=pred[correct];refs=ref[matched[correct]]
    intersection=np.prod(np.maximum(0.,np.minimum(pairs[:,2:4],refs[:,2:4])-np.maximum(pairs[:,:2],refs[:,:2])),axis=1)
    union=np.prod(pairs[:,2:4]-pairs[:,:2],axis=1)+np.prod(refs[:,2:4]-refs[:,:2],axis=1)-intersection
    iou=intersection/union if len(pairs) else np.empty(0,np.float64)
    soft_iou=float(np.clip(2*iou.sum()/denom,0.,1.)) if denom else 1.
    # Auxiliary target describes source-object retention, not a causal CTU reward.
    counts=np.zeros((NY,NX),np.float32);kept=np.zeros_like(counts)
    matched_ids=set(matched[correct].tolist())
    for j,b in enumerate(ref):
        x=min(NX-1,int((b[0]+b[2])/2)//CTU);y=min(NY-1,int((b[1]+b[3])/2)//CTU)
        counts[y,x]+=1;kept[y,x]+=int(j in matched_ids)
    target=np.divide(kept,counts,out=np.zeros_like(kept),where=counts>0)
    return {'score':score,'matched_iou_f1_v1':soft_iou,'legacy_f1':2*tp/denom if denom else 0.,'tp':tp,'fp':fp,'fn':fn,
            'aux_target':target,'aux_weight':counts}

def gt_multi_iou_f1(gt_boxes,pred_boxes,conf_thres=0.25):
    """Dense GT-aligned COCO multi-threshold F1 averaged across IoU 0.50:0.05:0.95.

    gt_boxes: list of [x1,y1,x2,y2].
    pred_boxes: list/array of [x1,y1,x2,y2,score] (filtered by conf_thres).
    Returns scalar in [0, 1] (empty GT + empty pred = 1.0) and QG64 retention aux map.
    """
    gt=np.asarray(gt_boxes,np.float64).reshape(-1,4) if len(gt_boxes) else np.empty((0,4),np.float64)
    pr_raw=np.asarray(pred_boxes,np.float64).reshape(-1,5) if len(pred_boxes) else np.empty((0,5),np.float64)
    pr=pr_raw[pr_raw[:,4]>=conf_thres] if len(pr_raw) else pr_raw
    if len(pr):pr=pr[np.argsort(-pr[:,4],kind='mergesort')]
    counts=np.zeros((QG_NY,QG_NX),np.float32);kept=np.zeros_like(counts)
    if len(gt)==0 and len(pr)==0:
        return 1.0,kept,counts
    if len(gt)==0 or len(pr)==0:
        for b in gt:
            qx=min(QG_NX-1,max(0,int((b[0]+b[2])/2)//QG_SIZE))
            qy=min(QG_NY-1,max(0,int((b[1]+b[3])/2)//QG_SIZE))
            counts[qy,qx]+=1.0
        return 0.0,kept,counts
    # Precompute pairwise IoU matrix (Npred, Ngt)
    ix1=np.maximum(pr[:,None,0],gt[None,:,0]);iy1=np.maximum(pr[:,None,1],gt[None,:,1])
    ix2=np.minimum(pr[:,None,2],gt[None,:,2]);iy2=np.minimum(pr[:,None,3],gt[None,:,3])
    inter=np.maximum(0.0,ix2-ix1)*np.maximum(0.0,iy2-iy1)
    area_p=np.maximum(0.0,pr[:,2]-pr[:,0])*np.maximum(0.0,pr[:,3]-pr[:,1])
    area_g=np.maximum(0.0,gt[:,2]-gt[:,0])*np.maximum(0.0,gt[:,3]-gt[:,1])
    iou=inter/np.maximum(area_p[:,None]+area_g[None,:]-inter,1e-12)
    thresholds=np.linspace(0.50,0.95,10)
    f1s=[];matched_50=set()
    for ti,th in enumerate(thresholds):
        used_g=set();tp=0
        for pi in range(len(pr)):
            best_g=-1;best_v=th-1e-12
            for gi in range(len(gt)):
                if gi in used_g:continue
                v=float(iou[pi,gi])
                if v>=best_v:best_v=v;best_g=gi
            if best_g>=0:
                used_g.add(best_g);tp+=1
                if ti==0:matched_50.add(best_g)
        denom=len(pr)+len(gt)
        f1s.append(2.0*tp/denom if denom else 1.0)
    for gi,b in enumerate(gt):
        qx=min(QG_NX-1,max(0,int((b[0]+b[2])/2)//QG_SIZE))
        qy=min(QG_NY-1,max(0,int((b[1]+b[3])/2)//QG_SIZE))
        counts[qy,qx]+=1.0
        if gi in matched_50:kept[qy,qx]+=1.0
    target=np.divide(kept,counts,out=np.zeros_like(kept),where=counts>0)
    return float(np.mean(f1s)),target,counts

def _gt_gop_aps(frame_pairs):
    """Compute exact 101-point COCO-style (AP50, AP50:95) pooled across annotated frames in a GOP."""
    thresholds=np.linspace(0.50,0.95,10)
    r_grid=np.linspace(0.0,1.0,101)
    total_gt=0
    pooled_scores=[]
    pooled_tp=[[] for _ in range(len(thresholds))]
    for gt_boxes,pred_boxes in frame_pairs:
        gt=np.asarray(gt_boxes,np.float64).reshape(-1,4) if len(gt_boxes) else np.empty((0,4),np.float64)
        pr=np.asarray(pred_boxes,np.float64).reshape(-1,5) if len(pred_boxes) else np.empty((0,5),np.float64)
        total_gt+=len(gt)
        if not len(pr):continue
        order=np.argsort(-pr[:,4],kind='mergesort')
        pr=pr[order]
        scores=pr[:,4]
        pooled_scores.append(scores)
        if not len(gt):
            zeros=np.zeros(len(pr),np.float64)
            for ti in range(len(thresholds)):pooled_tp[ti].append(zeros)
            continue
        ix1=np.maximum(pr[:,None,0],gt[None,:,0]);iy1=np.maximum(pr[:,None,1],gt[None,:,1])
        ix2=np.minimum(pr[:,None,2],gt[None,:,2]);iy2=np.minimum(pr[:,None,3],gt[None,:,3])
        inter=np.maximum(0.0,ix2-ix1)*np.maximum(0.0,iy2-iy1)
        area_p=np.maximum(0.0,pr[:,2]-pr[:,0])*np.maximum(0.0,pr[:,3]-pr[:,1])
        area_g=np.maximum(0.0,gt[:,2]-gt[:,0])*np.maximum(0.0,gt[:,3]-gt[:,1])
        iou=inter/np.maximum(area_p[:,None]+area_g[None,:]-inter,1e-12)
        for ti,th in enumerate(thresholds):
            tp=np.zeros(len(pr),np.float64)
            used_g=set()
            for pi in range(len(pr)):
                best_g=-1;best_v=th-1e-12
                for gi in range(len(gt)):
                    if gi in used_g:continue
                    v=float(iou[pi,gi])
                    if v>=best_v:best_v=v;best_g=gi
                if best_g>=0:
                    used_g.add(best_g);tp[pi]=1.0
            pooled_tp[ti].append(tp)
    if total_gt==0:return 1.0,1.0
    if not pooled_scores:return 0.0,0.0
    all_scores=np.concatenate(pooled_scores)
    g_order=np.argsort(-all_scores,kind='mergesort')
    ranks=np.arange(1,len(all_scores)+1,dtype=np.float64)
    aps=[]
    for ti in range(len(thresholds)):
        tp_s=np.concatenate(pooled_tp[ti])[g_order]
        tp_cum=np.cumsum(tp_s)
        rec=tp_cum/float(total_gt)
        prec=tp_cum/ranks
        prec_env=np.maximum.accumulate(prec[::-1])[::-1]
        idx=np.searchsorted(rec,r_grid,side='left')
        vals=np.where(idx<len(prec_env),prec_env[np.minimum(idx,len(prec_env)-1)],0.0)
        aps.append(float(np.mean(vals)))
    return float(np.clip(aps[0],0.0,1.0)),float(np.clip(np.mean(aps),0.0,1.0))

def gt_gop_ap50_95(frame_pairs):
    """Exact 101-point COCO-style multi-IoU AP50:95 pooled across annotated frames in a GOP.

    frame_pairs: sequence of (gt_boxes, pred_boxes) where gt_boxes is [[x1,y1,x2,y2],...]
    and pred_boxes is [[x1,y1,x2,y2,score],...] (e.g. conf>=0.001).
    Returns scalar in [0.0, 1.0]; GOPs with zero annotated cars return 1.0 (neutral delta vs anchor).
    """
    _,ap50_95=_gt_gop_aps(frame_pairs)
    return ap50_95

def gt_gop_dual_ap(frame_pairs,w_ap95=0.65,w_ap50=0.35):
    """Exact 101-point COCO-style dual-IoU GOP score: w_ap95*AP50:95 + w_ap50*AP50."""
    ap50,ap50_95=_gt_gop_aps(frame_pairs)
    return float(np.clip(float(w_ap95)*ap50_95+float(w_ap50)*ap50,0.0,1.0))

def summary(frames):
    if not frames:raise ValueError('No completed frames')
    tp,fp,fn=[sum(x[k] for x in frames) for k in ('tp','fp','fn')]
    result={'task_retention_f1_v2':float(np.mean([x['score'] for x in frames])),
      'legacy_mean_f1':float(np.mean([x['legacy_f1'] for x in frames])),
      'micro_precision':tp/(tp+fp) if tp+fp else None,'micro_recall':tp/(tp+fn) if tp+fn else None,
      'micro_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,'tp':tp,'fp':fp,'fn':fn}
    if all('matched_iou_f1_v1' in x for x in frames):result['matched_iou_f1_v1']=float(np.mean([x['matched_iou_f1_v1'] for x in frames]))
    return result


# Ground-truth Validation metrics are separate from teacher reward metrics.
import contextlib,io
from scipy.interpolate import PchipInterpolator

def coco_ap(frames, predictions):
    """Pool confidence-ranked detections over frames, never average frame AP.

    frames: [{image_id, boxes:[[x1,y1,x2,y2],...]}].
    predictions: [{image_id, boxes:[[x1,y1,x2,y2,score],...]}].
    COCO IoU .50:.05:.95, 101 recall thresholds, area all, maxDets 300.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not frames:raise ValueError("Missing annotated frames")
    ids = [int(x['image_id']) for x in frames]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate evaluation image IDs')
    if sorted(ids) != sorted(int(x['image_id']) for x in predictions):
        raise ValueError('Predictions must cover exactly the evaluated frames')
    anns, dets = [], []
    for frame in frames:
        for box in frame['boxes']:
            x1,y1,x2,y2=map(float,box)
            if not np.isfinite(box).all() or x2<=x1 or y2<=y1:
                raise ValueError('Invalid ground truth box')
            anns.append(dict(id=len(anns)+1,image_id=int(frame['image_id']),category_id=1,
                             bbox=[x1,y1,x2-x1,y2-y1],area=(x2-x1)*(y2-y1),iscrowd=0))
    if not anns:
        return dict(ap50=None,ap50_95=None,images=len(ids),gt_boxes=0,reason='no_car_ground_truth')
    for frame in predictions:
        for box in frame['boxes']:
            x1,y1,x2,y2,score=map(float,box)
            if not np.isfinite(box).all() or x2<=x1 or y2<=y1 or not 0<=score<=1:
                raise ValueError('Invalid prediction box')
            dets.append(dict(image_id=int(frame['image_id']),category_id=1,
                             bbox=[x1,y1,x2-x1,y2-y1],score=score))
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO()
        gt.dataset=dict(info={},images=[dict(id=i,width=480,height=320) for i in ids],
                        annotations=anns,categories=[dict(id=1,name='car')])
        gt.createIndex()
        if dets:
            dt=gt.loadRes(dets)
        else:
            dt=COCO();dt.dataset=dict(info={},images=gt.dataset['images'],annotations=[],
                                     categories=gt.dataset['categories']);dt.createIndex()
        ev=COCOeval(gt,dt,'bbox')
        ev.params.imgIds=ids;ev.params.catIds=[1];ev.params.maxDets=[1,10,300]
        ev.evaluate();ev.accumulate()
    precision=ev.eval['precision'][:,:,0,0,-1]
    valid=precision[precision>=0]
    at50=precision[0];at50=at50[at50>=0]
    return dict(ap50=float(at50.mean()) if len(at50) else None,
                ap50_95=float(valid.mean()) if len(valid) else None,
                images=len(ids),gt_boxes=len(anns),detections=len(dets))


def frontier(points):
    """Deterministic Pareto frontier, with duplicate rates merged before pruning."""
    rates={}
    for rate,quality in points:
        if quality is None:continue
        rate,quality=float(rate),float(quality)
        if not np.isfinite([rate,quality]).all() or rate<=0 or not 0<=quality<=1:
            raise ValueError('Invalid RD point')
        rates[rate]=max(quality,rates.get(rate,-1.))
    out=[]
    for rate,quality in sorted(rates.items()):
        if not out or quality>out[-1][1]+1e-12:out.append((rate,quality))
    return out


def bd_metrics(anchor, test):
    a,b=frontier(anchor),frontier(test)
    result=dict(bd_rate_percent=None,bd_ap_pp=None,anchor_frontier=len(a),test_frontier=len(b))
    if min(len(a),len(b))<2:return dict(result,reason='insufficient_monotone_frontier')
    ar,aq=np.asarray(a).T;br,bq=np.asarray(b).T
    lo,hi=max(aq[0],bq[0]),min(aq[-1],bq[-1])
    result['ap_overlap_pp']=float(max(0.,hi-lo)*100)
    if hi>lo+1e-12:
        ai=PchipInterpolator(aq,np.log(ar),extrapolate=False)
        bi=PchipInterpolator(bq,np.log(br),extrapolate=False)
        delta=(bi.integrate(lo,hi)-ai.integrate(lo,hi))/(hi-lo)
        result['bd_rate_percent']=float(np.expm1(delta)*100)
    lo,hi=max(np.log(ar[0]),np.log(br[0])),min(np.log(ar[-1]),np.log(br[-1]))
    if hi>lo+1e-12:
        ai=PchipInterpolator(np.log(ar),aq,extrapolate=False)
        bi=PchipInterpolator(np.log(br),bq,extrapolate=False)
        result['bd_ap_pp']=float((bi.integrate(lo,hi)-ai.integrate(lo,hi))/(hi-lo)*100)
    result['reason']='ok' if result['bd_rate_percent'] is not None else 'no_common_ap_range'
    return result

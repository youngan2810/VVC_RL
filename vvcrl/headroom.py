"""Stage-0 Zero-Train Physical Headroom Probe for QG64 + [-4, +6] + Temporal Layering.

Runs bounded, budget-gated paired encodes on the 4 locked Validation videos
across all 5 rates (50/80/120/160/200 kbps) WITHOUT any RL training, to measure
the exact physical BD-rate / BD-mAP ceiling unlocked by QG64, wider asymmetric
QP residuals, temporal layering, and optional Stage-1 Detector-Free ImportanceNet.
"""
from dataclasses import asdict
from pathlib import Path
import itertools,json,uuid
import numpy as np
from .config import Profile,RATES,CTU,QG_SIZE,RewardConfig,D5_REWARD,D5_RATE_SAVE_COEF,atomic_json,VALIDATION_SELECTION
from .controls import roi_pair_action,qg64_roi_pair_action,qg64_temporal_action,qg64_importance_action
from .data import DETECTOR_ID,open_detector,prepared_clip,validation_ground_truth
from .episode import run_episode
from .importance import load_importance,ctu128_to_qg64
from .metrics import coco_ap,bd_metrics
from .artifacts import export_run

DEFAULT_CONTROLS=(
    'ctu128_roi0_bg1',
    'qg64_roi_m2_bg_p4',
    'qg64_roi_m2_bg_p6',
    'qg64_temporal_t02_m3p4_t35_0p6',
)

def _build_control_fn(name,boxes,raw_memmap=None,imp_model=None):
    if name=='ctu128_roi0_bg1':
        return CTU,lambda obs:roi_pair_action(boxes[obs['poc']],0,1)
    if name=='qg64_roi_m2_bg_p4':
        return QG_SIZE,lambda obs:qg64_roi_pair_action(boxes[obs['poc']],-2,4)
    if name=='qg64_roi_m2_bg_p6':
        return QG_SIZE,lambda obs:qg64_roi_pair_action(boxes[obs['poc']],-2,6)
    if name=='qg64_temporal_t02_m3p4_t35_0p6':
        return QG_SIZE,lambda obs:qg64_temporal_action(boxes[obs['poc']],obs['temporal_layer'],obs['reference'])
    if name=='qg64_detector_free_temporal':
        if imp_model is None or raw_memmap is None:
            raise ValueError('qg64_detector_free_temporal requires a trained --importance-checkpoint')
        from .config import W,H
        def fn(obs):
            p=obs['poc']
            y_cur=raw_memmap[p,:W*H];y_prev=raw_memmap[p-1,:W*H] if p>0 else None
            act=np.asarray(obs['activity'],np.float32)
            act=np.clip(np.log((act+1e-6)/(np.median(act)+1e-6)),-4,4)/4
            p_imp=imp_model.predict(y_cur,y_prev,obs['qp'],act)
            t=int(obs['temporal_layer']);ref=bool(obs['reference'])
            if t<=2 and ref:return qg64_importance_action(p_imp,0.0,-3.0,4.0)
            return qg64_importance_action(p_imp,1.0,-1.0,5.0)
        return QG_SIZE,fn
    raise ValueError('Unknown headroom probe control: '+name)

def run_headroom_probe(output,toolchain,input_root,tools,*,profile=Profile(),controls=None,importance_checkpoint=None,max_encodes=0,device='cuda:0',rate_tolerance=0.02):
    """Run Stage-0 headroom probe on locked Val4 x 5 rates; never touches Test."""
    from .locked.data import VideoCatalog
    from .config import FB
    controls=list(controls) if controls else list(DEFAULT_CONTROLS)
    if importance_checkpoint and 'qg64_detector_free_temporal' not in controls:
        controls.append('qg64_detector_free_temporal')
    catalog=VideoCatalog(input_root,mode='mini',seed=20261111)
    catalog.check_available(('val',))
    val_videos=list(catalog.selected['val'])
    val_gt=validation_ground_truth(input_root,profile.frames)
    pairs=list(itertools.product(val_videos,RATES))
    needed=len(pairs)*(len(controls)+1)
    if max_encodes<needed:
        raise ValueError(f'Headroom probe requires --max-diagnostic-encodes >= {needed} ({len(pairs)} pairs x {len(controls)+1} methods); got {max_encodes}')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    imp_model=None;imp_ident=None
    if importance_checkpoint:
        imp_model,imp_ident=load_importance(importance_checkpoint,device='cpu')
    detector=open_detector(tools,device)
    token=uuid.uuid4().hex[:8]
    reward_cfg=RewardConfig('task-budget-v2',rate_tolerance=rate_tolerance)
    anchors={};results_by_ctrl={c:[] for c in controls}
    try:
        cache=out/'source_cache'
        for v,rate in pairs:
            source,boxes,_=prepared_clip(input_root,cache,v,profile.frames,detector,'val')
            anc,_=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=source,boxes=boxes,
                detector=detector,detector_identity=DETECTOR_ID,profile=profile,rate=rate,
                folder=out/'anchors'/f'{v}_{rate}',split='val',deterministic=True,
                reward_config=reward_cfg,validation_gt=val_gt[v])
            anchors[(v,rate)]=(anc,source,boxes)
        for ctrl in controls:
            for v,rate in pairs:
                anc,source,boxes=anchors[(v,rate)]
                raw=np.memmap(source,dtype=np.uint8,mode='r',shape=(profile.frames,FB))
                try:
                    grid,fn=_build_control_fn(ctrl,boxes,raw,imp_model)
                    res,_=run_episode(encoder=toolchain['encoder'],decoder=toolchain['decoder'],source=source,boxes=boxes,
                        detector=detector,detector_identity=DETECTOR_ID,profile=profile,rate=rate,
                        folder=out/'controls'/ctrl/f'{v}_{rate}',fixed=fn,anchor=anc,split='val',
                        deterministic=True,reward_config=reward_cfg,validation_gt=val_gt[v],action_grid=grid)
                finally:raw._mmap.close()
                results_by_ctrl[ctrl].append({'video':v,'rate':rate,'result':res})
        # Compute pooled COCO AP50:95, AP50, PCHIP BD-rate, BD-mAP, PSNR, cap rate per control
        summary={}
        for ctrl,rows in results_by_ctrl.items():
            rd_points=[]
            cap_pass=0;psnr_deltas=[]
            for rate in RATES:
                cur=sorted([x for x in rows if x['rate']==rate],key=lambda x:x['video'])
                gt=sum([x['result']['validation_ap']['ground_truth'] for x in cur],[])
                dur=sum(x['result']['identity']['profile']['frames']/x['result']['identity']['profile']['fps'] for x in cur)
                qpa_preds=sum([x['result']['anchor_validation_ap']['predictions'] for x in cur],[])
                cand_preds=sum([x['result']['validation_ap']['predictions'] for x in cur],[])
                qpa_kbps=sum(x['result']['anchor_bits'] for x in cur)/dur/1000.0
                cand_kbps=sum(x['result']['bits'] for x in cur)/dur/1000.0
                for x in cur:
                    if x['result']['clip_objective']['within_cap']:cap_pass+=1
                    anc_res=anchors[(x['video'],rate)][0]
                    psnr_deltas.append(x['result']['psnr_y_10bit']-anc_res['psnr_y_10bit'])
                rd_points.append({
                    'target_kbps':rate,
                    'qpa':{'actual_kbps':qpa_kbps,**coco_ap(gt,qpa_preds)},
                    'candidate':{'actual_kbps':cand_kbps,**coco_ap(gt,cand_preds)},
                    'delta_kbps_pct':100.0*(cand_kbps/qpa_kbps-1.0),
                })
            bd_50_95=bd_metrics([(p['qpa']['actual_kbps'],p['qpa']['ap50_95']) for p in rd_points],
                                [(p['candidate']['actual_kbps'],p['candidate']['ap50_95']) for p in rd_points])
            bd_50=bd_metrics([(p['qpa']['actual_kbps'],p['qpa']['ap50']) for p in rd_points],
                             [(p['candidate']['actual_kbps'],p['candidate']['ap50']) for p in rd_points])
            summary[ctrl]={'bd_ap50_95':bd_50_95,'bd_ap50':bd_50,'cap_pass':f'{cap_pass}/{len(pairs)}',
                           'all_caps_pass':cap_pass==len(pairs),'mean_delta_psnr_db':float(np.mean(psnr_deltas)),
                           'rd_curves':rd_points}
        report={'schema':'vvc-rl-headroom-probe/1','profile':asdict(profile),'controls':controls,
                'importance_identity':imp_ident,'validation_selection':VALIDATION_SELECTION,
                'test_used':False,'summary':summary}
        atomic_json(out/'HEADROOM_PROBE.json',report)
        print('HEADROOM_PROBE_COMPLETE',json.dumps({k:{'bd_rate_50_95':v['bd_ap50_95']['bd_rate_percent'],'bd_ap_50_95_pp':v['bd_ap50_95']['bd_ap_pp'],'cap':v['cap_pass'],'dPSNR':round(v['mean_delta_psnr_db'],3)} for k,v in summary.items()},indent=2),flush=True)
        return report
    finally:
        detector.close()
        export_run(out,out.parent/f'VVC_RL_HEADROOM_{out.name}_{token}_SAFE.zip')

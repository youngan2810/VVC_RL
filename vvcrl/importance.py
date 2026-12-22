"""Stage-1 Detector-Free Lightweight Importance Predictor (ImportanceNet) for D5.

Predicts a soft spatial task-importance map p_imp in (0, 1)^(5x8) on the QG64
grid using ONLY cheap encoder-side inputs (downsampled luma Y, frame difference
|Y_t - Y_{t-1}|, and native VVenC CTU QP/activity mapped to QG64). No object
detector runs at the encoder during inference.

Trained strictly on the locked 16 Train videos with authenticated Train GT
labels (mot_labels.parquet); Validation (4 videos) is used only for checkpoint
selection and reporting; Test is never accessed.
"""
from pathlib import Path
import hashlib,json,math,time
import numpy as np
import torch
from torch import nn
from .config import W,H,FB,CTU,NY,NX,QG_SIZE,QG_NY,QG_NX,QG_N,atomic_json,digest

IMPORTANCE_SCHEMA='vvc-rl-importance-qg64/1'
IMPORTANCE_V2_QG64_SCHEMA='vvc-rl-importance-qg64/2'

def downsample_yuv_pair(raw_yuv_u8,prev_y_u8=None):
    """Convert raw I420 frame (480x320) + optional prev Y -> (4, 80, 120) float32 [Y, U, V, |dY|]."""
    raw=np.asarray(raw_yuv_u8,np.uint8).ravel()
    y=raw[:W*H].astype(np.float32).reshape(H,W)
    y_ds=y.reshape(80,4,120,4).mean(axis=(1,3))/255.0
    if raw.size>=FB:
        u=raw[W*H:W*H+(W*H)//4].astype(np.float32).reshape(H//2,W//2)
        v=raw[W*H+(W*H)//4:FB].astype(np.float32).reshape(H//2,W//2)
        u_ds=(u.reshape(80,2,120,2).mean(axis=(1,3))-128.0)/128.0
        v_ds=(v.reshape(80,2,120,2).mean(axis=(1,3))-128.0)/128.0
    else:
        u_ds=np.zeros((80,120),np.float32);v_ds=np.zeros((80,120),np.float32)
    if prev_y_u8 is None:
        diff_ds=np.zeros((80,120),np.float32)
    else:
        py=np.asarray(prev_y_u8,np.float32).ravel()[:W*H].reshape(H,W)
        diff_ds=(np.abs(y-py)/219.0).reshape(80,4,120,4).mean(axis=(1,3))
    return np.stack([y_ds,u_ds,v_ds,diff_ds],axis=0).astype(np.float32)

def ctu128_to_qg64(arr):
    """Exact spatial projection from (3, 4) CTU128 grid to (5, 8) QG64 grid."""
    a=np.asarray(arr,np.float32).reshape(NY,NX)
    out=np.empty((QG_NY,QG_NX),np.float32)
    for qy in range(QG_NY):
        cy=min(NY-1,(qy*QG_SIZE)//CTU)
        for qx in range(QG_NX):
            cx=min(NX-1,(qx*QG_SIZE)//CTU)
            out[qy,qx]=a[cy,cx]
    return out

def downsample_luma_pair(y_u8,prev_y_u8=None):
    """Convert raw 320x480 Y plane (+ optional previous Y) -> (2, 80, 120) float32."""
    y=np.asarray(y_u8,np.float32).reshape(H,W)
    y_ds=y.reshape(80,4,120,4).mean(axis=(1,3))/255.0
    if prev_y_u8 is None:
        diff_ds=np.zeros((80,120),np.float32)
    else:
        py=np.asarray(prev_y_u8,np.float32).reshape(H,W)
        diff=np.abs(y-py)/219.0
        diff_ds=diff.reshape(80,4,120,4).mean(axis=(1,3))
    return np.stack([y_ds,diff_ds],axis=0).astype(np.float32)

def luma_local_activity_qg64(y_u8):
    """Lightweight luma variance proxy on QG64 (5,8) used during Stage-1 offline training."""
    y=np.asarray(y_u8,np.float32).reshape(H,W)
    act=np.empty((QG_NY,QG_NX),np.float32)
    for qy in range(QG_NY):
        y0,y1=qy*QG_SIZE,min(H,(qy+1)*QG_SIZE)
        for qx in range(QG_NX):
            x0,x1=qx*QG_SIZE,min(W,(qx+1)*QG_SIZE)
            act[qy,qx]=float(np.var(y[y0:y1,x0:x1]))
    med=float(np.median(act))+1e-6
    return np.clip(np.log((act+1e-6)/med),-4.0,4.0)/4.0

def gt_boxes_to_qg64_target(boxes):
    """Build (5,8) binary car target + small-car priority weights for Stage-1 training."""
    target=np.zeros((QG_NY,QG_NX),np.float32)
    weight=np.ones((QG_NY,QG_NX),np.float32)
    for b in boxes:
        x1,y1,x2,y2=map(float,b[:4])
        if x2<=x1 or y2<=y1:continue
        area_frac=max((x2-x1)*(y2-y1)/(W*H),1e-6)
        # Upweight small distant cars (most vulnerable to VVC quantization).
        boost=float(np.clip(1.5+1.5*(1.0-min(1.0,math.sqrt(area_frac)*3.0)),1.5,3.0))
        left=max(0,int(math.floor(x1/QG_SIZE)))
        top=max(0,int(math.floor(y1/QG_SIZE)))
        right=min(QG_NX,int(math.ceil(x2/QG_SIZE)))
        bottom=min(QG_NY,int(math.ceil(y2/QG_SIZE)))
        if right>left and bottom>top:
            target[top:bottom,left:right]=1.0
            weight[top:bottom,left:right]=np.maximum(weight[top:bottom,left:right],boost)
    return target,weight

class ImportanceNet(nn.Module):
    """~18K-parameter CNN predicting QG64 car importance map (<0.5ms/frame)."""
    def __init__(self):
        super().__init__()
        self.visual=nn.Sequential(
            nn.Conv2d(2,16,kernel_size=3,stride=2,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,24,kernel_size=3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,32,kernel_size=3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
            nn.AdaptiveAvgPool2d((QG_NY,QG_NX)),
        )
        self.fuse=nn.Sequential(
            nn.Conv2d(34,32,kernel_size=3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,1,kernel_size=1),
        )
    def forward(self,luma_pair,encoder_qg):
        """luma_pair: (B,2,80,120), encoder_qg: (B,2,5,8) -> logits (B,5,8)."""
        v=self.visual(luma_pair)
        return self.fuse(torch.cat([v,encoder_qg],dim=1)).squeeze(1)
    @torch.inference_mode()
    def predict(self,y_u8,prev_y_u8,qp_ctu_or_qg,act_ctu_or_qg):
        lp=torch.from_numpy(downsample_luma_pair(y_u8,prev_y_u8)).unsqueeze(0)
        qp=np.asarray(qp_ctu_or_qg,np.float32)
        act=np.asarray(act_ctu_or_qg,np.float32)
        if qp.size==NY*NX:qp=ctu128_to_qg64(qp)
        else:qp=qp.reshape(QG_NY,QG_NX)
        if act.size==NY*NX:act=ctu128_to_qg64(act)
        else:act=act.reshape(QG_NY,QG_NX)
        eq=torch.from_numpy(np.stack([qp/63.0,act],axis=0).astype(np.float32)).unsqueeze(0)
        device=next(self.parameters()).device
        logits=self.forward(lp.to(device),eq.to(device))
        return torch.sigmoid(logits)[0].detach().cpu().numpy().astype(np.float32)

class ImportanceNetV2QG64(nn.Module):
    """~54K-parameter YUV+motion CNN predicting QG64 (5x8) car importance with zero domain shift.

    Uses identical (Y, U, V, |dY|) + QG64 luma local activity at both offline training and online VVC
    inference, eliminating the v1 qp_proxy=0.5 train/inference mismatch while keeping the zero-overhead
    QG64 (5x8) grid.
    """
    schema=IMPORTANCE_V2_QG64_SCHEMA
    def __init__(self):
        super().__init__()
        self.s1=nn.Sequential(
            nn.Conv2d(4,24,kernel_size=3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,24,kernel_size=3,stride=1,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
        )
        self.s2=nn.Sequential(
            nn.Conv2d(24,36,kernel_size=3,stride=2,padding=1),nn.GroupNorm(6,36),nn.SiLU(),
            nn.Conv2d(36,36,kernel_size=3,stride=1,padding=1),nn.GroupNorm(6,36),nn.SiLU(),
        )
        self.s3=nn.Sequential(
            nn.Conv2d(36,48,kernel_size=3,stride=2,padding=1),nn.GroupNorm(6,48),nn.SiLU(),
            nn.AdaptiveAvgPool2d((QG_NY,QG_NX)),
        )
        self.fuse=nn.Sequential(
            nn.Conv2d(49,48,kernel_size=3,padding=1),nn.GroupNorm(6,48),nn.SiLU(),
            nn.Conv2d(48,1,kernel_size=1),
        )
    def forward(self,yuv_pair,act_qg64):
        """yuv_pair: (B,4,80,120), act_qg64: (B,1,5,8) -> logits (B,5,8)."""
        v=self.s3(self.s2(self.s1(yuv_pair)))
        return self.fuse(torch.cat([v,act_qg64],dim=1)).squeeze(1)
    @torch.inference_mode()
    def predict_yuv(self,raw_yuv_u8,prev_y_u8=None,act_qg64=None):
        yp=torch.from_numpy(downsample_yuv_pair(raw_yuv_u8,prev_y_u8)).unsqueeze(0)
        if act_qg64 is None:
            act=luma_local_activity_qg64(np.asarray(raw_yuv_u8,np.uint8).ravel()[:W*H])
        else:
            act=np.asarray(act_qg64,np.float32).reshape(QG_NY,QG_NX)
        aq=torch.from_numpy(act[None,None,:,:].astype(np.float32))
        device=next(self.parameters()).device
        logits=self.forward(yp.to(device),aq.to(device))
        return torch.sigmoid(logits)[0].detach().cpu().numpy().astype(np.float32)
    @torch.inference_mode()
    def predict_yuv_batch(self,raw_yuv_batch,prev_y_batch=None,act_qg64_batch=None):
        """GPU-vectorized batched QG64 inference matching predict_yuv numerically (<1e-5)."""
        frames=list(raw_yuv_batch)
        if not frames:
            return np.empty((0,QG_NY,QG_NX),np.float32)
        b=len(frames)
        if prev_y_batch is None:
            prevs=[None]*b
        else:
            prevs=list(prev_y_batch)
            if len(prevs)!=b:raise ValueError('prev_y_batch length mismatch')
        device=next(self.parameters()).device
        y_px=W*H
        uv_px=y_px//4
        raw_arrs=[np.asarray(f,np.uint8).ravel() for f in frames]
        has_uv=all(a.size>=FB for a in raw_arrs)
        if has_uv:
            raw_np=np.stack([a[:FB] for a in raw_arrs],axis=0)
            raw_t=torch.from_numpy(raw_np).to(device=device,dtype=torch.float32,non_blocking=True)
            y_t=raw_t[:,:y_px].reshape(b,H,W)
            u_t=raw_t[:,y_px:y_px+uv_px].reshape(b,H//2,W//2)
            v_t=raw_t[:,y_px+uv_px:FB].reshape(b,H//2,W//2)
            u_ds=(u_t.reshape(b,80,2,120,2).mean(dim=(2,4))-128.0)/128.0
            v_ds=(v_t.reshape(b,80,2,120,2).mean(dim=(2,4))-128.0)/128.0
        else:
            raw_np=np.stack([a[:y_px] for a in raw_arrs],axis=0)
            y_t=torch.from_numpy(raw_np).to(device=device,dtype=torch.float32,non_blocking=True).reshape(b,H,W)
            u_ds=torch.zeros((b,80,120),device=device,dtype=torch.float32)
            v_ds=torch.zeros((b,80,120),device=device,dtype=torch.float32)
        y_ds=y_t.reshape(b,80,4,120,4).mean(dim=(2,4))/255.0
        has_prev_idx=[i for i,p in enumerate(prevs) if p is not None]
        diff_ds=torch.zeros((b,80,120),device=device,dtype=torch.float32)
        if has_prev_idx:
            prev_np=np.stack([np.asarray(prevs[i],np.uint8).ravel()[:y_px] for i in has_prev_idx],axis=0)
            py_t=torch.from_numpy(prev_np).to(device=device,dtype=torch.float32,non_blocking=True).reshape(len(has_prev_idx),H,W)
            idx_t=torch.tensor(has_prev_idx,device=device,dtype=torch.long)
            diff_ds[idx_t]=(torch.abs(y_t[idx_t]-py_t)/219.0).reshape(len(has_prev_idx),80,4,120,4).mean(dim=(2,4))
        yp=torch.stack([y_ds,u_ds,v_ds,diff_ds],dim=1)
        if act_qg64_batch is None:
            left_cols=QG_NX-1
            split_x=left_cols*QG_SIZE
            var_l=y_t[:,:,:split_x].reshape(b,QG_NY,QG_SIZE,left_cols,QG_SIZE).var(dim=(2,4),unbiased=False)
            var_r=y_t[:,:,split_x:].reshape(b,QG_NY,QG_SIZE,1,W-split_x).var(dim=(2,4),unbiased=False)
            act=torch.cat([var_l,var_r],dim=2)
            s_act=torch.sort(act.reshape(b,QG_N),dim=1).values
            mid=QG_N//2
            med=0.5*(s_act[:,mid-1]+s_act[:,mid])+1e-6 if (QG_N%2==0) else s_act[:,mid]+1e-6
            aq=(torch.log((act+1e-6)/med[:,None,None]).clamp(-4.0,4.0)/4.0).unsqueeze(1)
        else:
            aq_arr=np.asarray(act_qg64_batch,np.float32)
            if aq_arr.shape!=(b,QG_NY,QG_NX):raise ValueError('act_qg64_batch shape mismatch')
            aq=torch.from_numpy(aq_arr[:,None,:,:]).to(device=device,dtype=torch.float32,non_blocking=True)
        logits=self.forward(yp,aq)
        return torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)

def importance_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def save_importance(path,model,meta):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    w_sha=importance_hash(model)
    schema=getattr(model,'schema',IMPORTANCE_SCHEMA)
    payload={'schema':schema,'model':model.state_dict(),'model_sha256':w_sha,'meta':meta}
    torch.save(payload,tmp);tmp.replace(p)
    atomic_json(p.with_suffix('.identity.json'),{'schema':schema,'sha256':digest(p),'model_sha256':w_sha,'meta':meta})
    return w_sha

def load_importance(path,expected_sha256=None,device='cpu'):
    p=Path(path)
    ident_path=p.with_suffix('.identity.json')
    if not ident_path.is_file():raise ValueError('Missing importance checkpoint identity sidecar: '+str(ident_path))
    ident=json.loads(ident_path.read_text(encoding='utf-8'))
    file_sha=digest(p)
    schema=ident.get('schema')
    if schema not in (IMPORTANCE_SCHEMA,IMPORTANCE_V2_QG64_SCHEMA) or ident.get('sha256')!=file_sha:
        raise ValueError('Importance checkpoint digest/schema mismatch')
    if expected_sha256 is not None and file_sha!=expected_sha256:
        raise ValueError('Importance checkpoint SHA256 differs from expected binding')
    ckpt=torch.load(p,map_location=device,weights_only=True)
    if ckpt.get('schema')!=schema or ckpt.get('model_sha256')!=ident.get('model_sha256'):
        raise ValueError('Importance checkpoint payload mismatch')
    model=(ImportanceNetV2QG64() if schema==IMPORTANCE_V2_QG64_SCHEMA else ImportanceNet()).to(device)
    model.load_state_dict(ckpt['model'])
    if importance_hash(model)!=ckpt['model_sha256']:
        raise ValueError('Importance model weights hash mismatch')
    model.eval()
    return model,ident

def _roc_auc(y_true,y_score):
    y_true=np.asarray(y_true,np.float64).ravel();y_score=np.asarray(y_score,np.float64).ravel()
    pos=y_true>0.5;neg=~pos
    n_pos=int(pos.sum());n_neg=int(neg.sum())
    if n_pos==0 or n_neg==0:return None
    order=np.argsort(y_score)
    ranks=np.empty_like(order,dtype=np.float64)
    ranks[order]=np.arange(1,len(y_score)+1,dtype=np.float64)
    return float((ranks[pos].sum()-n_pos*(n_pos+1)/2.0)/(n_pos*n_neg))

def evaluate_importance(model,samples,device='cpu'):
    model.eval()
    preds=[];targets=[]
    with torch.inference_mode():
        for i in range(0,len(samples),64):
            batch=samples[i:i+64]
            lp=torch.from_numpy(np.stack([s['luma_pair'] for s in batch])).to(device)
            eq=torch.from_numpy(np.stack([s['encoder_qg'] for s in batch])).to(device)
            logits=model(lp,eq)
            preds.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(np.stack([s['target'] for s in batch]))
    p=np.concatenate(preds,axis=0);y=np.concatenate(targets,axis=0)
    bce=float(-np.mean(y*np.log(np.clip(p,1e-6,1.0))+(1-y)*np.log(np.clip(1-p,1e-6,1.0))))
    def metrics_at(th):
        pr=p>=th;gt=y>0.5
        tp=int((pr&gt).sum());fp=int((pr&~gt).sum());fn=int((~pr&gt).sum())
        prec=tp/(tp+fp) if (tp+fp) else 0.0
        rec=tp/(tp+fn) if (tp+fn) else 0.0
        f1=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 1.0
        return {'precision':float(prec),'recall':float(rec),'f1':float(f1)}
    return {'bce':bce,'roc_auc':_roc_auc(y,p),'at_0.3':metrics_at(0.3),'at_0.5':metrics_at(0.5),'samples':len(samples)}

def train_importance_model(input_root,output,*,frames=256,epochs=30,lr=1e-3,batch_size=32,seed=20261120,device='cuda:0',dataset_mode='mini'):
    """Train Stage-1 detector-free ImportanceNet strictly on locked train GT labels."""
    from .locked.data import VideoCatalog
    from .data import training_ground_truth,validation_ground_truth
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if device.startswith('cuda') and not torch.cuda.is_available():device='cpu'
    torch.manual_seed(seed);np.random.seed(seed)
    catalog=VideoCatalog(input_root,mode=dataset_mode,seed=20261111)
    catalog.check_available(('train','val'))
    gt_by_split={'train':training_ground_truth(input_root,frames,dataset_mode=dataset_mode),'val':validation_ground_truth(input_root,frames,dataset_mode=dataset_mode)}
    cache_dir=out/'yuv_cache';cache_dir.mkdir(exist_ok=True)
    datasets={'train':[],'val':[]}
    for split in ('train','val'):
        for vid in catalog.selected[split]:
            yuv=cache_dir/f'{split}_{vid}_{frames}.yuv'
            if not yuv.is_file() or yuv.stat().st_size!=frames*FB:
                if catalog.prepare(vid,yuv,frames)!=frames:raise ValueError('Prepared clip shorter than required: '+vid)
            raw=np.memmap(yuv,dtype=np.uint8,mode='r',shape=(frames,FB))
            try:
                for row in gt_by_split[split][vid]['frames']:
                    poc=int(row['poc'])
                    y_cur=raw[poc,:W*H];y_prev=raw[poc-1,:W*H] if poc>0 else None
                    lp=downsample_luma_pair(y_cur,y_prev)
                    act=luma_local_activity_qg64(y_cur)
                    qp_proxy=np.full((QG_NY,QG_NX),0.5,np.float32)
                    eq=np.stack([qp_proxy,act],axis=0).astype(np.float32)
                    tgt,wgt=gt_boxes_to_qg64_target(row['boxes'])
                    datasets[split].append({'luma_pair':lp,'encoder_qg':eq,'target':tgt,'weight':wgt,'video':vid,'poc':poc})
            finally:raw._mmap.close()
    model=ImportanceNet().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(epochs,1))
    best_score=-1.0;best_state=None;history=[]
    rng=np.random.default_rng(seed)
    started=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train();order=rng.permutation(len(datasets['train']));losses=[]
        for i in range(0,len(order),batch_size):
            idx=order[i:i+batch_size];batch=[datasets['train'][int(j)] for j in idx]
            lp=torch.from_numpy(np.stack([s['luma_pair'] for s in batch])).to(device)
            eq=torch.from_numpy(np.stack([s['encoder_qg'] for s in batch])).to(device)
            # Random horizontal flip augmentation (preserves driving-scene geometry)
            if rng.random()<0.5:
                lp=torch.flip(lp,dims=[-1]);eq=torch.flip(eq,dims=[-1])
                tgt=torch.flip(torch.from_numpy(np.stack([s['target'] for s in batch])).to(device),dims=[-1])
                wgt=torch.flip(torch.from_numpy(np.stack([s['weight'] for s in batch])).to(device),dims=[-1])
            else:
                tgt=torch.from_numpy(np.stack([s['target'] for s in batch])).to(device)
                wgt=torch.from_numpy(np.stack([s['weight'] for s in batch])).to(device)
            # Channel dropout on encoder_qg so network stays robust across bitrates/QPs
            if rng.random()<0.3:eq=eq*0.0
            else:eq[:,0]=eq[:,0]+torch.empty((len(batch),1,1),device=device).uniform_(-0.25,0.25)
            logits=model(lp,eq)
            bce=nn.functional.binary_cross_entropy_with_logits(logits,tgt,reduction='none')
            bce_loss=(bce*wgt).sum()/wgt.sum().clamp_min(1.0)
            prob=torch.sigmoid(logits)
            inter=(prob*tgt).sum(dim=(1,2))
            dice_loss=1.0-((2.0*inter+1.0)/(prob.sum(dim=(1,2))+tgt.sum(dim=(1,2))+1.0)).mean()
            loss=bce_loss+0.5*dice_loss
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.0);opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        val_m=evaluate_importance(model,datasets['val'],device=device)
        score=val_m['roc_auc'] if val_m['roc_auc'] is not None else val_m['at_0.5']['f1']
        history.append({'epoch':ep,'train_loss':float(np.mean(losses)),'val':val_m})
        if score>best_score:
            best_score=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    # Measure single-frame CPU latency for thesis reporting
    dummy_y=np.zeros(W*H,np.uint8);dummy_q=np.full((NY,NX),32.0,np.float32);dummy_a=np.zeros((NY,NX),np.float32)
    cpu_model=ImportanceNet();cpu_model.load_state_dict(best_state);cpu_model.eval()
    t0=time.perf_counter()
    for _ in range(50):cpu_model.predict(dummy_y,dummy_y,dummy_q,dummy_a)
    cpu_ms=(time.perf_counter()-t0)*1000.0/50.0
    final_val=evaluate_importance(cpu_model,datasets['val'],device='cpu')
    meta={'train_videos':list(catalog.selected['train']),'val_videos':list(catalog.selected['val']),
          'train_samples':len(datasets['train']),'val_samples':len(datasets['val']),'frames':frames,
          'epochs':epochs,'seed':seed,'val_metrics':final_val,'cpu_latency_ms_per_frame':cpu_ms,
          'parameters':int(sum(p.numel() for p in cpu_model.parameters())),'test_used':False}
    ckpt_path=out/'importance.pt'
    save_importance(ckpt_path,cpu_model,meta)
    report={'schema':IMPORTANCE_SCHEMA,'checkpoint':str(ckpt_path),'checkpoint_sha256':digest(ckpt_path),
            'elapsed_seconds':time.perf_counter()-started,'meta':meta,'history':history}
    atomic_json(out/'IMPORTANCE_REPORT.json',report)
    print('IMPORTANCE_TRAIN_COMPLETE',json.dumps({'val':final_val,'cpu_ms':round(cpu_ms,3),'params':meta['parameters']}),flush=True)
    return report

def evaluate_importance_v2_qg64(model,samples,device='cpu'):
    model.eval()
    preds=[];targets=[]
    with torch.inference_mode():
        for i in range(0,len(samples),64):
            batch=samples[i:i+64]
            yp=torch.from_numpy(np.stack([s['yuv_pair'] for s in batch])).to(device)
            aq=torch.from_numpy(np.stack([s['act_qg64'] for s in batch])).to(device)
            preds.append(torch.sigmoid(model(yp,aq)).cpu().numpy())
            targets.append(np.stack([s['target'] for s in batch]))
    p=np.concatenate(preds,axis=0);y=np.concatenate(targets,axis=0)
    bce=float(-np.mean(y*np.log(np.clip(p,1e-6,1.0))+(1-y)*np.log(np.clip(1-p,1e-6,1.0))))
    def metrics_at(th):
        pr=p>=th;gt=y>0.5
        tp=int((pr&gt).sum());fp=int((pr&~gt).sum());fn=int((~pr&gt).sum())
        prec=tp/(tp+fp) if (tp+fp) else 0.0
        rec=tp/(tp+fn) if (tp+fn) else 0.0
        f1=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 1.0
        return {'precision':float(prec),'recall':float(rec),'f1':float(f1)}
    return {'bce':bce,'roc_auc':_roc_auc(y,p),'at_0.3':metrics_at(0.3),'at_0.5':metrics_at(0.5),'samples':len(samples)}

def train_importance_v2_qg64_model(input_root,output,*,frames=256,epochs=45,lr=1.5e-3,batch_size=32,seed=20261120,device='cuda:0',dataset_mode='full'):
    """Train Stage-1 YUV QG64 (5x8) ImportanceNetV2QG64 strictly on locked train GT (zero domain shift)."""
    from .locked.data import VideoCatalog
    from .data import training_ground_truth,validation_ground_truth
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if device.startswith('cuda') and not torch.cuda.is_available():device='cpu'
    torch.manual_seed(seed);np.random.seed(seed)
    catalog=VideoCatalog(input_root,mode=dataset_mode,seed=20261111)
    catalog.check_available(('train','val'))
    gt_by_split={'train':training_ground_truth(input_root,frames,dataset_mode=dataset_mode),'val':validation_ground_truth(input_root,frames,dataset_mode=dataset_mode)}
    cache_dir=out/'yuv_cache';cache_dir.mkdir(exist_ok=True)
    datasets={'train':[],'val':[]}
    for split in ('train','val'):
        for vid in catalog.selected[split]:
            yuv=cache_dir/f'{split}_{vid}_{frames}.yuv'
            if not yuv.is_file() or yuv.stat().st_size!=frames*FB:
                if catalog.prepare(vid,yuv,frames)!=frames:raise ValueError('Prepared clip shorter than required: '+vid)
            raw=np.memmap(yuv,dtype=np.uint8,mode='r',shape=(frames,FB))
            try:
                for row in gt_by_split[split][vid]['frames']:
                    poc=int(row['poc'])
                    raw_cur=raw[poc];prev_y=raw[poc-1,:W*H] if poc>0 else None
                    yp=downsample_yuv_pair(raw_cur,prev_y)
                    act=luma_local_activity_qg64(raw_cur[:W*H])[None,:,:]
                    tgt,wgt=gt_boxes_to_qg64_target(row['boxes'])
                    datasets[split].append({'yuv_pair':yp,'act_qg64':act,'target':tgt,'weight':wgt,'video':vid,'poc':poc})
            finally:
                raw._mmap.close();del raw
                if yuv.exists():yuv.unlink()
    try:cache_dir.rmdir()
    except OSError:pass
    model=ImportanceNetV2QG64().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=2e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(epochs,1))
    best_score=-1.0;best_state=None;history=[]
    rng=np.random.default_rng(seed)
    started=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train();order=rng.permutation(len(datasets['train']));losses=[]
        for i in range(0,len(order),batch_size):
            idx=order[i:i+batch_size];batch=[datasets['train'][int(j)] for j in idx]
            yp=torch.from_numpy(np.stack([s['yuv_pair'] for s in batch])).to(device)
            aq=torch.from_numpy(np.stack([s['act_qg64'] for s in batch])).to(device)
            tgt=torch.from_numpy(np.stack([s['target'] for s in batch])).to(device)
            wgt=torch.from_numpy(np.stack([s['weight'] for s in batch])).to(device)
            if rng.random()<0.5:
                yp=torch.flip(yp,dims=[-1]);aq=torch.flip(aq,dims=[-1])
                tgt=torch.flip(tgt,dims=[-1]);wgt=torch.flip(wgt,dims=[-1])
            if rng.random()<0.5:
                gain=torch.empty((len(batch),1,1),device=device).uniform_(0.88,1.12)
                bias=torch.empty((len(batch),1,1),device=device).uniform_(-0.06,0.06)
                yp[:,0]=(yp[:,0]*gain+bias).clamp(0.0,1.0)
            logits=model(yp,aq)
            bce=nn.functional.binary_cross_entropy_with_logits(logits,tgt,reduction='none')
            bce_loss=(bce*wgt).sum()/wgt.sum().clamp_min(1.0)
            prob=torch.sigmoid(logits)
            inter=(prob*tgt).sum(dim=(1,2))
            dice_loss=1.0-((2.0*inter+1.0)/(prob.sum(dim=(1,2))+tgt.sum(dim=(1,2))+1.0)).mean()
            loss=bce_loss+0.5*dice_loss
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.0);opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        val_m=evaluate_importance_v2_qg64(model,datasets['val'],device=device)
        score=val_m['roc_auc'] if val_m['roc_auc'] is not None else val_m['at_0.5']['f1']
        history.append({'epoch':ep,'train_loss':float(np.mean(losses)),'val':val_m})
        if score>best_score:
            best_score=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    dummy_raw=np.full(FB,128,np.uint8)
    cpu_model=ImportanceNetV2QG64();cpu_model.load_state_dict(best_state);cpu_model.eval()
    t0=time.perf_counter()
    for _ in range(50):cpu_model.predict_yuv(dummy_raw,dummy_raw[:W*H])
    cpu_ms=(time.perf_counter()-t0)*1000.0/50.0
    gpu_ms=None
    if device.startswith('cuda'):
        torch.cuda.synchronize();t1=time.perf_counter()
        for _ in range(50):model.predict_yuv(dummy_raw,dummy_raw[:W*H])
        torch.cuda.synchronize();gpu_ms=(time.perf_counter()-t1)*1000.0/50.0
    final_val=evaluate_importance_v2_qg64(cpu_model,datasets['val'],device='cpu')
    meta={'train_videos':list(catalog.selected['train']),'val_videos':list(catalog.selected['val']),
          'train_samples':len(datasets['train']),'val_samples':len(datasets['val']),'frames':frames,
          'dataset_mode':dataset_mode,'epochs':epochs,'seed':seed,'val_metrics':final_val,
          'cpu_latency_ms_per_frame':cpu_ms,'gpu_latency_ms_per_frame':gpu_ms,
          'parameters':int(sum(p.numel() for p in cpu_model.parameters())),'test_used':False}
    ckpt_path=out/'importance_v2_qg64.pt'
    save_importance(ckpt_path,cpu_model,meta)
    report={'schema':IMPORTANCE_V2_QG64_SCHEMA,'checkpoint':str(ckpt_path),'checkpoint_sha256':digest(ckpt_path),
            'elapsed_seconds':time.perf_counter()-started,'meta':meta,'history':history}
    atomic_json(out/'IMPORTANCE_V2_QG64_REPORT.json',report)
    print('IMPORTANCE_V2_QG64_COMPLETE',json.dumps({'val':final_val,'cpu_ms':round(cpu_ms,3),'gpu_ms':round(gpu_ms,3) if gpu_ms else None,'params':meta['parameters']}),flush=True)
    return report

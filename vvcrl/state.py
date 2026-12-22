import math
import numpy as np
from .config import (W,H,CTU,NX,NY,QG_SIZE,QG_NY,QG_NX,FB,LEGACY_STATE,FEEDBACK_STATE,D5_STATE,is_d5,
                     state_shape,uses_feedback,uses_online_budget,action_grid_size,grid_dims,
                     RewardConfig,ONLINE_REWARD,resolve_reward_config)
from .locked.method import boxes_checked
from .reward import online_cap
from .importance import ImportanceNetV2QG64,ctu128_to_qg64,luma_local_activity_qg64

def areas(grid=CTU):
    ny=(H+grid-1)//grid;nx=(W+grid-1)//grid
    return np.outer([min(grid,H-y*grid) for y in range(ny)],[min(grid,W-x*grid) for x in range(nx)])

def pool(image,grid=CTU):
    ny=(H+grid-1)//grid;nx=(W+grid-1)//grid
    return np.asarray([[image[y*grid:min(H,(y+1)*grid),x*grid:min(W,(x+1)*grid)].mean() for x in range(nx)] for y in range(ny)],np.float32)

def _pool_qg64(image):
    """Vectorized QG64 mean pool for 320x480 matching pool(image, 64) identically."""
    split_x=(QG_NX-1)*QG_SIZE
    left=image[:,:split_x].reshape(QG_NY,QG_SIZE,QG_NX-1,QG_SIZE).mean(axis=(1,3))
    right=image[:,split_x:].reshape(QG_NY,QG_SIZE,1,W-split_x).mean(axis=(1,3))
    return np.concatenate([left,right],axis=1).astype(np.float32,copy=False)

def _analytic_importance_prior(y_u8,activity_qg):
    """Deterministic detector-free spatial prior fallback when no trained ImportanceNet is supplied."""
    # Mild road-horizon + visual-activity prior in (0, 1)^(5, 8) (used only in CPU unit tests)
    yy=np.linspace(0.0,1.0,QG_NY,dtype=np.float32)[:,None]
    horizon=np.exp(-((yy-0.55)/0.28)**2)
    act_s=1.0/(1.0+np.exp(-2.0*np.asarray(activity_qg,np.float32)))
    return np.clip(0.15+0.55*horizon*act_s,0.01,0.99).astype(np.float32)

class StateBuilder:
    def __init__(self,source,boxes,frames,rate,price,state_version=LEGACY_STATE,reward_config=None,importance_model=None):
        self.state_version=state_version;state_shape(state_version)
        self.reward_config=reward_config or resolve_reward_config(state_version)
        self.reward_config.validate()
        if uses_online_budget(state_version) and not self.reward_config.online:raise ValueError('Online state requires online budget reward')
        self.grid=action_grid_size(state_version)
        self.ny,self.nx,_=grid_dims(state_version)
        self._areas_grid=areas(self.grid)
        self._areas_qg_norm=(areas(QG_SIZE)/float(QG_SIZE**2)).astype(np.float32)
        self.previous_qp=np.zeros((self.ny,self.nx),np.float32);self.previous_response=np.zeros_like(self.previous_qp)
        self.previous_roi=np.zeros((self.ny,self.nx),bool);self.feedback_global=np.zeros(3,np.float32);self.pending=None
        self.frames,self.rate,self.price=frames,rate,float(price)
        # D5/D5.1 is strictly detector-free at inference: never retain source detector boxes.
        self.boxes=None if is_d5(state_version) else boxes
        self.importance_model=importance_model
        self._imp_gop_cache={}
        self._imp_gop_size=32
        self.raw=np.memmap(source,dtype=np.uint8,mode='r',shape=(frames,FB))
        self.budget=rate*1000*frames/30
        self.last_action=np.zeros((self.ny,self.nx),np.float32);self.last_bits=0;self.last_poc=0;self.used=0;self.k=0

    def _build_d5(self,event):
        p=event['poc']
        qp_ctu=np.asarray(event['qp'],np.float32).reshape(NY,NX)
        act_ctu=np.asarray(event['activity'],np.float32).reshape(NY,NX)
        if (act_ctu<0).any() or not np.isfinite(act_ctu).all():raise ValueError('Invalid live QPA activity')
        act_norm=np.clip(np.log((act_ctu+1e-6)/(np.median(act_ctu)+1e-6)),-4,4)/4
        qp_qg=ctu128_to_qg64(qp_ctu)
        act_qg=ctu128_to_qg64(act_norm)
        y_u8=self.raw[p,:W*H]
        prev_y_u8=self.raw[p-1,:W*H] if p else None
        if self.importance_model is not None:
            if isinstance(self.importance_model,ImportanceNetV2QG64):
                p_imp=self._imp_gop_cache.get(p)
                if p_imp is None:
                    g_start=(p//self._imp_gop_size)*self._imp_gop_size
                    g_end=min(self.frames,g_start+self._imp_gop_size)
                    raw_chunk=[self.raw[i] for i in range(g_start,g_end)]
                    prev_chunk=[self.raw[i-1,:W*H] if i>0 else None for i in range(g_start,g_end)]
                    maps=self.importance_model.predict_yuv_batch(raw_chunk,prev_chunk)
                    for idx,i in enumerate(range(g_start,g_end)):
                        self._imp_gop_cache[i]=maps[idx]
                    p_imp=self._imp_gop_cache[p]
            else:
                p_imp=self.importance_model.predict(y_u8,prev_y_u8,qp_ctu,act_norm)
        else:
            p_imp=_analytic_importance_prior(y_u8,act_qg)
        p_imp=np.clip(np.asarray(p_imp,np.float32).reshape(QG_NY,QG_NX),0.0,1.0)
        # Local spatial contrast of importance map (helps separate car core vs border)
        p_pad=np.pad(p_imp,1,mode='edge')
        p_nbr=0.25*(p_pad[:-2,1:-1]+p_pad[2:,1:-1]+p_pad[1:-1,:-2]+p_pad[1:-1,2:])
        p_grad=np.clip(p_imp-p_nbr,-1.0,1.0).astype(np.float32)
        y=y_u8.reshape(H,W).astype(np.float32)
        difference=np.abs(y-prev_y_u8.reshape(H,W).astype(np.float32))/219.0 if p else np.zeros_like(y)
        self.pending=(self.k,p,p_imp.copy(),qp_qg.copy())
        x=np.stack([
            p_imp,
            p_grad,
            qp_qg/63.0,
            act_qg,
            _pool_qg64(difference),
            self.last_action/6.0,
            self._areas_qg_norm,
            self.previous_qp/63.0,
            self.previous_response/63.0,
        ]).astype(np.float32)
        onehot=[int(event['slice_type']==v) for v in (2,1,0)]
        cap=online_cap(self.budget,self.k,self.frames,self.reward_config)
        next_cap=online_cap(self.budget,self.k+1,self.frames,self.reward_config)
        pressure=(self.used-cap)/self.budget
        headroom=np.clip((next_cap-self.used)/(self.budget/self.frames),-4,4)/4
        imp_summary=[float(p_imp.mean()),float(p_imp.max()),float((p_imp>0.3).mean())]
        g=np.asarray([
            math.log(self.rate/120),self.k/self.frames,p/max(self.frames-1,1),self.used/self.budget,
            np.clip(((self.budget-self.used)/max(self.frames-self.k,1))/(self.budget/self.frames),-4,4)/4,
            event['slice_qp']/63,event['temporal_layer']/7,int(event['reference']),*onehot,
            min(4,math.log1p(self.last_bits/(self.budget/self.frames)))/4,
            (p-self.last_poc)/self.frames if self.k else 0,int(self.k>0),self.price/10,
            *self.feedback_global.tolist(),
            pressure,headroom,
            *imp_summary,
        ],np.float32)
        sc,gc=state_shape(self.state_version)
        if x.shape!=(sc,QG_NY,QG_NX) or g.shape!=(gc,) or not np.isfinite(x).all() or not np.isfinite(g).all():
            raise ValueError('Bad D5 state tensor')
        return x,g

    def build(self,event):
        if event['schema']!='vvc-rl-online/1' or event['k']!=self.k or event['bits_before']!=self.used:raise ValueError('Noncausal or mismatched live observation')
        if (event['width'],event['height'],event['ctu'])!=(W,H,CTU):raise ValueError('Native grid changed')
        p=event['poc']
        if not 0<=p<self.frames:raise ValueError('POC out of window')
        if is_d5(self.state_version):
            return self._build_d5(event)
        occupancy=np.zeros((H,W),np.float32);confidence=np.zeros_like(occupancy);scale=np.zeros((NY,NX),np.float32)
        for b in boxes_checked(self.boxes[p]):
            l,t=int(math.floor(b[0])),int(math.floor(b[1]));r,bot=int(math.ceil(b[2])),int(math.ceil(b[3]))
            occupancy[t:bot,l:r]=1;confidence[t:bot,l:r]=np.maximum(confidence[t:bot,l:r],b[4])
            cue=float(b[4]*(1-math.sqrt((b[2]-b[0])*(b[3]-b[1])/(W*H))))
            for y in range(t//CTU,min(NY,(bot+CTU-1)//CTU)):
                for x in range(l//CTU,min(NX,(r+CTU-1)//CTU)):scale[y,x]=max(scale[y,x],cue)
        qp=np.asarray(event['qp'],np.float32).reshape(NY,NX)
        activity=np.asarray(event['activity'],np.float32).reshape(NY,NX)
        if (activity<0).any() or not np.isfinite(activity).all():raise ValueError('Invalid live QPA activity')
        activity=np.clip(np.log((activity+1e-6)/(np.median(activity)+1e-6)),-4,4)/4
        y=self.raw[p,:W*H].reshape(H,W).astype(np.float32)
        difference=np.abs(y-self.raw[p-1,:W*H].reshape(H,W))/219 if p else np.zeros_like(y)
        x=np.stack([pool(occupancy),pool(confidence),scale,qp/63,activity,pool(difference),self.last_action/2,areas()/CTU**2]).astype(np.float32)
        onehot=[int(event['slice_type']==v) for v in (2,1,0)]
        g=np.asarray([math.log(self.rate/120),self.k/self.frames,p/max(self.frames-1,1),self.used/self.budget,
          np.clip(((self.budget-self.used)/max(self.frames-self.k,1))/(self.budget/self.frames),-4,4)/4,
          event['slice_qp']/63,event['temporal_layer']/7,int(event['reference']),*onehot,
          min(4,math.log1p(self.last_bits/(self.budget/self.frames)))/4,
          (p-self.last_poc)/self.frames if self.k else 0,int(self.k>0),self.price/10],np.float32)
        if uses_feedback(self.state_version):
            self.pending=(self.k,p,x[0]>0,qp.copy())
            x=np.concatenate((x,np.stack((self.previous_qp/63,self.previous_response/63,self.previous_roi.astype(np.float32)))),axis=0)
            g=np.concatenate((g,self.feedback_global))
        if uses_online_budget(self.state_version):
            cap=online_cap(self.budget,self.k,self.frames,self.reward_config)
            next_cap=online_cap(self.budget,self.k+1,self.frames,self.reward_config)
            pressure=(self.used-cap)/self.budget
            headroom=np.clip((next_cap-self.used)/(self.budget/self.frames),-4,4)/4
            g=np.concatenate((g,np.asarray([pressure,headroom],np.float32)))
        sc,gc=state_shape(self.state_version)
        if x.shape!=(sc,NY,NX) or g.shape!=(gc,) or not np.isfinite(x).all() or not np.isfinite(g).all():raise ValueError('Bad state tensor')
        return x,g

    def advance(self,event,deltas,outcome):
        if outcome['k']!=self.k or outcome['poc']!=event['poc'] or outcome['bits_total']!=self.used+outcome['bits']:raise ValueError('Outcome accounting mismatch')
        if uses_feedback(self.state_version):
            if self.pending is None or self.pending[:2]!=(self.k,event['poc']):raise ValueError('Feedback requires matching prior build')
            if 'winning_qp' not in outcome:raise ValueError('Feedback state requires completed native winning QP')
            qp=np.asarray(outcome['winning_qp'],np.float32)
            if qp.shape!=(self.ny,self.nx) or not np.isfinite(qp).all() or (qp< -12).any() or (qp>63).any():raise ValueError('Bad winning QP map')
            area=self._areas_grid
            if is_d5(self.state_version):
                p_imp,prior_qpa=self.pending[2:]
                w_hi=p_imp*area;w_lo=(1.0-p_imp)*area
                hi_s=float(w_hi.sum());lo_s=float(w_lo.sum())
                gap=float((qp*w_hi).sum()/hi_s-(qp*w_lo).sum()/lo_s) if hi_s>1e-6 and lo_s>1e-6 else 0.0
                self.previous_qp=qp.copy();self.previous_response=qp-prior_qpa
                self.feedback_global=np.asarray([gap/63.0,float((p_imp>0.3).any()),float((p_imp<=0.3).any())],np.float32)
            else:
                roi,prior_qpa=self.pending[2:]
                gap=float(np.average(qp[roi],weights=area[roi])-np.average(qp[~roi],weights=area[~roi])) if roi.any() and (~roi).any() else 0.
                self.previous_qp=qp.copy();self.previous_response=qp-prior_qpa;self.previous_roi=roi.copy()
                self.feedback_global=np.asarray([gap/63,int(roi.any()),int((~roi).any())],np.float32)
            self.pending=None
        arr=np.asarray(deltas,np.float32)
        if arr.size==self.ny*self.nx:
            self.last_action=arr.reshape(self.ny,self.nx)
        elif arr.size==QG_NY*QG_NX and (self.ny,self.nx)==(NY,NX):
            # Fixed QG64 control evaluated under legacy state (e.g. headroom-probe / native-smoke)
            q=arr.reshape(QG_NY,QG_NX)
            self.last_action=np.array([[q[y*2:min(QG_NY,(y+1)*2),x*2:min(QG_NX,(x+1)*2)].mean() for x in range(NX)] for y in range(NY)],np.float32)
        elif arr.size==NY*NX and (self.ny,self.nx)==(QG_NY,QG_NX):
            # Fixed CTU128 control evaluated under D5 diagnostics
            self.last_action=ctu128_to_qg64(arr)
        else:
            raise ValueError('Unexpected delta shape in StateBuilder.advance')
        self.last_bits=outcome['bits'];self.used=outcome['bits_total'];self.last_poc=event['poc'];self.k+=1
    def close(self):self.raw._mmap.close()

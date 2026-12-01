import math
import numpy as np
from .config import W,H,CTU,NX,NY,FB,LEGACY_STATE,FEEDBACK_STATE,state_shape,uses_feedback,ONLINE_STATES,RewardConfig,ONLINE_REWARD,resolve_reward_config
from .locked.method import boxes_checked
from .reward import online_cap

def areas():return np.outer([min(CTU,H-y*CTU) for y in range(NY)],[min(CTU,W-x*CTU) for x in range(NX)])
def pool(image):
    return np.asarray([[image[y*CTU:min(H,(y+1)*CTU),x*CTU:min(W,(x+1)*CTU)].mean() for x in range(NX)] for y in range(NY)],np.float32)

class StateBuilder:
    def __init__(self,source,boxes,frames,rate,price,state_version=LEGACY_STATE,reward_config=None):
        self.state_version=state_version;state_shape(state_version)
        self.reward_config=reward_config or resolve_reward_config(state_version)
        self.reward_config.validate()
        if state_version in ONLINE_STATES and not self.reward_config.online:raise ValueError('Online state requires online budget reward')
        self.previous_qp=np.zeros((NY,NX),np.float32);self.previous_response=np.zeros_like(self.previous_qp)
        self.previous_roi=np.zeros((NY,NX),bool);self.feedback_global=np.zeros(3,np.float32);self.pending=None
        self.frames,self.rate,self.price=frames,rate,float(price);self.boxes=boxes
        self.raw=np.memmap(source,dtype=np.uint8,mode='r',shape=(frames,FB))
        self.budget=rate*1000*frames/30
        self.last_action=np.zeros((NY,NX),np.float32);self.last_bits=0;self.last_poc=0;self.used=0;self.k=0
    def build(self,event):
        if event['schema']!='vvc-rl-online/1' or event['k']!=self.k or event['bits_before']!=self.used:raise ValueError('Noncausal or mismatched live observation')
        if (event['width'],event['height'],event['ctu'])!=(W,H,CTU):raise ValueError('Native grid changed')
        p=event['poc']
        if not 0<=p<self.frames:raise ValueError('POC out of window')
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
        if self.state_version in ONLINE_STATES:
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
            if 'winning_qp' not in outcome:raise ValueError('C1 requires completed native winning QP')
            qp=np.asarray(outcome['winning_qp'],np.float32)
            if qp.shape!=(NY,NX) or not np.isfinite(qp).all() or (qp< -12).any() or (qp>63).any():raise ValueError('Bad winning QP map')
            roi,prior_qpa=self.pending[2:];area=areas()
            gap=float(np.average(qp[roi],weights=area[roi])-np.average(qp[~roi],weights=area[~roi])) if roi.any() and (~roi).any() else 0.
            self.previous_qp=qp.copy();self.previous_response=qp-prior_qpa;self.previous_roi=roi.copy()
            self.feedback_global=np.asarray([gap/63,int(roi.any()),int((~roi).any())],np.float32);self.pending=None
        self.last_action=np.asarray(deltas,np.float32).reshape(NY,NX);self.last_bits=outcome['bits'];self.used=outcome['bits_total'];self.last_poc=event['poc'];self.k+=1
    def close(self):self.raw._mmap.close()


class CausalTaskContext:
    """Learner-only summary of completed labelled pictures, never current/future GT.

    These are baseline inputs, not AP rewards. Confidence-.25 matching is a
    cheap prefix descriptor built from the already computed low-conf AP boxes.
    Every picture advances the journal, including unlabelled pictures.
    """
    size=14
    def __init__(self,frames,paired_ap=False):
        if type(frames) is not int or frames<=0:raise ValueError('Invalid context horizon')
        self.frames=frames;self.k=0;self.pocs=set();self.images=0;self.gt=0
        self.sums=np.zeros((2,5),np.float64) # TP, FP, FN, matched IoU, matched confidence
        self.paired_ap=paired_ap;self.ap_gt=[];self.ap_pred=[];self.ap_anchor=[];self.cached_task_prior=0.

    def prior(self,k,used,budget,cap,*,reference_cost=None):
        """Learner-only state baseline, NOT a reward decomposition.

        Prefix AP is non-additive; coverage-scaled paired AP is a value prior
        whose error the neural residual learns. Refresh every 32 completed
        coding pictures to avoid unstable one-image AP and repeated metric work.
        This fixed cadence does not assume a display-POC/GOP boundary.
        The cap comes from the already encoded fixed QPA reference, not future
        RL bits/GT. No future label count or terminal RL outcome is consulted.
        """
        if not self.paired_ap or k!=self.k or not 0<=k<self.frames:raise ValueError('Noncausal AP baseline read')
        if not np.isfinite([used,budget,cap]).all() or used<0 or min(budget,cap)<=0:raise ValueError('Invalid prior budget')
        if k%32==0:
            self.cached_task_prior=0.
            if self.ap_gt and any(f['boxes'] for f in self.ap_gt):
                from .metrics import coco_ap
                a=coco_ap(self.ap_gt,self.ap_pred)['ap50_95'];b=coco_ap(self.ap_gt,self.ap_anchor)['ap50_95']
                # Annotation cadence is locked at 5fps against normalized 30fps.
                coverage=min(1.,len(self.ap_gt)/math.ceil(self.frames/6))
                self.cached_task_prior=coverage*(a-b)
        values=[self.cached_task_prior,max(0.,(used-cap)/budget),cap/budget]
        if reference_cost is not None:
            if not np.isfinite(reference_cost) or reference_cost<0:raise ValueError('Invalid fixed QPA reference cost')
            values.append(reference_cost)
        return np.asarray(values,np.float32)

    def before(self,k):
        if type(k) is not int or k!=self.k or k>=self.frames:raise ValueError('Noncausal critic context read')
        def features(s):
            tp,fp,fn,iou,confidence=s
            return [tp/(tp+fp) if tp+fp else 0.,tp/(tp+fn) if tp+fn else 0.,
                    iou/tp if tp else 0.,confidence/tp if tp else 0.]
        a,b=np.asarray(features(self.sums[0])),np.asarray(features(self.sums[1]))
        value=np.r_[self.images/self.frames,float(self.images>0),float(self.gt>0),
                    np.log1p(self.gt)/np.log1p(self.frames*10),a,b,a[1]-b[1],a[2]-b[2]].astype(np.float32)
        if not np.isfinite(value).all():raise ValueError('Nonfinite critic context')
        return value

    def advance(self,k,poc,ground_truth=None,predictions=None,anchor_predictions=None):
        if type(k) is not int or k!=self.k or k>=self.frames or type(poc) is not int or not 0<=poc<self.frames or poc in self.pocs:
            raise ValueError('Noncausal/duplicate critic context outcome')
        if ground_truth is None:
            if predictions is not None or anchor_predictions is not None:raise ValueError('Unlabelled context has predictions')
        else:
            if predictions is None or anchor_predictions is None:raise ValueError('Incomplete paired critic context')
            if self.paired_ap:
                self.ap_gt.append({'image_id':poc+1,'boxes':np.asarray(ground_truth).reshape(-1,4).tolist()})
                self.ap_pred.append({'image_id':poc+1,'boxes':np.asarray(predictions).reshape(-1,5).tolist()})
                self.ap_anchor.append({'image_id':poc+1,'boxes':np.asarray(anchor_predictions).reshape(-1,5).tolist()})
            from .locked.method import detection_assignments,boxes_checked
            raw=np.asarray(ground_truth,dtype=np.float64).reshape(-1,4)
            raw=np.c_[raw,np.ones(len(raw))];boxes_checked(raw)
            for i,boxes in enumerate((predictions,anchor_predictions)):
                boxes=boxes_checked(boxes);boxes=boxes[boxes[:,4]>=.25]
                ref,pred,correct,matched=detection_assignments(raw,boxes)
                tp=int(correct.sum());p=pred[correct];q=ref[matched[correct]]
                inter=np.prod(np.maximum(0.,np.minimum(p[:,2:4],q[:,2:4])-np.maximum(p[:,:2],q[:,:2])),axis=1)
                union=np.prod(p[:,2:4]-p[:,:2],axis=1)+np.prod(q[:,2:4]-q[:,:2],axis=1)-inter
                self.sums[i]+=np.asarray([tp,len(pred)-tp,len(ref)-tp,float((inter/union).sum()),float(p[:,4].sum())])
            self.images+=1;self.gt+=len(raw)
        self.pocs.add(poc);self.k+=1

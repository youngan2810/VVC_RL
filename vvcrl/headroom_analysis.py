"""Complete deterministic action table and nested, video-grouped cost-sensitive probe.

No policy collection, feature selection on held-out data, or RD extrapolation.
"""
import contextlib
import io
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .config import atomic_json
from .metrics import coco_ap
from .state import areas

ALPHAS=(.1,1.,10.)
EMBEDDING=np.asarray([[0,0],[0,1],[-1,1],[1,2]],float)


def context_record(case,t,base,alternatives,certificates):
    if len(alternatives)!=4 or len(certificates)!=4:raise ValueError('Complete matched action table required')
    b=base['result'];bf=base['frames'];start,end=t*8,(t+1)*8
    observations=json.loads((Path(base['folder'])/'observations.json').read_text())
    obs=observations[start]
    row={'video':case['video'],'rate':case['rate'],'context':t,'coding_start':start,'coding_end_exclusive':end,
         'base_identity':b['episode_identity'],'state':obs,'phi':b['decisions'][t]['phi'],'actions':[]}
    weights=areas().ravel();weights=weights/weights.sum()
    gt=b['training_ap']['ground_truth'];bp={p['image_id']:p for p in b['training_ap']['predictions']}
    for a,(wrapper,certificate) in enumerate(zip(alternatives,certificates)):
        r=wrapper['result'];frames=wrapper['frames'];metrics=r['training_ap']['metrics'];o=r['clip_objective']
        if (r['identity']!=b['identity'] or r['training_ap']['gt_sha256']!=b['training_ap']['gt_sha256']
                or r['reward_price']!=b['reward_price']):raise ValueError('Unmatched action outcomes')
        if any(any(x[k]!=y[k] for k in ('poc','requested_delta','state_sha256','bits','reconstruction_sha256')) for x,y in zip(frames[:start],bf[:start])):
            raise ValueError('Prefix is not matched')
        item={'option':a,'episode_identity':r['episode_identity'],'folder':str(wrapper['folder']),
            'alias_certificate':certificate,'ap50':metrics['ap50'],'ap50_95':metrics['ap50_95'],
            'bits':r['bits'],'actual_kbps':r['actual_kbps'],'cap_bits':o['budget_cap_bits'],'within_cap':o['within_cap'],
            'task_component':o['task_component'],'penalty':o['bit_component'],'raw_return':r['raw_return'],
            'return':r['scaled_return'],'advantage':r['scaled_return']-b['scaled_return'],
            'delta_ap50_pp':100*(metrics['ap50']-b['training_ap']['metrics']['ap50']),
            'delta_ap50_95_pp':100*(metrics['ap50_95']-b['training_ap']['metrics']['ap50_95']),
            'delta_bits':r['bits']-b['bits'],'stream_sha256':r['bitstream_sha256'],
            'direct_requested_maps':[f['requested_delta'] for f in frames[start:end]],
            'direct_winning_qp_maps':[f['winning_qp'] for f in frames[start:end]]}
        cp={p['image_id']:p for p in r['training_ap']['predictions']}
        for label,lo,hi in [('direct',start,end),('suffix',end,256)]:
            item[label]={'bits_delta':sum(f['bits']-g['bits'] for f,g in zip(frames[lo:hi],bf[lo:hi])),
                'requested_map_changes':sum(f['requested_delta']!=g['requested_delta'] for f,g in zip(frames[lo:hi],bf[lo:hi])),
                'state_changes':sum(f['state_sha256']!=g['state_sha256'] for f,g in zip(frames[lo:hi],bf[lo:hi])),
                'reconstruction_changes':sum(f['reconstruction_sha256']!=g['reconstruction_sha256'] for f,g in zip(frames[lo:hi],bf[lo:hi])),
                'winning_qp_area_mean_delta':float(np.mean([weights@(np.asarray(f['winning_qp']).ravel()-np.asarray(g['winning_qp']).ravel()) for f,g in zip(frames[lo:hi],bf[lo:hi])])) if hi>lo else 0.}
            pocs={f['poc'] for f in bf[lo:hi]};ids={g['image_id'] for g in gt if g['poc'] in pocs}
            changed=[image for image in ids if cp[image]!=bp[image]]
            item[label]['annotated_frames']=len(ids);item[label]['prediction_frames_changed']=len(changed)
            if changed:
                hybrid=[cp[image] if image in ids else bp[image] for image in sorted(bp)]
                with contextlib.redirect_stdout(io.StringIO()):ap=coco_ap(gt,hybrid)['ap50_95']
                delta=100*(ap-b['training_ap']['metrics']['ap50_95'])
            else:delta=0.
            item[label]['hybrid_ap50_95_delta_pp']=delta
        item['hybrid_nonlinear_interaction_pp']=item['delta_ap50_95_pp']-item['direct']['hybrid_ap50_95_delta_pp']-item['suffix']['hybrid_ap50_95_delta_pp']
        if item['direct']['bits_delta']+item['suffix']['bits_delta']!=item['delta_bits']:
            raise ValueError('Direct/suffix bit accounting does not sum to full contrast')
        row['actions'].append(item)
    values=np.asarray([a['return'] for a in row['actions']]);best=float(values.max())
    row['ranking']=sorted(range(4),key=lambda a:(-values[a],a))
    row['best_options']=[a for a in range(4) if abs(values[a]-best)<=1e-10]
    for a in row['actions']:
        a['regret']=best-a['return']
        a['pareto_ap50_95']=not any(x['bits']<=a['bits'] and x['ap50_95']>=a['ap50_95'] and
            (x['bits']<a['bits'] or x['ap50_95']>a['ap50_95']) for x in row['actions'])
        a['pareto_ap50']=not any(x['bits']<=a['bits'] and x['ap50']>=a['ap50'] and
            (x['bits']<a['bits'] or x['ap50']>a['ap50']) for x in row['actions'])
    return row


def design(x,*,constant=False,mean=None,scale=None):
    x=np.asarray(x,float)
    if mean is None:mean=x.mean(0);scale=x.std(0);scale[scale<1e-8]=1.
    z=(x-mean)/scale;n=len(x)
    if constant:
        matrix=np.zeros((n,4,3));matrix[:,1:,:]=np.eye(3)
    else:
        matrix=np.zeros((n,4,33));matrix[:,:,:15]=EMBEDDING[None,:,0,None]*z[:,None,:]
        matrix[:,:,15:30]=EMBEDDING[None,:,1,None]*z[:,None,:];matrix[:,1:,30:]=np.eye(3)
    return matrix,mean,scale


def ranking_loss(w,matrix,q,alpha):
    diffs=[];gaps=[]
    for a in range(4):
        for b in range(a):
            gap=q[:,a]-q[:,b];orientation=np.sign(gap)
            diffs.append((matrix[:,a]-matrix[:,b])*orientation[:,None]);gaps.append(abs(gap))
    d=np.concatenate(diffs);gap=np.concatenate(gaps);margin=d@w
    loss=float((gap*np.logaddexp(0,-margin)).sum()/len(q)+alpha*(w@w)/2)
    gradient=-(gap*expit(-margin))@d/len(q)+alpha*w
    return loss,gradient


def fit(x,q,alpha,constant=False):
    matrix,mean,scale=design(x,constant=constant)
    result=minimize(ranking_loss,np.zeros(matrix.shape[-1]),args=(matrix,np.asarray(q),alpha),jac=True,
                    method='L-BFGS-B',options={'maxiter':400,'ftol':1e-12,'gtol':1e-9})
    if not result.success or not np.isfinite(result.x).all():raise ValueError('Cost-sensitive probe did not converge: '+str(result.message))
    return {'weights':result.x,'mean':mean,'scale':scale,'constant':constant,'alpha':alpha}


def predict(model,x):
    m,_,_=design(x,constant=model['constant'],mean=model['mean'],scale=model['scale'])
    scores=m@model['weights'];return scores.argmax(1),scores


def nested_lovo(x,q,videos):
    x,q,videos=np.asarray(x,float),np.asarray(q,float),np.asarray(videos)
    if len(set(videos))!=4 or x.shape!=(8,15) or q.shape!=(8,4):raise ValueError('Four video clusters, eight complete contexts required')
    predictions={name:np.zeros(8,dtype=int) for name in ('contextual','constant_ranker','train_selected_constant')};folds=[]
    for held in sorted(set(videos)):
        test=videos==held;train=~test;fold={'held_video':str(held),'models':{}}
        predictions['train_selected_constant'][test]=q[train].mean(0).argmax()
        for label,constant in [('contextual',False),('constant_ranker',True)]:
            candidates=[]
            for alpha in ALPHAS:
                regrets=[]
                for inner in sorted(set(videos[train])):
                    valid=train&(videos==inner);fitting=train&(videos!=inner)
                    model=fit(x[fitting],q[fitting],alpha,constant);a,_=predict(model,x[valid])
                    regrets.extend((q[valid].max(1)-q[valid][np.arange(valid.sum()),a]).tolist())
                candidates.append((float(np.mean(regrets)),alpha))
            # Tie favors stronger regularization; no held-video outcomes used.
            _,alpha=min(candidates,key=lambda v:(v[0],-v[1]));model=fit(x[train],q[train],alpha,constant)
            a,scores=predict(model,x[test]);predictions[label][test]=a
            fold['models'][label]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in model.items()}
            fold['models'][label].update(inner_regrets=[{'alpha':a,'regret':r} for r,a in candidates],scores=scores.tolist(),actions=a.tolist())
        folds.append(fold)
    return predictions,folds


def analyze(table,output):
    output=Path(output)
    if len(table)!=8 or any(len(r['actions'])!=4 for r in table):raise ValueError('No analysis on incomplete action grid')
    q=np.asarray([[a['return'] for a in r['actions']] for r in table],float)
    x=np.asarray([r['phi'] for r in table]);videos=np.asarray([r['video'] for r in table])
    pred,folds=nested_lovo(x,q,videos)
    pred.update({'O0':np.zeros(8,int),**{f'O{a}':np.full(8,a,int) for a in (1,2,3)}})
    comparisons={}
    for name,actions in pred.items():
        selected=[r['actions'][int(a)] for r,a in zip(table,actions)];values=q[np.arange(8),actions]
        comparisons[name]={'actions':actions.tolist(),'mean_regret':float(np.mean(q.max(1)-values)),
            'mean_advantage_vs_O0':float(np.mean(values-q[:,0])),
            'cap_pass':sum(bool(a['within_cap']) for a in selected),'contexts':8,
            'per_video_regret':{str(v):float(np.mean((q.max(1)-values)[videos==v])) for v in sorted(set(videos))},
            'mean_single_intervention_ap50_95':float(np.mean([a['ap50_95'] for a in selected])),
            'mean_single_intervention_kbps':float(np.mean([a['actual_kbps'] for a in selected]))}
    gain=q.max(1)-q[:,0];positive_videos=sorted(set(videos[gain>1e-10]))
    hindsight_best=int(q.mean(0).argmax());hindsight_regret=float(np.mean(q.max(1)-q[:,hindsight_best]))
    pareto_wins=[{'video':r['video'],'context':r['context'],'option':a['option'],
                 'delta_ap_pp':a['delta_ap50_95_pp'],'delta_bits':a['delta_bits']} for r in table for a in r['actions'][1:]
        if a['delta_ap50_95_pp']>=0 and a['delta_bits']<=0 and (a['delta_ap50_95_pp']>0 or a['delta_bits']<0) and a['within_cap']]
    context_better=(comparisons['contextual']['mean_regret']<comparisons['O0']['mean_regret']-1e-10 and
        comparisons['contextual']['mean_regret']<comparisons['train_selected_constant']['mean_regret']-1e-10 and comparisons['contextual']['cap_pass']==8)
    context_better=context_better and comparisons['contextual']['mean_regret']<hindsight_regret-1e-10
    recommendation='NO_MATCHED_REWARD_HEADROOM' if not positive_videos else (
        'PROMISING_REQUIRES_LARGER_TRAIN16_EVIDENCE_AND_FULL_POLICY_NATIVE' if len(positive_videos)>1 and context_better
        else 'HEADROOM_OBSERVED_LEARNABILITY_OR_DATA_INSUFFICIENT')
    report={'schema':'headroom-analysis/1','contexts':8,'independent_video_clusters':4,
        'positive_reward_headroom_videos':positive_videos,'pareto_wins_vs_O0':pareto_wins,
        'reward_best_options':[r['best_options'] for r in table],'comparisons':comparisons,'folds':folds,
        'hindsight_best_constant_intervention':hindsight_best,'hindsight_constant_mean_regret':hindsight_regret,
        'constant_explained_fraction_of_observed_single_intervention_headroom':float((q[:,hindsight_best]-q[:,0]).mean()/gain.mean()) if gain.mean()>1e-10 else None,
        'practical_effects':{'units':'AP points and actual bits are in MATCHED_Q/ACTION_VALUES; no statistical significance claim from four videos',
            'maximum_ap50_95_gain_pp':max(a['delta_ap50_95_pp'] for r in table for a in r['actions']),
            'maximum_bits_saved':max(-a['delta_bits'] for r in table for a in r['actions'])},
        'recommendation':recommendation,'automatic_training_authorized':False,
        'interpretation':'All outcomes are separate single interventions; no sum of gains, pooled mAP or BD extrapolation; four-cluster screening only.',
        'future_if_promising':{'train':'Design approved collection/learning on all locked16 Train, holding out whole video in model selection',
            'validation':'After training, deterministic full-policy Val4 x five rates versus QPA/D4/fixed and approved unconditional controls',
            'test':'Only after model selection and separate approval: locked Test30 x five rates; never tune on Test'},
        'bd_rate':None,'bd_map':None,'bd_reason':'Not a complete common video/five-rate policy grid'}
    atomic_json(output/'ANALYSIS.json',report)
    import csv
    with (output/'ACTION_VALUES.csv').open('w',newline='',encoding='utf8') as stream:
        fields=['video','rate','context','option','ap50','ap50_95','actual_kbps','bits','cap_bits','within_cap','return','advantage','regret','delta_ap50_95_pp','delta_bits','pareto_ap50_95','alias']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in table:
            for a in row['actions']:writer.writerow({k:row[k] if k in ('video','rate','context') else bool(a['alias_certificate']) if k=='alias' else a[k] for k in fields})
    return report

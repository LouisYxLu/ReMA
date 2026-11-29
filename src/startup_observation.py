"""Evidence readiness: whole-view observability, competing maps and prefix stability."""
from itertools import product
import numpy as np
from geometry import (Config,INPUT_KEYS,prepare_observations,apply_homography,
    geometric_refine,assignment_with_rejection,_span)
from candidate_bootstrap import centres_with_competitors

# These scales are declared before source reference calibration. They are
# numerical sensitivity probes, not claims about sensor measurement accuracy.
SPEC=dict(validation_steps=3,perturbations=4,pixel_probe_sigma=.5,metric_probe_sigma=1.,
    fit_samples_min=3,moving_visual_span_px=25,moving_ais_span_m=50,
    median_residual_gate_m=30,p90_residual_gate_m=80,fit_hypotheses=10000,
    source_grid=dict(uncertainty_m=[20.,40.,80.],stable_prefixes=[2,3],competition_gap=[.02,.05,.10]))
GRID=[dict(uncertainty_m=u,stable_prefixes=s,competition_gap=g)
      for u,s,g in product(*SPEC['source_grid'].values())]

def competition(best,alternatives,points):
    """Compete distinct spatial maps; local pair ambiguity stays with matching."""
    base=apply_homography(points,best['H']);evidence=[];runners=[]
    for other in alternatives:
        shifts=np.linalg.norm(apply_homography(points,other['H'])-base,axis=1)
        median,p90=map(float,np.percentile(shifts,[50,90]))
        distinct=median>30 or p90>80
        evidence.append(dict(benefit=other['benefit'],median_shift_m=median,p90_shift_m=p90,distinct=bool(distinct)))
        if distinct:runners.append(other['benefit'])
    runner=max(runners,default=0.)
    gap=max(0.,(best['benefit']-runner)/max(best['benefit'],1e-6))
    return gap,evidence,runner

def moving(inp,n):
    return [np.array([i for i in range(mask.shape[1]) if mask[:n,i].sum()>=3
             and _span(p[:n,i][mask[:n,i]])>span],int)
        for p,mask,span in [(inp['video_xy'],inp['video_mask'],25),(inp['ais_xy'],inp['ais_mask'],50)]]

def probes(water,end):
    points=water['video_xy'][:end][water['video_mask'][:end]]
    return points

def pole_safe(H,points):
    if H is None or not len(points):return False
    denominator=np.c_[points,np.ones(len(points))]@H[2]
    scale=max(float(np.max(np.abs(denominator))),1e-12)
    return bool(np.isfinite(denominator).all() and
                (np.all(denominator>1e-8*scale) or np.all(denominator < -1e-8*scale)))

def sensitivity(H,anchors,points,seed):
    if not pole_safe(H,points):return float('inf')
    src=np.asarray([m[3] for m in anchors]);dst=np.asarray([m[4] for m in anchors]);groups=np.asarray([m[1] for m in anchors])
    weights=np.asarray([1/np.sum(groups==g) for g in groups]);rng=np.random.default_rng(seed)
    base=apply_homography(points,H);shifts=[]
    for _ in range(SPEC['perturbations']):
        # Per-track offsets reflect coherent box-reference uncertainty as well
        # as per-observation quantization; no labels enter the probes.
        track_noise={i:rng.normal(0,.5,2) for i in np.unique(groups)}
        jitter=np.asarray([track_noise[i] for i in groups])+rng.normal(0,.5,src.shape)
        h=geometric_refine(src+jitter,dst+rng.normal(0,1.,dst.shape),H,weights,iterations=10)
        if not pole_safe(h,points):return float('inf')
        err=np.linalg.norm(apply_homography(points,h)-base,axis=1)
        if not np.isfinite(err).all():return float('inf')
        shifts.extend(err.tolist())
    return float(np.percentile(shifts,90))

def metric_score(H,water,n,mv,ma):
    ts=np.linspace(0,n-1,min(12,n),dtype=int)
    v=water['video_xy'][ts][:,mv];a=water['ais_xy'][ts][:,ma]
    good=water['video_mask'][ts][:,mv,None]&water['ais_mask'][ts][:,None,ma]
    residual=np.linalg.norm(apply_homography(v,H)[:,:,None]-a[:,None],axis=-1)
    finite=good&np.isfinite(residual);count=good.sum(0)
    mean=np.sum(np.where(finite,np.minimum(residual,320),0),0)/np.maximum(count,1)
    mean[(count<3)|(finite.sum(0)!=count)]=np.inf
    rr,cc=assignment_with_rejection(mean,80.)
    pairs=[(int(mv[i]),int(ma[j]),float(mean[i,j])) for i,j in zip(rr,cc)]
    return float(sum(1-e/80 for _,_,e in pairs)),pairs

def anchor_records(water,n,pairs):
    out=[]
    for i,j,e in pairs:
        if e>30:continue
        ts=np.flatnonzero(water['video_mask'][:n,i]&water['ais_mask'][:n,j])
        for t in ts[np.linspace(0,len(ts)-1,min(8,len(ts)),dtype=int)]:
            out.append((int(t),i,j,water['video_xy'][t,i].copy(),water['ais_xy'][t,j].copy()))
    return out

def forward_check(H,anchors,water,n,end):
    pairs=sorted({(m[1],m[2]) for m in anchors});errors=[];tracks=0
    for i,j in pairs:
        ts=np.flatnonzero(water['video_mask'][n:end,i]&water['ais_mask'][n:end,j])+n
        if len(ts)<3:continue
        e=np.linalg.norm(apply_homography(water['video_xy'][ts,i],H)-water['ais_xy'][ts,j],axis=1)
        if not np.isfinite(e).all():continue
        tracks+=1;errors.extend(e.tolist())
    median=float(np.median(errors)) if errors else float('inf');p90=float(np.percentile(errors,90)) if errors else float('inf')
    return dict(passed=tracks>=3 and median<=30 and p90<=80,tracks=tracks,median_m=median,p90_m=p90)

def proposal(inp,n,seed):
    cfg=Config(seed=seed,warmup_seconds=n*5,bootstrap_min_samples=min(12,n))
    center=prepare_observations(inp);water=prepare_observations(inp,.5);mv,ma=moving(inp,n)
    if min(len(mv),len(ma))<3:return None,dict(reason='insufficient_motion')
    _,info,_=centres_with_competitors(center,cfg)
    profiles=info.pop('profiles',[]);valid=[];seen=set();q_global=probes(water,n)
    for _,hc,pairs in profiles:
        anchors=anchor_records(water,n,pairs)
        if len({m[1] for m in anchors})<3:continue
        src=np.asarray([m[3] for m in anchors]);dst=np.asarray([m[4] for m in anchors]);groups=np.asarray([m[1] for m in anchors])
        weights=np.asarray([1/np.sum(groups==g) for g in groups])
        h=geometric_refine(src,dst,None,weights)
        if not pole_safe(h,q_global):continue
        benefit,pairs=metric_score(h,water,n,mv,ma);sig=tuple(sorted((i,j) for i,j,_ in pairs))
        if len(pairs)<3 or sig in seen:continue
        anchors=anchor_records(water,n,pairs)
        if len({m[1] for m in anchors})<3:continue
        support=sorted({m[1] for m in anchors})
        q=water['video_xy'][:n][:,support][water['video_mask'][:n][:,support]]
        seen.add(sig);unc=sensitivity(h,anchors,q,seed)
        if not np.isfinite(unc) or unc>80:continue
        valid.append(dict(H=h,anchors=anchors,signature=sig,benefit=benefit,uncertainty_m=unc))
    if not valid:return None,dict(reason='unobservable_or_singular',bootstrap=info)
    valid.sort(key=lambda x:x['benefit'],reverse=True);best=valid[0]
    alternatives=[x for x in valid[1:] if x['signature']!=best['signature']]
    support=sorted({m[1] for m in best['anchors']})
    q=water['video_xy'][:n][:,support][water['video_mask'][:n][:,support]]
    gap,evidence,runner=competition(best,alternatives,q)
    # No competing solution found does not imply its absence. A later prefix
    # must independently reproduce this map before readiness is allowed.
    best['competition_gap']=gap
    best['competing_evidence']=evidence
    best['alternatives']=len(alternatives)
    return best,dict(reason='candidate',bootstrap=info,valid_candidates=len(valid),runner_benefit=runner)

def make_trace(inp,progress=lambda _:None,existing=None,stop_setting=None,checkpoint=None):
    if set(inp)!=set(INPUT_KEYS):raise ValueError('Only sensor fields accepted')
    T=len(inp['times']);water=prepare_observations(inp,.5);trace=list(existing or []);next_fit=3
    stopping=stop_setting or dict(uncertainty_m=20.,stable_prefixes=3,competition_gap=.1)
    if choose(trace,stopping) is not None:return trace
    if trace:
        n=trace[-1]['fit_end'];next_fit=n+(3 if n<36 else 6 if n<120 else 12)
    if T>1 and not np.all(np.diff(inp['times'])==np.timedelta64(5,'s')):raise ValueError('Expected 5-s input')
    for n in range(next_fit,T-3):
        if n<next_fit:continue
        mv,ma=moving(inp,n)
        if min(len(mv),len(ma))<3:continue
        step=3 if n<36 else 6 if n<120 else 12
        next_fit=n+step;seed=20261013+len(trace)%3
        candidate,info=proposal(inp,n,seed);end=n+3
        rec=dict(fit_end=n,end=end,seconds=end*5,diagnostic=info,candidate=candidate)
        if candidate is not None:
            rec['forward']=forward_check(candidate['H'],candidate['anchors'],water,n,end)
            q=probes(water,end);rec['whole_view_pole_safe']=pole_safe(candidate['H'],q)
            shifts=[]
            for old in trace:
                prev=old['candidate']
                if prev is None or not pole_safe(prev['H'],q):shifts.append(float('inf'));continue
                shifts.append(float(np.percentile(np.linalg.norm(apply_homography(q,candidate['H'])-apply_homography(q,prev['H']),axis=1),90)))
            rec['prefix_shifts_m']=shifts
        trace.append(rec)
        if checkpoint is not None:checkpoint(trace)
        progress(f"prefix {n*5}s: {info['reason']}, gap={candidate['competition_gap'] if candidate else None}")
        # All grid configurations have already stopped; no future fitting is needed.
        if choose(trace,stopping) is not None:break
    return trace

def compatible(a,b):
    x=dict(a['signature']);y=dict(b['signature']);shared=set(x)&set(y)
    # At least three independent vessel correspondences must support the same
    # map. Local competition for another vessel must not reset calibration.
    return sum(x[i]==y[i] for i in shared)>=3

def choose(trace,setting,strict=False):
    if strict:setting=dict(uncertainty_m=20.,stable_prefixes=3,competition_gap=.1)
    u=setting['uncertainty_m'];k=setting['stable_prefixes'];gap=setting['competition_gap']
    stable=[]
    for index,r in enumerate(trace):
        c=r['candidate']
        if c is None or not r.get('whole_view_pole_safe') or not r.get('forward',{}).get('passed') or c['uncertainty_m']>u or c['competition_gap']<gap:
            stable=[];continue
        if stable:
            if any(r['prefix_shifts_m'][j]>u or not compatible(trace[j]['candidate'],c) for j in stable):stable=[]
        stable.append(index)
        if len(stable)>=k:return dict(index=index,end=r['end'],candidate=c,stable_indices=stable[-k:])
    return None

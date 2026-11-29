import copy,hashlib,json,time,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import evidence as physical_module
from evidence import window_evidence,witnesses
from geometry import apply_homography
from features import SceneFeatures
from rema import assign,audit_events,score_frames
from network import GraphMemoryNetwork,RelationAttention,attach
from fast_source import CaptureData,ZeroModel
def efficient_assignment_value(score,allowed,forced_row=None):
 """Same forced-row optimum; avoid a large visual-side dummy problem."""
 if forced_row is None:return _original_assignment_value(score,allowed)
 if not score.shape[1] or not np.any(allowed[forced_row]):return -np.inf
 bounds=np.max(np.where(allowed,np.abs(score),0.),axis=1,initial=0.);boost=2*float(bounds.sum())+1.
 changed=score.copy();changed[forced_row,allowed[forced_row]]+=boost
 result=physical_module.global_assign(changed,allowed)
 if result[forced_row]<0:raise AssertionError('Forced-row reduction failed')
 rows=np.flatnonzero(result>=0);return float(score[rows,result[rows]].sum())

_original_assignment_value=physical_module.assignment_value
physical_module.assignment_value=efficient_assignment_value
assignment_value=efficient_assignment_value
def repaired(p,name):
 d=copy.copy(p['data']);d.captured=list(d.captured);d.memory=[list(x) for x in d.memory]
 qmap=event_quality(p,name);last=np.full(d.V,-999,int);position=np.zeros((d.V,2));reset=np.zeros(d.V,int);resets=np.zeros((d.T,d.V),int);filtered=0;quality_changed=0
 for t in range(d.start,d.T):
  visible=np.flatnonzero(d.inputs['video_mask'][t]);changed=[int(i) for i in visible if last[i]>=0 and (t-last[i]>6 or np.linalg.norm((d.center[t,i]-position[i])/d.scale)>.25)]
  for i in changed:reset[i]=t
  last[visible]=t;position[visible]=d.center[t,visible];resets[t]=reset
  old=d.memory[t];mem=[r for r in old if r[0]>=reset[r[1]]];filtered+=len(old)-len(mem)
  updated=[]
  for obs,i,j,confirmed,q in mem:
   raw=float(q) if getattr(d,'bank_reconciled',False) else qmap.get(f'{confirmed}:{obs}',{}).get(str(int(i)),float(q))
   # Bank and ledger share the same physical witness at the first delay.
   assert raw>0,(name,t,obs,i,confirmed)
   updated.append((obs,i,j,confirmed,raw));quality_changed+=int(abs(raw-q)>1e-8)
  d.memory[t]=updated
  if len(updated)!=len(old):d.captured[t]=SceneFeatures.frame(d,t)
  elif updated:
   f=d.captured[t];tensor=dict(f['tensors']);q=torch.as_tensor([x[4] for x in updated],dtype=torch.float32)
   for field in ['vm_edge','am_edge']:
    edge=tensor[field].clone();edge[:,:,2]=q[None,:];tensor[field]=edge
   d.captured[t]=dict(f,tensors=tensor)
 d.stream_reset=resets
 return dict(p,data=d),dict(filtered_after_reset=filtered,quality_entries_changed=quality_changed)

def raw_scores(model,p):
 d=p['data'];out=[None]*d.T
 for t in range(d.start,d.T):
  f=d.captured[t]
  with torch.no_grad():z=model(f['tensors']).numpy()
  margin=z[:,:-1]-z[:,-1,None];pair=f['tensors']['pair'].numpy();rb=np.max(margin,1,initial=-12);cb=np.max(margin,0,initial=-12)
  phi=np.concatenate([np.ones((*margin.shape,1)),margin[...,None]/4,pair,p['ev_features'][t],np.broadcast_to(rb[:,None,None]/4,(*margin.shape,1)),np.broadcast_to(cb[None,:,None]/4,(*margin.shape,1))],-1).astype(np.float32)
  out[t]=dict(vi=f['vi'],ai=f['ai'],candidate=f['tensors']['candidate'].numpy(),base=margin,phi=np.clip(np.nan_to_num(phi),-6,6))
 return out

def calibrated(raw,cal):
 return [None if f is None else {k:v for k,v in dict(f,base=f['base']+np.clip(f['phi']@cal,-4,4)).items() if k!='phi'} for f in raw]

def weak_null(fs,p,cfg):
 d=p['data'];base=np.full((d.T,d.V),-1,int)
 for t in range(d.start,d.T):base[t]=m.assign(fs[t],fs[t]['base']+cfg['bias'],d.V)
 out=[]
 for t in range(d.start+6,d.T,6):
  obs=t-6;f=fs[obs]
  for r,i in enumerate(f['vi']):
   if base[obs,i]>=0 or np.sum(d.inputs['video_mask'][obs:t+1,i])<6 or np.sum(base[obs:t+1,i]<0)<6:continue
   if obs<d.stream_reset[t,i] or not f['candidate'][r].any():continue
   best=np.max(np.where(f['candidate'][r],f['base'][r]+cfg['bias'],-np.inf),initial=-np.inf)
   if best<=-.5:out.append(dict(step=t,observation=obs,visual=int(i),label=-1))
 return out

def fusion_ops(fs,p,name,cfg,audit,no_weak=False,unit=False):
 weight=0. if no_weak else cfg['weight'];rule=cfg['rule'] if cfg['rule']!='prior_v3' else 'prior_'+cfg['prior_rule']
 model_events=m.refine_memory.admissions(fs,p,name,cfg['bias'],rule) if weight and rule not in ['none','physical'] else []
 if audit['mode']=='signed' and weight:model_events=model_events+weak_null(fs,p,cfg)
 ev=m.events(p['dummy'],p,name,'legacy',0.,0.);quality=event_quality(p,name);by={}
 for e in model_events:by.setdefault(e['step'],[[],[]])[0].append(e)
 for e in ev:by.setdefault(e['step'],[[],[]])[1].append(e)
 prior={};status={};last_positive={};emitted={};ops=[]
 for t,(models,physical) in sorted(by.items()):
  touched=set()
  for e in models:k=e['observation'],e['visual'];prior[k]=(int(e['label']),weight);touched.add(k)
  for e in physical:
   k=e['observation'],e['visual'];label=int(e.get('next',-2) if e['event']=='retract' else e['label']);q=1. if unit else quality.get(f'{t}:{k[0]}',{}).get(str(k[1]),0.)
   status[k]=(label,audit['gain']*q);touched.add(k)
   if label>=0:last_positive[k]=(label,audit['gain']*q)
  for k in sorted(touched):
   model=prior.get(k);label,pw=status.get(k,(-2,0.))
   if label>=-1:physical=(label,pw)
   else:
    old=last_positive.get(k);physical=(old[0],old[1]*.5) if old else None
   desired=m.evidence_fusion.combine(model,physical)
   if desired is not None and (desired[0]<0 or desired[1]<=1e-10):desired=None
   if desired==emitted.get(k):continue
   emitted[k]=desired;ops.append(dict(step=t,observation=k[0],visual=k[1],action='erase' if desired is None else 'put',label=-1 if desired is None else int(desired[0]),weight=0. if desired is None else float(desired[1])))
 return ops

def support(p,ops,no_revision=False):
 d=p['data'];by={};seen=set()
 for e in ops:
  k=e['observation'],e['visual']
  if no_revision:
   if e['action']!='put' or k in seen:continue
   seen.add(k)
  by.setdefault(e['step'],[]).append(e)
 roots={};last=np.full(d.V,-999,int);pixel=np.zeros((d.V,2));reset=np.zeros(d.V,int);out=[None]*d.T
 for t in range(d.start,d.T):
  f=d.captured[t];vi,ai=f['vi'],f['ai'];visible=np.flatnonzero(d.inputs['video_mask'][t]);changed=[int(i) for i in visible if last[i]>=0 and (t-last[i]>6 or np.linalg.norm((d.center[t,i]-pixel[i])/d.scale)>.25)]
  if t>d.start and len(visible):
   q=d.pixel[t,visible];shift=np.linalg.norm(m.apply_homography(q,d.H[t])-m.apply_homography(q,d.H[t-1]),axis=-1);changed.extend(int(i) for i in visible[~np.isfinite(shift)|(shift>40.)])
  for i in changed:reset[i]=t
  roots={k:v for k,v in roots.items() if t-k[0]<=36 and k[0]>=reset[k[1]]};last[visible]=t;pixel[visible]=d.center[t,visible];votes={};owners={}
  for (obs,i),(j,w) in roots.items():
   if t-last[i]>6:continue
   mass=w*np.exp(-(t-obs)/24.);row=votes.setdefault(i,{});row[j]=row.get(j,0.)+mass;col=owners.setdefault(j,{});col[i]=col.get(i,0.)+mass
  pos=np.zeros((len(vi),len(ai)),np.float32);comp=pos.copy();vr={int(i):r for r,i in enumerate(vi)};ac={int(j):c for c,j in enumerate(ai)};mask=f['tensors']['candidate'].numpy()
  for i,row in votes.items():
   if i not in vr:continue
   total=sum(row.values());r=vr[i]
   for j,mass in row.items():
    if j in ac and mask[r,ac[j]]:pos[r,ac[j]]=mass/total*mass/(mass+1.)
  for j,col in owners.items():
   if j not in ac:continue
   i,mass=max(col.items(),key=lambda x:(x[1],-x[0]));total=sum(col.values());r=vr.get(i);c=ac[j]
   if r is None or not mask[r,c] or mass<1. or mass/total<.8 or sum(k[1]==i and v[0]==j for k,v in roots.items())<2:continue
   q=mass/total*mass/(mass+1.);comp[:,c]=-q;comp[r,c]=0.
  out[t]=dict(positive=pos,competition=comp)
  for e in by.get(t,[]):
   k=e['observation'],e['visual']
   if k[0]<reset[k[1]]:continue
   if e['action']=='put':assert e['label']>=0;roots[k]=(e['label'],e['weight'])
   else:roots.pop(k,None)
 return out
def combine(a,b):
 if a is None:return b
 if b is None:return a
 if a[0]==b[0]:return (a[0],max(a[1],b[1]))
 if abs(a[1]-b[1])<1e-10:return None
 winner=a if a[1]>b[1] else b
 return (winner[0],abs(a[1]-b[1]))
def admissions(fs,p,name,bias,rule):
 d=p['data']
 out=[];bp=None
 if rule.startswith('prior_'):
  bp=np.full((d.T,d.V),-1,np.int32)
  for tt in range(d.start,d.T):bp[tt]=assign(fs[tt],fs[tt]['base']+bias,d.V)
 for t in range(d.start+6,d.T,6):
  obs=t-6;f=fs[obs];score=f['base']+bias;pred=assign(f,score,d.V);cols={int(j):c for c,j in enumerate(f['ai'])};chosen=[(r,int(i),cols[int(pred[i])]) for r,i in enumerate(f['vi']) if pred[i]>=0]
  opt=sum(float(score[r,c]) for r,i,c in chosen)
  for r,i,c in chosen:
   gap=None
   if rule.startswith('prior_'):
    if np.sum(bp[obs:t+1,i]==pred[i])<6:continue
    if rule=='prior_teacher' and np.sum(d.consensus[obs:t+1,i]==pred[i])<4:continue
    rivals=score[r].copy();own=float(rivals[c]);rivals[c]=-np.inf
    if own-max(0.,float(np.max(rivals,initial=-np.inf)))<.5:continue
   if rule=='global':
    allowed=f['candidate'].copy();allowed[r,c]=False;gap=max(0.,opt-assignment_value(score,allowed))
    if gap<.5:continue
   out.append(dict(step=t,event='positive',observation=obs,visual=i,label=int(pred[i]),global_margin=gap))
 return out

def stream(fs,p,name,bias,rule,weight,physical=True):
 ev=m.events(p['dummy'],p,name,'legacy',0.,0.) if physical else []
 if rule in ['none','physical'] or weight==0:return ev
 notified={(e['step'],e['observation'],e['visual']) for e in ev if e['event'] in ['positive','null']};extra=[]
 for e in admissions(fs,p,name,bias,rule):
  if (e['step'],e['observation'],e['visual']) in notified:continue
  extra.append({k:v for k,v in dict(e,weight=weight).items() if k!='global_margin'})
 return sorted(ev+extra,key=lambda e:(e['step'],e['event']=='positive'))
def identity_deltas(p,name,no_revision=False,reset_geometry=True,override_events=None):
 d=p['data'];ev=override_events if override_events is not None else events(p['dummy'],p,name,'legacy',0.,0.)
 if no_revision:
  seen=set();filtered=[]
  for e in ev:
   k=e['observation'],e['visual']
   if e['event']=='positive' and k not in seen:filtered.append(e);seen.add(k)
  ev=filtered
 by={}
 for e in ev:by.setdefault(e['step'],[]).append(e)
 roots={};last=np.full(d.V,-999,int);pixel=np.zeros((d.V,2));reset=np.zeros(d.V,int);out=[None]*d.T;stats=dict(track_resets=0,mapping_resets=0)
 for t in range(d.start,d.T):
  f=d.captured[t];vi,ai=f['vi'],f['ai'];visible=np.flatnonzero(d.inputs['video_mask'][t]);changed=[]
  for i in visible:
   if last[i]>=0 and (t-last[i]>6 or np.linalg.norm((d.center[t,i]-pixel[i])/d.scale)>.25):changed.append(i);stats['track_resets']+=1
  if reset_geometry and t>d.start and len(visible):
   q=d.pixel[t,visible];a=apply_homography(q,d.H[t-1]);b=apply_homography(q,d.H[t]);shift=np.linalg.norm(a-b,axis=-1)
   for i in visible[~np.isfinite(shift)|(shift>40.)]:changed.append(i);stats['mapping_resets']+=1
  for i in changed:reset[i]=t
  roots={k:v for k,v in roots.items() if t-k[0]<=36 and k[0]>=reset[k[1]]};last[visible]=t;pixel[visible]=d.center[t,visible]
  votes={};owners={}
  for (obs,i),entry in roots.items():
   j,w=entry[:2]
   if t-last[i]>6:continue
   mass=w*np.exp(-(t-obs)/24.)
   row=votes.setdefault(i,{});row[j]=row.get(j,0.)+mass
   col=owners.setdefault(j,{});col[i]=col.get(i,0.)+mass
  positive=np.zeros((len(vi),len(ai)),np.float32);competition=positive.copy();vr={int(i):r for r,i in enumerate(vi)};ac={int(j):c for c,j in enumerate(ai)};mask=f['tensors']['candidate'].numpy()
  for i,row in votes.items():
   if i not in vr:continue
   total=sum(row.values());r=vr[i]
   for j,mass in row.items():
    if j in ac and mask[r,ac[j]]:positive[r,ac[j]]=mass/total*mass/(mass+1.)
  for j,col in owners.items():
   if j not in ac:continue
   i,mass=max(col.items(),key=lambda x:(x[1],-x[0]));total=sum(col.values());r=vr.get(i);c=ac[j]
   # An absent owner cannot veto another visible vessel's association.
   if r is None or not mask[r,c] or mass<1. or mass/total<.8:continue
   if sum(k[1]==i and v[0]==j for k,v in roots.items())<2:continue
   support=mass/total*mass/(mass+1.);competition[:,c]=-support;competition[r,c]=0.
  out[t]=dict(positive=positive,competition=competition)
  for e in by.get(t,[]):
   k=e['observation'],e['visual']
   if k[0]<reset[k[1]]:continue
   old=roots.get(k)
   if e['event']=='positive':roots[k]=(int(e['label']),float(e.get('weight',1.)))
   elif old is not None:
    if e['event']=='retract' and e.get('next',-1)>=0:roots.pop(k)
    elif override_events is not None and (old[2] if len(old)==3 else old[1])<1.:roots.pop(k)
    elif len(old)==2:roots[k]=(old[0],old[1]/2.,old[1])
 value=dict(deltas=out,stats=stats);return value

def predict(fs,p,setting,identity=None,legacy=None,cache=None,start=None):
 d=p['data'];out=np.full((d.T,d.V),-1,np.int32)
 for t in range(max(d.start,start or 0),d.T):
  f=fs[t];s=f['base']+setting['bias']
  if identity is not None:s=s+setting['positive']*identity[t]['positive']+setting['competition']*identity[t]['competition']
  if legacy is not None:s=s+setting['strength']*legacy[t]
  if cache is not None:s=s+setting['strength']*cache[t]
  out[t]=assign(f,s,d.V)
 return out
def sweep(m,p,folder):
 d=p['data'];fp=d._audit_fingerprint
 events=[];quality={};metadata={};stats=dict(audits=0,resolved_same_label=0,same_label_quality_changes=0,same_label_quality_increases=0,label_changes=0)
 for t in range(d.start+6,d.T,6):
  obs=t-6
  for row,i in enumerate(d.captured[obs]['vi']):metadata[obs,int(i)]=dict(row=row,label=-2,quality=0.)
  for obs in sorted({k[0] for k in metadata}):
   if t-obs>24:continue
   f=d.captured[obs];a=witnesses(window_evidence(d,t,start=obs-17,end=min(t+1,obs+25),vi=f['vi'],ai=f['ai']))
   quality[f'{t}:{obs}']={str(int(i)):float(a['quality'][row]) for row,i in enumerate(f['vi'])}
   for key,old in metadata.items():
    if key[0]!=obs:continue
    row=old['row'];local=int(a['label'][row]);label=int(f['ai'][local]) if local>=0 else local;q=float(a['quality'][row]);stats['audits']+=1
    if label==-1 and a['reason'][row]!=3:label=-2
    previous=old['label']
    if previous==label and label!=-2:
     stats['resolved_same_label']+=1;stats['same_label_quality_changes']+=int(abs(q-old['quality'])>1e-8);stats['same_label_quality_increases']+=int(q>old['quality']+1e-8)
    if previous!=label:
     stats['label_changes']+=1
     if previous!=-2:events.append(dict(step=t,event='retract',observation=obs,visual=key[1],previous=previous,next=label))
    old['label']=label;old['quality']=q
    if label!=-2:events.append(dict(step=t,event='positive' if label>=0 else 'null',observation=obs,visual=key[1],label=label,weight=1.,quality=q,refresh=True))
  metadata={k:v for k,v in metadata.items() if t-k[0]<=24}
 result=dict(fingerprint=fp,events=events,quality=quality,stats=stats,definition='Same120s physical window, same label/null tests, notify resolved same-label confidence and idempotently reconcile same root.')
 return result

def fusion(m,r,fs,p,name,cfg,audit,physical,no_weak=False,unit=False):
 weight=0. if no_weak else cfg['weight'];rule=cfg['rule'] if cfg['rule']!='prior_v3' else 'prior_'+cfg['prior_rule']
 models=m.refine_memory.admissions(fs,p,name,cfg['bias'],rule) if weight and rule not in ['none','physical'] else []
 if audit['mode']=='signed' and weight:models=models+r.weak_null(fs,p,cfg)
 by={}
 for e in models:by.setdefault(e['step'],[[],[]])[0].append(e)
 for e in physical['events']:by.setdefault(e['step'],[[],[]])[1].append(e)
 prior={};status={};last_positive={};emitted={};ops=[]
 for t,(models,audits) in sorted(by.items()):
  touched=set();resolved=set()
  for e in models:k=e['observation'],e['visual'];prior[k]=(int(e['label']),weight);touched.add(k)
  for e in audits:
   k=e['observation'],e['visual'];label=int(e.get('next',-2) if e['event']=='retract' else e['label']);q=1. if unit else physical['quality'].get(f'{t}:{k[0]}',{}).get(str(k[1]),0.)
   status[k]=(label,audit['gain']*q);touched.add(k)
   if label>=0:last_positive[k]=(label,audit['gain']*q)
   if e['event'] in ['positive','null']:resolved.add(k)
  for k in sorted(touched):
   model=prior.get(k);label,pw=status.get(k,(-2,0.))
   if label>=-1:phys=(label,pw)
   else:
    old=last_positive.get(k);phys=(old[0],old[1]*.5) if old else None
   desired=m.evidence_fusion.combine(model,phys)
   if desired is not None and (desired[0]<0 or desired[1]<=1e-10):desired=None
   if desired==emitted.get(k) and k not in resolved:continue
   emitted[k]=desired;ops.append(dict(step=t,observation=k[0],visual=k[1],action='erase' if desired is None else 'put',label=-1 if desired is None else int(desired[0]),weight=0. if desired is None else float(desired[1])))
 return ops

def event_quality(p,name):
 if '_quality' in p:return p['_quality']
 d=p['data'];q={}
 for e in events(p['dummy'],p,name,'legacy',0.,0.):
  t,obs=e['step'],e['observation'];token=f'{t}:{obs}'
  if token in q:continue
  f=d.captured[obs];a=witnesses(window_evidence(d,t,start=obs-17,end=min(t+1,obs+25),vi=f['vi'],ai=f['ai']))
  q[token]={str(int(i)):float(a['quality'][row]) for row,i in enumerate(f['vi'])}
 p['_quality']=q;return q

def events(fs,p,name,policy,beta,weak):
 if '_events' not in p:p['_events']=audit_events(fs,p['data'],beta,0.)
 return p['_events']

m=SimpleNamespace(apply_homography=apply_homography,assign=assign,
 refine_memory=SimpleNamespace(admissions=admissions),
 evidence_fusion=SimpleNamespace(combine=combine),events=events)
r=SimpleNamespace(weak_null=weak_null)

def fingerprint(d):
 h=hashlib.sha256(str(d.start).encode())
 for a in [d.inputs['times'],d.H,d.pixel,d.ais,d.inputs['video_mask'],d.inputs['ais_mask']]:h.update(np.ascontiguousarray(a).tobytes())
 d._audit_fingerprint=h.hexdigest()[:24]

def make_prepared(inp,teachers,report):
 from controller import selection
 selected=selection(inp,teachers,report['first_output_step'],report.get('epochs',[]))
 d=CaptureData(inp,teachers,selected,report['first_output_step'],.5);d.captured=[None]*d.T
 dummy=score_frames(ZeroModel(),d,np.zeros(28,np.float32))
 features=[None if d.captured[t] is None else window_evidence(d,t,vi=d.captured[t]['vi'],ai=d.captured[t]['ai'])['features'] for t in range(d.T)]
 p=dict(data=d,dummy=dummy,ev_features=features)
 p,stats=repaired(p,'portable');fingerprint(p['data']);return p,stats

def identity(fs,p,config):
 cfg=config['setting'];audit=config['audit'];name='portable'
 if config['refresh']:
  physical=sweep(m,p,None)
  original=m.events;m.events=lambda *a,**k:physical['events']
 else:physical=None;original=None
 try:
  if audit['mode'] in ['legacy','none']:
   rule=cfg['rule'] if cfg['rule']!='prior_v3' else 'prior_'+cfg['prior_rule']
   ev=stream(fs,p,name,cfg['bias'],rule,cfg['weight'],physical=audit['mode']!='none')
   return identity_deltas(p,name,override_events=ev)['deltas']
  ops=fusion(m,r,fs,p,name,cfg,audit,physical) if config['refresh'] else fusion_ops(fs,p,name,cfg,audit)
  return support(p,ops)
 finally:
  if original is not None:m.events=original

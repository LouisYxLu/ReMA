import numpy as np
FAULTS=[]

def corrupt(roots,t):
 for e in FAULTS:
  if e['step']!=t:continue
  k=e['observation'],e['visual']
  assert k in roots,'State fault cannot create a missing history root'
  roots[k]=(int(e['bad']),)+roots[k][1:]

def ledger(m,p,stream,kind='events',no_revision=False,monitor=()):
 d=p['data'];by={};seen=set()
 for e in stream:
  key=e['observation'],e['visual'];positive=e['event']=='positive' if kind=='events' else e['action']=='put'
  if no_revision:
   if not positive or key in seen:continue
   seen.add(key)
  by.setdefault(e['step'],[]).append(e)
 roots={};last=np.full(d.V,-999,int);pixel=np.zeros((d.V,2));reset=np.zeros(d.V,int);out=[None]*d.T
 keys=[(int(e['observation']),int(e['visual'])) for e in monitor];labels=np.full((len(keys),d.T),-1,np.int32);weights=np.zeros((len(keys),d.T),np.float32);causes={}
 def mark(t,before,cause):
  for n,k in enumerate(keys):
   old=before.get(k);now=roots.get(k)
   if old is not None and (now is None or old[0]!=now[0]):causes[f'{n}:{t}']=cause
 for t in range(d.start,d.T):
  f=d.captured[t];vi,ai=f['vi'],f['ai'];visible=np.flatnonzero(d.inputs['video_mask'][t]);changed=[]
  for i in visible:
   if last[i]>=0 and (t-last[i]>6 or np.linalg.norm((d.center[t,i]-pixel[i])/d.scale)>.25):changed.append(i)
  if t>d.start and len(visible):
   q=d.pixel[t,visible];shift=np.linalg.norm(m.apply_homography(q,d.H[t])-m.apply_homography(q,d.H[t-1]),axis=-1)
   changed.extend(visible[~np.isfinite(shift)|(shift>40.)].tolist())
  for i in changed:reset[i]=t
  before=dict(roots);roots={k:v for k,v in roots.items() if k[0]>=reset[k[1]]};mark(t,before,'reset')
  before=dict(roots);roots={k:v for k,v in roots.items() if t-k[0]<=36};mark(t,before,'expiry')
  last[visible]=t;pixel[visible]=d.center[t,visible];votes={};owners={}
  for (obs,i),entry in roots.items():
   j,w=entry[:2]
   if t-last[i]>6:continue
   mass=w*np.exp(-(t-obs)/24.);row=votes.setdefault(i,{});row[j]=row.get(j,0.)+mass;col=owners.setdefault(j,{});col[i]=col.get(i,0.)+mass
  pos=np.zeros((len(vi),len(ai)),np.float32);comp=pos.copy();vr={int(i):r for r,i in enumerate(vi)};ac={int(j):c for c,j in enumerate(ai)};mask=f['tensors']['candidate'].numpy()
  for i,row in votes.items():
   if i not in vr:continue
   total=sum(row.values())
   for j,mass in row.items():
    if j in ac and mask[vr[i],ac[j]]:pos[vr[i],ac[j]]=mass/total*mass/(mass+1.)
  for j,col in owners.items():
   if j not in ac:continue
   i,mass=max(col.items(),key=lambda z:(z[1],-z[0]));total=sum(col.values());row=vr.get(i);c=ac[j]
   if row is None or not mask[row,c] or mass<1. or mass/total<.8 or sum(k[1]==i and v[0]==j for k,v in roots.items())<2:continue
   val=mass/total*mass/(mass+1.);comp[:,c]=-val;comp[row,c]=0.
  out[t]=dict(positive=pos,competition=comp)
  before=dict(roots)
  for e in by.get(t,[]):
   k=e['observation'],e['visual']
   if k[0]<reset[k[1]]:continue
   if kind=='ops':
    if e['action']=='put':roots[k]=(int(e['label']),float(e['weight']))
    else:roots.pop(k,None)
   elif e['event']=='positive':roots[k]=(int(e['label']),float(e.get('weight',1.)))
   elif k in roots:
    old=roots[k]
    if e['event']=='retract' and e.get('next',-1)>=0:roots.pop(k,None)
    elif (old[2] if len(old)==3 else old[1])<1.:roots.pop(k,None)
    elif len(old)==2:roots[k]=(old[0],old[1]/2.,old[1])
  mark(t,before,'semantic_revision')
  corrupt(roots,t)
  for n,k in enumerate(keys):
   if k in roots:labels[n,t]=roots[k][0];weights[n,t]=roots[k][1]
 return out,dict(labels=labels,weights=weights,causes=causes)

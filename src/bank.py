import copy
import numpy as np
import runtime as r
from evidence import witnesses, window_evidence
from features import SceneFeatures

def reconcile(p):
 d=copy.copy(p['data']);d.captured=list(d.captured);d.memory=[[] for _ in range(d.T)];bank={};last=np.full(d.V,-999,int);last_track=last.copy();position=np.zeros((d.V,2));reset=np.zeros(d.V,int);metadata={};stats=dict(frames_changed=0,record_updates=0,record_relabels=0,record_null_removals=0,confidence_updates=0,newer_records_protected=0);old=p['data']
 for t in range(d.start,d.T):
  visible=np.flatnonzero(d.inputs['video_mask'][t]);changed=[int(i) for i in visible if last_track[i]>=0 and (t-last_track[i]>6 or np.linalg.norm((d.center[t,i]-position[i])/d.scale)>.25)]
  for i in changed:reset[i]=t;bank.pop(i,None)
  last_track[visible]=t;position[visible]=d.center[t,visible];last[visible]=t
  bank={i:x for i,x in bank.items() if t-last[i]<=24 and x[0]>=reset[i]}
  d.memory[t]=sorted(bank.values(),key=lambda x:x[3],reverse=True)[:32]
  if d.memory[t]!=old.memory[t]:
   stats['frames_changed']+=1;d.captured[t]=SceneFeatures.frame(d,t)
  if t<d.start+6 or (t-d.start)%6:continue
  obs=t-6
  for row,i in enumerate(d.captured[obs]['vi']):metadata[obs,int(i)]=row
  for at in sorted({k[0] for k in metadata}):
   if t-at>24:continue
   frame=d.captured[at];a=witnesses(window_evidence(d,t,start=at-17,end=min(t+1,at+25),vi=frame['vi'],ai=frame['ai']))
   for (root,i),row in metadata.items():
    if root!=at or at<reset[i]:continue
    local=int(a['label'][row]);label=int(frame['ai'][local]) if local>=0 else local;q=float(a['quality'][row]);current=bank.get(i)
    if at==obs:
     if label>=0 and d.inputs['video_mask'][at,i] and d.inputs['ais_mask'][at,label]:bank[i]=(at,i,label,t,q)
     elif label==-1:bank.pop(i,None)
    elif current is not None and current[0]==at:
     if label>=0:
      updated=(at,i,label,current[3],q)
      if updated!=current:
       stats['record_updates']+=1;stats['record_relabels']+=int(current[2]!=label);stats['confidence_updates']+=int(abs(current[4]-q)>1e-8)
      bank[i]=updated
     elif label==-1:bank.pop(i,None);stats['record_null_removals']+=1
    elif current is not None and current[0]>at and label!=-2:stats['newer_records_protected']+=1
  metadata={k:v for k,v in metadata.items() if t-k[0]<=24}
 # Physical audit inputs and current geometry are identical; only bank content/quality changes.
 d.bank_reconciled=True
 result=dict(p,data=d,bank_review=stats);r.fingerprint(d);return result

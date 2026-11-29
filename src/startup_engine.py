from pathlib import Path
import numpy as np
from geometry import Config,prepare_observations,apply_homography,assignment_with_rejection,_teacher_features,run_teacher
from startup_observation import moving,probes,pole_safe,forward_check
SEEDS=(20261013,20261014,20261015)
class Sensors:
 def fitness(self,H,n,end):
  # Original cost uses only observations through each t, including velocity,
  # opposing-motion rejection and stationary/moving disagreement checks.
  mv,ma=moving(self.inp,n)
  if min(len(mv),len(ma))<3:return dict(benefit=0.,pairs=[],count=0)
  blocks=[];V=self.inp['video_mask'].shape[1];previous=np.full(V,-1,int)
  for t in range(n,end):
   vi,ai,_,cost,_=_teacher_features(self.water,t,H,Config(),previous)
   b=np.full((V,self.inp['ais_mask'].shape[1]),np.inf)
   if cost is not None:b[np.ix_(vi,ai)]=cost
   blocks.append(b[np.ix_(mv,ma)])
  costs=np.stack(blocks);finite=np.isfinite(costs);num=finite.sum(0)
  mean=np.sum(np.where(finite,costs,0),0)/np.maximum(num,1)
  # Every validation frame must support the association, as in the fixed
  # three-frame forward check. No association is forced for missing ships.
  mean[num<len(blocks)]=np.inf
  rr,cc=assignment_with_rejection(mean,.85)
  pairs=[(int(mv[i]),int(ma[j])) for i,j in zip(rr,cc)]
  return dict(benefit=float(sum(1-mean[i,j]/.85 for i,j in zip(rr,cc))),pairs=pairs,count=len(pairs))
 def select_bank(self,e,setting):
  if e['branches'] is None:return None
  ranked=[]
  for j,b in enumerate(e['branches']):
   c=b['candidate'];valid=(b['forward']['passed'] and b['physical']['count']>=3 and c['uncertainty_m']<=setting['uncertainty_m'] and c['competition_gap']>=setting['competition_gap'])
   ranked.append((bool(valid),b['physical']['benefit'],j))
  if sum(v for v,_,_ in ranked)<setting['valid_branches']:return None
  ranked.sort(reverse=True);order=[j for _,_,j in ranked]
  return dict(branches=[e['branches'][j] for j in order],valid_count=sum(v for v,_,_ in ranked),order=order,fit_end=e['fit_end'],end=e['end'])
 def readiness(self,setting):
  next_fit=3;T=len(self.inp['times'])
  for n in range(3,T-3):
   if n<next_fit:continue
   mv,ma=moving(self.inp,n)
   if min(len(mv),len(ma))<3:continue
   next_fit=n+3;e=self.evidence(n);bank=self.select_bank(e,setting)
   if bank is not None:return bank
  return None
 def teacher_bank(self,bank):
  tag=(bank['fit_end'],tuple(bank['order']))
  if tag in self.teachers:return self.teachers[tag]
  results=[]
  for b in bank['branches']:
   c=b['candidate'];cfg=Config(seed=b['seed'],warmup_seconds=bank['end']*5)
   results.append(run_teacher(self.inp,c['H'],cfg,c['anchors']))
  self.teachers[tag]=results;return results
 def confirm(self,old,bank,setting):
  n,end=bank['fit_end'],bank['end'];current=[r['H_trace'][end-1] for r in old]
  before=[self.fitness(H,n,end) for H in current];oi=max(range(3),key=lambda i:before[i]['benefit']);a=before[oi]
  b=bank['branches'][0];fresh=b['physical'];margin=setting['competition_gap']
  if fresh['count']<3 or fresh['count']<a['count']:return None
  ids=sorted({i for i,j in fresh['pairs']});q=self.water['video_xy'][n:end][:,ids][self.inp['video_mask'][n:end][:,ids]]
  shift=float(np.percentile(np.linalg.norm(apply_homography(q,b['candidate']['H'])-apply_homography(q,current[oi]),axis=1),90))
  close=shift<=Config().geometry_total_shift_m
  if not ((close and fresh['benefit']+1e-8>=a['benefit']*(1-margin)) or fresh['benefit']>a['benefit']*(1+margin)+1e-8):return None
  for other in bank['branches'][1:]:
   other_shift=float(np.percentile(np.linalg.norm(apply_homography(q,other['candidate']['H'])-apply_homography(q,b['candidate']['H']),axis=1),90))
   if other_shift>Config().geometry_total_shift_m and other['physical']['benefit']>=fresh['benefit']*(1-margin):return None
  return dict(old=a,new=fresh,shift_p90_m=shift,observed_through_step=end-1,effective_step=end,independent_hypotheses=3)

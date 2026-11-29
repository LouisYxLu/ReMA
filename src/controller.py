import numpy as np
from geometry import Config,run_teacher,apply_homography,select_teacher
from startup_engine import Sensors,SEEDS
def splice(before,after,end):
 result=[]
 for a,b in zip(before,after):
  r=dict(b)
  for k in ['predictions','locations','H_trace']:
   r[k]=b[k].copy();r[k][:end]=a[k][:end]
  r['events']=[e for e in a['events'] if e.get('step',len(a['predictions']))<end]+b['events']
  result.append(r)
 return result

def stable(engine,last,fresh):
 a=last['branches'][0];b=fresh['branches'][0]
 common=set(map(tuple,a['physical']['pairs']))&set(map(tuple,b['physical']['pairs']))
 if len(common)<3:return False
 ids=sorted({i for i,j in common});n=fresh['fit_end'];end=fresh['end']
 q=engine.water['video_xy'][n:end][:,ids][engine.inp['video_mask'][n:end][:,ids]]
 shift=np.linalg.norm(apply_homography(q,a['candidate']['H'])-apply_homography(q,b['candidate']['H']),axis=1)
 return bool(np.percentile(shift,90)<=Config().geometry_total_shift_m/2)

def continuous(engine,u,progress=lambda _:None):
 setting=dict(uncertainty_m=float(u),competition_gap=.02,valid_branches=3,fresh_steps=3)
 bank=engine.readiness(setting)
 if bank is None:return None,dict(status='not_ready',first_output_seconds=None,confirmation_seconds=None,epochs=[])
 start=bank['end'];active=engine.teacher_bank(bank)
 report=dict(status='provisional',first_output_step=start,first_output_seconds=start*5,confirmation_seconds=None,epochs=[],corrections=[],independent_provisional_hypotheses=3)
 last=None;consecutive=0
 for n in range(start+3,len(engine.inp['times'])-3,3):
  fresh=engine.select_bank(engine.evidence(n),setting)
  if fresh is None:
   last=None;consecutive=0;continue
  event=engine.confirm(active,fresh,setting)
  if event is None:
   last=None;consecutive=0;continue
  consecutive=consecutive+1 if last is not None and stable(engine,last,fresh) else 1
  end=fresh['end'];confirmed=(consecutive>=2 and n-start>=Config().validate_steps)
  if confirmed:
   # A single camera calibration is now supported by repeated fresh windows.
   # Original stochastic geometry paths share this accepted calibration.
   c=fresh['branches'][0]['candidate']
   after=[run_teacher(engine.inp,c['H'],Config(seed=seed,warmup_seconds=end*5),c['anchors']) for seed in SEEDS]
  else:after=engine.teacher_bank(fresh)
  active=splice(active,after,end);report['epochs'].append(end)
  report['corrections'].append(dict(effective_step=end,seconds=end*5,confirmed=confirmed,consistent_fresh_windows=consecutive,evidence=event))
  progress(f'correction {end*5}s, confirmed={confirmed}')
  if confirmed:
   report.update(status='confirmed_handoff',confirmation_seconds=end*5,confirmed_calibration='single physically confirmed mapping, original three stochastic refinement paths')
   return active,report
  last=fresh
 return active,report

def selection(inp,teachers,start,epochs):
 result=select_teacher(inp,teachers,eta=.5,start=start)
 for end in epochs:
  next_selection=select_teacher(inp,teachers,eta=.5,start=end)
  for k in ['predictions','locations','weight_trace','selected_trace']:next_selection[k][:end]=result[k][:end]
  result=next_selection
 return result

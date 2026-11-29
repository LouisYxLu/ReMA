import numpy as np
import runtime as r
from startup import PortableSensors
from geometry import select_teacher

def prior_selection(inp,teachers,start,epochs):
    engine=PortableSensors(inp);T=len(inp['times'])
    def run(begin):
        result=select_teacher(inp,teachers,eta=.5,start=begin);support=np.array([engine.fitness(x['H_trace'][begin],max(0,begin-3),begin)['benefit'] for x in teachers]);positive=np.maximum(support,np.finfo(float).tiny);prior=np.log(positive/positive.sum());current=np.zeros(3);by={int(e['step']):np.asarray(e['loss']) for e in result['events']}
        for t in range(begin,T):
            weights=np.exp(current+prior-np.max(current+prior));weights/=weights.sum();k=int(np.argmax(weights));result['weight_trace'][t]=weights;result['selected_trace'][t]=k;result['predictions'][t]=teachers[k]['predictions'][t];result['locations'][t]=teachers[k]['locations'][t]
            if t in by:current-=.5*by[t]
        return result
    result=run(start)
    for end in epochs:
        newer=run(end)
        for k in ['predictions','locations','weight_trace','selected_trace']:newer[k][:end]=result[k][:end]
        result=newer
    return result

def events_stream(fs,p,cfg,phy,hold):
 setting=cfg['setting'];au=cfg['audit'];rf=cfg['refresh']
 if not rf:phy=dict(events=r.events(p['dummy'],p,'focus','legacy',0.,0.),quality=r.event_quality(p,'focus'))
 ev=[e for e in phy['events'] if not(hold and e['event']=='retract' and e.get('next',-2)==-2)]
 if au['mode'] in ['legacy','none']:
  old=r.m.events;r.m.events=lambda *a,**k:ev
  try:ops=r.stream(fs,p,'focus',setting['bias'],setting['rule'],setting['weight'],physical=au['mode']!='none')
  finally:r.m.events=old
  return ops,'events'
 if rf:ops=r.fusion(r.m,r.r,fs,p,'focus',setting,au,dict(phy,events=ev))
 else:
  old=r.m.events;r.m.events=lambda *a,**k:ev
  try:ops=r.fusion_ops(fs,p,'focus',setting,au)
  finally:r.m.events=old
 return ops,'ops'

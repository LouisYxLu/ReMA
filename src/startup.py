"""The current sensor-only adaptive startup, with memory-only numerical memoization."""
from pathlib import Path
import numpy as np
from geometry import prepare_observations
from startup_engine import Sensors
from startup_observation import proposal
from controller import continuous

class PortableSensors(Sensors):
    def __init__(self, inp):
        self.inp=inp;self.name='portable';self.mode='deployment'
        self.water=prepare_observations(inp,.5)
        self.events={};self.fits={};self.teachers={}
    def proposal(self,n,seed):
        key=(n,seed)
        if key not in self.fits:self.fits[key]=proposal(self.inp,n,seed)
        return self.fits[key]
    def evidence(self,n):
        if n in self.events:return self.events[n]
        from startup_engine import SEEDS
        from startup_observation import probes,pole_safe,forward_check
        end=n+3;branches=[];q=probes(self.water,end)
        for seed in SEEDS:
            candidate,why=self.proposal(n,seed)
            if candidate is None or not pole_safe(candidate['H'],q):
                value=dict(fit_end=n,end=end,branches=None,reason='missing_safe_independent_hypothesis',seed=seed)
                break
            branches.append(dict(candidate=candidate,seed=seed,
                forward=forward_check(candidate['H'],candidate['anchors'],self.water,n,end),
                physical=self.fitness(candidate['H'],n,end)))
        else:value=dict(fit_end=n,end=end,branches=branches,reason='physical_evidence')
        self.events[n]=value
        return value

def run(inp,progress=lambda msg:None):
    return continuous(PortableSensors(inp),40,progress)

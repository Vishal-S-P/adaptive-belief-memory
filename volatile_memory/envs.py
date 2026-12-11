from __future__ import annotations
"""Vectorized controlled-duration T-maze; all hidden labels are evaluator-only."""
from dataclasses import dataclass, asdict
import numpy as np

@dataclass
class Task:
    name: str = 'volatile'
    horizon: int = 64
    q: float = 0.7
    glimpse: float = 0.5
    epsilon_min: float = 0.005
    epsilon_max: float = 0.05
    epsilon: float | None = None
    drift: bool = False
    drift_low: float = 0.003
    drift_high: float = 0.1
    drift_period: int = 32
    corridors: int = 5
    length: int = 5
    def validate(self):
        assert self.name in ('volatile','endless')
        assert self.horizon >= 2 and .5 < self.q <= 1 and 0 < self.glimpse <= 1
        assert 0 < self.epsilon_min <= self.epsilon_max < .5
        assert self.epsilon is None or 0 <= self.epsilon < .5
        assert self.drift_period > 0 and 0 <= self.drift_low < .5 and 0 <= self.drift_high < .5
        assert self.corridors > 0 and self.length > 0
    @property
    def steps(self):
        return self.horizon if self.name == 'volatile' else self.corridors*(self.length+1)

class MazeBatch:
    """Pre-generated exogenous paths permit exact matched evaluation across policies.
    At t=0 draw a side. For t>0 switch BEFORE displaying observation t.
    Actions 0/1 mean left/right. Non-junction actions have no effect.
    Endless uses fixed length and continues after mistakes to avoid survivor bias.
    Report full-episode success AND junction correctness; not original dynamics.
    """
    def __init__(self, task, n, seed):
        task.validate(); self.task=task; self.n=n; self.seed=seed
        rng=np.random.default_rng(seed); T=task.steps
        self.epsilon=np.zeros((T,n)); self.side=np.zeros((T,n),dtype=np.int64)
        self.obs=np.zeros((T,n,3),dtype=np.float32); self.decisions=np.zeros(T,dtype=bool)
        self.switch=np.zeros((T,n),dtype=bool)
        self.sign=np.zeros((T,n),dtype=np.int64)
        if task.name=='volatile':
            rates=np.full(n,task.epsilon) if task.epsilon is not None else np.exp(rng.uniform(np.log(task.epsilon_min),np.log(task.epsilon_max),n))
            initial_phase=rng.integers(2,size=n)
            for t in range(T):
                rate=np.where((t//task.drift_period+initial_phase)%2,task.drift_high,task.drift_low) if task.drift else rates
                self.epsilon[t]=rate
                if t==0:self.side[t]=rng.integers(2,size=n)
                else:
                    self.switch[t]=rng.random(n)<rate
                    self.side[t]=self.side[t-1]^self.switch[t]
                seen=rng.random(n)<task.glimpse
                correct=rng.random(n)<task.q
                observed=np.where(correct,self.side[t],1-self.side[t])
                self.sign[t]=np.where(seen,2*observed-1,0)
                self.obs[t,:,0]=t/(T-1)
            self.decisions[-1]=True
        else:
            hints=rng.integers(2,size=(task.corridors,n))
            for t in range(T):
                corridor,x=divmod(t,task.length+1)
                self.side[t]=hints[corridor]
                self.obs[t,:,0]=x/task.length
                if x==0:self.sign[t]=2*hints[corridor]-1
                if t and x==0:self.switch[t]=self.side[t]!=self.side[t-1]
                self.decisions[t]=x==task.length
        self.obs[:,:,1]=(self.sign==-1);self.obs[:,:,2]=(self.sign==1)
        self.t=0
    def step(self,actions):
        actions=np.asarray(actions);assert actions.shape==(self.n,)
        assert np.all((actions==0)|(actions==1))
        r=np.where(actions==self.side[self.t],1.,-1.).astype(np.float32) if self.decisions[self.t] else np.zeros(self.n,np.float32)
        self.t+=1
        return r,self.t==self.task.steps
    def config(self):return asdict(self.task)

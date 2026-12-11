"""Original Color-Cubes dynamics, with a separately defined volatile variant.
Actions: up/down/left/right/interact. Colors index cube identity.
No global RNG, hidden-state features, or rewards in policy observations.
"""
from dataclasses import dataclass,asdict
import numpy as np

@dataclass
class Config:
    variant:str='standard'
    observation_mode:str='events'
    feedback:float=0.
    grid:int=5
    cubes:int=3
    pickups:int=3
    horizon:int=150
    teleport:float=.3
    rate_min:float=.005
    rate_max:float=.05
    reliability:float=.7
    glimpse:float=.5

class CubeEnv:
    def __init__(self,cfg,seed):
        self.cfg=cfg;self.rng=np.random.default_rng(seed);self.reset()
    def reset(self):
        c=self.cfg;self.pos=self.rng.choice(c.grid*c.grid,c.cubes,replace=False)
        self.agent=np.array([c.grid//2,c.grid//2]);self.target=int(self.rng.integers(c.cubes));self.count=0;self.t=0;self.done=False
        self.rate=float(np.exp(self.rng.uniform(np.log(c.rate_min),np.log(c.rate_max)))) if c.variant=='volatile' else c.teleport
        self.last_moves=np.zeros(c.cubes,bool);return self.observe(True)
    def relocate(self,color):
        free=np.setdiff1d(np.arange(self.cfg.grid**2),self.pos)
        if len(free):self.pos[color]=self.rng.choice(free);self.last_moves[color]=True
    def observe(self,announced=False):
        c=self.cfg;signals=np.zeros((c.cubes,c.grid*c.grid),np.float32)
        if c.variant=='standard':
            if announced or c.observation_mode=='full':signals[np.arange(c.cubes),self.pos]=1
        else:
            seen=self.rng.random(c.cubes)<c.glimpse
            good=self.rng.random(c.cubes)<c.reliability
            wrong=(self.pos+self.rng.integers(1,c.grid*c.grid,size=c.cubes))%(c.grid*c.grid)
            reported=np.where(good,self.pos,wrong);ids=np.flatnonzero(seen);signals[ids,reported[ids]]=1
        self.obs=np.concatenate((self.agent/max(1,c.grid-1),np.eye(c.cubes)[self.target],signals.flatten())).astype(np.float32)
        return self.obs.copy()
    def step(self,action):
        if self.done:raise RuntimeError('Step after termination')
        c=self.cfg;self.last_moves[:]=False;before=self.agent.copy();target=np.array(divmod(int(self.pos[self.target]),c.grid));reward=0.;picked=False
        if np.array_equal(before,target) and action!=4:reward-=.1
        if action<4:
            self.agent=np.clip(before+np.array([(0,1),(0,-1),(-1,0),(1,0)])[action],0,c.grid-1)
            if abs(self.agent-target).sum()>abs(before-target).sum():reward-=.01
            reward-=.01
        elif action==4:
            if np.array_equal(self.agent,target):
                reward=1.;self.count+=1;picked=True;old=self.target;self.relocate(old)
                remaining=[i for i in range(c.cubes) if i!=old]
                if remaining:self.target=int(self.rng.choice(remaining))
            else:reward=-.1
        else:raise ValueError(action)
        if c.variant=='standard':
            # Original: stochastic non-target move only if no successful pickup.
            if not picked and c.cubes>1 and self.rng.random()<c.teleport:self.relocate(int(self.rng.choice([i for i in range(c.cubes) if i!=self.target])))
        else:
            # Silent global event: one uniformly selected cube (possibly target).
            if self.rng.random()<self.rate:self.relocate(int(self.rng.integers(c.cubes)))
        self.t+=1;self.done=self.count>=c.pickups or self.t>=c.horizon
        obs=self.observe(bool(self.last_moves.any()))
        return obs,reward,self.done,{'success':self.count>=c.pickups,'pickups':self.count,'steps':self.t}

TASKS={
 'standard':dict(grid=3,cubes=1,pickups=1,horizon=10,teleport=0.),
 'volatile':dict(grid=3,cubes=1,pickups=1,horizon=10,teleport=0.,variant='volatile',reliability=.7,glimpse=.5),
}
def task_config(name,feedback=0.):return Config(**TASKS[name],feedback=feedback)
class FeedbackEnv(CubeEnv):
    def __init__(self,cfg,seed):
        self.remembered=np.zeros(cfg.cubes,dtype=int)
        super().__init__(cfg,seed)
    def observe(self,announced=False):
        obs=super().observe(announced)
        reports=obs[2+self.cfg.cubes:].reshape(self.cfg.cubes,-1);seen=reports.sum(1)>0
        self.remembered[seen]=reports[seen].argmax(1)
        return obs
    def distance(self):
        target=int(self.obs[2:2+self.cfg.cubes].argmax());xy=np.array(divmod(int(self.remembered[target]),self.cfg.grid))
        return float(np.abs(xy/max(1,self.cfg.grid-1)-self.obs[:2]).sum())
    def step(self,action):
        before=self.distance();obs,reward,done,info=super().step(action)
        after=0. if done else self.distance();info['original_reward']=reward
        return obs,reward+self.cfg.feedback*(before-.99*after),done,info

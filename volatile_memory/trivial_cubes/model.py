import math
import torch
from torch import nn
from legacy_models import BeliefCell
MODELS=['lstm','gru','gtrxl','ssm','abm_learned','abm_informed','abm_single']
class InformedEmission(nn.Module):
    """Known sensor model initialization, trainable residual; NOT hidden-state input."""
    def __init__(self,k,q):
        super().__init__();q=min(q,.999)
        probs=torch.full((k,k),(1-q)/(k-1));probs.fill_diagonal_(q)
        self.register_buffer('base_log',probs.log())
        self.residual=nn.Sequential(nn.Linear(k,32),nn.Tanh(),nn.Linear(32,k))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
    def forward(self,x):return x@self.base_log+self.residual(x)
class FixedRateCell(BeliefCell):
    """One trained constant hazard, no episode-dependent inference of the rate."""
    def __init__(self,**kw):
        super().__init__(**kw);self.rate_logit=nn.Parameter(torch.tensor(math.log(.01/.99)))
    def hazards(self):return self.rate_logit.sigmoid().expand(self.m)
class CubeAgent(nn.Module):
    def __init__(self,kind,grid=5,cubes=3,hidden=128,reliability=1.):
        super().__init__();self.kind=kind;self.k=grid*grid;self.c=cubes;self.h=hidden;self.d=2+cubes+cubes*self.k;self.cache=64
        if kind in ('lstm','gru'):self.cell=(nn.LSTM if kind=='lstm' else nn.GRU)(self.d,hidden);size=hidden
        elif kind=='ssm':
            self.encoder=nn.Linear(self.d,hidden);self.decay=nn.Parameter(torch.zeros(hidden));size=hidden
        elif kind.startswith('abm'):
            cls=FixedRateCell if kind=='abm_single' else BeliefCell
            self.cell=cls(k=self.k,hmin=.0001,hmax=.4)
            if kind!='abm_learned':self.cell.likelihood=InformedEmission(self.k,reliability)
            size=cubes*(self.k+self.cell.m)
        elif kind=='gtrxl':
            from gtrxl_blocks import Transformer
            self.cell=Transformer({'num_blocks':2,'embed_dim':64,'num_heads':4,'positional_encoding':'relative','layer_norm':'pre','gtrxl':True,'gtrxl_bias':.2},self.d,150);size=64
        else:raise ValueError(kind)
        self.head=nn.Sequential(nn.Linear(size+2+cubes,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.pi=nn.Linear(64,5);self.v=nn.Linear(64,1)
        nn.init.orthogonal_(self.pi.weight,.01);nn.init.zeros_(self.pi.bias)
    def initial(self,b,device):
        if self.kind.startswith('abm'):return self.cell.initial(b*self.c,device)
        if self.kind=='gtrxl':return torch.zeros(b,self.cache,2,64,device=device)
        z=torch.zeros(1,b,self.h,device=device);return (z,z.clone()) if self.kind=='lstm' else z
    def step(self,obs,state,t):
        b=obs.shape[0]
        if self.kind in ('lstm','gru'):f,state=self.cell(obs[None],state);f=f[0]
        elif self.kind=='ssm':
            decay=self.decay.sigmoid();state=decay*state+(1-decay)*self.encoder(obs)[None];f=state[0].tanh()
        elif self.kind.startswith('abm'):
            signals=obs[:,2+self.c:].reshape(b*self.c,self.k);f,state=self.cell(signals,state);f=f.reshape(b,-1)
        else:
            positions=torch.arange(self.cache,device=obs.device)[None].expand(b,-1);mask=positions>=self.cache-min(t,self.cache)
            f,item=self.cell(obs,state,mask,positions);state=torch.cat((state[:,1:],item[:,None]),1)
        z=self.head(torch.cat((f,obs[:,:2+self.c]),-1));return self.pi(z),self.v(z).squeeze(-1),state
    def forward(self,obs):
        if self.kind in ('lstm','gru'):
            f,_=self.cell(obs,self.initial(obs.shape[1],obs.device));z=self.head(torch.cat((f,obs[:,:,:2+self.c]),-1));return self.pi(z),self.v(z).squeeze(-1)
        state=self.initial(obs.shape[1],obs.device);ps=[];vs=[]
        for t,x in enumerate(obs):p,v,state=self.step(x,state,t);ps.append(p);vs.append(v)
        return torch.stack(ps),torch.stack(vs)

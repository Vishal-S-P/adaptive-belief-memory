import math
import torch
from torch import nn

class BeliefCell(nn.Module):
    """Joint P(rate,state); hazard h is uniform redraw, epsilon=h/2 for K=2."""
    def __init__(self,k=2,m=6,hmin=.002,hmax=.4,nu=.001,single=False):
        super().__init__();self.k=k;self.m=1 if single else m;self.nu=nu;self.single=single
        self.register_buffer('rates',torch.logspace(math.log10(hmin),math.log10(hmax),self.m))
        if single:self.rate_logit=nn.Parameter(torch.tensor(math.log(.04/.96)))
        # Likelihood depends on observed cue, not position, rate, or hidden label.
        self.likelihood=nn.Sequential(nn.Linear(k,32),nn.Tanh(),nn.Linear(32,k))
    def initial(self,b,device):return torch.full((b,self.m,self.k),1/(self.m*self.k),device=device)
    def hazards(self):return self.rate_logit.sigmoid().view(1) if self.single else self.rates
    def forward(self,signals,b):
        h=self.hazards()[None,:,None]
        prior=(1-h)*b+h*b.sum(-1,keepdim=True)/self.k
        prior=(1-self.nu)*prior+self.nu*prior.sum(1,keepdim=True)/self.m
        # Normalize over all possible observed symbols for each hidden state.
        # This makes the learned factor an actual categorical emission model.
        symbols=torch.eye(self.k,device=signals.device,dtype=signals.dtype)
        log_emission=self.likelihood(symbols).log_softmax(dim=0)
        loglike=signals @ log_emission
        # All-zero (missing) glimpse gives neutral log likelihood.
        logpost=prior.clamp_min(1e-30).log()+loglike[:,None,:]
        b=torch.softmax(logpost.flatten(1),-1).reshape_as(prior)
        features=torch.cat((b.sum(1),b.sum(2)),dim=-1)
        return features,b

class Agent(nn.Module):
    def __init__(self,kind='abm',hidden=64,nu=.001,k=2):
        super().__init__();self.kind=kind;self.hidden=hidden;self.k=k
        if kind.startswith('abm'):
            self.cell=BeliefCell(k=k,nu=0 if kind=='abm_static' else nu,single=kind=='abm_single')
            size=k+self.cell.m
        elif kind in ('lstm','gru'):
            self.cell=(nn.LSTM if kind=='lstm' else nn.GRU)(k+1,hidden)
            size=hidden
        elif kind=='gtrxl':
            from gtrxl_blocks import Transformer
            self.transformer=Transformer({'num_blocks':2,'embed_dim':64,'num_heads':4,'positional_encoding':'relative','layer_norm':'pre','gtrxl':True,'gtrxl_bias':.2},k+1,512)
            size=64
        elif kind=='decay':
            self.encoder=nn.Sequential(nn.Linear(k+1,hidden),nn.Tanh())
            self.decay_logit=nn.Parameter(torch.zeros(hidden));size=hidden
        else:raise ValueError(kind)
        self.readout=nn.Sequential(nn.Linear(size+1,64),nn.Tanh())
        self.policy=nn.Linear(64,k);self.value=nn.Linear(64,1)
        nn.init.orthogonal_(self.policy.weight,.01);nn.init.zeros_(self.policy.bias)
    def initial(self,b,device):
        if self.kind.startswith('abm'):return self.cell.initial(b,device)
        s=torch.zeros((1,b,self.hidden),device=device)
        return (s,s.clone()) if self.kind=='lstm' else s
    def forward(self,obs):
        """Full episodes, [T,B,K+1]. Every call starts from a fresh memory."""
        T,B,_=obs.shape
        if self.kind=='gtrxl':
            memory=torch.zeros(B,64,2,64,device=obs.device);rows=[]
            positions=torch.arange(64,device=obs.device)[None,:].expand(B,-1)
            for t in range(T):
                mask=positions>=64-min(t,64)
                f,item=self.transformer(obs[t],memory,mask,positions)
                rows.append(f)
                memory=torch.cat((memory[:,1:],item[:,None]),1)
            features=torch.stack(rows)
        elif self.kind in ('lstm','gru'):features,_=self.cell(obs,self.initial(B,obs.device))
        else:
            state=self.initial(B,obs.device);rows=[]
            for t in range(T):
                if self.kind.startswith('abm'):f,state=self.cell(obs[t,:,1:],state)
                else:
                    decay=self.decay_logit.sigmoid()
                    state=decay*state+(1-decay)*self.encoder(obs[t])[None,:,:]
                    f=state[0]
                rows.append(f)
            features=torch.stack(rows)
        z=self.readout(torch.cat((features,obs[:,:,:1]),-1))
        return self.policy(z),self.value(z).squeeze(-1)

"""SB3 recurrent adapters for original 3-action Endless T-Maze."""
import torch
from torch import nn
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from models import BeliefCell

class RecurrentAdapter(nn.Module):
    def __init__(self,kind,input_size,hidden_size):
        super().__init__();self.kind=kind;self.input_size=input_size;self.hidden_size=hidden_size;self.num_layers=1
        if kind=='gru':self.gru=nn.GRU(input_size,hidden_size)
        elif kind=='ssm':
            self.encoder=nn.Linear(input_size,hidden_size);self.decay=nn.Parameter(torch.zeros(hidden_size))
        elif kind=='abm':
            self.belief=BeliefCell();self.projection=nn.Sequential(nn.Linear(2+self.belief.m+1,hidden_size),nn.Tanh())
        else:raise ValueError(kind)
    def forward(self,x,state):
        h,c=state
        if self.kind=='gru':
            y,h=self.gru(x,h);return y,(h,torch.zeros_like(h))
        rows=[]
        for obs in x:
            if self.kind=='ssm':
                d=self.decay.sigmoid();h=d*h+(1-d)*self.encoder(obs)[None]
                y=torch.tanh(h[0])
            else:
                B=obs.shape[0];size=self.belief.m*2;b=h[0,:,:size].reshape(B,self.belief.m,2)
                b=torch.where((b.sum((1,2),keepdim=True)>0),b,torch.ones_like(b)/size)
                features,b=self.belief(obs[:,1:],b)
                y=self.projection(torch.cat((features,obs[:,:1]),-1))
                h=torch.nn.functional.pad(b.flatten(1),(0,self.hidden_size-size))[None]
            rows.append(y)
        return torch.stack(rows),(h,torch.zeros_like(h))

class NavigationPolicy(RecurrentActorCriticPolicy):
    def __init__(self,observation_space,action_space,lr_schedule,recurrent_kind='gru',**kwargs):
        super().__init__(observation_space,action_space,lr_schedule,**kwargs)
        self.recurrent_kind=recurrent_kind
        self.lstm_actor=RecurrentAdapter(recurrent_kind,self.features_dim,self.lstm_output_dim)
        self.lstm_critic=RecurrentAdapter(recurrent_kind,self.features_dim,self.lstm_output_dim)
        self.optimizer=self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)

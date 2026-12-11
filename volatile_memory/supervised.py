"""Experiment B: separate supervised study; never pooled with RL outcomes."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from models import Agent

def data(seed,n,T,rate=None,drift=False):
    rng=np.random.default_rng(seed);K=8
    h=np.exp(rng.uniform(np.log(.005),np.log(.1),n)) if rate is None else np.full(n,rate)
    state=rng.integers(K,size=n);obs=np.zeros((T,n,K+1),np.float32);ys=np.empty((T,n),int);oracle=np.ones((n,K))/K;loss=[]
    for t in range(T):
        rate_now=np.full(n,.003 if (t//256)%2==0 else .1) if drift else h
        if t:
            redraw=rng.random(n)<rate_now;state=np.where(redraw,rng.integers(K,size=n),state)
            oracle=(1-rate_now[:,None])*oracle+rate_now[:,None]/K
        seen=rng.random(n)<.5;right=rng.random(n)<.6
        wrong=(state+rng.integers(1,K,n))%K;sign=np.where(right,state,wrong)
        obs[t,:,0]=t/max(1,T-1);obs[t,np.flatnonzero(seen),sign[seen]+1]=1;ys[t]=state
        like=np.full((n,K),.4/(K-1));like[np.arange(n),sign]=.6;like[~seen]=1
        oracle*=like;oracle/=oracle.sum(1,keepdims=True)
        loss.append(-np.log(oracle[np.arange(n),state].clip(1e-30)))
    return obs,ys,np.stack(loss)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--updates',type=int,default=1500);p.add_argument('--device',default='cuda');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);torch.manual_seed(a.seed);torch.set_num_threads(1)
    m=Agent(a.model,k=8).to(a.device);opt=torch.optim.Adam(m.parameters(),lr=.003);started=time.time()
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    for u in range(a.updates):
        x,y,_=data(a.seed*100000+u,32,256);logits,_=m(torch.tensor(x,device=a.device))
        loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),torch.tensor(y,device=a.device).flatten())
        opt.param_groups[0]['lr']=.003*.5*(1+np.cos(np.pi*u/a.updates));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if u%50==0:
            row={'update':u,'loss':float(loss.detach()),'seconds':time.time()-started}
            with open(out/'training.jsonl','a') as f:f.write(json.dumps(row)+'\n')
            print(row,flush=True)
    torch.save({'model':m.state_dict(),'config':vars(a)},out/'final.pt');rows=[]
    with torch.no_grad():
        for name,rate,T,drift in [('matched',None,256,False),('calmer',.001,256,False),('volatile',.25,256,False),('drift',None,1024,True)]:
            x,y,ideal=data(600000,256,T,rate,drift);losses=[]
            for start in range(0,256,32):
                logits,_=m(torch.tensor(x[:,start:start+32],device=a.device))
                loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),torch.tensor(y[:,start:start+32],device=a.device).flatten(),reduction='none').reshape(T,-1)
                losses.append(loss.cpu().numpy())
            loss=np.concatenate(losses,axis=1)
            np.savez_compressed(out/(name+'.npz'),per_episode_loss=loss.mean(0),per_episode_oracle_loss=ideal.mean(0))
            rows.append({'model':a.model,'seed':a.seed,'setting':name,'loss':float(loss.mean()),'oracle_loss':float(ideal.mean()),'excess_nats':float((loss-ideal).mean())})
    (out/'metrics.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()

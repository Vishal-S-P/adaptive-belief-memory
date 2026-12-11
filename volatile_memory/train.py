"""Shared full-episode recurrent PPO. No hidden-state supervision in RL."""
import argparse,json,os,time,random,math
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch.distributions import Categorical
from envs import Task,MazeBatch
from models import Agent

def write(path,data):
    p=Path(path);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(p)

def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    device=torch.device(args.device)
    task=Task(name=args.task,horizon=args.horizon)
    cfg=vars(args).copy();cfg['task_config']=asdict(task)
    write(out/'config.json',cfg)
    model=Agent(args.model,nu=args.nu).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr,eps=1e-5)
    total=0;started=time.time();best=-float('inf')
    write(out/'status.json',{'status':'running','pid':os.getpid(),'started':started})
    def save(name):torch.save({'model':model.state_dict(),'config':cfg,'steps':total,'optimizer':optimizer.state_dict()},out/name)
    try:
        for update in range(math.ceil(args.steps/(task.steps*args.envs))):
            batch=MazeBatch(task,args.envs,10000000+args.seed*1000000+update)
            obs=torch.tensor(batch.obs,device=device)
            decision=torch.tensor(batch.decisions,device=device)[:,None].expand(-1,args.envs)
            with torch.no_grad():
                logits,oldvalue=model(obs);dist=Categorical(logits=logits);actions=dist.sample();oldlog=dist.log_prob(actions)
                # Hidden side used ONLY by the environment to assign junction reward.
                rewards=torch.tensor(np.stack([batch.step(a)[0] for a in actions.cpu().numpy()]),device=device)
                advantages=torch.zeros_like(rewards);gae=torch.zeros(args.envs,device=device)
                for t in reversed(range(task.steps)):
                    nxt=oldvalue[t+1] if t+1<task.steps else 0.
                    delta=rewards[t]+args.gamma*nxt-oldvalue[t]
                    gae=delta+args.gamma*args.lam*gae;advantages[t]=gae
                returns=advantages+oldvalue
                actor_adv=advantages[decision];mean,std=actor_adv.mean(),actor_adv.std(unbiased=False)
                normalized=(advantages-mean)/(std+1e-8)
            losses=[];kls=[];optimizer.param_groups[0]['lr']=args.lr*(1-update/math.ceil(args.steps/(task.steps*args.envs)))
            for epoch in range(args.epochs):
                for ids in torch.randperm(args.envs,device=device).split(args.minibatch_envs):
                    logits,value=model(obs[:,ids]);d=Categorical(logits=logits)
                    lp=d.log_prob(actions[:,ids]);mask=decision[:,ids]
                    logratio=lp-oldlog[:,ids];ratio=logratio.exp();a=normalized[:,ids]
                    pl=-torch.minimum(ratio*a,ratio.clamp(1-args.clip,1+args.clip)*a)[mask].mean()
                    vl=.5*(value-returns[:,ids]).square().mean()
                    entropy=d.entropy()[mask].mean();loss=pl+args.vf*vl-args.ent*entropy
                    assert torch.isfinite(loss),'Nonfinite PPO loss'
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
                    losses.append(float(loss.detach()));kls.append(float(((ratio-1)-logratio)[mask].mean().detach()))
            total+=task.steps*args.envs
            row={'update':update+1,'steps':total,'seconds':time.time()-started,'return':float(rewards.sum(0).mean()),'loss':float(np.mean(losses)),'approx_kl':float(np.mean(kls))}
            if (update+1)%args.eval_every==0 or total>=args.steps:
                from evaluate import evaluate_one
                # Evaluation samples no actions; preserve Torch RNG anyway for future changes.
                rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                metrics,_=evaluate_one(model,task,256,400000,device)
                torch.set_rng_state(rng)
                if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
                row['validation']=metrics
                if metrics['mean_return']>best:best=metrics['mean_return'];save('best.pt')
                save('latest.pt')
            with open(out/'training.jsonl','a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        save('final.pt');write(out/'status.json',{'status':'completed','steps':total,'seconds':time.time()-started,'parameters':sum(p.numel() for p in model.parameters())})
    except BaseException as exc:
        write(out/'status.json',{'status':'failed','steps':total,'error':repr(exc)});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['lstm','gru','decay','abm','abm_single','abm_static','gtrxl'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--task',choices=['volatile','endless'],default='volatile');p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=2000000);p.add_argument('--horizon',type=int,default=64);p.add_argument('--envs',type=int,default=128)
    p.add_argument('--minibatch-envs',type=int,default=32);p.add_argument('--epochs',type=int,default=4);p.add_argument('--eval-every',type=int,default=10)
    p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--gamma',type=float,default=.99);p.add_argument('--lam',type=float,default=.95)
    p.add_argument('--clip',type=float,default=.2);p.add_argument('--ent',type=float,default=.01);p.add_argument('--vf',type=float,default=.5);p.add_argument('--nu',type=float,default=.001)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');run(p.parse_args())

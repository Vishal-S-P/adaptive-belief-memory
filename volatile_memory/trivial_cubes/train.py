"""Action-dependent full-episode PPO; padded post-terminal steps excluded."""
import argparse,json,time,math,os,random,sys
from pathlib import Path

from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Categorical
from env import Config,CubeEnv,FeedbackEnv,task_config,TASKS
from model import CubeAgent,MODELS


def write(path,data):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)

@torch.no_grad()
def collect(model,cfg,seeds,device,stochastic=True,training=False):
    envs=[(FeedbackEnv if training else CubeEnv)(cfg,int(s)) for s in seeds];B=len(envs);state=model.initial(B,device);obs=np.stack([e.obs for e in envs])
    observations=[];actions=[];rewards=[];masks=[];logs=[];values=[];hidden=[];agents=[];targets=[];moves=[]
    for t in range(cfg.horizon):
        active=np.array([not e.done for e in envs]);x=torch.as_tensor(obs,device=device)
        logits,value,state=model.step(x,state,t);dist=Categorical(logits=logits);a=dist.sample() if stochastic else logits.argmax(-1)
        observations.append(obs.copy());actions.append(a);values.append(value);logs.append(dist.log_prob(a));masks.append(active)
        hidden.append(np.stack([e.pos.copy() for e in envs]));agents.append(np.stack([e.agent.copy() for e in envs]));targets.append([e.target for e in envs]);moves.append(np.stack([e.last_moves.copy() for e in envs]))
        reward=np.zeros(B,np.float32)
        for i,(e,action) in enumerate(zip(envs,a.cpu().numpy())):
            if active[i]:obs[i],reward[i],_,_=e.step(int(action))
            else:obs[i]=0
        rewards.append(reward)
    return {'obs':torch.as_tensor(np.stack(observations),device=device),'actions':torch.stack(actions),'value':torch.stack(values),'logp':torch.stack(logs),'rewards':torch.as_tensor(np.stack(rewards),device=device),'mask':torch.as_tensor(np.stack(masks),device=device),
      'success':np.array([e.count>=cfg.pickups for e in envs]),'pickups':np.array([e.count for e in envs]),'steps':np.array([e.t for e in envs]),'rates':np.array([e.rate for e in envs]),'hidden':np.stack(hidden),'agents':np.stack(agents),'targets':np.array(targets),'moves':np.stack(moves)}

@torch.no_grad()
def evaluate(model,cfg,n,seedbase,device,out=None):
    batches=[]
    for start in range(0,n,32):batches.append(collect(model,cfg,np.arange(seedbase+start,seedbase+min(n,start+32)),device,False))
    keys=['success','pickups','steps','rates'];data={k:np.concatenate([b[k] for b in batches]) for k in keys}
    for k in ['obs','actions','rewards','mask','hidden','agents','targets','moves']:
        data[k]=np.concatenate([b[k].cpu().numpy() if torch.is_tensor(b[k]) else b[k] for b in batches],axis=1)
    data['seeds']=np.arange(seedbase,seedbase+n)
    data['returns']=data['rewards'].sum(0)
    metrics={'episodes':n,'success':float(data['success'].mean()),'mean_return':float(data['returns'].mean()),'mean_pickups':float(data['pickups'].mean()),'mean_steps':float(data['steps'].mean()),'mean_event_rate':float(data['rates'].mean()),'episodes_with_predecision_moves':float((data['moves'] & data['mask'][:,:,None]).any(axis=(0,2)).mean())}
    if out is not None:np.savez_compressed(str(out)+'.npz',**data);write(str(out)+'_metrics.json',metrics)
    return metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--task',choices=list(TASKS),required=True);p.add_argument('--profile',choices=['plain','shaped'],required=True);p.add_argument('--stage',choices=['development','final'],default='development');p.add_argument('--eval-interval',type=int,default=100000);p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=4000000);p.add_argument('--out',required=True);p.add_argument('--envs',type=int,default=64);p.add_argument('--epochs',type=int,default=4);p.add_argument('--minibatch',type=int,default=16);p.add_argument('--eval-every',type=int,default=20);p.add_argument('--eval-episodes',type=int,default=1024);p.add_argument('--validation-episodes',type=int,default=128);p.add_argument('--device',default='cuda');p.add_argument('--resume');p.add_argument('--feedback',type=float,default=1.);p.add_argument('--hidden',type=int,default=128);p.add_argument('--entropy',type=float,default=.1);p.add_argument('--lr',type=float,default=3e-4);a=p.parse_args();a.feedback=1. if a.profile=='shaped' else 0.;a.entropy=.1 if a.profile=='shaped' else .02
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    cfg=task_config(a.task,a.feedback);model=CubeAgent(a.model,grid=cfg.grid,cubes=cfg.cubes,hidden=a.hidden,reliability=1. if cfg.variant=='standard' else cfg.reliability).to(a.device);opt=torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5);total=0;update=0;started=time.time();best=-1.
    if a.resume:
        import shutil
        source=Path(a.resume);old=torch.load(source,map_location=a.device,weights_only=False);model.load_state_dict(old['model']);opt.load_state_dict(old['optimizer']);total=old['steps']
        history=[json.loads(line) for line in (source.parent/'training.jsonl').read_text().splitlines()];history=[row for row in history if row['steps']<=total];update=history[-1]['update'];best=max(row['validation']['success'] for row in history if 'validation'in row)
        (out/'training.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in history));shutil.copy2(source.parent/'best.pt',out/'best.pt')
    started=time.time()-(history[-1]['seconds'] if a.resume else 0)
    config=dict(vars(a),environment=asdict(cfg),parameters=sum(p.numel() for p in model.parameters()),primary_endpoint='final',entropy_schedule='plain:constant .02; shaped:.1 first half, linear to .01 by95% budget',feedback_source=('disabled' if a.profile=='plain' else 'last observed position per color; no hidden-state access'),reward_protocol=('original rewards in training and evaluation' if a.profile=='plain' else 'original reward plus discounted observed-map potential; evaluation uses original reward'),lr_schedule='constant',observations='custom color-indexed one-hot positions; all models same inputs; not upstream coordinate-triplet encoding');write(out/'config.json',config)
    def save(name):
        temp=out/(name+'.tmp');torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'config':config,'steps':total},temp);temp.replace(out/name)
    try:
        while total<a.steps:
            seeds=(2500000000 if a.stage=='final' else 2000000000)+a.seed*10000000+update*a.envs+np.arange(a.envs)
            b=collect(model,cfg,seeds,a.device,training=True);mask=b['mask'];T,B=mask.shape
            # Trimming a suffix that contains no active episodes is exact.
            T=int(mask.any(1).nonzero()[-1])+1
            for key in ['obs','actions','value','logp','rewards','mask']:b[key]=b[key][:T]
            mask=b['mask']
            with torch.no_grad():
                adv=torch.zeros_like(b['rewards']);gae=torch.zeros(B,device=a.device)
                for t in reversed(range(T)):
                    live=mask[t+1] if t+1<T else torch.zeros(B,device=a.device,dtype=torch.bool)
                    nxt=b['value'][t+1] if t+1<T else 0
                    delta=b['rewards'][t]+.99*nxt*live-b['value'][t]
                    gae=(delta+.99*.95*gae*live)*mask[t];adv[t]=gae
                returns=adv+b['value'];norm=(adv-adv[mask].mean())/(adv[mask].std(unbiased=False)+1e-8)
            losses=[];kls=[];opt.param_groups[0]['lr']=a.lr
            for epoch in range(a.epochs):
                for ids in torch.randperm(B,device=a.device).split(a.minibatch):
                    logits,v=model(b['obs'][:,ids]);d=Categorical(logits=logits);lp=d.log_prob(b['actions'][:,ids]);m=mask[:,ids];logratio=lp-b['logp'][:,ids];ratio=logratio.exp();aa=norm[:,ids]
                    actor=-torch.minimum(ratio*aa,ratio.clamp(.8,1.2)*aa)[m].mean();critic=.5*((v-returns[:,ids])**2)[m].mean();entropy=d.entropy()[m].mean();entropy_coefficient=a.entropy if a.profile=='plain' or total<a.steps/2 else a.entropy*max(.1,1-(total-a.steps/2)/(a.steps/2));loss=actor+.5*critic-entropy_coefficient*entropy
                    assert torch.isfinite(loss),'nonfinite loss';opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
                    losses.append(float(loss.detach()));kls.append(float(((ratio-1)-logratio)[m].mean().detach()))
            total+=int(mask.sum());update+=1
            row={'update':update,'steps':total,'seconds':time.time()-started,'entropy_coefficient':entropy_coefficient,'train_success':float(b['success'].mean()),'train_pickups':float(b['pickups'].mean()),'mean_return':float(b['rewards'].sum(0).mean()),'loss':float(np.mean(losses)),'approx_kl':float(np.mean(kls))}
            if total//a.eval_interval > (total-int(mask.sum()))//a.eval_interval or total>=a.steps:
                val=evaluate(model,cfg,a.validation_episodes,4300000,a.device);row['validation']=val
                if val['success']>best:best=val['success'];save('best.pt')
                save('latest.pt')
            with open(out/'training.jsonl','a') as f:f.write(json.dumps(row)+'\n')
            write(out/'status.json',{'status':'training','steps':total,'update':update,'seconds':time.time()-started});print(json.dumps(row),flush=True)
        save('final.pt')
        for endpoint in (['final'] if a.stage=='final' else []):
            checkpoint=torch.load(out/(endpoint+'.pt'),map_location=a.device,weights_only=False);model.load_state_dict(checkpoint['model']);model.eval()
            metrics=evaluate(model,cfg,a.eval_episodes,3500000000,a.device,out/endpoint);print(endpoint,metrics,flush=True)
            if a.task=='volatile':
                from dataclasses import replace
                for rate in [.001,.02,.2]:
                    test_cfg=replace(cfg,rate_min=rate,rate_max=rate)
                    evaluate(model,test_cfg,a.eval_episodes,3500000000,a.device,out/f'final_rate_{rate:g}')
        write(out/'status.json',{'status':'completed','steps':total,'seconds':time.time()-started})
    except BaseException as e:
        write(out/'status.json',{'status':'failed','steps':total,'error':repr(e)});raise
if __name__=='__main__':main()

"""Original early-terminating Endless T-Maze, same 3 actions as old campaign.
Train missing poster rows or reevaluate existing LSTM/GTrXL checkpoints.
"""
import argparse,json,os,sys,time,random,pickle,contextlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'table1_campaign'
# Override if running locally or in another workspace.
OLD=Path(os.environ.get('TABLE1_ROOT',str(OLD)))
RUNS=Path(os.environ.get('TABLE1_RUNS_ROOT',str(OLD/'runs')))
ENV={'lengths':{'mode':'fixed','min':1,'max':5},'num_corridors':5,'penalty':-.01,'goal_reward':1.}

def get_env(seed):
    sys.path.insert(0,str(OLD/'ppo_lstm'))
    from endless_tmaze_env import EndlessTMazeGym
    return EndlessTMazeGym(env_config=ENV,seed=seed)

@contextlib.contextmanager
def preserve_rng():
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    try:yield
    finally:
        random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2]);torch.cuda.set_rng_state_all(state[3])

def evaluate(policy,episodes,seed_base,transformer=None):
    rows=[];junctions=[]
    with preserve_rng(),torch.no_grad():
        for ep in range(episodes):
            seed=seed_base+ep;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            env=get_env(seed);obs,_=env.reset();state=None;start=True;done=False;steps=0;reward=0.;cursor=0;previous=False
            if transformer:
                m=transformer;memory=torch.zeros(1,m.max_episode_length,m.num_blocks,m.embed_dim,device=m.device)
            while not done:
                base=env._base_env;at_junction=base.x==base.corridor_length;corridor=base.current_corridor
                category='first' if corridor==0 else ('changed' if base.hints[corridor]!=base.hints[corridor-1] else 'repeated')
                if transformer:
                    from utils import batched_index_select
                    visible=bool(np.any(obs[1:]>.5))
                    if m.reset and visible and not previous and cursor>0:memory.zero_();cursor=0
                    previous=visible;indices=m.indices[cursor].unsqueeze(0);mask=m.mask[min(cursor,m.memory_length-1)].unsqueeze(0)
                    pi,_,item=policy(torch.tensor(obs,device=m.device)[None],batched_index_select(memory,1,indices),mask,indices)
                    memory[0,cursor]=item[0];cursor+=1;action=int(pi[0].sample().item())
                elif policy is None:action=int(np.random.randint(3))
                else:action,state=policy.predict(obs,state=state,episode_start=np.array([start]),deterministic=True)
                obs,r,terminated,truncated,info=env.step(action);done=terminated or truncated;start=False;steps+=1;reward+=r
                if at_junction:junctions.append({'episode':ep,'seed':seed,'corridor':corridor+1,'category':category,'correct':int(r>0),'action':int(action)})
            rows.append({'episode':ep,'seed':seed,'success':float(info['success']),'return':reward,'steps':steps});env.close()
    metrics={'episodes':episodes,'success':float(np.mean([r['success'] for r in rows])),'mean_return':float(np.mean([r['return'] for r in rows]))}
    for kind in ['first','changed','repeated']:
        group=[r for r in junctions if r['category']==kind];metrics[kind+'_count']=len(group);metrics[kind+'_correct']=sum(r['correct'] for r in group)
        metrics[kind+'_accuracy']=metrics[kind+'_correct']/len(group) if group else None
    return metrics,rows,junctions

def save_evaluation(out,stage,policy,episodes=100,transformer=None):
    metrics,rows,junctions=evaluate(policy,episodes,500000,transformer)
    (out/(stage+'_metrics.json')).write_text(json.dumps(metrics,indent=2))
    for name,data in [('episodes',rows),('junctions',junctions)]:
        (out/(stage+'_'+name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in data))
    print(stage,metrics,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['gru','ssm','abm','lstm','gtrxl','gtrxl_reset','random'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=2000000);p.add_argument('--episodes',type=int,default=100);p.add_argument('--device',default='cuda');p.add_argument('--reuse',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);started=time.time()
    config=dict(vars(a),env=ENV,source=str(OLD));(out/'config.json').write_text(json.dumps(config,indent=2))
    try:
        if a.model=='random':save_evaluation(out,'reference',None,a.episodes)
        elif a.reuse:
            src=RUNS/f'{a.model}_fixed_l5_n5_seed{a.seed}'
            if a.model=='lstm':
                from sb3_contrib import RecurrentPPO
                for stage in ['best','final']:save_evaluation(out,stage,RecurrentPPO.load(src/'models'/f'{stage}.zip',device=a.device),a.episodes)
            else:
                sys.path.insert(0,str(OLD/'gtrxl'));from model import ActorCriticModel
                torch.set_default_tensor_type(torch.cuda.FloatTensor if a.device=='cuda' else torch.FloatTensor)
                env=get_env(0)
                for stage in ['best','final']:
                    with open(src/'models'/f'{stage}.nn','rb') as f:weights,cfg=pickle.load(f)
                    tr=cfg['transformer'];L=tr['memory_length'];T=env.max_episode_steps
                    policy=ActorCriticModel(cfg,env.observation_space,(env.action_space.n,),T).to(a.device);policy.load_state_dict(weights);policy.eval()
                    indices=torch.arange(L,device=a.device)[None].repeat(T,1) if T<=L else torch.cat([torch.arange(L,device=a.device)[None].repeat(L-1,1),torch.stack([torch.arange(i,i+L,device=a.device) for i in range(T-L+1)])])
                    m=SimpleNamespace(max_episode_length=T,num_blocks=tr['num_blocks'],embed_dim=tr['embed_dim'],memory_length=L,device=a.device,mask=torch.ones(L,L,dtype=torch.bool,device=a.device).tril(-1),indices=indices,reset=a.model=='gtrxl_reset')
                    save_evaluation(out,stage,policy,a.episodes,m)
                env.close()
        else:
            from navigation_policies import NavigationPolicy
            from sb3_contrib import RecurrentPPO
            from stable_baselines3.common.vec_env import DummyVecEnv
            from stable_baselines3.common.callbacks import BaseCallback
            class Callback(BaseCallback):
                def __init__(self):super().__init__();self.best=-1;self.last=0
                def check(self):
                    metrics,_,_=evaluate(self.model,100,400000)
                    if metrics['success']>self.best:self.best=metrics['success'];self.model.save(out/'best')
                    with open(out/'validation.jsonl','a') as f:f.write(json.dumps(dict(steps=self.num_timesteps,**metrics))+'\n')
                def _on_step(self):
                    if self.num_timesteps-self.last>=20480:self.last=self.num_timesteps;self.check()
                    return True
                def _on_rollout_end(self):
                    row={'steps':self.num_timesteps,'seconds':time.time()-started}
                    with open(out/'training.jsonl','a') as f:f.write(json.dumps(row)+'\n')
                def _on_training_end(self):self.check()
            env=DummyVecEnv([lambda i=i:get_env(a.seed*1000+i) for i in range(16)])
            model=RecurrentPPO(NavigationPolicy,env,seed=a.seed,n_steps=128,batch_size=512,n_epochs=10,learning_rate=lambda progress:1e-5+progress*(3e-4-1e-5),gamma=.99,gae_lambda=.98,ent_coef=.1,device=a.device,verbose=0,policy_kwargs={'recurrent_kind':a.model,'lstm_hidden_size':128,'net_arch':{'pi':[128,128],'vf':[128,128]}})
            model.learn(total_timesteps=a.steps,callback=Callback());model.save(out/'final');env.close()
            for stage in ['best','final']:save_evaluation(out,stage,RecurrentPPO.load(out/stage,device=a.device),a.episodes)
        (out/'status.json').write_text(json.dumps({'status':'completed','seconds':time.time()-started}))
    except BaseException as e:
        (out/'status.json').write_text(json.dumps({'status':'failed','error':repr(e),'seconds':time.time()-started}));raise
if __name__=='__main__':main()

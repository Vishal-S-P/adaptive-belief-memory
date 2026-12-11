"""One-seed diagnostic using pinned released PPO-LSTM settings, not poster PPO."""
import argparse,contextlib,hashlib,importlib.util,json,os,random,sys,time,traceback
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pinned_colorcube',ROOT/'source/color-cube-env.py');mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
ENV=dict(num_cubes=1,grid_size=3,num_subepisodes=1,teleport_chance=0.0,distance_penalty=-.02,not_pick_penalty=-.1,max_steps=10)
PPO=dict(n_steps=128,batch_size=256,n_epochs=10,learning_rate=3e-4,ent_coef=.02,gamma=.99,gae_lambda=.95,policy_kwargs=dict(lstm_hidden_size=1024,net_arch=dict(pi=[128,128],vf=[128,128])))
def write(path,data):
 path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
class SeededEnv(mod.ColorCubeEnv):
 def reset(self,*,seed=None,options=None):
  # Upstream reset(seed) does not seed its Python random calls.
  if seed is not None:random.seed(int(seed));np.random.seed(int(seed))
  return super().reset(seed=seed,options=options)
 def step(self,action):
  before=np.array(self._agent_position);a=int(action);obs,r,term,trunc,info=super().step(a)
  info.update(success=bool(self._iteration>=self.num_subepisodes),pickups=self._iteration,
    blocked=bool(a<4 and np.array_equal(before,self._agent_position)),interaction=bool(a==4))
  return obs,r,term,trunc,info

def env(seed,**changes):
 e=SeededEnv(**dict(ENV,**changes));e=gym.wrappers.FlattenObservation(e);box=gym.spaces.Box(-np.inf,np.inf,shape=e.observation_space.shape,dtype=np.float32)
 e=gym.wrappers.TransformObservation(e,lambda x:x.astype(np.float32,copy=False),observation_space=box);e.reset(seed=seed);return e

def worker(seed):
 def make():return Monitor(env(seed))
 return make
@contextlib.contextmanager
def preserve_rng():
 states=random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()
 try:yield
 finally:random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2]);torch.cuda.set_rng_state_all(states[3])

def evaluate(model,episodes,seedbase,horizon,deterministic,path=None):
 rows=[]
 with preserve_rng():
  torch.manual_seed(seedbase);e=env(seedbase,max_steps=horizon)
  for i in range(episodes):
   obs,_=e.reset(seed=seedbase+i);state=None;start=True;ret=0.;blocked=interact=0;trajectory=[]
   for t in range(horizon):
    action,state=model.predict(obs,state=state,episode_start=np.array([start]),deterministic=deterministic);start=False
    obs,r,term,trunc,info=e.step(int(action));ret+=r;blocked+=info['blocked'];interact+=info['interaction']
    if i<4:trajectory.append(dict(t=t,action=int(action),reward=float(r),position=list(e.unwrapped._agent_position),target=int(e.unwrapped._target_color),pickups=int(info['pickups'])))
    if term or trunc:break
   row=dict(seed=seedbase+i,success=info['success'],pickups=info['pickups'],steps=t+1,episode_return=float(ret),blocked_steps=blocked,interactions=interact,last_reward_success=bool(r>0))
   if trajectory:row['trajectory']=trajectory
   rows.append(row)
  e.close()
 metrics=dict(episodes=episodes,horizon=horizon,deterministic=deterministic,success=float(np.mean([r['success'] for r in rows])),mean_return=float(np.mean([r['episode_return'] for r in rows])),mean_pickups=float(np.mean([r['pickups'] for r in rows])),mean_steps=float(np.mean([r['steps'] for r in rows])),blocked_fraction=sum(r['blocked_steps'] for r in rows)/sum(r['steps'] for r in rows),original_metric_false_positives=sum(r['last_reward_success'] and not r['success'] for r in rows))
 if path:write(path.with_suffix('.json'),metrics);path.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
 return metrics

def sanity():
 for grid in [3,5]:
  e=SeededEnv(num_cubes=1,grid_size=grid,num_subepisodes=1,teleport_chance=0,max_steps=10)
  e.reset(seed=12);e._agent_position=list(e._cubes[0][1]);_,r,term,trunc,info=e.step(4)
  assert term and not trunc and r==1 and info['success']
 # Same seed -> same trajectories under the new wrapper, including Python RNG.
 traces=[]
 for _ in range(2):
  e=env(12);trace=[]
  for t in range(100):
   obs,r,term,trunc,info=e.step(t%5);trace.append((obs.tolist(),r,term,trunc))
   if term or trunc:break
  traces.append(trace)
 assert traces[0]==traces[1]
 e=env(12);assert e.observation_space.shape==(6,)
 # A controller with only the observation-derived map verifies pickup/teleport logic.
 solved=0
 for seed in range(1000,1032):
  e=SeededEnv(**ENV);o,_=e.reset(seed=seed);memory={}
  for t in range(10):
   for x,y,c in o['full_state_update']:
    if c>=0:memory[int(c)]=(int(x),int(y))
   x,y=o['agent_pos'];tx,ty=memory[int(o['target_color'])]
   a=4 if (x,y)==(tx,ty) else 3 if x<tx else 2 if x>tx else 0 if y<ty else 1
   o,r,term,trunc,info=e.step(a)
   if term or trunc:break
  solved+=info['success']
 assert solved==32
 return dict(single_cube='passed',seeding='passed',observation_dim=6,observation_only_controller=f'{solved}/32')

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=500000);p.add_argument('--seed',type=int,default=12);p.add_argument('--check-only',action='store_true');a=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
 checks=sanity();print('SANITY',checks,flush=True)
 if a.check_only:return
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False);started=time.time()
 config=dict(upstream_commit='f62051333e3c4e4dc2512fc091ede00ee8945a75',seed=a.seed,requested_steps=a.steps,environment=ENV,ppo=PPO,n_envs=8,source_hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [ROOT/'run_one_seed.py',*sorted((ROOT/'source').glob('*.py'))]},sanity=checks,torch=torch.__version__,primary_endpoint='final deterministic 10-step limit',secondary_endpoints=['final stochastic 10-step limit'],modifications=['Explicit Python/NumPy/torch seeding','success based on pickup count','instrumentation/checkpoints; no extra reward shaping'])
 write(out/'config.json',config)
 class Callback(BaseCallback):
  def __init__(self):super().__init__();self.last=0;self.best=-1
  def _on_step(self):return True
  def _on_rollout_end(self):
   elapsed=time.time()-started;write(out/'status.json',dict(status='training',steps=self.num_timesteps,elapsed_seconds=elapsed,steps_per_second=self.num_timesteps/max(elapsed,1)))
   if self.num_timesteps-self.last>=50176:
    self.last=self.num_timesteps;val=evaluate(self.model,100,4200000,10,True)
    with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(steps=self.num_timesteps,**val))+'\n')
    self.model.save(out/'latest')
    if val['success']>self.best:self.best=val['success'];self.model.save(out/'best')
    print('VALIDATION',self.num_timesteps,val,flush=True)
 vec=None
 try:
  vec=SubprocVecEnv([worker(a.seed+i) for i in range(8)],start_method='spawn')
  model=RecurrentPPO('MlpLstmPolicy',vec,seed=a.seed,device='cuda',verbose=1,**PPO)
  from stable_baselines3.common.logger import configure
  model.set_logger(configure(str(out),['stdout','csv']))
  model.learn(total_timesteps=a.steps,callback=Callback());model.save(out/'final')
  write(out/'status.json',dict(status='evaluating',steps=model.num_timesteps,elapsed_seconds=time.time()-started))
  for name,horizon,det in [('final_10_deterministic',10,True),('final_10_stochastic',10,False)]:
   metrics=evaluate(model,100,8000000,horizon,det,out/name);print('FINAL',name,metrics,flush=True)
  write(out/'status.json',dict(status='completed',steps=model.num_timesteps,elapsed_seconds=time.time()-started))
 except BaseException as ex:
  write(out/'status.json',dict(status='failed',error=repr(ex),traceback=traceback.format_exc()));raise
 finally:
  if vec is not None:vec.close()
if __name__=='__main__':main()

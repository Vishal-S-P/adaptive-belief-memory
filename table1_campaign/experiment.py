"""Campaign entrypoint; baseline algorithms live in their handoff-derived folders."""
import os, sys, json, time, random, contextlib, argparse, pickle, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def append(path, row):
    with open(path, 'a') as f:
        f.write(json.dumps(row, allow_nan=False, default=lambda x: x.item())+'\n')

def write(path, row):
    tmp=Path(str(path)+'.tmp'); tmp.write_text(json.dumps(row, indent=2)); tmp.replace(path)

@contextlib.contextmanager
def preserve_rng():
    import numpy as np, torch
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    try: yield
    finally:
        random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])

def evaluate(model, spec, stage, step, trainer=None):
    import numpy as np, torch
    if trainer is None:
        from endless_tmaze_env import EndlessTMazeGym
    else:
        from environments.endless_tmaze_env import EndlessTMazeGym
        from utils import batched_index_select
    rows=[]; started=time.monotonic(); was_training=model.training if trainer else model.policy.training
    if trainer: model.eval()
    else: model.policy.set_training_mode(False)
    # Selection and final testing use disjoint environment/action seed ranges.
    seed_base=400000 if stage=='selection' else 500000
    with preserve_rng():
        for ep in range(spec.get('eval_episodes',100)):
            seed=seed_base+ep
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            env=EndlessTMazeGym(env_config=spec['env'],seed=seed)
            obs,_=env.reset(); done=False; total=0.; steps=0; resets=0; state=None
            cue_previous=False; cursor=0
            if trainer:
                memory=torch.zeros((1,trainer.max_episode_length,trainer.num_blocks,trainer.embed_dim),device=trainer.device)
            while not done:
                if trainer:
                    visible=bool(np.any(obs[1:3]>.5))
                    if spec['cue_reset'] and visible and not cue_previous and cursor>0:
                        memory.zero_(); cursor=0; resets+=1
                    cue_previous=visible
                    with torch.no_grad():
                        # Identical window, mask, and positional indices to rollout collection.
                        indices=trainer.memory_indices[cursor].unsqueeze(0)
                        mask=trainer.memory_mask[min(cursor,trainer.memory_length-1)].unsqueeze(0)
                        pi,_,item=model(torch.as_tensor(obs,device=trainer.device).unsqueeze(0),batched_index_select(memory,1,indices),mask,indices)
                        memory[0,cursor]=item[0]; cursor+=1
                        action=int(pi[0].sample().item())
                else:
                    action,state=model.predict(obs,state=state,episode_start=np.array([steps==0]),deterministic=True)
                obs,r,terminated,truncated,info=env.step(action)
                total+=float(r); steps+=1; done=terminated or truncated
                if steps>env.max_episode_steps: raise RuntimeError('Environment failed to terminate')
            row={'stage':stage,'step':step,'episode':ep,'eval_seed':seed,'success':float(info.get('success',0)),
                 'reward':total,'length':steps,'corridors_completed':int(env._base_env.current_corridor),'cue_resets':resets}
            append('evaluation_episodes.jsonl',row); rows.append(row); env.close()
    if trainer: model.train(was_training)
    else: model.policy.set_training_mode(was_training)
    metrics={'stage':stage,'step':step,'episodes':len(rows),'success_mean':float(np.mean([r['success'] for r in rows])),
             'reward_mean':float(np.mean([r['reward'] for r in rows])), 'length_mean':float(np.mean([r['length'] for r in rows])),
             'corridors_mean':float(np.mean([r['corridors_completed'] for r in rows])), 'elapsed_seconds':time.monotonic()-started}
    append('evaluations.jsonl',metrics); print('EVALUATION '+json.dumps(metrics),flush=True)
    return metrics

def run_gtrxl(spec,config):
    import torch
    from trainer import PPOTrainer
    class LoggedTrainer(PPOTrainer):
        def run_validation(self, model_path=None, model=None, update_step=0):
            step=update_step*self.num_workers*self.worker_steps
            result=evaluate(self.model,spec,'selection',step,self)
            for key in ['success_mean','reward_mean','length_mean','corridors_mean']:
                self.writer.add_scalar('validation/'+key,result[key],step)
            if result['success_mean']>self.best_val_metric:
                self.best_val_metric=result['success_mean']; self._save_best_model(update_step,self.best_val_metric)
            return result
        def _save_best_model(self,update_step,metric_value):
            Path('models').mkdir(exist_ok=True)
            with open('models/best.nn','wb') as f: pickle.dump((self.model.state_dict(),self.config),f)
            write('models/best_metadata.json',{'update':update_step,'step':update_step*self.num_workers*self.worker_steps,'success_mean':metric_value})
        def _log_stats(self,update,training_stats,episode_result,grad_info):
            super()._log_stats(update,training_stats,episode_result,grad_info)
            append('training.jsonl',{'update':update+1,'step':(update+1)*self.num_workers*self.worker_steps,
                                    'elapsed_seconds':time.monotonic()-self.start_time,'episode':episode_result,
                                    'losses':[float(x) for x in training_stats], 'cue_resets':self.cue_reset_count})
        def _save_model(self):
            Path('models').mkdir(exist_ok=True)
            with open('models/final.nn','wb') as f: pickle.dump((self.model.state_dict(),self.config),f)
            torch.save(self.optimizer.state_dict(),'models/final_optimizer.pt')
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
    config['train_env']['seed']=spec['seed'];config['cue_reset']=spec['cue_reset']
    trainer=LoggedTrainer(config,spec['id'],torch.device('cuda'));trainer.start_time=time.monotonic()
    try:
        trainer.run_training()
        step=config['defaults']['updates']*config['defaults']['n_workers']*config['defaults']['worker_steps']
        trainer.run_validation(model=trainer.model,update_step=config['defaults']['updates'])
        final=evaluate(trainer.model,spec,'final_test',step,trainer)
        with open('models/best.nn','rb') as f: state,_=pickle.load(f)
        trainer.model.load_state_dict(state)
        best=evaluate(trainer.model,spec,'best_test',step,trainer)
        return {'final_test':final,'best_test':best,'actual_steps':step}
    finally: trainer.close()

def run_lstm(spec,config):
    import numpy as np
    import ppo_lstm_endless as training
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    # Use the existing config parser and architecture, but campaign-specific
    # evaluation uses the actual regime and episode success, not last reward.
    training._apply_yaml_overrides(config,argparse.Namespace(run_id=None))
    class Callback(BaseCallback):
        def __init__(self):
            super().__init__();self.best=-1.;self.last=0;self.started=time.monotonic()
        def _on_training_start(self):
            self.model.set_logger(configure('summaries',['csv','tensorboard']))
        def _on_step(self):
            interval=10*training.N_ENVS*training.N_STEPS
            if self.num_timesteps-self.last>=interval:
                self.last=self.num_timesteps;self.check()
            return True
        def check(self):
            result=evaluate(self.model,spec,'selection',self.num_timesteps)
            for k in ['success_mean','reward_mean','length_mean','corridors_mean']:
                self.logger.record('validation/'+k,result[k])
            if result['success_mean']>self.best:
                self.best=result['success_mean'];self.model.save('models/best')
                write('models/best_metadata.json',{'step':self.num_timesteps,'success_mean':self.best})
        def _on_rollout_end(self):
            infos=self.locals.get('infos',[])
            append('training.jsonl',{'step':self.num_timesteps,'elapsed_seconds':time.monotonic()-self.started})
        def _on_training_end(self): self.check()
    Path('models').mkdir(exist_ok=True); cb=Callback()
    model=training.train_model(spec['id'],cb); model.save('models/final')
    final=evaluate(model,spec,'final_test',model.num_timesteps)
    from sb3_contrib import RecurrentPPO
    best_model=RecurrentPPO.load('models/best.zip',device='cuda')
    best=evaluate(best_model,spec,'best_test',model.num_timesteps)
    return {'final_test':final,'best_test':best,'actual_steps':model.num_timesteps}

def main():
    args=argparse.ArgumentParser();args.add_argument('--spec',required=True);a=args.parse_args()
    spec=json.loads(Path(a.spec).resolve().read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True);os.chdir(out)
    sys.path.insert(0,str(ROOT/('ppo_lstm' if spec['model']=='lstm' else 'gtrxl')))
    import torch,numpy as np
    from ruamel.yaml import YAML
    assert torch.cuda.is_available(),'GPU unavailable'
    random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed']);torch.cuda.manual_seed_all(spec['seed'])
    config=spec['config']; YAML().dump(config,open('config.yaml','w'));write('spec.json',spec)
    started=time.time();metadata={'id':spec['id'],'status':'running','start_time':started,'gpu':torch.cuda.get_device_name(),
                                 'visible_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'torch':torch.__version__,'pid':os.getpid()}
    write('status.json',metadata)
    try:
        result=run_lstm(spec,config) if spec['model']=='lstm' else run_gtrxl(spec,config)
        write('result.json',dict(result,id=spec['id'],seed=spec['seed'],model=spec['model'],env=spec['env'],cue_reset=spec['cue_reset']))
        metadata.update(status='completed',elapsed_seconds=time.time()-started,peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as e:
        metadata.update(status='failed',elapsed_seconds=time.time()-started,error=repr(e));raise
    finally: write('status.json',metadata)
if __name__=='__main__': main()

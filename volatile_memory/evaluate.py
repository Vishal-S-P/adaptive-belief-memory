import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from envs import Task,MazeBatch
from models import Agent
from oracles import exact,mixture

def summarize(batch,prob):
    chosen=(prob>=.5).astype(int);correct=chosen==batch.side;decision=batch.decisions
    successes=correct[decision].all(0);returns=(2*correct[decision].astype(float)-1).sum(0)
    oracle=exact(batch.task,batch)
    oraclecorrect=(oracle>=.5)==batch.side
    oracle_returns=(2*oraclecorrect[decision].astype(float)-1).sum(0)
    # Policy readout at non-junction times is diagnostic, not a separate RL action.
    delays=[];censored=0;switch_count=0
    for b in range(batch.n):
        times=np.flatnonzero(batch.switch[:,b])
        for i,t in enumerate(times):
            stop=times[i+1] if i+1<len(times) else len(correct)
            found=None
            for s in range(t,max(t,stop-2)):
                if correct[s:s+3,b].all():found=s-t;break
            switch_count+=1
            if found is None:censored+=1
            else:delays.append(int(found))
    stable=~batch.switch[1:]
    reversal=chosen[1:]!=chosen[:-1]
    # Count specifically correct->incorrect flips without a world switch.
    false=reversal & stable & correct[:-1] & ~correct[1:]
    row={'episodes':batch.n,'mean_return':float(returns.mean()),'success':float(successes.mean()),
         'oracle_return':float(oracle_returns.mean()),'oracle_return_gap':float((oracle_returns-returns).mean()),
         'tracking_error':float((~correct).mean()),'switches':switch_count,
         'adapted_switches':len(delays),'censored_switches':censored,
         'adaptation_delay_conditional_mean':float(np.mean(delays)) if delays else None,
         'false_reversal_count':int(false.sum()),'stable_step_count':int(stable.sum()),
         'false_reversals_per_1000_stable_steps':float(1000*false.sum()/max(1,stable.sum()))}
    for group in ['changed','repeated']:
        counts=hits=0
        if batch.task.name=='endless':
            points=np.flatnonzero(decision)
            for prev,t in zip(points[:-1],points[1:]):
                mask=batch.side[t]!=batch.side[prev]
                if group=='repeated':mask=~mask
                counts+=int(mask.sum());hits+=int(correct[t,mask].sum())
        row[group+'_junctions']=counts;row[group+'_correct']=hits
        row[group+'_accuracy']=hits/counts if counts else None
    return row,{'prob_right':prob,'side':batch.side,'sign':batch.sign,'epsilon':batch.epsilon,
                'switch':batch.switch,'decision':decision,'oracle_prob_right':oracle,'returns':returns,
                'oracle_returns':oracle_returns,'successes':successes}

def evaluate_one(model,task,episodes,seed,device):
    batch=MazeBatch(task,episodes,seed);was=model.training;model.eval();parts=[]
    with torch.no_grad():
        for start in range(0,episodes,128):
            logits,_=model(torch.tensor(batch.obs[:,start:start+128],device=device))
            parts.append(logits.softmax(-1)[:,:,1].cpu().numpy())
    model.train(was)
    return summarize(batch,np.concatenate(parts,1))

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--episodes',type=int,default=1000)
    p.add_argument('--out',required=True);p.add_argument('--device',default='cuda');a=p.parse_args();torch.set_num_threads(1)
    ckpt=torch.load(a.checkpoint,map_location=a.device,weights_only=False);cfg=ckpt['config']
    model=Agent(cfg['model'],nu=cfg['nu']).to(a.device);model.load_state_dict(ckpt['model'])
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);base=Task(**cfg['task_config'])
    cases={'matched':base}
    if base.name=='volatile':
        cases.update({f'eps_{e:g}':replace(base,epsilon=e) for e in [.001,.002,.005,.01,.02,.05,.1,.2]})
        # Long episodes enable repeated within-episode shifts; horizon differs explicitly.
        cases['matched_h256']=replace(base,horizon=256)
        cases['drift_h256']=replace(base,horizon=256,drift=True,drift_period=64)
    rows=[]
    for name,task in cases.items():
        metrics,arrays=evaluate_one(model,task,a.episodes,500000,torch.device(a.device))
        np.savez_compressed(out/(name+'.npz'),**arrays)
        row=dict(setting=name,model=cfg['model'],training_seed=cfg['seed'],checkpoint=a.checkpoint,steps=ckpt['steps'],**metrics)
        rows.append(row);print(json.dumps(row),flush=True)
        (out/'metrics.json').write_text(json.dumps(rows,indent=2))
    (out/'complete.json').write_text(json.dumps({'settings':len(rows),'episodes':a.episodes}))
if __name__=='__main__':main()

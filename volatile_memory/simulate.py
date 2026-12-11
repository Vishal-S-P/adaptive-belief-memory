"""Experiment A, paired exogenous streams, fixed decay versus exact mixtures."""
import argparse,json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from envs import Task,MazeBatch
from oracles import exact,mixture

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=1000);p.add_argument('--horizon',type=int,default=1500);p.add_argument('--burn-in',type=int,default=256);p.add_argument('--seed',type=int,default=700000);a=p.parse_args()
    assert 0<=a.burn_in<a.horizon
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'config.json').write_text(json.dumps(vars(a),indent=2))
    rows=[];deltas=np.geomspace(.004,1,41);rates=np.geomspace(.002,.2,8)
    for i,e in enumerate([.002,.02,.1]):
        task=Task(horizon=a.horizon,q=.7,glimpse=1,epsilon=e);b=MazeBatch(task,a.episodes,a.seed+i)
        oracle=exact(task,b);adaptive,_=mixture(b.sign,.7,rates)
        logits=np.zeros((len(deltas),a.episodes));mistakes=np.zeros_like(logits)
        for t,sign in enumerate(b.sign):
            logits=(1-deltas[:,None])*logits+np.log(.7/.3)*sign
            if t>=a.burn_in:mistakes+=((logits>=0)!=b.side[t])
        err=mistakes/(a.horizon-a.burn_in)
        oracle_err=((oracle[a.burn_in:]>=.5)!=b.side[a.burn_in:]).mean(0)
        adapt_err=((adaptive[a.burn_in:]>=.5)!=b.side[a.burn_in:]).mean(0)
        np.savez_compressed(out/f'eps_{e:g}.npz',deltas=deltas,per_episode_decay_error=err,oracle_error=oracle_err,adaptive_error=adapt_err)
        rows.append({'epsilon':e,'oracle_error':float(oracle_err.mean()),'adaptive_error':float(adapt_err.mean()),'best_delta':float(deltas[err.mean(1).argmin()]),'best_decay_error':float(err.mean(1).min())})
    # Hidden-rate sweep: global fixed settings chosen on independent selection paths.
    grid=np.geomspace(.002,.2,12)
    def sweep(seed):
        curves=[]
        for i,e in enumerate(grid):
            b=MazeBatch(Task(horizon=a.horizon,q=.7,glimpse=1,epsilon=float(e)),a.episodes,seed+i)
            oracle=exact(b.task,b);ad,_=mixture(b.sign,.7,rates)
            x=np.zeros((len(deltas),a.episodes));counts=np.zeros_like(x)
            for t,y in enumerate(b.sign):
                x=(1-deltas[:,None])*x+np.log(.7/.3)*y
                if t>=a.burn_in:counts+=((x>=0)!=b.side[t])
            fixedguess=np.array([((mixture(b.sign,.7,[r])[0][a.burn_in:]>=.5)!=b.side[a.burn_in:]).mean() for r in rates])
            curves.append((counts.mean(1)/(a.horizon-a.burn_in),fixedguess,((oracle[a.burn_in:]>=.5)!=b.side[a.burn_in:]).mean(),((ad[a.burn_in:]>=.5)!=b.side[a.burn_in:]).mean()))
        return curves
    selection=sweep(a.seed+1000);di=np.mean([x[0] for x in selection],0).argmin();ri=np.mean([x[1] for x in selection],0).argmin()
    test=sweep(a.seed+2000)
    hidden=[{'epsilon':float(e),'decay_error':float(x[0][di]),'fixed_guess_error':float(x[1][ri]),'oracle_error':float(x[2]),'adaptive_error':float(x[3])} for e,x in zip(grid,test)]
    (out/'summary.json').write_text(json.dumps({'stationary':rows,'hidden_rate':hidden,'selected_delta':float(deltas[di]),'selected_guess':float(rates[ri]),'selection':'equal-weight logarithmic rate grid on independent paths'},indent=2))
if __name__=='__main__':main()

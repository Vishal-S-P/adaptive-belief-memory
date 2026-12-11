"""Untrained Bayesian reference, same held-out paths as RL agents."""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from envs import Task,MazeBatch
from oracles import mixture
from evaluate import summarize

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=1000);a=p.parse_args()
    root=Path(a.out);root.mkdir(parents=True,exist_ok=False);base=Task();cases={'matched':base}
    cases.update({f'eps_{e:g}':replace(base,epsilon=e) for e in [.001,.002,.005,.01,.02,.05,.1,.2]})
    cases['matched_h256']=replace(base,horizon=256);cases['drift_h256']=replace(base,horizon=256,drift=True,drift_period=64)
    rows=[]
    for name,task in cases.items():
        b=MazeBatch(task,a.episodes,500000)
        for nu in [0,.001]:
            prob,weights=mixture(b.sign,task.q,np.geomspace(.001,.2,6),nu)
            metrics,arrays=summarize(b,prob)
            arrays['rate_weights']=weights;np.savez_compressed(root/f'{name}_nu{nu:g}.npz',**arrays)
            rows.append(dict(setting=name,nu=nu,**metrics))
    (root/'metrics.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()

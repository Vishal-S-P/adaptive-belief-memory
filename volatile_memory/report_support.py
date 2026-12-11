import argparse,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report import COLORS

def save(fig,out,name):
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(out/(name+'.'+ext),dpi=300)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--simulation');p.add_argument('--supervised');a=p.parse_args()
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    if a.simulation:
        root=Path(a.simulation);out=root/'reports';out.mkdir(exist_ok=True);summary=json.loads((root/'summary.json').read_text())
        fig,axes=plt.subplots(1,3,figsize=(10,3.2))
        for ax,row in zip(axes,summary['stationary']):
            d=np.load(root/f'eps_{row["epsilon"]:g}.npz');ax.plot(d['deltas'],d['per_episode_decay_error'].mean(1),color='#333333',label='Fixed decay')
            ax.axhline(row['oracle_error'],color='#0072B2',ls='--',label='Known-rate oracle');ax.axhline(row['adaptive_error'],color='#009E73',label='Unknown-rate mixture')
            ax.set_xscale('log');ax.set_title(f'Switch rate {row["epsilon"]:g}');ax.set_xlabel('Decay rate');ax.set_ylabel('Tracking error');ax.grid(alpha=.2)
        axes[-1].legend(fontsize=7);save(fig,out,'fixed_decay')
        fig,ax=plt.subplots(figsize=(6,3.5));rows=summary['hidden_rate'];x=[r['epsilon'] for r in rows]
        for key,label,color in [('decay_error','Selected fixed decay','#333333'),('fixed_guess_error','Selected fixed rate','#D55E00'),('adaptive_error','Unknown-rate mixture','#009E73')]:
            ax.plot(x,[100*(r[key]-r['oracle_error'])/r['oracle_error'] if r['oracle_error'] else np.nan for r in rows],'o-',label=label,color=color)
        ax.set_xscale('log');ax.set_xlabel('True switch probability');ax.set_ylabel('Excess error relative to oracle (%)');ax.legend();ax.grid(alpha=.2);save(fig,out,'hidden_rate')
    if a.supervised:
        root=Path(a.supervised);out=root/'reports';out.mkdir(exist_ok=True);rows=[]
        for f in root.glob('*/metrics.json'):rows.extend(json.loads(f.read_text()))
        if not rows:return
        with open(out/'per_seed.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        summary=[];fig,ax=plt.subplots(figsize=(8,4));models=sorted(set(r['model'] for r in rows));settings=['matched','calmer','volatile','drift'];width=.8/len(models)
        for i,m in enumerate(models):
            means=[];sems=[]
            for setting in settings:
                vals=[r['excess_nats'] for r in rows if r['model']==m and r['setting']==setting];n=len(vals)
                mean=float(np.mean(vals));sem=float(np.std(vals,ddof=1)/np.sqrt(n)) if n>1 else None
                summary.append({'model':m,'setting':setting,'seeds':n,'mean_excess_nats':mean,'sem':sem});means.append(mean);sems.append(sem if sem is not None else 0)
            ax.bar(np.arange(4)-.4+(i+.5)*width,means,width,yerr=sems,label=m,color=COLORS[m],capsize=2)
        ax.set_xticks(range(4),settings);ax.set_ylabel('Excess state-prediction loss (nats)');ax.legend(fontsize=8,ncol=3);ax.grid(axis='y',alpha=.2);save(fig,out,'supervised_tracking')
        with open(out/'summary.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
if __name__=='__main__':main()

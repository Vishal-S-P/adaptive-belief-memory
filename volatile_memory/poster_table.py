import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);a=p.parse_args();root=Path(a.suite);out=root/'reports';out.mkdir(exist_ok=True)
    rows=[]
    for f in sorted(root.glob('nav_*/*_metrics.json')):
        cfg=json.loads((f.parent/'config.json').read_text());rows.append(dict(model=cfg['model'],seed=cfg['seed'],endpoint=f.stem.replace('_metrics',''),**json.loads(f.read_text())))
    if not rows:return
    with open(out/'poster_table_per_seed.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary=[]
    for model,endpoint in sorted(set((r['model'],r['endpoint']) for r in rows)):
        group=[r for r in rows if r['model']==model and r['endpoint']==endpoint];n=len(group)
        row={'model':model,'endpoint':endpoint,'training_seeds':n if model!='random' else 0,'evaluation_replicates':n}
        for metric in ['success','changed_accuracy','repeated_accuracy']:
            vals=[r[metric] for r in group if r[metric] is not None]
            row[metric+'_mean']=float(np.mean(vals)) if vals else None
            row[metric+'_sem']=float(np.std(vals,ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else None
        row['changed_count']=sum(r['changed_count'] for r in group);row['repeated_count']=sum(r['repeated_count'] for r in group)
        summary.append(row)
    with open(out/'poster_table.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    for endpoint in ['best','final']:
        selected=[r for r in summary if r['endpoint'] in [endpoint,'reference']]
        if not selected:continue
        fig,ax=plt.subplots(figsize=(7.2,3.6));x=np.arange(len(selected))
        for j,(metric,label,color) in enumerate([('changed_accuracy','Changed cue','#0072B2'),('repeated_accuracy','Repeated cue','#E69F00')]):
            vals=[r[metric+'_mean'] if r[metric+'_mean'] is not None else np.nan for r in selected];errs=[r[metric+'_sem'] or 0 for r in selected]
            ax.bar(x+(j-.5)*.35,vals,.35,yerr=errs,color=color,label=label,capsize=3)
        ax.set_xticks(x,[r['model'] for r in selected],rotation=20);ax.set_ylim(0,1.08);ax.set_ylabel('Accuracy at reached junctions');ax.legend();fig.tight_layout()
        for ext in ['png','pdf','svg']:fig.savefig(out/f'poster_junctions_{endpoint}.{ext}',dpi=300)
        plt.close(fig)
    (out/'NOTES.txt').write_text('Original 3-action, early-terminating Endless T-Maze: fixed length5,5corridors,100episodes/seed. Changed/repeated accuracy is conditional on reaching that junction; denominators saved. Mean/SEM across five training seeds for trained agents. LSTM/GTrXL reuse corrected prior-campaign models; GRU,diagonal SSM,and ABM use new SB3 adapters. Random is one reference evaluation, not a training seed. Best/final separate. SSM is a diagonal linear state-space recurrence, NOT FFM or Mamba.\n')
if __name__=='__main__':main()

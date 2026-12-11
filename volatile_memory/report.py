import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COLORS={'abm':'#009E73','abm_single':'#CC79A7','abm_static':'#56B4E9','lstm':'#0072B2','gru':'#E69F00','decay':'#D55E00','gtrxl':'#332288'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);a=p.parse_args();root=Path(a.suite);out=root/'reports';out.mkdir(exist_ok=True)
    rows=[]
    for f in sorted(root.glob('*/test_*/metrics.json')):
        if not (f.parent/'complete.json').exists():continue
        for r in json.loads(f.read_text()):r['endpoint']=f.parent.name;rows.append(r)
    if not rows:print('No complete evaluations yet');return
    with open(out/'per_seed.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    agg=[]
    for endpoint,model,setting in sorted(set((r['endpoint'],r['model'],r['setting']) for r in rows)):
        group=[r for r in rows if (r['endpoint'],r['model'],r['setting'])==(endpoint,model,setting)]
        for metric in ['mean_return','success','oracle_return_gap','tracking_error','false_reversals_per_1000_stable_steps','adaptation_delay_conditional_mean']:
            vals=[r[metric] for r in group if r[metric] is not None];n=len(vals)
            agg.append({'endpoint':endpoint,'model':model,'setting':setting,'metric':metric,'seeds':n,'mean':float(np.mean(vals)) if n else None,'sem':float(np.std(vals,ddof=1)/np.sqrt(n)) if n>1 else None})
    with open(out/'summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(agg[0]));w.writeheader();w.writerows(agg)
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    for endpoint in ['test_best','test_final']:
        for metric in ['mean_return','oracle_return_gap']:
            fig,ax=plt.subplots(figsize=(7.2,4.2));ax.axvspan(.005,.05,color='grey',alpha=.12,label='Training range')
            for model in sorted(set(r['model'] for r in rows)):
                points=sorted([r for r in agg if r['endpoint']==endpoint and r['metric']==metric and r['model']==model and r['setting'].startswith('eps_')],key=lambda r:float(r['setting'][4:]))
                if not points:continue
                x=np.array([float(r['setting'][4:]) for r in points]);y=np.array([r['mean'] for r in points]);err=np.array([r['sem'] if r['sem'] is not None else np.nan for r in points])
                ax.plot(x,y,'o-',color=COLORS[model],label=f'{model} (n={min(r["seeds"] for r in points)})');ax.fill_between(x,y-err,y+err,color=COLORS[model],alpha=.15)
            reference=root/'references/metrics.json'
            if reference.exists():
                refs=sorted([r for r in json.loads(reference.read_text()) if r['nu']==.001 and r['setting'].startswith('eps_')],key=lambda r:float(r['setting'][4:]))
                rx=[float(r['setting'][4:]) for r in refs]
                if metric=='mean_return':
                    ax.plot(rx,[r['oracle_return'] for r in refs],'k--',label='Known-rate oracle')
                else:ax.axhline(0,color='black',ls='--',linewidth=1)
                ax.plot(rx,[r[metric] for r in refs],':',color='#777777',label='Exact-likelihood rate mixture')
            ax.set_xscale('log');ax.set_xlabel('True switch probability per step');ax.set_ylabel('Mean episode return' if metric=='mean_return' else 'Oracle return minus agent return');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
            for ext in ['png','pdf','svg']:fig.savefig(out/f'{endpoint}_{metric}.{ext}',dpi=300)
            plt.close(fig)
    (out/'NOTES.txt').write_text('Mean +/- sample SEM across training seeds, not pooled episodes. Missing/failed runs excluded, never zero-filled. Best and final checkpoints reported separately. Adaptation delay is conditional on adaptation and must be accompanied by censoring counts in per_seed.csv.\n')
if __name__=='__main__':main()

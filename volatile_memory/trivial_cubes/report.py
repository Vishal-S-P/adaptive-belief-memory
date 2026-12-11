import csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results';REP=OUT/'reports';REP.mkdir(exist_ok=True)
NAMES={'lstm':'LSTM','gru':'GRU','ssm':'Diagonal SSM','gtrxl':'GTrXL','abm_learned':'ABM: scratch','abm_informed':'ABM: informed','abm_single':'ABM: single rate'}
COLORS=['#0072B2','#56B4E9','#999999','#CC79A7','#E69F00','#009E73','#D55E00']
def savecsv(p,rows):
 if not rows:return
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
rows=[];curves=[]
for d in sorted(OUT.iterdir()):
 if not d.is_dir() or not (d/'config.json').exists():continue
 cfg=json.loads((d/'config.json').read_text())
 for f in sorted(d.glob('final*_metrics.json')):
  metric=json.loads(f.read_text());rows.append(dict(run=d.name,model=cfg['model'],task=cfg['task'],profile=cfg['profile'],seed=cfg['seed'],stage=cfg['stage'],endpoint=f.stem.replace('_metrics',''),parameters=cfg['parameters'],**metric))
 if (d/'training.jsonl').exists():
  for line in (d/'training.jsonl').read_text().splitlines():
   r=json.loads(line)
   if 'validation'in r:curves.append(dict(run=d.name,stage=cfg['stage'],model=cfg['model'],task=cfg['task'],seed=cfg['seed'],steps=r['steps'],success=r['validation']['success'],mean_return=r['validation']['mean_return']))
savecsv(REP/'per_seed.csv',rows);savecsv(REP/'validation_curves.csv',curves)
summary=[]
for key in sorted(set((r['model'],r['task'],r['endpoint']) for r in rows)):
 g=[r for r in rows if (r['model'],r['task'],r['endpoint'])==key and r['stage']=='final']
 if not g:continue
 r=dict(model=key[0],task=key[1],endpoint=key[2],seeds=len(g))
 for metric in ['success','mean_return','mean_pickups','mean_steps','mean_event_rate','episodes_with_predecision_moves']:
  a=np.array([q[metric] for q in g]);r[metric+'_mean']=a.mean();r[metric+'_sem']=a.std(ddof=1)/np.sqrt(len(a)) if len(a)>1 else float('nan')
 summary.append(r)
savecsv(REP/'summary.csv',summary)
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
for metric,label,scale in [('success','Episode success (%)',100),('mean_return','Mean original-reward return',1)]:
 fig,ax=plt.subplots(figsize=(11,4.8));x=np.arange(len(NAMES))
 for i,task in enumerate(['standard','volatile']):
  selected=[next((r for r in summary if r['model']==m and r['task']==task and r['endpoint']=='final'),None) for m in NAMES]
  y=[r[metric+'_mean']*scale if r else np.nan for r in selected];e=[r[metric+'_sem']*scale if r else np.nan for r in selected]
  ax.bar(x+(i-.5)*.36,y,.36,yerr=e,label=task.capitalize(),color=['#0072B2','#E69F00'][i],capsize=3)
 ax.set_xticks(x,list(NAMES.values()),rotation=15,ha='right');ax.set_ylabel(label);ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(REP/f'{metric}_final.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for ax,task in zip(axes,['standard','volatile']):
 for m,color in zip(NAMES,COLORS):
  for seed in range(5):
   a=[r for r in curves if r['stage']=='final' and r['task']==task and r['model']==m and r['seed']==seed]
   if a:ax.plot([r['steps']/1e6 for r in a],[100*r['success'] for r in a],color=color,alpha=.65,label=NAMES[m] if seed==0 else None)
 ax.set_title(task.capitalize());ax.set_xlabel('Training steps (millions)');ax.set_ylabel('Validation success (%)');ax.grid(alpha=.2)
axes[1].legend(fontsize=8,frameon=False);fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(REP/f'learning_curves.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
latex=['% Requires booktabs; values are mean and SEM across five seeds, in percent',r'\begingroup',r'\small',r'\setlength{\tabcolsep}{3pt}','\\begin{tabular}{lrr}','\\toprule','Model & Standard (\\%) & Volatile (\\%) \\\\','\\midrule']
for m in NAMES:
 cells=[NAMES[m]]
 for task in ['standard','volatile']:
  r=next((r for r in summary if r['model']==m and r['task']==task and r['endpoint']=='final'),None)
  cells.append(f"${100*r['success_mean']:.1f} \\pm {100*r['success_sem']:.1f}$" if r else '--')
 latex.append(' & '.join(cells)+r' \\')
latex+=['\\bottomrule','\\end{tabular}',r'\endgroup'];(REP/'table.tex').write_text('\n'.join(latex))
(REP/'NOTES.txt').write_text('TRIVIAL TASKS ONLY:3x3,1cube,1pickup,10steps;4M training steps. Final checkpoints, original test rewards. Mean and sample SEM across training seeds; inspect seeds column. Informed ABM uses known synthetic sensor likelihood initialization with trainable residual. Single rate has one learned episode-constant hazard. Same training profile shared by ABM family. One-hot shared encoding differs from upstream; this is a custom controlled study, not exact reproduction. All failures retained. See frozen_final_protocol.json and PROTOCOL.txt.\n')
print(json.dumps({'test_runs':len(rows),'summary_rows':len(summary),'reports':str(REP)}))
# Test-rate sweep and paired ABM-vs-single contrasts use fresh final tests only.
fig,ax=plt.subplots(figsize=(7.5,4.5))
ax.axvspan(.005,.05,color='grey',alpha=.12,label='Training-rate range')
for model,color in zip(NAMES,COLORS):
 selected=[next((r for r in summary if r['model']==model and r['task']=='volatile' and r['endpoint']==f'final_rate_{rate:g}'),None) for rate in [.001,.02,.2]]
 if all(r is not None for r in selected):
  ax.errorbar([.001,.02,.2],[100*r['success_mean'] for r in selected],yerr=[100*r['success_sem'] for r in selected],label=NAMES[model],color=color,marker='o',lw=2,capsize=3)
ax.set_xscale('log');ax.set_xlabel('Test silent-move event probability');ax.set_ylabel('Episode success (%)');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=9);fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(REP/f'rate_generalization.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
contrasts=[]
for task,endpoint in sorted(set((r['task'],r['endpoint']) for r in rows)):
 for metric in ['success','mean_return']:
  diffs=[]
  for seed in range(5):
   a=next((r for r in rows if r['model']=='abm_informed' and r['task']==task and r['endpoint']==endpoint and r['seed']==seed and r['stage']=='final'),None)
   b=next((r for r in rows if r['model']=='abm_single' and r['task']==task and r['endpoint']==endpoint and r['seed']==seed and r['stage']=='final'),None)
   if a and b:diffs.append(a[metric]-b[metric])
  if diffs:contrasts.append(dict(task=task,endpoint=endpoint,metric=metric,paired_seeds=len(diffs),adaptive_minus_single_mean=float(np.mean(diffs)),sem=float(np.std(diffs,ddof=1)/np.sqrt(len(diffs))) if len(diffs)>1 else float('nan')))
savecsv(REP/'paired_abm_comparison.csv',contrasts)

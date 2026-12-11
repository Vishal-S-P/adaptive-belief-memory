import json,copy,itertools
from pathlib import Path
from ruamel.yaml import YAML
ROOT=Path(__file__).resolve().parent
base={m:YAML(typ='safe').load((ROOT/f'base_{m}.yaml').read_text()) for m in ['lstm','gtrxl']}
rows=[];(ROOT/'specs').mkdir(exist_ok=True)
for mode,length,n,seed,model in itertools.product(['fixed','uniform'],[5,10],[1,3,5,10],range(5),['lstm','gtrxl','gtrxl_reset']):
    ident=f'{model}_{mode}_l{length}_n{n}_seed{seed}'
    env={'lengths':{'mode':mode,'min':1,'max':length},'num_corridors':n,'penalty':-.01,'goal_reward':1.}
    c=copy.deepcopy(base['lstm' if model=='lstm' else 'gtrxl']);c.update(seed=seed,n_runs=1,run_id=ident)
    if model=='lstm':
        c['training']['total_timesteps']=2000000;c['env']['train']=copy.deepcopy(env);c['env']['eval']['eval_episodes']=100
        c['checkpointing']['dir']='./models'
    else:
        c['defaults']['updates']=122;c['train_env']=copy.deepcopy(env);c['validation']['env']=copy.deepcopy(env)
        c['validation']['n_eval_episodes']=100;c['cue_reset']=model=='gtrxl_reset'
    spec={'id':ident,'model':model,'seed':seed,'env':env,'cue_reset':model=='gtrxl_reset','eval_episodes':100,
          'output':str(ROOT/'runs'/ident),'config':c}
    (ROOT/'specs'/f'{ident}.json').write_text(json.dumps(spec,indent=2));rows.append(spec)
(ROOT/'manifest.json').write_text(json.dumps(rows,indent=2))
# Small verification runs cover largest allocation, both regimes, both algorithms,
# and one-corridor control; separate data from actual experiment outputs.
(ROOT/'smoke_specs').mkdir(exist_ok=True)
for model,mode,length,n in [('gtrxl','fixed',10,10),('gtrxl_reset','fixed',10,10),('gtrxl_reset','uniform',10,10),('lstm','uniform',10,10),('gtrxl','fixed',5,1),('gtrxl_reset','fixed',5,1)]:
    spec=copy.deepcopy(next(s for s in rows if s['model']==model and s['env']['lengths']['mode']==mode and s['env']['lengths']['max']==length and s['env']['num_corridors']==n and s['seed']==0))
    spec['id']='smoke_'+spec['id'];spec['output']=str(ROOT/'verification'/spec['id']);spec['eval_episodes']=3
    if model=='lstm':spec['config']['training']['total_timesteps']=4096
    else:spec['config']['defaults']['updates']=1
    (ROOT/'smoke_specs'/f"{spec['id']}.json").write_text(json.dumps(spec,indent=2))
print('Prepared',len(rows),'runs and 6 smoke tests')

import sys,copy,random,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'gtrxl'))
import torch,numpy as np
from trainer import PPOTrainer
from utils import batched_index_select
from ruamel.yaml import YAML
base=YAML(typ='safe').load((Path(__file__).parent/'base_gtrxl.yaml').read_text())
base['defaults'].update(n_workers=2,worker_steps=64,n_mini_batch=2,updates=1)
base['transformer'].update(num_blocks=2,embed_dim=16,num_heads=2,memory_length=8)
base['model']['hidden_layer_size']=16
base['validation']['enabled']=False

def run(enabled,n):
 random.seed(0);np.random.seed(0);torch.manual_seed(0)
 c=copy.deepcopy(base);c['cue_reset']=enabled;c['train_env'].update(num_corridors=n,seed=0)
 c['train_env']['lengths']={'mode':'fixed','min':1,'max':1}
 t=PPOTrainer(c,device=torch.device('cpu'))
 try:
  t._sample_training_data();t.buffer.prepare_batch_dict()
  maximum=0.
  for batch in t.buffer.mini_batch_generator():
   with torch.no_grad():
    pi,_,_=t.model(batch['obs'],batched_index_select(batch['memories'],1,batch['memory_indices']),batch['memory_mask'],batch['memory_indices'])
    lp=pi[0].log_prob(batch['actions'][:,0]);error=(lp-batch['log_probs'][:,0]).abs().max().item();maximum=max(maximum,error)
  assert maximum<1e-5,('PPO replay mismatch',enabled,n,maximum)
  print('REPLAY',enabled,n,'max_error',maximum,'resets',t.cue_reset_count)
  return t.buffer.obs.clone(),t.buffer.actions.clone(),t.buffer.log_probs.clone(),t.cue_reset_count
 finally:t.close()
a=run(False,1);b=run(True,1)
for x,y in zip(a[:3],b[:3]):torch.testing.assert_close(x,y,rtol=0,atol=0)
assert b[3]==0
c=run(True,3);assert c[3]>0,'No multi-corridor reset exercised'
print('PASS: replay consistent; n=1 baseline/reset identical; n=3 resets exercised')

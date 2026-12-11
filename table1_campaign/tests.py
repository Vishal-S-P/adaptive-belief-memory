import sys,unittest,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'gtrxl'))
import torch,numpy as np
from types import SimpleNamespace
from trainer import PPOTrainer
from transformer import MultiHeadAttention
from environments.endless_tmaze import EndlessTMaze

class ResetTests(unittest.TestCase):
    def make(self,enabled=True):
        t=PPOTrainer.__new__(PPOTrainer);t.cue_reset=enabled;t.num_workers=2;t.worker_steps=4
        t.previous_cue_visible=np.array([False,False]);t.cue_reset_count=0
        t.obs=np.array([[0,1,0],[.2,0,0]],dtype=np.float32)
        t.memory=torch.ones((2,10,1,3));t.worker_current_episode_step=torch.tensor([4,3])
        t.buffer=SimpleNamespace(memories=[t.memory[0],t.memory[1]],memory_index=torch.tensor([[0]*4,[1]*4]))
        return t
    def test_reset_before_cue_and_preserve_replay(self):
        t=self.make();t._reset_on_cue(2)
        self.assertEqual(t.worker_current_episode_step.tolist(),[0,3]);self.assertEqual(t.memory[0].sum(),0)
        self.assertEqual(t.memory[1].sum(),30);self.assertEqual(t.buffer.memories[0].sum(),30)
        self.assertEqual(t.buffer.memory_index[0].tolist(),[0,0,2,2])
        t.memory[0,0]=7;t.worker_current_episode_step[0]=1;t._reset_on_cue(3)
        self.assertEqual(t.memory[0,0].sum(),21);self.assertEqual(t.cue_reset_count,1)
    def test_same_direction_new_corridor(self):
        t=self.make();t._reset_on_cue(0);t.obs[0]=[.2,0,0];t._reset_on_cue(1)
        t.worker_current_episode_step[0]=4;t.memory[0]=9;t.obs[0]=[0,1,0];t._reset_on_cue(2)
        self.assertEqual(t.cue_reset_count,2);self.assertEqual(t.memory[0].sum(),0)
    def test_disabled_no_change(self):
        t=self.make(False);before=t.memory.clone();t._reset_on_cue(0)
        self.assertTrue(torch.equal(before,t.memory));self.assertEqual(t.worker_current_episode_step.tolist(),[4,3])
    def test_episode_start_is_noop(self):
        t=self.make();t.worker_current_episode_step[0]=0;t.memory[0]=0;t._reset_on_cue(0)
        self.assertEqual(t.cue_reset_count,0)
    def test_bootstrap_uses_empty_cache_without_mutation(self):
        t=self.make();t.device=torch.device('cpu');t.memory_length=5
        t.memory_indices=torch.arange(5).repeat(10,1);t.memory_mask=torch.tril(torch.ones(5,5,dtype=torch.bool),diagonal=-1)
        calls=[]
        def model(obs,memory,mask,indices):
            calls.append((memory.clone(),mask.clone()));return None,torch.zeros(2),None
        t.model=model;before=t.memory.clone();t.get_last_value()
        self.assertEqual(calls[0][0][0].sum(),0);self.assertFalse(calls[0][1][0].any())
        self.assertTrue(torch.equal(t.memory,before));self.assertEqual(t.worker_current_episode_step.tolist(),[4,3])
    def test_empty_history_cannot_leak_future(self):
        torch.manual_seed(1);a=MultiHeadAttention(8,2);q=torch.randn(2,1,8);m=torch.randn(2,4,8);mask=torch.zeros(2,4,dtype=torch.bool)
        x,_=a(m,m,q,mask);y,_=a(m*100,m*100,q,mask)
        torch.testing.assert_close(x,y)
    def test_uniform_lengths_and_cues(self):
        env=EndlessTMaze({'mode':'uniform','min':1,'max':10},10,seed=0,hints_override=[1]*10)
        lengths=set()
        for _ in range(30):
            env.reset()
            while not env.done:
                lengths.add(env.corridor_length)
                env.step(2 if env.x<env.corridor_length else 1)
        self.assertEqual(lengths,set(range(1,11)))
if __name__=='__main__':unittest.main(verbosity=2)

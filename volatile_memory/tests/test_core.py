import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from envs import MazeBatch,Task
from models import Agent,BeliefCell
from oracles import exact,mixture
from evaluate import summarize

class Tests(unittest.TestCase):
    def test_hidden_not_observation(self):
        b=MazeBatch(Task(),100,5)
        self.assertEqual(b.obs.shape,(64,100,3));self.assertTrue(np.all(b.obs[:,:,1:].sum(-1)<=1))
        c=MazeBatch(Task(),100,5);np.testing.assert_array_equal(b.obs,c.obs)
        self.assertTrue(b.decisions[-1]);self.assertEqual(b.decisions.sum(),1)
    def test_environment_reward(self):
        b=MazeBatch(Task(horizon=4),10,2)
        for t in range(4):
            r,done=b.step(b.side[t]);np.testing.assert_array_equal(r,np.ones(10) if t==3 else np.zeros(10))
            self.assertEqual(done,t==3)
    def test_oracle_perfect_evidence(self):
        b=MazeBatch(Task(q=1,glimpse=1),50,3)
        np.testing.assert_array_equal(exact(b.task,b),b.side)
    def test_mixture_matches_known_rate(self):
        b=MazeBatch(Task(epsilon=.03),50,3)
        m,_=mixture(b.sign,.7,[.03]);np.testing.assert_allclose(m,exact(b.task,b),atol=1e-12)
    def test_belief_normalization_and_grad(self):
        cell=BeliefCell();b=cell.initial(12,'cpu');signals=torch.eye(2).repeat(6,1)
        for t in range(20):_,b=cell(signals,b)
        torch.testing.assert_close(b.sum((1,2)),torch.ones(12))
        (-b[:,0,0].log().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in cell.parameters()))
    def test_no_signal_no_likelihood(self):
        c=BeliefCell();b=c.initial(3,'cpu');_,next_b=c(torch.zeros(3,2),b);torch.testing.assert_close(b,next_b)
    def test_replay_and_reset(self):
        obs=torch.tensor(MazeBatch(Task(horizon=8),4,1).obs)
        for kind in ['lstm','gru','decay','abm','abm_single','abm_static','gtrxl']:
            m=Agent(kind);a,v=m(obs);a2,v2=m(obs)
            torch.testing.assert_close(a,a2);torch.testing.assert_close(v,v2)
            (a.sum()+v.sum()).backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_endless_oracle(self):
        b=MazeBatch(Task(name='endless'),40,2);r,_=summarize(b,exact(b.task,b))
        self.assertEqual(r['success'],1);self.assertEqual(r['changed_accuracy'],1);self.assertEqual(r['repeated_accuracy'],1)
        self.assertEqual(r['changed_junctions']+r['repeated_junctions'],160)
    def test_abm_exact_update(self):
        # Learned likelihood replaced with a known observation model to validate h=2eps.
        class Like(torch.nn.Module):
            def forward(self,x):return (x*.7+(1-x)*.3).log()
        c=BeliefCell(m=1,hmin=.06,hmax=.06,nu=0);c.likelihood=Like()
        b=MazeBatch(Task(epsilon=.03,horizon=12),8,5);s=c.initial(8,'cpu');rows=[]
        for x in b.obs:
            _,s=c(torch.tensor(x[:,1:]),s);rows.append(s[:,:,1].sum(1).detach().numpy())
        np.testing.assert_allclose(np.stack(rows),exact(b.task,b),atol=2e-6)
if __name__=='__main__':unittest.main()

import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from navigation_policies import RecurrentAdapter

class AdapterTests(unittest.TestCase):
    def test_chunked_state_and_replay(self):
        torch.manual_seed(7);x=torch.rand(7,4,3)
        for kind in ['gru','ssm','abm']:
            m=RecurrentAdapter(kind,3,128);zero=torch.zeros(1,4,128)
            all_y,end=m(x,(zero,zero.clone()))
            a,state=m(x[:3],(zero,zero.clone()));b,other=m(x[3:],state)
            torch.testing.assert_close(all_y,torch.cat([a,b]));torch.testing.assert_close(end[0],other[0])
            again,_=m(x,(zero,zero.clone()));torch.testing.assert_close(all_y,again)
            all_y.square().mean().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
if __name__=='__main__':unittest.main()

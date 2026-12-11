import unittest
from dataclasses import replace
import numpy as np
import torch
from env import CubeEnv, task_config
from model import CubeAgent, MODELS


class Tests(unittest.TestCase):
    def test_static_and_terminal(self):
        for seed in range(30):
            e = CubeEnv(task_config('standard'), seed)
            self.assertEqual(e.obs.shape, (12,))
            self.assertEqual(e.obs[3:].sum(), 1)
            initial = e.pos.copy()
            for _ in range(4):
                e.step(0)
                np.testing.assert_equal(initial, e.pos)
                self.assertEqual(e.obs[3:].sum(), 0)
            e.agent = np.array(divmod(int(e.pos[0]), 3))
            _, r, done, info = e.step(4)
            self.assertTrue(done)
            self.assertEqual(r, 1)
            self.assertTrue(info['success'])

    def test_volatile_events_and_sensor(self):
        cfg = replace(task_config('volatile'), rate_min=1., rate_max=1., glimpse=1., reliability=1.)
        e = CubeEnv(cfg, 10)
        for _ in range(9):
            old = e.pos.copy()
            obs, _, _, _ = e.step(0)
            self.assertNotEqual(old[0], e.pos[0])
            self.assertEqual(obs[3:].argmax(), e.pos[0])
        missing = CubeEnv(replace(cfg, glimpse=0.), 10)
        self.assertEqual(missing.obs[3:].sum(), 0)
        rng = CubeEnv(task_config('volatile'), 1)
        seen = correct = 0
        for _ in range(20000):
            x = rng.observe()[3:]
            seen += int(x.sum() == 1)
            correct += int(x.sum() == 1 and x.argmax() == rng.pos[0])
        self.assertAlmostEqual(seen / 20000, .5, delta=.02)
        self.assertAlmostEqual(correct / seen, .7, delta=.02)

    def test_models_replay_and_gradients(self):
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        for kind in MODELS:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model = CubeAgent(kind, grid=3, cubes=1).to(device)
            x = torch.zeros(10, 4, 12, device=device)
            x[:, :, :2] = .5
            x[:, :, 2] = 1
            x[0, :, 3] = 1
            x[4, :, 8] = 1
            state = model.initial(4, device)
            policies, values = [], []
            for t, obs in enumerate(x):
                p, v, state = model.step(obs, state, t)
                policies.append(p)
                values.append(v)
            p, v = model(x)
            torch.testing.assert_close(p, torch.stack(policies), atol=1e-6, rtol=1e-4)
            torch.testing.assert_close(v, torch.stack(values), atol=1e-6, rtol=1e-4)
            (p.square().mean() + v.square().mean()).backward()
            self.assertTrue(all(torch.isfinite(w.grad).all() for w in model.parameters() if w.grad is not None))


if __name__ == '__main__':
    unittest.main()

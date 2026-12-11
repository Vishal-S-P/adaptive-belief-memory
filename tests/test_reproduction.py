"""Scientific-output checks that run without PyTorch or a GPU."""
import argparse
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class ReproductionTests(unittest.TestCase):
    def test_saved_color_cubes_numbers(self):
        report = module('summarize')
        summary = report.aggregate(report.load(ROOT / 'recorded_results'))
        expected = {'lstm': (29.5, 44.8), 'gru': (34.9, 65.4),
                    'gtrxl': (6.3, 38.5), 'ssm': (57.5, 89.3), 'abm': (70.7, 73.3)}
        for model, numbers in expected.items():
            for task, value in zip(['standard', 'volatile'], numbers):
                row = next(r for r in summary if r['experiment'] == 'E' and r['model'] == model
                           and r['setting'] == task and r['endpoint'] == 'final' and r['metric'] == 'success')
                self.assertEqual(row['seeds'], 5)
                self.assertEqual(round(100 * row['mean'], 1), value)
        self.assertTrue(all(r['model'] not in ['abm_informed', 'abm_single'] for r in summary))

    def test_missing_and_duplicate_seeds_are_not_silently_pooled(self):
        report = module('summarize')
        rows = [dict(experiment='E', model='abm', setting='standard', endpoint='final', seed=s, success=1.)
                for s in range(5)]
        with self.assertRaises(ValueError):
            report.aggregate(rows[:-1])
        with self.assertRaises(ValueError):
            report.aggregate(rows + [rows[0]])
        one = report.aggregate(rows[:1], allow_incomplete=True)[0]
        self.assertEqual(one['seeds'], 1)
        self.assertIsNone(one['sem'])

    def test_full_plan_retains_all_models_seeds_and_budgets(self):
        runner = module('run_experiments')
        args = argparse.Namespace(out='/tmp/abm-plan-only', experiment='all',
                                  seeds=list(range(5)), models=runner.MODELS,
                                  smoke=False, device='cuda')
        jobs = runner.plan(args)
        self.assertEqual(len(jobs), 100)
        for job in jobs:
            if job['experiment'] == 'E':
                command = job['commands'][0]
                self.assertEqual(command[command.index('--steps') + 1], '4000000')
                self.assertEqual(command[command.index('--profile') + 1], 'plain')
                self.assertEqual(command[command.index('--eval-episodes') + 1], '1024')
            if job['experiment'] == 'C' and job['model'] == 'gtrxl':
                self.assertTrue(job['exclusive_gpu'])
                self.assertFalse(job['spec']['data']['cue_reset'])


if __name__ == '__main__':
    unittest.main()

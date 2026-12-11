"""Portable, resumable launcher for the report's C--E experiments.

The default settings preserve the recorded protocols. --smoke creates a
separate, explicitly labelled short protocol; it is never a paper result.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['lstm', 'gru', 'gtrxl', 'ssm', 'abm']


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def plan(args):
    out = Path(args.out).resolve()
    py = sys.executable
    maze = ROOT / 'volatile_memory'
    cubes = maze / 'trivial_cubes'
    jobs = []
    experiments = ['C', 'D', 'E'] if args.experiment == 'all' else [args.experiment]
    for experiment in experiments:
        for seed in args.seeds:
            for model in args.models:
                for task in (['standard', 'volatile'] if experiment == 'E' else ['maze']):
                    ident = f'{experiment}_{task}_{model}_seed{seed}'
                    job = {'id': ident, 'model': model, 'experiment': experiment,
                           'seed': seed, 'commands': [], 'env': {}, 'spec': None}
                    if experiment == 'C':
                        run = out / 'C' / 'navigation' / f'nav_{model}_seed{seed}'
                        nav = [py, str(maze / 'navigation.py'), '--model', model,
                               '--seed', str(seed), '--episodes', str(8 if args.smoke else 100),
                               '--out', str(run), '--device', args.device]
                        job['env'] = {'TABLE1_ROOT': str(ROOT / 'table1_campaign'),
                                      'TABLE1_RUNS_ROOT': str(out / 'C' / 'baselines')}
                        if model in ['lstm', 'gtrxl']:
                            spec = json.loads((ROOT / 'configs' / f'C_{model}.json').read_text())
                            run_id = f'{model}_fixed_l5_n5_seed{seed}'
                            spec.update(id=run_id, seed=seed,
                                        output=str(out / 'C' / 'baselines' / run_id))
                            spec['config'].update(seed=seed, run_id=run_id)
                            if args.smoke:
                                spec['eval_episodes'] = 8
                                if model == 'lstm':
                                    spec['config']['training']['total_timesteps'] = 2048
                                else:
                                    spec['config']['defaults']['updates'] = 1
                            specpath = out / 'specs' / f'{ident}.json'
                            job['spec'] = {'path': str(specpath), 'data': spec}
                            job['commands'].append([py, str(ROOT / 'table1_campaign' / 'experiment.py'),
                                                    '--spec', str(specpath)])
                            nav.append('--reuse')
                        else:
                            nav += ['--steps', str(2048 if args.smoke else 2000000)]
                        job['commands'].append(nav)
                    elif experiment == 'D':
                        kind = 'decay' if model == 'ssm' else model
                        run = out / 'D' / f'{kind}_seed{seed}'
                        job['commands'].append([py, str(maze / 'train.py'), '--model', kind,
                            '--seed', str(seed), '--steps', str(8192 if args.smoke else 2000000),
                            '--out', str(run), '--device', args.device])
                        for endpoint in ['best', 'final']:
                            job['commands'].append([py, str(maze / 'evaluate.py'),
                                '--checkpoint', str(run / f'{endpoint}.pt'),
                                '--out', str(run / f'test_{endpoint}'),
                                '--episodes', str(8 if args.smoke else 1000), '--device', args.device])
                    else:
                        kind = 'abm_learned' if model == 'abm' else model
                        run = out / 'E' / f'final_{task}_{kind}_plain_seed{seed}'
                        job['commands'].append([py, str(cubes / 'train.py'), '--model', kind,
                            '--task', task, '--profile', 'plain', '--stage', 'final',
                            '--seed', str(seed), '--steps', str(640 if args.smoke else 4000000),
                            '--envs', '64', '--epochs', '4', '--minibatch', '16',
                            '--eval-interval', str(640 if args.smoke else 250000),
                            '--validation-episodes', str(8 if args.smoke else 128),
                            '--eval-episodes', str(8 if args.smoke else 1024),
                            '--hidden', '128', '--lr', '0.0003', '--out', str(run),
                            '--device', args.device])
                    job['result_dir'] = str(run)
                    job['exclusive_gpu'] = experiment == 'C' and model == 'gtrxl'
                    jobs.append(job)
    # Start long transformer jobs first; each C transformer owns its GPU.
    return sorted(jobs, key=lambda j: (j['model'] != 'gtrxl', j['id']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['C', 'D', 'E', 'all'], required=True)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--gpus', nargs='+', default=['0'])
    parser.add_argument('--jobs-per-gpu', type=int, default=1)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--out', default='results/main')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Skip only completed jobs with the same manifest.')
    args = parser.parse_args()
    if args.jobs_per_gpu < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        parser.error('Use positive concurrency and distinct seeds/models.')
    if args.device == 'cpu' and args.experiment in ['C', 'all']:
        parser.error('The archived C baseline trainer requires CUDA. CPU supports D/E and unit tests.')
    if args.smoke and Path(args.out) == Path('results/main'):
        parser.error('Give --smoke a separate --out directory, e.g. smoke_results/check.')
    jobs = plan(args)
    protocol = {'smoke': args.smoke, 'jobs': jobs}
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if args.dry_run:
        print(json.dumps({'job_count': len(jobs), 'protocol_sha256': digest, **protocol}, indent=2))
        return
    out = Path(args.out).resolve()
    manifest = out / 'manifest.json'
    source = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for base in ['volatile_memory', 'table1_campaign', 'reference_sb3', 'scripts']
              for p in (ROOT / base).rglob('*.py')}
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if not args.resume or old['protocol_sha256'] != digest:
            parser.error('Output already exists or protocol differs; choose a new output directory.')
        if json.loads((out / 'source_sha256.json').read_text()) != source:
            parser.error('Sources changed since this run started; use a new output directory.')
    elif out.exists() and any(out.iterdir()):
        parser.error('Output directory is nonempty without a manifest; choose a new one.')
    else:
        write(manifest, {'protocol_sha256': digest, **protocol})
        write(out / 'source_sha256.json', source)
    for job in jobs:
        if job['spec']:
            write(Path(job['spec']['path']), job['spec']['data'])
    markers = out / 'completed'
    pending = [j for j in jobs if not (markers / f'{j["id"]}.json').exists()]
    # A partial failed training directory is deliberately not overwritten on resume.
    active = {}
    failed = []
    finished = len(jobs) - len(pending)
    devices = ['cpu'] if args.device == 'cpu' else args.gpus

    def launch(job, gpu, stage=0, log=None):
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MPLBACKEND='Agg', **job['env'])
        if args.device == 'cuda':
            env['CUDA_VISIBLE_DEVICES'] = gpu
        if log is None:
            (out / 'logs').mkdir(exist_ok=True)
            log = (out / 'logs' / f'{job["id"]}.log').open('a')
        process = subprocess.Popen(job['commands'][stage], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        active[job['id']] = {'job': job, 'gpu': gpu, 'stage': stage, 'process': process, 'log': log}
        print(f'Started {job["id"]} stage {stage + 1} on {gpu}', flush=True)

    try:
        while pending or active:
            for ident, current in list(active.items()):
                code = current['process'].poll()
                if code is None:
                    continue
                del active[ident]
                job = current['job']
                if code:
                    current['log'].close()
                    failed.append({'id': ident, 'stage': current['stage'], 'exit_code': code})
                    print(f'FAILED {ident}; see {out / "logs" / (ident + ".log")}', flush=True)
                elif current['stage'] + 1 < len(job['commands']):
                    launch(job, current['gpu'], current['stage'] + 1, current['log'])
                else:
                    current['log'].close()
                    write(markers / f'{ident}.json', {'id': ident, 'protocol_sha256': digest})
                    finished += 1
                    print(f'Completed {ident} ({finished}/{len(jobs)})', flush=True)
            if not failed:
                for gpu in devices:
                    occupants = [a for a in active.values() if a['gpu'] == gpu]
                    while len(occupants) < args.jobs_per_gpu and pending:
                        if any(a['job']['exclusive_gpu'] for a in occupants):
                            break
                        index = next((i for i, j in enumerate(pending)
                                      if not (j['exclusive_gpu'] and occupants)), None)
                        if index is None:
                            break
                        launch(pending.pop(index), gpu)
                        occupants = [a for a in active.values() if a['gpu'] == gpu]
            write(out / 'queue_status.json', {'total': len(jobs), 'completed': finished,
                'pending': len(pending), 'failed': failed,
                'active': [{'id': a['job']['id'], 'gpu': a['gpu'], 'stage': a['stage']}
                           for a in active.values()], 'smoke': args.smoke})
            if failed and not active:
                break
            if pending or active:
                time.sleep(1)
    except KeyboardInterrupt:
        for current in active.values():
            os.killpg(current['process'].pid, signal.SIGTERM)
        raise
    if failed:
        raise SystemExit('Queue stopped after an execution failure; incomplete runs are not results.')
    print(f'Finished. Generate figures with: {sys.executable} scripts/summarize.py --input "{out}" --out generated/rerun')


if __name__ == '__main__':
    main()

"""Regenerate tables and figures from recorded metrics or a portable C--E rerun."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

MODELS = ['lstm', 'gru', 'gtrxl', 'ssm', 'abm']
NAMES = {'lstm': 'LSTM', 'gru': 'GRU', 'gtrxl': 'GTrXL',
         'ssm': 'Diagonal SSM', 'abm': 'ABM',
         'abm_informed': 'ABM (informed)', 'abm_single': 'ABM (single rate)'}
COLORS = {'lstm': '#0072B2', 'gru': '#E69F00', 'gtrxl': '#CC79A7',
          'ssm': '#555555', 'abm': '#009E73',
          'abm_informed': '#56B4E9', 'abm_single': '#D55E00'}


def readcsv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def writecsv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def canonical(model):
    return {'decay': 'ssm', 'abm_learned': 'abm'}.get(model, model)


def load(root, include_ablations=False):
    allowed = MODELS + (['abm_informed', 'abm_single'] if include_ablations else [])
    result = []
    c = root / 'C'
    if (c / 'per_seed.csv').exists():
        crows = readcsv(c / 'per_seed.csv')
    else:
        crows = []
        for f in (c / 'navigation').glob('nav_*/*_metrics.json'):
            cfg = json.loads((f.parent / 'config.json').read_text())
            crows.append(dict(json.loads(f.read_text()), model=cfg['model'],
                              seed=cfg['seed'], endpoint=f.name.replace('_metrics.json', '')))
    for row in crows:
        model = canonical(row['model'])
        if model in allowed and row['endpoint'] in ['best', 'final']:
            result.append(dict(row, experiment='C', model=model,
                               setting='endless', seed=int(row['seed'])))
    d = root / 'D'
    if (d / 'per_seed.csv').exists():
        drows = readcsv(d / 'per_seed.csv')
    else:
        drows = []
        for f in d.glob('*_seed*/test_*/metrics.json'):
            if (f.parent / 'complete.json').exists():
                drows.extend(dict(r, endpoint=f.parent.name) for r in json.loads(f.read_text()))
    for row in drows:
        model = canonical(row['model'])
        if model in allowed:
            result.append(dict(row, experiment='D', model=model,
                               seed=int(row['training_seed']), endpoint=row['endpoint'].removeprefix('test_')))
    for f in (root / 'E').glob('final_*/*_metrics.json'):
        cfg = json.loads((f.parent / 'config.json').read_text())
        model = canonical(cfg['model'])
        if model not in allowed or cfg.get('stage') != 'final':
            continue
        status = json.loads((f.parent / 'status.json').read_text())
        if status['status'] != 'completed':
            continue
        result.append(dict(json.loads(f.read_text()), experiment='E', model=model,
                           seed=int(cfg['seed']), setting=cfg['task'],
                           endpoint=f.name.removesuffix('_metrics.json')))
    return result


def aggregate(rows, allow_incomplete=False):
    groups = {}
    identities = set()
    for r in rows:
        key = tuple(r[k] for k in ['experiment', 'model', 'setting', 'endpoint'])
        ident = key + (r['seed'],)
        if ident in identities:
            raise ValueError(f'Duplicate training seed: {ident}')
        identities.add(ident)
        groups.setdefault(key, []).append(r)
    metrics = ['success', 'mean_return', 'changed_accuracy', 'repeated_accuracy',
               'oracle_return_gap', 'adaptation_delay_conditional_mean',
               'false_reversals_per_1000_stable_steps', 'censored_switches', 'switches']
    output = []
    for key, group in sorted(groups.items()):
        if not allow_incomplete and set(r['seed'] for r in group) != set(range(5)):
            raise ValueError(f'{key} does not contain all five training seeds; use --allow-incomplete for diagnostics.')
        for metric in metrics:
            values = [float(r[metric]) for r in group if r.get(metric) not in [None, '', 'None']]
            if not values:
                continue
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f'Nonfinite data: {key} {metric}')
            output.append(dict(zip(['experiment', 'model', 'setting', 'endpoint'], key),
                metric=metric, seeds=len(values), mean=statistics.mean(values),
                sem=statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None))
    return output


def tables(summary, out):
    index = {(r['experiment'], r['model'], r['setting'], r['endpoint'], r['metric']): r for r in summary}
    def cell(experiment, model, setting, endpoint, metric, percent=False):
        row = index.get((experiment, model, setting, endpoint, metric))
        if row is None:
            return '--'
        scale, precision = (100, 1) if percent else (1, 3)
        mean = f'{scale * row["mean"]:.{precision}f}'
        sem = '' if row['sem'] is None else f' \\pm {scale * row["sem"]:.{precision}f}'
        return '$' + mean + sem + '$'
    definitions = {
        'C': ('lccc', r'Model & Episode (\%) & Changed (\%) & Repeated (\%)',
              lambda m: [cell('C', m, 'endless', 'best', k, True)
                         for k in ['success', 'changed_accuracy', 'repeated_accuracy']]),
        'D': ('lcccc', r'Model & $0.001$ & $0.01$ & $0.05$ & $0.2$',
              lambda m: [cell('D', m, f'eps_{rate:g}', 'final', 'oracle_return_gap')
                         for rate in [.001, .01, .05, .2]]),
        'E': ('lcc', r'Model & Standard (\%) & Volatile (\%)',
              lambda m: [cell('E', m, task, 'final', 'success', True)
                         for task in ['standard', 'volatile']]),
    }
    for experiment, (alignment, header, cells) in definitions.items():
        if not any(r['experiment'] == experiment for r in summary):
            continue
        rows = [r'% Requires booktabs. Mean +/- sample SEM across training seeds.',
                r'\begin{tabular}{@{}' + alignment + r'@{}}', r'\toprule', header + r' \\', r'\midrule']
        for model in MODELS:
            if any(r['experiment'] == experiment and r['model'] == model for r in summary):
                rows.append(' & '.join([NAMES[model], *cells(model)]) + r' \\')
        rows += [r'\bottomrule', r'\end{tabular}']
        (out / f'table_{experiment}.tex').write_text('\n'.join(rows) + '\n')


def plots(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    index = {(r['experiment'], r['model'], r['setting'], r['endpoint'], r['metric']): r for r in summary}
    def save(fig, name):
        fig.tight_layout()
        for ext in ['pdf', 'svg', 'png']:
            fig.savefig(out / f'{name}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    for experiment, settings, metrics, name in [
        ('C', ['endless', 'endless'], ['changed_accuracy', 'repeated_accuracy'], 'endless_junctions'),
        ('E', ['standard', 'volatile'], ['success', 'success'], 'trivial_cubes_success')]:
        models = [m for m in MODELS if any(r['experiment'] == experiment and r['model'] == m for r in summary)]
        if not models:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        for i, (setting, metric) in enumerate(zip(settings, metrics)):
            selected = [index.get((experiment, m, setting, 'best' if experiment == 'C' else 'final', metric)) for m in models]
            means = [100*r['mean'] if r else float('nan') for r in selected]
            errors = [100*r['sem'] if r and r['sem'] is not None else float('nan') for r in selected]
            label = ['Changed cue', 'Repeated cue'][i] if experiment == 'C' else setting.capitalize()
            ax.bar(np.arange(len(models)) + (i-.5)*.36, means, .36, yerr=errors,
                   color=['#0072B2', '#E69F00'][i], capsize=3, label=label,
                   hatch=['', '//'][i], edgecolor='white')
        ax.set_xticks(np.arange(len(models)), [NAMES[m] for m in models])
        ax.set_ylabel('Junction accuracy (%)' if experiment == 'C' else 'Episode success (%)')
        ax.set_ylim(0, 112)
        ax.legend(frameon=False, loc='lower right' if experiment == 'C' else 'upper left')
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
        save(fig, name)
    if any(r['experiment'] == 'D' for r in summary):
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.axvspan(.005, .05, alpha=.12, color='grey', label='Training range')
        for model, marker in zip(MODELS, ['o', 's', '^', 'D', 'v']):
            selected = [r for r in summary if r['experiment'] == 'D' and r['model'] == model
                        and r['endpoint'] == 'final' and r['metric'] == 'oracle_return_gap'
                        and r['setting'] in ['eps_0.001', 'eps_0.01', 'eps_0.05', 'eps_0.2']]
            selected.sort(key=lambda r: float(r['setting'][4:]))
            if selected:
                ax.errorbar([float(r['setting'][4:]) for r in selected], [r['mean'] for r in selected],
                            yerr=[r['sem'] if r['sem'] is not None else float('nan') for r in selected],
                            label=NAMES[model], color=COLORS[model], marker=marker, capsize=3, linewidth=1.8)
        ax.set_xscale('log'); ax.set_xlabel('Test switch probability')
        ax.set_ylabel('Oracle return minus agent return')
        ax.axhline(0, color='black', linewidth=.8, linestyle='--'); ax.grid(alpha=.2)
        ax.legend(frameon=False, ncol=2, fontsize=9)
        save(fig, 'volatile_maze_oracle_gap')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('recorded_results'))
    parser.add_argument('--out', type=Path, default=Path('generated/recorded'))
    parser.add_argument('--allow-incomplete', action='store_true')
    parser.add_argument('--include-ablations', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    rows = load(args.input, args.include_ablations)
    if not rows:
        parser.error('No completed experiment metrics found.')
    summary = aggregate(rows, args.allow_incomplete)
    args.out.mkdir(parents=True, exist_ok=True)
    writecsv(args.out / 'per_seed.csv', rows)
    writecsv(args.out / 'summary.csv', summary)
    tables(summary, args.out)
    if not args.no_plots:
        plots(summary, args.out)
    (args.out / 'NOTES.txt').write_text(
        'C: best validation checkpoints, 100 held-out episodes/seed. '
        'D: final checkpoints, 1000 episodes/seed/condition. '
        'E: final checkpoints, 1024 episodes/seed. Mean and sample SEM across training seeds. '
        'The separate single-seed SB3 reference is not pooled. '
        'Informed and single-rate ABM are excluded from the main tables. '
        'For --allow-incomplete output, consult the seeds column; no SEM is estimated from one seed.\n')
    print(f'Wrote {len(summary)} summaries from {len(rows)} per-seed evaluations to {args.out}')


if __name__ == '__main__':
    main()

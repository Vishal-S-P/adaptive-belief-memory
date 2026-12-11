# Adaptive Belief Memory

Code and recorded results accompanying **How Fast Should an Agent Forget? Memory Rewriting Under Silent World Changes**, a CS 557 reinforcement-learning course project at Purdue University.

Authors: Angela Qian, Srihitha Kurapati, Vishal Purohit, and Mohammad Areeb.

This repository packages the **Endless T-Maze, Volatile T-Maze, and trivial standard/volatile Color-Cubes experiments (C–E)**. It includes the original learned-emission ABM, PPO baselines, five-seed metrics, separate checkpoint endpoints, and commands to regenerate the tables and publication-quality PDF/SVG/PNG figures.

**Scope:** C uses corrected, handoff-derived baselines rather than a byte-for-byte reproduction of the authors' code. E is a simplified 3×3, one-cube task, not the original paper's multi-cube benchmark. The available supporting filter/supervised scripts do **not** reproduce all numerical claims in report Experiments A/B; see [reproduction scope](docs/reproduction-scope.md).

## Quick start: reproduce the tables and plots

No GPU or training is needed to regenerate the recorded C–E results:

```bash
git clone https://github.com/Vishal-S-P/adaptive-belief-memory.git
cd adaptive-belief-memory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy==2.0.2 matplotlib==3.9.4
python scripts/summarize.py --input recorded_results --out generated/recorded
python -m unittest discover -s tests -v
```

Generated files include:

- `summary.csv` and `per_seed.csv`: unrounded means, sample SEM, seed counts, and individual evaluations.
- `table_C.tex`, `table_D.tex`, `table_E.tex`: LaTeX tabular environments requiring `booktabs`.
- `endless_junctions.{pdf,svg,png}`: changed/repeated-cue accuracy at validation-selected checkpoints.
- `volatile_maze_oracle_gap.{pdf,svg,png}`: final-checkpoint oracle-return gap versus test switch probability.
- `trivial_cubes_success.{pdf,svg,png}`: final-checkpoint success on standard and volatile trivial tasks.

CSV values are fractions unless the column explicitly says percent. LaTeX success tables and success plots convert to percentages. Error bars are **sample SEM across independent training seeds**, not confidence intervals over pooled evaluation episodes. Missing seeds cause an error by default; they are never replaced with zero or with a successful seed. `--allow-incomplete` is for diagnostics and reports the actual seed count.

## Install training dependencies

The recorded GPU runs used Linux, PyTorch 2.8.0 with CUDA 12.8, and RTX 3090 GPUs (24 GB). Python 3.9–3.11 is supported by this code; Python 3.11 is a convenient fresh-environment choice.

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s volatile_memory/tests -v
python volatile_memory/trivial_cubes/test_suite.py
```

The pinned dependency file contains the main recorded package versions. Install a PyTorch build appropriate for your CUDA driver if necessary; document any deviation. Exact floating-point outcomes can vary across software/hardware versions. C's archived GTrXL trainer requires CUDA. D/E support `--device cpu`, though full training on CPU is much slower. The table/figure pipeline does not import PyTorch.

## Verification

On December 11, 2026, the package passed 16 unit/result-integrity checks, the separate SB3 reference sanity checks, and **20 short end-to-end jobs** covering all five models in C, D, and both E tasks. These checks included training, checkpoint loading, held-out evaluation, and figure/table generation. The saved five-seed metrics regenerate the reported E table exactly at its displayed precision. This packaging check did not rerun the full training budgets; see [verification record](docs/verification.json).

## Validate before a full rerun

Preview the complete manifest without creating results or starting training:

```bash
python scripts/run_experiments.py --experiment all --dry-run
```

Run short end-to-end checks in an explicitly separate output directory:

```bash
python scripts/run_experiments.py --experiment D --models lstm abm gtrxl \
  --seeds 0 --gpus 0 --smoke --out smoke_results/maze
python scripts/run_experiments.py --experiment E --models lstm abm gtrxl \
  --seeds 0 --gpus 0 --smoke --out smoke_results/cubes
python scripts/run_experiments.py --experiment C --models lstm gru ssm abm gtrxl \
  --seeds 0 --gpus 0 --smoke --out smoke_results/endless
```

Smoke runs shorten budgets/evaluation and are **not paper results**. The final experiment settings remain unchanged without `--smoke`.

## Rerun the main experiments

The default suite uses LSTM, GRU, GTrXL, diagonal SSM, and the original learned-emission ABM, with seeds 0–4. `--experiment all` creates **100 independent training jobs**: 25 for C, 25 for D, and 50 for E's two tasks.

```bash
# One GPU, one job at a time.
python scripts/run_experiments.py --experiment all --gpus 0 --out results/main

# Alternatively, eight GPUs. Use only devices allocated to your job.
python scripts/run_experiments.py --experiment all \
  --gpus 0 1 2 3 4 5 6 7 --out results/main

# After completion:
python scripts/summarize.py --input results/main --out generated/rerun
```

Choose **one** launch command for an output directory. To run a subset, use `--experiment C`, `D`, or `E` and a separate `--out`. The launcher also accepts `--models lstm abm` and `--seeds 0` for development. These subsets are not five-seed reproductions.

`--jobs-per-gpu 2` permits concurrent jobs when memory allows. C's large GTrXL jobs always occupy their GPU exclusively. Concurrency changes scheduling, not training budgets or scientific settings. The launcher does not inspect or manage other users' processes.

The queue writes its manifest, source hashes, per-job logs, status, and completion markers. Use `--resume` with the **same** experiment arguments and output directory to skip completed jobs. A partially written failed run is not overwritten or silently retried; preserve it and use a fresh output directory for its replacement. Execution failures stop new dispatch while already active jobs finish. Low success scores do not stop training.

## Experiment definitions and endpoints

| Experiment | Task | Budget per seed | Main endpoint | Test episodes per seed |
|---|---|---:|---|---:|
| C | Original navigation Endless T-Maze; length 5, 5 corridors | About 2M steps | Best validation checkpoint | 100 |
| D | Forced-motion Volatile T-Maze; 64 steps | 2,007,040 steps | Final checkpoint | 1,000 per condition |
| E | 3×3 grid, 1 cube, 1 pickup, 10-step limit; standard and volatile | At least 4M steps, completing the rollout | Final checkpoint | 1,024 per task |

**C.** Observations are normalized corridor position and two noiseless entrance-cue bits. The agent has three actions; an incorrect junction action terminates the episode, and the limit is 90 steps. LSTM/GTrXL results in the report reuse the earlier corrected campaign's checkpoints; the portable launcher retrains those same configurations, then evaluates them alongside newly trained GRU/SSM/ABM. C's GTrXL evaluation samples actions with fixed per-episode seeds; the other learned models act deterministically. Best and final are retained separately because GTrXL can regress late in training.

**D.** Observations contain normalized time and two sign bits. A sign appears with probability 0.5 and is correct with probability 0.7. The hidden side switches before the next observation; the episode's switch probability is log-uniform on [0.005, 0.05]. Only the final left/right action affects reward (+1/−1). The report shows test rates 0.001, 0.01, 0.05, and 0.2; saved evaluations contain additional stationary rates and a 256-step drift stress test alternating 0.003/0.1 every 64 steps. Rewrite delay is conditional on successful adaptation; the accompanying censoring counts must also be considered.

**E.** All models receive the same 12-dimensional vector: normalized agent position, target-color indicator, and a one-hot position report or zeros. Standard cubes are static and visible in an exact initial report only. In the volatile task, a silent relocation event occurs at an episode-specific probability drawn log-uniformly from [0.005, 0.05]; reports arrive with probability 0.5 and reliability 0.7, including at reset. The variant therefore changes observation availability/noise **as well as** dynamics. The comparison does not isolate volatility alone. No added potential shaping or extra wall penalty is used. The 10-step limit is terminal with zero bootstrap.

The detailed PPO settings, architecture sizes, and protocol differences are in [settings](docs/settings.md). Diagonal SSM denotes a learned per-channel fixed-decay baseline, not a full FFM, S4, or Mamba implementation. ABM's categorical observation likelihood is learned from reward; hidden states and switch events are not policy inputs. Its uniform-redraw transition approximates the cube relocation dynamics, which exclude the old cell.

## Recorded trivial Color-Cubes results

Final deterministic policies; mean ± SEM over five training seeds; success in percent:

| Model | Standard | Volatile |
|---|---:|---:|
| LSTM | 29.5 ± 4.3 | 44.8 ± 16.9 |
| GRU | 34.9 ± 5.2 | 65.4 ± 16.5 |
| GTrXL | 6.3 ± 4.2 | 38.5 ± 13.0 |
| Diagonal SSM | 57.5 ± 16.7 | 89.3 ± 2.0 |
| ABM | 70.7 ± 12.0 | 73.3 ± 12.9 |

![Trivial standard and volatile Color-Cubes success, with SEM across five training seeds](assets/trivial_cubes_success.png)

These results have substantial training instability and do not establish a general advantage from adaptive forgetting. `recorded_results/E` also preserves the two additional informed/single-rate ABM ablations from the original 70-run campaign. They are excluded from the selected five-model tables. `--include-ablations` includes them in the CSV summaries; it does not relabel them as the original ABM.

### Separate earlier 100% PPO-LSTM reference

The earlier standard trivial task reached **100/100 held-out episodes after 500,736 steps**, using seed 12. It used SB3 RecurrentPPO, separate 1024-unit actor/critic LSTMs, six-dimensional coordinate observations, 10 epochs, 256-transition minibatches, an extra wall penalty, and timeout bootstrapping. E uses a custom shared 128-unit LSTM, 12-dimensional one-hot observations, four epochs, 16-episode minibatches, and a finite terminal horizon. This single-seed reference is not pooled into the main table and is not a volatile-task result.

```bash
python reference_sb3/run_one_seed.py --check-only --out smoke_results/reference_check
CUDA_VISIBLE_DEVICES=0 python reference_sb3/run_one_seed.py \
  --seed 12 --steps 500000 --out results/reference_sb3_seed12
```

## Files, provenance, and the report

```text
configs/                Frozen C baseline specifications
volatile_memory/        D trainer/evaluator, C recurrent adapters, supporting studies
volatile_memory/trivial_cubes/  E environments, models, trainer and tests
table1_campaign/        Corrected handoff-derived LSTM/GTrXL code and cue-reset implementation
reference_sb3/          Separate earlier one-seed standard Color-Cubes reference
scripts/                Portable launcher and table/figure regeneration
recorded_results/       Configurations, metrics and seed-level results; no checkpoints
docs/                   Settings, scope, provenance and historical protocols
tests/                  Recorded-number and experiment-manifest checks
```

Training produces configurations, logs, checkpoints, validation metrics, and held-out per-episode/per-step data. D/E save compressed evaluation trajectories (`.npz`). Generated runs and model binaries are ignored by Git. The repository preserves lightweight numerical evidence; it does not bundle the large original checkpoints. Machine-specific paths and process IDs were removed from copied metadata; measured values were not changed.

The final report PDF is not bundled in this snapshot. Share this repository's URL alongside the submitted PDF. No unfinished draft or unrelated coursework is included. [Reproduction scope](docs/reproduction-scope.md) states the remaining A/B source gap explicitly.

The earlier benchmark is [Memory Retention Is Not Enough to Master Memory Tasks in Reinforcement Learning](https://arxiv.org/abs/2601.15086), with [upstream code](https://github.com/Quartz-Admirer/Memory-retention-is-not-enough-to-master-memory-tasks-in-RL) pinned to commit `f62051333e3c4e4dc2512fc091ede00ee8945a75`. See [third-party notices](THIRD_PARTY_NOTICES.md) and [source provenance](docs/source-provenance.json). The cue-triggered cache-reset intervention remains available in the archived campaign code but is not enabled in the main C–E comparisons.

# Reproduction scope and provenance

## What this package reproduces

| Report section | Available here | Status |
|---|---|---|
| A: exact filters | Supporting `volatile_memory/simulate.py`, `oracles.py`, and plotting helper | Different simulation protocol; does not substantiate all reported A numbers |
| B: supervised tracking | Supporting `volatile_memory/supervised.py` and model implementations | Different model set/rate grid/evaluation protocol; does not reproduce the report's full B table |
| C: Endless T-Maze | Environments, corrected baseline trainers, recurrent adapters, five-seed best/final metrics | Portable training and table regeneration |
| D: Volatile T-Maze | Environment, models, PPO, evaluator, five-seed metrics including drift | Portable training and table regeneration |
| E: trivial Color-Cubes | Both environments, all model variants, PPO, five-seed final metrics | Portable training and table regeneration |
| Earlier 100% PPO-LSTM reference | Separate trainer, patched single-cube environment, config and held-out metrics | Separate one-seed standard-task reference |

The exact teammate code and result artifacts behind the report's A/B tables were not available in this workspace. For example, the included supporting supervised script does not implement the full reported selective-SSM/Deep-ALF comparison or its long-horizon condition. Do not relabel its output as those published table entries. Supplying the original A/B sources and matching run artifacts is still required for a full-paper numerical reproduction.

The final report PDF is distributed separately. The repository deliberately does not include an unfinished LaTeX draft or claim that missing figure sources have been reconstructed.

## Sources and packaging changes

The upstream memory benchmark was pinned at commit `f62051333e3c4e4dc2512fc091ede00ee8945a75`. The teammate handoff and the later corrected campaign are distinct versions. `docs/source-provenance.json` records SHA-256 digests of the files copied into this package before portability changes.

The saved main D snapshot matched the local training/evaluation/model/environment files; its plotting helper had later changes. The C navigation source matched its saved snapshot. The saved trivial-cubes snapshot is available in the original experiment archive; the model, environment, and trainer are packaged here.

Packaging changes are limited to:

1. Replace C navigation's machine-specific checkpoint root with repository-relative defaults plus `TABLE1_ROOT` and `TABLE1_RUNS_ROOT` overrides.
2. Let the existing cube model replay/gradient test run on CPU when CUDA is absent.
3. Add a portable launcher and a summarizer. The launcher uses the original trainer entry points, configurations, budgets, seeds, and evaluation conventions.
4. Copy numerical records without local output/checkpoint paths, device/process metadata, or internal source locations. Recorded numerical values are unchanged.

Original environment/model/training mathematics are retained. The short `--smoke` protocol is labelled separately and does not alter the full protocol.

## Corrected baseline versus upstream

The C GTrXL baseline includes the same corrections used in the earlier campaign: empty-history attention produces zero weights, the causal mask excludes the current slot during replay, evaluation follows collection's cache-window/index convention, and GAE respects episode boundaries. The optional cue-triggered reset clears the cache before encoding a new entrance cue and stays disabled for the C baseline. Episode-level resets still apply.

The LSTM uniform-length worker setup and environment RNG handling were also corrected in the earlier broad Table 1 campaign. C uses the fixed-length subset. Success means completion of the task, not merely a positive final reward. See the historical protocol text files for the earlier campaign's full settings; these historical documents describe more experiments than the selected C–E launcher.

The old 240-run Table 1 matrix can still be generated with `python table1_campaign/generate_matrix.py`, then each generated specification passed to `python table1_campaign/experiment.py --spec PATH`. It is a separate campaign and is not automatically launched by `--experiment all`.

## Interpretation boundaries

- Standard versus volatile cubes differ in observation noise and frequency as well as movement.
- Ten-step episodes often contain no silent switch, limiting adaptation claims.
- Informed and single-rate ABM variants remain identifiable in the archived metrics; the main report comparison selects the original learned-emission ABM.
- Training instability and different model capacities limit architectural rankings.
- Best-checkpoint C results and final-checkpoint D/E results are different endpoints, explicitly preserved.
- The single-seed 100% reference is never substituted for the weaker five-seed custom-PPO results.
- Checkpoints and full raw trajectories are not distributed in Git. New runs produce them; the original large artifacts remain in the experiment archive.

# Settings behind the reported C–E results

The launcher preserves these settings. Smoke runs deliberately change budgets and evaluation counts and must be kept separate. Source files and saved per-run configurations are the implementation record.

The original experiments used separate Python environments: the archived GTrXL environment had Gymnasium 0.29.0, while the SB3 environment had Gymnasium 1.1.1. This package consolidates dependencies around Gymnasium 1.1.1 and PyTorch 2.8.0. End-to-end smoke checks verify compatibility; this is not a claim of a byte-identical software environment or identical floating-point results after a full rerun.

## PPO

| Setting | C: LSTM/GRU/SSM/ABM | C: GTrXL | D | E |
|---|---|---|---|---|
| Trainer | SB3 RecurrentPPO | Handoff-derived custom PPO | Full-episode custom PPO | Full-episode custom PPO |
| Rollout | 16 envs × 128 transitions | 32 envs × 512 transitions | 128 × 64-step episodes | 64 complete episodes, up to 10 steps each |
| Minibatch | 512 transitions | 2,048 transitions | 32 episodes | 16 episodes |
| Epochs | 10 | 3 | 4 | 4 |
| Discount | 0.99 | 0.995 | 0.99 | 0.99 |
| GAE lambda | 0.98 | 0.95 | 0.95 | 0.95 |
| Policy clipping | 0.2 | 0.1 | 0.2 | 0.2 |
| Learning rate | Linear 3e-4 → 1e-5 | 2.75e-4 → 1e-5 over 10,000 updates | Linear 3e-4 toward zero | Constant 3e-4 |
| Entropy weight | 0.1 | 0.001 → 0.000001 over 10,000 updates | 0.01 | 0.02 |
| Effective value-MSE weight | 0.5 | 0.5, clipped regression | 0.25 | 0.25 |
| Maximum gradient norm | 0.5 | 0.25 | 0.5 | 0.5 |
| Optimizer | Adam | AdamW | Adam | Adam |
| Requested budget | 2M transitions | 122 updates | 2M transitions | 4M active transitions |
| Actual budget | 2,000,896 transitions | 1,998,848 transitions | 2,007,040 transitions | Completes final rollout at or above 4M |

C's GTrXL runs only 122 updates, so the 10,000-update schedule endpoints are **not reached**. In D/E, the value loss already contains a factor of 0.5 and is weighted by a further 0.5. The table reports the resulting 0.25 multiplier on squared error.

D applies policy loss and entropy only to final-junction decisions, value loss at all steps, and recomputes full episodes from fresh initial memories. E masks post-terminal padding, recomputes full episodes, and uses zero bootstrap at its finite horizon. No early stopping, successful-seed replacement, or potential shaping is used in E.

## Model sizes

| Component | C | D | E |
|---|---|---|---|
| LSTM/GRU/diagonal SSM width | 128 | 64 | 128 |
| GTrXL blocks / embedding / heads / cache | 4 / 512 / 8 / 100 | 2 / 64 / 4 / 64 | 2 / 64 / 4 / 64 |
| Non-GTrXL policy/value MLP | Separate [128,128] branches | Shared [64] | Shared [128,64] |
| GTrXL policy/value MLP | Separate [512] branches | Shared [64] | Shared [128,64] |
| ABM state/rate table | 2 states × 6 rates | 2 states × 6 rates | 9 states × 6 rates |
| ABM redraw-rate grid | Log-spaced [0.002,0.4] | Log-spaced [0.002,0.4] | Log-spaced [0.0001,0.4] |
| ABM rate mixing | 0.001 | 0.001 | 0.001 |
| ABM likelihood hidden width | 32 | 32 | 32 |

C's recurrent branches are separate for actor and critic; ABM projects belief features to width 128. D/E share their recurrent representation between policy and value outputs. GTrXL uses relative positions, pre-layer normalization, and gating bias 0.2. Model parameter counts are not matched.

For the binary maze, uniform-redraw hazard h corresponds to flip probability h/2. In E, redraw probabilities and relocation probabilities are not identical: the environment forces a move to another cell, while ABM's redraw can retain the same cell. ABM is not an exact Bayes-optimal solver for that environment. The RL implementations pass marginal probabilities, rather than their logarithms, to the readout heads.

## Evaluation and statistical unit

- Training seeds: 0, 1, 2, 3, 4.
- C: 100 validation episodes and 100 held-out test episodes; strict improvement selects the best checkpoint, with the earlier checkpoint retained on ties. Held-out environment seeds start at 500000. GTrXL samples actions with per-episode RNG seeding; other learned models are deterministic.
- D: validation uses 256 episodes, held-out tests 1,000 episodes per condition. The reported endpoint is final. Stationary tests use epsilon in {0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2}. The report shows a four-rate subset. The drift condition alternates 0.003/0.1 every 64 steps with a random initial phase and 256-step episodes. A separate matched-rate 256-step test is also saved.
- E: 128 validation episodes about every 250k steps; 1,024 held-out episodes for the final deterministic policy. Validation is monitoring only. The volatile policy is additionally evaluated at event rates 0.001, 0.02, and 0.2 without retraining.
- Means and sample SEM use training seeds as the independent unit. Shared held-out episode seeds do not create additional independent training runs.

## Relationship to the earlier 100% SB3 reference

`reference_sb3/run_one_seed.py` preserves the separate seed-12 diagnostic: 3×3 grid, one cube, one pickup, no teleportation, horizon 10, eight environments, 500k requested transitions. The completed run used 500,736 transitions and solved 100/100 deterministic held-out episodes.

It uses separate 1024-unit LSTMs, six coordinate features, 10 PPO epochs, 256-transition minibatches, extra penalties for blocked/away moves, and timeout bootstrapping. E uses one shared 128-unit LSTM, 12 one-hot features, four epochs, episode minibatches, and zero terminal bootstrap. These multiple simultaneous changes prevent attributing the performance difference to any single cause. There is no five-seed SEM or volatile result for that reference.

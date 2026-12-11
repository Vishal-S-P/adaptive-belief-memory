# Third-party source attribution

The Endless T-Maze environments, handoff-derived PPO-LSTM/GTrXL implementation, transformer blocks, and the separate coordinate-observation Color-Cubes reference derive from:

- **Memory Retention Is Not Enough to Master Memory Tasks in Reinforcement Learning**, https://arxiv.org/abs/2601.15086
- Repository: https://github.com/Quartz-Admirer/Memory-retention-is-not-enough-to-master-memory-tasks-in-RL
- Pinned commit: `f62051333e3c4e4dc2512fc091ede00ee8945a75`

These sources appear in `table1_campaign/`, `volatile_memory/gtrxl_blocks.py`, `volatile_memory/trivial_cubes/gtrxl_blocks.py`, and `reference_sb3/source/`. Subsequent project changes include the documented correctness fixes, the single-cube pickup fix, instrumentation, and the optional cue-triggered reset. Attribution to the upstream authors is retained; the project does not claim these components as wholly original work.

The inspected upstream snapshot did not include a root license file. This repository does not grant a new blanket license over third-party code. Dependency packages retain their own licenses; consult the upstream repository and package distributions for their terms.

Original course-project components include the volatile environments, ABM implementation, study adapters, experiment orchestration, and analysis scripts. Project authors are listed in the README. No project-wide license is assigned by this packaging step.

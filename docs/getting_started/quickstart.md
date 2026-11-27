# Quickstart

`bin/hsrlab` is the entry point. Commands that start Isaac Sim need the Isaac Lab backend and the Toyota assets
([install](install.md)); `list`, `validate-result` and every `--dry-run` need only Python 3.12 and PyYAML.

```bash
# 1. list the public environments (no simulator)
bin/hsrlab list
bin/hsrlab list --all

# 2. run the scripted Reach reference controller on the standard 100-episode manifest
bin/hsrlab benchmark --task Reach --scripted --out outputs/bench/reach_scripted.json

# 3. train Reach (smoke-sized here; drop the last three flags for a real run)
bin/hsrlab train --task Reach --seed 42 --max_iterations 2 --num_envs 16 --headless

# 4. evaluate a checkpoint (fixed protocol: 100 episodes, 16 envs, seed 1000 unless overridden)
bin/hsrlab evaluate --task Reach --checkpoint logs/rsl_rl/hsr_reach/<run>/model_1.pt --headless

# 5. replay a checkpoint
bin/hsrlab play --task Reach --checkpoint logs/rsl_rl/hsr_reach/<run>/model_1.pt --headless

# 6. validate a result file against the schema and the result-identity rules (no simulator)
bin/hsrlab validate-result outputs/bench/reach_scripted.json
bin/hsrlab validate-result leaderboard/submissions/scripted_reference_reach_standard_medium.json
```

Every simulator command accepts `--dry-run`, which prints the resolved Gym id and command without running it.
`bin/hsrlab <subcommand> --help` lists the options; unknown options are passed to the wrapped script.

## How these commands were tested for this release

On the v0.2.0 release tree, on one RTX 3090 workstation-class GPU node with Isaac Lab 3.0.0-beta2, except where noted.

| command | result |
|---|---|
| `bin/hsrlab list`, `list --all` (also plain `python3`, no simulator) | rc 0; 205 registered ids |
| `bin/hsrlab benchmark --task Reach --scripted` (full 100-episode standard manifest) | rc 0, ~190 s; result file VALID (2 warnings: provisional thresholds, unverified platform) |
| `bin/hsrlab train --task Reach --seed 42 --max_iterations 2 --num_envs 16 --headless` | rc 0, checkpoint written |
| `bin/hsrlab evaluate --task Reach --checkpoint <model_1.pt> --episodes 16 --num_envs 16 --headless` | rc 0, `results.json` written |
| `bin/hsrlab play --task Reach --checkpoint <model_1.pt> --headless` (stopped after 180 s) | no traceback (play loops until stopped) |
| `bin/hsrlab validate-result <file>` (new result and a leaderboard entry) | VALID |
| `bin/hsrlab train --task Reach --fidelity calibrated ...` | **known issue**: fails at import (`TypeError: 'module' object is not callable` in `calibrated_env_cfg.py`) |
| `--help`, `--dry-run` of every subcommand (plain `python3`) | all resolve the expected Gym ids |
| MuJoCo `build_model` | rc 0, output matches `model_record.json` |


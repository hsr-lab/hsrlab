# Adding a task

Two different things are called "adding a task":

## A new environment (Gym id)

1. Add a configuration under `source/hsrlab/hsrlab/tasks/manager_based/<family>/` and register it with
   `gym.register` in that package's `__init__.py`, following the existing `HSR-<Family>-<Variant>-v<N>` naming.
2. **Never edit a frozen id.** Any change to observations, actions, success, termination, reset distribution,
   task-relevant physics or the evaluation distribution is a new id with a new version. The fingerprint records
   (`configs/v01_task_fingerprints.json`, `configs/task_fingerprints_v0_2_dev.json`) fail if a recorded definition
   changes.
3. Put the agent config in `<family>/agents/` (RSL-RL `rsl_rl_ppo_cfg.py`).
4. Add tests under `tests/tasks/<family>/`; `tests/run_all.sh` collects them automatically.

## A benchmark task family

A family's benchmark support is one `FamilyPlugin` subclass registered in
`source/hsrlab/hsrlab/benchmark/families.py`, plus a scenario manifest and its frozen floor file in
`benchmark_sets/`. The acceptance test is `tests/test_bench_families.py`. Details:
[`../benchmark/quickstart.md`](../benchmark/quickstart.md#adding-a-task-family).

Note: `families.py` is part of recorded result hashes. In this repository a change to it goes through a proposal;
a contributor adds a plug-in in a pull request and the maintainers decide how it is versioned.

Rules that keep results comparable (pre-register before measuring, thresholds do not move, negative results are
welcome): [`../../CONTRIBUTING.md`](../../CONTRIBUTING.md).

# Contributing to HSRLab

Thank you for helping to improve HSRLab, the reproducible learning benchmark for the Toyota Human Support Robot (HSR).
This page explains how to report a problem, what kinds of contribution are welcome, and the few rules that keep
benchmark results comparable over time.

## Report a problem or ask a question

- Open an issue in the repository. Include:
  - the HSRLab version or commit;
  - your Isaac Lab / Isaac Sim versions and GPU;
  - the exact command you ran;
  - the full error output.
- For results that do not reproduce, also include the task id, the seed and the scenario manifest you used.
- For anything you cannot post publicly, contact ranulfo@tohoku.ac.jp.

## What you can contribute

| contribution | where it goes | start here |
|---|---|---|
| a bug fix or documentation fix | the file concerned | this page |
| a new task family | a `FamilyPlugin` subclass, registered, plus its acceptance test | [quickstart: adding a task family](docs/benchmark/quickstart.md#adding-a-task-family) |
| a new experiment or study | its own directory with a written plan, registered at run time as an experiment id | this page (rule 2) |
| a baseline or policy result | a result produced through the benchmark protocol | [benchmark quickstart](docs/benchmark/quickstart.md) |
| a robot model or physical profile improvement | a new, versioned profile | [fidelity profiles](docs/fidelity_profiles.md) |
| a reproducibility report | a run of a published result on your own machine or HSR | [benchmark specification](docs/benchmark/specification.md) (platform rules) |

## Rules that keep results comparable

1. **Frozen definitions are never changed in place.** This covers:
   - the v0.1 release (tag `v0.1`);
   - task definitions, rewards and the physical profiles (`physical-v1`, `physical-v1.1`);
   - the protocols, published results and checkpoint identities.

   A change to any of them is a proposal for a **new version**, with a new id. The old version stays as it was.
2. **Decide before you measure.** Write down what you will run and how you will judge it (the metrics, thresholds and
   seeds) and commit that before running anything that produces a reported number. Say in your report which choices
   were made after seeing data.
3. **Thresholds do not move.** A failure against an existing gate is a finding to report, not a reason to change the
   gate.
4. **Negative results are welcome.** Report them with the same care as positive ones.
5. **No Toyota assets in the repository.** Do not commit:
   - HSR meshes, URDF/USD files or anything derived from them;
   - the `third_party/` folder;
   - vendor documentation.

   See [assets and licences](docs/assets_and_licenses.md). Checkpoints, logs, videos and raw outputs are not committed
   either.
6. **Real-robot runs are the robot owner's responsibility.** Keep every safety monitor and the emergency stop in place.
   Never bypass a safety check to get a result.

## Code and tests

- Run the test suite before you open a pull request: `./tests/run_all.sh`. It runs one process per module, because
  Isaac Sim allows only one simulation context per process.
- Install the pre-commit hooks (`pre-commit install`). They run ruff and the repository checks.
- Keep each pull request to one change, and explain why it is needed.

## Licence

HSRLab source code is released under the Apache License 2.0 (see [LICENSE](LICENSE)). By contributing, you agree that
your contribution is licensed under the same terms. Toyota's HSR assets have their own licences and are not part of
HSRLab.

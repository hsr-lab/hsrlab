# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Run the project's pinned evaluation against a tuned PickPlace policy.

Same trick, and same reason, as :mod:`hsrlab.tuning.confirm_ordering`: ``scripts/evaluate.py``
registers tasks with ``import hsrlab``, which does not know the tuning package, so the tuned
task ids do not exist when it parses ``--task``. Loading it as a module runs its argument
parsing and app launch but not its ``main()``, which leaves exactly the window needed to
register the tuned ids in between.

Nothing of the evaluation is duplicated or altered here -- it is ``scripts/evaluate.py``'s
episodes, its protocol, its metrics and its exit code. The point of a confirmation run is
that it is measured by the same instrument as everything it will be compared against.

    HSRLAB_TUNING_PATCH=internal file both.json (not released) \\
        ./hsrlab.sh -p source/hsrlab/hsrlab/tuning/evaluate_tuned.py --headless \\
        --task HSR-PickPlace-Tuned-Play-v0 --checkpoint <ckpt> \\
        --episodes 100 --seed 1000 --num_envs 16 --stochastic_gripper \\
        --out_dir outputs/<tag>

The patch must be the one the checkpoint was TRAINED with. It does not change any
observation, termination or episode length -- only reward weights, which the policy never
sees -- so the stage rates do not depend on it; passing the wrong one would still mislabel
the result, which is why the caller passes it explicitly rather than defaulting.
"""

from __future__ import annotations

import importlib.util
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
EVALUATOR = os.path.join(REPO, "scripts", "evaluate.py")


def main() -> int:
    if "--task" not in sys.argv:
        sys.argv += ["--task", "HSR-PickPlace-Tuned-Play-v0"]
    if not os.environ.get("HSRLAB_TUNING_PATCH"):
        raise SystemExit(
            "HSRLAB_TUNING_PATCH must point at the patch the checkpoint was trained with."
        )

    spec = importlib.util.spec_from_file_location("hsrlab_evaluate", EVALUATOR)
    assert spec is not None and spec.loader is not None
    evaluator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = evaluator
    # Executing the module parses the CLI and launches the simulator, exactly as running the
    # script does; `main()` is guarded by `__name__ == "__main__"` and does not run.
    spec.loader.exec_module(evaluator)

    # Absolute, not relative: this file is executed as a script, not imported as part of the
    # package (hsrlab.sh puts source/hsrlab on PYTHONPATH).
    from hsrlab.tuning.env_cfg import register_tuning_tasks

    register_tuning_tasks()

    code = evaluator.main()
    evaluator.simulation_app.close()
    return code


if __name__ == "__main__":
    sys.exit(main())

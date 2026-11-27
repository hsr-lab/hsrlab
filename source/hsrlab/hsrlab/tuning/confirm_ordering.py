# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Confirm a tuned configuration's reward ordering IN SIMULATION, with the project's own validator.

This runs internal file validate_release_curriculum.py (not released) unmodified -- its measurement,
its thresholds, its exit code -- against ``HSR-PickPlace-Tuned-ReleaseCurriculum-v0``.
It exists only because that script registers tasks with ``import hsrlab``, which does
not know about the tuning package; loading it as a module runs its argument parsing
and app launch but not its ``main()``, so the tuned ids can be registered in between.
Nothing of the validation logic is duplicated here.

    HSRLAB_TUNING_PATCH=outputs/reward_tuning/<study>/best_patch.json \\
        ./hsrlab.sh -p source/hsrlab/hsrlab/tuning/confirm_ordering.py \\
        --task HSR-PickPlace-Tuned-ReleaseCurriculum-v0 --num_envs 64 \\
        --out outputs/reward_tuning/<study>/ordering.json

Exits 0 only if releasing on the target pays more per second than holding it there,
from the recorded placed states, under the tuned weights. Run on the best trial only:
it costs an Isaac start-up, which per trial would roughly double the study.
"""

from __future__ import annotations

import importlib.util
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
VALIDATOR = os.path.join(REPO, "scripts", "validate_release_curriculum.py")


def main() -> int:
    if "--task" not in sys.argv:
        sys.argv += ["--task", "HSR-PickPlace-Tuned-ReleaseCurriculum-v0"]
    if not os.environ.get("HSRLAB_TUNING_PATCH"):
        raise SystemExit("HSRLAB_TUNING_PATCH must point at the patch JSON to confirm.")

    spec = importlib.util.spec_from_file_location("hsrlab_validate_release_curriculum", VALIDATOR)
    assert spec is not None and spec.loader is not None
    validator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = validator
    # Executing the module parses the CLI and launches the simulator, exactly as running
    # the script does; `main()` is guarded by `__name__ == "__main__"` and does not run.
    spec.loader.exec_module(validator)

    # Absolute, not relative: this file is executed as a script, not imported as part
    # of the package (hsrlab.sh puts source/hsrlab on PYTHONPATH).
    from hsrlab.tuning.env_cfg import register_tuning_tasks

    register_tuning_tasks()

    code = validator.main()
    validator.simulation_app.close()
    return code


if __name__ == "__main__":
    sys.exit(main())

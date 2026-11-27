# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Model auditor: is this HSR model what it claims to be? (v0.2-dev, EXPERIMENTAL)

    ./hsrlab.sh -p scripts/audit_robot.py --robot benchmark                 # level physical (default)
    ./hsrlab.sh -p scripts/audit_robot.py --robot physical --level strict --json out.json
    ./hsrlab.sh -p scripts/audit_robot.py --robot HSR-Grasp-G5-HSRC-Play-v0 --level basic
    ./hsrlab.sh -p scripts/audit_robot.py --robot benchmark --config-only   # no simulator

``--robot``: ``benchmark`` (benchmark-v0 -> HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0), ``physical``
(physical-v1 -> HSR-PickPlace-Physical-Play-v1) or any registered task id.

Two layers: CONFIG (the env cfg, no sim) and BUILT (the PhysX articulation read back, num_envs <= 4).
Levels: ``basic`` = structural FAILs only; ``physical`` (default) = HSR physical checks FAIL (N45
class), abstractions WARN; ``strict`` = known unresolved physical-fidelity gaps FAIL too.
Exit code 1 iff any FAIL at the chosen level. See internal note model_auditor.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--robot", default="benchmark", help="benchmark | physical | <task id>")
parser.add_argument("--level", default="physical", choices=("basic", "physical", "strict"))
parser.add_argument("--json", default=None, help="write a machine-readable report here")
parser.add_argument("--num_envs", type=int, default=1, help="1-4; the built layer reads env 0")
parser.add_argument("--config-only", action="store_true", help="skip the built layer (no simulator)")

if "--config-only" in sys.argv:
    args = parser.parse_args()
    simulation_app = None
else:
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    simulation_app = AppLauncher(vars(args)).app


def main() -> int:
    from hsrlab.audit.auditor import resolve_task, run_config_only, run_full

    task = resolve_task(args.robot)
    try:
        rep = (run_config_only(task, args.level) if args.config_only
               else run_full(task, args.level, args.num_envs))
    except KeyError:
        print(f"audit_robot: task id {task!r} is not registered"
              + (" (the Physical-v1 ids are not built yet?)" if args.robot == "physical" else ""), file=sys.stderr)
        return 2
    print(rep.render(args.level))
    if args.json:
        data = rep.to_json(args.level)
        if getattr(rep, "built", None):
            data["built"] = rep.built
        import json

        with open(args.json, "w") as fh:
            json.dump(data, fh, indent=2, default=str)
            fh.write("\n")
        print(f"json -> {args.json}")
    return rep.exit_code(args.level)


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        import traceback

        traceback.print_exc()
        code = 2
    sys.stdout.flush()
    if simulation_app is not None:
        simulation_app.close(exit_code=code)
    sys.exit(code)

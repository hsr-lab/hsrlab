#!/usr/bin/env python3
# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Replay a trained HSRLab policy.

    python scripts/play.py --task HSR-Reach-Play-v0 --checkpoint logs/rsl_rl/hsr_reach/<run>/model_999.pt
    python scripts/play.py --task HSR-Reach-Play-v0 --viz kit      # with a viewer

Arguments are forwarded verbatim to Isaac Lab's play entry point.
"""

import sys

from _launcher import run

if __name__ == "__main__":
    sys.exit(run("play", sys.argv[1:]))

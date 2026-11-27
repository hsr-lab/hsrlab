#!/usr/bin/env bash
# ============================================================================
# hsrlab.sh -- run an HSRLab script against this machine's Isaac Lab install
# ============================================================================
# Wraps Isaac Lab's own `isaaclab.sh` and supplies the three things it needs on
# this host but does not infer for itself:
#
#   1. ISAACLAB_PATH -- the Isaac Lab checkout that owns the virtualenv. Note
#      this is NOT the same directory as the isaaclab *source* tree: the venv
#      lives in IsaacLab-3.0.0-beta2/, while its editable installs resolve to
#      mobileBot/IsaacLab/source/. Pointing at the source tree makes
#      isaaclab.sh fall back to /usr/bin/python3 and fail on `lazy_loader`.
#
#   2. VIRTUAL_ENV -- isaaclab.sh picks its interpreter from $VIRTUAL_ENV,
#      $CONDA_PREFIX, or $ISAACLAB_PATH/env_isaaclab in that order. Setting it
#      explicitly makes the choice deterministic regardless of the caller's
#      shell state.
#
#   3. LD_PRELOAD=<libgomp> -- required on this aarch64 host. Isaac Lab prints
#      the very same instruction and exits 1 without it. Isaac Sim's startup
#      check does a literal string match on the path, so the "/lib/..." form is
#      tried before the equivalent "/usr/lib/..." one (same file via symlink).
#
# Usage:
#   ./hsrlab.sh -p scripts/setup_hsr_assets.py
#   ./hsrlab.sh -p scripts/validate_robot.py
#   ./hsrlab.sh train --rl_library rsl_rl --task HSR-Reach-v0 ...
#
# Override the install with:  ISAACLAB_PATH=/other/checkout ./hsrlab.sh ...
# ============================================================================
set -euo pipefail

HSRLAB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/Projects/IsaacLab-3.0.0-beta2}"

if [ ! -x "$ISAACLAB_PATH/isaaclab.sh" ]; then
  echo "hsrlab.sh: no isaaclab.sh at ISAACLAB_PATH=$ISAACLAB_PATH" >&2
  exit 1
fi
if [ ! -x "$ISAACLAB_PATH/env_isaaclab/bin/python" ]; then
  echo "hsrlab.sh: no virtualenv at $ISAACLAB_PATH/env_isaaclab" >&2
  exit 1
fi
export VIRTUAL_ENV="$ISAACLAB_PATH/env_isaaclab"

for cand in \
  /lib/aarch64-linux-gnu/libgomp.so.1 \
  /lib/x86_64-linux-gnu/libgomp.so.1 \
  /usr/lib/aarch64-linux-gnu/libgomp.so.1 \
  /usr/lib/x86_64-linux-gnu/libgomp.so.1; do
  if [ -f "$cand" ]; then
    case ":${LD_PRELOAD:-}:" in
      *":$cand:"*) : ;;
      *) export LD_PRELOAD="$cand${LD_PRELOAD:+:$LD_PRELOAD}" ;;
    esac
    break
  fi
done

# Let scripts import `hsrlab` from the source tree without a pip install.
export PYTHONPATH="$HSRLAB_ROOT/source/hsrlab${PYTHONPATH:+:$PYTHONPATH}"

cd "$HSRLAB_ROOT"
exec "$ISAACLAB_PATH/isaaclab.sh" "$@"

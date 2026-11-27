#!/usr/bin/env bash
# ============================================================================
# run_all.sh -- run the HSRLab test suite
# ============================================================================
# Each test MODULE runs in its own process, on purpose.
#
# Isaac Sim permits exactly one SimulationContext per process. tests/
# test_hsr_robot.py builds one directly and tests/test_reach_env.py builds one
# through gym.make, so running them in a single pytest session makes whichever
# comes second fail with "Simulation context already exists. Cannot create a
# new one." -- and take the rest of that module with it.
#
# This is the same reason scripts/benchmark.py spawns a subprocess per
# configuration. It is a property of the simulator, not of the tests.
#
# Usage:  ./tests/run_all.sh [extra pytest args...]
# ============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOG_DIR="$(mktemp -d)"
trap 'rm -rf "$LOG_DIR"' EXIT

# Modules that need no Isaac come first, so a packaging or launcher regression fails fast.
MODULES=(tests/test_repo_integrity.py tests/test_launcher.py tests/test_base_kinematics.py tests/test_base_spec.py \
         tests/test_hsr_c.py tests/test_v1_frozen.py tests/test_task_configs.py tests/test_hsrc_variants.py \
         tests/test_b2c_window.py tests/test_b2d_hybrids.py tests/test_hsrc_v2.py tests/test_physical_limits_v1.py \
         tests/test_paper_protocol.py tests/test_provenance.py tests/test_discrete_gripper_distribution.py tests/test_stability_guards.py \
         tests/test_urdf_patch.py tests/test_baseline_consistency.py tests/test_sim2real_interface.py tests/test_sim2real_safety.py \
         tests/test_sim2real_hardware_bridge.py tests/test_sim2real_hsrb_jtc.py tests/test_physical_provenance.py tests/test_physical_v1_profile.py \
         tests/test_time_aware_pickplace.py tests/test_relative_action.py tests/test_transport_audit.py tests/test_relact_compare.py \
         tests/test_grasp_diagnostic.py tests/test_contact_chatter.py tests/test_audit_rules.py tests/test_policy_compatibility.py \
         tests/test_n32.py tests/test_physical_v1_1.py tests/test_link_safety_cost.py tests/test_lsc_analysis.py \
         tests/test_time_aware_reach.py tests/test_time_aware_grasp.py tests/test_public_registry.py tests/test_cli.py \
         tests/test_perturbations.py tests/test_task_checks.py tests/test_velocity_fd.py tests/test_diag_grip.py \
         tests/test_profile_identities.py tests/test_command_path.py tests/test_candidate_lineage.py tests/test_bench_core.py \
         tests/test_bench_families.py tests/test_bench_geometry.py tests/test_bench_metrics.py tests/test_bench_validate.py \
         tests/test_bench_reach.py tests/test_bench_grasp.py tests/test_hsr_robot.py tests/test_reach_env.py \
         tests/test_hsrb_calibrated_arm_v1.py)
# tests/tasks/, tests/calibration/ and tests/mujoco/ are collected by glob.
while IFS= read -r m; do MODULES+=("$m"); done < <(find tests/tasks tests/calibration tests/mujoco -name 'test_*.py' 2>/dev/null | sort)
STATUS=0

# Deselected by node id, with the reason (none in this release).
DESELECT=()

for module in "${MODULES[@]}"; do
  if [ ! -f "$module" ]; then echo ""; echo "=== $module === missing, skipped"; continue; fi
  log="$LOG_DIR/$(basename "$module").log"
  echo ""
  echo "=== $module ==="
  desel=()
  for d in "${DESELECT[@]}"; do [ "${d%%::*}" = "$module" ] && desel+=(--deselect "$d"); done
  ./hsrlab.sh -p -m pytest "$module" -q --no-header -rf "${desel[@]}" > "$log" 2>&1
  rc=$?
  grep -avE '^\[[0-9.]+s\]|^2026-|^\|' "$log" | grep -aE '^(FAILED|ERROR)|passed|failed|error' | tail -8
  # A module whose tests all skip with a stated reason (e.g. no git checkout) exits 5; that is not a failure.
  if [ "$rc" -eq 5 ] && grep -aqE '^[0-9]+ skipped' "$log"; then
    grep -aE '^SKIPPED|skipped' "$log" | tail -2
    rc=0
  fi
  if [ "$rc" -ne 0 ]; then
    STATUS=1
    echo "  --- full log ---"
    grep -avE '^\[[0-9.]+s\]|^2026-|^\|' "$log" | tail -40
  fi
done

echo ""
if [ "$STATUS" -ne 0 ]; then
  echo "RESULT: FAILED"
else
  echo "RESULT: all modules passed"
fi
exit "$STATUS"

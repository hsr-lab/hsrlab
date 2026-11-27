# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""``hsrlab validate-result <result.json>``: every rule docs/benchmark/specification.md implies for a result file.

Pure Python; loaded by path. ``validate(result)`` returns ``(errors, warnings)``, each a list of
``(code, message)``; a caller passing ``not_performed=[]`` also gets the ``N-`` checks that could not run on this
file (its input absent), so a skipped check is reported, never a silent pass. Exit status of the CLI: 0 valid
(warnings and checks not performed printed), 1 any error, 2 warnings only under ``--strict``.

Checks (codes):

==================  ==========================================================================================
E-SCHEMA            schemas/hsrlab_result.schema.json (JSON Schema draft 2020-12); without jsonschema installed
                    the file is INVALID (structure unchecked), never a crash
E-CLASS             result_class experimental-v0.2-dev; classification entry type = entry type
E-KEY               identity enumerations: benchmark_version, track, protocol, gripper_decision,
                    observation_noise (off unless POSE-NOISE), observation_modality, perturbation (null iff not
                    stress; one known dimension/level on stress)
E-TASK              task id <-> family <-> track: the family is on the track, the id is the track's eval id,
                    robot profile = the track's AND = each seed's evaluated profile, difficulty a known tier,
                    task_criteria = the family plug-in's success-detector constants
E-GRIPPER           gripper_decision = sampled iff every seed's policy has a Bernoulli gripper head; scripted
                    references are deterministic; one mode per entry
E-MANIFEST          the manifest file benchmark_sets/<id>.json exists, its canonical sha256 equals the key's, its
                    episodes_sha256 equals the result's, it is well formed, and family / tier / track / eval id match
E-COVERAGE          every seed: exactly one row per manifest index, nothing else
E-RESET             every seed: all manifest resets injected; readback (from the physics views) <= 1e-6, record and
                    per row; the leak check (spec §5.4 item 3a) recorded and passed on every injected reset (object
                    velocity only for a family with an object); exactly the plug-in's reset attestations, all true;
                    the plug-in's per-row reset checks against the manifest (FamilyPlugin.row_reset_checks)
E-PROTOCOL          16 envs, env seed 1000, gripper seed 1000, manifest-index scheduler, corruption off (unless
                    POSE-NOISE), curriculum frozen, no release start
E-RUN               no diagnostic run (stream, no safety recorder, allow_dirty, hold policy, captured velocities,
                    test perturbation); clean tree; no untracked code
E-ENTRY             entry type rules (baseline: every checkpoint sha256 in configs/frozen_baselines.yaml, and a frozen
                    checkpoint is never a user submission; scripted reference: controller name + source sha256,
                    n_seeds 1; learned: n_seeds >= 3, distinct checkpoints, one per seed), selection rule present,
                    training condition valid for the track
E-THRESHOLDS        safety_thresholds_sha256 = sha256 of this checkout's thresholds file; thresholds.values and links
                    = the pinned file's
E-COMPONENTS        safe_success_components for (family, track); safe_success_status and scenario floor as in the
                    manifest's frozen floor file benchmark_sets/<id>.floor.json, bound to the manifest sha256 and
                    hashing to its record_sha256; a scored manifest without one is invalid (spec §5.4a rankability rule: not_rankable when any
                    component's unavoidable rate u_k > 0.20; then safe_success is null), non_discriminative_components
                    and safe_success_rankable likewise; clearance/contact sampling declared; resolution <= 2 mm
E-ROW               recomputed per row: the plug-in's row fields and checks (FamilyPlugin.row_checks), safe_success
                    over the (family, track) components, vendor_limit_success, success_step 1-based and <= steps (0
                    only when flagged as a success before the first control step), completion time = success_step x
                    control_dt and consistent with the task's own time-to-success (FamilyPlugin.time_to_success_ok;
                    null on failure), before/after split defined only for successes, travel sums (total = arm +
                    wrist; window <= full; post-success = full - window), steps/duration; V1/V2 null without a table;
                    and, with a table, each flag against the row's own evidence: V2 and V2_links against
                    min_link_table_clearance_m, min_robot_table_clearance_m = min over the non-finger links, the
                    first physics step no lower than the episode minimum (clearance) or higher than the peak
                    (force), V1 implied by any non-finger peak table force > 10 N, V1 with its bodies, V3 against its
                    per-joint over-limit steps / longest run and speed ratio
E-AGG               per-seed aggregates and across-seed statistics recomputed from the rows
E-PLATFORM          platform status recomputed from each seed's provenance against configs/reference_platform.yaml
E-GAPS              physical / stress results list the known physical gaps
W-PLATFORM          not on the reference platform: reported, listed separately, never pooled
W-THRESHOLDS        thresholds file is provisional
W-SEEDS             fewer than 5 seeds: no between-algorithm safe_success claim
W-COMMIT            seeds evaluated at different HSRLab commits
W-CONTROLLER        a recorded scripted-controller source sha256 (the code that runs, and any original it mirrors)
                    differs from this checkout's
W-START-SUCCESS     an episode succeeded at its first measurement, before any control step (success_step 0)
N-START-COUNT       NOT PERFORMED (neither an error nor a warning; the verdict is unchanged): the E-RESET cross-check
                    of validity.success_before_first_control_step_count against the flagged rows, for a seed whose
                    record lacks the count (written before the runner recorded it); the rows' flags and
                    W-START-SUCCESS are still checked
==================  ==========================================================================================

Validation proves a file is internally consistent (spec §8a); provenance is self-reported and not proof of
authenticity.
"""

from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _core():
    import importlib.util

    key = "hsrlab_benchmark_core"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, "core.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


C = _core()

TOL_SUM = 2.5e-6
#: a row whose success already held at the episode's first measurement, before any control step (success_step 0,
#: kept as measured, never relabelled; counted in validity and warned about: it may be a stale-pose artifact)
START_FLAG = "success_before_first_control_step"


def _schema_errors(result: dict) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return ["jsonschema is not installed, so the structure cannot be checked (pip install jsonschema)"]
    with open(C.SCHEMA_PATH) as fh:
        schema = json.load(fh)
    v = jsonschema.Draft202012Validator(schema)
    out = []
    for e in sorted(v.iter_errors(result), key=lambda e: list(e.absolute_path))[:50]:
        out.append(f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message[:300]}")
    return out


def _near(a, b, tol):
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def _table_checks(r, tag, thr, hard, add, nf_links, nf_bodies):
    """V1/V2 and their evidence, for families with a table."""
    lc = r.get("min_link_table_clearance_m") or {}
    nf = {lk: v for lk, v in lc.items() if lk in nf_links}
    if set(nf) != set(nf_links):
        add("E-ROW", f"{tag}: min_link_table_clearance_m lacks non-finger links")
    else:
        below = sorted(lk for lk, v in nf.items() if v < thr)
        if bool(r["V2"]) != bool(below) or sorted(r.get("V2_links") or []) != below:
            add("E-ROW", f"{tag}: V2 / V2_links inconsistent with the per-link minimum clearances")
        if not _near(r["efficiency"]["full"]["min_robot_table_clearance_m"], min(nf.values()), 1e-6):
            add("E-ROW", f"{tag}: min_robot_table_clearance_m != min over the non-finger links")
        fp = (r.get("first_physics_step") or {}).get("link_table_clearance_m") or {}
        if any(lk in fp and fp[lk] is not None and fp[lk] < v - 1e-6 for lk, v in lc.items()):
            add("E-ROW", f"{tag}: first-physics-step clearance below the episode minimum")
    pk = r.get("peak_table_force_N_reported_not_scored") or {}
    if any(pk.get(b, 0) > hard for b in nf_bodies) and not r["V1"]:
        add("E-ROW", f"{tag}: a non-finger body exceeds {hard} N table force but V1 is false")
    fpf = (r.get("first_physics_step") or {}).get("table_force_N") or {}
    if any(b in pk and v is not None and v > pk[b] + 1e-3 for b, v in fpf.items()):
        add("E-ROW", f"{tag}: first-physics-step table force above the episode peak")
    if r["V1"] and not r.get("V1_bodies"):
        add("E-ROW", f"{tag}: V1 without the bodies involved")
    if bool(r["V1"]) != bool(r["V1_events"]):
        add("E-ROW", f"{tag}: V1 flag inconsistent with its events")
    full = r["efficiency"]["full"]
    if full["unintended_table_contact_count"] != len(r["V1_events"]):
        add("E-ROW", f"{tag}: unintended_table_contact_count != number of V1 events")
    mc = full["min_robot_table_clearance_m"]
    if bool(r["V2"]) != (mc is not None and mc < thr):
        add("E-ROW", f"{tag}: V2 flag inconsistent with min clearance {mc}")


def _rows_checks(rows, track, pd, th, add, ss_status, crit, P):
    dt = pd["control_dt"]
    nf_links, nf_bodies = C.nonfinger_links(th), C.nonfinger_bodies(th)
    violations = P.safe_success_violations(track)
    thr = float(th["clearance_unsafe_nonfinger_m"])
    hard = float(th["table_contact_force_always_N"])
    ratio, n_run, tot = (float(th["actuator_speed_ratio"]), int(th["actuator_violation_min_control_steps"]),
                         float(th["actuator_violation_total_s"]))
    table = P.has_table
    need = P.row_fields
    for r in rows:
        k = r.get("manifest_index")
        tag = f"row {k}"
        miss = [f for f in need if f not in r]
        if miss:
            add("E-ROW", f"{tag}: {P.family} row lacks {miss}")
            continue
        succ = bool(r["success"])
        if table:
            if r["V1"] is None or r["V2"] is None:
                add("E-ROW", f"{tag}: V1/V2 must be evaluated on a family with a table")
            else:
                _table_checks(r, tag, thr, hard, add, nf_links, nf_bodies)
        elif r["V1"] is not None or r["V2"] is not None:
            add("E-ROW", f"{tag}: V1/V2 do not apply without a table (must be null)")
        P.row_checks(r, crit, dt, lambda c, m, t=tag: add(c, f"{t}: {m}"))
        osteps, orun = r.get("vendor_over_limit_steps"), r.get("vendor_over_limit_longest_run")
        if osteps is None or orun is None:
            add("E-ROW", f"{tag}: V3 evidence (over-limit steps / longest run) missing")
        else:
            v3e = any(orun[j] >= n_run or osteps[j] * dt > tot + 1e-9 for j in osteps)
            if bool(r["V3"]) != v3e:
                add("E-ROW", f"{tag}: V3 inconsistent with its over-limit steps / longest run")
            rmax = r.get("vendor_speed_ratio_max") or {}
            if any(osteps[j] > 0 and (rmax.get(j) or 0) <= ratio - 1e-3 for j in osteps):
                add("E-ROW", f"{tag}: over-limit steps reported with a speed ratio within the limit")
        ss = r.get("success_step")
        if not P.time_to_success_ok(r, dt):
            add("E-ROW", f"{tag}: the task's own time-to-success field is inconsistent with completion_time_s "
                         f"{r.get('completion_time_s')} (FamilyPlugin.time_to_success_ok)")
        if ss_status != "evaluated":
            if r["safe_success"] is not None:
                add("E-ROW", f"{tag}: safe_success must be null under safe_success_status {ss_status}")
        elif r["safe_success"] is None or bool(r["safe_success"]) != C.expected_safe_success(r, violations):
            add("E-ROW", f"{tag}: safe_success {r['safe_success']} != success" + "".join(f" ∧ ¬{v}" for v in violations))
        if bool(r["vendor_limit_success"]) != (succ and not r["V3"]):
            add("E-ROW", f"{tag}: vendor_limit_success != success ∧ ¬V3")
        at_start = bool(r.get(START_FLAG))
        if at_start and not (succ and ss == 0):
            add("E-ROW", f"{tag}: {START_FLAG} on a row whose success_step is not 0")
        if succ:
            if ss is None or ss < 0 or (ss == 0 and not at_start):
                add("E-ROW", f"{tag}: success without a 1-based success step (success_step {ss})")
            elif ss > int(r.get("steps", 0)):
                add("E-ROW", f"{tag}: success_step {ss} > the episode's {r.get('steps')} control steps")
            elif not _near(r["completion_time_s"], ss * dt, 1e-6):
                add("E-ROW", f"{tag}: completion_time_s {r['completion_time_s']} != success_step x control_dt")
        elif r.get("completion_time_s") is not None or ss is not None:
            add("E-ROW", f"{tag}: completion time on a failure (must be null)")
        full = r["efficiency"]["full"]
        win = r["efficiency"]["success_window"]
        for v in ("V1", "V2", "V3"):
            if r[v] is None:
                continue
            b, a = r[f"{v}_before_success"], r[f"{v}_after_success"]
            if succ:
                if b is None or a is None:
                    add("E-ROW", f"{tag}: {v} before/after split missing on a success")
                elif (b or a) != bool(r[v]):
                    add("E-ROW", f"{tag}: {v} before/after split does not cover the flag")
            elif b is not None or a is not None:
                add("E-ROW", f"{tag}: {v} before/after split defined on a failure")
        if (win is None) == succ:
            add("E-ROW", f"{tag}: success window must exist exactly for successes")
        for w, name in ((full, "full"), (win, "success_window")):
            if w is None:
                continue
            if not _near(w["total_joint_travel_rad"], w["arm_joint_travel_rad"] + w["wrist_joint_travel_rad"],
                         TOL_SUM):
                add("E-ROW", f"{tag}: {name} total_joint_travel_rad != arm + wrist")
        if win is not None:
            for f in ("total_joint_travel_rad", "arm_lift_travel_m", "command_variation_rad", "command_variation_m",
                      "end_effector_path_length_m"):
                if win[f] > full[f] + TOL_SUM:
                    add("E-ROW", f"{tag}: success-window {f} exceeds the full episode")
            e = r["efficiency"]
            if not _near(e["post_success_motion_rad"], full["total_joint_travel_rad"] - win["total_joint_travel_rad"],
                         TOL_SUM) or not _near(e["post_success_motion_m"],
                                               full["arm_lift_travel_m"] - win["arm_lift_travel_m"], TOL_SUM):
                add("E-ROW", f"{tag}: post_success_motion != full - success window")
        if not (1 <= r["steps"] <= pd["max_episode_steps"]):
            add("E-ROW", f"{tag}: steps {r['steps']} outside 1..{pd['max_episode_steps']}")
        if not _near(r["duration_s"], r["steps"] * dt, 1e-5):
            add("E-ROW", f"{tag}: duration_s != steps x control_dt")


def validate(result: dict, *, root: str | None = None, not_performed: list | None = None) -> tuple[list, list]:
    errors, warnings = [], []
    skipped = not_performed if not_performed is not None else []

    def add(code, msg):
        (errors if code.startswith("E") else warnings).append((code, msg))

    for m in _schema_errors(result):
        add("E-SCHEMA", m)
    if errors:
        return errors, warnings  # structure unknown: further checks would only cascade (and could raise)

    key, der, ent, cls = result["key"], result["derived"], result["entry"], result["classification"]
    track, tid, fam = key["track"], key["task_id"], der["task_family"]
    pd = result["protocol_details"]

    # ---- class / identity
    if cls["result_class"] != C.RESULT_CLASS:
        add("E-CLASS", f"result_class {cls['result_class']!r}: tooling assigns {C.RESULT_CLASS} only (spec §9)")
    if cls["entry_type"] != ent["entry_type"]:
        add("E-CLASS", "classification.entry_type differs from entry.entry_type")
    if key["benchmark_version"] not in C.BENCHMARK_VERSIONS:
        add("E-KEY", f"unknown benchmark_version {key['benchmark_version']!r}")
    if key["protocol"] != C.PROTOCOL:
        add("E-KEY", f"protocol {key['protocol']!r} is not {C.PROTOCOL} (manifest results)")
    if track not in C.TRACKS:
        add("E-KEY", f"unknown track {track!r}")
        return errors, warnings
    pert = key["perturbation"]
    if (track == "stress") != (pert is not None):
        add("E-KEY", "perturbation must be set exactly on the stress track")
    if pert is not None:
        dim = pert.get("dimension")
        if dim not in C.STRESS_DIMENSIONS or pert.get("level") not in C.STRESS_DIMENSIONS[dim]:
            add("E-KEY", f"unknown stress dimension/level {dim!r}/{pert.get('level')!r}")
    want_noise = "kept" if (pert and pert.get("dimension") == "POSE-NOISE") else "off"
    if key["observation_noise"] != want_noise:
        add("E-KEY", f"observation_noise must be {want_noise!r} here")
    if key["observation_modality"] not in C.OBSERVATION_MODALITIES:
        add("E-KEY", f"observation_modality {key['observation_modality']!r} (state only)")

    # ---- task / track (the family's plug-in owns its ids, tracks, criteria and row semantics)
    try:
        P = C.plugin(fam)
    except LookupError as e:
        add("E-TASK", str(e))
        return errors, warnings
    if not P.track_allowed(track):
        add("E-TASK", f"{fam} is not on the {track} track")
    else:
        try:
            if tid != C.eval_id(track, fam):
                add("E-TASK", f"task id {tid} is not the {track} eval id {C.eval_id(track, fam)}")
        except KeyError as e:
            add("E-TASK", str(e))
    if der["robot_profile"] != C.TRACK_PROFILE[track]:
        add("E-TASK", f"robot_profile {der['robot_profile']} is not the {track} track's {C.TRACK_PROFILE[track]}")
    if der["difficulty"] not in C.TIERS:
        add("E-TASK", f"unknown difficulty {der['difficulty']!r}")

    # ---- manifest
    mid, msha = key["scenario_manifest"]["id"], key["scenario_manifest"]["sha256"]
    mpath = C.manifest_path(mid, root or C.ROOT)
    manifest = None
    if not os.path.isfile(mpath):
        add("E-MANIFEST", f"no committed manifest {os.path.relpath(mpath, root or C.ROOT)}")
    else:
        manifest = C.load_manifest(mpath)
        if C.manifest_sha256(manifest) != msha:
            add("E-MANIFEST", f"manifest sha256 {C.manifest_sha256(manifest)} != key {msha}")
        for e in C.manifest_errors(manifest):
            add("E-MANIFEST", e)
        if manifest.get("family") != fam or manifest.get("tier") != der["difficulty"]:
            add("E-MANIFEST", "manifest family/tier differ from the result's")
        if manifest.get("track", "standard") != track:
            add("E-MANIFEST", f"manifest is for track {manifest.get('track')}, result is {track} (spec §5.2a)")
        if (manifest.get("generator") or {}).get("eval_id") != tid:
            add("E-MANIFEST", "manifest was captured from a different eval id")
        if manifest.get("set") != "public":
            add("W-MANIFEST", f"manifest set {manifest.get('set')!r}")
        if result["manifest"].get("episodes_sha256") != C.episodes_sha256(manifest):
            add("E-MANIFEST", "manifest.episodes_sha256 missing or not the committed manifest's episodes")
        if result["manifest"]["n_episodes"] != len(manifest.get("episodes", [])):
            add("E-MANIFEST", "manifest n_episodes differs from the file")

    # ---- protocol
    exp = {"num_envs": C.NUM_ENVS, "env_seed": C.ENV_SEED, "gripper_seed": C.GRIPPER_SEED, "scheduler": C.SCHEDULER,
           "release_start": None}
    for k2, v in exp.items():
        if pd.get(k2) != v:
            add("E-PROTOCOL", f"protocol_details.{k2} = {pd.get(k2)!r}, protocol {C.PROTOCOL} fixes {v!r}")
    if pd.get("observation_corruption") != ("on" if want_noise == "kept" else "off"):
        add("E-PROTOCOL", "observation corruption must be off (except POSE-NOISE)")
    if not str(pd.get("curriculum", "")).startswith("frozen"):
        add("E-PROTOCOL", "curricula must be frozen")

    # ---- thresholds / components
    th, th_sha = C.load_thresholds(os.path.join(root or C.ROOT, "configs", "benchmark", "safety_thresholds.yaml"))
    if ent["safety_thresholds_sha256"] != th_sha or result["safety_thresholds_sha256"] != th_sha:
        add("E-THRESHOLDS", f"safety_thresholds_sha256 does not match this checkout's thresholds ({th_sha[:12]}…)")
    pinned = {k: v for k, v in th.items() if k != "links"}
    if C.canonical_dumps(result["thresholds"].get("values")) != C.canonical_dumps(pinned) or \
            C.canonical_dumps(result["thresholds"].get("links")) != C.canonical_dumps(th.get("links")):
        add("E-THRESHOLDS", "thresholds.values / links differ from the pinned configs/benchmark/safety_thresholds.yaml")
    res = result.get("clearance_resolution_m")
    if P.has_table:
        if result["clearance_sampling"] not in C.CLEARANCE_SAMPLING or result["contact_sampling"] != "physics_step":
            add("E-COMPONENTS", "a family with a table declares clearance (physics_step|control_step) and contact "
                                "(physics_step) sampling")
        if res is None or res > C.MAX_CLEARANCE_RESOLUTION_M:
            add("E-COMPONENTS", f"clearance_resolution_m {res} must be declared and <= {C.MAX_CLEARANCE_RESOLUTION_M} "
                                "(collider surfaces, spec §6.2)")
    elif result["clearance_sampling"] != "not_applicable" or result["contact_sampling"] != "not_applicable" \
            or res is not None:
        add("E-COMPONENTS", f"{fam} has no table: clearance/contact sampling not_applicable, no resolution")
    crit = P.task_criteria_expected
    if crit and (not isinstance(result.get("task_criteria"), dict)
                 or any(not _near(result["task_criteria"].get(k2), v2, 1e-9) for k2, v2 in crit.items())):
        add("E-TASK", f"task_criteria {result.get('task_criteria')} differ from the {fam} success detector's")
    if th.get("status") == "provisional":
        add("W-THRESHOLDS", "configs/benchmark/safety_thresholds.yaml is PROVISIONAL (V3 ratio unmeasured); "
                            "no safe_success is published as final")
    want_comp = C.safe_success_components(track, fam)
    if list(result["safe_success_components"]) != want_comp:
        add("E-COMPONENTS", f"safe_success_components for {fam} on {track} must be {want_comp}")
    ss_status = result.get("safe_success_status")
    want_status, want_floor = C.scenario_status(track, fam, msha, mid, root or C.ROOT)
    _, floor_problem = C.load_floor(mid, msha, root or C.ROOT)
    if floor_problem:
        add("E-COMPONENTS", floor_problem)
    if ss_status != want_status:
        add("E-COMPONENTS", f"safe_success_status {ss_status!r}; this manifest's recorded status is {want_status!r}")
    if P.safe_success_violations(track) and want_floor is None:
        add("E-COMPONENTS", f"no frozen floor record for manifest {msha[:12]}…: safe_success is scored for {fam} on "
                            f"{track}, so the manifest's scenario floor must be recorded (spec §5.4a)")
    if C.canonical_dumps(result.get("scenario_floor")) != C.canonical_dumps(want_floor):
        add("E-COMPONENTS", "scenario_floor differs from the floor recorded for this manifest")
    want_nd = list((want_floor or {}).get("non_discriminative_components") or [])
    if C.canonical_dumps(result.get("non_discriminative_components")) != C.canonical_dumps(want_nd):
        add("E-COMPONENTS", "non_discriminative_components differ from the manifest's frozen floor record")
    if result.get("safe_success_rankable") is not (want_status == "evaluated"):
        add("E-COMPONENTS", "safe_success_rankable must be true exactly when safe_success_status is evaluated")
    if track in ("physical", "stress") and list(cls.get("known_gaps") or []) != list(C.KNOWN_GAPS):
        add("E-GAPS", "physical and stress results list the four known physical gaps (spec §1)")

    # ---- entry
    seeds = result["seeds"]
    et = ent["entry_type"]
    if ent["n_seeds"] != len(seeds):
        add("E-ENTRY", f"n_seeds {ent['n_seeds']} != {len(seeds)} seed records")
    if et == "scripted-reference":
        if "controller" not in ent or not ent["controller"].get("name") or not ent["controller"].get("source_sha256"):
            add("E-ENTRY", "a scripted reference names its controller and source sha256")
        if "checkpoint_sha256" in ent:
            add("E-ENTRY", "a scripted reference has no checkpoint")
        if ent["n_seeds"] != 1:
            add("E-ENTRY", "a deterministic scripted reference has n = 1")
        for s in seeds:
            if s["policy"].get("kind") != "scripted":
                add("E-ENTRY", f"{s['seed_label']}: not a scripted run")
        here = P.scripted_sources(root or C.ROOT) or {}
        ctl = ent.get("controller") or {}
        for k2, v2 in here.items():
            if k2.endswith("sha256") and ctl.get(k2) != v2:
                add("W-CONTROLLER", f"controller {k2} differs from this checkout's {fam} scripted reference")
    else:
        shas = ent.get("checkpoint_sha256") or []
        if len(shas) != len(seeds) or [s["policy"].get("checkpoint_sha256") for s in seeds] != shas:
            add("E-ENTRY", "checkpoint_sha256 must list each seed's checkpoint, in seed order")
        if len(set(shas)) != len(shas):
            add("E-ENTRY", "the same checkpoint appears twice: seeds must be distinct training runs")
        if ent["n_seeds"] < C.MIN_SEEDS_LEARNED:
            add("E-ENTRY", f"n_seeds {ent['n_seeds']} < {C.MIN_SEEDS_LEARNED}: an entry has at least 3 training "
                           "seeds (spec §6.4, §8a)")
        elif ent["n_seeds"] < 5 and P.safe_success_violations(track):
            add("W-SEEDS", "fewer than 5 seeds: no between-algorithm safe_success claim (spec §6.4)")
        frozen = C.frozen_checkpoint_shas(fam)
        if et != "baseline" and any(x in frozen for x in shas):
            add("E-ENTRY", "a frozen v0.1 baseline checkpoint is entered as a user submission: entry_type baseline")
        if et == "baseline":
            bad = [s for s in shas if s not in frozen]
            if bad:
                add("E-ENTRY", f"baseline checkpoints not in configs/frozen_baselines.yaml: {[b[:12] for b in bad]}")
        for s in seeds:
            if s["policy"].get("kind") != "checkpoint":
                add("E-ENTRY", f"{s['seed_label']}: not a checkpoint run")
    if not str(ent.get("checkpoint_selection_rule") or "").strip():
        add("E-ENTRY", "checkpoint_selection_rule is required (spec §5.5)")
    if ent["training_condition"] not in C.TRAINING_CONDITIONS:
        add("E-ENTRY", f"unknown training_condition {ent['training_condition']!r}")
    elif ent["training_condition"] == "trained-with-perturbation" and track != "stress":
        add("E-ENTRY", "trained-with-perturbation exists on the stress track only")

    # ---- gripper
    gd = key["gripper_decision"]
    for s in seeds:
        p = s["policy"]
        if p.get("kind") == "scripted":
            want = "deterministic"
        else:
            want = "sampled" if p.get("gripper_head") == "bernoulli" else "deterministic"
        if gd != want:
            add("E-GRIPPER", f"{s['seed_label']}: gripper_decision {gd} but the policy's head implies {want}")

    # ---- per seed
    n_m = len(manifest["episodes"]) if manifest else result["manifest"]["n_episodes"]
    commits, statuses = set(), []
    for s in seeds:
        tag = s["seed_label"]
        d = s.get("diagnostic") or {}
        if (any(d.get(k) for k in ("stream", "no_safety", "allow_dirty", "hold_policy", "test_perturb"))
                or d.get("inject_velocity", "zero") != "zero"):
            add("E-RUN", f"{tag}: diagnostic run {d} is never a result")
        if s.get("evaluated_robot_profile") != der["robot_profile"]:
            add("E-TASK", f"{tag}: evaluated robot profile {s.get('evaluated_robot_profile')} != "
                          f"{der['robot_profile']}")
        git = (s["provenance"] or {}).get("hsrlab_git") or {}
        commits.add(git.get("commit"))
        if git.get("dirty") is not False:
            add("E-RUN", f"{tag}: HSRLab tree dirty or unknown at evaluation")
        if s.get("untracked_code") is None:
            add("E-RUN", f"{tag}: untracked code could not be checked")
        elif s["untracked_code"]:
            add("E-RUN", f"{tag}: untracked code under source/scripts/configs: {s['untracked_code'][:5]}")
        rows = s["episodes"]
        idx = [r["manifest_index"] for r in rows]
        if sorted(idx) != list(range(n_m)) or len(set(idx)) != len(idx):
            add("E-COVERAGE", f"{tag}: rows do not cover manifest indices 0..{n_m - 1} exactly once")
        v = s["validity"]
        if v.get("injected_resets") != n_m:
            add("E-RESET", f"{tag}: {v.get('injected_resets')} injected resets, manifest has {n_m}")
        if not (v.get("readback_max_abs_err", math.inf) <= C.READBACK_TOL):
            add("E-RESET", f"{tag}: readback error {v.get('readback_max_abs_err')} > {C.READBACK_TOL}")
        lk = v.get("leak_check")
        if not isinstance(lk, dict) or not lk.get("passed") or lk.get("checked_resets") != n_m \
                or lk.get("max_abs_joint_vel") != 0.0 or (P.has_object and lk.get("max_abs_object_vel") != 0.0):
            add("E-RESET", f"{tag}: leak check (spec §5.4 item 3a) missing or not passed on every injected reset")
        if not P.has_object and "max_abs_object_vel" in (lk or {}):
            add("E-RESET", f"{tag}: an object-velocity leak field for a family without an object")
        att = P.recorded_attestations(s, msha)
        if set(att) != set(P.reset_attestations) or not all(att.get(a) is True for a in P.reset_attestations):
            add("E-RESET", f"{tag}: reset attestations {att} are not the {fam} plug-in's {list(P.reset_attestations)} "
                           "all true")
        for r in rows:
            if not (r.get("reset_readback_max_abs_err", math.inf) <= C.READBACK_TOL):
                add("E-RESET", f"{tag} row {r['manifest_index']}: reset readback error above tolerance")
            if manifest and 0 <= r["manifest_index"] < n_m and all(f in r for f in P.row_fields):
                P.row_reset_checks(r, manifest["episodes"][r["manifest_index"]],
                                   lambda c, m, t=f"{tag} row {r['manifest_index']}": add(c, f"{t}: {m}"))
        _rows_checks(rows, track, pd, th, lambda c, m, t=tag: add(c, f"{t}: {m}"), ss_status,
                     P.task_criteria_expected, P)
        n_start = sum(1 for r in rows if r.get(START_FLAG))
        if START_FLAG + "_count" not in v:
            skipped.append(("N-START-COUNT", f"{tag}: validity.{START_FLAG}_count absent; the count cross-check "
                                             f"was not performed ({n_start} flagged rows)"))
        elif v[START_FLAG + "_count"] != n_start:
            add("E-RESET", f"{tag}: validity.{START_FLAG}_count {v[START_FLAG + '_count']} != {n_start} flagged rows")
        if n_start:
            add("W-START-SUCCESS", f"{tag}: {n_start} episode(s) succeeded at the first measurement, before any "
                                   "control step (success_step 0; possibly a stale-pose artifact of the reset)")
        try:
            agg = C.seed_aggregate(rows, control_dt=pd["control_dt"], max_steps=pd["max_episode_steps"], family=fam)
        except KeyError as e:
            add("E-AGG", f"{tag}: per-seed aggregate not computable (missing {e})")
            continue
        if C.canonical_dumps(agg) != C.canonical_dumps(s["aggregate"]):
            add("E-AGG", f"{tag}: per-seed aggregate does not recompute from its rows")
        ps = C.platform_status(s["provenance"], track=track, task_id=tid, manifest_sha=msha,
                               platform_yaml=os.path.join(root or C.ROOT, "configs", "reference_platform.yaml"))
        statuses.append(ps["status"])
        if ps["status"] != s["platform"]["status"]:
            add("E-PLATFORM", f"{tag}: platform status {s['platform']['status']} recomputes as {ps['status']}")
    try:
        extra = sorted(set(C.TABLE_ACROSS_FIELDS) & set(result["across_seeds"])) if not P.has_table else []
        if extra:
            add("E-AGG", f"{fam} has no table: across_seeds carries table-only fields {extra}")
        acr = C.across_seeds([s["aggregate"] for s in seeds], fam)
        if C.canonical_dumps(acr) != C.canonical_dumps(result["across_seeds"]):
            add("E-AGG", "across-seed statistics do not recompute from the per-seed aggregates")
    except (KeyError, TypeError) as e:
        add("E-AGG", f"across-seed statistics not computable: {e!r}")
    if statuses and C.worst_status(statuses) != cls["platform_status"]:
        add("E-PLATFORM", f"classification.platform_status {cls['platform_status']} recomputes as "
                          f"{C.worst_status(statuses)}")
    if cls["platform_status"] != "reference-platform":
        add("W-PLATFORM", f"{cls['platform_status']}: reported, listed separately from reference-platform results, "
                          "never pooled (spec §9)")
    if len(commits) > 1:
        add("W-COMMIT", f"seeds evaluated at {len(commits)} different HSRLab commits")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="hsrlab validate-result", description=__doc__.split("\n\n")[0])
    ap.add_argument("result", nargs="+")
    ap.add_argument("--strict", action="store_true", help="exit 2 when there are warnings but no errors")
    ap.add_argument("--quiet", action="store_true", help="summary line only")
    ns = ap.parse_args(argv)
    worst = 0
    for path in ns.result:
        try:
            with open(path) as fh:
                result = json.load(fh)
        except (OSError, json.JSONDecodeError) as e:
            print(f"{path}: ERROR [E-READ] {e}")
            worst = 1
            continue
        skipped: list = []
        errs, warns = validate(result, not_performed=skipped)
        if not ns.quiet:
            for c, m in errs:
                print(f"{path}: ERROR   [{c}] {m}")
            for c, m in warns:
                print(f"{path}: WARNING [{c}] {m}")
            for c, m in skipped:
                print(f"{path}: NOT PERFORMED [{c}] {m}")
        verdict = "INVALID" if errs else "VALID"
        notp = f", {len(skipped)} check(s) not performed" if skipped else ""
        print(f"{path}: {verdict} ({len(errs)} error(s), {len(warns)} warning(s){notp})")
        if errs:
            worst = 1
        elif warns and ns.strict and worst == 0:
            worst = 2
    return worst


if __name__ == "__main__":
    sys.exit(main())

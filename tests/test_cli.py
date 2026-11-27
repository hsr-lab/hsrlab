"""``bin/hsrlab`` argument mapping and ``scripts/hsrlab_benchmark.py`` judgement, without Isaac Sim.

Every test works on PLANS (what would run), never runs the simulator. Pure Python.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CLI = _load("hsrlab_cli_under_test", "source/hsrlab/hsrlab/cli.py")
BENCH = _load("hsrlab_benchmark_under_test", "scripts/hsrlab_benchmark.py")
R = CLI.R
LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"


def plan(*argv):
    return CLI.make_plan(list(argv))


def refused(*argv) -> int:
    with pytest.raises(SystemExit) as e:
        plan(*argv)
    return e.value.code


@pytest.fixture
def physical_registered(monkeypatch):
    """Pretend the Physical-v1 package is registered (it is built by another workstream)."""
    real = R.registered_ids()
    extra = [t for f in R.FAMILIES if R.physical_ids(f) for t in R.physical_ids(f)]
    monkeypatch.setattr(R, "registered_ids", lambda *a, **k: sorted(set(real) | set(extra)))


# --- benchmark fidelity: the existing scripts, unchanged ---------------------------------------

def test_train_benchmark_maps_family_to_the_canonical_training_id_and_passes_the_rest_through():
    p = plan("train", "--task", "reach", "--seed", "42", "--max_iterations", "5", "--num_envs", "16",
             "--headless", "--logger", "wandb")
    (cmd,) = p["commands"]
    assert cmd[1].endswith("scripts/train.py")
    assert cmd[2:] == ["--task", "HSR-Reach-v0", "--seed", "42", "--max_iterations", "5", "--num_envs", "16",
                       "--headless", "--logger", "wandb"]
    assert p["label"] is None


@pytest.mark.parametrize("family", R.FAMILIES)
def test_evaluate_benchmark_uses_the_standard_protocol_and_the_family_gripper_mode(family, tmp_path):
    ck = tmp_path / "model_1.pt"
    ck.write_bytes(b"x")
    (cmd,) = plan("evaluate", "--task", family, "--checkpoint", str(ck))["commands"]
    assert cmd[:3] == [CLI.HSRLAB_SH, "-p", os.path.join(CLI.SCRIPTS, "evaluate.py")]
    i = cmd.index("--task")
    assert cmd[i + 1] == R.benchmark_ids(family)[1]
    for flag, val in (("--episodes", "100"), ("--num_envs", "16"), ("--seed", "1000")):
        assert cmd[cmd.index(flag) + 1] == val
    assert ("--stochastic_gripper" in cmd) == (family in ("PickPlace", "MobilePickPlace"))
    assert "--protocol" not in cmd          # v0.1 protocol only when asked


def test_paper_protocol_only_when_requested_and_only_for_benchmark(tmp_path):
    ck = tmp_path / "m.pt"
    ck.write_bytes(b"x")
    (cmd,) = plan("evaluate", "--task", "Grasp", "--checkpoint", str(ck), "--protocol", "paper-v0.1")["commands"]
    assert cmd[cmd.index("--protocol") + 1] == "paper-v0.1"
    assert refused("evaluate", "--task", "Grasp", "--checkpoint", str(ck), "--fidelity", "physical",
                   "--protocol", "paper-v0.1") in (2, 3)


def test_non_standard_protocol_is_flagged(tmp_path):
    ck = tmp_path / "m.pt"
    ck.write_bytes(b"x")
    p = plan("evaluate", "--task", "Reach", "--checkpoint", str(ck), "--episodes", "10")
    assert any("NON-STANDARD" in n for n in p["notes"])


def test_play_benchmark_uses_the_play_id(tmp_path):
    ck = tmp_path / "m.pt"
    ck.write_bytes(b"x")
    (cmd,) = plan("play", "--task", "Navigation", "--checkpoint", str(ck), "--viz", "kit")["commands"]
    assert cmd[1].endswith("scripts/play.py")
    assert cmd[2:] == ["--task", "HSR-Navigation-Play-v0", "--checkpoint", str(ck), "--viz", "kit"]


# --- refusals ---------------------------------------------------------------------------------

def test_abstract_base_families_have_no_physical_fidelity():
    for fam in ("Navigation", "MobilePickPlace"):
        for fid in ("physical", "stress"):
            extra = ["--action-delay-steps", "1"] if fid == "stress" else []
            assert refused("train", "--task", fam, "--fidelity", fid, *extra) == CLI.EXIT_NOT_AVAILABLE


def test_physical_before_the_ids_exist_is_not_available(monkeypatch):
    real = [t for t in R.registered_ids() if "Physical" not in t]
    monkeypatch.setattr(R, "registered_ids", lambda *a, **k: real)
    assert refused("train", "--task", "Reach", "--fidelity", "physical") == CLI.EXIT_NOT_AVAILABLE


def test_perturbations_are_stress_only_and_stress_needs_one(physical_registered):
    assert refused("train", "--task", "PickPlace", "--fidelity", "physical", "--object-pose-noise", "0.02") == 2
    assert refused("train", "--task", "PickPlace", "--fidelity", "benchmark", "--action-delay-steps", "1") == 2
    assert refused("train", "--task", "PickPlace", "--fidelity", "stress") == 2


@pytest.mark.parametrize("flags", [
    ["--object-pose-noise", "20"],          # mm typed as m
    ["--object-pose-noise", "0"],
    ["--action-delay-steps", "0"],
    ["--action-delay-steps", "1.5"],
    ["--action-delay-steps", "3,1"],
    ["--mass-rand", "1.2"],
    ["--mass-rand", "1.0,1.0"],
    ["--gain-rand", "0,2"],
    ["--friction-rand", "1.4,0.8"],
    ["--friction-rand", "0.8,1.2,0.5"],
])
def test_bad_perturbation_values_are_refused_before_anything_runs(physical_registered, flags):
    assert refused("train", "--task", "PickPlace", "--fidelity", "stress", *flags) == 2


def test_reach_has_no_object(physical_registered):
    assert refused("train", "--task", "Reach", "--fidelity", "stress", "--object-pose-noise", "0.02") == 2
    assert refused("train", "--task", "Reach", "--fidelity", "stress", "--mass-rand", "0.8,1.2") == 2
    plan("train", "--task", "Reach", "--fidelity", "stress", "--action-delay-steps", "1")  # allowed


def test_silently_ignored_hydra_overrides_are_refused(physical_registered):
    with pytest.raises(SystemExit):
        plan("train", "--task", "Grasp", "--fidelity", "physical", "agent.algorithm.entropy_coef=0.001")


def test_unknown_family():
    assert refused("train", "--task", "Drawer") == 2


# --- physical / stress: the Isaac-side wrapper -------------------------------------------------

def _isaac_parts(cmd):
    assert cmd[:2] == [CLI.HSRLAB_SH, "-p"] and cmd[2] == os.path.abspath(CLI.__file__) and cmd[3] == "_isaac"
    i = cmd.index(CLI.ARGV_SEP)
    head, rest = cmd[4:i], cmd[i + 1:]
    return head, json.loads(head[head.index("--spec") + 1]), rest


def test_train_physical_runs_the_physical_id_with_the_label(physical_registered):
    p = plan("train", "--task", "Reach", "--fidelity", "physical", "--max_iterations", "2", "--num_envs", "16")
    assert p["label"] == LABEL
    head, spec, rest = _isaac_parts(p["commands"][0])
    assert head[:3] == ["train", "--fidelity", "physical"] and spec == {}
    assert rest == ["--task", "HSR-Reach-Physical-v1", "--max_iterations", "2", "--num_envs", "16",
                    "--run_name", "physical"]   # <stamp>_physical: never mistaken for a v0 run


def test_train_stress_hands_a_validated_spec_to_the_wrapper(physical_registered):
    p = plan("train", "--task", "PickPlace", "--fidelity", "stress", "--action-delay-steps", "1,3",
             "--object-pose-noise", "0.02", "--mass-rand", "0.8:1.2", "--friction-rand", "0.8,1.4",
             "--gain-rand", "0.9,1.1", "--seed", "7")
    head, spec, rest = _isaac_parts(p["commands"][0])
    assert head[:3] == ["train", "--fidelity", "stress"]
    assert spec == {"object_pose_noise": {"magnitude_m": 0.02}, "action_delay": {"steps": [1, 3]},
                    "mass_randomization": {"scale_range": [0.8, 1.2]},
                    "friction_randomization": {"static_range": [0.8, 1.4], "dynamic_range": [0.8, 1.4]},
                    "actuator_gain_randomization": {"scale_range": [0.9, 1.1]}}
    assert rest == ["--task", "HSR-PickPlace-Physical-v1", "--seed", "7", "--run_name", "stress"]
    assert p["label"] == LABEL


def test_evaluate_physical_records_the_label_away_from_the_checkpoint(physical_registered, tmp_path):
    ck = tmp_path / "run" / "model_3.pt"
    ck.parent.mkdir()
    ck.write_bytes(b"x")
    p = plan("evaluate", "--task", "PickPlace", "--fidelity", "stress", "--checkpoint", str(ck),
             "--action-delay-steps", "2")
    _, spec, rest = _isaac_parts(p["commands"][0])
    assert rest[rest.index("--task") + 1] == "HSR-PickPlace-Physical-Play-v1"
    out = rest[rest.index("--out_dir") + 1]
    assert "outputs/v0.2-dev/evaluate/PickPlace-stress" in out and str(ck.parent) not in out
    assert "--stochastic_gripper" in rest
    assert p["record"]["path"] == os.path.join(out, "hsrlab_run.json")
    assert p["record"]["data"]["label"] == LABEL and p["record"]["data"]["perturbations"] == spec


def test_pretrained_is_benchmark_only(physical_registered):
    assert refused("play", "--task", "Reach", "--fidelity", "physical", "--checkpoint", "pretrained") == 3


def test_pretrained_is_not_distributed_and_says_what_to_do(capsys):
    assert refused("play", "--task", "Reach", "--checkpoint", "pretrained") == 3
    err = capsys.readouterr().err
    assert "no pretrained checkpoints are distributed" in err and "--checkpoint <path>" in err


def test_wrapped_scripts_not_yet_present_exit_3(monkeypatch, tmp_path):
    monkeypatch.setattr(CLI, "SCRIPTS", str(tmp_path))
    assert refused("audit", "--robot", "physical") == 3
    assert refused("validate", "--task", "Grasp", "--fidelity", "physical") == 3


# --- the gym.make hook (with a stand-in gymnasium) ---------------------------------------------

class _Obj(types.SimpleNamespace):
    pass


def test_make_hook_labels_physical_ids_and_refuses_anything_else(monkeypatch, tmp_path):
    made = []
    fake = types.ModuleType("gymnasium")
    fake.make = lambda env_id, *a, **k: made.append((env_id, k["cfg"])) or "env"
    monkeypatch.setitem(sys.modules, "gymnasium", fake)
    CLI._install_make_hook("physical", {}, "train")
    cfg = _Obj(log_dir=str(tmp_path / "run"))
    assert fake.make("HSR-Grasp-Physical-v1", cfg=cfg) == "env"
    assert cfg.hsrlab_label == LABEL and cfg.hsrlab_robot_profile == "physical-v1" and cfg.hsrlab_fidelity == "physical"
    rec = json.loads((tmp_path / "run" / "hsrlab_run.json").read_text())
    assert rec["label"] == LABEL and rec["task"] == "HSR-Grasp-Physical-v1"
    with pytest.raises(RuntimeError, match="Physical-v1"):
        fake.make("HSR-Grasp-G5-DR-v0", cfg=_Obj())


def test_make_hook_accepts_registered_relative_variants(monkeypatch, tmp_path):
    """DEV02-RELACT Amendment 1 (A1.3): ids in PHYSICAL_V1_RELATIVE_TASKS pass under --fidelity physical, are
    labelled and recorded like the Physical-v1 ids; anything else is still refused."""
    made = []
    fake = types.ModuleType("gymnasium")
    fake.make = lambda env_id, *a, **k: made.append((env_id, k["cfg"])) or "env"
    monkeypatch.setitem(sys.modules, "gymnasium", fake)
    phys = types.ModuleType(CLI._PHYSICAL_PKG)
    phys.PHYSICAL_V1_RELATIVE_TASKS = {"HSR-PickPlace-Physical-Relative-v1": (), "HSR-PickPlace-Physical-Relative-Play-v1": ()}
    monkeypatch.setitem(sys.modules, CLI._PHYSICAL_PKG, phys)
    for action, fname in (("train", "hsrlab_run.json"), ("play", "hsrlab_play.json")):
        CLI._install_make_hook("physical", {}, action)
        tid = "HSR-PickPlace-Physical-Relative-v1" if action == "train" else "HSR-PickPlace-Physical-Relative-Play-v1"
        cfg = _Obj(log_dir=str(tmp_path / action))
        assert fake.make(tid, cfg=cfg) == "env"
        assert cfg.hsrlab_label == LABEL and cfg.hsrlab_fidelity == "physical"
        rec = json.loads((tmp_path / action / fname).read_text())
        assert rec["task"] == tid and rec["family"] == "PickPlace"
        with pytest.raises(RuntimeError, match="Physical-v1"):
            fake.make("HSR-PickPlace-Physical-Other-v1", cfg=_Obj())
    CLI._install_make_hook("physical", {}, "evaluate")
    assert fake.make("HSR-PickPlace-Physical-Relative-Play-v1", cfg=_Obj(log_dir=None)) == "env"



def test_make_hook_labels_v11_ids_physical_v1_1(monkeypatch, tmp_path):
    """DEV02-V11: ids in PHYSICAL_V1_1_TASKS are accepted under --fidelity physical and recorded with profile
    physical-v1.1; Physical-v1 and relative ids keep physical-v1."""
    fake = types.ModuleType("gymnasium")
    fake.make = lambda env_id, *a, **k: "env"
    monkeypatch.setitem(sys.modules, "gymnasium", fake)
    phys = types.ModuleType(CLI._PHYSICAL_PKG)
    phys.PHYSICAL_V1_RELATIVE_TASKS = {"HSR-PickPlace-Physical-Relative-v1": ()}
    phys.PHYSICAL_V1_1_TASKS = {"HSR-Grasp-Physical-v1.1": (), "HSR-Grasp-Physical-Play-v1.1": ()}
    monkeypatch.setitem(sys.modules, CLI._PHYSICAL_PKG, phys)
    CLI._install_make_hook("physical", {}, "train")
    for tid, want in (("HSR-Grasp-Physical-v1.1", "physical-v1.1"), ("HSR-Grasp-Physical-v1", "physical-v1"),
                      ("HSR-PickPlace-Physical-Relative-v1", "physical-v1")):
        d = tmp_path / tid
        cfg = _Obj(log_dir=str(d))
        assert fake.make(tid, cfg=cfg) == "env"
        assert cfg.hsrlab_robot_profile == want and cfg.hsrlab_fidelity == "physical"
        rec = json.loads((d / "hsrlab_run.json").read_text())
        assert rec["robot_profile"] == want and rec["task"] == tid
    # the Physical-v1 record is the pre-V11 record: same keys, same order, same profile
    r1 = CLI._run_record("Grasp", "physical", "HSR-Grasp-Physical-v1", "train", {}, {"applied": []})
    assert list(r1) == ["label", "family", "fidelity", "robot_profile", "task", "action", "perturbations",
                        "created_at", "applied"] and r1["robot_profile"] == "physical-v1"

# --- scripts/hsrlab_benchmark.py ----------------------------------------------------------------

def _ckpt_yaml(tmp_path):
    a = tmp_path / "s42" / "model_1.pt"
    b = tmp_path / "s43" / "model_1.pt"
    for f in (a, b):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
    y = tmp_path / "ck.yaml"
    y.write_text(f"Grasp: [{a}, {b}]\npickplace: {a}\n")
    return y


def test_benchmark_dry_run_plans_one_standard_evaluation_per_checkpoint(tmp_path, capsys):
    y = _ckpt_yaml(tmp_path)
    assert BENCH.main(["--checkpoints", str(y), "--dry-run", "--out-root", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.startswith("$ ")]
    assert len(lines) == 3
    assert all(" evaluate --task " in l for l in lines)
    assert "100 episodes / 16 envs / seed 1000" in out
    assert not (tmp_path / "out").exists(), "dry run writes nothing"


def test_benchmark_from_a_directory(tmp_path):
    (tmp_path / "Reach" / "s42").mkdir(parents=True)
    (tmp_path / "Reach" / "s42" / "model_9.pt").write_bytes(b"x")
    (tmp_path / "notafamily").mkdir()
    assert BENCH.load_checkpoints(str(tmp_path)) == {"Reach": [str(tmp_path / "Reach" / "s42" / "model_9.pt")]}


def _platform(**over):
    ref = BENCH.reference_platform()
    sw = ref["software"]
    p = {"hostname": ref["name"], "cpu_arch": ref["cpu"]["arch"],
         "gpu": {"devices": [{"name": ref["gpu"]["model"], "driver": ref["gpu"]["driver"], "memory": "24576 MiB"}]},
         "python": sw["python"], "isaacsim": sw["isaac_sim"],
         "isaaclab_git": {"commit": sw["isaac_lab_commit"]}, "torch": sw["pytorch"], "torch_cuda": sw["cuda"],
         "rsl_rl_lib": sw["rsl_rl_lib"], "hsrlab_git": {"dirty": False}}
    p.update(over)
    return p


def _result(task, success, platform, gripper="deterministic", **over):
    r = {"task": task, "episodes_requested": 100, "num_envs": 16, "seed": 1000, "gripper_decision": gripper,
         "allow_dirty": False, "summary": {"success_rate": success}, "platform": platform}
    r.update(over)
    return r


def test_platform_checks_compare_every_item():
    ref = BENCH.reference_platform()
    assert all(ok for *_, ok in BENCH.platform_checks(_platform(), ref))
    bad = {n for n, _, _, ok in BENCH.platform_checks(_platform(hostname="spark-1afb", cpu_arch="aarch64"), ref) if not ok}
    assert bad == {"hostname", "cpu_arch"}
    assert not any(ok for *_, ok in BENCH.platform_checks(None, ref))


@pytest.mark.parametrize("kw,expected", [
    (dict(eval_profile="benchmark-v0", train_profile=None, platform_match=True, protocol_match=True), "canonical"),
    (dict(eval_profile="benchmark-v0", train_profile=None, platform_match=False, protocol_match=True), "unverified platform"),
    (dict(eval_profile="benchmark-v0", train_profile=None, platform_match=True, protocol_match=False), "unverified platform"),
    (dict(eval_profile="physical-v1", train_profile=None, platform_match=True, protocol_match=True), "physical-profile"),
    (dict(eval_profile="physical-v1", train_profile="physical-v1", platform_match=True, protocol_match=True), "physical-profile"),
    (dict(eval_profile="physical-v1", train_profile="benchmark-v0", platform_match=True, protocol_match=True), "transfer"),
    (dict(eval_profile="benchmark-v0", train_profile="physical-v1", platform_match=True, protocol_match=True), "transfer"),
])
def test_benchmark_class(kw, expected):
    assert BENCH.classify(**kw) == expected


def test_benchmark_report_sections(tmp_path):
    jobs = []
    for i, (fam, task, platform, grip) in enumerate([
            ("Reach", "HSR-Reach-Play-v0", _platform(), "deterministic"),
            ("PickPlace", "HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0", _platform(hostname="spark-1afb"), "sampled")]):
        d = tmp_path / f"j{i}"
        d.mkdir()
        (d / "results.json").write_text(json.dumps(_result(task, 0.5, platform, grip)))
        jobs.append({"family": fam, "checkpoint": str(tmp_path / f"ck{i}" / "model_1.pt"), "out_dir": str(d)})
    text, missing = BENCH.report(jobs, "benchmark", BENCH.reference_platform())
    assert missing == 0
    for section in ("REFERENCE PLATFORM MATCH", "ROBOT PROFILE MATCH", "BENCHMARK CLASS"):
        assert section in text
    ref = R.reference_success("Reach")
    assert f"{ref['mean']:.3f} ± {ref['sd']:.3f}" in text
    cls = text.split("BENCHMARK CLASS")[1]
    assert "Reach" in cls and "canonical" in cls.splitlines()[1]
    assert "unverified platform" in cls.splitlines()[2]
    assert "not equivalent" in text and "MISMATCH -- hostname: spark-1afb" in text


def test_benchmark_report_physical_carries_the_label(tmp_path):
    d = tmp_path / "j"
    d.mkdir()
    (d / "results.json").write_text(json.dumps(_result("HSR-Reach-Physical-Play-v1", 0.4, _platform())))
    text, _ = BENCH.report([{"family": "Reach", "checkpoint": str(tmp_path / "m.pt"), "out_dir": str(d)}],
                           "physical", BENCH.reference_platform())
    assert LABEL in text and "physical-profile" in text and "none for physical-v1" in text


# --- the launcher ------------------------------------------------------------------------------

def test_bin_hsrlab_list_runs_without_isaac():
    out = subprocess.run([str(ROOT / "bin" / "hsrlab"), "list"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    for fam in R.FAMILIES:
        assert fam in out.stdout
    assert LABEL in out.stdout


def test_bin_hsrlab_dry_run(physical_registered):
    out = subprocess.run([str(ROOT / "bin" / "hsrlab"), "train", "--task", "Reach", "--dry-run"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "scripts/train.py --task HSR-Reach-v0" in out.stdout

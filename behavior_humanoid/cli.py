"""Task discovery, local diagnostics and headless examples for the bh launcher."""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

from .config import setup_bhddl_imports, sonic_decoder_path, sonic_encoder_path

ROOT = Path(__file__).resolve().parents[1]
TELEOP_CONFIG = {
    "activity": "SIM_BHDDL_ACTIVITY",
    "problem": "SIM_BHDDL_PROBLEM",
    "seed": "BH_BHDDL_SEED",
    "device": "SIM_DEVICE",
    "solver": "BH_PHYSICS_SOLVER",
    "out": "RECORDER_OUT_DIR",
    "variant": "SIM_SONIC_VARIANT",
    "wrist": "BH_WRIST_CAMERA",
    "goal_hold_ticks": "BH_GOAL_HOLD_TICKS",
}


def configured_env(path, command):
    """Translate known TOML fields only, preserving explicit environment overrides."""
    if command != "teleop":
        raise ValueError("--config supports teleop only")
    sections = tomllib.loads(Path(path).read_text())
    env = os.environ.copy()
    for section, values in sections.items():
        if section != command or not isinstance(values, dict):
            raise ValueError(f"unknown configuration section {section}")
        for key, value in values.items():
            if key not in TELEOP_CONFIG or type(value) not in (int, str):
                raise ValueError(f"invalid setting {section}.{key}, expected a supported integer or string")
            env.setdefault(TELEOP_CONFIG[key], str(value))
    return env


def doctor(mode, bhddl, packages_only):
    errors = []

    def check(label, ok, fix):
        print(f"{'OK' if ok else 'ERROR'}  {label}")
        if not ok:
            errors.append(fix)

    print(f"Python {sys.version.split()[0]}  {sys.executable}")
    print(f"BHDDL {bhddl.__file__}  {len(bhddl.list_tasks())} tasks")
    modules = ["numpy", "av", "imageio_ffmpeg"]
    if mode != "core":
        modules += ["mujoco", "gymnasium"]
    if mode != "core" and not packages_only:
        from bhddl.config import ASSET_ROOT
        base = Path(ASSET_ROOT)
        for name in ("g1/g1_29dof_with_twist2_neck.xml", "objects", "scenes"):
            check(str(base / name), (base / name).exists(), "Check assets/ or BHDDL_ASSET_ROOT")
    if mode in ("teleop", "isaac"):
        modules += ["isaacsim", "isaaclab"]
    if mode in ("teleop", "isaac") and not packages_only:
        gpu = shutil.which("nvidia-smi")
        check("NVIDIA GPU", gpu and subprocess.run([gpu, "-L"], capture_output=True, timeout=10).returncode == 0,
              "Check the NVIDIA driver and GPU allocation")
    if mode == "teleop":
        modules += ["dora", "orjson", "onnxruntime", "xrobotoolkit_sdk", "gi", "general_motion_retargeting"]
    if mode == "teleop" and not packages_only:
        variant = os.environ.get("SIM_SONIC_VARIANT", "release")
        for resolve in (sonic_encoder_path, sonic_decoder_path):
            path = Path(resolve(variant))
            check(str(path), path.is_file() and path.stat().st_size > 0, f"Check {variant} SONIC weights")
        check("Dora CLI", shutil.which("dora"), "Install dora-rs-cli")
        gst = shutil.which("gst-inspect-1.0")
        check("x264enc", gst and subprocess.run([gst, "x264enc"], capture_output=True, timeout=10).returncode == 0,
              "Install GStreamer tools and x264enc")
    for module in modules:
        try:
            # Kit and hardware SDK imports can start services. Only locate those packages.
            if module in {"isaacsim", "isaaclab", "xrobotoolkit_sdk", "general_motion_retargeting"}:
                if importlib.util.find_spec(module) is None:
                    raise ImportError(module)
                print(f"OK  {module} located")
            else:
                mod = importlib.import_module(module)
                print(f"OK  {module} {getattr(mod, '__version__', '')}")
        except Exception as exc:
            check(f"{module} ({exc})", False, f"Check {module} in {sys.executable}")
    for fix in dict.fromkeys(errors):
        print(fix, file=sys.stderr)
    return int(bool(errors))


def simulate(activity, problem, seeds, steps):
    from . import make
    with make(activity, problem=problem) as env:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            print(f"{activity} problem={problem} seed={seed} stages={len(info['goal_steps'])}")
            for warning in info["layout_warnings"]:
                print(f"  WARNING  {warning}", file=sys.stderr)
            for _ in range(steps):
                targets = {key: obs[key + "_pos"] for key in env.action_space.spaces}
                obs, _, terminated, truncated, result = env.step(targets)
                if terminated or truncated:
                    break
            print(f"  ticks={env.simulation.tick} stage={result['stage']} "
                  f"success={result['success']} failure={result['failure_reason'] or 'none'}")


def main():
    parser = argparse.ArgumentParser(prog="bh")
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("tasks").add_argument("--scene")
    info = commands.add_parser("info")
    info.add_argument("activity")
    info.add_argument("--problem", type=int, default=0)
    doctor_cmd = commands.add_parser("doctor")
    doctor_cmd.add_argument("--packages-only", action="store_true", help="skip simulation asset checks")
    doctor_cmd.add_argument("--mode", choices=["core", "mujoco", "isaac", "teleop"], default="mujoco")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--objects", action="store_true", help="include all recorded body names")
    inspect.add_argument("--dataset", type=Path, required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--activity", default="tap_beer")
    demo.add_argument("--problem", type=int, default=0)
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--steps", type=int, default=5)
    validate = commands.add_parser("validate")
    choices = validate.add_mutually_exclusive_group(required=True)
    choices.add_argument("--all", action="store_true")
    choices.add_argument("--activity")
    validate.add_argument("--simulate", action="store_true")
    validate.add_argument("--seeds", type=int, nargs="+", default=[0])
    if sys.argv[1:2] == ["--config"]:
        if len(sys.argv) < 4:
            parser.error("--config requires FILE and teleop")
        env = configured_env(sys.argv[2], sys.argv[3])
        os.execve(ROOT / "bh", ["bh", *sys.argv[3:]], env)
    args = parser.parse_args()
    if args.cmd == "inspect":
        from .recording.episode_io import load_episode
        with load_episode(args.dataset) as ep:
            print(json.dumps({"task": ep.info.get("task_name"), "frames": len(ep),
                              "stages": ep.n_steps, "object_count": len(ep.object_names),
                              **({"objects": ep.object_names} if args.objects else {}),
                              "success": bool(ep.column("info_success").any()),
                              "runtime": ep.info.get("runtime")}, indent=2))
        return 0
    setup_bhddl_imports()
    import bhddl
    from bhddl.catalog import scene_for
    if args.cmd == "tasks":
        if args.scene and args.scene not in bhddl.list_scenes():
            parser.error(f"unknown scene, choose from {bhddl.list_scenes()}")
        for name in bhddl.list_tasks(args.scene):
            print(f"{scene_for(name):14} {name:55} problems={bhddl.problems(name)}")
    elif args.cmd == "info":
        from bhddl.validation import render
        task = bhddl.load(args.activity, args.problem)
        print(f"{task.activity} ({task.scene}), problem {task.definition}")
        print("Objects", ", ".join(f"{name} x{len(ids)}" for name, ids in task.objects.items()))
        for goal in task.goal:
            print(render(goal))
    elif args.cmd == "doctor":
        return doctor(args.mode, bhddl, args.packages_only)
    elif args.cmd == "demo":
        if args.steps <= 0:
            parser.error("--steps must be positive")
        simulate(args.activity, args.problem, [args.seed], args.steps)
    elif args.cmd == "validate":
        from bhddl.config import ACTIVITY_CONFIGS_PATH
        tasks = bhddl.list_tasks() if args.all else [args.activity]
        if args.all:
            files = {f.parent.name for f in Path(ACTIVITY_CONFIGS_PATH).glob("*/problem0.bhddl")}
            if files != set(tasks):
                parser.error(f"task catalog differs from problem0 files: {sorted(files ^ set(tasks))}")
        failures = 0
        for name in tasks:
            try:
                problems = bhddl.problems(name)
                if not problems:
                    raise ValueError("missing task files")
                for problem in problems:
                    bhddl.load(name, problem)
                    if args.simulate:
                        simulate(name, problem, args.seeds, 1)
            except Exception as exc:
                print(f"{name}: {exc}", file=sys.stderr)
                failures += 1
        print(f"{len(tasks) - failures}/{len(tasks)} tasks valid")
        return int(bool(failures))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError, RuntimeError, KeyError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"bh: {exc}")
    except Exception as exc:
        from bhddl.errors import BHDDLError
        if not isinstance(exc, BHDDLError):
            raise
        sys.exit(f"bh: {exc}")

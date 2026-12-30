from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex

BH = Path(os.environ.get("BH_ROOT") or Path.cwd()).resolve()
BH_ENV = os.getenv("BH_CONDA_ENV") or "bh"
CONDA = Path(os.environ["CONDA_BASE"]).expanduser().resolve() if os.getenv("CONDA_BASE") else None


@dataclass(frozen=True)
class Command:
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]


def child_env():
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if CONDA:
        env.update(CONDA_BASE=str(CONDA), CONDA_SH=str(CONDA / "etc/profile.d/conda.sh"),
                   PATH=f"{CONDA}/condabin:{env['PATH']}")
    return env


def interpreter(name):
    if os.getenv("CONDA_DEFAULT_ENV") == name and os.getenv("CONDA_PREFIX"):
        return Path(os.environ["CONDA_PREFIX"]) / "bin/python"
    return (CONDA or Path("<conda>")) / "envs" / name / "bin/python"


def executable(path):
    return path.is_file() and os.access(path, os.X_OK)


def bh_ready():
    return os.getenv("BH_SKIP_CONDA") == "1" or executable(interpreter(BH_ENV))


def teleop_ready():
    if os.getenv("BH_SKIP_CONDA") == "1":
        return True
    python = interpreter(BH_ENV)
    return executable(python) and any(python.parent.parent.glob("lib/python*/site-packages/xrobotoolkit_sdk*"))


def deactivated_env():
    # Conda replaces the active bin directory in place.
    env = child_env()
    active_bins = set()
    for key in list(env):
        if key == "VIRTUAL_ENV" or re.fullmatch(r"CONDA_PREFIX(?:_\d+)?", key):
            prefix = env.pop(key)
            if prefix:
                active_bins.add(Path(prefix) / "bin")
        elif key in ("PYTHONHOME", "VIRTUAL_ENV_PROMPT", "CONDA_DEFAULT_ENV", "CONDA_SHLVL",
                     "CONDA_PROMPT_MODIFIER") or key.startswith("CONDA_STACKED_"):
            del env[key]
    env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if Path(p) not in active_bins)
    return env


def require_conda():
    if not CONDA or not (CONDA / "etc/profile.d/conda.sh").is_file():
        raise ValueError("Install Miniforge or set CONDA_BASE to a conda installation, then reopen ./bh.")


def installation():
    require_conda()
    path = BH / "install.sh"
    if not executable(path):
        raise ValueError(f"Missing or non-executable installer {path}.")
    flags = ("--name", BH_ENV) if BH_ENV != "bh" else ()
    command = Command((str(path), *flags), BH, deactivated_env())
    prefix = CONDA / "envs" / BH_ENV
    lines = [
        "y accepts the NVIDIA Isaac Sim EULA (OMNI_KIT_ACCEPT_EULA=YES).",
        f"Repo  {BH}",
        ("Updates existing " if prefix.exists() else "Creates ") + str(prefix),
        shlex.join(["./install.sh", *flags]),
        "",
        "Downloads packages, updates submodules and installs editable BH and BHDDL.",
        "Choose Download > Simulation Assets, then run ./bh doctor --mode teleop.",
        f"Installs Isaac Sim and Isaac Lab. Dependency checkouts go in {BH.parent}.",
        "Builds the PICO SDK and installs GMR and GStreamer bindings.",
    ]
    return command, lines


POLICIES = {
    "ACT / Diffusion": ("act", "ACT and Diffusion share the same LeRobot dependencies.", ""),
    "π0.5": ("pi05", "Installs LeRobot with pi support.",
             "Downloads base weights. Requires Hugging Face access to PaliGemma."),
    "GR00T": ("gr00t", "Patches Isaac-GR00T. Prepare backbone access separately.", ""),
    "Ψ₀": ("psi0", "Sets up Psi0 in a separate uv environment for training and inference.",
           "Downloads about 5.8 GB of weights if missing."),
    "XR1": ("xr1", "Sets up Xiaomi-Robotics-1 in a separate uv environment. "
            "Verifies or downloads 9.52 GiB of weights and processor files.", ""),
    "DreamZero": ("dreamzero", "Sets up DreamZero in a separate uv environment.",
                  "Downloads DreamZero-AgiBot weights and the UMT5 tokenizer."),
}


def policy_root(policy, steps):
    recipes = Path("src/behavior_humanoid_policy/policy")
    if os.getenv("BHP_REPO_ROOT"):
        root = Path(os.environ["BHP_REPO_ROOT"]).expanduser().resolve()
    else:
        roots = {p.resolve() for p in BH.parent.iterdir()
                 if executable(p / "scripts/setup_env.sh")
                 and any(f.is_file() for f in (p / recipes).glob("*/train.yaml"))}
        if len(roots) != 1:
            issue = "Multiple Policy checkouts found." if roots else "Clone or update Behavior-humanoid-policy next to BH."
            raise ValueError(f"{issue} Set BHP_REPO_ROOT to your Policy checkout and reopen ./bh.")
        root = roots.pop()

    for argv in steps:
        if not executable(root / argv[0]):
            raise ValueError(f"Missing or non-executable {root / argv[0]}. Check BHP_REPO_ROOT and reopen ./bh.")
    recipe = root / recipes / policy / "train.yaml"
    if not recipe.is_file():
        raise ValueError(f"Missing {recipe}. Update Policy or check BHP_REPO_ROOT.")
    return root


def policy_installation(label):
    policy, impact, weights = POLICIES[label]
    steps = [("scripts/setup_env.sh", "--policy", policy)]
    if policy not in ("gr00t", "psi0"):
        steps.append(("scripts/setup_eval_env.sh", "--name", "bh_policy", "--bh-repo", str(BH)))
    root = policy_root(policy, steps)
    require_conda()
    env = deactivated_env()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHON_VERSION", None)
    env.update(ENV_NAME="bh_policy", EVAL_CONDA_ENV="bh_policy", BHP_REPO_ROOT=str(root), BH_REPO_ROOT=str(BH))

    gr00t = env.get("GR00T_CONDA_ENV") or "gr00t"
    isaac = env.get("ISAAC_CONDA_ENV") or "bh"
    if "bh_policy" in (BH_ENV, isaac, gr00t):
        raise ValueError("Keep BH_CONDA_ENV, ISAAC_CONDA_ENV and GR00T_CONDA_ENV separate from bh_policy.")
    lines = ["Creates or updates bh_policy. Installs Policy and may upgrade existing packages.", impact]
    if policy == "gr00t":
        if gr00t in ("base", "root", "bh", "bh_render", BH_ENV, isaac):
            raise ValueError("Set GR00T_CONDA_ENV to a dedicated conda environment.")
        lines.append(f"Uses the {gr00t} conda environment for training and inference.")
    if weights:
        lines.append("SKIP_WEIGHTS=1 skips the weight download." if env.get("SKIP_WEIGHTS") == "1" else weights)
    if len(steps) == 2:
        if not (BH / "bhddl/bhddl").is_dir():
            raise ValueError(f"Run git -C {shlex.quote(str(BH))} submodule update --init -- bhddl")
        for path in ("behavior_humanoid/rollout/policy_eval_sync.py", "constraints.txt"):
            if not (BH / path).is_file():
                raise ValueError(f"Missing {BH / path}. Check BH_ROOT and reopen ./bh.")
        lines.append("Adds MuJoCo and ONNX Runtime rollout dependencies to bh_policy.")

    commands = tuple(Command(argv, root, env) for argv in steps)
    lines.extend(["", f"Policy repo  {root}", *(shlex.join(c.argv) for c in commands)])
    return commands, lines

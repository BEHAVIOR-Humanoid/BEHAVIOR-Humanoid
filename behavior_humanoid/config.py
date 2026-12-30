"""Simulator paths, bundled calibration data and BHDDL selection.

Env vars
--------
SONIC_DECODER_PATH   path to the SONIC decoder ONNX
SONIC_ENCODER_PATH   path to the SONIC encoder ONNX
BH_ROOT              simulator repo with BHDDL and assets
EGL_VENDOR_DIR       NVIDIA EGL ICD dir for headless MuJoCo rendering
SIM_BHDDL_ACTIVITY    BHDDL task; REQUIRED, no default (see required_bhddl_activity)
SIM_BHDDL_PROBLEM     which problem<N>.bhddl of the task; default 0 (see bhddl_problem)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_ROOT: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = PACKAGE_ROOT / "assets"

#: Operator-calibrated idle body pose (24 SMPL joints x 7), bundled.
DEFAULT_XRT_POSE_NPZ: Path = ASSETS_DIR / "default_xrt_raw_pose_calibrated.npz"
#: Low-latency-checkpoint idle pose, calibrated independently from release.
DEFAULT_XRT_POSE_LOW_LATENCY_NPZ: Path = (
    ASSETS_DIR / "default_xrt_raw_pose_calibrated_low_latency.npz"
)
#: v1.1 idle pose: release's, pitched +6 deg at both hips. Release's pose reads as
#: leaning forward to v1.1's encoder -- the robot settles at -1.10 deg of pelvis pitch
#: and holds it. +6 deg at the hip brings that to +0.15 deg, at the cost of foot travel
#: over the first 6 s rising from 4.8 cm to 7.1 cm. Found by sweeping hip/torso/knee
#: pitch through closed-loop rollouts; chosen over equally upright candidates for having
#: an order of magnitude less spread across scene layouts.
DEFAULT_XRT_POSE_V1_1_NPZ: Path = (
    ASSETS_DIR / "default_xrt_raw_pose_calibrated_v1_1.npz"
)


def _bh_root() -> Path:
    """Repo root that holds the shared assets + the BHDDL/policy code.

    Resolution order:
      1. BH_ROOT env var, if set.
      2. Walk up looking for the BHDDL checkout or SONIC assets. This
         makes the package work whether it's nested under a staging dir or
         flattened to the repo root (publish layout).
      3. Fall back to the parent of the package's containing dir.
    """
    env = os.environ.get("BH_ROOT")
    if env:
        return Path(env).resolve()
    for parent in PACKAGE_ROOT.parents:
        if (parent / "bhddl/bhddl/__init__.py").is_file() or (parent / "assets/SONIC_ckpts").is_dir():
            return parent
    return PACKAGE_ROOT.parent.parent


# SONIC ONNX models. These are large binaries that live with the simulator
# assets (top layer), not vendored into this package. Default to that
# location; an env var override is honored for a custom checkpoint.
#
# Checkpoint variants (SIM_SONIC_VARIANT): 'release' is the standard pair at
# assets/SONIC_ckpts/; 'low_latency' is the shorter-lookahead pair from
# nvidia/GEAR-SONIC's low_latency/ tree; and 'v1_1' is sonic_v1_1, with the
# release reference horizon but no reference-root-height observations. The
# variants are NOT interchangeable — encoder obs dims differ (1762, 1247,
# and 1751) and each decoder only understands its own encoder's tokens.
SONIC_VARIANTS = ("release", "low_latency", "v1_1")

_DEFAULT_XRT_POSES = {
    "release": DEFAULT_XRT_POSE_NPZ,
    "low_latency": DEFAULT_XRT_POSE_LOW_LATENCY_NPZ,
    "v1_1": DEFAULT_XRT_POSE_V1_1_NPZ,
}


def default_xrt_pose_path(variant: str = "release") -> Path:
    """Return the checkpoint-specific calibrated idle XRT pose.

    Each encoder reacts differently to the same physical SMPL posture, so every
    variant's idle pose is calibrated against its own checkpoint -- sharing one
    across variants shows up as a steady lean, not a crash. The legacy constant
    ``DEFAULT_XRT_POSE_NPZ`` remains the release pose for compatibility.
    """
    if variant not in SONIC_VARIANTS:
        raise ValueError(
            f"SONIC variant must be one of {SONIC_VARIANTS}, got {variant!r}"
        )
    return _DEFAULT_XRT_POSES[variant]


def _sonic_ckpt_dir(variant: str) -> Path:
    if variant not in SONIC_VARIANTS:
        raise ValueError(f"SONIC variant must be one of {SONIC_VARIANTS}, got {variant!r}")
    base = _bh_root() / "assets" / "SONIC_ckpts"
    return base if variant == "release" else base / variant


def sonic_decoder_path(variant: str = "release") -> str:
    default = _sonic_ckpt_dir(variant) / "model_decoder.onnx"
    return os.environ.get("SONIC_DECODER_PATH") or str(default)


def sonic_encoder_path(variant: str = "release") -> str:
    default = _sonic_ckpt_dir(variant) / "model_encoder.onnx"
    return os.environ.get("SONIC_ENCODER_PATH") or str(default)


ASSET_REPO = "Stanford-Behavior-Humanoid/Assets"


def asset_download_args(hf: str, root: Path) -> tuple[str, ...]:
    return (hf, "download", ASSET_REPO, "--repo-type", "dataset", "--local-dir", str(root))


def missing_simulation_assets(root: Path, scene: str, models: tuple[Path, ...], wrist: str = "") -> list[Path]:
    files = [root / "g1/g1_29dof_with_twist2_neck.xml", root / "scenes" / scene.lower() / "layout.json", *models]
    if wrist not in ("", "0", "none", "off"):
        files.append(root / f"g1/g1_29dof_with_twist2_neck_wrist_{wrist}.xml")
    missing = [path for path in files if not path.is_file() or not path.stat().st_size]
    objects = root / "objects"
    if not objects.is_dir() or not any(not p.name.startswith(".") for p in objects.iterdir()):
        missing.append(objects)
    return missing


def missing_teleop_assets(scene: str) -> list[Path]:
    # Dora runs the nodes in the dataflow directory. Relative overrides resolve there.
    repo = _bh_root()
    cwd = repo / "dataflows"
    root = cwd / (os.getenv("BHDDL_ASSET_ROOT") or repo / "assets")
    variant = os.getenv("SIM_SONIC_VARIANT") or "release"
    models = (cwd / (os.getenv("SIM_SONIC_ENCODER") or sonic_encoder_path(variant)),
              cwd / (os.getenv("SIM_SONIC_DECODER") or sonic_decoder_path(variant)))
    wrist = (os.getenv("BH_WRIST_CAMERA") or "1").strip().lower()
    return missing_simulation_assets(root, scene, models, "d405" if wrist == "1" else wrist)


def ensure_egl_env() -> None:
    icd = os.environ.get("EGL_VENDOR_DIR", "/usr/share/glvnd/egl_vendor.d")
    if os.path.isdir(icd):
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_DIRS", icd)
    os.environ.setdefault("MUJOCO_GL", "egl")


def required_bhddl_activity(node: str) -> str:
    """SIM_BHDDL_ACTIVITY, or exit saying which node is missing it.
    """
    activity = os.environ.get("SIM_BHDDL_ACTIVITY", "").strip()
    if not activity:
        raise SystemExit(
            f"[{node}] SIM_BHDDL_ACTIVITY is unset. Use ./bh teleop --activity <activity> "
            "or set SIM_BHDDL_ACTIVITY for all nodes."
        )
    return activity


def bhddl_problem(node: str) -> int:
    """SIM_BHDDL_PROBLEM: which ``problem<N>.bhddl`` of the task to run, 0 if unset.

    Every node that builds the scene must agree on it, exactly as on the activity.
    """
    raw = os.environ.get("SIM_BHDDL_PROBLEM", "").strip() or "0"
    try:
        problem = int(raw)
    except ValueError:
        problem = -1
    if problem < 0:
        raise SystemExit(f"[{node}] SIM_BHDDL_PROBLEM={raw!r} is not a problem index (0, 1, ...)")
    return problem


def _env_int(var: str, default: int) -> int:
    """An integer from the environment, or a message naming the variable that was wrong.

    A bare ``int()`` on a typo'd value raises `invalid literal for int()` with no mention
    of which variable it came from, from inside a node whose traceback is already ten
    frames of dora. Reading the environment is this module's job, so is saying what was
    unreadable about it.
    """
    raw = os.environ.get(var)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        raise SystemExit(
            f"{var}={raw!r} is not an integer. It is a count of 50 Hz cycles (or of "
            f"events), so it has to be a whole number; use 0 to switch the limit off."
        ) from None


def termination_overrides() -> dict:
    """SIM_* overrides for the termination policy: ONLY the ones actually set.

    Reading the environment is this package's job. Deciding when an episode ends is not:
    every number below, what it defaults to, what a zero does and how the cap interacts
    with a success hold all live on `bhddl.mujoco.task.TerminationPolicy`, which is the
    one place that gets to say. So nothing is invented here — a variable that was not set
    produces no key, and the policy fills it in along with the reason it is what it is.

    Keys are the policy's own field names, plus the old FailureChecker names it forwards to
    `FailureConfig`, which is what the dataflow YAMLs already speak.
    """
    ints = (("SIM_EPISODE_MAX_TICKS", "max_ticks"),
            ("SIM_MAX_COLLISIONS", "max_collision_count"),
            ("SIM_MAX_TICKS_WITHOUT_GOAL", "max_steps_without_goal"))
    out = {key: _env_int(var, 0) for var, key in ints
           if (os.environ.get(var) or "").strip()}
    if (os.environ.get("SIM_RESET_ON_SUCCESS") or "").strip():
        out["reset_on_success"] = os.environ["SIM_RESET_ON_SUCCESS"].strip() != "0"
    if (os.environ.get("SIM_RESET_AFTER_SUCCESS_S") or "").strip():
        out["success_hold_s"] = float(os.environ["SIM_RESET_AFTER_SUCCESS_S"].strip())
    return out


def setup_bhddl_imports() -> None:
    """Select this simulator's BHDDL before importing any of its subpackages.

    bhddl.utils locates assets relative to its own file. The policy repo also
    carries a BHDDL checkout for conversion, with no simulator assets beside it.
    """
    root = _bh_root() / "bhddl"
    package = root / "bhddl" / "__init__.py"
    if not package.is_file():
        # A wheel installation can use a separately installed BHDDL.
        if not (root.parent / "bh").is_file() and not os.environ.get("BH_ROOT"):
            import importlib.util
            spec = importlib.util.find_spec("bhddl")
            if spec and spec.origin:
                return
        raise ImportError(f"Missing simulator BHDDL at {package}. Initialize the bhddl submodule.")
    if "bhddl" in sys.modules:
        loaded = sys.modules["bhddl"]
        locations = [Path(d).resolve() for d in getattr(loaded, "__path__", ())]
        if locations != [package.parent.resolve()]:
            raise ImportError(
                f"BHDDL already loaded from {locations}, expected {package.parent}. "
                "Restart with BH_ROOT set.")
    path = str(root)
    sys.path[:] = [path, *(p for p in sys.path if p != path)]


def setup_sim_imports() -> None:
    root = str(_bh_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    setup_bhddl_imports()

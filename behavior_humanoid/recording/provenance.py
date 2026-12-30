"""Best-effort run provenance. Called at setup only, never on the control loop."""
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess

from ..config import _bh_root, sonic_decoder_path, sonic_encoder_path


def _revision(path):
    if not (path / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, timeout=2,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _file(path):
    path = Path(path)
    try:
        stat = path.stat()
        return {"file": path.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    except OSError:
        return None


def runtime_info(*, variant=None):
    root = _bh_root()
    assets = Path(os.environ.get("BHDDL_ASSET_ROOT") or root / "assets")
    try:
        mujoco_version = version("mujoco")
    except PackageNotFoundError:
        mujoco_version = None
    info = {
        "simulator_commit": _revision(root), "bhddl_commit": _revision(root / "bhddl"),
        "mujoco": mujoco_version, "asset_revision": os.environ.get("BH_ASSET_REVISION") or _revision(assets),
        "checkpoint_revision": os.environ.get("BH_CHECKPOINT_REVISION"),
        "solver": os.environ.get("BH_PHYSICS_SOLVER") or "newton",
    }
    if variant:
        info.update(variant=variant, encoder=_file(sonic_encoder_path(variant)),
                    decoder=_file(sonic_decoder_path(variant)))
    return info

#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]

By default, install the simulator, Isaac Sim renderer and PICO teleoperation
tools in one Python 3.11 conda environment. For assets, run ./bh and choose
Download > Simulation Assets.

  --skip-teleop   Keep Isaac Sim, skip GMR, the PICO SDK and GStreamer bindings
  --mujoco-only   Install headless physics and Gymnasium without a GPU
  --name NAME     Conda environment name (default bh)
  --repos DIR     Parent directory for dependencies (default repo parent)
  --dry-run       Check prerequisites and print the installation commands
  -h, --help      Show this help
EOF
}

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
ENV_NAME="bh"
REPOS_DIR="$(dirname "$REPO_ROOT")"
MUJOCO_ONLY=0
SKIP_TELEOP=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)        ENV_NAME="${2:?--name requires a name}"; shift 2 ;;
    --repos)       REPOS_DIR="${2:?--repos requires a directory}"; shift 2 ;;
    --skip-teleop) SKIP_TELEOP=1; shift ;;
    --mujoco-only) MUJOCO_ONLY=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "unknown flag: $1" >&2; usage >&2; exit 2 ;;
  esac
done

say()  { printf '\n\033[1m[install] %s\033[0m\n' "$*"; }
run()  { if ((DRY_RUN)); then printf '  + %s\n' "$*"; else "$@"; fi; }

# Isaac Lab selects uv pip when it sees an active uv venv, even with CONDA_PREFIX set.
unset VIRTUAL_ENV PYTHONHOME

CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
[[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || {
  echo "error: no conda at $CONDA_BASE (set CONDA_BASE)" >&2; exit 2; }
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
ENV_PREFIX="$CONDA_BASE/envs/$ENV_NAME"
PY="$ENV_PREFIX/bin/python"
PIP="$ENV_PREFIX/bin/pip"

# Every pip call goes through this. Without it a single `pip install` of anything with a
# modern dependency tree quietly upgrades numpy to 2.x and breaks Isaac Sim (whose ~290
# compiled extensions are built against the 1.x C ABI), or reinstalls the headless opencv
# over the GUI one and kills cv2.imshow in the viewer nodes. pip's resolver does not
# consider already-installed packages, so the constraint file is the only guard.
CONSTRAINTS="$REPO_ROOT/constraints.txt"
CFLAGS=(-c "$CONSTRAINTS")

prepare_env() {
  if [[ -d "$ENV_PREFIX" ]]; then
    echo "  Reusing $ENV_PREFIX"
  else
    run conda create -y -n "$ENV_NAME" python=3.11 pip
  fi
}

next_steps() {
  say "In ./bh, choose Download > Simulation Assets. Then check the installation."
  printf '    conda activate %q\n' "$ENV_NAME"
  if [[ "$ENV_NAME" != bh ]]; then
    printf '    export BH_CONDA_ENV=%q\n' "$ENV_NAME"
  fi
  printf '    ./bh doctor --mode %s\n' "$1"
}

if ((MUJOCO_ONLY)); then
  say "Headless MuJoCo physics"
  prepare_env
  run git -C "$REPO_ROOT" submodule update --init --recursive
  run "$PIP" install "${CFLAGS[@]}" -e "$REPO_ROOT[mujoco]" -e "$REPO_ROOT/bhddl[mujoco]"
  run env BH_SKIP_CONDA=1 PATH="$ENV_PREFIX/bin:$PATH" "$REPO_ROOT/bh" doctor --mode mujoco --packages-only
  if ((!DRY_RUN)); then next_steps mujoco; fi
  exit 0
fi

say "0/8  preflight"
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo "")
[[ -n "$DRIVER" ]] || { echo "error: no NVIDIA driver found. Use --mujoco-only for headless physics." >&2; exit 2; }
echo "  driver $DRIVER"
# onnxruntime-gpu's CUDA EP and Isaac both need a CUDA 12.x driver here. A CUDA 13 cuDNN
# on a 12.x driver fails at cudnnCreate with CUDNN_STATUS_NOT_INITIALIZED — see the
# nvidia-cudnn-cu13 note in constraints.txt.
if [[ "${DRIVER%%.*}" -lt 550 ]]; then
  echo "  WARNING: driver $DRIVER is older than 550; Isaac Sim 5.1 expects CUDA 12.8" >&2
fi
command -v git >/dev/null || { echo "error: git not found (needed for Isaac Lab and BHDDL)" >&2; exit 2; }
# pygobject is compiled in step 7 against the SYSTEM gobject-introspection, and its meson
# build only reports a missing .pc file after Isaac and everything else has already been
# installed. Checking here costs nothing and saves the whole run. x264enc comes from
# plugins-ugly and is what the PICO video path encodes with.
if ((!SKIP_TELEOP)); then
  APT=()
  command -v cmake >/dev/null || APT+=(cmake)
  command -v pkg-config >/dev/null || APT+=(pkg-config)
  pkg-config --exists gobject-introspection-1.0 2>/dev/null || APT+=(libgirepository1.0-dev)
  pkg-config --exists cairo-gobject 2>/dev/null || APT+=(libcairo2-dev)
  gst-inspect-1.0 x264enc >/dev/null 2>&1 || APT+=(gstreamer1.0-plugins-ugly)
  if ((${#APT[@]})); then
    echo "error: missing system packages for teleoperation:" >&2
    echo "         sudo apt install -y ${APT[*]}" >&2
    echo "       or re-run with --skip-teleop to install without headset support" >&2
    exit 2
  fi
  echo "  gobject-introspection + x264enc ok"
fi
FREE_GB=$(df -BG --output=avail "$CONDA_BASE" | tail -1 | tr -dc '0-9')
echo "  free disk ${FREE_GB}G  (the env lands at ~23G)"
(( FREE_GB > 30 )) || { echo "error: need >30G free" >&2; exit 2; }

say "1/8  conda env  ($ENV_NAME, python 3.11)"
prepare_env

say "2/8  Isaac Sim + Isaac Lab"
# isaacsim pins torch==2.7.0 / numpy==1.26.0 / opencv-python-headless, and pulls the whole
# CUDA 12.8 runtime with it. Installing it FIRST means every later step negotiates around
# it rather than the other way round.
run "$PIP" install --upgrade pip
run "$PIP" install "isaacsim[all,extscache]==5.1.0.0" --extra-index-url https://pypi.nvidia.com

# Isaac Lab skips both wheels when torch alone matches.
run "$PIP" install "${CFLAGS[@]}" torch torchvision --index-url https://download.pytorch.org/whl/cu128

ISAACLAB_DIR="$REPOS_DIR/IsaacLab"
if [[ ! -d "$ISAACLAB_DIR" ]]; then
  run git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
  run git -C "$ISAACLAB_DIR" checkout v2.3.2
fi
# isaaclab pins flatdict==4.0.1, an sdist whose setup.py imports pkg_resources — removed in
# setuptools 81, which build isolation always fetches. That build then fails, isaaclab.sh
# reports it and still exits 0, and the env is left with no isaaclab core.
run "$PIP" install "${CFLAGS[@]}" "setuptools<81"
run "$PIP" install "${CFLAGS[@]}" --no-build-isolation "flatdict==4.0.1"

# OMNI_KIT_ACCEPT_EULA keeps setup_vscode.py from stalling on the EULA prompt it must clear
# to import isaacsim and read ISAAC_PATH.
run env CONDA_PREFIX="$ENV_PREFIX" PATH="$ENV_PREFIX/bin:$PATH" OMNI_KIT_ACCEPT_EULA=YES \
    bash -c 'cd "$1" && ./isaaclab.sh --install none' _ "$ISAACLAB_DIR"

if ! run "$PY" -I - "$CONSTRAINTS" <<'PYEOF'
import importlib, sys
from pathlib import Path

pins = dict(line.split("==", 1) for line in Path(sys.argv[1]).read_text().splitlines()
            if line.startswith(("torch==", "torchvision==")))
for name in ("torch", "torchvision"):
    version = importlib.import_module(name).__version__
    if version != pins[name]:
        sys.exit(f"{name} {version}, expected {pins[name]}")
import isaaclab
PYEOF
then
  echo "error: Isaac Lab verification failed in $ENV_PREFIX. Check the step 2/8 install errors and retry." >&2
  exit 1
fi

say "3/8  physics + policy runtime"
# onnxruntime-gpu is pinned. Starting with version 1.27,
# PyPI switches to CUDA 13 builds, which cannot initialise on a 12.x driver.
run "$PIP" install "${CFLAGS[@]}" mujoco networkx future ipython onnxruntime-gpu

say "4/8  this repo + BHDDL"
run git -C "$REPO_ROOT" submodule update --init --recursive
run "$PIP" install "${CFLAGS[@]}" -e "$REPO_ROOT[mujoco]"
run "$PIP" install "${CFLAGS[@]}" -e "$REPO_ROOT/bhddl"

say "5/8  dora runtime + CLI"
run "$PIP" install "${CFLAGS[@]}" "dora-rs==0.5.0" "dora-rs-cli==0.5.0"

if ((SKIP_TELEOP)); then
  say "6/8  GMR (skipped)"
  say "7/8  PICO SDK + GStreamer bindings (skipped)"
else
  say "6/8  PICO streaming and neck tracking (GMR)"
  GMR_DIR="$REPOS_DIR/GMR"
  if [[ ! -d "$GMR_DIR" ]]; then
    run git clone https://github.com/YanjieZe/GMR.git "$GMR_DIR"
  fi
  run "$PIP" install "${CFLAGS[@]}" -e "$GMR_DIR"

  say "7/8  PICO SDK + GStreamer bindings"
  XRT_DIR="$REPOS_DIR/XRoboToolkit-PC-Service-Pybind"
  if [[ ! -d "$XRT_DIR" ]]; then
    run git clone https://github.com/YanjieZe/XRoboToolkit-PC-Service-Pybind.git "$XRT_DIR"
  fi
  # The wrapper ships the headers but links against the SDK from the service repo.
  PXR_DIR="$XRT_DIR/tmp/XRoboToolkit-PC-Service"
  if [[ ! -f "$XRT_DIR/lib/libPXREARobotSDK.so" ]]; then
    [[ -d "$PXR_DIR" ]] || run git clone https://github.com/XR-Robotics/XRoboToolkit-PC-Service.git "$PXR_DIR"
    run bash -c "cd '$PXR_DIR/RoboticsService/PXREARobotSDK' && bash build.sh"
    run mkdir -p "$XRT_DIR/lib"
    run cp "$PXR_DIR/RoboticsService/PXREARobotSDK/build/libPXREARobotSDK.so" "$XRT_DIR/lib/"
  fi
  # Ubuntu 22.04's system pybind11 (2.9) does not support Python 3.11.
  if ((!DRY_RUN)); then
    PB=$("$PY" -c "import pybind11; print(pybind11.get_cmake_dir())" 2>/dev/null) || {
      "$PIP" install "${CFLAGS[@]}" pybind11
      PB=$("$PY" -c "import pybind11; print(pybind11.get_cmake_dir())"); }
    rm -rf "$XRT_DIR/build"
    CMAKE_PREFIX_PATH="$PB" pybind11_DIR="$PB" "$PIP" install "${CFLAGS[@]}" --no-build-isolation "$XRT_DIR"
  else
    echo "  + build xrobotoolkit_sdk from $XRT_DIR with CMAKE_PREFIX_PATH=<env pybind11>"
  fi

  # PyGObject 3.52+ needs girepository-2.0, which Ubuntu 22.04 does not ship.
  run "$PIP" install "${CFLAGS[@]}" "pygobject<3.52"
fi

say "8/8  verify"
if ((DRY_RUN)); then echo "  + run the health check"; exit 0; fi
SKIP_TELEOP="$SKIP_TELEOP" OMNI_KIT_ACCEPT_EULA=YES "$PY" - <<'PYEOF'
import importlib, os, sys, tempfile
bad = []
core = ["mujoco", "isaacsim", "isaaclab", "numpy", "torch", "cv2",
        "onnxruntime", "dora", "pyarrow", "bhddl", "behavior_humanoid",
        "imageio", "imageio_ffmpeg", "av"]
teleop = [] if os.environ.get("SKIP_TELEOP") == "1" else ["xrobotoolkit_sdk", "gi",
                                                          "general_motion_retargeting"]
for m in core + teleop:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append((m, f"{type(e).__name__}: {e}"))
import numpy, torch, cv2, mujoco, onnxruntime as ort
import av, imageio.v2 as imageio, imageio_ffmpeg
print(f"  python {sys.version.split()[0]}")
print(f"  mujoco {mujoco.__version__}  torch {torch.__version__}  numpy {numpy.__version__}")
print(f"  cv2 {cv2.__version__}  onnxruntime {ort.__version__}")

# The two failure modes that a plain import check cannot see, both of which have bitten
# this env before and both of which look fine until something silently runs on CPU or
# renders grey.
assert numpy.__version__.startswith("1."), f"numpy {numpy.__version__} breaks Isaac's C ABI"
cud = torch.backends.cudnn.version()
assert cud == 90701, (f"cudnn {cud}, expected 90701 — a CUDA 13 cudnn wheel has probably "
                      f"overwritten the CUDA 12 one at nvidia/cudnn/lib")
assert hasattr(cv2, "imshow"), "headless opencv won the cv2/ directory; the viewer nodes need the GUI build"
assert "CUDAExecutionProvider" in ort.get_available_providers(), "onnxruntime has no CUDA EP"
print("  numpy<2 ok · cudnn 9.7.1 ok · cv2 GUI ok · onnxruntime CUDA EP ok")

# The recorder encodes each episode's rgb.mp4 through imageio's ffmpeg backend and reads the
# frame count back with av before publishing. All three import cleanly with no encoder behind
# them, so a broken one shows up as a discarded episode at the end of a run, not at import.
with tempfile.TemporaryDirectory() as td:
    mp4 = os.path.join(td, "probe.mp4")
    w = imageio.get_writer(mp4, fps=30, codec="libx264", macro_block_size=1, quality=None,
                           pixelformat="yuv420p", ffmpeg_log_level="error")
    for i in range(4):
        w.append_data(numpy.full((64, 64, 3), i * 60, numpy.uint8))
    w.close()
    with av.open(mp4) as container:
        got = sum(1 for _ in container.decode(video=0))
    assert got == 4, f"libx264 round-trip returned {got}/4 frames — rgb.mp4 recording is broken"
print(f"  libx264 encode + av readback ok ({os.path.basename(imageio_ffmpeg.get_ffmpeg_exe())})")
if bad:
    print("\n  MISSING:")
    for m, e in bad:
        print(f"    {m}: {e}")
    sys.exit(1)
PYEOF

if ((SKIP_TELEOP)); then
  next_steps isaac
else
  next_steps teleop
fi

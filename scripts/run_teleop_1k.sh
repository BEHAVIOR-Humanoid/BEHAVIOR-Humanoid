#!/usr/bin/env bash
# Launch the live PICO SMPL teleop pipeline (dataflows/smpl_live_split_1k.yml).
#
# Usage:
#   ./bh teleop                                  # all defaults
#   ./bh teleop -a pick_grocery_from_left_shelf_to_cart
#   ./bh teleop --3rd 0 --ego 1 -d cuda:0 \
#               -o /data/run1 --author alice
#   ./bh teleop -m smpl --variant low_latency    # low-latency human encoder
#   ./bh teleop -m smpl --variant v1_1           # SONIC v1.1 human encoder
#
# Flags:
#   -a, --activity   SIM_BHDDL_ACTIVITY    BHDDL task from bhddl/bhddl/task_to_scene_mapping.json
#   -p, --problem    SIM_BHDDL_PROBLEM     which problem<N>.bhddl of the task (default 0)
#   -m, --mode       SIM_ENCODER_MODE     live encoder: 'smpl'
#       --variant    SIM_SONIC_VARIANT    'release', 'low_latency', or 'v1_1'
#                                       (default 'release')
#                                         (`low_latency` shortens ref windows)
#       --3rd        SIM_EMIT_VISION_3RD  "1" 3rd-person window, "0" off
#       --ego        SIM_EMIT_VISION_EGO  "1" egocentric window, "0" off
#       --verbose                          Show the full Dora log, including goal details and timings.
#       --debug      SIM_EMIT_VISION_DEBUG "1" Isaac Kit free-orbit viewer, "0" off (default)
#       --render-mode BH_ISAAC_RENDER_MODE  isaac RTX preset: 'quality' (default),
#                                          'balanced', or 'performance'.
#       --solver     BH_PHYSICS_SOLVER    newton (default), pgs, or cg. Changing solvers changes the dynamics.
#       --quality    shorthand for --render-mode quality
#   -d, --device     SIM_DEVICE           SONIC policy device (e.g. cuda:0)
#   -o, --out        RECORDER_OUT_DIR     recording output root
#       --hz         RECORDER_HZ          the live dataflow requires 50 Hz
#       --author     RECORDER_AUTHOR      author in data.npz
#       --seed       BH_BHDDL_SEED         fixed BHDDL layout seed (default: random each launch)
#       --wrist      BH_WRIST_CAMERA      "1" mount D405s on both wrists (default), "0" none.
#                                       Teleop shows the mounts and simulates collisions.
#                                       It does not stream wrist views.
#       --wrist-camera BH_WRIST_CAMERA    pick the preset instead of the default, e.g. 'd405'
set -euo pipefail

# Use an absolute path for the default RECORDER_OUT_DIR because Dora resolves
# relative node paths against dataflows/.
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

verbose=0
SIM_BHDDL_ACTIVITY="${SIM_BHDDL_ACTIVITY:-pour_wine_into_glass}"
SIM_BHDDL_PROBLEM="${SIM_BHDDL_PROBLEM:-0}"
SIM_ENCODER_MODE="${SIM_ENCODER_MODE:-smpl}"
SIM_SONIC_VARIANT="${SIM_SONIC_VARIANT:-release}"
SIM_EMIT_VISION_3RD="${SIM_EMIT_VISION_3RD:-0}"
SIM_EMIT_VISION_EGO="${SIM_EMIT_VISION_EGO:-1}"
SIM_EMIT_VISION_DEBUG="${SIM_EMIT_VISION_DEBUG:-0}"
BH_ISAAC_RENDER_MODE="${BH_ISAAC_RENDER_MODE:-quality}"
BH_PHYSICS_SOLVER="${BH_PHYSICS_SOLVER:-newton}"
SIM_DEVICE="${SIM_DEVICE:-cuda:0}"
RECORDER_OUT_DIR="${RECORDER_OUT_DIR:-$REPO_ROOT/collected_data}"
RECORDER_AUTHOR="${RECORDER_AUTHOR:-dora-rs recorder}"
RECORDER_HZ="${RECORDER_HZ:-50}"
BH_BHDDL_SEED="${BH_BHDDL_SEED:-}"
BH_WRIST_CAMERA="${BH_WRIST_CAMERA:-1}"

EGL_VENDOR_DIR="${EGL_VENDOR_DIR:-/usr/share/glvnd/egl_vendor.d}"
__EGL_VENDOR_LIBRARY_DIRS="${__EGL_VENDOR_LIBRARY_DIRS:-$EGL_VENDOR_DIR}"
MUJOCO_GL="${MUJOCO_GL:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

# --- parse flags ----------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -a|--activity|-p|--problem|-m|--mode|--variant|--3rd|--ego|--debug|--render-mode|--solver|-d|--device|-o|--out|--hz|--author|--seed|--wrist|--wrist-camera)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "error: $1 requires a value" >&2
        exit 2
      fi ;;
  esac
  case "$1" in
    -a|--activity) SIM_BHDDL_ACTIVITY="$2";   shift 2 ;;
    -p|--problem)  SIM_BHDDL_PROBLEM="$2";    shift 2 ;;
    -m|--mode)     SIM_ENCODER_MODE="$2";    shift 2 ;;
    --variant)     SIM_SONIC_VARIANT="$2";   shift 2 ;;
    --3rd)         SIM_EMIT_VISION_3RD="$2"; shift 2 ;;
    --ego)         SIM_EMIT_VISION_EGO="$2"; shift 2 ;;
    --verbose)     verbose=1;               shift ;;
    --debug)       SIM_EMIT_VISION_DEBUG="$2"; shift 2 ;;
    --quality)     BH_ISAAC_RENDER_MODE="quality"; shift ;;
    --render-mode) BH_ISAAC_RENDER_MODE="$2"; shift 2 ;;
    --solver)      BH_PHYSICS_SOLVER="$2"; shift 2 ;;
    -d|--device)   SIM_DEVICE="$2";          shift 2 ;;
    -o|--out)      RECORDER_OUT_DIR="$2";    shift 2 ;;
    --hz)          RECORDER_HZ="$2";         shift 2 ;;
    --author)      RECORDER_AUTHOR="$2";     shift 2 ;;
    --seed)        BH_BHDDL_SEED="$2";        shift 2 ;;
    --wrist)       BH_WRIST_CAMERA="$2";     shift 2 ;;
    --wrist-camera) BH_WRIST_CAMERA="$2";     shift 2 ;;
    -h|--help)
      sed -n '1d; /^[^#]/q; p' "$0"; exit 0 ;;
    *)
      echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done

# Preserve the historical single-GPU default. Respect scheduler masks and
# explicit nonzero device choices.
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" && "$SIM_DEVICE" == cuda:0 ]]; then
  export CUDA_VISIBLE_DEVICES=0
fi
if [[ -n "$BH_BHDDL_SEED" && ! "$BH_BHDDL_SEED" =~ ^[0-9]+$ ]]; then
  echo "error: --seed must be a nonnegative integer" >&2
  exit 2
fi

# Dora tries `uv python find` before PATH. An active venv takes precedence over Conda.
unset VIRTUAL_ENV PYTHONHOME
BH_CONDA_ENV="${BH_CONDA_ENV:-bh}"
if [[ "${CONDA_DEFAULT_ENV:-}" != "$BH_CONDA_ENV" || -z "${CONDA_PREFIX:-}" ]]; then
  echo "error: activate the '$BH_CONDA_ENV' environment first: conda activate $BH_CONDA_ENV" >&2
  exit 1
fi
export PATH="$CONDA_PREFIX/bin:$PATH"
BH_PYTHON="$CONDA_PREFIX/bin/python"
BH_DORA="$CONDA_PREFIX/bin/dora"

case "$SIM_ENCODER_MODE" in
  smpl) : ;;
  *) echo "error: --mode must be 'smpl' for live teleop, got '$SIM_ENCODER_MODE'" >&2; exit 2 ;;
esac
case "$SIM_SONIC_VARIANT" in
  release|low_latency|v1_1) : ;;
  *) echo "error: --variant must be 'release', 'low_latency', or 'v1_1', got '$SIM_SONIC_VARIANT'" >&2; exit 2 ;;
esac
if [[ ! "$SIM_BHDDL_PROBLEM" =~ ^[0-9]+$ ]]; then
  echo "error: --problem must be a problem index (0, 1, ...), got '$SIM_BHDDL_PROBLEM'" >&2
  exit 2
fi
PROBLEM_FILE="$REPO_ROOT/bhddl/bhddl/activity_definitions/$SIM_BHDDL_ACTIVITY/problem$SIM_BHDDL_PROBLEM.bhddl"
if [[ ! "$SIM_BHDDL_ACTIVITY" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "error: invalid task name. Run ./bh tasks" >&2
  exit 2
fi
if [[ ! -f "$PROBLEM_FILE" ]]; then
  echo "error: no problem$SIM_BHDDL_PROBLEM.bhddl for activity '$SIM_BHDDL_ACTIVITY' ($PROBLEM_FILE)" >&2
  exit 2
fi
# Make a user-supplied relative -o absolute (against the dir you invoked from),
# so it never gets misresolved against the dataflow dir by dora.
case "$RECORDER_OUT_DIR" in
  /*) : ;;                                    # already absolute
  *)  RECORDER_OUT_DIR="$(pwd)/$RECORDER_OUT_DIR" ;;
esac

export SIM_BHDDL_ACTIVITY SIM_BHDDL_PROBLEM SIM_SONIC_VARIANT
export SIM_EMIT_VISION_3RD SIM_EMIT_VISION_EGO SIM_EMIT_VISION_DEBUG SIM_DEVICE
export BH_ISAAC_RENDER_MODE
export BH_PHYSICS_SOLVER
export RECORDER_OUT_DIR RECORDER_AUTHOR RECORDER_HZ
export EGL_VENDOR_DIR __EGL_VENDOR_LIBRARY_DIRS MUJOCO_GL LD_LIBRARY_PATH
export BH_BHDDL_SEED BH_PYTHON BH_WRIST_CAMERA

# Run from the repo root so the YAML's ../ relative node paths resolve.
cd "$REPO_ROOT"

case "$BH_PHYSICS_SOLVER" in
  pgs|newton|cg) : ;;
  *) echo "error: --solver must be 'pgs', 'newton' or 'cg', got '$BH_PHYSICS_SOLVER'" >&2; exit 2 ;;
esac
case "$BH_ISAAC_RENDER_MODE" in
  performance|balanced|quality) : ;;
  *) echo "error: --render-mode must be 'performance', 'balanced' or 'quality', got '$BH_ISAAC_RENDER_MODE'" >&2; exit 2 ;;
esac

export BH_TELEOP_LAUNCH="$(cat <<EOF
[run_teleop] activity=$SIM_BHDDL_ACTIVITY problem=$SIM_BHDDL_PROBLEM device=$SIM_DEVICE
[run_teleop] runtime=$BH_PYTHON
[run_teleop] encoder: mode=$SIM_ENCODER_MODE variant=$SIM_SONIC_VARIANT
[run_teleop] views: 3rd=$SIM_EMIT_VISION_3RD ego=$SIM_EMIT_VISION_EGO debug=$SIM_EMIT_VISION_DEBUG
[run_teleop] out=$RECORDER_OUT_DIR hz=$RECORDER_HZ author=$RECORDER_AUTHOR
[run_teleop] bhddl_seed=${BH_BHDDL_SEED:-<random each launch>}
[run_teleop] wrist_camera=${BH_WRIST_CAMERA:-0} (1 = D405 on both wrists, 0 = none)
[run_teleop_1k] renderer backend: isaac render_mode=$BH_ISAAC_RENDER_MODE
EOF
)"
set -- "$BH_DORA" run dataflows/smpl_live_split_1k.yml
if [[ "$verbose" == 1 ]]; then
  set -- --verbose "$@"
fi
exec "$BH_PYTHON" -m behavior_humanoid.teleop.session "$@"

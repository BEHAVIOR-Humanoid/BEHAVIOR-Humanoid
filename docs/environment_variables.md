# Environment variables

These defaults apply to [`./bh`](../bh) from the repo root. A command-line flag
overrides its matching variable. Use `./bh teleop --help` for the flags.
See the [setup guide](simulator.md#install) for prerequisites.

## Paths and rendering

| Variable | Default | Use |
|---|---|---|
| `BH_ROOT` | Repo root | Simulator checkout with the pinned `bhddl/` submodule. |
| `BHP_REPO_ROOT` | The only Policy checkout next to this repo | Absolute path to the [Policy repo](simulator.md#train-or-evaluate-a-policy) for **Install Environment**. |
| `BH_CONDA_ENV` | `bh` | Environment created by `./install.sh --name NAME`. |
| `CONDA_BASE` | `$HOME/miniconda3` for installation | Conda installation root containing `etc/profile.d/conda.sh`. |
| `BHDDL_ASSET_ROOT` | `assets/` | Directory with matching `g1/`, `objects/`, and `scenes/` packs. |
| `SONIC_ENCODER_PATH`, `SONIC_DECODER_PATH` | [Variant directory](simulator.md#assets-and-checkpoints) | Absolute paths to a matching pair of ONNX files for teleoperation. |
| `EGL_VENDOR_DIR` | `/usr/share/glvnd/egl_vendor.d` | Directory with `10_nvidia.json`. An explicit `__EGL_VENDOR_LIBRARY_DIRS` takes precedence. |
| `BH_ISAAC_RENDER_MODE` | `quality` | `--render-mode` selects `performance`, `balanced`, or `quality` for Isaac. |
| `BH_PHYSICS_SOLVER` | `newton` | `--solver` selects `newton`, `pgs`, or `cg`. Keep the solver fixed when comparing runs. |

## Teleoperation and recording

[`./bh teleop`](../bh) starts the [Dora dataflow](../dataflows/smpl_live_split_1k.yml)
and records successful episodes automatically.

| Variable | Default | Use |
|---|---|---|
| `SIM_BHDDL_ACTIVITY` | See `scripts/run_teleop_1k.sh` | `--activity` selects a [BHDDL task](simulator.md#choose-a-task). |
| `SIM_BHDDL_PROBLEM` | `0` | `--problem N` loads `problem<N>.bhddl` for that task. |
| `BH_BHDDL_SEED` | Random per launch | `--seed` fixes the layout and texture sequence. |
| `SIM_SONIC_VARIANT` | `release` | `--variant` selects `release`, `low_latency`, or `v1_1`. |
| `SIM_DEVICE` | `cuda:0` | `--device` sets the SONIC device. The launcher respects CUDA_VISIBLE_DEVICES. MUJOCO_EGL_DEVICE_ID selects the EGL device. |
| `SIM_EMIT_VISION_EGO`, `SIM_EMIT_VISION_3RD`, `SIM_EMIT_VISION_DEBUG` | `1`, `0`, `0` | `--ego` and `--3rd` toggle the stereo and follow-camera windows. `--debug` opens Isaac Kit's free-orbit viewer. |
| `BH_WRIST_CAMERA` | `1` | `--wrist 1` mounts D405s. Use `--wrist 0` for the plain G1. |
| `SIM_RENDER_READY_TIMEOUT_S` | `180` | Seconds that physics waits for Isaac before continuing. Allow more time on a cold start. |
| `SIM_COORDINATED_PAUSE` | `1` | Set to `0` to keep physics running with the last command during pause. |
| `BH_GOAL_HOLD_TICKS` | `50` | Consecutive task checks required for success at 50 Hz. |
| `SIM_RESET_AFTER_SUCCESS_S` | `0` | Seconds to wait after confirmed success before reset. |
| `RECORDER_OUT_DIR` | `collected_data/` | `--out` sets the session root. |
| `RECORDER_AUTHOR` | `dora-rs recorder` | `--author` sets the author in episode metadata. |
| `RECORDER_HZ` | `50` | The recorder requires 50 Hz to match the simulator snapshots. |
| `RECORDER_RESIZE` | `424x240` | Per-eye size in `rgb.mp4`. The headset stream keeps its own resolution. |
| `RECORDER_RGB_WAIT_MS`, `RECORDER_RGB_BUFFER` | `250`, `32` | Maximum wait in milliseconds and buffer capacity for matching images to snapshots. |
| `RECORDER_VIDEO_CRF`, `RECORDER_VIDEO_PRESET`, `RECORDER_VIDEO_PIX_FMT` | `14`, `veryfast`, `yuv420p` | H.264 settings. Use even frame dimensions with `yuv420p`. |
| `RECORDER_WRITE_VIDEO_3RD` | `0` | Set to `1` with Isaac and `--3rd 1` to save `vision_3rd.mp4`. |

## PICO tracking and video

| Variable | Default | Use |
|---|---|---|
| `TELEOP_HZ` | `100` | Tracking polls per second. |
| `XRT_STALE_MS` | `250` | Warn after this many milliseconds without fresh tracking data. |
| `PICO_HOST`, `PICO_CMD_PORT` | `0.0.0.0`, `13579` | TCP address and port for the headset's `OPEN_CAMERA` request. |
| `PICO_STREAM_HOST` | Address in `OPEN_CAMERA` | Override the headset IP for the outgoing video connection. |
| `PICO_STREAM_PORT` | `12345` | TCP listening port for video when `PICO_CMD_PORT=0` disables the command channel. |
| `PICO_FPS`, `PICO_BITRATE` | `60`, `4000000` | Initial encoder frame rate and bits per second. The headset can override both. |

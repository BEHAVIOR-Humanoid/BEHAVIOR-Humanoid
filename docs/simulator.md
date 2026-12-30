# Run the BEHAVIOR Humanoid simulator

For the default installation, follow the [Quick start](../README.md#quick-start).
Run the commands below from the simulator repo root unless noted otherwise.

[Terminal menu](#terminal-menu) · [Install](#install) · [Download assets](#assets-and-checkpoints) ·
[Run a task](#run-the-simulator) · [Record with PICO](#teleoperate-and-record) ·
[Inspect a recording](#recorded-data) · [Run a policy](#run-a-policy) ·
[Troubleshoot](#troubleshooting)

## Terminal menu

Run `./bh` in an interactive terminal. With system Python 3.9 or later, you can
open the menu without activating conda. If the simulator environment is missing,
the menu highlights **Install Environment**. The installer returns you to the shell.

Press **Enter** to skip the intro. Use **↑** and **↓** to move and **Enter** to select.
On **Environment Check**, use **←** or **→** to change the check mode.
Press **Esc** to go back or **q** to quit.

If **Teleoperation** is dimmed on the main menu, press **Enter** to open setup directly.
If you already set up PICO, press **c** when offered to continue to scene selection.

**Download** looks for `hf` in `bh_policy`, then in the simulator environment (`bh` or `BH_CONDA_ENV`), then on `PATH`.

### Download the dataset

Choose **Download** > **Training Dataset** for the [LeRobot demonstrations](https://huggingface.co/datasets/Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid).
If the Hugging Face CLI is missing, follow the setup instructions in **Download**.

1. Under **Single Task** (the default), select a scene and task. To download more, choose **Entire Scene** or **Full Dataset**.
2. Keep `~/datasets/BEHAVIOR-Humanoid` or press **Ctrl+U** to clear it and type a new path. Press **Enter** to save.
3. Press **y** to confirm. For **Full Dataset**, type `ALL` at the next prompt and press **Enter**.
   To cancel a download in progress, press **Esc**.
4. **Download Complete** shows the absolute path to the task, scene, or full dataset. Press **Esc** to return.

### Train or evaluate a policy

Follow the [Policy quick start](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy#set-up-training-environment)
to install your model, train it with `bhp-train`, or [run a checkpoint](#run-a-policy) with `bhp-infer`.
If the repos are not side by side or you have multiple Policy checkouts,
export `BHP_REPO_ROOT` with the absolute path to your Policy checkout before opening `./bh`.

## Install

For the full installation, use an NVIDIA driver that supports CUDA 12.8.
Allow more than 30 GB of free space for installation, plus space for assets and recordings.

For PICO, install CMake, `pkg-config`, the GObject introspection and Cairo
development packages, and GStreamer with `x264enc`. The installer lists any
missing Ubuntu packages. Install the XRoboToolkit PC Service application
separately.

[The installer](../install.sh) creates or reuses the Python 3.11 `bh` environment
and initializes the pinned [BHDDL release](https://github.com/Behavior-Humanoid/BHDDL/tree/main).
The full installation includes MuJoCo, Isaac Sim, and PICO teleoperation.
Run `./install.sh --help` for custom paths and environment names.
For later package installs, use `pip install -c constraints.txt` to keep the
[pinned dependency versions](../constraints.txt).

### Headless simulation

For a CPU-only demo without Isaac Sim or PICO, run these commands from the simulator root.

```bash
export CONDA_BASE="$(conda info --base)"
./install.sh --mujoco-only
conda activate bh
./bh validate --all
```

Expect `50/50 tasks valid` before downloading assets. Then use `./bh` to
[download the assets](#assets-and-checkpoints), select `mujoco` in **Environment Check**
and [run the five-step demo](#run-the-simulator).

### Isaac Sim from the command line

If you accept the NVIDIA Isaac Sim EULA, run `export CONDA_BASE="$(conda info --base)"`
and choose one installer from the simulator root.

- `./install.sh` runs the full **Simulator** setup.
- `./install.sh --skip-teleop` installs MuJoCo and Isaac Sim for rollouts without PICO.

## Assets and checkpoints

If **Download** is dimmed, install the Hugging Face CLI and reopen the menu.

```bash
conda activate "${BH_CONDA_ENV:-bh}"
python -m pip install -c constraints.txt huggingface_hub
./bh
```

If the [simulation assets](https://huggingface.co/datasets/Stanford-Behavior-Humanoid/Assets)
require authentication, run `hf auth login` first.
In `./bh`, choose **Download** > **Simulation Assets**.
Check the destination. The download can replace local files with the same names.
It always uses `assets/` at the repo root and leaves `BHDDL_ASSET_ROOT` and SONIC overrides unchanged.
Press **y** to download about 5.5 GB. Press **Esc** or **Ctrl+C** to cancel.

If **Teleoperation** finds missing files, the menu offers the same download.
After it finishes, press **Esc** to return to your task. Start again when ready.

You can also run the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
directly from the repo root. If you have `uv` but no `hf`, use `uvx hf` in place of `hf`.

```bash
hf download Stanford-Behavior-Humanoid/Assets --repo-type dataset --local-dir assets
```

Run the check for your installation. Skip the Isaac Sim check if you use a separate renderer.

| Installation | Check |
| --- | --- |
| **Simulator** or `./install.sh` | `./bh doctor --mode teleop` |
| `./install.sh --skip-teleop` | `./bh doctor --mode isaac` |
| `./install.sh --mujoco-only` | `./bh doctor --mode mujoco` |

No extraction is needed. The robot, objects, five scenes, and SONIC weights
should appear under a single `assets/` directory.

```
Behavior-Humanoid/
├── bh
└── assets/
    ├── g1/
    │   ├── g1_29dof_with_twist2_neck.xml
    │   └── g1_29dof_with_twist2_neck_wrist_d405.xml
    ├── objects/
    ├── scenes/office/layout.json
    └── SONIC_ckpts/
        ├── model_encoder.onnx
        └── model_decoder.onnx
```

If you keep the scene pack elsewhere, set `BHDDL_ASSET_ROOT` to the directory
containing `g1/`, `objects/`, and `scenes/`. SONIC still looks for its weights
under the repo's `assets/SONIC_ckpts/` by default.

Teleoperation loads `model_encoder.onnx` and `model_decoder.onnx` as a pair.
Choose a SONIC variant with `./bh teleop --variant NAME`.

| Variant | SMPL reference | Directory under `assets/` |
| --- | --- | --- |
| `release` (default) | 10 frames | `SONIC_ckpts/` |
| `low_latency` | 4 frames for a shorter lookahead | `SONIC_ckpts/low_latency/` |
| `v1_1` | 10 frames without reference root height | `SONIC_ckpts/v1_1/` |

If you move the weights, set both `SONIC_ENCODER_PATH` and `SONIC_DECODER_PATH`
to absolute paths for the selected variant. Mixing variants can produce
incorrect motion.

## Run the simulator

Advance the Office scene for five control ticks without a headset.

```bash
./bh demo --activity make_coffee --problem 0 --seed 7 --steps 5
```

The demo uses the current joint positions as targets. It checks that the
simulator can step without trying to complete the task. Expect output like this.

```text
make_coffee problem=0 seed=7 stages=11
  ticks=5 stage=0 success=False failure=none
```

For a control loop, run `python examples/control.py`. The [Python API](python.md)
describes the joint targets, observations, and success checks. Each `env.step()`
advances 20 MuJoCo substeps at 1 kHz and checks the task goal once.

### Choose a task

List the Office tasks, inspect the goals for making coffee, and check all
50 task definitions without loading the scenes.

```bash
./bh tasks --scene Office
./bh info make_coffee
./bh validate --all
```

The last command should print `50/50 tasks valid`. Check the `problems` list
in `./bh tasks` before selecting a problem number.

| Scene | Example activity |
| --- | --- |
| House | `put_shoes_onto_shelf` |
| Office | `make_coffee` |
| Restaurant | `tap_beer` |
| Supermarket | `pick_grocery_from_left_shelf_to_cart` |
| Warehouse | `catch_falling_box_from_shelf` |

To load each task in MuJoCo, run `./bh validate --all --simulate --seeds 0`.
This takes longer than checking the definitions alone.

### Repeat a layout

Keep the same assets and pass the same `--activity`, `--problem`, and `--seed`
to `./bh demo` or `./bh teleop`. Change the seed to sample another layout.
Depending on the task, the simulator can vary object poses, identities, and
textures. Teleoperation picks a random seed when you omit `--seed`.

## Teleoperate and record

`./bh doctor --mode teleop` checks the packages, GPU, SONIC weights, Dora CLI,
and video encoder. Check tracking and live video separately.

### Connect the headset

1. Connect your workstation and headset to the same network. On the workstation,
   run `ifconfig`. Find the Wi-Fi or Ethernet interface on the headset's network.
   Use the IPv4 address after `inet`. If `ifconfig` is unavailable, run
   `ip -4 addr` and use the address before the slash.
2. Open XRoboToolkit PC Service. Enter the workstation address under **PC Service**.
3. Connect the XRoboToolkit headset app to the service. Check that both controllers
   and both ankle trackers appear. Complete the T-pose calibration.
4. In PC Service, enable **Head**, **Controller**, and **Hand** under **Tracking**.
   Select **Full-Body** and enable **Send**. Check that the **FPS** counter updates.

For a wired connection, read [the Ethernet setup script](../scripts/setup_pico_ethernet.sh)
before running it. It changes network sharing and disables headset Wi-Fi by default.

### Record the first episode

In `./bh`, choose **Teleoperation** and select a scene. Highlight a task and press **i**
to see its objects, goals, and stages. Press **Esc** to return to the same task.
Press **Enter** on the task to start `./bh teleop -a ACTIVITY`.

To set a seed or recording options, run the command directly.

```bash
./bh teleop --activity make_coffee --problem 0 --seed 7 \
	--out collected_data --author "$USER"
```

1. When the terminal shows `Waiting for XR OPEN_CAMERA`, enter the workstation
   address under **Camera** in PC Service. Click **Listen**.
2. Wait for stereo video in the headset. Press **A** on the right controller
   to start. The robot blends into your pose over one second.
3. Complete the task and hold the goal for 50 consecutive checks, about one second.
   Look for `Saved` and `episode_0000` in the terminal. The simulator resets to idle.
4. Press **A** for another attempt or **Ctrl+C** to stop. A manual reset,
   timeout, or failure discards the unfinished attempt.

The terminal shows the recording state and task progress as completed stages
and a percentage. If you redirect output, you get plain text events.
The `Log` line gives the path to the full session log. Add `--verbose` to
stream the node logs to the terminal. Use `--debug 1` to open the Isaac Kit viewer.

| Control | Effect |
| --- | --- |
| Right **A** | Start, pause, or resume. By default, pause freezes physics and keeps the episode open. |
| Index trigger | Close the corresponding hand. |
| Grip | Open the corresponding hand. |
| Right stick click or **Space** in the focused Isaac camera window | Discard the current attempt and reset to idle. |
| Left controller `key_one` or terminal **Ctrl+C** | End the session and discard the unfinished attempt. |

The default `--wrist 1` mounts both D405 cameras on the G1. Their housings
appear in the scene and affect collisions. The headset and recorder receive
the stereo head view. Teleoperation does not save separate wrist videos.

Use `--ego 0 --3rd 0 --debug 0` to disable local windows while streaming to the
headset. For a reusable configuration, run `./bh --config examples/session.toml teleop`.
Command-line flags override [environment variables](environment_variables.md),
which override [the TOML file](../examples/session.toml). Run `./bh teleop --help`
for all flags.

## Recorded data

The `Output` line shows the session directory. Replace
`make_coffee_YYYYMMDD_HHMM` with that directory name, including any suffix.

```bash
./bh inspect --dataset collected_data/make_coffee_YYYYMMDD_HHMM/episode_0000
```

The output includes the task, frame count, stage count, and success.

| File | Contents |
| --- | --- |
| `data.npz` | Robot and object states, applied controls, timestamps, task progress, and episode metadata. |
| `rgb.mp4` | Side-by-side stereo video at 50 fps, 424 × 240 pixels per eye by default. |
| `replay.npz` | Additional scene and object data when available. |

![Physics sends the same snapshot to Isaac Sim and the recorder. The recorder matches the stereo image by snapshot ID.](teleop_dataflow.svg)

In the [Dora dataflow](../dataflows/smpl_live_split_1k.yml), the teleoperation
node polls PICO at 100 Hz. SONIC sends a `control_bundle` to physics at 50 Hz.
Physics sends the same `record_snapshot` to Isaac Sim and the recorder.
Each snapshot pairs robot and object states with task progress and the control
that physics applied. The recorder matches the stereo image by `snapshot_id`.

Video frame `k` corresponds to row `k` in `data.npz`. If no matching image
arrives in time, `has_rgb[k]` is false. The recorder repeats the previous
image or uses black until the first match. Check `has_rgb` when you need fresh
frames. The recorder only publishes an episode if the video and row counts agree.

New recordings leave `meta_json.text` empty. The
[Policy language catalog](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy/tree/main/src/behavior_humanoid_policy/stage_language_catalog)
provides one full-task instruction per episode. See
[the recording schema](../behavior_humanoid/recording/episode_io.py) for the saved fields.

## Run a policy

Rollouts reuse Isaac Sim in `bh` from [Simulator or `./install.sh --skip-teleop`](#install).
The MuJoCo-only setup lacks Isaac Sim.

If you skipped [Policy setup in the menu](#train-or-evaluate-a-policy),
[prepare the evaluator](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy/blob/main/docs/quickstart.md#prepare-the-simulator)
once. Keep the pinned BHDDL submodule and [assets](#assets-and-checkpoints)
in this checkout. For other policies, see [rollout environments](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy/blob/main/docs/rollout.md#rollout-environments).

Run this check from the Policy repo with the
[ACT checkpoint](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy/blob/main/docs/quickstart.md#find-the-act-checkpoint)
from the `make_coffee` example.
The example assumes the repositories are side by side. Adjust `BH_REPO_ROOT` for a different location and choose a new output directory.

```bash
conda activate bh_policy
export BH_REPO_ROOT="$(dirname "$PWD")/Behavior-Humanoid"
bhp-infer --policy act --checkpoint "$PWD/runs/coffee-act/train/checkpoints/010000" \
	--activity make_coffee --n-tries 1 --seed 7 --max-ticks 8 \
	--video --out ./coffee-rollout -- --sonic-device cpu
```

This short run checks that the policy receives images and the simulator
applies its actions. Look for `max_ticks` in
`coffee-rollout/trials/trial_0000/trial.json`. For a full trial, omit
`--max-ticks 8` and use a new output directory.

### Read the results

In `metrics.json`, check `aggregate.crashed` before you compare trials.
The `success_rate` field reports the fraction of successful attempts.
The `mean_final_progress` field reports the average fraction of stages completed.

### Robot control

ACT predicts 80 values per action. SONIC decodes a 64-dimensional motion token
into body joint targets. The remaining values control each hand (7 per hand)
and the neck (2). MuJoCo applies the commands, and Isaac Sim supplies the
next observation. The wrist-trained ACT policy uses the left eye and both
wrist cameras.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `hf download` returns 401 | Sign in with an account that has access to the asset pack. Check the account with `hf auth whoami`. |
| `./bh doctor` reports missing assets | Check the [asset layout](#assets-and-checkpoints). The robot XML should be under `assets/g1/`. Running the download from inside `assets/` creates an extra `assets/` level. |
| BHDDL cannot be imported | Run `git submodule update --init bhddl` from this checkout and rerun the installer. |
| The headset tracks motion but shows no video | Check **Camera** in PC Service. The headset must reach TCP port 13579 on the workstation. The workstation must reach the address and port in `OPEN_CAMERA`. |
| Isaac is still loading when physics starts | Physics waits 180 seconds by default, warns, then continues. For a cold start, run `export SIM_RENDER_READY_TIMEOUT_S=600` before launch. Wait for stereo video before pressing **A**. |
| The terminal reports stale tracking | Pause and check the tracking feed. The warning starts after 250 ms without a fresh pose. |
| A node misses its target rate | Check the named node. For slow rendering, try `--render-mode performance`. |
| CUDA or EGL fails to initialize | Run `nvidia-smi`. Check `EGL_VENDOR_DIR` for `10_nvidia.json` and confirm that ONNX Runtime lists `CUDAExecutionProvider`. |

When reporting a problem, include the command, activity, problem number, seed,
and the first error from the affected node in the session log.

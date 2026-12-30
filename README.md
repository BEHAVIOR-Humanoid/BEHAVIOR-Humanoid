<p align="center">
  <a href="https://behavior-humanoid.stanford.edu/"><img src="docs/readme/behavior-humanoid.svg" width="600" alt="BEHAVIOR Humanoid"/></a>
</p>

<p align="center">
  <strong>A Large-scale Loco-manipulation Simulation Benchmark for Whole-body Intelligence</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44088"><img src="docs/readme/nav/paper.svg" width="95" height="40" alt="Paper"/></a>&thinsp;
  <a href="https://behavior-humanoid.stanford.edu/"><img src="docs/readme/nav/website.svg" width="112" height="40" alt="Website"/></a>&thinsp;
  <a href="https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy"><img src="docs/readme/nav/policy-repository.svg" width="181" height="40" alt="Policy Repository"/></a>&thinsp;
  <a href="https://behavior-humanoid.stanford.edu/documentation/"><img src="docs/readme/nav/docs.svg" width="90" height="40" alt="Docs"/></a>&thinsp;
  <a href="https://huggingface.co/datasets/Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid"><img src="docs/readme/nav/dataset.svg" width="105" height="40" alt="Dataset"/></a>&thinsp;
  <a href="https://behavior-humanoid.stanford.edu/leaderboard/"><img src="docs/readme/nav/leaderboard.svg" width="139" height="40" alt="Leaderboard"/></a>
</p>

<p align="center">
  <a href="https://behavior-humanoid.stanford.edu/#task-reel">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/readme/g1-in-motion-still.webp"/>
      <img src="docs/readme/g1-in-motion.webp" width="100%" alt="A Unitree G1 reaches for a parcel moving along a conveyor belt, serves a dish in a restaurant, and places a shoe on a shelf at home."/>
    </picture>
  </a>
</p>

**BEHAVIOR Humanoid** evaluates humanoid loco-manipulation
across [50 everyday tasks](#task-gallery) in five simulated scenes.
The [benchmark dataset](https://behavior-humanoid.stanford.edu/documentation/#dataset)
includes **10,000 demonstrations** (200 per task) totaling **161 hours**.

## <sub><img src="docs/readme/sections/news.svg" width="38" height="29" alt=""/></sub>News

- **December 30, 2026** · We released BEHAVIOR Humanoid and open-sourced the code.

## <sub><img src="docs/readme/sections/overview.svg" width="38" height="29" alt=""/></sub>Overview

[![Figure 1 from the BEHAVIOR Humanoid paper. Simulation, teleoperation, demonstrations, and policy evaluation.](docs/readme/figure-1.png)](https://arxiv.org/abs/2612.44088)

## <sub><img src="docs/readme/sections/video.svg" width="38" height="29" alt=""/></sub>Demo video

https://github.com/user-attachments/assets/1bc3932f-a6c6-44e8-ac66-be936e4507a5

[Watch on YouTube](https://www.youtube.com/watch?v=Eq4hWVi9dX0) · [MP4](https://behavior-humanoid.stanford.edu/media/demo/BEHAVIOR-Humanoid.mp4)

## <sub><img src="docs/readme/sections/trajectory.svg" width="38" height="29" alt=""/></sub>Quick start

Use Linux with Git, Python 3.9 or later, and conda. The full simulator installation requires an NVIDIA RTX GPU.
For MuJoCo alone, follow the [CPU-only setup](docs/simulator.md#headless-simulation).

Clone the benchmark and open the terminal menu.

```bash
git clone https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid.git Behavior-Humanoid
cd Behavior-Humanoid
./bh
```

1. **Install the simulator.** Choose **Install Environment → Simulator**.
   Review the commands. Press **y** if you accept the NVIDIA Isaac Sim EULA.
   The installer includes the Hugging Face CLI (`hf`).
2. **Download the assets.** Reopen `./bh` and select **Download → Simulation Assets**.
   Check the destination and press **y** to download.
   If **Download** is dimmed, [install `hf` in the simulator environment](docs/simulator.md#assets-and-checkpoints).
3. **Check the environment.** When the download finishes, press **Esc** twice to return to the main menu.
   Highlight **Environment Check**.
   Keep the default `teleop` mode and press **Enter**. Look for `Passed`.

For demonstrations only, choose [Download → Training Dataset](docs/simulator.md#download-the-dataset) in `./bh`. You can skip simulator setup.

[Record with PICO](#record-with-pico) · [Train or evaluate a policy](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy#set-up-training-environment)

## <sub><img src="docs/readme/sections/controllers.svg" width="38" height="29" alt=""/></sub>Teleoperation

[![The teleoperation node sends PICO poses to SONIC and the operator mode to the recorder. SONIC sends commands to MuJoCo at 50 Hz. Isaac Sim renders stereo video for PICO. The recorder matches frames to MuJoCo snapshots by ID.](docs/teleop_dataflow.svg)](https://behavior-humanoid.stanford.edu/documentation/#teleoperation)

### Record with PICO

[Connect the headset and trackers](docs/simulator.md#connect-the-headset).
Run `./bh` from the repo root.

1. Choose **Teleoperation** > **Office** and highlight **Make coffee**.
2. Press **i** to preview the objects, goals, and stages. Press **Esc** to return, then **Enter** to launch the task.
3. At `Waiting for XR OPEN_CAMERA`, enter the workstation address under **Camera** in XRoboToolkit PC Service. Click **Listen**.
4. When the headset shows stereo video, press **A** on the right controller to start. Hold the goal for one second. Wait for `Saved` before pressing **Ctrl+C** to stop.

See [Teleoperation](https://behavior-humanoid.stanford.edu/documentation/#teleoperation) for more details.

### CLI commands

Run these commands from the repository root without opening the menu. Use `./bh help` for the full list or see [teleoperation options](docs/simulator.md#record-the-first-episode) to set a seed or output directory.

| Command | What it does |
| --- | --- |
| `./bh inspect --dataset EPISODE` | Reports the task, frame count, stages, and success for a saved episode. |
| `./bh validate --all` | Checks all 50 task definitions without loading scenes. Add `--simulate` to step each problem in MuJoCo. |

Replace `EPISODE` with the [saved episode directory](docs/simulator.md#recorded-data). For the first successful recording, append `/episode_0000` to the path on the `Output` line.

## <sub><img src="docs/readme/sections/start.svg" width="38" height="29" alt=""/></sub>Documentation

| Topic | Guides |
| --- | --- |
| **Get started** | [Overview](https://behavior-humanoid.stanford.edu/documentation/#overview) · [Quickstart](https://behavior-humanoid.stanford.edu/documentation/#quickstart) · [Installation](https://behavior-humanoid.stanford.edu/documentation/#installation) |
| **Benchmark** | [System Overview](https://behavior-humanoid.stanford.edu/documentation/#robot) · [Teleoperation](https://behavior-humanoid.stanford.edu/documentation/#teleoperation) · [Scenes](https://behavior-humanoid.stanford.edu/documentation/#scenes) · [Tasks](https://behavior-humanoid.stanford.edu/documentation/#tasks) · [Objects](https://behavior-humanoid.stanford.edu/documentation/#objects) · [Randomization](https://behavior-humanoid.stanford.edu/documentation/#randomization) · [BHDDL](https://behavior-humanoid.stanford.edu/documentation/#bhddl) |
| **Demonstrations** | [Dataset](https://behavior-humanoid.stanford.edu/documentation/#dataset) · [Episode format](https://behavior-humanoid.stanford.edu/documentation/#data-format) |
| **Policies** | [Policy training](https://behavior-humanoid.stanford.edu/documentation/#training) · [Policy rollout](https://behavior-humanoid.stanford.edu/documentation/#rollout) |
| **Evaluation** | [Evaluation Protocol](https://behavior-humanoid.stanford.edu/documentation/#evaluation) · [Policy Submission](https://behavior-humanoid.stanford.edu/documentation/#submission) |
| **Others** | [Troubleshooting](https://behavior-humanoid.stanford.edu/documentation/#troubleshooting) |

## <sub><img src="docs/readme/sections/structure.svg" width="38" height="29" alt=""/></sub>Repository Structure

```text
bh                  Opens the terminal menu and runs simulator commands.
install.sh          Installs dependencies and initializes the BHDDL submodule.
assets/             Contains the downloaded scenes, objects, robot, and SONIC weights.
behavior_humanoid/  Provides the Python API for simulating the Unitree G1.
    envs/           Exposes tasks through Gymnasium’s reset() and step().
    sim/            Samples scenes, advances MuJoCo physics, and checks goals.
    sonic/          Turns motion references or latent codes into joint commands.
    teleop/         Manages PICO sessions and streams the robot’s camera view.
    recording/      Saves robot states, actions, and video for each episode.
    rollout/        Evaluates policies and reports success and task progress.
    nodes/          Runs tracking, control, physics, rendering, and recording.
    runtime/        Defines control messages and monitors process update rates.
    tui/            Handles setup, checks, teleoperation, and downloads.
    assets/         Stores calibrated poses for the G1 and tracking system.
bhddl/              Defines task objects, initial conditions, and goal predicates.
dataflows/          Connects the processes used for live teleoperation.
scripts/            Configures PICO Ethernet and launches teleoperation.
examples/           Shows how to step the simulator and configure a session.
docs/               Documents the simulator, Python API, and environment variables.
tests/              Tests task completion, teleoperation, recording, and evaluation.
```

## <sub><img src="docs/readme/sections/scenes.svg" width="38" height="29" alt=""/></sub>Task gallery

Each column shows the ten tasks in one scene through the G1's left head camera.
Open the image at full resolution to read the task names, or
[watch the demonstrations](https://behavior-humanoid.stanford.edu/#task-reel)
from both camera angles.

[![All 50 tasks as seen through the G1’s left head camera. Columns from left to right show the house, office, restaurant, supermarket, and warehouse.](docs/readme/tasks-ego.webp)](docs/readme/tasks-ego.webp)

## <sub><img src="docs/readme/sections/quotes.svg" width="38" height="29" alt=""/></sub>Citation

[Paper · arXiv:2612.44088](https://arxiv.org/abs/2612.44088)

```bibtex
@misc{mo2026behaviorhumanoid,
  title = {{BEHAVIOR Humanoid}: A Large-scale Loco-manipulation
           Simulation Benchmark for Whole-body Intelligence},
  author = {Mo, Pengyu and Cheng, Po-Yun and Cheng, Chao-Chin and Lin, Yu-Wei
            and Wang, Junying and Han, Evans and Xu, Peter and Yin, Shaofeng
            and Wang, Yue and Zhang, Ruohan and Liu, C. Karen and Ze, Yanjie and Wu, Jiajun},
  year = {2026},
  eprint = {2612.44088},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.44088}
}
```

## <sub><img src="docs/readme/sections/thanks.svg" width="38" height="29" alt=""/></sub>Acknowledgements

We thank Lightwheel for providing the simulation assets and for their substantial work on collecting the demonstration data and testing the benchmark tasks.

<p align="left">
  <a href="https://lightwheel.ai/"><img src="docs/readme/lightwheel.svg" width="184" alt="Lightwheel"/></a>
</p>

Join the [community on Discord](https://discord.gg/fx22ysH4p) for questions and
discussion. Please report bugs through [GitHub Issues](https://github.com/Behavior-Humanoid/Behavior-Humanoid/issues).

## <sub><img src="docs/readme/sections/partners.svg" width="38" height="29" alt=""/></sub>Affiliations

<p align="center">
  <a href="https://www.stanford.edu/"><img src="docs/readme/stanford-block-s.png" width="3%" align="middle" alt=""/>&nbsp;<img src="docs/readme/stanford-wordmark-red.png" width="15%" align="middle" alt="Stanford University"/></a>
  &emsp;&emsp;
  <a href="https://www.usc.edu/"><img src="docs/readme/usc-shield.png" width="12%" align="middle" alt="University of Southern California"/></a>
  &emsp;&emsp;
  <a href="https://www.northwestern.edu/"><img src="docs/readme/northwestern-wordmark.svg" width="23%" align="middle" alt="Northwestern University"/></a>
</p>

## <sub><img src="docs/readme/sections/license.svg" width="38" height="29" alt=""/></sub>License

The code is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party and asset terms.

<p align="center">
  <a href="install.sh"><img src="https://img.shields.io/badge/Python-3.11-475569?style=flat-square&amp;labelColor=334155&amp;logo=python&amp;logoColor=ffda55" height="22" alt="Python 3.11"/></a>
  <a href="constraints.txt"><img src="https://img.shields.io/badge/MuJoCo-3.11.0-475569?style=flat-square&amp;labelColor=334155" height="22" alt="MuJoCo 3.11.0"/></a>
  <a href="install.sh"><img src="https://img.shields.io/badge/Isaac_Sim-5.1-475569?style=flat-square&amp;labelColor=334155&amp;logo=nvidia&amp;logoColor=76B900" height="22" alt="Isaac Sim 5.1"/></a>
  <a href="install.sh"><img src="https://img.shields.io/badge/Isaac_Lab-2.3.2-475569?style=flat-square&amp;labelColor=334155&amp;logo=nvidia&amp;logoColor=76B900" height="22" alt="Isaac Lab 2.3.2"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square&amp;labelColor=334155" height="22" alt="License MIT"/></a>
</p>

# Run a task without a headset

[Install MuJoCo](simulator.md#install) and [download the assets](simulator.md#assets-and-checkpoints).
Run [the example](../examples/control.py) with `python examples/control.py`.

```python
import behavior_humanoid as bh

with bh.make("tap_beer", seed=0, render_mode=None) as env:
    obs, info = env.reset()
    print(env.task.activity, env.goal_steps)
    targets = {key: obs[key + "_pos"] for key in env.action_space.spaces}
    obs, reward, terminated, truncated, info = env.step(targets)
```

Each call advances 20 MuJoCo substeps (1 kHz), including object mechanisms, then
evaluates the goal once (50 Hz). The example requests the current pose for
one tick. Walking and balancing require a suitable controller. The G1 joint
order is defined in [g1.py](../behavior_humanoid/g1.py). A policy predicting
SONIC tokens needs the SONIC decoder before this interface.

| Action key | Length | Meaning |
|---|---:|---|
| `body` | 29 | Position targets in radians for the body PD controller |
| `left_hand`, `right_hand` | 7 each | Finger positions in radians |
| `neck` | 2 | Neck positions in radians |

Observations include copies of each group's `_pos` and `_vel` arrays, plus
`root_pos`, `root_rot` (wxyz), `root_vel` and `root_ang_vel`. The action
and observation spaces specify the exact shapes. All targets must be finite.

- Reward is 1 for success and 0 otherwise. Success or a failure monitor ends
  an episode. The wrapper also truncates at `max_episode_steps` (default 15000).
  After either boundary, call `reset()`.
- The result reports `stage`, `progress`, `n_steps`, `goal_success_raw`,
  `success`, `failed` and `failure_reason`. Each layout may have different
  live stages. Stage rates count only trials where the stage exists.
- The synchronous environment defaults to 100 goal-hold ticks (2 s). Pass
  `goal_hold_ticks=50` to match the live default (1 s). The live dataflow
  reads `BH_GOAL_HOLD_TICKS`. The standalone BHDDL control loop uses raw
  MuJoCo actuator inputs and has its own placement path.
- `reset()` continues the seed stream. `reset(seed=0)` rebuilds the simulation
  to reproduce the first draw. Inspect `layout_attempts` and `layout_warnings`
  in reset info for placement retries and accepted overlaps.
- The Gymnasium environment is headless. Use `bhp-infer` for Isaac rollouts.
- `env.simulation` exposes TaskEnv for advanced use. Live teleoperation
  uses `BHDDLEnv` and the split 1 kHz loop.

## Local checks

Install pytest with `pip install -c constraints.txt -e ".[test]"`.
Run `python -m pytest -q tests bhddl/test` for language, transport,
recording, metrics and environment checks. Tests requiring simulation
assets skip when the G1 pack is absent. With assets installed, use
`./bh validate --all --simulate --seeds 0 1` to exercise every task.
This check uses pose targets for one tick and reports sampling warnings.
It does not evaluate a trained policy.

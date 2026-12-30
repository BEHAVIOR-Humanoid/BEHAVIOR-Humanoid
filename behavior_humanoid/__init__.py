"""Teleoperation and synchronous evaluation for the simulated Unitree G1."""
from __future__ import annotations

__version__ = "0.1.0"


def make(activity: str, *, problem: int = 0, seed: int = 0, render_mode: str | None = None,
         max_episode_steps: int = 15000, goal_hold_ticks: int | None = None):
    """Create a Gymnasium environment with G1 position targets. Call reset before step."""
    from .envs import HumanoidEnv
    return HumanoidEnv(activity, problem=problem, seed=seed, render_mode=render_mode,
                       max_episode_steps=max_episode_steps, goal_hold_ticks=goal_hold_ticks)

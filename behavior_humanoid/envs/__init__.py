"""Gymnasium adapter. The simulation and goal evaluator are the live pipeline's TaskEnv."""
import gymnasium as gym
import numpy as np

from behavior_humanoid.config import setup_bhddl_imports

setup_bhddl_imports()
from bhddl.mujoco import EvalConfig
from behavior_humanoid.sim import TaskEnv

_TARGETS = {"body": 29, "left_hand": 7, "right_hand": 7, "neck": 2}


def _space(width):
    return gym.spaces.Box(-np.inf, np.inf, (width,), np.float64)


class HumanoidEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, activity, *, problem, seed, render_mode, max_episode_steps, goal_hold_ticks):
        if render_mode is not None:
            raise ValueError("bh.make is headless. Use bhp-infer for Isaac rollouts.")
        if not isinstance(max_episode_steps, int) or max_episode_steps < 1:
            raise ValueError("max_episode_steps must be a positive integer")
        if goal_hold_ticks is not None and (not isinstance(goal_hold_ticks, int) or goal_hold_ticks < 0):
            raise ValueError("goal_hold_ticks must be a nonnegative integer")
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self._activity = activity
        self._problem = problem
        self._config = EvalConfig() if goal_hold_ticks is None else EvalConfig(goal_hold_ticks=goal_hold_ticks)
        self._seed = seed
        self._env = None
        self._active = False
        self.action_space = gym.spaces.Dict({name: _space(n) for name, n in _TARGETS.items()})
        self.observation_space = gym.spaces.Dict({
            "root_pos": _space(3), "root_rot": _space(4),
            "root_vel": _space(3), "root_ang_vel": _space(3),
            **{f"{name}_{key}": _space(n) for name, n in _TARGETS.items() for key in ("pos", "vel")},
        })

    @property
    def simulation(self):
        if self._env is None:
            raise gym.error.ResetNeeded("call reset() first")
        return self._env

    @property
    def task(self):
        return self.simulation.task

    @property
    def goal_steps(self):
        return tuple(self.simulation.goal_steps())

    def _observation(self):
        return {k: np.array(v, copy=True) for k, v in self.simulation.get_pos().items()}

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("no reset options are currently supported")
        super().reset(seed=seed)
        self._active = False
        # Rebuild on an explicit seed to reset all simulator caches and bootstrap draws.
        if seed is not None:
            self.close()
            self._seed = seed
        if self._env is None:
            self._env = TaskEnv(self._activity, problem=self._problem, seed=self._seed,
                                eval_config=self._config, auto_reset=False)
        self._env.reset()
        self._active = True
        return self._observation(), {"seed": self._seed, "goal_steps": self.goal_steps,
                                     "goal_hold_ticks": self._config.goal_hold_ticks,
                                     "layout_attempts": self._env.layout_attempts,
                                     "layout_warnings": tuple(self._env.layout_warnings)}

    def step(self, action):
        if not self._active:
            raise gym.error.ResetNeeded("call reset() before stepping a new episode")
        if not isinstance(action, dict) or action.keys() != _TARGETS.keys():
            raise ValueError(f"expected joint targets {list(_TARGETS)}")
        targets = [np.asarray(action[k], dtype=np.float64) for k in _TARGETS]
        for key, target in zip(_TARGETS, targets):
            if target.shape != (_TARGETS[key],) or not np.isfinite(target).all():
                raise ValueError(f"{key} must contain {_TARGETS[key]} finite joint targets")
        done, state = self.simulation.step(*targets)
        truncated = not done and self.simulation.tick >= self.max_episode_steps
        self._active = not (done or truncated)
        result = state.result
        info = {"success": bool(result.success), "goal_success_raw": bool(result.goal_raw),
                "stage": result.stage, "progress": result.progress, "n_steps": len(self.goal_steps),
                "failure_reason": state.reason, "failed": state.failed}
        return self._observation(), float(result.success), bool(done), bool(truncated), info

    def render(self):
        return None

    def close(self):
        self._active = False
        if self._env is not None:
            self._env.close()
            self._env = None

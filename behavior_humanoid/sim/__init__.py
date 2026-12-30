"""TaskEnv runs the G1 control loop. BHDDLEnv exposes the simulator interface."""
from behavior_humanoid.config import setup_bhddl_imports

setup_bhddl_imports()
from bhddl.mujoco.scene.scene import (
    AssembledScene,
    CompiledScene,
    RobotLayout,
    ObjState,
    SceneAssemblyError,
    assemble_scene,
    HIDDEN_POS,
)
from bhddl.mujoco.scene.objects import Binding, BindingError, VariantSwitch
from bhddl.mujoco.task import (
    EvalConfig, EvalResult, FailureConfig, FailureMonitor, TaskEvaluator,
)
from .physics import DefaultRobotPose, PhysicsExecutor, SonicGains
from .seeding import (
    BHDDLSeeder, DatasetSeeder, EpisodeSource, RngPair, SeedingError,
)
from .env import BHDDLEnv, StepInfo, TaskEnv
from .base import MujocoBackend

__all__ = [
    "TaskEnv", "BHDDLEnv", "MujocoBackend", "StepInfo",
    "AssembledScene",
    "CompiledScene",
    "RobotLayout",
    "ObjState",
    "SceneAssemblyError",
    "assemble_scene",
    "HIDDEN_POS",
    "VariantSwitch",
    "Binding",
    "BindingError",
]

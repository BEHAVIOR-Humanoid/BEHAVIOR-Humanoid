from abc import ABC, abstractmethod
from typing import Dict

import numpy as np
import torch


class BasePolicy(ABC):
    def __init__(self, policy_wrapper, env, device='cuda'):
        self.policy_wrapper = policy_wrapper
        self.env = env
        self.device = device

    @abstractmethod
    def compute_observation(self, robot_state: Dict) -> np.ndarray:
        pass

    @abstractmethod
    def process_action(self, raw_action: np.ndarray) -> np.ndarray:
        """Convert the policy output to the 29 body targets for env.step()."""
        pass

    @abstractmethod
    def reset(self):
        """Reset policy state between episodes."""
        pass

    def __call__(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        return self.policy_wrapper(obs_tensor)

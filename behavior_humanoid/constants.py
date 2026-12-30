"""Robot-specific constants for the G1 with dexterous hands."""
from __future__ import annotations

import numpy as np

#: 7-DOF open / closed finger targets for each hand. Hand commands are a
#: linear blend ``open + (close - open) * position`` with position in [0, 1].
HAND_OPEN_LEFT = np.zeros(7, dtype=np.float32)
HAND_CLOSE_LEFT = np.array([0, 1.0, 1.74, -1.57, -1.74, -1.57, -1.74], dtype=np.float32)
HAND_OPEN_RIGHT = np.zeros(7, dtype=np.float32)
HAND_CLOSE_RIGHT = np.array([0, -1.0, -1.74, 1.57, 1.74, 1.57, 1.74], dtype=np.float32)

#: Number of SMPL body joints streamed from the headset; each is pos3 + quat4.
N_SMPL_JOINTS = 24

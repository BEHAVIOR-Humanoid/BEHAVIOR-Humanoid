"""Complete policy results on the live wire; not part of the episode schema."""
from __future__ import annotations

import numpy as np


CONTROL_DIMS = {"action_body": 29, "hand_left": 7, "hand_right": 7,
                "neck": 2, "latent": 64}
OPTIONAL_DIMS = {"xrt": 168}
RECORDED_CONTROLS = {
    "hand_left": "sim_action_hand_left", "hand_right": "sim_action_hand_right",
    "neck": "sim_action_neck", "latent": "policy_encoder_tokens",
    "xrt": "sim_xrt_raw_body_poses",
}


def control_bundle(*, generation, run_epoch, control_idx, **values):
    """Validate and copy a complete calculation, including optional input poses.

    Lists own their storage and serialize without retaining views into policy
    tensors. Reject the whole calculation if any field is invalid.
    """
    result = {}
    for key, value in (("generation", generation), ("run_epoch", run_epoch),
                       ("control_idx", control_idx)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"Invalid control identity {key}={value!r}")
        result[key] = int(value)
    for key, dim in {**CONTROL_DIMS, **OPTIONAL_DIMS}.items():
        value = values.get(key)
        if value is None and key in OPTIONAL_DIMS:
            continue
        array = np.asarray(value, dtype=np.float32)
        if array.shape != (dim,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid control field {key}: expected {dim} finite values")
        result[key] = array.tolist()
    return result

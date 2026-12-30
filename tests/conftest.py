import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def teleop_env(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "python").symlink_to(sys.executable)
    for name in ("scripts", "behavior_humanoid", "bhddl"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=True)
    for name in ("g1/g1_29dof_with_twist2_neck.xml", "g1/g1_29dof_with_twist2_neck_wrist_d405.xml",
                 "objects/cup/model.xml", "scenes/office/layout.json", "scenes/restaurant/layout.json",
                 "SONIC_ckpts/model_encoder.onnx", "SONIC_ckpts/model_decoder.onnx"):
        file = tmp_path / "assets" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("{}")
    return dict(HOME=str(tmp_path), XDG_STATE_HOME=str(tmp_path / "logs"), PATH=os.environ["PATH"],
                BH_ROOT=str(tmp_path), BH_SKIP_CONDA="1", CONDA_PREFIX=str(tmp_path),
                CONDA_DEFAULT_ENV="bh", BH_CONDA_ENV="bh", NO_COLOR="1", PYTHONDONTWRITEBYTECODE="1")

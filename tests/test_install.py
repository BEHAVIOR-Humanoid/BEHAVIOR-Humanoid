from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from behavior_humanoid.tui import commands

ROOT = Path(__file__).resolve().parents[1]


def script(path, code):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nset -eu\n" + code + "\n")
    path.chmod(0o755)


def test_installer_starts_without_activation(tmp_path, monkeypatch):
    base = tmp_path / "conda"
    hook = base / "etc/profile.d/conda.sh"
    script(hook, ":")
    script(base / "condabin/conda", ":")
    script(tmp_path / "install.sh", "command -v conda")
    monkeypatch.setattr(commands, "BH", tmp_path)
    monkeypatch.setattr(commands, "BH_ENV", "custom")
    monkeypatch.setattr(commands, "CONDA", base)
    active, venv = base / "envs/bh", tmp_path / ".venv"
    activation = dict(CONDA_PREFIX=str(active), CONDA_PREFIX_1=str(base), CONDA_SHLVL="2",
                      CONDA_DEFAULT_ENV="bh", CONDA_STACKED_2="true", CONDA_PROMPT_MODIFIER="(bh) ",
                      VIRTUAL_ENV=str(venv), PYTHONHOME=str(venv))
    for key, value in activation.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PATH", f"{venv}/bin:{active}/bin:{base}/bin:/usr/bin:/bin")

    cmd, _ = commands.installation()
    assert cmd.argv == (str(tmp_path / "install.sh"), "--name", "custom")
    assert not activation.keys() & cmd.env.keys()
    assert cmd.env["PATH"] == f"{base}/condabin:/usr/bin:/bin"
    assert cmd.env["CONDA_BASE"] == str(base) and cmd.env["CONDA_SH"] == str(hook)
    assert subprocess.check_output(cmd.argv, env=cmd.env, text=True).strip() == str(base / "condabin/conda")


@pytest.mark.parametrize("broken", ["torch", "torchvision", "isaaclab", None])
def test_isaac_install_checks_target_before_step_three(tmp_path, broken):
    base, venv = tmp_path / "conda", tmp_path / ".venv"
    target = base / "envs/custom"
    script(base / "etc/profile.d/conda.sh", ":")
    script(venv / "bin/python", "exit 99")
    script(target / "bin/pip", 'case "$*" in *mujoco*) exit 73;; esac')
    (target / "bin/python").symlink_to(sys.executable)
    (target / "pyvenv.cfg").write_text(f"home = {sys.base_prefix}/bin\ninclude-system-site-packages = false\n")
    site = target / f"lib/python3.{sys.version_info.minor}/site-packages"
    site.mkdir(parents=True)
    for name, version in (("torch", "1+cu128"), ("torchvision", "2+cu128")):
        if broken == name:
            version = "1+cu126"
        (site / f"{name}.py").write_text(f"__version__ = {version!r}\n")
    if broken != "isaaclab":
        (site / "isaaclab.py").touch()
    (tmp_path / "isaaclab.py").touch()
    shutil.copy(ROOT / "install.sh", tmp_path)
    (tmp_path / "constraints.txt").write_text("torch==1+cu128\ntorchvision==2+cu128\n")
    script(tmp_path / "bin/nvidia-smi", "echo 550")
    script(tmp_path / "bin/df", "echo 100G")
    script(tmp_path / "bin/git", "exit 99")
    script(tmp_path / "IsaacLab/isaaclab.sh", """
echo "$CONDA_PREFIX $(command -v python) ${VIRTUAL_ENV-unset} ${PYTHONHOME-unset}"
""")
    env = dict(PATH=f"{venv}/bin:{tmp_path}/bin:/usr/bin:/bin", VIRTUAL_ENV=str(venv),
               PYTHONHOME=str(venv), CONDA_BASE=str(base), HOME=str(tmp_path), PIP_NO_INDEX="1")
    result = subprocess.run(["./install.sh", "--skip-teleop", "--repos", str(tmp_path), "--name", "custom"],
                            cwd=tmp_path, env=env, text=True, capture_output=True)
    assert f"{target} {target}/bin/python unset unset" in result.stdout
    if broken:
        assert result.returncode and "3/8" not in result.stdout
        assert broken in result.stderr and str(target) in result.stderr
    else:
        assert result.returncode == 73 and "3/8" in result.stdout, result.stderr

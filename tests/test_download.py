from pathlib import Path

import pytest

from behavior_humanoid.tui import commands, download


def test_hf_preference(monkeypatch, tmp_path):
    monkeypatch.setattr(commands, "CONDA", tmp_path)
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "bh_policy")
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    fallback = tmp_path / "hf"
    preferred = tmp_path / "bin/hf"
    preferred.parent.mkdir()
    for path in (fallback, preferred):
        path.touch()
        path.chmod(0o755)
    assert Path(download.hf_cli()) == preferred
    preferred.chmod(0o644)
    assert Path(download.hf_cli()) == fallback


@pytest.mark.parametrize("name", ["bh", "custom"])
def test_hf_without_activation(monkeypatch, tmp_path, name):
    monkeypatch.setattr(commands, "CONDA", tmp_path)
    monkeypatch.setattr(download, "BH_ENV", name)
    monkeypatch.delenv("CONDA_DEFAULT_ENV", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert download.hf_cli() is None
    simulator = tmp_path / "envs" / name / "bin/hf"
    policy = tmp_path / "envs/bh_policy/bin/hf"
    for path in (simulator, policy):
        path.parent.mkdir(parents=True)
        path.touch()
        path.chmod(0o755)
        assert download.hf_cli() == str(path)
    policy.chmod(0o644)
    assert download.hf_cli() == str(simulator)
    simulator.chmod(0o644)
    assert download.hf_cli() is None


@pytest.mark.parametrize(("path", "size"), [
    ("../outside", 1), ("/absolute", 1), ("Office//task", 1), ("Office/*/meta/info.json", 1),
    ("Office/task/\x1b", 1), ("Office/task/data", None), ("Office/task/data", -1), ("file", True),
    ("Office/task/meta/info.json", 1),
])
def test_bad_catalog_entry(path, size):
    files = [{"rfilename": "Office/task/meta/info.json", "size": 1}, {"rfilename": path, "size": size}]
    with pytest.raises(ValueError):
        download.catalog({"sha": "a" * 40, "siblings": files})


def test_catalog_requires_task_marker_and_revision():
    data = {"sha": "a" * 40, "siblings": [{"rfilename": "Office/data/extra/meta/info.json", "size": 1}]}
    with pytest.raises(ValueError):
        download.catalog(data)
    data["siblings"][0]["rfilename"] = "Office/task/meta/info.json"
    data["sha"] = "main"
    with pytest.raises(ValueError):
        download.catalog(data)

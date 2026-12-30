from dataclasses import dataclass
from http.client import HTTPException
import json
from pathlib import Path
import re
import shutil
import stat
from types import MappingProxyType
from typing import Mapping, Optional
import urllib.request

from ..config import ASSET_REPO, asset_download_args, missing_simulation_assets
from .commands import BH, BH_ENV, Command, child_env, executable, interpreter

ASSET_ROOT = BH / "assets"
REPO = "Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid"
URL = f"https://huggingface.co/api/datasets/{REPO}/revision/main?blobs=true"
DEFAULT_ROOT = "~/datasets/BEHAVIOR-Humanoid"


def hf_cli():
    for name in ("bh_policy", BH_ENV):
        path = interpreter(name).with_name("hf")
        if executable(path):
            return str(path)
    return shutil.which("hf")


def asset_command(hf):
    return Command(asset_download_args(hf, ASSET_ROOT), BH, child_env())


def missing_assets():
    models = tuple(ASSET_ROOT / "SONIC_ckpts" / f"model_{part}.onnx" for part in ("encoder", "decoder"))
    return missing_simulation_assets(ASSET_ROOT, "Office", models, "d405")


@dataclass(frozen=True)
class Download:
    target: Optional[str]
    root: Path
    files: Mapping[str, int]
    command: Command

    def verify(self):
        for path, size in self.files.items():
            local = self.root / path
            try:
                info = local.stat()
            except FileNotFoundError:
                raise ValueError(f"Incomplete download. Missing {local}") from None
            if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                raise ValueError(f"Incomplete download. Expected {size} bytes at {local}")


@dataclass(frozen=True)
class Snapshot:
    sha: str
    files: Mapping[str, int]
    tasks: tuple[str, ...]

    @property
    def scenes(self):
        return sorted({task.split("/")[0] for task in self.tasks})

    def plan(self, hf, target, destination):
        if target is not None and target not in self.tasks and target not in self.scenes:
            raise ValueError("Unknown dataset task or scene.")
        if not destination.strip():
            raise ValueError("Enter a download directory.")
        root = Path(destination).expanduser().resolve()
        if root.exists() and not root.is_dir():
            raise ValueError(f"Not a directory: {root}")
        argv = (hf, "download", REPO, "--repo-type", "dataset", "--revision", self.sha, "--local-dir", str(root))
        files = self.files
        if target is not None:
            prefix = target + "/"
            argv += ("--include", prefix + "*")
            files = MappingProxyType({path: n for path, n in files.items() if path.startswith(prefix)})
        return Download(target, root, files, Command(argv, BH, child_env()))


def catalog(data):
    sha = data.get("sha") if isinstance(data, dict) else None
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Invalid dataset revision.")
    if not isinstance(data.get("siblings"), list):
        raise ValueError("Missing dataset file list.")
    files = {}
    tasks = []
    for entry in data["siblings"]:
        path = entry.get("rfilename") if isinstance(entry, dict) else None
        if (not isinstance(path, str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+", path)
                or any(part in ("", ".", "..", ".git") for part in path.split("/")) or path in files):
            raise ValueError("Invalid or duplicate dataset file path.")
        size = entry.get("size")
        if type(size) is not int or size < 0:
            raise ValueError(f"Invalid file size for {path}.")
        files[path] = size
        marker = re.fullmatch(r"([a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+)/meta/info\.json", path)
        if marker:
            if not size:
                raise ValueError(f"Empty dataset marker at {path}.")
            tasks.append(marker[1])
    if not tasks:
        raise ValueError("No task directories with meta/info.json found.")
    return Snapshot(sha, MappingProxyType(files), tuple(sorted(tasks)))


def fetch():
    try:
        with urllib.request.urlopen(URL, timeout=15) as response:
            return catalog(json.load(response))
    except (OSError, HTTPException, ValueError) as exc:
        raise ValueError(f"Cannot load the Hugging Face catalog: {exc}") from None

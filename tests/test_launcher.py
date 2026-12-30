import json
import os
from pathlib import Path
import pty
import re
import select
import shutil
import subprocess
import sys
import termios
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOWN = b"\x1b[B"
UP = b"\x1b[A"
ESC = b"\x1b"
ENTER = b"\r"
SKIP = (b"Enter Skip", ENTER)
COLD = dict(BH_SKIP_CONDA="0", CONDA_DEFAULT_ENV="", CONDA_PREFIX="")
TELEOP = "▶ Teleoperation".encode()
DOWNLOAD = "▶ Download".encode()
ASSETS = "▶ Simulation Assets".encode()
DATASET = "▶ Training Dataset".encode()
SELECT_DATASET = [(ASSETS, DOWN), (DATASET, ENTER)]
INSTALL = "▶ Install Environment".encode()
CHECK = "▶ Environment Check".encode()
SIMULATOR = "▶ Simulator".encode()
POLICY = "▶ Policy".encode()
MODELS = [SKIP, (INSTALL, ENTER), (SIMULATOR, DOWN), (POLICY, ENTER)]
ACT = "▶ ACT / Diffusion".encode()


@pytest.fixture
def terminal(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("python", "python3"):
        (tools / name).symlink_to(sys.executable)
    for name in ("bash", "readlink", "dirname", "cat"):
        (tools / name).symlink_to(shutil.which(name, path=os.defpath))
    doctor = tmp_path / "python"
    doctor.write_text("""#!/bin/sh
echo "$@" >> "$CONDA_PREFIX/doctor"
echo "OK  Dora CLI"
if [ "$DOCTOR_CODE" = 1 ]; then
    echo "ERROR  NVIDIA GPU"
    echo "Check the NVIDIA driver and GPU allocation" >&2
    exit 1
fi
""")
    doctor.chmod(0o755)
    dora = tools / "dora"
    dora.write_text("""#!/usr/bin/env python
import os, sys, termios
assert termios.tcgetattr(0)[3] & termios.ICANON
with open(os.environ['CONDA_PREFIX'] + '/launch', 'w') as trace:
    print(os.environ['SIM_BHDDL_ACTIVITY'], *sys.argv[1:], file=trace)
sys.exit(7)
""")
    dora.chmod(0o755)
    env = dict(HOME=str(tmp_path), PATH=str(tools), PYTHONUTF8="1",
               CONDA_DEFAULT_ENV="bh", BH_CONDA_ENV="bh", BH_SKIP_CONDA="1",
               CONDA_PREFIX=str(tmp_path), XDG_STATE_HOME=str(tmp_path),
               SIM_BHDDL_ACTIVITY="tap_beer", SIM_BHDDL_PROBLEM="0")

    def run(*steps, code=0, term="xterm-256color", color=False, doctor_code=None, root=ROOT,
            columns=100, **overrides):
        options = dict(env, TERM=term, BH_ROOT=str(root), **overrides)
        if doctor_code is not None:
            options.update(PATH=f"{tmp_path}:{env['PATH']}", DOCTOR_CODE=str(doctor_code))
        if not color:
            options["NO_COLOR"] = "1"
        master, slave = pty.openpty()
        try:
            termios.tcsetwinsize(slave, (28, columns))
            original = termios.tcgetattr(slave)
            output = bytearray()
            pending = list(steps)
            offset = 0
            with subprocess.Popen(["./bh"], cwd=root, stdin=slave, stdout=slave, stderr=slave,
                                  env=options) as child:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if select.select([master], [], [], 0.1)[0] and (chunk := os.read(master, 16384)):
                        output.extend(chunk)
                        if pending and pending[0][0] in output[offset:]:
                            _, keys = pending.pop(0)
                            os.write(master, keys)
                            offset = len(output)
                    elif child.poll() is not None:
                        break
                else:
                    child.kill()
                    pytest.fail(f"launcher stalled with {pending} pending: {output[-500:]!r}")
                assert child.returncode == code and not pending, output[-500:]
            assert termios.tcgetattr(slave) == original
            return output
        finally:
            os.close(master)
            os.close(slave)

    return run


def write_assets(root):
    files = ["g1/g1_29dof_with_twist2_neck.xml", "g1/g1_29dof_with_twist2_neck_wrist_d405.xml",
             "objects/cup/model.xml", "scenes/office/layout.json",
             "SONIC_ckpts/model_encoder.onnx", "SONIC_ckpts/model_decoder.onnx"]
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")


def test_select_office_task(terminal, tmp_path, checkout):
    (checkout / "scripts").symlink_to(ROOT / "scripts")
    write_assets(checkout / "assets")
    output = terminal((b"5 SCENES", b"\r"), (TELEOP, b"\r"), (b"SCENE SELECT", DOWN),
                      ("▶ Office".encode(), b"\r"), *[(b"TASK SELECT", DOWN)] * 5,
                      (b"./bh teleop -a make_coffee", b"\r"), color=True, code=7, root=checkout)
    assert b"\x1b[38;" in output[:output.index(b"SCENE SELECT")]
    assert b"11 stages" in output
    assert (tmp_path / "launch").read_text().strip() == "make_coffee run dataflows/smpl_live_split_1k.yml"
    launch = output.index(b"BEHAVIOR HUMANOID  /  TELEOPERATION")
    assert output.index(b"\x1b[?25h") < launch and output.index(b"\x1b[?1049l") < launch


@pytest.mark.parametrize(("env", "empty", "missing"), [
    ({}, "g1/g1_29dof_with_twist2_neck_wrist_d405.xml", b"wrist_d405.xml"),
    ({}, "scenes/office/layout.json", b"office/layout.json"),
    ({"SIM_SONIC_ENCODER": "absent.onnx"}, None, b"absent.onnx"),
    ({"BH_WRIST_CAMERA": "custom"}, None, b"wrist_custom.xml"),
    ({"SIM_SONIC_VARIANT": "low_latency"}, None, b"low_latency"),
])
def test_teleop_missing_assets(terminal, tmp_path, checkout, env, empty, missing):
    write_assets(checkout / "assets")
    if empty:
        (checkout / "assets" / empty).write_bytes(b"")
    output = terminal(SKIP, (TELEOP, ENTER), (b"SCENE SELECT", DOWN + ENTER), (b"TASK SELECT", ENTER),
                      (b"Download > Simulation Assets", ESC), (b"TASK SELECT", b"q"), root=checkout, **env)
    assert missing in re.sub(rb"\x1b\[K\r\n +", b"", output)
    assert not (tmp_path / "launch").exists()


@pytest.mark.parametrize(("key", "code"), [(b"q", 0), (b"\x1b", 0), (b"\x04", 0), (b"\x03", 130)])
def test_back_then_cancel(terminal, tmp_path, key, code):
    warehouse = "▶ Warehouse".encode()
    output = terminal((b"Enter Skip", ESC), (TELEOP, b"\r"), (b"SCENE SELECT", UP),
                      (warehouse, b"\r"), (b"TASK SELECT", ESC), (warehouse, ESC),
                      (TELEOP, key), code=code)
    assert b"05 / 05" in output
    assert not (tmp_path / "launch").exists()
    assert b"\x1b[?25h" in output and b"\x1b[?1049l" in output


@pytest.mark.parametrize("key", [b"i", b"I"])
def test_task_info(terminal, tmp_path, key):
    task = b"./bh teleop -a flip_patty"
    output = terminal((b"Enter Skip", b"\r"), (TELEOP, b"\r"), (b"SCENE SELECT", DOWN),
                      ("▶ Office".encode(), DOWN), ("▶ Restaurant".encode(), b"\r"),
                      (b"I Info", DOWN), (task, key), (b"cook", ESC), (task, b"q")).lower()
    assert b"objects" in output and b"spatula" in output
    assert b"goal" in output and b"burger" in output
    assert re.search(rb"\b0?4\b[^\n]*cook", output)
    assert not (tmp_path / "launch").exists()


def test_scroll_task_info(terminal, tmp_path):
    task = b"./bh teleop -a collect_folders_into_box"
    output = terminal((b"Enter Skip", b"\r"), (TELEOP, b"\r"), (b"SCENE SELECT", DOWN),
                      ("▶ Office".encode(), b"\r"), (b"I Info", DOWN), (task, b"i"),
                      (b"Objects", b"\x1b[6~"), (b" 6. ", b"\x1b[F"),
                      (b"Additional goals", b"\x1b[H"),
                      (b"Objects", ESC), (task, b"q"))
    assert b"absent" in output and b"not (inside laptop" in output
    assert not (tmp_path / "launch").exists()


@pytest.mark.parametrize(("code", "result"), [(0, b"Dora CLI"), (1, b"Check the NVIDIA driver")])
def test_environment_check(terminal, tmp_path, code, result):
    output = terminal((b"Enter Skip", b"\r"), (TELEOP, UP * 2), (CHECK, b"\r"),
                      (result, ESC), (CHECK, b"q"), doctor_code=code)
    assert (tmp_path / "doctor").read_text().splitlines() == [
        "-m behavior_humanoid.cli doctor --mode teleop"
    ]
    assert b"Dora CLI" in output
    assert (b"Failed" if code else b"Passed") in output
    assert (b"NVIDIA GPU" in output) == bool(code)
    assert not (tmp_path / "launch").exists()


def test_exit(terminal, tmp_path):
    output = terminal(SKIP, (TELEOP, DOWN), (DOWNLOAD, DOWN), (INSTALL, DOWN),
                      (CHECK, DOWN), ("▶ Exit".encode(), ENTER), doctor_code=0)
    assert b"05 / 05" in output and b"Policy" not in output
    assert not (tmp_path / "doctor").exists()
    assert not (tmp_path / "launch").exists()


def test_noninteractive_help(terminal):
    help_text = subprocess.check_output(["./bh", "help"], cwd=ROOT, timeout=5)
    assert b"dataset downloads" in help_text
    assert b"Policy" in help_text and b"BHP_REPO_ROOT" in help_text
    assert subprocess.check_output(["./bh"], cwd=ROOT, timeout=5) == help_text
    assert terminal(term="dumb").replace(b"\r\n", b"\n") == help_text


def stub_installer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("""#!/bin/sh
test -t 0 && test "$CONDA_BASE" = "$HOME/miniforge3" || exit 9
printf '%s\\n' "${0##*/}" "$@" >> "$HOME/installed"
""")
    path.chmod(0o755)


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "Behavior-Humanoid"
    shutil.copytree(ROOT / "behavior_humanoid", root / "behavior_humanoid")
    shutil.copy(ROOT / "bh", root)
    (root / "bhddl").symlink_to(ROOT / "bhddl")
    stub_installer(root / "install.sh")
    profile = tmp_path / "miniforge3/etc/profile.d/conda.sh"
    profile.parent.mkdir(parents=True)
    profile.touch()
    return root


def test_install_purposes(terminal, checkout):
    output = terminal(SKIP, (INSTALL, ENTER), (b"INSTALL ENVIRONMENT", b"q"), root=checkout, **COLD)
    assert re.search(rb"Simulator +MuJoCo, Isaac Sim & Teleoperation", output)
    assert re.search(rb"Policy +Training & Inference", output)
    assert b"01 / 02" in output
    assert b"Simulation Only" not in output and b"MuJoCo Only" not in output


def test_narrow_install_menu_wraps(terminal, tmp_path, checkout):
    output = terminal(SKIP, (INSTALL, ENTER), (b"INSTALL ENVIRONMENT", UP + DOWN + ESC),
                      (INSTALL, UP * 2), (TELEOP, UP), ("▶ Exit".encode(), DOWN),
                      (TELEOP, b"q"), root=checkout, columns=32, **COLD)
    assert b"\x1b[38;" not in output
    assert not (tmp_path / "installed").exists()


def test_install_simulator(terminal, tmp_path, checkout):
    output = terminal(SKIP, (INSTALL, ENTER), (SIMULATOR, ENTER), (b"y Confirm", b"y"),
                      root=checkout, **COLD)
    assert b"install.sh" in output and b"EULA" in output
    assert (tmp_path / "installed").read_text().splitlines() == ["install.sh"]


def test_cancel_install(terminal, tmp_path, checkout):
    output = terminal(SKIP, (TELEOP, DOWN * 2), (INSTALL, ENTER), (SIMULATOR, ENTER),
                      (b"y Confirm", ESC), (SIMULATOR, ESC), (INSTALL, b"q"), root=checkout)
    assert b"assets" in output.lower()
    assert not (tmp_path / "installed").exists()


@pytest.fixture
def policy(tmp_path, checkout):
    root = tmp_path / "Behavior-humanoid-policy-open_source_cleanup"
    (checkout / "bhddl").unlink()
    (checkout / "bhddl/bhddl").mkdir(parents=True)
    shutil.copy(ROOT / "constraints.txt", checkout)
    for model in ("act", "pi05", "gr00t", "psi0", "xr1", "dreamzero"):
        recipe = root / "src/behavior_humanoid_policy/policy" / model / "train.yaml"
        recipe.parent.mkdir(parents=True)
        recipe.touch()
    for name in ("setup_env.sh", "setup_eval_env.sh"):
        path = root / "scripts" / name
        stub_installer(path)
        with path.open("a") as script:
            script.write("""test "$PWD" = "$BHP_REPO_ROOT" && test "$ENV_NAME" = bh_policy &&
test "$EVAL_CONDA_ENV" = bh_policy && test -z "$PYTHONPATH$PYTHON_VERSION$CONDA_PREFIX$VIRTUAL_ENV" || exit 8
exit "${FAIL:-0}"
""")
    return root


@pytest.mark.parametrize(("index", "label", "model", "impact"), [
    (0, "ACT / Diffusion", "act", b"LeRobot"),
    (1, "π0.5", "pi05", b"PaliGemma"),
    (2, "GR00T", "gr00t", b"backbone"),
    (3, "Ψ₀", "psi0", b"5.8 GB"),
    (4, "XR1", "xr1", b"9.52 GiB"),
    (5, "DreamZero", "dreamzero", b"UMT5"),
])
def test_policy_install(terminal, tmp_path, checkout, policy, index, label, model, impact):
    output = terminal(*MODELS, (ACT, DOWN * index + ENTER), (b"y Confirm", b"y"),
                      root=checkout, ENV_NAME="base", EVAL_CONDA_ENV="bh", PYTHONPATH="stale",
                      VIRTUAL_ENV="/old", PYTHON_VERSION="3.9", **COLD)
    assert ("▶ " + label).encode() in output
    assert impact in output and b"EULA" not in output
    assert f"scripts/setup_env.sh --policy {model}".encode() in output
    expected = ["setup_env.sh", "--policy", model]
    if model not in ("gr00t", "psi0"):
        assert b"scripts/setup_eval_env.sh --name bh_policy --bh-repo" in output
        expected += ["setup_eval_env.sh", "--name", "bh_policy", "--bh-repo", str(checkout.resolve())]
    else:
        assert b"setup_eval_env.sh" not in output
    assert (tmp_path / "installed").read_text().splitlines() == expected


def test_policy_back_and_interrupt(terminal, tmp_path, checkout, policy):
    output = terminal(*MODELS, (ACT, DOWN + ENTER), (b"y Confirm", ESC),
                      ("▶ π0.5".encode(), ESC), (POLICY, ENTER), (ACT, ENTER),
                      (b"y Confirm", b"\x03"), root=checkout, code=130, SKIP_WEIGHTS="1", **COLD)
    assert b"SKIP_WEIGHTS=1" in output and b"Downloads base weights" not in output
    assert not (tmp_path / "installed").exists()


def test_policy_first_failure_stops_evaluator(terminal, tmp_path, checkout, policy):
    output = terminal(*MODELS, (ACT, ENTER), (b"y Confirm", b"y"),
                      root=checkout, code=17, FAIL="17", **COLD)
    assert b"Failed (exit 17)" in output
    assert (tmp_path / "installed").read_text().splitlines() == ["setup_env.sh", "--policy", "act"]


def test_policy_requires_bhddl_for_evaluator_only(terminal, tmp_path, checkout, policy):
    (checkout / "bhddl/bhddl").rmdir()
    output = terminal(*MODELS, (ACT, ENTER), (b"submodule", ESC),
                      (ACT, DOWN * 2 + ENTER), (b"y Confirm", b"q"), root=checkout,
                      GR00T_CONDA_ENV="gr_custom", **COLD)
    assert b"submodule update --init -- bhddl" in re.sub(rb"\x1b\[K\r\n +", b" ", output)
    assert b"--policy gr00t" in output and b"gr_custom" in output
    assert not (tmp_path / "installed").exists()


def test_policy_ascii_terminal(terminal, checkout, policy):
    output = terminal(SKIP, (b"> Install Environment", ENTER), (b"> Simulator", DOWN + ENTER),
                      (b"> ACT / Diffusion", DOWN + ENTER), (b"y Confirm", b"q"),
                      root=checkout, PYTHONIOENCODING="ascii", **COLD)
    assert b"Psi0" in output and b"pi0.5" in output.split(b"CONFIRM POLICY")[1]


@pytest.mark.parametrize("variable", ["BH_CONDA_ENV", "ISAAC_CONDA_ENV", "GR00T_CONDA_ENV"])
def test_policy_rejects_shared_env(terminal, checkout, policy, variable):
    output = terminal(*MODELS, (ACT, ENTER), (b"bh_policy", b"q"), root=checkout,
                      **COLD, **{variable: "bh_policy"})
    assert b"y Confirm" not in output


def test_policy_checkout_selection(terminal, tmp_path, checkout, policy):
    other = tmp_path / "BEHAVIOR-Humanoid-Policy"
    shutil.copytree(policy, other)
    (other / "src/behavior_humanoid_policy/policy/xr1/train.yaml").unlink()
    steps = [*MODELS, (ACT, DOWN * 4), ("▶ XR1".encode(), ENTER)]
    for env in ({}, {"BHP_REPO_ROOT": str(other)}, {"BHP_REPO_ROOT": str(tmp_path / "missing")}):
        output = terminal(*steps, (b"Scroll", b"q"), root=checkout, **COLD, **env)
        assert b"BHP_REPO_ROOT" in output and b"y Confirm" not in output
    terminal(*steps, (b"y Confirm", b"q"), root=checkout, BHP_REPO_ROOT=str(policy), **COLD)
    (other / "scripts/setup_env.sh").unlink()
    terminal(*steps, (b"y Confirm", b"q"), root=checkout, **COLD)
    assert not (tmp_path / "installed").exists()


@pytest.mark.parametrize("color", [True, False])
def test_missing_actions(terminal, checkout, color):
    output = terminal((b"5 SCENES", ENTER) if color else SKIP, (INSTALL, b"q"),
                      root=checkout, color=color, **COLD)
    assert (b"\x1b[38;" in output) == color
    if color:
        muted = re.search(rb"\x1b\[38;5;\d+m(?=\./bh doctor)", output).group()
    for label, hint in ((b"Teleoperation", b"Install"), (b"Download", b"Needs hf")):
        row = next(line for line in output.splitlines() if label in line)
        assert hint in row
        if color:
            assert muted in row.split(label)[0]


def test_enter_opens_setup_and_escape_returns(terminal, tmp_path, checkout):
    output = terminal(SKIP, (INSTALL, UP * 2), (TELEOP, ENTER), (b"y Confirm", ESC),
                      (TELEOP, b"q"), root=checkout, **COLD)
    assert b"./install.sh" in output
    assert not (tmp_path / "installed").exists()


def test_bh_without_pico_offers_setup_and_manual_use(terminal, tmp_path, checkout):
    python = tmp_path / "miniforge3/envs/bh/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    output = terminal(SKIP, (TELEOP, ENTER), (b"y Confirm", b"c"), (b"SCENE SELECT", b"q"),
                      root=checkout, **COLD)
    assert b"PICO" in output and b"./install.sh" in output
    assert not (tmp_path / "installed").exists()


@pytest.mark.parametrize("selection", [[(ASSETS, ENTER)], SELECT_DATASET])
def test_download_setup_help(terminal, checkout, tmp_path, selection):
    output = terminal(SKIP, (TELEOP, DOWN), (DOWNLOAD, ENTER), *selection, (b"Cannot find hf", ESC),
                      (b"Simulation Assets", ESC), (DOWNLOAD, b"q"), root=checkout)
    assert b"pip install -U huggingface_hub" in output and b"Policy" not in output
    assert b"Loading" not in output
    assert not (tmp_path / "installed").exists()


@pytest.fixture
def hub(tmp_path, checkout, terminal):
    (checkout / "bhddl").unlink()
    (tmp_path / "sitecustomize.py").write_text("""import io, os, urllib.request
from pathlib import Path
def fetch(url, timeout):
    (Path.home() / "catalog-requested").touch()
    assert 0 < timeout < 60
    assert url.endswith('/Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid/revision/main?blobs=true')
    if os.getenv("OFFLINE"):
        raise OSError('offline')
    return io.BytesIO((Path.home() / 'catalog').read_bytes())
urllib.request.urlopen = fetch
""")
    files = {"README.md": 1, "Office/make_coffee/meta/info.json": 2, "Office/make_coffee/data/a": 3,
             "Office/make_coffee_2/meta/info.json": 4, "Warehouse/catch_falling_box_from_shelf/meta/info.json": 5}
    catalog = {"sha": "a" * 40, "siblings": [{"rfilename": p, "size": n} for p, n in files.items()]}
    (tmp_path / "catalog").write_text(json.dumps(catalog))
    write_assets(tmp_path / "pack")
    hf = tmp_path / "bin/hf"
    hf.write_text("""#!/usr/bin/env python3
import fnmatch, json, os, shutil, sys, time
from pathlib import Path
home = Path.home()
args = sys.argv[1:]
log = home / "downloads"
with log.open("a") as out:
    print(json.dumps(args), file=out)
attempt = len(log.read_text().splitlines())
error = os.getenv("FIRST" if attempt == 1 else "SECOND") if attempt <= 2 else None
if error == "cancel":
    print("Fetching 1/2")
    time.sleep(30)
root = Path(args[args.index("--local-dir") + 1])
assert root.resolve().is_relative_to(home.resolve())
if args[1] == "Stanford-Behavior-Humanoid/Assets":
    if error == "offline":
        sys.exit("offline")
    shutil.copytree(home / "pack", root, dirs_exist_ok=True)
    if error == "partial":
        (root / "SONIC_ckpts/model_decoder.onnx").write_bytes(b"")
    sys.exit()
if error:
    sys.exit(0 if error == "partial" else 12)
pattern = args[args.index("--include") + 1] if "--include" in args else "*"
for row in json.loads((home / "catalog").read_text())["siblings"]:
    if fnmatch.fnmatch(row["rfilename"], pattern):
        file = root / row["rfilename"]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"x" * row["size"])
""")
    hf.chmod(0o755)

    def run(*steps, **env):
        return terminal(SKIP, (TELEOP, DOWN), (DOWNLOAD, ENTER), *steps,
                        root=checkout, PYTHONPATH=str(tmp_path), **env)
    return run


def completed_path(output, label):
    report = output.split(b"DOWNLOAD COMPLETE", 1)[1].split(b"Press Esc", 1)[0]
    margin, path = report.split(label, 1)
    return path.replace(margin, b"").decode()


def test_cancel_assets(hub, tmp_path, checkout):
    (checkout / "assets").symlink_to(tmp_path / "pack")
    output = hub((ASSETS, ENTER), (b"y Confirm", ESC), (ASSETS, b"q"), BHDDL_ASSET_ROOT="other")
    assert b"hf auth login" in output and b"BHDDL_ASSET_ROOT=other" in output
    assert b"/pack" in re.sub(rb"\x1b\[K\r\n +", b"", output)
    assert not (tmp_path / "catalog-requested").exists()
    assert not (tmp_path / "downloads").exists()


@pytest.mark.parametrize(("error", "keys", "message"), [
    ("offline", [], b"offline"),
    ("partial", [], b"Incomplete download"),
    ("cancel", [(b"Fetching 1/2", ESC)], b"Download cancelled"),
    ("cancel", [(b"Fetching 1/2", b"\x03")], b"Download cancelled"),
])
def test_retry_assets(hub, tmp_path, checkout, error, keys, message):
    existing = checkout / "assets/local.txt"
    existing.parent.mkdir()
    existing.write_text("keep")
    confirm = [(ASSETS, ENTER), (b"y Confirm", b"y")]
    output = hub(*confirm, *keys, (message, ESC), *confirm, (b"DOWNLOAD COMPLETE", ESC),
                 (ASSETS, b"q"), FIRST=error)
    assert output.count(b"DOWNLOAD COMPLETE") == 1
    assert completed_path(output, b"Simulation Assets") == str(checkout / "assets")
    assert existing.read_text() == "keep"
    assert [json.loads(line) for line in (tmp_path / "downloads").read_text().splitlines()] == [
        ["download", "Stanford-Behavior-Humanoid/Assets", "--repo-type", "dataset",
         "--local-dir", str(checkout / "assets")]] * 2


SINGLE_TASK = [(b"Single Task", ENTER), (b"Office", ENTER), (b"make_coffee", ENTER)]
WAREHOUSE_TASK = [(b"Single Task", ENTER), (b"Office", DOWN + ENTER), (b"catch_falling_box_from_shelf", ENTER)]
SCENE = [(b"Single Task", DOWN + ENTER), (b"Office", ENTER)]
FULL = [(b"Single Task", UP + ENTER)]
REVIEW = [(b"EDIT DOWNLOAD ROOT", ENTER), (b"y Confirm", b"y")]


@pytest.mark.parametrize(("selection", "target", "include", "total"), [
    (SINGLE_TASK, "Office/make_coffee", ["--include", "Office/make_coffee/*"], 5),
    (WAREHOUSE_TASK, "Warehouse/catch_falling_box_from_shelf",
     ["--include", "Warehouse/catch_falling_box_from_shelf/*"], 5),
    (SCENE, "Office", ["--include", "Office/*"], 9),
    (FULL, "", [], 15),
])
def test_download_dataset(hub, tmp_path, selection, target, include, total):
    extra = [] if include else [(b"TYPE ALL", b"all" + ENTER), (b"TRY AGAIN", b"ALL" + ENTER)]
    root = tmp_path / "my $(echo test)"
    output = hub(*SELECT_DATASET, *selection, (b"EDIT DOWNLOAD ROOT", b"\x15~/my $(echo test)" + ENTER),
                 (b"y Confirm", b"y"), *extra, (b"DOWNLOAD COMPLETE", ESC), (DATASET, ESC),
                 (DOWNLOAD, b"q"))
    assert f"{total} bytes".encode() in output and b"GiB" in output
    assert json.loads((tmp_path / "downloads").read_text()) == [
        "download", "Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid", "--repo-type", "dataset",
        "--revision", "a" * 40, "--local-dir", str(root), *include]
    assert completed_path(output, b"Training Dataset") == str(root / target)
    assert b"Policy" not in output


@pytest.mark.parametrize(("error", "keys", "message"), [
    ("partial", [], b"Incomplete download"),
    ("exit", [], b"Failed (exit 12)"),
    ("cancel", [(b"Fetching 1/2", ESC)], b"Download cancelled"),
    ("cancel", [(b"Fetching 1/2", b"\x03")], b"Download cancelled"),
])
def test_retry_dataset(hub, tmp_path, error, keys, message):
    output = hub(*SELECT_DATASET, *SINGLE_TASK, *REVIEW, (b"DOWNLOAD COMPLETE", ESC), (DATASET, ENTER),
                 *SCENE, *REVIEW, *keys, (message, ESC), (DATASET, ENTER), *SCENE, *REVIEW,
                 (b"DOWNLOAD COMPLETE", ESC), (DATASET, ESC), (DOWNLOAD, b"q"), SECOND=error)
    assert output.count(b"DOWNLOAD COMPLETE") == 2
    calls = (tmp_path / "downloads").read_text().splitlines()
    assert len(calls) == 3 and calls[1] == calls[2]


def test_cancel_full_download(hub, tmp_path):
    hub(*SELECT_DATASET, *FULL, *REVIEW, (b"TYPE ALL", ESC), (b"y Confirm", ESC), (b"EDIT DOWNLOAD ROOT", ESC),
        (b"Full Dataset", ESC), (DATASET, b"q"))
    assert not (tmp_path / "downloads").exists()


def test_offline_download(hub, tmp_path):
    hub(*SELECT_DATASET, (b"offline", ESC), (DATASET, b"q"), OFFLINE="1")
    assert not (tmp_path / "downloads").exists()

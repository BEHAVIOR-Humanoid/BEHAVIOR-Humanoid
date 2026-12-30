import os
from pathlib import Path
import pty
import select
import subprocess
import termios
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def teleop(tmp_path, teleop_env):
    dora = tmp_path / "bin/dora"

    def launch(script, *flags, terminal=False, resize_to=None, config=None):
        dora.write_text("#!/usr/bin/env python\n" + script)
        dora.chmod(0o755)
        command = ["./bh"]
        if config:
            command.extend(["--config", str(config)])
        command.extend(["teleop", "-a", "make_coffee", "-o", str(tmp_path / "data"), *flags])
        if not terminal:
            return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=10, env=teleop_env)
        master, slave = pty.openpty()
        try:
            termios.tcsetwinsize(slave, (24, 80))
            output = bytearray()
            with subprocess.Popen(command, cwd=ROOT, stdout=slave,
                                  env=dict(teleop_env, TERM="xterm", COLUMNS="80", LINES="24")) as child:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if select.select([master], [], [], 0.1)[0]:
                        output.extend(os.read(master, 4096))
                        if resize_to and b"Wrist Enabled" in output:
                            termios.tcsetwinsize(slave, (24, resize_to))
                            resize_to = None
                    elif child.poll() is not None:
                        break
                else:
                    child.kill()
                    pytest.fail("teleop did not exit")
                assert child.wait() == 0
            return output.decode().replace("\r", "")
        finally:
            os.close(master)
            os.close(slave)

    return launch


@pytest.mark.parametrize(("config", "pythonhome"), [(None, False), (None, True), ("examples/session.toml", True)])
def test_stale_virtualenv(teleop, teleop_env, tmp_path, config, pythonhome):
    stale = tmp_path / ".venv"
    (stale / "bin").mkdir(parents=True)
    python = stale / "bin/python"
    python.write_text("#!/bin/sh\nexit 89\n")
    python.chmod(0o755)
    teleop_env.update(PATH=f"{stale}/bin:{teleop_env['PATH']}", VIRTUAL_ENV=str(stale),
                      CONDA_DEFAULT_ENV="custom", BH_CONDA_ENV="custom")
    if pythonhome:
        teleop_env["PYTHONHOME"] = str(stale)
    result = teleop("""
import os, shutil
assert 'VIRTUAL_ENV' not in os.environ and 'PYTHONHOME' not in os.environ
print(shutil.which('python'))
""", "--verbose", config=config)
    assert result.returncode == 0, result.stderr
    assert str(tmp_path / "bin/python") in result.stdout.splitlines()


@pytest.mark.parametrize("missing", [
    "g1/g1_29dof_with_twist2_neck.xml", "SONIC_ckpts/model_decoder.onnx", "scenes/restaurant/layout.json",
])
def test_missing_assets_stop_before_dora(teleop, tmp_path, missing):
    (tmp_path / "assets" / missing).write_bytes(b"")
    result = teleop("from pathlib import Path; Path('started').touch()", "-a", "tap_beer")
    assert result.returncode != 0 and not (tmp_path / "started").exists()
    assert missing in result.stderr and "Download > Simulation Assets" in result.stderr
    assert "hf download Stanford-Behavior-Humanoid/Assets --repo-type dataset" in result.stderr


def test_variant_wrist_and_asset_overrides(teleop, teleop_env, tmp_path):
    pack = tmp_path / "custom pack"
    (tmp_path / "assets").rename(pack)
    (pack / "g1/g1_29dof_with_twist2_neck_wrist_d405.xml").unlink()
    teleop_env.update(BHDDL_ASSET_ROOT=str(pack))
    result = teleop("raise SystemExit(89)", "--variant", "low_latency", "--wrist", "0")
    assert "low_latency/model_encoder.onnx" in result.stderr and "wrist_d405" not in result.stderr
    (tmp_path / "dataflows").mkdir()
    (tmp_path / "dataflows/custom.onnx").write_text("model")
    teleop_env.update(SIM_SONIC_ENCODER="custom.onnx",
                      SONIC_DECODER_PATH=str(pack / "SONIC_ckpts/model_decoder.onnx"))
    result = teleop("print('ready')", "--variant", "low_latency", "--wrist", "0", "--verbose")
    assert result.returncode == 0 and "ready" in result.stdout


def test_plain_events_and_diagnostics(teleop):
    script = """
import sys
print('01:34:42 DEBUG   recorder: daemon::spawner  spawning node')
print('[recorder] writing per-episode dirs under /data/run 2 (rgb.mp4 crf=14)')
print('01:34:43 stdout  sim_1k:  [BHDDLEnv] BHDDL seed randomized to 526097588')
print('[sim_1k_physics]   1. pickupfrom tamper.n.01_1')
for _ in range(3):
    print('01:36:27 stdout  sim_1k:  [sim_1k_physics] sub-goal  · 3/11 (27%)  pickupfrom tamper.n.01_1')
    print('[pico_stream] 50.0/50 Hz (100%) · connected=False · idle')
    print('⚠ [teleop_source] xrt STALE: no fresh update for 5260 ms')
print('[recorder] target record rate: 50 Hz')
print('[recorder] status episode=3 frames=1 missing_rgb=0 state=recording')
print('[recorder] status episode=3 frames=1248 missing_rgb=0 state=recording')
print('[recorder] status episode=3 frames=1249 missing_rgb=1 state=paused')
print('[recorder] status episode=3 frames=1249 missing_rgb=1 state=recording')
print('[recorder] episode written: episode_0003 (1249 frames)')
print('RuntimeError: camera failed', file=sys.stderr)
sys.exit(7)
"""
    result = teleop(script)
    assert result.returncode == 7
    out = result.stdout
    assert "Office" in out and "make_coffee" in out and "Problem 0" in out
    assert "526097588" in out and "/data/run 2" in out
    assert all(noise not in out for noise in ("pickupfrom", "spawning", "xrt STALE", "\x1b"))
    assert out.count("3/11") == 1 and "27%" in out
    assert "Recording  Episode 0003    1 frame\n" in out and "Paused" in out and "Resumed" in out
    assert "1 frame without fresh RGB" in out and "Saved  episode_0003" in out
    assert "RuntimeError: camera failed" in out
    log = Path(next(line[5:] for line in out.splitlines() if line.startswith("Log  ")))
    raw = log.read_text()
    assert raw.count("pickupfrom") == 4 and "RuntimeError: camera failed" in raw

    verbose = teleop(script, "--verbose")
    assert verbose.returncode == 7
    assert verbose.stdout.count("pickupfrom") == 4 and "spawning node" in verbose.stdout


def test_terminal_shows_only_measured_state(teleop):
    text = teleop("""
print('[teleop_source] 100.0/100 Hz (100%) · state=idle')
print('[sim_1k_physics]   1. pickupfrom tamper.n.01_1')
print('01:36:29 stdout  sim_1k:  [sim_1k_physics] 999.8/1000 Hz (100%) · ncon=17')
print('[sonic_wbc] 50.0/50 Hz (100%) · tick=4024')
print('[isaac_renderer] 50.0/50 Hz (100%) · render=13.3 ms/frame')
print('[pico_stream] 50.0/50 Hz (100%) · connected=True')
print('[teleop_source] tracking=ok')
print('[sim_1k_physics] sub-goal -> 3/11 (27%)  pickupfrom tamper.n.01_1')
print('[recorder] target record rate: 50 Hz')
print('[recorder] status episode=3 frames=1248 missing_rgb=0 state=recording')
""", "--wrist", "1", terminal=True)
    first, *_, final = text.split("BEHAVIOR HUMANOID  /  TELEOPERATION")
    assert "Log  " in first and "\x1b[" in text and "\x1b[31m" not in text
    assert "pickupfrom" not in text
    assert "Physics 999.8 Hz   SONIC 50 Hz   Renderer 50 Hz" in final
    assert "PICO Connected    Tracking OK   Wrist Enabled" in final
    assert "● REC     Episode 0003     00:24.96    1248 frames" in final
    assert "3/11" in final and "27%" in final and "██" in final


def test_alerts_and_reset(teleop):
    result = teleop("""
print('[teleop_source] state -> teleop (blend 1.0s)')
for _ in range(2):
    print('[pico_stream] connected=False')
    print('⚠ [teleop_source] xrt STALE: no fresh update for 260 ms')
    print('⚠ [sim_1k_physics] 817.1/1000 Hz (82%) · ncon=17 — below 90% of target')
print('[pico_stream] connected=True')
print('[teleop_source] tracking=ok')
print('[sim_1k_physics] 999.8/1000 Hz (100%) · ncon=17')
print('[sim_1k_physics] sub-goal -> 3/11 (27%)  secret_predicate')
print('[sim_1k_physics] sub-goal <- 1/11 (9%)  secret_predicate')
print('[sim_1k_physics] episode 9 ended after 30 cycles (reason=manual); resetting (successes=3)')
print('[recorder] episode discarded: .episode_0003.partial-1234 (10 frames)')
print('[sim_1k_physics] sub-goal -> 0/4 (0%)  secret_predicate')
""")
    assert result.returncode == 0
    text = result.stdout
    for event in ("PICO disconnected", "PICO reconnected", "Tracking stale", "Tracking recovered",
                  "Low Physics", "Physics recovered", "3/11", "1/11", "0/4", "Reset  manual",
                  "Discarded  episode_0003"):
        assert text.count(event) == 1
    assert "secret_predicate" not in text and "REC" not in text


@pytest.mark.parametrize(("name", "code"), [("SIGINT", 130), ("SIGTERM", 143)])
def test_signal_drains_shutdown_output(teleop, name, code):
    result = teleop(f"""
import os, signal, time
def stop(signum, frame):
    os.write(2, b'x' * 262144 + b'\\n[Error] final timeout')
    raise SystemExit(0)
signal.signal(signal.{name}, stop)
os.kill(os.getppid(), signal.{name})
time.sleep(20)
""")
    assert result.returncode == code
    assert "[Error] final timeout" in result.stdout
    log = Path(next(line[5:] for line in result.stdout.splitlines() if line.startswith("Log  ")))
    assert log.read_bytes().endswith(b"x" * 262144 + b"\n[Error] final timeout")


def test_warnings_keep_distinct_failures(teleop):
    result = teleop("""
for t in [1, 2]:
    print(f'10:11:12 stdout  renderer:  2026-12-28T09:34:47Z [{t}ms] [Warning] [carb] Failed to start camera')
    print(f'10:11:12 stdout  renderer:  2026-12-28T09:34:47Z [{t}ms] [Warning] [carb] Failed to create directory')
print('Traceback (most recent call last):')
print('[Error] renderer timeout')
""")
    assert result.returncode == 0
    text = result.stdout
    assert text.count("Failed to start camera") == text.count("Failed to create directory") == 1
    assert "Traceback" in text and "[Error] renderer timeout" in text


def test_idle_resize_accounts_for_wrapped_rows(teleop):
    out = teleop("import time; time.sleep(0.5)", "--wrist", "1", terminal=True, resize_to=36)
    # Five of the eight original lines wrap in a 36-column terminal.
    before, after = out.split("\x1b[13A")
    assert "─" * 51 in before
    assert "─" * 35 + "\n" in after and "Wrist Enabled" in after
    assert "Log  " in before and "Log  " not in after


def test_onnx_affinity_reports_each_error_code_once(teleop):
    script = """
for index, code in enumerate((22, 22, 1, 22)):
    print(f'02:22:32 stdout  sonic_wbc:  2026-12-28 02:22:32.{index} '
          f'[E:onnxruntime:Default, env.cc:226 ThreadMain] pthread_setaffinity_np failed '
          f'for thread: {1000+index}, index: {index}, mask: {{{index}, }}, '
          f'error code: {code} error msg: Invalid argument.')
print('[E:onnxruntime:Default] model load failed')
"""
    out = teleop(script).stdout
    assert out.count("error code: 22") == out.count("error code: 1") == 1
    assert "model load failed" in out
    log = Path(next(line[5:] for line in out.splitlines() if line.startswith("Log  ")))
    assert log.read_text().count("pthread_setaffinity_np failed") == 4
    assert teleop(script, "--verbose").stdout.count("pthread_setaffinity_np failed") == 4


def test_pico_warmup_keeps_later_rate_alerts(teleop):
    out = teleop("""
for rate, pushed in ((0.0, 0), (20.1, 100), (21.0, 205)):
    print(f'⚠ [pico_stream] {rate}/50 Hz (0%) · pushed={pushed} dropped_no_client=0 '
          'connected=True — below 90% of target')
print('[pico_stream] 50.0/50 Hz (100%) · pushed=455 dropped_no_client=0 connected=True')
""").stdout
    assert "PICO Connected" in out and out.count("Low PICO rate") == 1
    assert "20.1/50 Hz" in out and "PICO recovered" in out


@pytest.mark.parametrize("terminal", [False, True])
def test_rgb_totals_survive_pause_drain_and_episode_index_reuse(teleop, terminal):
    script = """
print('[recorder] status episode=0 frames=1 missing_rgb=1 state=recording')
print('[recorder] status episode=0 frames=85 missing_rgb=55 state=paused')
print('[recorder] status episode=0 frames=99 missing_rgb=65 state=paused')
print('[recorder] status episode=0 frames=99 missing_rgb=65 state=recording')
print('[recorder] status episode=0 frames=100 missing_rgb=65 state=recording')
print('[recorder] status episode=0 frames=110 missing_rgb=73 state=recording')
print('[sim_1k_physics] episode 0 ended after 320 cycles (reason=external); resetting')
print('[recorder] status episode=0 frames=197 missing_rgb=129 state=recording')
print('[recorder] episode discarded: .episode_0000.partial-abc (197 frames)')
print('[recorder] status episode=0 frames=1 missing_rgb=0 state=recording')
print('[recorder] status episode=0 frames=12 missing_rgb=0 state=recording')
print('[recorder] episode written: episode_0000 (12 frames)')
print('[recorder] status episode=1 frames=3 missing_rgb=1 state=recording')
print('[sim_1k_physics] episode 2 ended after 23 cycles (reason=success); resetting')
print('[recorder] status episode=1 frames=8 missing_rgb=4 state=recording')
print('[recorder] episode written: episode_0001 (8 frames)')
"""
    result = teleop(script, terminal=terminal)
    out = result if terminal else result.stdout
    assert "Discarded  episode_0000    197 frames    129/197 without fresh RGB" in out
    assert "Saved  episode_0000    12 frames    0/12 without fresh RGB" in out
    assert "Saved  episode_0001    8 frames    4/8 without fresh RGB" in out
    assert "RGB stream recovered" not in out and out.count("Check the renderer") == 2
    assert out.count("Resumed  Episode") == 1
    if not terminal:
        raw = teleop(script, "--verbose").stdout
        assert "frames=197 missing_rgb=129" in raw and "without fresh RGB" not in raw


def test_rgb_reports_only_confirmed_counts_and_recovery(teleop):
    text = teleop("""
print('[recorder] status episode=0 frames=190 missing_rgb=125 state=recording')
print('[recorder] episode discarded: .episode_0000.partial-abc (197 frames)')
print('[recorder] episode written: episode_0000 (197 frames)')
print('[recorder] status episode=1 frames=10 missing_rgb=2 state=recording')
print('[recorder] status episode=1 frames=20 missing_rgb=2 state=paused')
print('[recorder] status episode=1 frames=20 missing_rgb=2 state=recording')
print('[recorder] status episode=1 frames=30 missing_rgb=2 state=recording')
print('[recorder] status episode=1 frames=25 missing_rgb=1 state=recording')
print('[recorder] episode written: episode_0001 (30 frames)')
""").stdout
    assert "125/190 without fresh RGB at last report" in text
    assert "/197" not in text
    assert "Saved  episode_0000    197 frames\n" in text
    assert "2/30 without fresh RGB" in text
    assert text.count("RGB stream recovered") == 1
    assert text.index("RGB stream recovered") > text.index("Resumed  Episode")

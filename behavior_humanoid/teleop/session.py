"""Launch a live pipeline in a private process group and reap only that group."""
import os
from pathlib import Path
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import time

from bhddl.catalog import scene_for

from ..config import asset_download_args, missing_teleop_assets, required_bhddl_activity
from .console import Console


def _open_log():
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    folder = state / "behavior-humanoid" / "teleop"
    prefix = time.strftime("teleop-%Y%m%d-%H%M%S-")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        return tempfile.NamedTemporaryFile(dir=folder, prefix=prefix, suffix=".log", delete=False)
    except OSError:
        return tempfile.NamedTemporaryFile(prefix=prefix, suffix=".log", delete=False)


def run(command, *, verbose=False):
    with _open_log() as log:
        console = Console(log, verbose)
        try:
            code = _supervise(command, console)
        finally:
            console.finish()
        if code:
            print(f"Teleop exited ({code}). See {log.name}", flush=True)
        return code


def _supervise(command, console):
    child = None
    stopping = None
    eof = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = signum

    def send(sig):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            return False
        return True

    def drain(timeout):
        nonlocal eof
        if eof:
            time.sleep(timeout)
        elif select.select([child.stdout], [], [], timeout)[0]:
            chunk = os.read(child.stdout.fileno(), 65536)
            if chunk:
                console.write(chunk)
            else:
                eof = True
        console.draw()

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        child = subprocess.Popen(command, start_new_session=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
        while stopping is None and child.poll() is None:
            drain(0.1)
        if stopping is None:
            return child.returncode
        # Give Dora the first opportunity to flush recordings and stop its nodes.
        child.send_signal(stopping)
        deadline = time.monotonic() + 10
        while child.poll() is None and time.monotonic() < deadline:
            drain(0.1)
        return 128 + stopping
    finally:
        try:
            if child is not None:
                if send(signal.SIGTERM):
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline:
                        child.poll()
                        if not send(0):
                            break
                        drain(0.05)
                    else:
                        send(signal.SIGKILL)
                child.wait()
                # A surviving descendant may still hold the write end open.
                deadline = time.monotonic() + 0.25
                while not eof and time.monotonic() < deadline:
                    drain(0.02)
                child.stdout.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    scene = scene_for(required_bhddl_activity("teleop"))
    missing = missing_teleop_assets(scene)
    if missing:
        command = shlex.join(asset_download_args("hf", Path.cwd() / "assets"))
        sys.exit("\n".join(["Missing or empty simulation assets", *map(str, missing),
                             "Fix any path overrides or use ./bh > Download > Simulation Assets.",
                             "To download the default assets from the command line, run", command]))
    verbose = sys.argv[1:2] == ["--verbose"]
    sys.exit(run(sys.argv[2:] if verbose else sys.argv[1:], verbose=verbose))

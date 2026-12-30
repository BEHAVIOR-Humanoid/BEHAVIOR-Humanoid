from collections import deque
from dataclasses import dataclass, field
import os
import re
import shutil
import sys
import textwrap
import time

from bhddl.catalog import scene_for
from bhddl.errors import TaskNotFoundError

TITLE = "BEHAVIOR HUMANOID  /  TELEOPERATION"
RATES = {"sim_1k_physics": "Physics", "sonic_wbc": "SONIC", "isaac_renderer": "Renderer",
         "pico_stream": "PICO", "teleop_source": "Teleop", "recorder": "Recorder"}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
FREQUENCY = re.compile(r"\[(\w+)\] (\d{1,6}(?:\.\d{1,3})?)/(\d{1,6}) Hz")
RECORDING = re.compile(r"\[recorder\] status episode=(\d{1,9}) frames=(\d{1,9}) "
                       r"missing_rgb=(\d{1,9}) state=(recording|paused)")
PROGRESS = re.compile(r"\[sim_1k_physics\] sub-goal\s+\S+ (\d{1,6})/(\d{1,6}) \((\d{1,3})%\)")
CLOSED = re.compile(r"\[recorder\] episode (written|discarded): \.?(episode_\d+)\S* \((\d{1,9}) frames\)")
AFFINITY = re.compile(r"\[E:onnxruntime:[^]]+\] pthread_setaffinity_np failed for thread: .*?"
                      r"error code: (\d{1,5}) error msg: (.+)")
ERROR = re.compile(r"\b(\w*error|\w*exception|fatal|panic(?:ked)?|failed|could not|cannot|"
                   r"rejected|discarding|remaining frozen|dropped stale|encoder unavailable|"
                   r"timeout|timed out|traceback|segmentation fault|permission denied|"
                   r"caused by|out of memory|no space left|valid tracking required)\b", re.I)


def _frames(count):
    return "1 frame" if str(count) == "1" else f"{count} frames"


@dataclass
class Status:
    task: str
    problem: str
    wrist: str
    phase: str = "Starting"
    episode: int | None = None
    frames: int = 0
    missing: int = 0
    fps: int | None = None
    progress: tuple[int, int, int] | None = None
    rates: dict[str, str] = field(default_factory=dict)
    pico: str = "Unknown"
    tracking: str = "Unknown"
    alerts: set[str] = field(default_factory=set)

    @property
    def active(self):
        return self.phase in ("Armed", "Recording", "Paused")

    @classmethod
    def from_env(cls):
        activity = os.environ.get("SIM_BHDDL_ACTIVITY", "")
        try:
            scene = scene_for(activity)
        except TaskNotFoundError:
            scene = "Unknown"
        preset = os.environ.get("BH_WRIST_CAMERA", "").strip().lower()
        wrist = "Disabled" if preset in ("0", "off", "none", "") else "Enabled"
        return cls(f"{scene}  ›  {activity}", os.environ.get("SIM_BHDDL_PROBLEM", "?"), wrist)

    def panel(self, width):
        length = min(width, max(51, len(self.task) + len(self.problem) + 14))
        rule = "─" * length
        title = self.task + "  " + f"Problem {self.problem}".rjust(length - len(self.task) - 2)
        recording = "● REC" if self.phase == "Recording" else self.phase
        if self.episode is not None:
            duration = "--:--.--"
            if self.fps:
                minutes, seconds = divmod(self.frames / self.fps, 60)
                duration = f"{int(minutes):02}:{seconds:05.2f}"
            recording += f"     Episode {self.episode:04}     {duration}    {_frames(self.frames)}"
        progress = "Progress  --"
        if self.progress:
            stage, total, percent = self.progress
            cells = min(24, max(0, length - 27))
            done = round(cells * percent / 100)
            bar = "█" * done + "░" * (cells - done)
            progress = f"Progress  {bar}    {stage}/{total}   {percent}%"
        rates = "   ".join(f"{name} {self.rates.get(name, '--')} Hz"
                           for name in ("Physics", "SONIC", "Renderer"))
        devices = f"PICO {self.pico}    Tracking {self.tracking}   Wrist {self.wrist}"
        lines = [TITLE, rule, title, recording, progress, rule, rates, devices]
        return [row for line in lines for row in textwrap.wrap(line, width)]


class Console:
    def __init__(self, log, verbose):
        self.log = log
        self.verbose = verbose
        self.live = not verbose and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
        self.color = self.live and "NO_COLOR" not in os.environ and os.getenv("MONITOR_COLOR") != "0"
        self.status = Status.from_env()
        self.last_panel = []
        self.next_draw = 0.0
        self.partial = b""
        self.recent_warnings = deque(maxlen=16)
        launch = os.environ.pop("BH_TELEOP_LAUNCH", "")
        if launch:
            log.write((launch + "\n").encode())
            if verbose:
                print(launch)
        if not verbose and not self.live:
            print(f"{TITLE}\n{self.status.task}    Problem {self.status.problem}")
        print(f"Log  {log.name}", flush=True)
        self.draw()

    @staticmethod
    def _size():
        size = os.get_terminal_size(sys.stdout.fileno())
        return size if size.columns and size.lines else shutil.get_terminal_size()

    def _clear(self):
        if not self.last_panel:
            return ""
        # A narrower terminal reflows the old panel before it receives our next write.
        columns, lines = self._size()
        rows = sum(1 + (len(row) - 1) // columns for row in self.last_panel)
        self.last_panel = []
        return f"\x1b[{min(rows, lines - 1)}A\r\x1b[J"

    def draw(self):
        if not self.live or time.monotonic() < self.next_draw:
            return
        self.next_draw = time.monotonic() + 0.1
        size = self._size()
        panel = self.status.panel(max(1, size.columns - 1))
        if len(panel) >= size.lines:
            panel = panel[:max(1, size.lines - 1)]
        if panel != self.last_panel:
            text = "\n".join(panel)
            if self.color:
                text = text.replace("● REC", "\x1b[31m● REC\x1b[0m").replace("Paused", "\x1b[33mPaused\x1b[0m")
            print(self._clear() + text, flush=True)
            self.last_panel = panel

    def event(self, text, *, warning=False):
        if self.color and warning:
            text = f"\x1b[33m{text}\x1b[0m"
        print(self._clear() + text, flush=True)
        self.next_draw = 0.0

    def write(self, chunk):
        self.log.write(chunk)
        self.log.flush()
        if self.verbose:
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            return
        parts = (self.partial + chunk).split(b"\n")
        self.partial = parts.pop()[:16384]
        for line in parts:
            self._line(line[:16384])

    def finish(self):
        if self.partial:
            self._line(self.partial)
        self.next_draw = 0.0
        self.draw()

    def _alert(self, key, active, warning, recovery):
        alerts = self.status.alerts
        if active and key not in alerts:
            alerts.add(key)
            self.event("Warning  " + warning, warning=True)
        elif not active and key in alerts:
            alerts.remove(key)
            self.event(recovery)

    def _links(self):
        s = self.status
        if s.active or s.pico == "Connected":
            self._alert("connection", s.pico == "Disconnected",
                        "PICO disconnected. Reconnect the camera in PC Service.", "PICO reconnected")
        if s.tracking == "OK" or (s.tracking != "Unknown" and (s.active or s.pico == "Connected")):
            self._alert("tracking", s.tracking != "OK",
                        f"Tracking {s.tracking.lower()}. Check XRT body tracking.", "Tracking recovered")

    def _recording(self, match):
        s = self.status
        episode, frames, missing = map(int, match.groups()[:3])
        if not frames or missing > frames:
            return
        if s.episode != episode:
            s.frames = s.missing = 0
            s.alerts.discard("rgb")
        elif frames < s.frames or missing < s.missing:
            return
        self._alert("waiting", False, "", "Recorder inputs ready")
        phase = "Paused" if match[4] == "paused" else "Recording"
        if s.phase == "Resetting" and s.episode == episode:
            phase = "Resetting"
        elif s.phase != phase or s.episode != episode:
            name = "Paused" if phase == "Paused" else "Resumed" if s.episode == episode else "Recording"
            self.event(f"{name}  Episode {episode:04}    {_frames(frames)}", warning=name == "Paused")
        if missing > s.missing:
            self._alert("rgb", True, f"{_frames(missing)} without fresh RGB. Check the renderer.", "")
        elif phase == s.phase == "Recording" and frames - s.frames >= 10:
            self._alert("rgb", False, "", f"RGB stream recovered  {frames - s.frames} fresh frames")
        s.phase, s.episode, s.frames, s.missing = phase, episode, frames, missing
        self._links()

    def _monitor(self, line):
        s = self.status
        if "[pico_stream]" in line and (match := re.search(r"\bconnected=(True|False)", line)):
            pico = "Connected" if match[1] == "True" else "Disconnected"
            if pico != s.pico:
                if pico == "Connected" and "connection" not in s.alerts:
                    self.event("PICO Connected")
                elif pico == "Disconnected" and not s.active:
                    self.event("PICO Disconnected")
                s.pico = pico
                self._links()
        if (rate := FREQUENCY.search(line)) and rate[1] in RATES:
            name = RATES[rate[1]]
            if name == "SONIC" and re.search(r"\btick=1\b", line):
                return
            actual = rate[2].removesuffix(".0")
            first_frame = (name == "PICO" and name not in s.rates
                           and re.search(r"\bpushed=0 dropped_no_client=0\b", line))
            s.rates[name] = actual
            low = not first_frame and "below " in line and "of target" in line
            self._alert(name, low, f"Low {name} rate  {actual}/{rate[3]} Hz",
                        f"{name} recovered  {actual} Hz")
        elif affinity := AFFINITY.search(line):
            self._alert(f"affinity-{affinity[1]}", True,
                        f"ONNX Runtime pthread_setaffinity_np failed (error code: {affinity[1]}). "
                        f"{affinity[2]}", "")
        elif "[recorder] waiting for" in line and re.search(r"\(skip \d{3,}", line):
            self._alert("waiting", True, line, "")
        elif ("[TaskEnv] reset: discarding layout" in line
              or "[simulation_context.py] WARNING: The `enable_external_forces_every_iteration`" in line
              or re.search(r"waiting for .* \(timeout \d+ s\)", line)):
            return
        elif ERROR.search(line) or "⚠" in line or re.search(r"\bWARN(?:ING)?\b", line):
            message = re.sub(r"^\S+Z \[[\d,]+ms\] |^\d\d:\d\d:\d\d\s+", "", line)
            if message not in self.recent_warnings:
                self.event(message, warning=True)
                self.recent_warnings.append(message)

    def _line(self, raw):
        line = ANSI.sub("", raw.decode(errors="replace")).strip()
        line = re.sub(r"^\d\d:\d\d:\d\d\s+(?:stdout|stderr)\s+\w+:\s+", "", line)
        s = self.status
        if match := PROGRESS.search(line):
            stage, total, percent = map(int, match.groups())
            value = (stage, total, percent) if total and stage <= total and percent <= 100 else None
            if value and value != s.progress and not self.live:
                self.event(f"Progress  {stage}/{total}   {percent}%")
            s.progress = value
            if s.phase in ("Starting", "Resetting"):
                s.phase = "Idle"
        elif "[sim_1k_physics] sub-goal" in line or re.search(r"\[sim_1k_physics\]\s+\d+\.\s", line):
            return
        elif match := RECORDING.search(line):
            self._recording(match)
        elif match := CLOSED.search(line):
            action = "Saved" if match[1] == "written" else "Discarded"
            summary = f"{action}  {match[2]}    {_frames(match[3])}"
            if s.episode is not None and match[2] == f"episode_{s.episode:04}":
                if s.frames == int(match[3]):
                    summary += f"    {s.missing}/{s.frames} without fresh RGB"
                elif s.missing and s.frames < int(match[3]):
                    summary += f"    {s.missing}/{s.frames} without fresh RGB at last report"
            self.event(summary)
            s.phase, s.episode, s.frames, s.missing = "Idle", None, 0, 0
            s.alerts.discard("rgb")
        elif match := re.search(r"\[sim_1k_physics\] episode \d+ ended .*?\(reason=([\w-]+)", line):
            self.event(f"Reset  {match[1]}")
            s.progress = None
            s.phase = "Resetting"
            s.alerts.difference_update(("connection", "tracking", "Recorder", "waiting"))
        elif match := re.search(r"\[recorder\] writing per-episode dirs under (.*) \(rgb\.mp4", line):
            self.event(f"Output  {match[1]}")
        elif match := re.search(r"\[recorder\] target record rate: (\d{1,4}) Hz", line):
            s.fps = int(match[1])
        elif match := re.search(r"BHDDL seed (?:pinned|randomized) to (\d+)", line):
            self.event(f"Seed  {match[1]}")
        elif "[pico_stream] waiting for XR OPEN_CAMERA" in line:
            self.event("PICO  Waiting for XR OPEN_CAMERA. Click Listen in PC Service.")
        elif "[sim_1k_physics] renderer ready" in line:
            self.event("Renderer ready")
        elif "[teleop_source] state -> teleop" in line and s.episode is None:
            s.phase = "Armed"
            self._links()
        elif "[teleop_source] state -> idle" in line and s.episode is None:
            s.phase = "Idle"
        elif match := re.search(r"\[teleop_source\] tracking=(ok|invalid|stale)\b", line):
            s.tracking = {"ok": "OK", "invalid": "Invalid", "stale": "Stale"}[match[1]]
            self._links()
        elif "[teleop_source] xrt STALE" in line:
            s.tracking = "Stale"
            self._links()
        elif "[teleop_source] xrt stream recovered" in line:
            s.tracking = "Unknown"
            if "tracking" in s.alerts:
                s.alerts.remove("tracking")
                self.event("XRT stream recovered")
        else:
            self._monitor(line)

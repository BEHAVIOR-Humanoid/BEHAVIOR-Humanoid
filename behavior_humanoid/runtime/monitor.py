"""Lightweight loop-rate + data-staleness monitors for the dora nodes.

Every node in this package runs a real-time loop at some *expected* rate
(self-paced like teleop_source's 100 Hz / bhddl_sim's 1 kHz, or driven by a
``dora/timer`` like sonic_wbc's 50 Hz). This module gives every node a single,
consistent way to:

  1. log its ACTUAL loop rate against its expected rate (so a glance at the
     logs confirms each node is keeping up), and
  2. shout a YELLOW warning the moment that rate sags more than a configurable
     margin (default 10 %) below the expected rate — i.e. ``actual < 0.9 *
     expected`` — which is the symptom of a node that has fallen behind.

It also provides a :class:`StalenessMonitor` for the live XRT body-pose stream:
the PICO link can stall (WiFi airtime contention) and start re-delivering the
SAME frame, or stop delivering frames to a consumer entirely. Either way the
downstream robot is then driven by stale poses, so the monitor warns (in
yellow) when no FRESH pose has been seen within a threshold.

Design goals: zero heavy deps (stdlib + numpy, both already imported by the
nodes), cheap enough to call on a 1 kHz hot loop (a counter increment plus one
``time.monotonic()``), and self-rate-limiting so warnings never spam.
"""
from __future__ import annotations

import os
import time
from typing import Callable

import numpy as np

_YELLOW = "\033[33m"
_RESET = "\033[0m"


def _use_color() -> bool:
    """Yellow warnings on by default; honour NO_COLOR and MONITOR_COLOR=0.

    Dora captures each node's stdout and re-prints it with an ``id`` prefix;
    ANSI SGR codes pass through unchanged, so the warning shows up yellow in a
    normal terminal. Set ``NO_COLOR=1`` or ``MONITOR_COLOR=0`` to disable.
    """
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("MONITOR_COLOR") == "0":
        return False
    return True


def _yellow(text: str, color: bool) -> str:
    return f"{_YELLOW}{text}{_RESET}" if color else text


def warn(text: str, *, color: bool | None = None) -> None:
    """Print a one-off yellow warning line (flushed)."""
    c = _use_color() if color is None else color
    print(_yellow(f"⚠ {text}", c), flush=True)


class FreqMonitor:
    """Track a loop's actual rate and warn when it runs below the expected one.

    Call :meth:`tick` exactly once per unit of work (one loop iteration / one
    emitted frame / one processed timer event). Every ``interval_s`` seconds it
    prints one line::

        [name] 49.8/50 Hz (100%) · <extra>

    and, when the measured rate is below ``warn_ratio`` of ``expected_hz``
    (default 0.9 → 10 % low), the line turns yellow and gains a ``⚠ … — below
    90% of target`` suffix.

    Parameters
    ----------
    name:
        Log prefix, e.g. ``"sonic_wbc"`` (printed as ``[sonic_wbc]``).
    expected_hz:
        The rate this loop is supposed to run at.
    warn_ratio:
        Fraction of ``expected_hz`` below which the line warns. 0.9 ⇒ warn at
        >10 % slow.
    interval_s:
        How often to emit a line / evaluate the rate.
    warmup_s:
        Suppress warnings for this long after construction, so slow startup
        (model/env load, client connect) doesn't trip a false alarm.
    is_active:
        Optional ``() -> bool``. When given and it returns ``False`` at an
        interval boundary, the loop is considered legitimately idle (e.g. a
        streamer with no client connected, a sim frozen waiting for its first
        action): the line is tagged ``· idle`` and the low-rate warning is
        suppressed for that window.
    color:
        Force colour on/off; defaults to :func:`_use_color`.
    """

    def __init__(
        self,
        name: str,
        expected_hz: float,
        *,
        warn_ratio: float = 0.9,
        interval_s: float = 5.0,
        warmup_s: float = 3.0,
        is_active: Callable[[], bool] | None = None,
        color: bool | None = None,
    ) -> None:
        self.name = str(name)
        self.expected_hz = float(expected_hz)
        self.warn_ratio = float(warn_ratio)
        self.interval_s = float(interval_s)
        self.warmup_s = float(warmup_s)
        self.is_active = is_active
        self.color = _use_color() if color is None else bool(color)
        self._count = 0
        self._t0 = time.monotonic()
        self._start = self._t0

    def reset_window(self) -> None:
        """Drop the in-progress measurement window without emitting a line.

        Call this while the loop is legitimately paused (sim frozen waiting for
        its first action, recorder between episodes, streamer with no client) so
        the idle gap isn't averaged into the next window and mistaken for a slow
        loop. Cheap enough to call every paused iteration.
        """
        self._count = 0
        self._t0 = time.monotonic()

    def tick(self, n: int = 1, *, extra: "str | Callable[[], str] | None" = None) -> float | None:
        """Count ``n`` units of work; maybe emit a line. Returns the measured Hz
        on an interval boundary, else ``None``.

        ``extra`` may be a string or a zero-arg callable returning a string; the
        callable is only invoked on the (rare) interval-boundary print, so hot
        loops pay nothing to attach rich detail.
        """
        self._count += n
        now = time.monotonic()
        elapsed = now - self._t0
        if elapsed < self.interval_s:
            return None

        hz = self._count / elapsed if elapsed > 0 else 0.0
        self._count = 0
        self._t0 = now

        active = True if self.is_active is None else bool(self.is_active())
        warming = (now - self._start) < self.warmup_s
        pct = (100.0 * hz / self.expected_hz) if self.expected_hz > 0 else 100.0
        detail = extra() if callable(extra) else extra
        line = f"[{self.name}] {hz:.1f}/{self.expected_hz:.0f} Hz ({pct:.0f}%)"
        if detail:
            line += f" · {detail}"

        if not active:
            print(f"{line} · idle", flush=True)
        elif not warming and hz < self.warn_ratio * self.expected_hz:
            margin = int(round(self.warn_ratio * 100))
            print(_yellow(f"⚠ {line} — below {margin}% of target", self.color), flush=True)
        else:
            print(line, flush=True)
        return hz


class StalenessMonitor:
    """Warn (rate-limited) when a stream stops producing FRESH values.

    Two ways to feed it, depending on which side of the stream you're on:

    * **Producer / source** (e.g. teleop_source reading the PICO SDK, which
      re-returns the same buffer when the link stalls): call
      :meth:`update_value` with the latest array each poll — it marks the
      stream fresh only when the value actually *changed*.
    * **Consumer** (e.g. sonic_wbc / recorder receiving ``xrt_raw_body_poses``
      dora events): call :meth:`mark_fresh` on every arriving input event.

    Either way, call :meth:`check` once per loop. If more than ``max_stale_s``
    has elapsed since the last fresh value, it prints a yellow warning (at most
    once per ``warn_interval_s``), and prints a one-line recovery notice when
    fresh data resumes. Nothing is printed until the first fresh value arrives,
    so a not-yet-connected stream doesn't warn at startup.

    Parameters
    ----------
    name:
        Log prefix, e.g. ``"teleop_source"``.
    max_stale_s:
        Age (seconds) past which the stream is considered stale.
    label:
        What the stream is, e.g. ``"xrt"`` (used in the message).
    warn_interval_s:
        Minimum gap between repeated stale warnings.
    """

    def __init__(
        self,
        name: str,
        max_stale_s: float,
        *,
        label: str = "xrt",
        warn_interval_s: float = 5.0,
        color: bool | None = None,
    ) -> None:
        self.name = str(name)
        self.max_stale_s = float(max_stale_s)
        self.label = str(label)
        self.warn_interval_s = float(warn_interval_s)
        self.color = _use_color() if color is None else bool(color)
        self._last_fresh: float | None = None
        self._last_warn: float = 0.0
        self._last_value: np.ndarray | None = None
        self._stale = False

    def mark_fresh(self) -> None:
        """Record that a fresh value just arrived (consumer side)."""
        self._last_fresh = time.monotonic()
        if self._stale:
            self._stale = False
            print(f"[{self.name}] {self.label} stream recovered (fresh again)", flush=True)

    def update_value(self, arr) -> bool:
        """Producer side: mark fresh only if ``arr`` differs from the last one.

        Returns ``True`` when the value changed (i.e. genuinely fresh). A frozen
        link that keeps re-delivering identical bytes returns ``False`` and lets
        the stream age toward the stale threshold. (Live sensors always jitter,
        so a real feed changes well within ``max_stale_s``.)
        """
        a = np.asarray(arr)
        changed = (
            self._last_value is None
            or a.shape != self._last_value.shape
            or not np.array_equal(a, self._last_value)
        )
        if changed:
            self._last_value = a.copy()
            self.mark_fresh()
        return changed

    def check(self) -> float | None:
        """Call once per loop. Warn if stale. Returns the current age (s) once a
        first value has been seen, else ``None``."""
        if self._last_fresh is None:
            return None
        now = time.monotonic()
        age = now - self._last_fresh
        if age > self.max_stale_s:
            self._stale = True
            if now - self._last_warn >= self.warn_interval_s:
                self._last_warn = now
                print(
                    _yellow(
                        f"⚠ [{self.name}] {self.label} STALE: no fresh update for "
                        f"{age * 1000:.0f} ms (threshold {self.max_stale_s * 1000:.0f} ms)",
                        self.color,
                    ),
                    flush=True,
                )
        return age


def xrt_staleness_monitor(name: str, *, default_ms: float = 250.0) -> StalenessMonitor:
    """Build an XRT :class:`StalenessMonitor` with the project's default policy.

    The stale threshold defaults to ``default_ms`` and is overridable per run
    via the ``XRT_STALE_MS`` env var (e.g. ``XRT_STALE_MS=400``).
    """
    try:
        ms = float(os.environ.get("XRT_STALE_MS", default_ms))
    except (TypeError, ValueError):
        ms = default_ms
    return StalenessMonitor(name, ms / 1000.0, label="xrt")

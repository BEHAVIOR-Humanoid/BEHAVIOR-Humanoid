"""Generation helpers for reset-safe control streams."""
from __future__ import annotations

from typing import Any


def event_generation(event: dict[str, Any]) -> int | None:
    """Return an event's control generation, if it carries one."""
    metadata = event.get("metadata", {}) or {}
    try:
        return int(metadata["generation"])
    except (KeyError, TypeError, ValueError):
        return None


def event_matches_generation(event: dict[str, Any], current: int) -> bool:
    """Accept unversioned events or events from exactly the active generation."""
    generation = event_generation(event)
    return generation is None or generation == current


def generation_metadata(generation: int) -> dict[str, str]:
    """Return metadata for data derived from one simulator generation."""
    return {"generation": str(int(generation))}


def reset_next_generation(event: dict[str, Any], fallback: int) -> int:
    """Read the reset authority's next generation.

    KeyError falls back: an unversioned reset authority is a dataflow that predates the
    generation gate, which `require_generation` exists to allow. Present-but-malformed
    does not: only our own producer writes this, so it raises.
    """
    metadata = event.get("metadata", {}) or {}
    if "next_generation" not in metadata:
        return fallback
    return int(metadata["next_generation"])


class ControlGenerationGate:
    """Make a reset/control handshake independent of channel arrival order.

    A source may announce that a generation is ready before the consumer sees
    the corresponding reset. Future controls remain rejected, but the readiness
    announcement is remembered and consumed when that reset arrives.
    """

    def __init__(self, current: int = 0) -> None:
        self.current = int(current)
        self._ready_generations: set[int] = set()

    def matches(self, event: dict[str, Any]) -> bool:
        return event_matches_generation(event, self.current)

    def observe_ready(self, event: dict[str, Any]) -> bool:
        """Record a readiness event; return true when it is current now."""
        generation = event_generation(event)
        if generation is None:
            return True
        if generation > self.current:
            self._ready_generations.add(generation)
            return False
        return generation == self.current

    def advance(self, event: dict[str, Any]) -> bool:
        """Advance on reset and report whether readiness arrived beforehand."""
        self.current = reset_next_generation(event, self.current + 1)
        ready = self.current in self._ready_generations
        self._ready_generations = {
            generation
            for generation in self._ready_generations
            if generation > self.current
        }
        return ready


class GenerationChannelBuffer:
    """Keep latest channel values separated across reset generations."""

    def __init__(self, current: int = 0, *, require_generation: bool = True) -> None:
        self.current = int(current)
        self.require_generation = bool(require_generation)
        self.dropped = 0
        self._values: dict[int, dict[str, Any]] = {}

    def put(self, channel: str, event: dict[str, Any], value: Any) -> bool:
        """Store current/future data; return whether it is active now."""
        generation = event_generation(event)
        if generation is None:
            if self.require_generation:
                self.dropped += 1
                return False
            generation = self.current
        if generation < self.current:
            self.dropped += 1
            return False
        self._values.setdefault(generation, {})[channel] = value
        return generation == self.current

    def advance(self, event: dict[str, Any]) -> int:
        """Activate reset generation, retaining data that arrived before reset."""
        next_generation = reset_next_generation(event, self.current + 1)
        if next_generation < self.current:
            return self.current
        self.current = next_generation
        self._values = {
            generation: values
            for generation, values in self._values.items()
            if generation >= self.current
        }
        return self.current

    def get(self, channel: str, default: Any = None) -> Any:
        return self._values.get(self.current, {}).get(channel, default)

    def has(self, *channels: str) -> bool:
        values = self._values.get(self.current, {})
        return all(channel in values for channel in channels)


PAUSE_PRODUCERS = frozenset({"teleop_source", "sonic_wbc"})
PAUSE_PARTICIPANTS = PAUSE_PRODUCERS | {"renderer", "recorder", "pico_stream", "isaac_viewer"}


class PauseCoordinator:
    """Physics-owned barrier. No clocks, transports, or simulator dependencies.

    A reset generation invalidates the entire handshake. Within a generation,
    pause_id identifies a stop and run_epoch fences data after each restart.
    Requests are sequenced so a delayed button press cannot undo a newer one.
    """

    def __init__(self, participants=PAUSE_PARTICIPANTS):
        self.participants = frozenset(participants)
        self.generation = 0
        self.run_epoch = 0
        self.pause_id = 0
        self.phase = "running"
        self.want_paused = False
        self.request_index = -1
        self.acks: dict[str, dict] = {}

    @property
    def frozen(self) -> bool:
        return self.phase != "running"

    def message(self) -> dict:
        return dict(generation=self.generation, run_epoch=self.run_epoch,
                    pause_id=self.pause_id, phase=self.phase)

    def request(self, message: dict) -> bool:
        if (message["generation"] != self.generation
                or message["request_index"] <= self.request_index):
            return False
        self.request_index = message["request_index"]
        self.want_paused = bool(message["paused"])
        return True

    def acknowledge(self, message: dict) -> bool:
        if (any(message.get(k) != v for k, v in self.message().items())
                or message.get("node") not in self.participants
                or self.phase not in ("pausing", "resuming")):
            return False
        self.acks.setdefault(message["node"], message)
        return True

    def advance(self) -> dict | None:
        phase = self.phase
        if phase == "running" and self.want_paused:
            self.pause_id += 1
            self.phase = "pausing"
        elif phase == "pausing" and self.participants <= self.acks.keys():
            self.phase = "paused"
        elif phase == "paused" and not self.want_paused:
            self.run_epoch += 1
            self.phase = "resuming"
        elif phase == "resuming" and self.participants <= self.acks.keys():
            # Even if another pause was requested during preparation, release
            # this barrier before starting the next. The caller advances again
            # before doing any physics, so no substep slips through.
            self.phase = "running"
        else:
            return None
        self.acks = {}
        return self.message()

    def reset(self, generation: int) -> None:
        self.generation = generation
        self.run_epoch = 0
        self.pause_id = 0
        self.phase = "running"
        self.want_paused = False
        self.request_index = -1
        self.acks = {}


class ActiveClock:
    """Monotonic clock with coordinated pauses removed (not a wall timestamp)."""

    def __init__(self):
        self.paused_at: float | None = None
        self.excluded = 0.0

    def set_paused(self, paused: bool, now: float) -> None:
        if paused and self.paused_at is None:
            self.paused_at = now
        elif not paused and self.paused_at is not None:
            self.excluded += now - self.paused_at
            self.paused_at = None

    def now(self, now: float) -> float:
        return (self.paused_at if self.paused_at is not None else now) - self.excluded

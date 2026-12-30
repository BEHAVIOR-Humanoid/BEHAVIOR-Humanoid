"""Transport adapter for the live graph's coordinated pause.

The adapter gates work, not processes. Node-local simulator/policy/renderer
objects stay in place. Complete producer bundles travel in barrier snapshots;
ordinary streams keep their existing Arrow formats. Only the live graph enables
this adapter.
"""
from __future__ import annotations

from collections import deque
import json
import os
import time

import pyarrow as pa

from behavior_humanoid.runtime.control_protocol import PAUSE_PRODUCERS, reset_next_generation
from behavior_humanoid.recording.recording_sync import snapshot_metadata


def send_json(node, channel: str, value: dict) -> None:
    node.send_output(channel, pa.array([json.dumps(value)], type=pa.string()))


def read_json(event: dict) -> dict:
    return json.loads(event["value"][0].as_py())


def input_event(channel: str, value, metadata=None, *, string=False) -> dict:
    return {"type": "INPUT", "id": channel,
            "value": pa.array([json.dumps(value)], type=pa.string()) if string
            else pa.array(value, type=pa.float32()), "metadata": metadata or {}}


def bundle_events(bundle: dict, metadata: dict) -> list[dict]:
    result = []
    for channel in ("xrt_raw_body_poses", "hand_left", "hand_right", "neck"):
        if channel in bundle:
            saved = bundle[channel]
            dtype = pa.string() if saved["type"] == "string" else pa.float32()
            result.append({"type": "INPUT", "id": channel,
                           "value": pa.array(saved["value"], type=dtype),
                           "metadata": {**saved.get("metadata", {}), **metadata}})
    return result


class PauseNode:
    """Wrap a Dora node, keeping bounded caches and acknowledging completed work.

    ``try_recv`` must be called by the same thread that calls ``send_output``.
    Acknowledgement happens on the *next* receive, after the caller has finished
    processing a delivered event (including all outputs for that operation).
    """

    def __init__(self, node, role: str, *, enabled: bool | None = None):
        self.raw = node
        self.role = role
        self.enabled = (os.environ.get("SIM_COORDINATED_PAUSE", "0") == "1"
                        if enabled is None else enabled)
        self.generation = 0
        self.run_epoch = 0
        self.pause_id = 0
        self.phase = "running"
        self.outputs: dict = {}
        self.snapshot: dict | None = None
        self.pending = deque()
        self.early: dict = {}
        self.images: dict = {}
        self.final_outputs: dict = {}
        self._after = None
        self._ack_pending = False
        self._acked = None
        self._boundary_queued = False
        self._rendering_boundary = False
        self._wait_feedback = False
        self._drain_ticks = False
        self._next_ui = 0.0
        self._next_idle = 0.0
        self._next_tick = 0.0
        self._state_step = 0
        self.ready = lambda: True
        self.idle = lambda: None
        self.stopped = False

    @property
    def frozen(self) -> bool:
        return self.enabled and self.phase != "running"

    def identity(self) -> dict:
        return dict(generation=self.generation, run_epoch=self.run_epoch,
                    pause_id=self.pause_id, phase=self.phase)

    def metadata(self) -> dict:
        return {k: str(v) for k, v in self.identity().items() if k != "phase"}

    def _token(self, message: dict) -> tuple:
        return tuple(int(message.get(k, -1)) for k in ("generation", "pause_id", "run_epoch"))

    def send_output(self, channel, value, metadata=None):
        if not self.enabled:
            return self.raw.send_output(channel, value, metadata=metadata)
        md = {**(metadata or {}), **self.metadata()}
        if self.role == "renderer":
            md.setdefault("sim_step", str(self._state_step))
        if channel in {"pause_request", "reset_request", "render_ready"}:
            return self.raw.send_output(channel, value, metadata=md)
        if self.role in PAUSE_PRODUCERS:
            self.outputs[channel] = {"value": value.to_pylist(), "type": str(value.type),
                                     "metadata": md}
        if self._rendering_boundary and channel in ("vision_frame", "vision_3rd"):
            self.final_outputs[channel] = (value, md)
            return
        if self.frozen:
            return
        return self.raw.send_output(channel, value, metadata=md)

    def _ack(self):
        token = (*self._token(self.identity()), self.phase)
        if self.phase not in ("pausing", "resuming") or token == self._acked:
            return
        if not self.ready():
            self._ack_pending = True
            return
        self._ack_pending = False
        message = {**self.identity(), "node": self.role}
        if self.role in PAUSE_PRODUCERS:
            message["bundle"] = self.outputs
        send_json(self.raw, "pause_ack", message)
        self._acked = token

    def _finish(self):
        after, self._after = self._after, None
        if after == "render":
            if "vision_frame" not in self.final_outputs:
                # Never acknowledge a render that did not actually produce pixels.
                raise RuntimeError("pause boundary render produced no vision_frame")
            has_third = "vision_3rd" in self.final_outputs
            for channel in ("vision_3rd", "vision_frame"):
                if channel in self.final_outputs:
                    value, md = self.final_outputs[channel]
                    md = {**md, "pause_boundary": "1", "has_third": str(int(has_third)),
                          "sim_step": str(self.snapshot["sim_step"])}
                    md.update(snapshot_metadata(self.snapshot, boundary=True))
                    self.raw.send_output(channel, value, metadata=md)
            self.final_outputs.clear()
            self._rendering_boundary = False
            self._ack()
        elif after == "ack" or self._ack_pending:
            self._ack()

    def _stage(self, *, recorder=False, renderer=False):
        snap = self.snapshot
        md = {**self.metadata(), "pause_boundary": "1", "sim_step": str(snap["sim_step"])}
        if recorder or renderer:
            md.update(snapshot_metadata(snap, boundary=True))
        events = []
        if recorder:
            # Frozen observation already includes its last-applied command.
            return [input_event("record_snapshot", snap, md, string=True)]
        bundles = snap.get("bundles", {})
        if self.role == "sonic_wbc":
            events.extend(bundle_events(bundles.get("teleop_source", {}), md))
        if renderer:
            for key in ("obj_states", "info", "robot_links"):
                events.append(input_event(key, snap[key], md, string=True))
        if self.role == "sonic_wbc" or renderer:
            events.append(input_event("state", snap["state"], md))
        return events

    def _queue_boundary(self):
        if (self.phase != "pausing" or self.snapshot is None or self._boundary_queued):
            return
        if self.role == "renderer":
            self._boundary_queued = True
            self.pending.extend(self._stage(renderer=True))
            self.pending.append({"type": "INPUT", "id": "tick", "value": pa.array([]),
                                 "metadata": self.metadata(), "_pause_after": "render",
                                 "_pause_render": True})
        elif self.role in ("recorder", "pico_stream", "isaac_viewer"):
            ego = self.images.get("vision_frame")
            if ego is None:
                return
            needs_third = self.role != "pico_stream" and ego["metadata"].get("has_third") == "1"
            if needs_third and "vision_3rd" not in self.images:
                return
            self._boundary_queued = True
            if needs_third:
                self.pending.append(self.images["vision_3rd"])
            self.pending.append(ego)
            if self.role == "recorder":
                self.pending.extend(self._stage(recorder=True))
            self.pending[-1] = {**self.pending[-1], "_pause_after": "ack"}

    def _phase(self, event):
        message = read_json(event)
        if message["generation"] > self.generation:
            self.early["phase"] = event
            return
        if message["generation"] != self.generation:
            return
        order = {"pausing": 0, "paused": 1, "resuming": 2, "running": 3}
        if (message["pause_id"], message["run_epoch"], order[message["phase"]]) <= (
                self.pause_id, self.run_epoch, order[self.phase]):
            return
        if message["phase"] == "resuming" and self.snapshot is None:
            # Producer acknowledgements precede the snapshot. The coordinator's
            # phase and snapshot are different edges, so resume can overtake it.
            self.early["resume"] = event
            return
        old = self.phase
        self.phase = message["phase"]
        self.pause_id = message["pause_id"]
        self.run_epoch = message["run_epoch"]
        self._acked = None
        self._ack_pending = False
        self.pending.append(event)
        if self.phase == "pausing":
            self.snapshot = None
            self.images = {}
            self._boundary_queued = False
            if self.role in PAUSE_PRODUCERS:
                self.pending[-1] = {**event, "_pause_after": "ack"}
            for key in ("snapshot", "vision_3rd", "vision_frame"):
                early = self.early.pop(key, None)
                if early is not None:
                    self._ingest(early)
        elif self.phase == "resuming":
            # The same complete frozen snapshot is authoritative in both phases.
            if self.role == "sonic_wbc":
                self.pending.extend(self._stage())
            # Source readiness additionally requires valid tracking (ready callback).
            self.pending[-1] = {**self.pending[-1], "_pause_after": "ack"}
        elif self.phase == "running" and old == "resuming":
            # A pause during startup may precede the very first policy action.
            # In that case physics cannot advance until SONIC computes one.
            self._wait_feedback = self.role == "sonic_wbc" and bool(
                {"action_body", "control_bundle"} & self.outputs.keys())
            self._drain_ticks = True
            self._next_tick = time.monotonic() + 0.02
        self._queue_boundary()

    def _ingest(self, event):
        if event["type"] == "STOP":
            self.stopped = True
            self.pending.append(event)
            return
        if event["type"] != "INPUT":
            self.pending.append(event)
            return
        eid = event["id"]
        if eid == "reset_event":
            generation = reset_next_generation(event, self.generation + 1)
            if generation <= self.generation:
                return
            self.generation = generation
            self.run_epoch = self.pause_id = 0
            self.phase = "running"
            self.snapshot = None
            self.outputs.clear()
            self.images.clear()
            self.pending.clear()
            self._after = None
            self._ack_pending = self._boundary_queued = self._wait_feedback = False
            self._rendering_boundary = self._drain_ticks = False
            self.final_outputs.clear()
            self._state_step = 0
            self._acked = None
            self.pending.append(event)
            early = self.early.pop("phase", None)
            if early is not None:
                self._phase(early)
            return
        if eid == "pause_control":
            self._phase(event)
            return
        if eid == "pause_snapshot":
            snap = read_json(event)
            if self._token(snap) > self._token(self.identity()):
                self.early["snapshot"] = event
            elif (self._token(snap) == self._token(self.identity())
                  and self.phase in ("pausing", "paused")):
                if self.snapshot is None:
                    self.snapshot = snap
                    self.pending.append(event)
                    self._queue_boundary()
                    early = self.early.pop("resume", None)
                    if early is not None:
                        self._phase(early)
            return
        md = event.get("metadata", {}) or {}
        if md.get("pause_boundary") == "1" and eid in ("vision_frame", "vision_3rd"):
            if self._token(md) > self._token(self.identity()):
                self.early[eid] = event
            elif self._token(md) == self._token(self.identity()) and self.phase == "pausing":
                self.images[eid] = event
                self._queue_boundary()
            return
        if eid in ("scene_ready", "rest_poses", "render_ready", "ui_tick", "rgb_timeout"):
            self.pending.append(event)
            return
        if self.frozen:
            return
        if eid == "tick":
            now = time.monotonic()
            if self._drain_ticks or self._wait_feedback or now < self._next_tick:
                return
            # Timer backlog can never produce a burst of policy/render work.
            self._next_tick = now + 0.015
        elif (int(md.get("generation", -1)) != self.generation
              or int(md.get("run_epoch", -1)) != self.run_epoch):
            return
        if eid == "state" and self._wait_feedback:
            if self.snapshot and int(md.get("sim_step", -1)) > self.snapshot["sim_step"]:
                self._wait_feedback = False
        if eid == "state":
            self._state_step = int(md.get("sim_step", 0))
        self.pending.append(event)

    def try_recv(self):
        if not self.enabled:
            return self.raw.try_recv()
        self._finish()
        if self.frozen and time.monotonic() >= self._next_idle:
            self._next_idle = time.monotonic() + 1 / 30
            self.idle()
        # Drain queued timer events on release, preserving only latest data per
        # channel. This bounds storage even after a long GPU operation.
        if self._drain_ticks:
            latest = {}
            for _ in range(4096):
                event = self.raw.try_recv()
                if event is None:
                    self._drain_ticks = False
                    break
                if event.get("id") != "tick":
                    latest[event.get("id", event["type"])] = event
            for event in latest.values():
                self._ingest(event)
        for _ in range(256):
            if self.pending:
                event = self.pending.popleft()
                self._after = event.pop("_pause_after", None)
                if event.pop("_pause_render", False):
                    self._rendering_boundary = True
                return event
            event = self.raw.try_recv()
            if event is None:
                break
            self._ingest(event)
        if self.role == "isaac_viewer" and time.monotonic() >= self._next_ui:
            self._next_ui = time.monotonic() + 1 / 30
            return {"type": "INPUT", "id": "ui_tick", "value": pa.array([]), "metadata": {}}
        return None

    def __iter__(self):
        if not self.enabled:
            yield from self.raw
            return
        while not self.stopped:
            event = self.try_recv()
            if event is None:
                time.sleep(0.002)
            else:
                yield event

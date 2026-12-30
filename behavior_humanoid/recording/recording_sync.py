"""Live snapshot transport and bounded image/state joining.

The wire bundle is deliberately separate from episode_io's on-disk schema.
Only a matching snapshot_id can make a row's existing has_rgb flag true.
"""
from __future__ import annotations

from collections import OrderedDict, deque
import time

import numpy as np
import orjson
import pyarrow as pa


def snapshot_metadata(snapshot, *, boundary=False):
    md = {k: str(int(snapshot[k])) for k in ("generation", "run_epoch", "sim_step")}
    suffix = int(snapshot.get("pause_id", 0)) if boundary else 0
    md["snapshot_id"] = ":".join((*md.values(), str(suffix)))
    md["record_snapshot"] = "1"
    return md


def snapshot_key(metadata):
    value = (metadata or {}).get("snapshot_id")
    if value is None:
        return None
    key = tuple(int(part) for part in value.split(":"))
    if len(key) != 4 or any(part < 0 for part in key):
        raise ValueError(f"Invalid snapshot_id: {value!r}")
    return key


class SnapshotBuilder:
    """Materialize part deltas into every part's latest pose.

    Snapshots carry every root pose but only the parts that moved. A consumer that sees
    every snapshot of a generation (the recorder) merges them here so each row stores
    the full part set, as the recorder did before snapshots existed.
    """

    def __init__(self):
        self.generation = None
        self.objects = {}

    def merge_objects(self, generation, obj_states):
        if generation != self.generation:
            self.objects = {}
            self.generation = generation
        full = {}
        for name, value in obj_states.items():
            value = dict(value)
            parts = {**self.objects.get(name, {}).get("parts", {}),
                     **(value.get("parts") or {})}
            if parts:
                value["parts"] = parts
            full[name] = value
        self.objects = full
        return full

    def build(self, *, generation, run_epoch, sim_step, state, obj_states, robot_links, info):
        full = self.merge_objects(generation, obj_states)
        return dict(generation=generation, run_epoch=run_epoch, sim_step=sim_step,
                    state=state, obj_states=full, robot_links=robot_links, info=info)


def expand_snapshots(events, *, renderer=False):
    """Deliver each bundle contiguously through the existing node handlers.

    No timer, control, or image can interleave its fields. Legacy dataflows pass
    through unchanged. A post-reset bundle arriving before reset is dropped,
    rather than recorded under the previous episode or partially applied.
    """
    generation = 0
    last_key = None
    for event in events:
        if event.get("id") == "reset_event":
            generation = int((event.get("metadata") or {}).get("next_generation", generation + 1))
            last_key = None
        if event.get("id") != "record_snapshot":
            yield event
            continue
        snap = orjson.loads(event["value"][0].as_py())
        md = snapshot_metadata(snap)
        key = snapshot_key(md)
        if key[0] != generation or (last_key is not None and key <= last_key):
            continue
        last_key = key
        for channel in ("obj_states", "info", "state", "robot_links"):
            if channel == "robot_links" and not renderer:
                continue
            if channel == "state":
                yield dict(type="INPUT", id=channel, metadata=md,
                           value=pa.array(snap[channel], type=pa.float32()))
            elif renderer:
                # The renderers read these through event_json, so hand over the parsed
                # object rather than re-encoding it for them to decode again.
                yield dict(type="INPUT", id=channel, value=None, metadata=md,
                           parsed=snap[channel])
            else:
                yield dict(type="INPUT", id=channel, metadata=md,
                           value=pa.array([orjson.dumps(snap[channel])], type=pa.string()))


def event_json(event):
    """A JSON channel's payload: already parsed by expand_snapshots, or still a string
    (pause boundaries and legacy dataflows)."""
    if "parsed" in event:
        return event["parsed"]
    return orjson.loads(event["value"][0].as_py())


class ImageStateJoin:
    """Bounded pending rows, finalized in order with exact images or placeholders.

    Deadlines are checked on input or a recorder timer. Already finalized rows
    are immutable; their late images cannot become a newer row's image.
    """

    def __init__(self, *, wait_s=0.25, capacity=32, clock=time.monotonic):
        if not np.isfinite(wait_s) or wait_s < 0 or capacity < 1:
            raise ValueError("Image wait must be finite/nonnegative and buffer capacity positive")
        self.wait_s, self.capacity, self.clock = wait_s, capacity, clock
        self.reset()

    def reset(self):
        self.pending = deque()
        self.images = OrderedDict()
        self.thirds = OrderedDict()
        self.last_key = None
        self.last_submitted = None
        self.last_rgb = self.last_third = self.last_flow = None
        self.generation = None
        self.matched = self.missing = self.late = 0

    def image(self, metadata, rgb, flow=None, *, third=False):
        key = snapshot_key(metadata)
        if key is None:
            return  # Never assign a legacy/unidentified image to a snapshot.
        if ((self.generation is not None and key[0] != self.generation)
                or (self.last_key is not None and key <= self.last_key)):
            self.late += 1
            return
        cache = self.thirds if third else self.images
        if key not in cache:
            cache[key] = (rgb, flow)
        while len(cache) > self.capacity:
            cache.popitem(last=False)

    def append(self, metadata, row, fallback_rgb):
        key = snapshot_key(metadata)
        if key is None:
            raise ValueError("Synchronized row has no snapshot_id")
        if self.last_submitted is not None and key <= self.last_submitted:
            raise ValueError("Snapshot rows must be strictly ordered")
        self.last_submitted = key
        self.generation = key[0]
        if self.last_rgb is None:
            # Preserve the existing first-image startup gate, then use black
            # pixels until the first exact match (never borrow future pixels).
            self.last_rgb = np.zeros_like(fallback_rgb)
        self.pending.append((key, row, self.clock() + self.wait_s))

    def ready(self, *, force=False, wait_third=False):
        now = self.clock()
        while self.pending:
            key, row, deadline = self.pending[0]
            complete = key in self.images and (not wait_third or key in self.thirds)
            if not (complete or force or now >= deadline or len(self.pending) > self.capacity):
                break
            self.pending.popleft()
            match = self.images.pop(key, None)
            row["rgb_fresh"] = match is not None
            if match is not None:
                self.last_rgb, self.last_flow = match
                self.matched += 1
            else:
                self.missing += 1
            third = self.thirds.pop(key, None)
            if third is not None:
                self.last_third = third[0]
            row.pop("flow", None)
            if self.last_flow is not None:
                row["flow"] = self.last_flow
            self.last_key = key
            for cache in (self.images, self.thirds):
                for old in list(cache):
                    if old <= key:
                        del cache[old]
            yield row, self.last_rgb, self.last_third

"""Small, image-aligned Flow observations; no volume readback or simulation changes.

Ticks count observed advances of Flow's completed-work clock, not native solver
substeps. Both counters are renderer-session values: an episode may start mid-fire.
"""
from __future__ import annotations

import json
import math

import numpy as np


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if hasattr(value, "path"):  # Sdf.AssetPath
        return value.path
    if hasattr(value, "GetReal"):  # Gf quaternion
        return [float(value.GetReal()), *map(float, value.GetImaginary())]
    return [_json_value(v) for v in value]  # Gf vectors/matrices and Vt arrays


def capture_config(stage, objects, render_dt, decay_s):
    """Resolve schema defaults as well as authored values, once before live updates."""
    from pxr import Usd

    prims = {}
    for name, path in objects.items():
        root = stage.GetPrimAtPath(path)
        if not root or not root.IsValid():
            continue
        for prim in Usd.PrimRange(root):
            if not str(prim.GetTypeName()).startswith("Flow"):
                continue
            attrs = {}
            for attr in prim.GetAttributes():
                value = attr.Get()
                if value is not None:
                    attrs[attr.GetName()] = {
                        "type": str(attr.GetTypeName()), "value": _json_value(value),
                    }
            prims[str(prim.GetPath())] = {
                "object": name, "type": str(prim.GetTypeName()), "attributes": attrs,
                "relationships": {
                    rel.GetName(): [str(p) for p in rel.GetTargets()]
                    for rel in prim.GetRelationships()
                },
            }
    if not prims:
        return None
    return {
        "version": 1, "render_dt_s": float(render_dt), "decay_s": float(decay_s),
        "decay_clock": "wall_monotonic", "prims": prims,
        "time_source": "omni.flowusd.FlowSimTime.outputs:lastAbsoluteSimTime",
        "tick_semantics": "observed_completed_time_advances",
        "clock_origin": "renderer_session",
    }


def _usd_value(value_type, value):
    """JSON lists need their original Gf/Vt types when assigned back to USD."""
    from pxr import Sdf

    cls = value_type.type.pythonClass
    if value_type.isArray:
        values = [_usd_value(value_type.scalarType, v) for v in value]
        return cls(values) if cls else values
    if str(value_type) == "asset":
        return Sdf.AssetPath(value)
    if cls and isinstance(value, list):
        if str(value_type).startswith("quat"):
            imaginary = type(cls().GetImaginary())(*value[1:])
            return cls(value[0], imaginary)
        if str(value_type).startswith("matrix"):
            return cls(*[v for row in value for v in row])
        return cls(*value)
    return value


def restore_config(stage, config):
    """Restore captured, typed USD Flow attributes on the matching scene."""
    from pxr import Sdf

    if config.get("version") != 1:
        raise ValueError(f"Unsupported Flow config version: {config.get('version')}")
    for path, spec in config.get("prims", {}).items():
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or str(prim.GetTypeName()) != spec["type"]:
            raise ValueError(f"Recorded Flow prim does not match scene: {path}")
        for name, attr_spec in spec.get("attributes", {}).items():
            attr = prim.GetAttribute(name)
            if not attr or not attr.IsValid():
                value_type = Sdf.ValueTypeNames.Find(attr_spec["type"])
                if not value_type:
                    raise ValueError(f"Unknown recorded USD type: {attr_spec['type']}")
                attr = prim.CreateAttribute(name, value_type)
            if str(attr.GetTypeName()) != attr_spec["type"]:
                raise ValueError(f"Recorded Flow attribute type mismatch: {path}.{name}")
            attr.Set(_usd_value(attr.GetTypeName(), attr_spec["value"]))
        for name, targets in spec.get("relationships", {}).items():
            prim.CreateRelationship(name).SetTargets([Sdf.Path(p) for p in targets])


def make_time_reader():
    """Read the installed Flow node without pumping Kit or advancing simulation."""
    import omni.graph.core as og

    path = "/World/BHFlowRecordingClock"
    graph, _, _, _ = og.Controller.edit(
        {"graph_path": path, "evaluator_name": "push",
         "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND},
        {og.Controller.Keys.CREATE_NODES: [("clock", "omni.flowusd.FlowSimTime")]},
    )
    output = og.Controller.attribute(path + "/clock.outputs:lastAbsoluteSimTime")

    def read():
        og.Controller.evaluate_sync(graph)
        return float(og.Controller.get(output))

    return read


class FlowCapture:
    def __init__(self, config, read_time):
        self.config_json = json.dumps(config, separators=(",", ":"), allow_nan=False)
        self.read_time = read_time
        self.tick = -1
        self.last_time = None

    def metadata(self, burners):
        """Sample immediately after the image, freezing the actual rendered controls."""
        now = self.read_time()
        if not math.isfinite(now) or now < 0:
            raise ValueError(f"Invalid Flow completed time: {now}")
        if self.last_time is not None and now < self.last_time:
            raise ValueError("Flow clock moved backwards within the renderer session")
        if self.last_time is None or now > self.last_time:
            self.tick += 1
        self.last_time = now
        return {
            "flow_tick": str(self.tick), "flow_time": repr(now),
            "flow_config": self.config_json,
            "flow_burners": json.dumps(burners, separators=(",", ":")),
        }


def from_metadata(metadata):
    """A recorder caches this WITH the image; absent on legacy/MuJoCo images."""
    keys = ("flow_tick", "flow_time", "flow_config", "flow_burners")
    if not any(key in metadata for key in keys):
        return None
    if not all(key in metadata for key in keys):
        raise ValueError("Incomplete Flow image metadata")
    tick, time = int(metadata["flow_tick"]), float(metadata["flow_time"])
    if tick < 0 or not math.isfinite(time) or time < 0:
        raise ValueError("Invalid Flow image timing")
    return {"tick": tick, "time": time, "config_json": metadata["flow_config"],
            "burners": json.loads(metadata["flow_burners"])}


FLOW_ARRAYS = ("flow_tick", "flow_time", "flow_present", "flow_burners_json",
               "flow_config_json", "flow_initial_json")


def _validate_rows(rows):
    observed = [row for row in rows if row is not None]
    if not observed:
        return None
    first = observed[0]
    config = first["config_json"]
    last_tick, last_time = -1, -1.0
    for row in observed:
        tick, time = row["tick"], row["time"]
        if row["config_json"] != config:
            raise ValueError("Flow configuration changed within an episode")
        if (tick < 0 or not math.isfinite(time) or time < 0
                or tick < last_tick or time < last_time
                or (tick == last_tick and time != last_time)):
            raise ValueError("Invalid or nonmonotonic Flow recording timing")
        last_tick, last_time = tick, time
    return first


def encode_flow(rows):
    """Keep large static settings once, timing/actual emitter inputs once per row."""
    first = _validate_rows(rows)
    if first is None:
        return {}
    return {
        "flow_tick": np.array([r["tick"] if r is not None else -1 for r in rows], dtype=np.int64),
        "flow_time": np.array([r["time"] if r is not None else np.nan for r in rows], dtype=np.float64),
        "flow_present": np.array([r is not None for r in rows], dtype=bool),
        "flow_burners_json": np.array([json.dumps(r["burners"] if r is not None else {}) for r in rows]),
        "flow_config_json": np.array(first["config_json"]),
        # Recording does not clear the live grid. Never pretend that a recording
        # starting mid-fire begins with an empty volume or has its missing history.
        "flow_initial_json": np.array(json.dumps({
            "mode": "live_continuation", "first_tick": first["tick"],
            "first_time_s": first["time"], "burners": first["burners"],
            "volume_recorded": False, "pre_recording_history_recorded": False,
        })),
    }


def decode_flow(arrays, n_frames):
    if not any(key in arrays for key in FLOW_ARRAYS):
        return [None] * n_frames
    if not all(key in arrays for key in FLOW_ARRAYS):
        raise ValueError("Incomplete Flow recording arrays")
    tick, time = arrays["flow_tick"], arrays["flow_time"]
    present, burners = arrays["flow_present"], arrays["flow_burners_json"]
    if any(a.shape != (n_frames,) for a in (tick, time, present, burners)):
        raise ValueError("Flow frame count does not match data.npz")
    if tick.dtype != np.int64 or time.dtype != np.float64 or present.dtype != np.bool_:
        raise ValueError("Invalid Flow recording dtypes")
    config = str(arrays["flow_config_json"].item())
    json.loads(config)
    json.loads(str(arrays["flow_initial_json"].item()))
    rows = [{"tick": int(tick[i]), "time": float(time[i]), "config_json": config,
             "burners": json.loads(str(burners[i]))} if present[i] else None
            for i in range(n_frames)]
    # Validate monotonicity without silently repairing a broken pair of files.
    _validate_rows(rows)
    return rows

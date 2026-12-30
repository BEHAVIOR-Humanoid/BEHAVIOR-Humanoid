"""Compact per-episode recording I/O.

Replaces the old per-episode ``data.json`` (~20 MB) with a single compressed
``data.npz`` (~1-2 MB). The recorder still accumulates per-frame dicts and writes
once at episode close; this module converts that list-of-dicts into a columnar
layout and ``np.savez_compressed``s it.

Layout (N = frame count):

  float64 (set back into MuJoCo on replay -- kept full precision):
    state_root_qpos [N,7]  state_root_qvel [N,6]
    state_body [N,29]      state_body_vel [N,29]
    state_hand_left [N,7]  state_hand_left_vel [N,7]
    state_hand_right [N,7] state_hand_right_vel [N,7]
    state_neck [N,2]       state_neck_vel [N,2]
    object_states [N, n_obj, 13]   (pos[0:3] quat[3:7] linvel[7:10] angvel[10:13])
    object_present [N, n_obj] bool (which objects were actually recorded per frame)

  float32 (control / training targets; every reader already casts to float32):
    sim_xrt_raw_body_poses [N,168]   (only when the XRT stream was recorded)
    policy_encoder_tokens [N,64]     (the SONIC latent)
    sim_action_hand_left [N,7]  sim_action_hand_right [N,7]  sim_action_neck [N,2]

  scalar columns:
    idx [N] i4; t_state/t_sim_action/t_img [N] i8 (ms)
    info_success [N] bool; info_goal_success_raw [N] bool
    info_stage [N] i4; info_progress [N] f4
    teleop_state [N] U8; has_rgb [N] bool  (see "Images" -- FRESHNESS, not presence)

  meta_json: 0-d unicode array, json of
    {info, text, object_names, format, n_frames, image}

Images
------
The camera stream sits beside ``data.npz`` in one of two layouts, decided by
``image_source`` from the filesystem alone -- never from ``format`` or ``meta_json``,
so episodes predating the ``image`` key still resolve:

  1. ``rgb.mp4`` -> mp4 layout. Video frame ``k`` IS row ``k``, for every row; no row
     lacks an image. ``has_rgb[k]`` means that image was FRESH, not that it exists --
     False means the previous frame was repeated to hold the 1:1 mapping.
  2. ``rgb/`` -> legacy jpg layout. Row ``k``'s image is ``rgb/{idx[k]:06d}.jpg``, and
     exists only where ``has_rgb[k]`` is True.
  3. neither -> no images.

Decode either with ``behavior_humanoid.recording.episode_video.EpisodeImages`` -- a separate
module so this one stays numpy+json-only for the realtime recorder that imports it.

The ``load_episode`` loader exposes whole-column access (fast path for replay) and
a lazy ``frames`` sequence of dict-compatible ``FrameView`` objects, so existing
``frame["state_body"]`` / ``frame.get(...)`` / ``frame["state_objects"]`` call sites
keep working unchanged.
"""
from __future__ import annotations

import gzip
import json
import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from behavior_humanoid.g1 import STATE_SPAN
from behavior_humanoid.recording.flow_recording import encode_flow, decode_flow

DATA_FILENAME = "data.npz"
#: Optional by construction: an episode without it replays exactly as episodes did before it
#: existed, which is what every already-recorded episode does.
REPLAY_FILENAME = "replay.npz"
REPLAY_STREAM_FILENAME = "replay.jsonl.gz"
# One H.264 mp4 per episode; frame k is row k.
RGB_VIDEO_FILENAME = "rgb.mp4"
LEGACY_RGB_DIRNAME = "rgb"
# v2: rgb/*.jpg -> rgb.mp4, and `has_rgb` went from presence to freshness. The dtype
# did not change, so this string is the only signal an out-of-tree reader gets.
# Nothing in-tree branches on it; layout detection is `image_source` alone.
FORMAT_VERSION = "npz-v2"

#: Recorder generation, stamped into `meta_json["info"]["version"]` by the recorder.
#: "dora-1.0" covers two pipelines that only `sim_step` tells apart: the legacy recorder
#: (objects up to one 20-step snapshot older than the robot) and the 20-step snapshot
#: recorder (2026-10-11). "dora-1.1" (2026-10-14) takes one aligned snapshot per shared
#: 50 Hz Dora tick: robot and objects share a step, but `sim_step` gaps vary (~20 at full
#: speed, fewer when physics runs slow) and are not multiples of 20.
RECORDER_VERSION = "dora-1.1"


def recorded_problem(info) -> int:
    """Which ``problem<N>.bhddl`` the episode ran; episodes recorded before the field existed ran 0."""
    return int((info or {}).get("bhddl_problem", 0) or 0)


#: On-disk field -> span in the flat state the physics node emits. The NAMES are the
#: recorded schema and are frozen; the spans are derived from the robot's own dof counts,
#: so a different robot moves them without anyone editing a table. Two fields fuse a pair
#: the wire keeps apart: MuJoCo's qpos holds root position and rotation contiguously, and
#: the recording follows it.
STATE_SLICES = {
    "state_root_qpos":      (STATE_SPAN["root_pos"][0], STATE_SPAN["root_rot"][1]),
    "state_root_qvel":      (STATE_SPAN["root_vel"][0], STATE_SPAN["root_ang_vel"][1]),
    "state_body":           STATE_SPAN["body_pos"],
    "state_body_vel":       STATE_SPAN["body_vel"],
    "state_hand_left":      STATE_SPAN["hand_left_pos"],
    "state_hand_left_vel":  STATE_SPAN["hand_left_vel"],
    "state_hand_right":     STATE_SPAN["hand_right_pos"],
    "state_hand_right_vel": STATE_SPAN["hand_right_vel"],
    "state_neck":           STATE_SPAN["neck_pos"],
    "state_neck_vel":       STATE_SPAN["neck_vel"],
}

# Per-frame state vectors and dims, float64.
_STATE_FIELDS = {k: b - a for k, (a, b) in STATE_SLICES.items()}

# Control / action fields stored float32, with dims (zero-filled when a frame lacks them).
_CONTROL_FIELDS = {
    "sim_action_hand_left": 7,
    "sim_action_hand_right": 7,
    "sim_action_neck": 2,
    "policy_encoder_tokens": 64,
}

_OPTIONAL_CONTROL_FIELDS = {
    "sim_xrt_raw_body_poses": 168,
}

# object_states slot layout: position(3) + quaternion(4) + linear_velocity(3) + angular_velocity(3)
_OBJ_SLOTS = 13
_OBJ_PART = (
    ("position", 0, 3),
    ("quaternion", 3, 7),
    ("linear_velocity", 7, 10),
    ("angular_velocity", 10, 13),
)


@dataclass(frozen=True)
class ImageSource:
    """Which image layout an episode directory uses. See the module "Images" section."""

    kind: str            # "mp4" | "jpg" | "none"
    dir: Path            # the episode directory
    path: Path | None    # <dir>/rgb.mp4, or <dir>/rgb, or None


def image_source(ep_dir) -> ImageSource:
    """The layout rule, in one place. Filesystem only -- never reads meta_json.

    mp4 wins when both are present, so an episode can be migrated by adding rgb.mp4
    without deleting rgb/ in the same step.
    """
    ep_dir = Path(ep_dir)
    mp4 = ep_dir / RGB_VIDEO_FILENAME
    if mp4.is_file():
        return ImageSource("mp4", ep_dir, mp4)
    jpg = ep_dir / LEGACY_RGB_DIRNAME
    if jpg.is_dir():
        return ImageSource("jpg", ep_dir, jpg)
    return ImageSource("none", ep_dir, None)


def write_episode(
    ep_dir,
    info: dict,
    text: str,
    frames: list[dict],
    *,
    image_meta: dict | None = None,
    skip_sidecar: bool = False,
) -> Path:
    """Serialise ``frames`` (list of per-frame dicts) to ``ep_dir/data.npz``.

    ``image_meta`` lands verbatim under ``meta_json["image"]`` as rgb.mp4 provenance
    (resolution, fps, encoder settings). It is not how readers find the images -- that
    is ``image_source`` -- so omitting it costs traceability, not correctness.

    Returns the path written. Mirrors the old json.dump in data_recorder.close.
    """
    ep_dir = Path(ep_dir)
    out_path = ep_dir / DATA_FILENAME
    _savez_atomic(out_path, **episode_columns(info, text, frames, image_meta=image_meta))
    if not skip_sidecar:
        # skip_sidecar: the recorder streamed the rows during the episode (see
        # ReplaySidecarStream); building replay.npz here would redo that minute of
        # compression for a file nothing needs.
        _write_replay_sidecar(ep_dir, frames)
    return out_path


def episode_columns(
    info: dict,
    text: str,
    frames: list[dict],
    *,
    image_meta: dict | None = None,
) -> dict[str, np.ndarray]:
    """The ``data.npz`` columns of ``frames``, exactly as :func:`write_episode` stores them,
    for a writer that keeps them in a file of its own (policy rollouts)."""
    n = len(frames)
    cols: dict[str, np.ndarray] = {}

    for name, dim in _STATE_FIELDS.items():
        arr = np.zeros((n, dim), dtype=np.float64)
        for i, fr in enumerate(frames):
            v = fr.get(name)
            if v is not None:
                arr[i] = v
        cols[name] = arr

    for name, dim in _CONTROL_FIELDS.items():
        if name == "policy_encoder_tokens" and info.get("encoder_mode") == "joint":
            continue
        arr = np.zeros((n, dim), dtype=np.float32)
        for i, fr in enumerate(frames):
            v = fr.get(name)
            if v is not None:
                arr[i] = v
        cols[name] = arr

    # Optional control streams: only emit a column if at least one frame carries it.
    for name, dim in _OPTIONAL_CONTROL_FIELDS.items():
        if not any(name in fr for fr in frames):
            continue
        arr = np.zeros((n, dim), dtype=np.float32)
        for i, fr in enumerate(frames):
            v = fr.get(name)
            if v is not None:
                arr[i] = v
        cols[name] = arr

    # Object states: fixed name set = sorted union across frames, with a per-frame
    # presence mask so absent objects are not resurrected on load.
    names: set[str] = set()
    for fr in frames:
        names.update((fr.get("state_objects") or {}).keys())
    object_names = sorted(names)
    name_to_j = {nm: j for j, nm in enumerate(object_names)}
    n_obj = len(object_names)
    obj = np.zeros((n, n_obj, _OBJ_SLOTS), dtype=np.float64)
    present = np.zeros((n, n_obj), dtype=bool)
    for i, fr in enumerate(frames):
        for nm, st in (fr.get("state_objects") or {}).items():
            if st is None or "position" not in st:
                continue
            j = name_to_j[nm]
            present[i, j] = True
            for key, a, b in _OBJ_PART:
                val = st.get(key)
                if val is not None:
                    obj[i, j, a:b] = val
    cols["object_states"] = obj
    cols["object_present"] = present

    cols["idx"] = np.array([int(fr.get("idx", i)) for i, fr in enumerate(frames)], dtype=np.int32)
    cols["t_state"] = np.array([int(fr.get("t_state", 0)) for fr in frames], dtype=np.int64)
    cols["t_sim_action"] = np.array([int(fr.get("t_sim_action", 0)) for fr in frames], dtype=np.int64)
    cols["t_img"] = np.array([int(fr.get("t_img", 0)) for fr in frames], dtype=np.int64)
    # Optional simulation/pause provenance. Also emitted by synchronized live
    # snapshots without pause enabled; no new arrays are needed for alignment.
    for key, dtype in (("run_epoch", np.int64), ("sim_step", np.int64), ("pause_boundary", bool)):
        if any(key in fr for fr in frames):
            cols[key] = np.array([fr.get(key, 0) for fr in frames], dtype=dtype)

    def _info(fr):
        return fr.get("info") or {}

    cols["info_success"] = np.array([bool(_info(fr).get("success", False)) for fr in frames], dtype=bool)
    cols["info_goal_success_raw"] = np.array(
        [bool(_info(fr).get("goal_success_raw", False)) for fr in frames], dtype=bool
    )
    cols["info_stage"] = np.array([int(_info(fr).get("stage", 0)) for fr in frames], dtype=np.int32)
    cols["info_progress"] = np.array([float(_info(fr).get("progress", 0.0)) for fr in frames], dtype=np.float32)
    cols["teleop_state"] = np.array([str(fr.get("teleop_state", "")) for fr in frames], dtype="U8")
    # Snapshot recordings use rgb_fresh for an exact image/state match.
    # Legacy recordings use freshness.
    # Keep the same has_rgb array and pre-mp4 fallback for existing readers.
    cols["has_rgb"] = np.array(
        [bool(fr["rgb_fresh"]) if "rgb_fresh" in fr else ("rgb" in fr) for fr in frames],
        dtype=bool,
    )

    n_steps = next((int(v) for v in
                    (( fr.get("info") or {}).get("n_steps") for fr in reversed(frames))
                    if v is not None), None)
    meta = {
        "info": info,
        "text": text,
        "object_names": object_names,
        "format": FORMAT_VERSION,
        "n_frames": n,
        "n_steps": n_steps,
        "image": image_meta,
    }
    cols["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    return cols


def _savez_atomic(out_path: Path, **cols) -> None:
    """savez_compressed via a temp file + rename, so a killed writer never leaves a
    truncated .npz under the real name (compressing a long episode takes tens of
    seconds — a Ctrl-C during the flush used to corrupt the episode)."""
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")  # keep .npz: savez appends it otherwise
    np.savez_compressed(tmp, **cols)
    tmp.replace(out_path)


class ReplaySidecarStream:
    """Stream the replay sidecar to disk DURING the episode, one gzip-JSONL row per
    frame: ``{"o": state_objects, "l": lights, "b": burners, "a": appearance}``.
    Optional ``f`` carries image-aligned Flow timing/controls; ``fc`` carries its
    configuration on the first observation (and only again if it changes).

    The end-of-episode ``_write_replay_sidecar`` compresses the whole episode in one
    go — a minute-plus on a long office episode, run synchronously in the recorder's
    event loop. That made the recorder deaf to the next episode's frames and turned
    an impatient second Ctrl-C into a truncated sidecar. Streaming moves the work
    into the episode itself: the main loop only json.dumps one row (~1 ms) and hands
    it to a background thread (same pattern as the live mp4 encoder); close() is a
    rename.

    The stream writes to ``replay.tmp.jsonl.gz`` and renames on close, so a killed
    recorder leaves an obviously-unfinished tmp, never a plausible-looking sidecar.
    A discarded episode unlinks the tmp. Rows written == add_frame calls by
    construction; the reader still cross-checks against data.npz's n_frames.
    """

    def __init__(self, ep_dir) -> None:
        self._final = Path(ep_dir) / REPLAY_STREAM_FILENAME
        self._tmp = self._final.with_name("replay.tmp.jsonl.gz")
        # Level 4: ~2-3x faster than the npz default for ~15% more bytes — the
        # writer thread must outpace 50 Hz of ~0.5 MB rows with headroom.
        self._fh = gzip.open(self._tmp, "wb", compresslevel=4)
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._rows = 0
        self._written = 0
        self._closed = False
        self._flow_config_json = None
        self._exc: Exception | None = None
        self._thread = threading.Thread(
            target=self._run, name="replay-sidecar", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    return
                self._fh.write(item)
                self._written += 1
        except Exception as e:      # e.g. disk full; surfaced on close()
            self._exc = e

    def append(self, state_objects: dict | None, lights: dict | None,
               *, burners: dict | None = None, appearance: dict | None = None,
               flow: dict | None = None) -> None:
        """Queue one frame's row. dumps runs on the caller's thread on purpose:
        the dicts are shared with the recorder's caches, and serialising now
        freezes this frame's content instead of racing later mutation."""
        row = {"o": state_objects or {}, "l": lights or {}, "b": burners or {},
               "a": appearance or {}}
        if flow is not None:
            row["f"] = {k: v for k, v in flow.items() if k != "config_json"}
            if self._flow_config_json != flow["config_json"]:
                row["fc"] = flow["config_json"]
                self._flow_config_json = flow["config_json"]
        line = json.dumps(
            row,
            ensure_ascii=False, separators=(",", ":"),
        ).encode() + b"\n"
        self._q.put(line)
        self._rows += 1

    @property
    def drained(self) -> bool:
        """All queued rows written; the stream remains open across a pause."""
        if self._exc is not None:
            raise RuntimeError("replay sidecar writer failed") from self._exc
        return self._written == self._rows

    def close(self, discard: bool = False) -> int:
        """Finish the stream. Keep: rename tmp -> replay.jsonl.gz. Discard: unlink.
        Returns rows appended. Idempotent; raises if the writer thread failed and
        the caller wanted the file kept."""
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._thread.join()
            try:
                self._fh.close()
            except Exception as e:
                self._exc = self._exc or e
            if discard or self._exc is not None:
                self._tmp.unlink(missing_ok=True)
                if self._exc is not None and not discard:
                    raise RuntimeError(
                        f"replay sidecar stream failed mid-episode: {self._exc}"
                    ) from self._exc
            else:
                self._tmp.replace(self._final)
        return self._rows


#: Per-object vector fields, in the order they are packed into the float blocks. Frozen:
#: the schema stores field NAMES, but this order is what a stored `dynamic` row means.
_REPLAY_VECS = ("position", "quaternion", "linear_velocity", "angular_velocity")
#: Sidecar layout stamped into `meta_json["replay_format"]`. 1 = one JSON string per frame
#: (every episode recorded before this); 2 = schema + static + dynamic float32 blocks.
REPLAY_FORMAT_V2 = 2
#: An object counts as static when its whole float vector moves less than this across the
#: episode. Tight on purpose: float32 rounding alone is ~1e-7 here, so this only collapses
#: things that genuinely never move, never something drifting slowly.
_REPLAY_STATIC_TOL = 1e-6


def _vec_width(key: str) -> int:
    return 4 if key == "quaternion" else 3


def _as_floats(value, width: int) -> list[float]:
    """`value` as exactly `width` floats: missing/empty -> zeros, short -> zero-padded,
    long -> truncated. Accepts lists and numpy arrays (PoseWriter hands over live dicts,
    not JSON), so no `if value:` truthiness on an array."""
    if value is None:
        return [0.0] * width
    vals = np.asarray(value, dtype=np.float64).ravel()
    if vals.size == 0:
        return [0.0] * width
    out = [float(v) for v in vals[:width]]
    if len(out) < width:
        out.extend([0.0] * (width - len(out)))
    return out


def _joint_spec(entry) -> tuple[str, int]:
    """A layout joint is [name, dof_width]. Plain strings are the first v2 spelling, which
    only ever described 1-dof joints; keep reading them."""
    if isinstance(entry, str):
        return entry, 1
    return str(entry[0]), int(entry[1])


def _joint_width(value) -> int:
    """dofs behind one joint name. mjJNT_BALL is 4 wide and `get_obj_states` emits it as a
    list, so a joint is not always a scalar."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return max(1, int(np.asarray(value).size))
    return 1


def _replay_layout(entry: dict) -> dict:
    """The CONSTANT structure of one object entry: which fields it has, its joint names and
    dof widths, and its part names. v1 re-serialised all of this into every frame — on a
    real episode the key text alone was 31% of each frame, and the names never change."""
    joints = entry.get("joint_positions") or {}
    return {
        "vecs": [k for k in _REPLAY_VECS if entry.get(k) is not None],
        "joints": [[k, _joint_width(joints[k])] for k in sorted(joints)],
        "parts": {
            pk: [k for k in _REPLAY_VECS if (entry["parts"][pk] or {}).get(k) is not None]
            for pk in sorted(entry.get("parts") or {})
        },
    }


def _replay_flatten(entry: dict, layout: dict) -> list[float]:
    """Pack one object entry into floats, in `layout` order.

    ALWAYS `_replay_width(layout)` long. A component this frame lacks is padded with zeros
    rather than skipped — the decoder reads fixed offsets, so dropping the slot instead of
    filling it would shift every later value left and silently decode the wrong numbers.
    `present` is what records that the component was absent; the zeros are never read.
    """
    out: list[float] = []
    for k in layout["vecs"]:
        out.extend(_as_floats(entry.get(k), _vec_width(k)))
    joints = entry.get("joint_positions") or {}
    for spec in layout["joints"]:
        name, width = _joint_spec(spec)
        out.extend(_as_floats(joints.get(name), width))
    parts = entry.get("parts") or {}
    for pk, pvecs in layout["parts"].items():
        pv = parts.get(pk) or {}
        for k in pvecs:
            out.extend(_as_floats(pv.get(k), _vec_width(k)))
    return out


def _replay_width(layout: dict) -> int:
    """How many floats `_replay_flatten` produces for this layout."""
    n = sum(_vec_width(k) for k in layout["vecs"])
    n += sum(_joint_spec(j)[1] for j in layout["joints"])
    for pvecs in layout["parts"].values():
        n += sum(_vec_width(k) for k in pvecs)
    return n


def _replay_mask_width(layout: dict) -> int:
    """Presence flags for one object: the object itself, each vector field, each JOINT, and
    each part's each vector field.

    Per component, not per group. A single flag for the whole `joint_positions` dict (or for
    a whole part) cannot say "this frame had j1 but not j2", so the missing one decodes as a
    zero that was never recorded -- a joint angle of 0 written into MuJoCo, or the invalid
    quaternion [0,0,0,0] handed to write_part_pose. Parts especially need this: the recorder
    grows a cumulative parts table, so a part can first appear mid-episode.
    """
    return (1 + len(layout["vecs"]) + len(layout["joints"])
            + sum(len(pvecs) for pvecs in layout["parts"].values()))


def _replay_mask(entry: dict | None, layout: dict) -> list[bool]:
    if entry is None:
        return [False] * _replay_mask_width(layout)
    # Same "has a usable value" rule _replay_flatten uses, so a field the mask calls
    # present always has real numbers behind it rather than a zero-filled slot.
    flags = [True]
    flags += [entry.get(k) is not None for k in layout["vecs"]]
    joints = entry.get("joint_positions") or {}
    flags += [joints.get(_joint_spec(j)[0]) is not None for j in layout["joints"]]
    parts = entry.get("parts") or {}
    for pk, pvecs in layout["parts"].items():
        pv = parts.get(pk) or {}
        flags += [pv.get(k) is not None for k in pvecs]
    return flags


def _legacy_mask_width(layout: dict) -> int:
    """Mask width of the FIRST v2 spelling: one flag per GROUP (all joints together, a whole
    part) rather than per component. Sidecars written before the per-component mask landed
    are still on disk, so their width has to stay computable."""
    return (1 + len(layout["vecs"]) + (1 if layout["joints"] else 0)
            + len(layout["parts"]))


def _expand_legacy_mask(mask, layout: dict) -> np.ndarray:
    """Group flags -> per-component flags, by replicating each group's flag across its
    members. Exactly what the old decoder did, so those files decode unchanged."""
    out = [bool(mask[0])]
    i = 1
    for _ in layout["vecs"]:
        out.append(bool(mask[i])); i += 1
    if layout["joints"]:
        out.extend([bool(mask[i])] * len(layout["joints"])); i += 1
    for pvecs in layout["parts"].values():
        out.extend([bool(mask[i])] * len(pvecs)); i += 1
    return np.asarray(out, dtype=bool)


def _replay_unflatten(values: np.ndarray, layout: dict, mask: np.ndarray) -> dict:
    """Rebuild one object entry — the exact inverse of `_replay_flatten`, emitting only the
    components `mask` says this frame had, so absent fields stay absent."""
    entry: dict = {}
    i = 0            # index into the float vector (union layout, fixed width)
    m = 1            # index into the mask (mask[0] is object presence, handled by caller)
    for k in layout["vecs"]:
        w = _vec_width(k)
        if mask[m]:
            entry[k] = [float(v) for v in values[i:i + w]]
        i += w
        m += 1
    joints: dict = {}
    for spec in layout["joints"]:
        name, w = _joint_spec(spec)
        if mask[m]:
            # 1-dof joints stay scalars, as the producer emits them; wider ones
            # (mjJNT_BALL) come back as the list they went in as.
            joints[name] = (float(values[i]) if w == 1
                            else [float(v) for v in values[i:i + w]])
        i += w
        m += 1
    if joints:
        entry["joint_positions"] = joints
    parts: dict = {}
    for pk, pvecs in layout["parts"].items():
        pose: dict = {}
        for k in pvecs:
            w = _vec_width(k)
            if mask[m]:
                pose[k] = [float(v) for v in values[i:i + w]]
            i += w
            m += 1
        if pose:                      # a part with no present field was not in this frame
            parts[pk] = pose
    if parts:
        entry["parts"] = parts
    return entry


def _encode_replay_objects(objs: list[dict]) -> dict:
    """`state_objects` per frame -> {schema_json, static, dynamic, present} blocks.

    v1 wrote the whole dict as JSON every frame, which is almost entirely repetition: on a
    real 1636-frame episode 113 of 115 objects never moved, and all 489 `parts` were written
    into every frame with 0-1 of them actually changing (the recorder rebuilds a cumulative
    parts table from the sim's move-only updates — see data_recorder's obj_states merge).
    So: names once, never-movers once, and a plain float32 row per frame for the rest.
    Measured 46.18 MB -> 0.074 MB with every field preserved.
    """
    names: list[str] = []
    seen = set()
    for fr in objs:                      # union, first-seen order: an object may appear late
        for nm in fr:
            if nm not in seen:
                seen.add(nm)
                names.append(nm)
    # Widest layout wins: a frame can omit a field, a part, or a whole object that another
    # carries. The union fixes the float width; `present` says what each frame actually had.
    layouts: dict[str, dict] = {}
    for fr in objs:
        for nm, st in fr.items():
            lay = _replay_layout(st or {})
            prev = layouts.get(nm)
            if prev is None:
                layouts[nm] = lay
                continue
            if lay == prev:
                continue
            # Unions, every axis. Anything narrower silently drops a field that a later
            # frame carries: "longer wins" loses {position} vs {quaternion}, and
            # "first non-empty wins" loses a joint that appears after frame 0.
            merged_parts: dict[str, list[str]] = {}
            for src in (prev["parts"], lay["parts"]):
                for pk, pvecs in src.items():
                    have = set(merged_parts.get(pk, ())) | set(pvecs)
                    merged_parts[pk] = [k for k in _REPLAY_VECS if k in have]
            merged_joints = {}
            for spec in list(prev["joints"]) + list(lay["joints"]):
                name, width = _joint_spec(spec)
                merged_joints[name] = max(merged_joints.get(name, 0), width)
            layouts[nm] = {
                "vecs": [k for k in _REPLAY_VECS if k in prev["vecs"] or k in lay["vecs"]],
                "joints": [[k, merged_joints[k]] for k in sorted(merged_joints)],
                "parts": {pk: merged_parts[pk] for pk in sorted(merged_parts)},
            }

    n = len(objs)
    cols = {nm: np.zeros((n, _replay_width(layouts[nm])), dtype=np.float64) for nm in names}
    masks = {nm: np.zeros((n, _replay_mask_width(layouts[nm])), dtype=bool) for nm in names}
    for i, fr in enumerate(objs):
        for nm in names:
            st = fr.get(nm)
            masks[nm][i] = _replay_mask(st, layouts[nm])
            if st:
                # Full-row assignment on purpose: a short vector raises here instead of
                # under-filling the row and shifting every later value on decode.
                cols[nm][i] = _replay_flatten(st, layouts[nm])

    moving, static = [], []
    for nm in names:
        c, m = cols[nm], masks[nm]
        # NaN-aware: `nan > tol` is False, so a diverged frame would otherwise read as
        # "never moved" and collapse the object's ENTIRE trajectory to frame 0.
        delta = np.abs(c - c[0]) if c.shape[1] else np.zeros((1, 1))
        varies = bool(c.shape[1] and (np.isnan(delta).any()
                                      or delta.max() > _REPLAY_STATIC_TOL))
        # A name whose STRUCTURE changes is per-frame data even if its values never move.
        (moving if (varies or not bool(m.all())) else static).append(nm)

    dynamic = (np.concatenate([cols[nm] for nm in moving], axis=1) if moving
               else np.zeros((n, 0)))
    static_vals = (np.concatenate([cols[nm][0] for nm in static]) if static
                   else np.zeros(0))
    present = (np.concatenate([masks[nm] for nm in names], axis=1) if names
               else np.zeros((n, 0), dtype=bool))
    schema = {
        # 2 = per-component presence flags. Absent entirely in the first v2 sidecars, which
        # carried one flag per group; the decoder detects those by mask width as well.
        "mask": 2,
        "objects": names,
        "moving": moving,
        "static": static,
        "layout": {nm: layouts[nm] for nm in names},
        "n_frames": n,
    }
    return {
        "schema_json": np.array(json.dumps(schema, ensure_ascii=False)),
        "dynamic": dynamic.astype(np.float32),
        "static": static_vals.astype(np.float32),
        "present": present,
    }


def _decode_replay_objects(zs) -> list[dict]:
    """{schema_json, static, dynamic, present} -> the per-frame `state_objects` dicts."""
    schema = json.loads(str(zs["schema_json"]))
    layouts = schema["layout"]
    dynamic = np.asarray(zs["dynamic"], dtype=np.float64)
    static_vals = np.asarray(zs["static"], dtype=np.float64)
    present = np.asarray(zs["present"], dtype=bool)
    names, moving, static = schema["objects"], schema["moving"], schema["static"]
    n = int(schema["n_frames"])

    # Mask columns run in `names` order; float columns in `moving` / `static` order.
    # Sidecars from the first v2 writer carry group flags, not per-component ones: trust an
    # explicit "mask" stamp, and fall back to matching the stored width.
    legacy = schema.get("mask", 1) < 2
    if "mask" not in schema and names:
        legacy = present.shape[1] == sum(_legacy_mask_width(layouts[nm]) for nm in names)
    width_of = _legacy_mask_width if legacy else _replay_mask_width
    mask_at, off = {}, 0
    for nm in names:
        w = width_of(layouts[nm])
        mask_at[nm] = (off, off + w)
        off += w
    static_at, off = {}, 0
    for nm in static:
        w = _replay_width(layouts[nm])
        static_at[nm] = (off, off + w)
        off += w
    moving_at, off = {}, 0
    for nm in moving:
        w = _replay_width(layouts[nm])
        moving_at[nm] = (off, off + w)
        off += w

    frames: list[dict] = []
    for i in range(n):
        out: dict = {}
        for nm in names:
            ma, mb = mask_at[nm]
            mask = present[i, ma:mb]
            if not mask[0]:          # object absent from this frame
                continue
            if legacy:
                mask = _expand_legacy_mask(mask, layouts[nm])
            if nm in static_at:
                a, b = static_at[nm]
                vals = static_vals[a:b]
            else:
                a, b = moving_at[nm]
                vals = dynamic[i, a:b]
            out[nm] = _replay_unflatten(vals, layouts[nm], mask)
        frames.append(out)
    return frames


def _write_replay_sidecar(ep_dir: Path, frames: list[dict]) -> Path | None:
    """Write `replay.npz` — the per-frame render state `data.npz` cannot carry.

    `data.npz`'s object table keeps only entries that have a `position`, so a bolted-down
    body (a door, a fridge, a checkout counter) is dropped from it entirely — and with it go
    the child-joint angles that say whether the door is open, and the `parts` poses that say
    where each dust patch is. That is what this file is for.

    Layout (`meta_json["replay_format"] == 2`), all of it reconstructing the same
    `state_objects` dict v1 stored as JSON text:

      schema_json  object names, per-object field/joint/part names, static-vs-moving split
      static       float32, ONE value block for the objects that never move
      dynamic      float32 [n_frames, w], only the objects that actually change
      present      bool [n_frames, n_objects], which names exist in each frame
      burners_json `info["burners"]`, one boolean per hob ring, including OFF frames
      appearance_json `info["appearance"]`, per-object visual state, including patty
                   top/bottom sear values (0 raw .. 1 done), one JSON string per frame
      lights_json  `info["lights"]`, the lamp colours the world rules decided — small
                   enough (a few KB per episode) that it stays JSON
      flow_tick/time [n_frames] int64/float64, renderer-session Flow clock observations
      flow_present [n_frames] bool, distinguishes missing metadata from time zero
      flow_burners_json image-aligned emitter controls (physics info may be newer)
      flow_config_json / flow_initial_json static settings and starting-clock provenance

    Skipped when no frame carries anything `data.npz` lacks, so a task with no articulation
    and no visual state does not gain an empty file.
    """
    out = Path(ep_dir) / REPLAY_FILENAME
    cols = replay_columns(frames)
    if cols is None:
        # Delete rather than leave: `write_episode` into a directory that already holds one
        # would otherwise pair a fresh data.npz with the previous episode's render state,
        # and the merge on read has no way to notice.
        out.unlink(missing_ok=True)
        return None
    _savez_atomic(out, **cols)
    return out


def replay_columns(frames: list[dict]) -> dict[str, np.ndarray] | None:
    """The ``replay.npz`` columns of ``frames`` (see :func:`_write_replay_sidecar`), or None
    when no frame carries anything ``data.npz`` lacks."""
    objs = [fr.get("state_objects") or {} for fr in frames]
    lights = [(fr.get("info") or {}).get("lights") or {} for fr in frames]
    burners = [(fr.get("info") or {}).get("burners") or {} for fr in frames]
    appearance = [(fr.get("info") or {}).get("appearance") or {} for fr in frames]
    flow = encode_flow([fr.get("flow") for fr in frames])
    has_extra = any(
        any(st and (("joint_positions" in st) or ("parts" in st) or ("position" not in st))
            for st in fr.values())
        for fr in objs
    )
    if not has_extra and not any(lights) and not any(burners) and not any(appearance) and not flow:
        return None
    return dict(
        lights_json=np.array([json.dumps(l, ensure_ascii=False) for l in lights]),
        burners_json=np.array([json.dumps(b, ensure_ascii=False) for b in burners]),
        appearance_json=np.array([json.dumps(a, ensure_ascii=False) for a in appearance]),
        meta_json=np.array(json.dumps({
            "format": FORMAT_VERSION,
            "replay_format": REPLAY_FORMAT_V2,
            "n_frames": len(frames),
        })),
        **_encode_replay_objects(objs),
        **flow,
    )


def _resolve_dir(src) -> Path:
    """Accept an episode dir or a path to the data file; return the episode dir."""
    p = Path(src)
    return p if p.is_dir() else p.parent


def load_episode(src) -> "EpisodeData":
    """Load an episode from its dir or a data.npz path."""
    ep_dir = _resolve_dir(src)
    npz_path = ep_dir / DATA_FILENAME
    if not npz_path.exists():
        raise FileNotFoundError(f"no {DATA_FILENAME} under {ep_dir}")
    return EpisodeData(npz_path)


class EpisodeData:
    """Loaded episode. Whole-column access via ``column``; dict-like per-frame
    access via ``frames`` (lazy ``FrameView`` objects)."""

    def __init__(self, npz_path):
        self._npz_path = Path(npz_path)
        self._z = np.load(self._npz_path, allow_pickle=False)
        self._column_cache: dict = {}
        meta = json.loads(str(self._z["meta_json"].item()))
        self.info = meta.get("info", {})
        self.n_steps = meta.get("n_steps")
        self.text = meta.get("text", "")
        self.object_names = list(meta.get("object_names", []))
        self.n_frames = int(meta.get("n_frames", len(self._z["idx"])))
        # rgb.mp4 encoder provenance; absent on pre-mp4 episodes. Never used to locate
        # the images -- that is `image_source`.
        self.image_meta = meta.get("image") or {}
        self.dir = self._npz_path.parent
        self._frames = None
        self._image_source = None
        self._replay_objects: list[dict] = []
        self._replay_lights: list[dict] = []
        self._replay_burners: list[dict] = []
        self._replay_appearance: list[dict] = []
        self._replay_flow: list[dict | None] = []
        self.flow_config = None
        self.flow_initial = None
        side = self.dir / REPLAY_FILENAME
        stream = self.dir / REPLAY_STREAM_FILENAME
        if side.exists():
            with np.load(side, allow_pickle=False) as zs:
                self._replay_flow = decode_flow(zs, self.n_frames)
                if "flow_config_json" in zs:
                    self.flow_config = json.loads(str(zs["flow_config_json"].item()))
                    self.flow_initial = json.loads(str(zs["flow_initial_json"].item()))
                # Which layout this file uses is decided by the arrays it holds, not by the
                # version string: `schema_json` is v2's, `objects_json` is v1's. Episodes
                # recorded before the v2 writer keep loading through the v1 branch forever.
                if "schema_json" in zs.files:
                    self._replay_objects = _decode_replay_objects(zs)
                else:
                    self._replay_objects = [json.loads(str(x)) for x in zs["objects_json"]]
                self._replay_lights = [json.loads(str(x)) for x in zs["lights_json"]]
                if "burners_json" in zs:
                    self._replay_burners = [json.loads(str(x)) for x in zs["burners_json"]]
                if "appearance_json" in zs:
                    self._replay_appearance = [json.loads(str(x)) for x in zs["appearance_json"]]
                    if len(self._replay_appearance) != self.n_frames:
                        raise ValueError(f"{side.name}: appearance frame count does not match {DATA_FILENAME}")
        elif stream.exists():
            # Streamed sidecar (ReplaySidecarStream): gzip-JSONL, one row per frame.
            with gzip.open(stream, "rb") as fh:
                flow_config = None
                for line in fh:
                    row = json.loads(line)
                    flow_config = row.get("fc", flow_config)
                    flow_row = row.get("f")
                    if flow_row is not None:
                        if flow_config is None:
                            raise ValueError("Flow checkpoint is missing its configuration")
                        flow_row["config_json"] = flow_config
                    self._replay_flow.append(flow_row)
                    self._replay_objects.append(row.get("o") or {})
                    self._replay_lights.append(row.get("l") or {})
                    self._replay_burners.append(row.get("b") or {})
                    self._replay_appearance.append(row.get("a") or {})
            flow_arrays = encode_flow(self._replay_flow)
            if flow_arrays:
                self.flow_config = json.loads(str(flow_arrays["flow_config_json"].item()))
                self.flow_initial = json.loads(str(flow_arrays["flow_initial_json"].item()))
            side = stream   # so the length-mismatch error below names the right file
        if self._replay_burners and len(self._replay_burners) != self.n_frames:
            raise ValueError(f"{side.name}: burner frame count does not match {DATA_FILENAME}")
        if self._replay_objects and len(self._replay_objects) != self.n_frames:
            # The writer emits every sidecar array from one frame list, so they are the same
            # length by construction. A mismatch means the pair was broken up — a partial
            # copy, or a sidecar left over from another episode — and silently truncating
            # would replay one episode's doors into another's. Checked for replay.npz too:
            # FrameView's `i < len(...)` guards would otherwise drop the tail in silence.
            raise ValueError(
                f"{side.name} has {len(self._replay_objects)} frames but "
                f"{DATA_FILENAME} has {self.n_frames}; they are not from the same "
                f"episode. Copy episode DIRECTORIES, not individual files.")

    @property
    def image_source(self) -> ImageSource:
        """Cached: one stat per episode, not one per frame."""
        if self._image_source is None:
            self._image_source = image_source(self.dir)
        return self._image_source

    def has_column(self, name: str) -> bool:
        return name in self._z.files

    def column(self, name: str) -> np.ndarray:
        if name not in self._z.files:
            raise KeyError(name)
        # NpzFile.__getitem__ re-reads and re-decompresses the ENTIRE compressed
        # array on every access — per-frame column reads made replay O(N^2).
        # Cache decompressed columns; a full episode is a few tens of MB.
        cached = self._column_cache.get(name)
        if cached is None:
            cached = self._column_cache[name] = self._z[name]
        return cached

    @property
    def frames(self) -> "_FrameSequence":
        if self._frames is None:
            self._frames = _FrameSequence(self)
        return self._frames

    def __len__(self) -> int:
        return self.n_frames

    def close(self) -> None:
        """Release the underlying NPZ file descriptor."""
        self._z.close()

    def __enter__(self) -> "EpisodeData":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()


class _FrameSequence:
    """Lazy, index-/iterable sequence of FrameView."""

    def __init__(self, ep: EpisodeData):
        self._ep = ep

    def __len__(self) -> int:
        return self._ep.n_frames

    def __getitem__(self, i: int) -> "FrameView":
        if i < 0:
            i += self._ep.n_frames
        if not (0 <= i < self._ep.n_frames):
            raise IndexError(i)
        return FrameView(self._ep, i)

    def __iter__(self):
        for i in range(self._ep.n_frames):
            yield FrameView(self._ep, i)


_MISSING = object()

# Scalar columns that map 1:1 to a frame key.
_SCALAR_INT_KEYS = ("idx", "t_state", "t_sim_action", "t_img")
# Array columns reconstructed as python lists.
_LIST_KEYS = tuple(_STATE_FIELDS) + tuple(_CONTROL_FIELDS) + tuple(_OPTIONAL_CONTROL_FIELDS) + ("sim_robot_ref",)


class FrameView:
    """Dict-compatible view of a single frame, reconstructed on demand from the
    columnar arrays so legacy ``frame[...]`` / ``frame.get(...)`` code is unchanged."""

    def __init__(self, ep: EpisodeData, i: int):
        self._ep = ep
        self._i = i

    def get(self, key, default=None):
        val = self._lookup(key)
        return default if val is _MISSING else val

    def __getitem__(self, key):
        val = self._lookup(key)
        if val is _MISSING:
            raise KeyError(key)
        return val

    def __contains__(self, key) -> bool:
        return self._lookup(key) is not _MISSING

    def _lookup(self, key):
        ep, i = self._ep, self._i
        if key in ("flow", "flow_tick", "flow_time"):
            row = ep._replay_flow[i] if i < len(ep._replay_flow) else None
            if row is None:
                return _MISSING
            return row if key == "flow" else row[key.removeprefix("flow_")]
        if key in ("run_epoch", "sim_step", "pause_boundary"):
            if not ep.has_column(key):
                return _MISSING
            return bool(ep.column(key)[i]) if key == "pause_boundary" else int(ep.column(key)[i])
        if key in _SCALAR_INT_KEYS:
            return int(ep.column(key)[i])
        if key in _LIST_KEYS:
            if not ep.has_column(key):
                return _MISSING
            return ep.column(key)[i].tolist()
        if key == "state_objects":
            return self._state_objects()
        if key == "info":
            out = {
                "success": bool(ep.column("info_success")[i]),
                "stage": int(ep.column("info_stage")[i]),
                "progress": float(ep.column("info_progress")[i]),
                "goal_success_raw": bool(ep.column("info_goal_success_raw")[i]),
            }
            if i < len(ep._replay_lights) and ep._replay_lights[i]:
                out["lights"] = ep._replay_lights[i]
            if i < len(ep._replay_burners) and ep._replay_burners[i]:
                out["burners"] = ep._replay_burners[i]
            if i < len(ep._replay_appearance) and ep._replay_appearance[i]:
                out["appearance"] = ep._replay_appearance[i]
            return out
        if key == "teleop_state":
            return str(ep.column("teleop_state")[i])
        if key == "rgb":
            src = ep.image_source
            if src.kind == "mp4":
                # Every row has an image; its frame number is this row's index.
                return RGB_VIDEO_FILENAME
            if src.kind == "jpg" and bool(ep.column("has_rgb")[i]):
                return f"{LEGACY_RGB_DIRNAME}/{int(ep.column('idx')[i]):06d}.jpg"
            return _MISSING
        if key == "rgb_fresh":
            if not ep.has_column("has_rgb"):
                return _MISSING
            return bool(ep.column("has_rgb")[i])
        return _MISSING

    def _state_objects(self) -> dict:
        """The frame's objects, numeric table first and the sidecar layered on top.

        The two disagree only by omission: `data.npz` holds root pose and velocity for the
        entries that have a position, the sidecar holds everything including the ones that
        do not. Reading the table first keeps the float64 round-trip exact for the fields a
        policy trains on; the sidecar then supplies the joints, parts and bolted-down bodies
        the table cannot represent.
        """
        ep, i = self._ep, self._i
        if not ep.object_names:
            return {}
        obj = ep.column("object_states")[i]
        present = ep.column("object_present")[i]
        out = {}
        for j, nm in enumerate(ep.object_names):
            if not present[j]:
                continue
            s = obj[j]
            out[nm] = {
                "position": s[0:3].tolist(),
                "quaternion": s[3:7].tolist(),
                "linear_velocity": s[7:10].tolist(),
                "angular_velocity": s[10:13].tolist(),
            }
        if i < len(ep._replay_objects):
            for nm, st in ep._replay_objects[i].items():
                merged = dict(st)
                merged.update(out.get(nm) or {})     # table wins on the fields it has
                out[nm] = merged
        return out

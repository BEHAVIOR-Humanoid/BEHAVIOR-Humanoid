#!/usr/bin/env python
"""isaac_renderer: the Isaac Lab (RTX) render backend for the split 1 kHz pipeline.

Render the physics snapshot and publish vision_frame.

**Nothing here is simulated.** Objects and the robot are VISUAL USD prims — no colliders,
no rigid bodies, no articulation. Every frame writes the poses the physics node sent and
calls sim.render(), never sim.step(). MuJoCo is the single source of truth.

The scene arrives as xml TEXT on `scene_ready` and is parsed with ElementTree; nothing is
read from disk (the text carries absolute asset paths). Booting Kit takes 25-40 s, so the
handshake matters: wait for `scene_ready`, build, then send `render_ready`, which releases
physics. Without it the first frame anyone saw was an episode already in progress. There
is no fallback if it never arrives — see _await_scene_ready.

Every free-jointed body in the xml is spawned up front, so the first obj_states only flips
visibility instead of running a mesh->USD conversion.

Cameras come from the scene's own MJCF `<camera>` elements (parent body, local offset,
fovy) for the head-mounted stereo pair.

Textures: episode 0's map rides the scene text's `bh_texture_sets` marker; every later
episode's arrives as `texture_sets` metadata on the reset_event that opens it and is
re-applied in place — see apply_texture_sets.

Visuals are the vendor's USD exports and nothing else. An object missing from the manifest
is not drawn, and says so.

Env vars:
  SIM_RENDER_W/H            per-eye render size (default 640x360)
  BH_ISAAC_EYES             both (default) | left: left mounts only the left ZED eye, which
                            render_stereo repeats; for consumers that never read the right.
  BH_ISAAC_RENDER_MODE      RTX preset: performance | balanced | quality (default
                            quality, matching every launcher). Costs frame time — watch
                            the FreqMonitor's render= ms.
  BH_ISAAC_RT2              "0" falls back to the superseded RaytracedLighting pipeline.
                            Default is RTX Real-Time 2.0 (NVIDIA's recommended mode).
  SIM_SCENE_READY_TIMEOUT_S wait before giving up on scene_ready (default 120)
  SIM_EMIT_VISION_EGO/3RD   published for the isaac_viewer node, which owns the windows
  SIM_EMIT_VISION_DEBUG     Kit's own free-orbit GUI
"""
from __future__ import annotations

import json
import importlib
import math
import os
import signal
import re
import sys
import time


def _prepare_isaac_env() -> None:
    """Everything Kit needs from the process environment, before Isaac Lab is imported."""
    # Kit asks interactively otherwise, gets EOF on a dora-spawned stdin, and dies with
    # "Unable to bootstrap inner kit kernel" while every other node stays green.
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    # Drop MuJoCo's native-library environment: leaking the launch scripts' LD_LIBRARY_PATH
    # and EGL overrides into Kit loads the wrong GL stack and its window never gets a
    # swapchain.
    if os.environ.get("LD_LIBRARY_PATH"):
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            p for p in os.environ["LD_LIBRARY_PATH"].split(":")
            if not p.endswith("/lib") or "/envs/" not in p)
    for var in ("MUJOCO_GL", "EGL_VENDOR_DIR", "__EGL_VENDOR_LIBRARY_DIRS",
                "MUJOCO_EGL_DEVICE_ID"):
        os.environ.pop(var, None)

    # Keep Kit off the policy's GPU when there is a second one.
    if os.environ.get("BH_ISAAC_GPU"):
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["BH_ISAAC_GPU"]
        _n = None
    else:
        try:
            import subprocess
            _n = len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                                text=True).stdout.splitlines()
                      if l.startswith("GPU")])
        except Exception:
            _n = 0
        if _n > 1:
            # GPU 1, not the last one: the launch scripts pin every node to GPU 0, so 1 is
            # the first card that is free of the policy regardless of how many exist.
            os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        else:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)   # let Kit pick; don't inherit the pin
    print(f"[isaac_renderer] GPU: CUDA_VISIBLE_DEVICES="
          f"{os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
          f"{'' if _n is None else f' ({_n} visible)'}", flush=True)

    # --ego/--3rd are frames drawn by isaac_viewer, so we stay headless. --debug is a camera
    # you FLY, which only Kit's GUI offers: it needs a window AND a DISPLAY (dora passes
    # none, and without one Kit logs "createSwapchain failed" every frame).
    if os.environ.get("SIM_EMIT_VISION_DEBUG") == "1":
        os.environ.setdefault("BH_VIEWER", "1")
        os.environ.setdefault("DISPLAY", ":1")


_prepare_isaac_env()

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

import numpy as np
import pyarrow as pa
from dora import Node
from behavior_humanoid.runtime.pause_runtime import PauseNode
from behavior_humanoid.recording.recording_sync import event_json, expand_snapshots

from behavior_humanoid.runtime.control_protocol import GenerationChannelBuffer
from behavior_humanoid.runtime.monitor import FreqMonitor
from behavior_humanoid.recording.flow_recording import FlowCapture, capture_config, make_time_reader
from behavior_humanoid.scene_parser import (
    parse_scene_objects, scene_clip_range, scene_lighting, scene_robot_bodies,
    scene_texture_sets, scene_root, REPO as _REPO)
from behavior_humanoid.g1 import (LINK_ANCHOR, ROOT_LINK,
                                  WRIST_CAMERAS, g1_usd_for, scene_wrist_camera)


# Prebuilt-USD lookup: body_name -> .usd authored by the asset vendor.
#
# Vendors ship each asset twice — an MJCF with the colliders and BHDDL sites, a USD with the
# real PBR materials. Physics comes from the MJCF, visuals ALWAYS from the USD. Converting
# the MJCF meshes was the old fallback; it threw the materials away and rendered flat colour
# beside the vendor assets, so it is gone: no manifest entry, no object.
#
# Read the manifest as JSON so the renderer can load assets without importing
# BHDDL or MuJoCo. Relative paths start at the repository root.
_USD_MANIFEST_DEFAULT = os.path.join("bhddl", "bhddl", "assets", "usd_manifest.json")
_usd_manifest_cache = None
_INSTANCE_SUFFIX = re.compile(r"_\d+$")


def _body_name_of(instance_name: str) -> str:
    """"coke_can_2" -> "coke_can". Scene assembly appends the BHDDL instance number."""
    return _INSTANCE_SUFFIX.sub("", instance_name)


def _install_local_usd_fast_path() -> None:
    """Stop isaaclab charging 100 ms of sleep per spawned object for a Nucleus check.

    `_spawn_from_usd_file` stats every USD on the server before it references it, and the
    driver behind that stat (isaaclab.utils.assets.check_usd_path_with_timeout) costs a
    flat 100 ms whatever the answer is:

        task = asyncio.ensure_future(_is_usd_path_available(usd_path, timeout))
        while not task.done():
            loop.run_until_complete(asyncio.sleep(0.1))   # <- always runs at least once
        return task.result()

    `ensure_future` only SCHEDULES the coroutine; nothing runs it until the loop is pumped.
    So the first `task.done()` is always False and the loop always burns one full 0.1 s
    tick before the stat it is waiting for even gets to start. It is a fixed toll per
    spawn, not a timeout anyone is hitting.

    Every path this node spawns comes from usd_manifest.json and is a local file, where the
    stat can only come back OK. So answer it here for a local file that exists, and leave
    every other path — omniverse://, http(s)://, and a local path that is MISSING — on
    isaaclab's own function, which is what keeps the FileNotFoundError that a broken
    manifest entry must still raise.

    BH_ISAAC_USD_STAT=1 restores isaaclab's behaviour.
    """
    if os.environ.get("BH_ISAAC_USD_STAT") == "1":
        return
    # importlib, not `import a.b.c.d as m`: the package re-exports its submodule's names,
    # so resolving the last component as an attribute finds a function, not the module.
    ff = importlib.import_module("isaaclab.sim.spawners.from_files.from_files")
    original = ff.check_usd_path_with_timeout
    if getattr(original, "_bh_local_fast_path", False):
        return

    def check_usd_path_with_timeout(usd_path, *args, **kwargs):
        if "://" not in usd_path and os.path.isfile(usd_path):
            return True
        return original(usd_path, *args, **kwargs)

    check_usd_path_with_timeout._bh_local_fast_path = True
    ff.check_usd_path_with_timeout = check_usd_path_with_timeout


def _load_usd_manifest() -> dict:
    """body_name -> absolute .usd path. Empty dict when there is no manifest.

    An absent manifest means an empty room: there is no mesh->USD fallback any more, so a
    body with no entry is simply not drawn. Entries pointing at a missing file are dropped
    with a warning rather than failing the run, and _spawn_objects names what it skipped.
    """
    global _usd_manifest_cache
    if _usd_manifest_cache is not None:
        return _usd_manifest_cache

    path = os.environ.get("BH_ISAAC_USD_MANIFEST") or os.path.join(_REPO, _USD_MANIFEST_DEFAULT)
    manifest = {}
    if os.path.exists(path):
        try:
            with open(path) as source:
                raw = json.load(source)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[isaac_renderer] WARNING: unreadable USD manifest {path}: {e}", flush=True)
            raw = {}
        dropped = []
        for body, usd in raw.items():
            full = usd if os.path.isabs(usd) else os.path.join(_REPO, usd)
            (manifest.__setitem__(body, full) if os.path.exists(full)
             else dropped.append(body))
        print(f"[isaac_renderer] USD manifest {path}: {len(manifest)} prebuilt asset(s)"
              + (f", {len(dropped)} missing on disk: {dropped[:5]}" if dropped else ""),
              flush=True)
    else:
        print(f"[isaac_renderer] WARNING: no USD manifest at {path} — task objects and "
              f"furniture will NOT be drawn (they are still solid in physics)", flush=True)
    _usd_manifest_cache = manifest
    return manifest

# RTX presets, from IsaacLab's apps/rendering_modes/*.kit. "quality" turns on indirect
# diffuse, reflections, translucency and ambient occlusion and moves DLSS from Balanced
# to Quality; "performance" strips further than "balanced".
# Follow-camera smoothing, per 50 Hz frame. 0.15 settles ~95% of a step in about
# 0.4 s: tight enough that the robot never leaves frame, loose enough that the
# per-footstep bob of the root link does not reach the camera.
_FOLLOW_SMOOTH = 0.15

_RENDER_MODES = ("performance", "balanced", "quality")
_DEFAULT_RENDER_MODE = "quality"


def _resolve_render_mode() -> str:
    """BH_ISAAC_RENDER_MODE -> one of _RENDER_MODES. Unknown values warn and fall back.

    Deliberately not fatal: a typo here should cost you the preset, not the run — the
    node spends its whole startup budget in Kit's boot by the time the
    value is read.
    """
    mode = os.environ.get("BH_ISAAC_RENDER_MODE", _DEFAULT_RENDER_MODE).strip().lower()
    # "high"/"hq" are what people type when they mean the quality preset.
    mode = {"high": "quality", "hq": "quality", "high_quality": "quality",
            "perf": "performance"}.get(mode, mode)
    if mode not in _RENDER_MODES:
        print(f"[isaac_renderer] WARNING: BH_ISAAC_RENDER_MODE={mode!r} not in "
              f"{_RENDER_MODES} — using {_DEFAULT_RENDER_MODE!r}", flush=True)
        return _DEFAULT_RENDER_MODE
    return mode


def _parse_mjcf_cameras(scene_xml, names=("zed_camera_left", "zed_camera_right")):
    """(parent body, local pos, local quat wxyz, fovy) per named MJCF camera.

    The robot XML is merged into the saved scene, so the ZED pair is right there with the
    offsets that define the stereo baseline — no need to hardcode them here.
    """
    out = {}
    if not scene_xml:
        return out
    root = scene_root(scene_xml)
    for body in root.iter("body"):
        for cam in body.findall("camera"):
            if cam.get("name") in names:
                pos = [float(x) for x in (cam.get("pos") or "0 0 0").split()]
                # MJCF orientation can be given several ways; the G1's ZEDs use euler.
                # Reading only `quat` silently treats them as unrotated — which put the
                # rendered view 90 degrees off.
                if cam.get("quat"):
                    quat = [float(x) for x in cam.get("quat").split()]
                elif cam.get("euler"):
                    from scipy.spatial.transform import Rotation
                    e = [float(x) for x in cam.get("euler").split()]
                    xyzw = Rotation.from_euler("xyz", e).as_quat()
                    quat = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]
                else:
                    quat = [1.0, 0.0, 0.0, 0.0]
                    if any(cam.get(k) for k in ("xyaxes", "zaxis", "axisangle")):
                        print(f"[isaac_renderer] WARNING: camera {cam.get('name')!r} orients "
                              f"via {[k for k in ('xyaxes','zaxis','axisangle') if cam.get(k)]}, "
                              f"which is not parsed — its view will be wrong", flush=True)
                out[cam.get("name")] = {"body": body.get("name"), "pos": pos, "quat": quat,
                                        "fovy": float(cam.get("fovy") or 45.0)}
    return out


def _skin_slots(W):
    """(idx, w) of shape (points, k): every driver that actually influences a point.

    k comes from the data, never a constant: bilinear support is 4 drivers per point but
    the Catmull-Rom basis the skin builder now uses touches up to 16, and truncating to
    the 4 heaviest silently breaks partition of unity -- the mesh then shrinks toward the
    drivers it kept. Weights may be negative (a cubic overshoots), so select on nonzero,
    not on w > 0.
    """
    nz = W != 0.0
    k = max(1, int(nz.sum(axis=1).max()))
    order = np.argsort(-np.abs(W), axis=1)[:, :k]
    w = np.take_along_axis(W, order, axis=1)
    keep = np.take_along_axis(nz, order, axis=1)
    return (np.where(keep, order, 0).astype(np.intp),
            np.where(keep, w, 0.0).astype(np.float64))


def _dot3(x, y):
    """Row-wise dot over a trailing axis of 3, without numpy's slow length-3 reduction."""
    return x[..., 0] * y[..., 0] + x[..., 1] * y[..., 1] + x[..., 2] * y[..., 2]


def _cloth_band_clamp(pts, cur, clamp):
    """Pull skinned points back inside the collider: distance(p, flex sheet) <= radius.

    A dim=2 flex collides as its triangle sheet inflated by `radius`, so a finger can
    reach exactly the points the skin puts farther than that from every triangle -- and the
    interpolating spline does put them there: at a fold its tangent at the fold vertex is
    the chord average, so the span beside the fold humps 5-8 mm off the flat sheet at 75 mm
    driver spacing, whatever the radius is. Measured on the towel bottom-aligned in an
    18 mm slab: 1.8-3.4 mm of drawn cloth outside the collider over a bump, a plate rim and
    a finger (the "occasional slight clip-through"), and ~3 mm inside the bump. The weights
    are pose-independent, so no W fixes this; the clamp does, where it bites, and it bites
    only where the fold is tighter than the slab allows -- a flat towel is untouched.

    Two stages, both exact: a point within `radius` of its own rest triangle's image is
    inside the band (that image lies ON the sheet) and costs one gather; only the rest go
    through the closest-point search over the ~18 triangles around their cell (Ericson,
    RTCD 5.1.5), which agreed with all 32 to 0.000 um in six settled poses. A point found
    outside is moved straight toward its closest sheet point onto the band surface, so top
    and bottom faces keep their order and the mesh never turns inside out.

    pts: (N, 3) skinned points, cur: (ndriver, 3) driver positions, both in the body frame.
    """
    R = clamp["radius"]
    b = np.einsum("nk,nkd->nd", clamp["bary"], cur[clamp["own"]])
    dv = pts - b
    sus = np.nonzero(_dot3(dv, dv) > R * R)[0]
    if len(sus) == 0:
        return pts
    P = pts[sus].astype(np.float64)[:, None, :]
    Tv = cur[clamp["cand"][sus]]                       # (n, K, 3 verts, 3)
    a, bb, c = Tv[:, :, 0], Tv[:, :, 1], Tv[:, :, 2]
    ab, ac = bb - a, c - a
    ap = P - a; d1 = _dot3(ab, ap); d2 = _dot3(ac, ap)
    bp = P - bb; d3 = _dot3(ab, bp); d4 = _dot3(ac, bp)
    cp = P - c; d5 = _dot3(ab, cp); d6 = _dot3(ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(den == 0, 1e-30, den)
    v = vb / den; w = vc / den
    q = a + v[..., None] * ab + w[..., None] * ac                     # face region
    q = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a, q)           # vertex regions
    q = np.where(((d3 >= 0) & (d4 <= d3))[..., None], bb, q)
    q = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c, q)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); t = d1 / (d1 - d3 + 1e-30)   # edge regions
    q = np.where(m[..., None], a + t[..., None] * ab, q)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); t = d2 / (d2 - d6 + 1e-30)
    q = np.where(m[..., None], a + t[..., None] * ac, q)
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    t = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-30)
    q = np.where(m[..., None], bb + t[..., None] * (c - bb), q)
    dq = P - q
    dist = np.sqrt(_dot3(dq, dq))
    dist[~clamp["valid"][sus]] = np.inf
    k = np.argmin(dist, axis=1); r = np.arange(len(sus))
    dist = dist[r, k]; q = q[r, k]
    over = dist > R
    if not over.any():
        return pts
    idx = sus[over]
    out = pts.copy()
    out[idx] = (q[over] + (P[over, 0] - q[over]) * (R / dist[over])[:, None]).astype(pts.dtype)
    return out


#: BH_CLOTH_DRIVER_AUDIT=N reports, every N deformed frames, which cloth drivers have
#: EVER been updated. A driver whose name never resolves silently keeps its rest position
#: while its neighbours move, which draws as one corner of the sheet stuck out of shape.
#: 0 (the default) is off; the audit costs two set insertions per driver per frame.
_CLOTH_AUDIT = int(os.environ.get("BH_CLOTH_DRIVER_AUDIT", "0") or 0)


def _frames_from_neighbours(cur, rest, nbr_idx, nbr_mask):
    """(n, 3, 3) rotation per driver: the proper rotation that best carries its rest
    1-ring offsets onto its current ones (Kabsch). The ring of a sheet is coplanar, so
    the cross-covariance has rank 2; the det sign fix picks the proper rotation, which
    maps the rest normal onto the current one -- a flipped sheet gets a flipped frame."""
    Q = (rest[nbr_idx] - rest[:, None, :]) * nbr_mask[..., None]
    P = cur[nbr_idx] - cur[:, None, :]
    H = np.einsum("nki,nkj->nij", Q, P)
    U, _, Vt = np.linalg.svd(H)
    V = Vt.transpose(0, 2, 1)
    d = np.sign(np.linalg.det(V @ U.transpose(0, 2, 1)))
    d[d == 0] = 1.0
    D = np.tile(np.eye(3), (len(cur), 1, 1))
    D[:, 2, 2] = d
    return V @ D @ U.transpose(0, 2, 1)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


_MISS = object()      # sentinel: distinguishes "not resolved yet" from "no such driver"


def _quat_conj(q):
    return (q[0], -q[1], -q[2], -q[3])


def _quat_rot(q, v):
    """Rotate vector v by quaternion q (wxyz)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    vx, vy, vz = v[0], v[1], v[2]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (vx + w * tx + y * tz - z * ty,
            vy + w * ty + z * tx - x * tz,
            vz + w * tz + x * ty - y * tx)


def _quat_mul(a, b):
    """Hamilton product, wxyz."""
    w1, x1, y1, z1 = a[0], a[1], a[2], a[3]
    w2, x2, y2, z2 = b[0], b[1], b[2], b[3]
    return (w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2)


def _vec_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dynamic_body_names(scene_xml):
    """Every free-jointed body in the scene — i.e. every variant the physics node COULD
    pick, not just the one it picked this episode.

    A BHDDL slot ("a can") holds several bodies and each reset draws one, so spawning
    on demand meant a mesh->USD conversion in the middle of the stream. Spawning the
    whole set at boot leaves _sync_variants nothing to do but toggle visibility.
    """
    if not scene_xml:
        return []
    root = scene_root(scene_xml)
    world = root.find("worldbody")
    if world is None:
        return []
    # The robot is free-jointed too and is already spawned from its own USD, so it has
    # to come out of this list. Assembly writes down which bodies are its links; the
    # test used to be "has a nested body", which is a guess about shape and drops any
    # task object built with a sub-part (BottledDrink093 keeps its transparent section
    # in a child body, purely for the material, and never rendered).
    robot = _robot_bodies_from_scene(root)
    out = []
    for b in world.iter("body"):
        name = b.get("name")
        if not name or name in robot:
            continue
        # A cloth is a <flexcomp> under a jointless body: no free joint, but the physics
        # node reports its root pose and its vertices every frame like any moving object.
        if (b.find("freejoint") is None and not any(j.get("type") == "free"
                                                    for j in b.findall("joint"))
                and b.find("flexcomp") is None):
            continue
        out.append(name)
    return out


def _robot_bodies_from_scene(root) -> frozenset:
    """Robot link names from the scene's marker, or the old shape guess if absent.

    The marker is read by `scene_parser.scene_robot_bodies`; only the fallback lives here,
    because it is specific to what this node does with the answer. `bhddl.mujoco.scene.scene`
    writes the marker. The format is the contract between the two.
    """
    marked = scene_robot_bodies(root)
    if marked:
        return marked
    world = root.find("worldbody")
    legacy = set()
    for b in (world.findall("body") if world is not None else []):
        if b.find("body") is not None and (
                b.find("freejoint") is not None
                or any(j.get("type") == "free" for j in b.findall("joint"))):
            legacy.update(x.get("name") for x in b.iter("body") if x.get("name"))
    if legacy:
        print(f"[isaac_renderer] WARNING: scene has no bh_robot_bodies marker; guessing "
              f"the robot from tree shape ({len(legacy)} bodies). Re-assemble the scene "
              f"to get the marker.", flush=True)
    return frozenset(legacy)


def _await_scene_ready(node, timeout_s, stash: dict):
    """Block until the physics node sends the scene; return the xml TEXT.

    Returns None if the dataflow stopped while we waited — booting Kit for 25-40 s on
    behalf of a dead dataflow is pure waste, and a swallowed STOP would do exactly that.

    Everything else that arrives here used to be dropped. `rest_poses` must not be: it is
    sent once, and the two travel on separate outputs with no ordering guarantee between
    them, so dropping it leaves every articulated part anchored on whatever frame happens
    to arrive first — silently, and for the life of the process. Stash it instead.
    """
    print(f"[isaac_renderer] waiting for scene_ready (timeout {timeout_s:.0f} s)", flush=True)
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        ev = node.try_recv()
        if ev is None:
            time.sleep(0.02)
            continue
        if ev["type"] == "STOP":
            print("[isaac_renderer] STOP while waiting for scene_ready — exiting", flush=True)
            return None
        if ev["type"] == "INPUT" and ev["id"] == "rest_poses":
            stash["rest"] = json.loads(ev["value"][0].as_py())
            continue
        if ev["type"] == "INPUT" and ev["id"] == "scene_ready":
            xml = ev["value"][0].as_py()
            print(f"[isaac_renderer] scene_ready after {time.perf_counter()-t0:.1f} s: "
                  f"{len(xml)/1024:.0f} KB of xml", flush=True)
            return xml
    raise SystemExit(
        f"[isaac_renderer] no scene_ready in {timeout_s:.0f} s. The scene is handed\n"
        f"over that channel, so there is nothing to fall back to — sim_1k never came up.")


#: A prim is re-authored only when its pose moves by more than this. 10 um / 1e-5 rad is
#: far below anything a camera can resolve, and well above the jitter a resting body shows.
_POSE_EPS = 1e-5



def _has_flow_prim(prim) -> bool:
    """Does this prim's subtree carry an Omniverse Flow prim?

    Flow types are all named `Flow*` (FlowEmitterBox, FlowSimulate, ...), so the check is
    on the type name rather than on a path, and it therefore also covers the stove's flame
    rig if that object ever loses its moving parts and becomes instanceable.
    """
    from pxr import Usd            # pxr only resolves once Kit has booted
    for p in Usd.PrimRange(prim):
        if str(p.GetTypeName()).startswith("Flow"):
            return True
        # A PhysX collider is the other thing that must stay authorable per instance: Flow
        # reads these to keep flame out of the cookware, and it has to follow THIS pot.
        if any(str(a).startswith("Physics") or str(a).startswith("Physx")
               for a in p.GetAppliedSchemas()):
            return True
    return False


class IsaacRenderer:
    """Visual-only Isaac Lab scene that mirrors the physics node's poses."""

    def _build_lighting(self, sim_utils, scene_xml):
        """The scene's own lighting rig if it has one, else two placeholder lights.

        A vendor room ships its lighting in its USD — 52 rect lights and an HDRI dome for
        the supermarket — and `scene_parser.scene_lighting` follows the scene's pointer to
        the layout that recorded them. Rebuilding that rig rather than approximating it
        is what makes the PBR materials worth having: they describe how a surface
        reflects its surroundings, and under a flat-colour dome every surface reflects
        the same grey.

        The fallback is what this used to do unconditionally, kept for scenes with no
        layout: a dim dome plus one key light, enough that nothing renders as a
        silhouette.
        """
        light = {}
        #: (prim path, intensity, colour) of every light this rig builds, as authored --
        #: what a "rig" entry in `update_lights` scales and tints (lighting randomization).
        self._rig_base = []
        if scene_xml:
            try:
                light = scene_lighting(scene_root(scene_xml))
            except Exception as e:                       # a bad layout must not stop the run
                print(f"[isaac_renderer] lighting: {type(e).__name__}: {e}", flush=True)

        dome = light.get("dome")
        rects = light.get("rects") or []
        distants = light.get("distants") or []
        # A rig authored for an offline render is not automatically affordable at 50 Hz:
        # every rect light is another shadow-casting source for the RTX path. This is the
        # knob for finding out how much of the frame time it costs, without editing the
        # layout — `off` falls back to the two placeholder lights, an integer keeps that
        # many of the brightest (which are the ones doing the visible work).
        cap = os.environ.get("BH_ISAAC_RECT_LIGHTS", "all").strip().lower()
        if cap == "off":
            rects = []
        elif cap.isdigit():
            rects = sorted(rects, key=lambda r: -float(r.get("intensity", 0)))[:int(cap)]
        if cap != "all":
            print(f"[isaac_renderer] BH_ISAAC_RECT_LIGHTS={cap}: keeping {len(rects)} "
                  f"of {len(light.get('rects') or [])} rect lights", flush=True)
        if not (dome or rects):
            # The grey slab is a stand-in ground for scenes that have no floor of
            # their own; a vendor room brings one, and a second surface at the same
            # height would z-fight with it.
            sim_utils.CuboidCfg(
                size=(50, 50, 0.2),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.47)),
            ).func("/World/ground", sim_utils.CuboidCfg(
                size=(50, 50, 0.2),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.47))),
                translation=(0, 0, -0.1))
            sim_utils.DomeLightCfg(intensity=200.0, color=(0.9, 0.9, 0.95)).func(
                "/World/DomeLight",
                sim_utils.DomeLightCfg(intensity=200.0, color=(0.9, 0.9, 0.95)))
            sim_utils.DistantLightCfg(intensity=600.0, angle=2.0).func(
                "/World/KeyLight", sim_utils.DistantLightCfg(intensity=600.0, angle=2.0),
                orientation=(0.87, 0.35, 0.35, 0.0))
            print("[isaac_renderer] lighting: scene has none — placeholder dome + key",
                  flush=True)
            return

        if dome:
            kw = dict(intensity=float(dome.get("intensity", 1000.0)),
                      color=tuple(dome.get("color") or (1.0, 1.0, 1.0)))
            tex = dome.get("texture")
            if tex and os.path.exists(tex):
                kw["texture_file"] = tex
                kw["texture_format"] = dome.get("texture_format") or "latlong"
            cfg = sim_utils.DomeLightCfg(**kw)
            cfg.func("/World/DomeLight", cfg)
            self._rig_base.append(("/World/DomeLight", kw["intensity"], kw["color"]))

        # Built through pxr rather than a spawner cfg: Isaac Lab ships Disk, Distant,
        # Dome, Cylinder and Sphere light configs but no rect, and approximating a 1 m
        # square panel with a disk would change both the shape of the highlight and the
        # emitted power. UsdLux is what the cfg layer writes anyway.
        from pxr import Gf, UsdGeom, UsdLux
        import isaacsim.core.utils.stage as stage_utils
        stage = stage_utils.get_current_stage()
        UsdGeom.Xform.Define(stage, "/World/Lights")
        made = 0
        for i, r in enumerate(rects):
            path = f"/World/Lights/rect_{i:03d}"
            light = UsdLux.RectLight.Define(stage, path)
            light.CreateWidthAttr(float(r.get("width", 1.0)))
            light.CreateHeightAttr(float(r.get("height", 1.0)))
            light.CreateIntensityAttr(float(r.get("intensity", 1000.0)))
            light.CreateColorAttr(Gf.Vec3f(*[float(c) for c in
                                             (r.get("color") or (1.0, 1.0, 1.0))]))
            light.CreateExposureAttr(float(r.get("exposure", 0.0)))
            light.CreateNormalizeAttr(bool(r.get("normalize", False)))
            # Every vendor layout records 1.0 for both (the USD default); a fill light sets
            # specular low so it brightens surfaces without a direct-light highlight.
            light.CreateDiffuseAttr(float(r.get("diffuse", 1.0)))
            light.CreateSpecularAttr(float(r.get("specular", 1.0)))
            p = r.get("pos") or (0.0, 0.0, 0.0)
            q = r.get("quat") or (1.0, 0.0, 0.0, 0.0)
            xf = UsdGeom.Xformable(light.GetPrim())
            xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in p]))
            xf.AddOrientOp().Set(Gf.Quatf(float(q[0]),
                                          Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))))
            # Optional cone (UsdLux ShapingAPI), half-angle in degrees about the emission
            # axis: a fill aimed at one corner must not also light the rest of the room.
            if r.get("shaping_cone_angle") is not None:
                shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
                shaping.CreateShapingConeAngleAttr(float(r["shaping_cone_angle"]))
                shaping.CreateShapingConeSoftnessAttr(float(r.get("shaping_cone_softness", 0.0)))
            self._rig_base.append((path, float(r.get("intensity", 1000.0)),
                                   tuple(float(c) for c in (r.get("color") or (1.0, 1.0, 1.0)))))
            made += 1
        # The sun. It is what lights a scene's outdoor areas; a roof shadows it indoors.
        for i, s in enumerate(distants):
            path = f"/World/Lights/distant_{i:03d}"
            sun = UsdLux.DistantLight.Define(stage, path)
            sun.CreateAngleAttr(float(s.get("angle", 0.53)))
            sun.CreateIntensityAttr(float(s.get("intensity", 1000.0)))
            sun.CreateColorAttr(Gf.Vec3f(*[float(c) for c in (s.get("color") or (1.0, 1.0, 1.0))]))
            sun.CreateExposureAttr(float(s.get("exposure", 0.0)))
            q = s.get("quat") or (1.0, 0.0, 0.0, 0.0)
            UsdGeom.Xformable(sun.GetPrim()).AddOrientOp().Set(
                Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))))
            self._rig_base.append((path, float(s.get("intensity", 1000.0)),
                                   tuple(float(c) for c in (s.get("color") or (1.0, 1.0, 1.0)))))
        print(f"[isaac_renderer] lighting: {made} rect lights, {len(distants)} distant"
              + (f" + dome on {os.path.basename(dome.get('texture') or '(no HDRI)')}"
                 if dome else ""), flush=True)

    @classmethod
    def boot(cls, render_mode=_DEFAULT_RENDER_MODE) -> "IsaacRenderer":
        """Start Kit and the SimulationContext — the half that needs nothing from the scene.

        Split out of __init__ so the node can boot Kit WHILE the physics node is still
        assembling and compiling the MuJoCo scene, instead of strictly after it: __init__
        both booted Kit and consumed the xml, so AppLauncher could not start until
        `scene_ready` arrived.

        The price is that a STOP arriving in those first seconds is no longer seen before
        Kit boots, so a dataflow that dies at startup can waste one boot. Nothing else
        moves: `build` drains no dora input either, so the node is deaf for the same total
        span, and `scene_ready` waits in its own input queue until `_await_scene_ready`
        reads it.
        """
        self = cls.__new__(cls)
        self._boot(render_mode)
        return self

    def __init__(self, res=(640, 360), scene_xml=None, dynamic_names=(), emit_third=False,
                 render_mode=_DEFAULT_RENDER_MODE, expects_rest: bool = True,
                 wrist_cameras: bool = False, wrist_res=None):
        self._boot(render_mode)
        self.build(res=res, scene_xml=scene_xml, dynamic_names=dynamic_names,
                   emit_third=emit_third, expects_rest=expects_rest,
                   wrist_cameras=wrist_cameras, wrist_res=wrist_res)

    def _boot(self, render_mode=_DEFAULT_RENDER_MODE) -> None:
        from isaaclab.app import AppLauncher
        # BH_VIEWER=1 opens the Kit window instead of running headless.
        self._pump_ui = bool(os.environ.get("BH_VIEWER"))
        # Fabric Scene Delegate stays OFF.
        # Both keys move together: with FSD on but the render delegate still reading
        # transforms from USD you get the cost and none of the point.
        sys.argv += ["--/app/useFabricSceneDelegate=false",
                     "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"]
        sys.argv += ["--/rtx/rendermode=RealTimePathTracing"]
        # The key is PERSISTENT, which Kit means literally: the first run that sets it writes
        # it into the user config (isaacsim/kit/data/Kit/Isaac-Sim/<ver>/user.config.json) and
        # every later run inherits it. So BH_ISAAC_RT2=0 must write `false` rather than merely
        # decline to write `true` -- omitting the flag on a machine that has ever run RT 2.0
        # silently keeps RT 2.0.
        sys.argv += ["--/persistent/rtx/modes/rt2/enabled="
                     + ("false" if os.environ.get("BH_ISAAC_RT2") == "0" else "true")]
        self._app = AppLauncher(headless=not self._pump_ui, enable_cameras=True).app
        # Flow's extensions go on BEFORE SimulationContext, because that is where the RTX
        # renderer is created and the Flow render pass hooks into it.
        # The `/rtx/flow/*` keys go the other way round, after the
        # RenderCfg preset, or the preset overwrites them.
        import omni.kit.app as _kit_app
        _ext = _kit_app.get_app().get_extension_manager()
        for _e in ("omni.usd.schema.flow", "omni.flowusd"):
            if not _ext.is_extension_enabled(_e):
                _ext.set_extension_enabled_immediate(_e, True)
        # Per-frame stage timings for the FreqMonitor. One render= number cannot say whether
        # the budget went to the RTX pass, the ~90 pose writes, or the readback.
        self.t = {"wait": 0.0, "camread": 0.0, "campose": 0.0, "gpu": 0.0,
                  "readback": 0.0}
        import torch
        import isaaclab.sim as sim_utils
        # Before the first spawn of the run, so the G1 below pays the toll no more than
        # the 269 scene objects do. isaaclab is only importable once the app is up.
        _install_local_usd_fast_path()
        from isaaclab.sim import RenderCfg, SimulationContext, SimulationCfg
        self.torch = torch

        # dt is irrelevant (step() is never called) but SimulationContext wants one.
        # Gravity OFF: Kit's GUI loop does pump physics steps, and gravity would drag the
        # unactuated prims down between our writes.
        # rendering_mode must go through RenderCfg: AppLauncher kwargs never apply the
        # _APPLAUNCHER_CFG_INFO default, so it sets the carb key to "" and
        # SimulationContext falls through to its own hardcoded "balanced".
        self.sim = SimulationContext(SimulationCfg(
            dt=0.02, device="cuda:0", gravity=(0.0, 0.0, 0.0),
            # Poses are written to USD directly. Disabling only the carb settings
            # below leaves Isaac Lab's Fabric interface alive, so render() still
            # updates PhysX articulations through a view invalidated by scene edits.
            use_fabric=False,
            render=RenderCfg(rendering_mode=render_mode)))
        import carb.settings
        # Stop PhysX pushing its transforms into Fabric every frame. AppLauncher forces
        # /physics/fabricUpdateTransformations=True whenever enable_cameras=True, and
        # SimulationContext.forward() then calls omni.physxfabric.force_update() inside
        # every sim.render(). Nothing here reads it: FSD is off and the render delegate
        # reads transforms from USD (see the sys.argv block above), so the push -- and the
        # GPU-interop sync behind it -- is pure waste. It is also what emits the
        # "Failed to update transform hierarchy on the GPU, falling back to CPU" warning,
        # because the Fabric hierarchy it wants is an FSD feature we do not have.
        #
        # Must be set HERE, not on sys.argv: AppLauncher writes the key after parsing argv.
        for _k in ("/physics/fabricUpdateTransformations", "/physics/fabricUpdateVelocities",
                   "/physics/fabricUseGPUInterop", "/physics/fabricEnabled"):
            carb.settings.get_settings().set_bool(_k, False)
        # Omniverse Flow, for the hob flames the stove USDs carry. Neither the extensions
        # nor the RTX passes are on in IsaacLab's headless rendering kit, and a Flow prim
        # without them is silent.
        # Both halves are needed -- the schema alone parses the
        # prims, the passes alone have nothing to draw.
        #
        # `layer` is the trap. It has to be set on the emitter AND on flowSimulate,
        # flowOffscreen and flowRender; with it on the emitter only, the emitter fills a
        # grid that no renderer is looking at.
        for _k in ("/rtx/flow/enabled", "/rtx/flow/pathTracingEnabled",
                   "/rtx/flow/pathTracingShadowsEnabled", "/rtx/flow/compositeEnabled",
                   "/rtx/flow/rayTracedShadowsEnabled",
                   "/rtx/flow/rayTracedReflectionsEnabled"):
            carb.settings.get_settings().set_bool(_k, True)
        #: instance body name -> [emitter prim, ...] in burner order, filled on first sight
        #: in update_burners. Empty for every object that carries no flow prims, which is
        #: all of them but the two ranges.
        self._burner_prims = {}
        self._burner_state = {}
        #: Whether the Flow rigs are currently being paid for; see _gate_flow_when_dark.
        self._flow_awake = True
        #: When the last ring went out, or None while one is lit. The grid keeps advancing
        #: for FLOW_DECAY_S after this so the flame burns down rather than freezing.
        self._flow_dark_at = None
        self._flow_gated = None
        # Report the bounce depths rather than assume them: RTPT's defaults appear in no
        # kit file, so an Isaac upgrade that changes them would otherwise surface only as an
        # unexplained frame-time shift.
        try:
            import carb
            _st = carb.settings.get_settings()
            _b = {k.rsplit("/", 1)[-1]: _st.get(k) for k in (
                "/rtx/rtpt/maxBounces", "/rtx/rtpt/maxSpecularAndTransmissionBounces",
                "/rtx/rtpt/maxTransmissionBounces")}
            _b = {k: v for k, v in _b.items() if v is not None}
            print(f"[isaac_renderer] rt2Enabled={_st.get('/rtx-transient/rt2Enabled')} "
                  f"persistent_rt2={_st.get('/persistent/rtx/modes/rt2/enabled')}", flush=True)
            print(f"[isaac_renderer] rendermode={_st.get('/rtx/rendermode')} "
                  f"bounces={_b}", flush=True)
            # RTPT ("quality", RT 2.0) ships maxSpecularAndTransmissionBounces=3, and a
            # glass vessel needs far more than that. A camera ray spends the front and back
            # wall (2) and then a specular bounce on whatever is behind it -- the robot's
            # metal, the glossy bar top -- before it can reach anything lit, and a liquid
            # inside adds two more surfaces.
            # The default here is 0 to keep Kit's preset.
            try:
                _want = int(os.environ.get("BH_RTPT_BOUNCES", "0"))
                if _want > 0 and _st.get("/rtx/rendermode") == "RealTimePathTracing":
                    for _k in ("/rtx/rtpt/maxBounces",
                               "/rtx/rtpt/maxSpecularAndTransmissionBounces"):
                        if _st.get(_k) is not None and int(_st.get(_k)) < _want:
                            _st.set_int(_k, _want)
                    print(f"[isaac_renderer] rtpt bounces -> "
                          f"{ {k.rsplit('/', 1)[-1]: _st.get(k) for k in ('/rtx/rtpt/maxBounces', '/rtx/rtpt/maxSpecularAndTransmissionBounces')} }",
                          flush=True)
            except Exception as _e:                      # noqa: BLE001 - never stop the boot
                print(f"[isaac_renderer] rtpt bounce override failed: {_e}", flush=True)
        except Exception:
            pass

        self._sim_utils = sim_utils

    def build(self, res=(640, 360), scene_xml=None, dynamic_names=(), emit_third=False,
              expects_rest: bool = True, wrist_cameras: bool = False,
              wrist_res=None) -> None:
        """The half that needs the scene: lights, the robot, the cameras, the objects.

        Policy rollouts can enable `wrist_cameras`. Live teleop
        draws only the mounts because sim.render() renders every camera, even
        unused ones. By default the wrist views use the ego resolution. Set
        `wrist_res` to choose a different size.
        """
        sim_utils = self._sim_utils
        from isaaclab.sensors import Camera, CameraCfg
        self._build_lighting(sim_utils, scene_xml)

        # The robot is geometry, nothing more. No Articulation, no PhysX: MuJoCo owns
        # physics in its own node and reports each link's WORLD pose, so this node writes
        # 50 prims and never runs kinematics — the same treatment the 81 scene objects get.
        # Left at identity so a link's world pose is also its local pose (see _pose_robot).
        # The scene names its robot's wrist camera, if any; the USD must carry the same
        # mount links or they are reported but never drawn.
        wrist = scene_wrist_camera(scene_root(scene_xml)) if scene_xml else None
        g1_usd = g1_usd_for(wrist)
        if not os.path.exists(g1_usd):
            raise FileNotFoundError(
                f"Missing G1 USD at {g1_usd}. Check assets/g1 or set BH_G1_USD "
                "to the matching robot asset.")
        sim_utils.UsdFileCfg(usd_path=g1_usd).func(
            "/World/G1", sim_utils.UsdFileCfg(usd_path=g1_usd))
        # Head-mounted stereo, straight from the MJCF's own zed_camera_left/right.
        # BH_ISAAC_EYES=left mounts the left eye only, so the right eye is never rendered;
        # a policy rollout reads nothing else, and render_stereo repeats the left eye so
        # the left|right layout callers split is unchanged.
        eyes = os.environ.get("BH_ISAAC_EYES", "both").strip().lower()
        if eyes not in ("both", "left"):
            print(f"[isaac_renderer] BH_ISAAC_EYES={eyes!r} not in ('both', 'left') — "
                  f"rendering both eyes", flush=True)
            eyes = "both"
        names = ("zed_camera_left",) if eyes == "left" else ("zed_camera_left", "zed_camera_right")
        if wrist_cameras:
            if not wrist:
                raise ValueError("wrist cameras requested but the scene's robot has none — "
                                 "set BH_WRIST_CAMERA before launching")
            names += WRIST_CAMERAS
        self._mjcf_cams = _parse_mjcf_cameras(scene_xml, names)
        self.cams = {}
        # Each ZED is PARENTED to the link it rides on, so Hydra composes its world
        # transform and render_stereo authors nothing per frame.
        #
        # The MJCF states each camera's pose RELATIVE to its body, so that offset is exactly
        # OffsetCfg with no math (an MJCF camera looks down -Z with +Y up = opengl).
        #
        # The mount link may not exist in the USD — a camera can hang off an MJCF body the
        # visual asset carries no geometry for. Define an empty Xform and pose it like any
        # other link.
        import isaacsim.core.utils.stage as _stage_utils
        from pxr import UsdGeom as _UG
        _stage = _stage_utils.get_current_stage()
        # Clip where MuJoCo clips, read off the scene's own <statistic>/<visual><map>
        # (scene_clip_range does MuJoCo's arithmetic).
        # BH_ISAAC_NEAR_CLIP overrides the near plane for experiments,
        # at the price of the two backends disagreeing about what is visible.
        _clip = scene_clip_range(scene_root(scene_xml)) if scene_xml else None
        if _clip is None:
            # No scene (robot-only debug runs), or a hand-written model with no
            # <statistic extent>. 0.008/40.0 is what the robot-only MJCF itself derives,
            # which is right for the first case and a guess for the second.
            _clip = (0.008, 40.0)
            print(f"[isaac_renderer] no <statistic extent> to derive clipping from — "
                  f"falling back to {_clip}, which may not match this model", flush=True)
        _near = float(os.environ.get("BH_ISAAC_NEAR_CLIP", _clip[0]))
        if not 0.0 < _near < _clip[1]:
            # USD does not complain about an inverted range, it just renders nothing. The
            # far plane is per-scene now, so an override fine in one scene can invert here.
            print(f"[isaac_renderer] BH_ISAAC_NEAR_CLIP={_near} not inside "
                  f"(0, {_clip[1]}) — ignoring it", flush=True)
            _near = _clip[0]
        _clip = (_near, _clip[1])
        self._cam_mounts = set()
        for name, c in self._mjcf_cams.items():
            cres = tuple(wrist_res) if (wrist_res and name in WRIST_CAMERAS) else tuple(res)
            # USD derives vertical FOV from horizontal_aperture and the image aspect, so
            # solve the focal length that reproduces the MJCF's fovy at THIS resolution.
            # h_ap is USD's default film back (0.825 in, Academy 35 mm) and CANCELS — it
            # divides out of both FOVs, so any positive value renders the same image. The
            # MJCF models no film back, so no asset can supply it. Do not "correct" it.
            h_ap = 20.955
            v_ap = h_ap * cres[1] / cres[0]
            focal = v_ap / (2.0 * np.tan(np.radians(c["fovy"]) / 2.0))
            link_path = f"/World/G1/{c['body']}"
            if not _stage.GetPrimAtPath(link_path):
                _UG.Xform.Define(_stage, link_path)
            self._cam_mounts.add(c["body"])
            self.cams[name] = Camera(CameraCfg(
                prim_path=f"{link_path}/{name}", height=cres[1], width=cres[0],
                update_period=0.0, data_types=["rgb"],
                offset=CameraCfg.OffsetCfg(pos=tuple(float(v) for v in c["pos"]),
                                           rot=tuple(float(v) for v in c["quat"]),
                                           convention="opengl"),
                # NOTE the near plane sits INSIDE the robot's head — the ZED body mesh is
                # 3.9 mm from the glass — so clipping is not available as a remedy for
                # self-occlusion. That is why the neck shell was split into its five MJCF
                # bodies instead.
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=float(focal), horizontal_aperture=h_ap,
                    clipping_range=_clip),
            ))
        if self.cams:
            print(f"[isaac_renderer] {len(self.cams)} cameras mounted on "
                  f"{sorted(self._cam_mounts)}", flush=True)
        if not self.cams:
            print("[isaac_renderer] WARNING: no ZED camera in the scene xml — "
                  "vision_frame requires the third-person camera for fallback", flush=True)
        # Third-person follow camera, only built when something asks for vision_3rd.
        # Rendering it every Nth frame does NOT help:
        # deactivating the prim does not stop Kit rendering it, and toggling is strictly
        # worse (Kit rebuilds the render target each time). Any future attempt has to act on
        # the render product — its resolution, or a TiledCamera sharing the ZED pass.
        self.cam3 = None
        if emit_third:
            # Sized independently: same pixel count is not the same detail. The ZEDs sit
            # ~0.35 m from the hands and this ~3.1 m from the robot, so at 640x360 a pixel
            # covers 1.0 mm there and 5.4 mm here.
            res3 = (int(os.environ.get("SIM_RENDER_3RD_W", str(res[0]))),
                    int(os.environ.get("SIM_RENDER_3RD_H", str(res[1]))))
            if res3 != tuple(res):
                print(f"[isaac_renderer] vision_3rd at {res3[0]}x{res3[1]} "
                      f"(ego is {res[0]}x{res[1]})", flush=True)
            self.cam3 = Camera(CameraCfg(
                prim_path="/World/Camera3rd", height=res3[1], width=res3[0], update_period=0.0,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 60.0)),
            ))
        self._sim_utils = sim_utils
        self._scene_xml = scene_xml
        self._objs = {}
        self._visible = set()
        self._dyn_all = set(dynamic_names)   # every dynamic body we may have to show or hide
        self._unspawnable = set()            # names parse_scene_objects cannot build
        self._part_paths = {}                # (obj, part) -> prim path; "" = no such prim
        self._cloth_skins = {}               # obj -> deformation basis; see _load_cloth_skin
        self._unposable_parts = set()        # reported once at the first pose write
        self._part_ref = {}                  # (obj, part) -> rest anchor for delta posing
        self._static_pose = {}               # fixed bodies send no root pose; remember it
        self._pose_last = {}
        self._scale_last = {}                # name -> last written scale factor
        self._part_last = {}                 # (obj, part) -> last written (pos, quat)
        self._pose_always = os.environ.get("BH_ISAAC_POSE_ALWAYS") == "1"
        self._instancing = os.environ.get("BH_ISAAC_INSTANCE") != "0"
        self._eye_anns = None                # built on first render; see render_stereo
        self._wp = None
        self.t_parts = 0.0
        self._pose_written = 0
        self._nparts_seen = self._nparts_written = 0
        #: Resolve reported links once. g1.LINK_ANCHOR maps the remaining
        #: USD prims to their parent links.
        self._link_prims = {}
        self._link_missing = set()
        self._anchor_off = {}                # unreported prim -> fixed offset from anchor
        self._rest = {}                      # body -> world pose at qpos0, from physics
        self._light_prims = {}               # name -> UsdLux prim (False = refused, said once)
        self._light_color = {}               # name -> last colour written (skip no-op sets)
        #: Set by `_apply_rig_look` when the rig's colour really changed; consumed by the
        #: next render, which has to start from an empty history (`_reset_rig_render_history`).
        self._rig_look_dirty = False
        self._appearance_last = {}           # (obj, face) -> last sear written; see update_appearance
        self._expects_rest = bool(expects_rest)
        self._rest_missing = set()           # reported once per part, not per frame
        self._xform_cache = {}
        self._effect_cache = {}              # prim path -> per-disc (translate, scale, nominal)
        self._effect_mesh = {}               # prim path -> (UsdGeom.Mesh, template) or None
        #: The USD prims no MuJoCo body reports, resolved once (see g1.LINK_ANCHOR).
        self._anchor_prims = {}
        #: Last pelvis position, for the follow camera — the only consumer left that wants
        #: "where is the robot" rather than a per-link pose.
        self._last_root = np.zeros(3)
        # _spawn_objects normally fills these, but it returns early when there is no scene
        # xml — and the cameras write their xform through the same helpers, so a robot-only
        # run must not depend on having had objects to spawn.
        import isaacsim.core.utils.stage as _stage_utils
        from pxr import UsdGeom as _UsdGeom, Gf as _Gf, Sdf as _Sdf
        self._stage, self._UsdGeom, self._Gf, self._Sdf = (
            _stage_utils.get_current_stage(), _UsdGeom, _Gf, _Sdf)
        self._spawn_objects(sim_utils, scene_xml, dynamic_names)
        # After the spawns so the read-back below can see composed prims. The edits land
        # on the vendor LAYERS, which every later spawn (_sync_variants) of the same
        # asset re-references, so once here covers the whole run.
        self._apply_texture_sets(scene_xml)

        for _n in LINK_ANCHOR:
            _p = self._stage.GetPrimAtPath(f"/World/G1/{_n}")
            if _p:
                self._anchor_prims[_n] = _p.GetPath().pathString
        # Loud, because the failure mode is a limb quietly left at the spawn pose rather
        # than an error: the neck shell alone is 46 meshes.
        # Offsets now, not on first use: they are read from what the VENDOR authored, and
        # an authored value is only pristine until the first Set lands on that prim. Doing
        # it here also keeps _authored_xform's prim reads out of the ChangeBlock, which the
        # block's own contract forbids.
        #
        for _n, _path in self._anchor_prims.items():
            _ap = self._stage.GetPrimAtPath(f"/World/G1/{LINK_ANCHOR[_n]}")
            _ta, _qa, _ = self._authored_xform(_ap.GetPath().pathString if _ap else "")
            _tb, _qb, _ = self._authored_xform(_path)
            _qai = _quat_conj(_qa)
            self._anchor_off[_n] = (_quat_rot(_qai, _vec_sub(_tb, _ta)),
                                    _quat_mul(_qai, _qb))
        # Stashed while still pristine, for the rebase set_rest_poses performs later —
        # by the time rest poses arrive, frames have been written over both prims.
        _lost = sorted(set(LINK_ANCHOR) - set(self._anchor_prims))
        print(f"[isaac_renderer] {len(self._anchor_prims)} unreported prims driven by an "
              f"anchor link" + (f"; NOT FOUND: {_lost}" if _lost else ""), flush=True)

        # Both eyes share one render product (tile 0 left, tile 1 right)
        # so denoising, DLSS and post-processing run once.
        #
        # It must exist BEFORE sim.reset(): created after it, its annotator never receives
        # data. The per-eye products Camera builds on reset are switched off below, so only
        # the tiled pass renders.
        self._tiled = None
        zed = ("zed_camera_left", "zed_camera_right")
        if all(n in self.cams for n in zed):
            import omni.replicator.core as rep
            rp = rep.create.render_product_tiled(
                cameras=[self.cams[n].cfg.prim_path for n in zed], tile_resolution=tuple(res))
            ann = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda:0",
                                                      do_array_copy=False)
            ann.attach([rp.path])
            self._tiled = (rp, ann)

        self.sim.reset()
        self._cam_target = None
        if self._tiled is not None:
            from omni.replicator.core.scripts.utils.viewport_manager import ViewportManager
            textures = ViewportManager()._hydra_textures
            for n in zed:
                textures.get(None, self.cams[n]._render_product_paths[0]) \
                    .hydra_texture.set_updates_enabled(False)
            print(f"[isaac_renderer] tiled stereo: both eyes in {self._tiled[0].path} "
                  f"({2 * res[0]}x{res[1]})", flush=True)

    # ---- scene objects: visual prims only -----------------------------------
    def _spawn_objects(self, sim_utils, scene_xml, names):
        """Spawn each object's VISUALS as plain Xforms.

One source: the vendor's prebuilt .usd, found through the manifest. An object with
        no entry is skipped and reported — see the warning at the end.

        No colliders and no rigid bodies: this is a renderer, so a prim we can move is
        all that is needed. Called again whenever a name we have not seen shows
        up in obj_states, which is how variant switches at an episode boundary are
        picked up.
        """
        from pxr import UsdGeom, Gf, Sdf
        import isaacsim.core.utils.stage as stage_utils

        if not scene_xml:
            print("[isaac_renderer] no scene — robot only", flush=True)
            return
        objects = parse_scene_objects(scene_xml, set(names))
        stage = stage_utils.get_current_stage()
        self._stage, self._UsdGeom, self._Gf, self._Sdf = stage, UsdGeom, Gf, Sdf
        # _xform_cache is NOT reset here. It is keyed by prim path, so an entry can only be
        # stale if that prim is gone — and this function only ever adds prims. Clearing it
        # on a mid-run variant spawn re-authored xformOpOrder on all ~96 already-live prims
        # the next frame, which is a full Hydra resync bought for nothing.
        manifest = _load_usd_manifest()
        added = from_usd = instanced = untyped = 0
        no_usd: list[str] = []
        for o in objects:
            if o["name"] in self._objs:
                continue
            root = f"/World/obj_{o['name']}"
            UsdGeom.Xform.Define(stage, root)

            # The manifest is keyed by body name, but scene assembly renames every body
            # to "<body>_<instance>", so the scene never asks a question the manifest can
            # answer unless the instance suffix comes off first.
            prebuilt = manifest.get(_body_name_of(o["name"]))
            if prebuilt:
                # One prim for the whole object: the vendor USD already carries every
                # visual mesh and its material bindings, so nothing here may paint over
                # them — that would override the PBR materials we came for.
                sim_utils.UsdFileCfg(usd_path=prebuilt).func(
                    f"{root}/visual", sim_utils.UsdFileCfg(usd_path=prebuilt))
                # A cloth drives its mesh's POINTS instead of any prim's pose; the sidecar
                # beside the .usd is what says so. Looked up here, once, at spawn.
                skin = self._load_cloth_skin(o["name"], prebuilt, f"{root}/visual")
                if skin is not None:
                    self._cloth_skins[o["name"]] = skin
                # A prim with NO type between the asset root and its meshes breaks
                # Hydra's native-instancing transform tracking: the instance takes the
                # first pose authored after it is populated and ignores every later one.
                # The cut pieces define `Visuals` implicitly, so
                # the halves froze where they appeared while the physics bodies moved on
                # and the knife went through empty air. Typing it Xform here (an override
                # on this stage, the file is untouched) restores tracking -- measured on
                # the replayed cut: frozen typeless, moving typed; metersPerUnit/upAxis
                # made no difference; un-instancing also cured it. Before SetInstanceable:
                # instance proxies cannot be authored.
                untyped += self._type_untyped_prims(f"{root}/visual")
                # Share one prototype across every copy of this asset.
                # NOT for objects with articulated parts: an
                # instanceable prim's children are a read-only prototype and _pose_parts
                # has to author a fridge door every frame. has_parts comes from the xml.
                # BH_ISAAC_INSTANCE=0 is the A/B control.
                # Effect bodies are excluded: their per-disc prims are re-scaled every
                # frame, and authoring an attribute on an INSTANCE PROXY raises
                # Tf.ErrorException -- an instanceable prim's descendants are a read-only
                # prototype. Instancing them also buys nothing: there is one of each.
                # Cloth is excluded for the same reason, one step further on: its MESH
                # POINTS are authored every frame, and making the prim instanceable turns
                # its descendants into a read-only prototype -- the points attribute then
                # expires and the first frame after spawn dies with "Accessed invalid
                # attribute 'points' on expired 'Mesh' prim".
                if (not o.get("has_parts") and self._instancing
                        and o["name"] not in self._cloth_skins
                        and not self._carries_scale(o["name"])):
                    vis_prim = stage.GetPrimAtPath(f"{root}/visual")
                    # Flow prims are the third exclusion, for the first reason above: a
                    # pot carries a `flow_blocker` emitter that has to be switched on and
                    # off and has to follow ITS OWN instance, and an instanceable prim's
                    # descendants are a shared read-only prototype. Authoring into one is
                    # refused outright -- "Cannot create property spec at path
                    # </__Prototype_33/flow_blocker>" -- and the blocker silently does
                    # nothing.
                    if vis_prim and _has_flow_prim(vis_prim):
                        vis_prim = None
                    if vis_prim:
                        vis_prim.SetInstanceable(True)
                        instanced += 1
                from_usd += 1
            else:
                # No MJCF->USD fallback: converted geometry carries no PBR materials, so
                # it rendered as flat colour next to the vendor assets. An object with no
                # manifest entry is now simply not drawn — say which, loudly, because an
                # invisible object that is solid in physics is the worst failure here.
                no_usd.append(o["name"])
                continue
            # static furniture is placed once, here; dynamic bodies are written per frame
            if not o["dynamic"]:
                self._set_prim_pose(root, o["pos"], o["quat"])
                # A fixed body sends no root pose per frame, and _pose_parts needs one to
                # express its parts in the root's frame.
                self._static_pose[o["name"]] = (np.asarray(o["pos"], dtype=np.float64),
                                                np.asarray(o["quat"], dtype=np.float64))
            self._objs[o["name"]] = root
            # No cache eviction here on purpose: the loop above skips any name already in
            # _objs, so a prim is only ever created, never rebuilt under the same name, and
            # a brand-new name has nothing cached to drop. If a rebuild path is ever added,
            # it must also evict _part_ref and _part_paths — not just these two.
            self._visible.add(o["name"])
            added += 1
        if added:
            print(f"[isaac_renderer] {instanced}/{added} objects instanceable "
                  f"(the rest carry articulated parts)", flush=True)
            if untyped:
                print(f"[isaac_renderer] typed {untyped} untyped prim(s) as Xform inside "
                      f"referenced assets (see _type_untyped_prims)", flush=True)
            print(f"[isaac_renderer] spawned {added} objects from prebuilt USD "
                  f"({len(self._objs)} total)", flush=True)
            # A manifest that never hits is a wiring mistake, not a scene without USD
            # assets: some object should have matched. Missing individual entries is
            # normal and stays quiet.
            if manifest and from_usd == 0:
                print(f"[isaac_renderer] WARNING: USD manifest has {len(manifest)} entries "
                      f"but none matched. Looked up "
                      f"{sorted({_body_name_of(o['name']) for o in objects})[:5]}; manifest "
                      f"has {sorted(manifest)[:5]}", flush=True)

        if no_usd:
            print(f"[isaac_renderer] WARNING: {len(no_usd)} object(s) have no USD in the "
                  f"manifest and are NOT drawn: {sorted(no_usd)}. They still exist in "
                  f"physics. Export them, or add their manifest entries.", flush=True)

    # ---- per-run texture sets ------------------------------------------------
    #: Channel suffix in T_<Class>_<CH><NNN>.png -> where that map is bound, as
    #: (prim under M_<Class>_001, attribute). Only the one main M_<Class>_001 material
    #: is touched; the OmniGlass _Clear and the fridge's emissive _002 materials carry
    #: no texture sets and are left alone.
    #:
    #: Two shapes, tried in order, because the drop is not uniform. Vendor assets are
    #: OmniPBR: one `Shader` prim with a named input per map. `towel.usd` is a
    #: hand-authored UsdPreviewSurface network instead — separate `DiffuseTex`/
    #: `NormalTex` UsdUVTexture prims each carrying `inputs:file`, with roughness baked
    #: as a scalar, hence no ORM entry for it. Handling only the first shape did not
    #: merely skip the towel, it RAISED on it the moment BC-anchored sets made its
    #: three BC files count.
    _TEXTURE_TARGETS = {
        "BC":  (("Shader", "inputs:diffuse_texture"), ("DiffuseTex", "inputs:file")),
        "ORM": (("Shader", "inputs:ORM_texture"),),
        "N":   (("Shader", "inputs:normalmap_texture"), ("NormalTex", "inputs:file")),
    }

    def _apply_texture_sets(self, scene_xml) -> None:
        """Episode 0's application, from the scene marker; later episodes re-apply
        through apply_texture_sets with the map that rides each reset_event."""
        #: class -> set index currently authored on the vendor layers. The revert
        #: baseline for later applies: a class the next map omits goes back to set 1.
        self._texture_applied: dict[str, int] = {}
        #: STRONG references to every edited layer, for the life of the node. The layer
        #: registry holds layers weakly: without this, a layer no spawned prim references
        #: is dropped the moment the loop variable moves on — its attribute specs dangle
        #: (Boost then rejects them with an opaque "{lvalue}" ArgumentError, measured) —
        #: and even a spawn-held layer would lose the in-memory edits if it were ever
        #: released and reopened for a later _sync_variants spawn.
        self._texture_layers = []
        self.apply_texture_sets(
            scene_texture_sets(scene_root(scene_xml)) if scene_xml else {})

    def apply_texture_sets(self, sets) -> None:
        """Point each vendor USD's main material at the chosen set. Idempotent; called
        again on every reset_event with the next episode's map.

        The edit goes into the REFERENCED VENDOR LAYER IN MEMORY, never onto the spawned
        prims: 64 of the 81 are instanceable, and composition ignores local opinions on an
        instanceable prim's descendants — a prim-level edit silently no-ops for all of them
        while looking fine in a BH_ISAAC_INSTANCE=0 A/B. SetPermissionToSave(False) lands
        first so a randomised choice can never reach the vendor file on disk.

        Re-applying needs no respawn and no re-priming: the caches are keyed by prim path,
        and attribute values are not part of the instancing key.
        """
        # Classes edited before but absent from the new map revert to set 1 (the
        # vendor default) rather than silently keeping the previous episode's look.
        sets = {**{cls: 1 for cls in self._texture_applied},
                **{str(c): int(i) for c, i in (sets or {}).items()}}
        if not sets or sets == self._texture_applied:
            return
        from pxr import Sdf

        # class -> EVERY vendor .usd whose sibling texture/ dir carries that class's
        # maps. Derived from the manifest rather than a second scan so the layers edited
        # are the exact files the spawns referenced (BH_ISAAC_USD_MANIFEST included).
        # A list, not one file: splitting a vendor asset leaves both halves on the same
        # material and both shipping the same texture/ (CoffeeMachine115 -> machine +
        # portafilter), and a dict here silently left whichever lost the race on set 1
        # while the marker said otherwise.
        #
        # A scene architecture USD is edited only for a class its texture dir's opt-in
        # (bhddl.mujoco.scene.textures.SPARE_SETS_FILE) lists, on the materials listed there:
        # class names repeat across scenes, and the restaurant's Wall001 BC002..BC011 are
        # its own bound wall panels, not spares for the house's Wall001.
        #
        # Vendor assets can use either `texture/` or `textures/` beside the USD.
        # Use the directory that contains the maps for this class.
        cls_to_usds = {}
        for usd in sorted(set(_load_usd_manifest().values())):
            spares = None
            if f"{os.sep}scenes{os.sep}" in usd:
                path = os.path.join(os.path.dirname(usd), "texture", "texture_sets.json")
                spares = {}
                if os.path.isfile(path):
                    with open(path) as f:
                        spares = json.load(f)
            for cls in sets:
                if spares is not None and cls not in spares:
                    continue
                sub = next((d for d in ("texture", "textures") if os.path.isfile(
                    os.path.join(os.path.dirname(usd), d, f"T_{cls}_BC001.png"))), None)
                if sub is not None:
                    materials = spares[cls]["materials"] if spares else [f"M_{cls}_001"]
                    cls_to_usds.setdefault(cls, []).append((usd, sub, materials))

        applied, skipped, edits = [], [], []
        for cls, idx in sorted(sets.items()):
            usds = cls_to_usds.get(cls)
            if not usds:
                skipped.append(cls)     # marker names a class no manifest asset carries
                continue
            for usd, sub, materials in usds:
                for material in materials:
                    self._stage_texture_edit(cls, idx, usd, sub, material, edits, Sdf)
            applied.append((cls, idx, usds[0][0]))
        # Validation above, mutation here: one ChangeBlock so USD recomposes the
        # affected references once, not once per attribute.
        with Sdf.ChangeBlock():
            for attr, value in edits:
                attr.default = value
        self._texture_applied = {cls: idx for cls, idx, _ in applied}
        if skipped:
            print(f"[isaac_renderer] texture sets: no manifest asset carries {skipped}; "
                  f"marker entries ignored", flush=True)

    def _stage_texture_edit(self, cls, idx, usd, sub, material, edits, Sdf) -> None:
        """Queue one USD material's map paths for `cls` set `idx`. Validates, mutates
        nothing. `material` is a name under Looks (or a Blender export's _materials):
        M_<cls>_001 for a vendor object. `sub` is the maps' folder beside the USD.

        Split out when a class stopped mapping to a single .usd; the caller applies the
        queue under one ChangeBlock.
        """
        layer = Sdf.Layer.FindOrOpen(usd)
        if layer is None:
            raise RuntimeError(f"[isaac_renderer] texture sets: cannot open layer {usd}")
        if layer not in self._texture_layers:   # pin once; re-applies reuse it
            self._texture_layers.append(layer)
        layer.SetPermissionToSave(False)
        root = f"/{layer.defaultPrim or 'root'}"
        material = next((m for m in (f"{root}/Looks/{material}", f"{root}/_materials/{material}")
                         if layer.GetPrimAtPath(m)), f"{root}/Looks/{material}")
        for ch, targets in self._TEXTURE_TARGETS.items():
            rel = f"./{sub}/T_{cls}_{ch}{idx:03d}.png"
            # A path to a nonexistent file makes MDL fall back SILENTLY, so every
            # channel is re-stat'd here even though bhddl picked the index: this node
            # can be handed a scene stamped elsewhere.
            #
            # Channels resolve INDEPENDENTLY. `inventory()` anchors a set on BC alone,
            # so a vendor that varies colour only (the restaurant furniture: three BCs,
            # one N, one ORM) legitimately has no T_<cls>_N002.png — that channel stays
            # on the vendor default rather than being an error. Missing BC is still an
            # error: BC is what made the set exist in the first place, so its absence
            # means the marker and the disk disagree.
            if not os.path.isfile(os.path.join(os.path.dirname(usd), rel)):
                if ch == "BC":
                    raise RuntimeError(
                        f"[isaac_renderer] texture sets: {cls} set {idx}: missing "
                        f"{os.path.join(os.path.dirname(usd), rel)}")
                rel = f"./{sub}/T_{cls}_{ch}001.png"
                if not os.path.isfile(os.path.join(os.path.dirname(usd), rel)):
                    continue    # class ships no map at all on this channel
            attr = next((a for a in (layer.GetAttributeAtPath(f"{material}/{prim}.{name}")
                                     for prim, name in targets) if a is not None), None)
            if attr is None:
                attr = self._texture_file_attr(layer, material, cls, ch)
            if attr is None:
                # Writing 001 to a material that binds no such map is a no-op anyway —
                # bar_counter.usd binds diffuse + ORM and no normalmap at all, and
                # raising there would have made the bar counter the one asset that
                # crashes the run the moment it is randomised.
                if rel.endswith(f"{ch}001.png"):
                    continue
                raise RuntimeError(
                    f"[isaac_renderer] texture sets: {usd} binds no {ch} map at any of "
                    f"{[f'{material}/{prim}.{name}' for prim, name in targets]} — the "
                    f"M_<Class>_001 material contract this feature relies on has changed")
            edits.append((attr, Sdf.AssetPath(rel)))

    @staticmethod
    def _texture_file_attr(layer, material, cls, ch):
        """The `inputs:file` of whichever texture node under `material` reads this class's
        `ch` map, at any set index. A Blender re-export names its UsdUVTexture nodes
        Image_Texture, Image_Texture_001, ... in no fixed channel order, so the map's
        file name is the only reliable key."""
        spec = layer.GetPrimAtPath(material)
        pattern = re.compile(rf"T_{re.escape(cls)}_{ch}\d{{3}}\.png$")
        for child in (spec.nameChildren if spec else ()):
            attr = child.attributes.get("inputs:file")
            value = attr.default if attr is not None else None
            if value is not None and pattern.search(value.path):
                return attr
        return None

    def _type_untyped_prims(self, path) -> int:
        """Give every typeless prim under `path` that has children the Xform type.

        USD composes a transform chain through typeless prims as identity, so the
        picture looks right at first -- and Hydra's instancing adapter then loses the
        parent's later transform updates. Returns how many prims were typed.
        """
        from pxr import Usd
        top = self._stage.GetPrimAtPath(path)
        if not top:
            return 0
        n = 0
        for prim in Usd.PrimRange(top):
            if prim == top or prim.GetTypeName() or not prim.GetChildren():
                continue
            self._UsdGeom.Xform.Define(self._stage, prim.GetPath())
            n += 1
        return n

    def _sync_variants(self, keys) -> None:
        """Show exactly the bodies the physics node reports, hide the rest.

        A BHDDL slot ("a can") has several variant bodies and the physics env draws one per
        episode, so obj_states is keyed by whichever it chose. Hide inactive prims
        to keep objects from the previous episode out of the frame.
        """
        keys = set(keys)
        if not keys:
            return
        missing = [k for k in keys if k not in self._objs and k not in self._unspawnable]
        if missing:                                   # a variant we have never rendered
            self._spawn_objects(self._sim_utils, self._scene_xml, missing)
            # Whatever is still absent has no USD in the manifest. Remember it,
            # or every frame re-parses the whole scene xml chasing a body that will never
            # appear — 50 Hz of ElementTree for nothing.
            self._unspawnable.update(k for k in missing if k not in self._objs)
        self._dyn_all |= keys
        for name in self._dyn_all:                    # static furniture is never touched
            path = self._objs.get(name)
            if path is None:
                continue
            want = name in keys
            if (name in self._visible) == want:
                continue
            prim = self._stage.GetPrimAtPath(path)
            if prim:
                img = self._UsdGeom.Imageable(prim)
                (img.MakeVisible if want else img.MakeInvisible)()
            (self._visible.add if want else self._visible.discard)(name)

    def _xform_ops(self, path):
        """(translate op, orient op) for `path`, authored once and cached.

        The op ORDER is structural USD authoring, not a value change: re-running
        ClearXformOpOrder + AddTranslateOp + AddOrientOp every frame makes Hydra treat each
        prim as a resync rather than a cheap transform update, and that cost shows up inside
        app.update() rather than here. ~90 objects plus the two cameras do this per frame.
        """
        ops = self._xform_cache.get(path)
        if ops is not None:
            return ops
        prim = self._stage.GetPrimAtPath(path)
        if not prim:
            self._xform_cache[path] = ()
            return ()
        UsdGeom, Sdf, Gf = self._UsdGeom, self._Sdf, self._Gf
        from pxr import Usd
        x = UsdGeom.Xformable(prim)
        # Precision has to match whatever already authored the attribute. ClearXformOpOrder
        # drops the ORDER but leaves the attributes, so re-adding at a different precision is
        # a hard error, not a coercion — Isaac Lab's camera spawner writes xformOp:orient as
        # quatd, and a plain AddOrientOp() (float) raises Tf.ErrorException on it.
        dbl = (prim.HasAttribute("xformOp:orient")
               and prim.GetAttribute("xformOp:orient").GetTypeName() == Sdf.ValueTypeNames.Quatd)
        # A scale op authored at spawn time — the prebuilt-USD path adds one when the MJCF
        # meshes are scaled and the vendor USD is not — has to survive the reorder, or the
        # object renders at the wrong size against a correctly scaled collider.
        scale_op = next((op for op in x.GetOrderedXformOps()
                         if op.GetOpType() == UsdGeom.XformOp.TypeScale), None)
        # ...and so does a scale baked into a MATRIX op, which is not a TypeScale and so
        # used to be dropped on the floor by the reorder below. 29 vendor assets author
        # their mesh as a single `xformOp:transform` carrying scale 0.01 because the
        # vertices are in centimetres — bottle_of_gin, rectangular_dining_table, glass_door_display_fridge and
        # 26 more. Losing that made the prim render ONE HUNDRED TIMES too big: a 32 cm
        # wine bottle became a 32 m glass tower standing through the roof, on the ~20% of
        # episodes that drew that bottle. Only prims this renderer POSES hit the path
        # (parts, via _pose_parts), which is why it looked like an intermittent artifact
        # rather than a broken asset.
        if scale_op is None:
            _m = x.GetLocalTransformation(Usd.TimeCode.Default())
            _s = Gf.Transform(_m).GetScale()
            if any(abs(float(v) - 1.0) > 1e-6 for v in _s):
                scale_op = x.AddScaleOp(UsdGeom.XformOp.PrecisionFloat)
                scale_op.Set(Gf.Vec3f(*(float(v) for v in _s)))
        tdbl = not (prim.HasAttribute("xformOp:translate")
                    and prim.GetAttribute("xformOp:translate").GetTypeName()
                    == Sdf.ValueTypeNames.Float3)
        x.ClearXformOpOrder()
        t = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble if tdbl
                             else UsdGeom.XformOp.PrecisionFloat)
        o = x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble if dbl
                          else UsdGeom.XformOp.PrecisionFloat)
        x.SetXformOpOrder([t, o] + ([scale_op] if scale_op is not None else []))
        ops = (t, o, dbl)
        self._xform_cache[path] = ops
        return ops

    #: Body-name suffixes whose `linear_velocity` slot carries a SCALE, not a velocity.
    #: `PourManager` resizes one liquid column and one stream per liquid every substep --
    #: MuJoCo sees it through `model.geom_size`, and this is how Isaac sees the same
    #: number. The bodies are visual-only (no collision, no mass, re-posed every substep),
    #: so their velocity has no physical meaning to overload. The naming contract is
    #: `<liquid>_stream` / `<liquid>_fill`, plus the assembler's `_<instance>` suffix.
    _SCALE_SUFFIXES = ("_stream", "_fill")

    @staticmethod
    def _carries_scale(name: str) -> bool:
        base = str(name)
        stem, _, tail = base.rpartition("_")
        if stem and tail.isdigit():
            base = stem
        return base.endswith(IsaacRenderer._SCALE_SUFFIXES)

    #: Must match `PourManager.CAP_DISCS`: the discs turned back to horizontal.
    _CAP_DISCS = 2

    @staticmethod
    def _is_fill(name: str) -> bool:
        """A liquid COLUMN in a vessel, as opposed to a stream falling from a spout.

        The cap discs exist to hold a tilted liquid SURFACE level, which only a column
        has. Deciding it by disc count alone was right only while every stream was
        `segments=1`; `cocktail_stream` now authors 5 so it can taper as it accelerates,
        and without this test its top two discs were rotated by the surface angle and
        placed by the cap formula, i.e. a falling stream rendered as if it had a meniscus.
        MuJoCo never had the bug: streams there go through `PourManager._shape`, which
        stacks uniformly, and only fills go through `_fill_column`.
        """
        base = str(name)
        stem, _, tail = base.rpartition("_")
        if stem and tail.isdigit():
            base = stem
        return base.endswith("_fill")

    def warm_liquids(self) -> None:
        """Pay the liquid effects' first-use costs at boot, not on the frame a pour begins.

        The first frame with a stream used to do three cold things inside write_pose and
        render: import `bhddl.mujoco.states` (0.3 s -- the package imports every state
        module), probe each effect prim for its mesh, and show the liquid's material to
        Hydra for the first time, which compiles it. Together that is the hitch at the
        start of every pour. Here the import and the probes run once, and every effect
        prim is drawn for one frame -- parked where the physics node left it, so nothing
        shows -- so that its material is compiled before the episode starts.
        """
        t0 = time.perf_counter()
        try:
            from bhddl.mujoco.states import liquid_mesh
            liquid_mesh.template()
        except Exception as e:                          # noqa: BLE001 - _mesh_effect has its own fallback
            print(f"[isaac_renderer] liquid mesh import skipped: {e}", flush=True)
        effects = [(name, path) for name, path in self._objs.items()
                   if path and self._carries_scale(name)]
        shown = []
        for name, path in effects:
            # Height 0: probes and caches the prim, shapes nothing.
            self._mesh_effect(path, name, (0.0,) * 6)
            prim = self._stage.GetPrimAtPath(path)
            if prim:
                self._UsdGeom.Imageable(prim).MakeVisible()
                shown.append(prim)
        if shown:
            self.sim.render()
            for prim in shown:
                self._UsdGeom.Imageable(prim).MakeInvisible()
        print(f"[isaac_renderer] {len(effects)} liquid effects warmed in "
              f"{time.perf_counter() - t0:.2f} s", flush=True)

    def _mesh_effect(self, path, name, channel) -> bool:
        """Deform a mesh-backed liquid. True when this effect IS one (nothing else to do).

        Cached per prim path, `None` meaning "this one is still a disc stack" so the probe
        happens once. `bhddl` is imported lazily and defensively: it is the lower layer and
        installed editable, so it resolves in this process, but a renderer that cannot find
        it must fall through to the discs rather than stop rendering.
        """
        got = self._effect_mesh.get(path, False)
        if got is False:
            got = None
            prim = self._stage.GetPrimAtPath(
                f"{path}/visual/{_body_name_of(name)}/Visuals/liquid")
            if prim:
                try:
                    from bhddl.mujoco.states import liquid_mesh
                    got = (self._UsdGeom.Mesh(prim), liquid_mesh.template())
                except Exception as e:                  # noqa: BLE001 - never stop the render
                    print(f"[isaac] liquid mesh unavailable for {name}: {e}", flush=True)
                    got = None
            self._effect_mesh[path] = got
        if got is None:
            return False
        mesh, tmpl = got
        height = float(channel[5])
        if height <= 1e-5:
            return True                       # parked / reset frame: leave the last shape
        cos_t, sin_t = 1.0, 0.0
        if len(channel) >= 10 and self._is_fill(name):
            w, x, y, z = (float(v) for v in channel[6:10])
            cos_t = max(1e-3, min(1.0, abs(1.0 - 2.0 * (x * x + y * y))))
            sin_t = math.sqrt(max(1.0 - cos_t * cos_t, 0.0))
        pts = tmpl.points([max(float(channel[i]), 1e-4) for i in range(5)],
                          height, cos_t, sin_t, 1.0 if self._is_fill(name) else -1.0)
        Gf = self._Gf
        mesh.GetPointsAttr().Set([Gf.Vec3f(float(a), float(b), float(c)) for a, b, c in pts])
        return True

    def _shape_effect(self, path, name, channel):
        """Resize one liquid effect from the five radii + height the physics node ships.

        The prim is a stack of `seg<i>` discs authored at a nominal radius and segment
        height. Each disc has a translate op and a scale op. Disc i
        is scaled to `radii[i]` and to `height/n` and slid to its own place in the stack,
        which reproduces exactly what `PourManager._shape` writes into `model.geom_size`
        on the MuJoCo side.

        Why per-disc and not one scale on the parent: a single scale cannot taper, and a
        wine glass bowl runs 2.55x wider at the rim than at its base. A cone would be the
        obvious shape and is a dead end in MuJoCo -- mesh vertices bake at compile time.
        """
        if self._mesh_effect(path, name, channel):
            return

        ops = self._effect_cache.get(path)
        if ops is None:
            ops = []
            UsdGeom, Gf = self._UsdGeom, self._Gf
            # `{path}` is the Xform THIS renderer defines; the vendor USD is referenced
            # under `{path}/visual` and composes its own root beneath that, so the discs
            # live at `{path}/visual/<body>/Visuals/seg<i>`. Reading `{path}/Visuals/...`
            # found nothing and cached an empty list, which is why the Isaac half of the
            # resize silently did nothing at all while MuJoCo's half worked.
            base = f"{path}/visual/{_body_name_of(name)}/Visuals"
            i = 0
            while True:
                prim = self._stage.GetPrimAtPath(f"{base}/seg{i}")
                if not prim:
                    break
                x = UsdGeom.Xformable(prim)
                t = next((o for o in x.GetOrderedXformOps()
                          if o.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
                sc = next((o for o in x.GetOrderedXformOps()
                           if o.GetOpType() == UsdGeom.XformOp.TypeScale), None)
                cyl = UsdGeom.Cylinder(prim)
                nom_r = float(cyl.GetRadiusAttr().Get() or 1.0)
                nom_h = float(cyl.GetHeightAttr().Get() or 1.0)
                if t is None or sc is None:
                    break
                # A rotate op per disc, added once. The top discs are turned back to
                # world horizontal (see `PourManager._fill_column`) and the rest keep
                # identity, so every disc needs the op to exist even if it stays at zero.
                rot = next((o for o in x.GetOrderedXformOps()
                            if o.GetOpType() == UsdGeom.XformOp.TypeRotateY), None)
                if rot is None:
                    rot = x.AddRotateYOp(UsdGeom.XformOp.PrecisionFloat)
                    rot.Set(0.0)
                # Read the growth direction once from the initial USD pose.
                # A fill rises from the cavity floor (+1). A stream hangs from a spout (-1).
                #
                # Re-reading it from `t` every frame made it a LATCH, not a constant: a
                # frame with height 0 -- which every reset produces, since the channel
                # rides in qvel and qvel is zeroed -- writes translate 0.0, and 0.0 fails
                # the `> 0` test forever after. The body discs then drew downward from the
                # cavity floor, out through the bottom of the glass, while the two cap
                # discs stayed put (their `axial` keeps a 1e-4 floor and never reaches 0).
                # Hence beer visibly below a glass it had just been poured into.
                anchor = 1.0 if float(t.Get()[2]) >= 0.0 else -1.0
                ops.append((t, sc, rot, nom_r, nom_h, anchor))
                i += 1
            self._effect_cache[path] = ops
        if not ops:
            return
        Gf = self._Gf
        n = len(ops)
        height = float(channel[5])
        caps = (self._CAP_DISCS
                if (n > self._CAP_DISCS and self._is_fill(name)) else 0)
        body = n - caps
        # Tilt of the liquid body, recovered from the quaternion the physics node already
        # ships. This is why the recipe needs no extra channel: both renderers derive the
        # same angle from the same pose, and the discs are a function of it.
        cos_t, sin_t = 1.0, 0.0
        if len(channel) >= 10:
            w, x, y, z = (float(v) for v in channel[6:10])
            cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
            if cos_t < 0.0:
                cos_t = -cos_t
            sin_t = math.sqrt(max(1.0 - cos_t * cos_t, 0.0))
        theta = math.degrees(math.atan2(sin_t, cos_t))
        seg = height / body if body else height
        top_r = float(channel[body - 1]) if body else float(channel[0])
        cap_h = max(top_r * sin_t / caps, 1e-4) if caps else 1e-4
        for i, (t, sc, rot, nom_r, nom_h, sign) in enumerate(ops):
            r = max(float(channel[i]) if i < 6 else float(channel[0]), 1e-4)
            if i < body:
                sc.Set(Gf.Vec3f(r / nom_r, r / nom_r, seg / nom_h))
                rot.Set(0.0)
                # The authored translate carries the anchor's sign; scaling the disc
                # height by the same factor keeps the stack contiguous from the origin.
                t.Set(Gf.Vec3d(0.0, 0.0, sign * (2 * i + 1) * seg * 0.5))
            else:
                k = i - body
                sc.Set(Gf.Vec3f(r / nom_r, r / nom_r, 2.0 * cap_h / nom_h))
                rot.Set(float(-theta))
                axial = (height * cos_t - top_r * sin_t
                         + (k + 0.5) * 2.0 * cap_h) / (cos_t if cos_t > 1e-6 else 1.0)
                t.Set(Gf.Vec3d(0.0, 0.0, sign * axial))

    #: Payload light types this renderer knows how to make. Adding one is a line here,
    #: not a new method: the producer names a type and the attributes, and both sides stay
    #: ignorant of what the light is FOR.
    _LIGHT_TYPES = {"sphere": "SphereLight", "disk": "DiskLight", "cylinder": "CylinderLight"}
    def _apply_rig_look(self, stage, name, spec) -> None:
        """Scale and tint the scene's own rig (built in `_build_lighting`) to one episode's look.

        The look is decided upstream (bhddl.mujoco.scene.lighting) and arrives every frame;
        it is written only when it changes, i.e. once per episode. Applied to the AUTHORED
        values, never compounded onto the last look.
        """
        from pxr import Gf, UsdLux
        look = (float(spec.get("intensity_scale", 1.0)),
                tuple(float(c) for c in (spec.get("color") or (1.0, 1.0, 1.0))))
        if self._light_color.get(name) == look:
            return
        scale, tint = look
        for path, intensity, color in getattr(self, "_rig_base", ()):
            api = UsdLux.LightAPI(stage.GetPrimAtPath(path))
            api.GetIntensityAttr().Set(float(intensity * scale))
            api.GetColorAttr().Set(Gf.Vec3f(*[float(c * t) for c, t in zip(color, tint)]))
        self._light_color[name] = look
        # A colour change does not survive this renderer's temporal history on its own.
        self._rig_look_dirty = True
        print(f"[isaac_renderer] lighting look: x{scale:.2f}, "
              f"{spec.get('temperature_k', '?')} K on {len(getattr(self, '_rig_base', ()))} "
              f"rig lights", flush=True)

    def update_lights(self, lights: dict) -> None:
        """Create each named light on first sight, then write whatever changed.

        These are the lights the world rules ask for per frame, as opposed to the scene's
        own rig, which is built once in `_build_lighting`. Everything arrives decided —
        type, world position, size, intensity, colour — and nothing here works out where a
        light belongs or when it should change, exactly as nothing here works out where an
        object belongs. Whoever owns the rule owns those numbers.

        `emitter_visible: False` means "light the scene but do not draw the lamp itself".
        Which USD attributes implement that IS this renderer's business: `treatAsPoint`
        gives the light no area to draw and is core UsdLux, so it does not depend on a
        renderer extension, while `visibleInPrimaryRay` is what Omniverse honours for
        lights that keep their area. Setting the one a renderer ignores costs nothing.
        """
        if not lights:
            return
        try:
            from pxr import Gf, Sdf, UsdGeom, UsdLux
            import isaacsim.core.utils.stage as stage_utils
        except Exception:
            return
        stage = stage_utils.get_current_stage()
        for name, spec in lights.items():
            if spec.get("type") == "rig":
                self._apply_rig_look(stage, name, spec)
                continue
            prim = self._light_prims.get(name)
            if prim is None:
                kind = self._LIGHT_TYPES.get(str(spec.get("type", "sphere")))
                pos = spec.get("pos")
                if kind is None or pos is None:
                    print(f"[isaac_renderer] light '{name}': no {spec.get('type')!r} type "
                          f"or no position; not drawn", flush=True)
                    self._light_prims[name] = False        # complain once, not every frame
                    continue
                path = "/World/Lights/" + "".join(
                    c if c.isalnum() or c == "_" else "_" for c in name)
                light = getattr(UsdLux, kind).Define(stage, path)
                if "radius" in spec:
                    light.CreateRadiusAttr(float(spec["radius"]))
                if "length" in spec:
                    light.CreateLengthAttr(float(spec["length"]))
                light.CreateIntensityAttr(float(spec.get("intensity", 1000.0)))
                light.CreateNormalizeAttr(bool(spec.get("normalize", False)))
                if not spec.get("emitter_visible", True):
                    light.CreateTreatAsPointAttr(True)
                    light.GetPrim().CreateAttribute(
                        "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
                UsdGeom.Xformable(light.GetPrim()).AddTranslateOp().Set(
                    Gf.Vec3d(*[float(v) for v in pos]))
                prim = light
                self._light_prims[name] = prim
                print(f"[isaac_renderer] light '{name}' at "
                      f"({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})", flush=True)
            if prim is False:
                continue
            color = tuple(spec.get("color") or (1.0, 1.0, 1.0))
            if self._light_color.get(name) != color:
                prim.GetColorAttr().Set(Gf.Vec3f(*[float(c) for c in color]))
                self._light_color[name] = color

    #: How a searing face is drawn between raw and done. The ramp runs on the COOKED
    #: material (the vendor's grill-marked T_<Class>_BC002/N002/ORM002 set), not on a tint
    #: of the raw one: measured over the disc of each texture, raw albedo is linear
    #: (0.60, 0.095, 0.10) and cooked (0.31, 0.136, 0.075) -- the raw is so much redder
    #: that no multiplicative tint of it can reach the cooked colour (it would need a
    #: green gain of 1.4), which is why the first version's brown tint never read as
    #: cooked. So: below _SEAR_SWITCH the raw material darkens slightly; from there the
    #: face is bound to the cooked material with a tint that starts reddish and walks to
    #: white, i.e. to exactly what the cooked asset looks like, at sear 1.0. The start is
    #: NOT the channel-wise raw/cooked ratio (1.93, 0.70, 1.33): that gain on blue put a
    #: magenta cast on the cooked grain for most of the ramp (measured on the peeks). A
    #: hue-neutral red push keeps the mid-ramp a redder brown instead.
    _SEAR_SWITCH = 0.12
    _SEAR_RAW_TINT = (1.35, 0.90, 0.85)
    _SEAR_PRE_TINT = (0.85, 0.80, 0.80)
    _SEAR_DONE = 0.995

    def _make_face_materials(self, obj_name, mesh, root_path, z):
        """Split a cloth mesh into its top and bottom faces and give each its own copy of
        the vendor material, so `update_appearance` can sear one side. Returns
        {face: {"subset", "raw", "cooked", "bound", "tint_raw", "tint_cooked"}} or None if
        the vendor material is not the OmniPBR shape every restaurant asset uses.

        The copies are authored on the spawned prim (a cloth is never instanceable, its
        points are written every frame), not on the vendor layer, so nothing here can
        reach the file on disk."""
        import os, re
        from pxr import Sdf, UsdGeom, UsdShade, Vt
        import numpy as _np
        if os.environ.get("BH_SEAR_FACES", "1") in ("0", "false", "no"):
            return None
        bound = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        src = next((UsdShade.Shader(c) for c in bound.GetPrim().GetChildren()
                    if c.IsA(UsdShade.Shader)), None) if bound else None
        if src is None or not src.GetSourceAsset("mdl"):
            print(f"[isaac_renderer] {obj_name}: no OmniPBR material bound; faces will not sear", flush=True)
            return None
        stage = self._stage
        face_top = _np.asarray(z["face_top"], dtype=bool)

        def clone(name, texture_set):
            mat = UsdShade.Material.Define(stage, f"{root_path}/SearLooks/{name}")
            sh = UsdShade.Shader.Define(stage, f"{root_path}/SearLooks/{name}/Shader")
            sh.SetSourceAsset(src.GetSourceAsset("mdl"), "mdl")
            sh.SetSourceAssetSubIdentifier(src.GetSourceAssetSubIdentifier("mdl"), "mdl")
            for inp in src.GetInputs():
                v = inp.Get()
                if isinstance(v, Sdf.AssetPath):
                    path = v.resolvedPath or v.path
                    if texture_set != "001":
                        cand = re.sub(r"001(\.[A-Za-z0-9]+)$", texture_set + r"\1", path)
                        if os.path.exists(cand):
                            path = cand
                    v = Sdf.AssetPath(path)
                if v is not None:
                    sh.CreateInput(inp.GetBaseName(), inp.GetTypeName()).Set(v)
            out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(out)
            mat.CreateDisplacementOutput("mdl").ConnectToSource(out)
            mat.CreateVolumeOutput("mdl").ConnectToSource(out)
            return mat, sh

        faces = {}
        for face, sel in (("top", face_top), ("bottom", ~face_top)):
            idx = Vt.IntArray([int(i) for i in _np.flatnonzero(sel)])
            subset = UsdGeom.Subset.CreateGeomSubset(
                UsdGeom.Imageable(mesh), f"sear_{face}", UsdGeom.Tokens.face, idx,
                UsdShade.Tokens.materialBind)
            raw, sh_raw = clone(f"M_raw_{face}", "001")
            cooked, sh_cooked = clone(f"M_cooked_{face}", "002")   # per face: each ramps on its own
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(raw)
            faces[face] = {"subset": subset.GetPrim(), "raw": raw, "cooked": cooked, "bound": "raw",
                           "tint_raw": sh_raw.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f),
                           "tint_cooked": sh_cooked.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f)}
        print(f"[isaac_renderer] {obj_name}: sear faces top/bottom "
              f"{int(face_top.sum())}/{int((~face_top).sum())}, 4 materials", flush=True)
        return faces

    def update_appearance(self, appearance: dict) -> None:
        """Draw what the world rules say each body looks like this frame. Today that is
        one thing: {body: {"faces": {"top": s, "bottom": s}}} -- how seared each face of a
        cloth-skinned patty is, 0 raw .. 1 done -- from FlipManager.appearance through the
        same `info` the lights ride. Only changes are written; a face past _SEAR_DONE is
        left alone. See _SEAR_SWITCH for the two-stage ramp."""
        if not appearance:
            return
        try:
            from pxr import Gf, UsdShade
        except Exception:
            return
        for name, spec in appearance.items():
            skin = self._cloth_skins.get(name)
            faces = skin.get("faces") if skin else None
            if not faces:
                continue
            for face, s in (spec.get("faces") or {}).items():
                f = faces.get(face)
                if f is None:
                    continue
                s = min(1.0, max(0.0, float(s)))
                last = self._appearance_last.get((name, face))
                # A finished face is not re-authored every frame, but it MUST still be
                # redrawn when the value falls -- `reset` zeroes FlipManager's sear and a
                # one-way guard left the patty rendered cooked for the next episode.
                if last is not None and ((last >= self._SEAR_DONE and s >= self._SEAR_DONE)
                                         or abs(s - last) < 0.01):
                    continue
                if s < self._SEAR_SWITCH:
                    if f["bound"] != "raw":
                        UsdShade.MaterialBindingAPI(f["subset"]).Bind(f["raw"])
                        f["bound"] = "raw"
                    t = s / self._SEAR_SWITCH
                    f["tint_raw"].Set(Gf.Vec3f(*[float(1.0 + (c - 1.0) * t) for c in self._SEAR_PRE_TINT]))
                else:
                    if f["bound"] != "cooked":
                        UsdShade.MaterialBindingAPI(f["subset"]).Bind(f["cooked"])
                        f["bound"] = "cooked"
                    t = (s - self._SEAR_SWITCH) / (1.0 - self._SEAR_SWITCH)
                    # Front-loaded: a multiplicative tint walking (1.93, 0.70, 1.33) -> white
                    # linearly keeps the red gain above 1.4 for half the ramp, and the
                    # patty reads pink until the last quarter (measured on the peeks).
                    # 1 - (1 - t)^2.5 puts most of the colour change in the first half.
                    t = 1.0 - (1.0 - t) ** 2.5
                    f["tint_cooked"].Set(Gf.Vec3f(*[float(c + (1.0 - c) * t) for c in self._SEAR_RAW_TINT]))
                self._appearance_last[(name, face)] = s

    def reset_appearance(self) -> None:
        """Reset cooked materials between trials."""
        self.update_appearance({name: {"faces": {face: 0.0 for face in (skin.get("faces") or {})}}
                                for name, skin in self._cloth_skins.items()})

    def reset_flow(self) -> float:
        """Restore the Flow configuration for a new rollout."""
        from pxr import Usd
        from behavior_humanoid.recording.flow_recording import restore_config

        if not hasattr(self, "_default_flow_config"):
            self._default_flow_config = capture_config(
                self._stage, self._objs, self.sim.get_rendering_dt(), self.FLOW_DECAY_S)
        self._flow_replay_time = 0.0
        self.reset_flames()
        for body in self._objs:
            root = self._flow_root(body)
            if root:
                root.SetActive(True)
        if self._default_flow_config:
            restore_config(self._stage, self._default_flow_config)
        defaults = self._default_flow_config or {}
        self._flow_replay_decay = float(defaults.get("decay_s", self.FLOW_DECAY_S))
        if not math.isfinite(self._flow_replay_decay) or self._flow_replay_decay < 0:
            raise ValueError("Invalid Flow decay duration")
        self._flow_replay_sims = []
        rates = []
        for path in self._objs.values():
            for prim in Usd.PrimRange(self._stage.GetPrimAtPath(path)):
                if str(prim.GetTypeName()) == "FlowSimulate":
                    self._flow_replay_sims.append(prim)
                    rate = float(prim.GetAttribute("stepsPerSecond").Get())
                    if not math.isfinite(rate) or rate <= 0:
                        raise ValueError("Invalid Flow solver rate")
                    rates.append(rate)
                if str(prim.GetName()).startswith("burner_"):
                    enabled = prim.GetAttribute("enabled")
                    if enabled:
                        enabled.Set(False)
        self._burner_prims.clear()
        self._burner_state.clear()
        self._flow_gated = None
        self._flow_dark_at = None
        self._flow_awake = True
        self._flow_replay_step_flags = None
        return 1.0 / max(rates, default=50.0)

    def render_flow_frame(self, burners, dt):
        """Render with Flow advanced by dt, or frozen for a repeated observation.

        Rollouts use bounded solver steps and track residual decay in simulation time.
        """
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Invalid Flow step duration")
        self.update_burners(burners)
        self._flow_replay_time += dt
        self._gate_flow_when_dark()
        advancing = dt > 0 and self._flow_awake
        flags = (advancing, self._flow_awake)
        if flags != self._flow_replay_step_flags:
            for prim in self._flow_replay_sims:
                for name, value in (
                    ("forceSimulate", advancing),
                    ("simulateWhenPaused", False),
                    ("enableVariableTimeStep", False),
                    ("forceDisableCoreSimulation", not advancing),
                    ("forceDisableEmitters", not advancing),
                ):
                    prim.GetAttribute(name).Set(value)
            for prim in self._flow_gated_prims():
                if prim.GetTypeName() == "FlowEmitterBox":
                    prim.GetAttribute("enabled").Set(advancing)
            self._flow_replay_step_flags = flags
        if dt > 0:
            # Flow is forced to run while Isaac's player is paused. Set the fixed
            # solver step as well as Kit's update interval; changing only the
            # latter would still leave Flow using its asset's default 1/60 step.
            for prim in self._flow_replay_sims:
                prim.GetAttribute("stepsPerSecond").Set(1.0 / dt)
                prim.GetAttribute("maxStepsPerSimulate").Set(1)
            self.sim.set_simulation_dt(rendering_dt=dt)
        # A duplicate still renders the restored robot/camera, but neither clears
        # nor evolves the volume. The next positive step re-enables simulation.
        return self.render_eyes()

    def update_burners(self, burners: dict, *, clear_when_dark: bool = False) -> None:
        """Light the hob rings the physics node says are lit.

        `{body name: [lit, ...]}`, in the asset's own burner order -- the same shape and
        the same contract as `update_lights`: the rule lives in HeatManager, which knows
        which knob is turned, and this end only draws. Nothing here reads a joint.

        The stove USD contains the emitters. Write `enabled` only when a burner
        changes state to avoid a USD change notice for every ring on every frame.
        """
        if clear_when_dark:
            # This resets DLSS for the WHOLE image. Do it only on an actual
            # ignition/extinction edge: resetting every frame prevents temporal
            # denoising from converging, even in recordings with no fire at all.
            changed = any(
                self._burner_state.get(body, (False,) * len(lit))
                != tuple(bool(v) for v in lit)
                for body, lit in (burners or {}).items()
            )
            self._reset_flame_render_history(changed)
            # A paused Flow grid can retain its last visible flame after its
            # emitters stop. Deactivate unlit rigs and recreate them on ignition.
            for body, lit in (burners or {}).items():
                root = self._flow_root(body)
                if root and root.IsActive() != any(lit):
                    root.SetActive(any(lit))
                    self._burner_prims.pop(body, None)
                    self._burner_state.pop(body, None)
                    self._flow_gated = None
        for body, lit in (burners or {}).items():
            if clear_when_dark:
                flow = self._flow_root(body)
                if flow and not flow.IsActive():
                    self._burner_state[body] = tuple(bool(v) for v in lit)
                    continue
            prims = self._burner_prims.get(body)
            if prims is None:
                root = self._objs.get(body)
                if root is None:
                    self._burner_prims[body] = ()
                    continue
                # The vendor USD is referenced under `<root>/visual` (see _spawn_objects),
                # so everything the asset authored lands one level down from the object's
                # own prim. Both are tried because that is a fact about the spawner, not
                # about the asset, and the asset half of this should keep working if the
                # spawner ever references at the root.
                prims = []
                for i in range(len(lit)):
                    prim = None
                    for base in (f"{root}/visual/flow", f"{root}/flow"):
                        got = self._stage.GetPrimAtPath(f"{base}/burner_{i}")
                        if got and got.IsValid():
                            prim = got
                            break
                    prims.append(prim)
                if not any(p is not None for p in prims):
                    print(f"[isaac_renderer] {body} reports {len(lit)} burners but its USD "
                          "has no burner_N prims under visual/flow or flow. "
                          "Check the stove asset.", flush=True)
                self._burner_prims[body] = prims = tuple(prims)
            was = self._burner_state.get(body)
            if was == tuple(bool(v) for v in lit):
                continue
            self._burner_state[body] = tuple(bool(v) for v in lit)
            for prim, on in zip(prims, lit):
                if prim is not None:
                    prim.GetAttribute("enabled").Set(bool(on))
        self._gate_flow_when_dark()

    def _flow_root(self, body):
        root = self._objs.get(body)
        if root:
            for rel in ("visual/flow", "flow"):
                prim = self._stage.GetPrimAtPath(f"{root}/{rel}")
                if prim and prim.IsValid():
                    return prim
        return None

    @staticmethod
    def _reset_rig_render_history(reset: bool = True) -> None:
        """Drop both temporal caches that still hold the PREVIOUS lighting look's colour.

        Reset both caches on the same frame as the brightness or colour change.
        Turn both keys off after one render to preserve history for unrelated surfaces.

        The refill advances on `sim.render()` alone.
        A caller that minds the dark first second can therefore hide it behind the reset it
        is already waiting on, by rendering throwaway frames after `update_lights` and
        before the first frame it keeps.

        Scene lights that are NOT the rig -- hob rings, the fridge cavity lamps -- take the
        other branch of `update_lights` and get no pulse. Do not add one without measuring:
        a pulse is global, and darkening the whole frame to settle one small local lamp is
        very likely the worse trade.
        """
        import carb.settings
        settings = carb.settings.get_settings()
        for key in ("/rtx-transient/post/dlss/forceParamReset",
                    "/rtx/pathtracing/cached/forceReset"):
            settings.set_bool(key, reset)

    @staticmethod
    def _reset_flame_render_history(reset: bool = True) -> None:
        # With a stationary camera, DLSS can retain an extinguished flame.
        # Pulse the reset on flame transitions, then explicitly turn it off:
        # leaving it enabled also destroys history for unrelated scene surfaces.
        import carb.settings
        carb.settings.get_settings().set_bool(
            "/rtx-transient/post/dlss/forceParamReset", reset)

    def reset_flames(self) -> None:
        """Reset Flow rigs between trials in a shared Kit session."""
        changed = False
        for body in self._objs:
            root = self._flow_root(body)
            if root and root.IsActive():
                root.SetActive(False)
                changed = True
        self._burner_prims.clear()
        self._burner_state.clear()
        self._flow_gated = None
        self._flow_awake = True
        self._flow_dark_at = None
        self._gate_flow_when_dark()
        if changed:
            self._reset_flame_render_history()
            # Let Flow consume removal before a first-frame ignition reactivates
            # the rig. No physics is stepped and no output frame is written.
            try:
                self.sim.render()
            finally:
                self._reset_flame_render_history(False)
        else:
            self._reset_flame_render_history(False)

    #: Flow takes about two seconds to decay. Keep the grid running a little
    #: longer so the last flame fades out before the simulation pauses.
    FLOW_DECAY_S = 2.5

    def _gate_flow_when_dark(self) -> None:
        """Stop paying for Flow while every ring is off.

        Two things run whether or not anything is lit, and neither means anything with no
        flame in the grid: `forceSimulate`, which advances the stove's grid every frame
        (because `SimulationContext.render()` turns the player off), and the pot's
        `flow_blocker`, an always-on emitter that writes its
        volume into BOTH layers every step.

        Cheap because it is edge-triggered like the rings above: a knob turn is rare and
        the state is remembered, so a steady scene writes nothing.
        """
        any_lit = any(any(st) for st in self._burner_state.values())
        replay_time = getattr(self, "_flow_replay_time", None)
        now = time.monotonic() if replay_time is None else replay_time
        decay_s = getattr(self, "_flow_replay_decay", self.FLOW_DECAY_S)
        # A LAST RING GOING OUT IS NOT THE END OF THE FLAME. The emitters stop feeding the
        # grid on that tick, but the fuel already in it takes ~2 s to burn down -- and
        # freezing the grid on the same tick keeps that fuel rendered forever, so the
        # flame does not die down, it STOPS, mid-flame, and sits there. Reported as
        # "关掉火，火没有变小然后消失". So the falling edge starts a clock instead, and the
        # grid keeps advancing (unfed) until the fuel is gone. The rising edge cancels it,
        # which is what makes re-lighting instant.
        if not any_lit and self._flow_awake:
            if self._flow_dark_at is None:
                self._flow_dark_at = now
            if now - self._flow_dark_at < decay_s:
                return                       # still burning down; leave it simulating
        elif any_lit:
            self._flow_dark_at = None
        if any_lit == self._flow_awake:
            return
        self._flow_awake = any_lit
        from pxr import Sdf
        for prim in self._flow_gated_prims():
            attr = prim.GetAttribute("enabled" if prim.GetTypeName() == "FlowEmitterBox"
                                     else "forceSimulate")
            if not (attr and attr.IsValid()):
                attr = prim.CreateAttribute(
                    "enabled" if prim.GetTypeName() == "FlowEmitterBox" else "forceSimulate",
                    Sdf.ValueTypeNames.Bool, False)
            attr.Set(bool(any_lit))

    def _flow_gated_prims(self):
        """`flowSimulate` on every stove and `flow_blocker` on every vessel, found once."""
        if self._flow_gated is None:
            found = []
            for name, root in self._objs.items():
                for rel in ("visual/flow/flowSimulate", "flow/flowSimulate",
                            "visual/flow_blocker", "flow_blocker"):
                    prim = self._stage.GetPrimAtPath(f"{root}/{rel}")
                    if prim and prim.IsValid():
                        found.append(prim)
            self._flow_gated = tuple(found)
            print(f"[isaac_renderer] {len(found)} Flow prims gated on the burners",
                  flush=True)
        return self._flow_gated

    def set_rest_poses(self, rest: dict) -> None:
        """World poses at qpos0, from the physics node. See _pose_parts for what they fix."""
        self._rest = rest or {}
        print(f"[isaac_renderer] rest poses for {len(self._rest)} bodies", flush=True)

    def _prime_ops(self, paths) -> None:
        """Author xform ops for every path that has not been written yet.

        Separated from the value writes so those can run inside an Sdf.ChangeBlock. USD
        forbids creating structure or traversing inside a block, and _xform_ops does
        exactly that on first sight of a prim — ClearXformOpOrder, AddTranslateOp,
        AddOrientOp. Doing it as an explicit pass makes the block's precondition structural
        rather than "it is not the first frame": a variant spawned mid-run brings cold
        prims with it, and this pass warms them before the block opens.
        """
        for path in paths:
            if path and path not in self._xform_cache:
                self._xform_ops(path)

    def _set_prim_pose(self, path, pos, quat_wxyz):
        ops = self._xform_ops(path)
        if not ops:
            return
        Gf = self._Gf
        t, o, dbl = ops
        q = quat_wxyz
        t.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
        if dbl:
            o.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))
        else:
            o.Set(Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))))

    # ---- per-frame mirroring -------------------------------------------------
    #: Anchor used until rest poses make the real one computable. Worse (see above), but a
    #: shell carried by the head is still a shell drawn at the right place at rest.

    def _pose_robot(self, links: dict) -> None:  # noqa: C901 - two passes, see _prime_ops
        """Place the robot's visual prims from MuJoCo's world poses.

        No kinematics, no joint angles, no PhysX — the same treatment the scene objects get.
        It replaced pushing joint angles into PhysX purely so PhysX would hand back link
        transforms MuJoCo had already computed.

        /World/G1 stays at identity and every link Xform is a flat sibling, so a link's
        world pose IS its local pose and goes straight on. Do NOT reintroduce a delta-from-
        rest here: the USD's rest frame is pelvis-relative, so a delta draws the whole robot
        at that frame's origin while the cameras track the real pose.
        """
        if not links:
            return
        # Pass 1: structure. Resolve every prim path and author its xform ops, outside any
        # block. Pass 2 then only sets values, which is what a ChangeBlock may contain.
        for name in links:
            if name not in self._link_prims:
                prim = self._stage.GetPrimAtPath(f"/World/G1/{name}")
                self._link_prims[name] = prim.GetPath().pathString if prim else ""
                if not self._link_prims[name] and name not in self._link_missing:
                    # Say so once, so a genuinely missing limb is not silent.
                    self._link_missing.add(name)
                    print(f"[isaac_renderer] link {name!r} has no prim under /World/G1 — "
                          f"not drawn separately", flush=True)
        self._prime_ops(self._link_prims.values())
        self._prime_ops(self._anchor_prims.values())

        # Pass 2: values only. One ObjectsChanged for ~51 prims instead of 51 of them.
        with self._Sdf.ChangeBlock():
            for name, path in self._anchor_prims.items():
                st = links.get(LINK_ANCHOR[name])
                if st is not None:
                    self._write_anchored(name, path, st)
            self._pose_robot_links(links)

    def _pose_robot_links(self, links: dict) -> None:
        for name, st in (links or {}).items():
            path = self._link_prims.get(name)
            if path:
                self._write_link(name, path, st)
            if name == ROOT_LINK:
                self._last_root = np.asarray(st["position"], dtype=np.float64)

    def _write_link(self, key, path, st) -> None:
        """One reported link: its world pose goes straight on.

        Skipped when it has not moved, as the object roots are. Physics holds the reset
        pose until the first action arrives, so at idle all 51 links are bitwise identical
        frame to frame — and USD raises a change notice even for a same-value Set, whose
        processing lands inside sim.render() rather than here.
        """
        pos, quat = st["position"], st["quaternion"]
        # Tuple key: _pose_last also holds scene-object names, and a link that happened to
        # share a name with an object would silently inherit its skip decision.
        key = ("link", key)
        prev = self._pose_last.get(key)
        if (not self._pose_always and prev is not None
                and all(abs(a - b) <= _POSE_EPS for a, b in zip(prev[0], pos))
                and all(abs(a - b) <= _POSE_EPS for a, b in zip(prev[1], quat))):
            return
        self._pose_last[key] = (tuple(pos), tuple(quat))
        self._set_prim_pose(path, pos, quat)
        self._pose_written += 1

    def _write_anchored(self, name, path, st) -> None:
        """A prim MuJoCo never reports, carried by a link it is rigidly fixed to.

        The offset is read once from what the vendor authored, for BOTH prims, so it is
        computed entirely inside the USD's own rest frame and never mixes frames:

            offset = authored(anchor)^-1 . authored(this)      (once)
            world  = W(anchor) . offset                        (every frame)
        """
        op, oq = self._anchor_off[name]
        wp, wq = st["position"], st["quaternion"]
        self._set_prim_pose(path, _vec_add(wp, _quat_rot(wq, op)), _quat_mul(wq, oq))
        self._pose_written += 1

    #: Receive-side trace (BH_ISAAC_TRACE_OBJ="name,name"): what this node holds for those
    #: bodies after each write_pose -- stream presence, prim path, xform-op cache state,
    #: visibility and the translate op actually authored -- next to the streamed position.
    _TRACE_OBJ = tuple(n for n in os.environ.get("BH_ISAAC_TRACE_OBJ", "").split(",") if n)
    #: BH_CUT_DEBUG=1: trace, without naming them, every body that FIRST shows up in
    #: obj_states after the first frame -- which is exactly a cut piece (or a variant
    #: switched in at a reset). Off by default; a few lines per piece.
    _CUT_DEBUG = os.environ.get("BH_CUT_DEBUG", "") not in ("", "0")
    _trace_seen: dict = {}
    _trace_baseline: set | None = None

    def _trace_objects(self, obj_states: dict) -> None:
        if not self._TRACE_OBJ and not self._CUT_DEBUG:
            return
        keys = set((obj_states or {}).keys())
        if self._CUT_DEBUG and self._trace_baseline is None:
            self._trace_baseline = keys              # what the episode started with
            print(f"[cut_debug] armed: {len(keys)} bodies in the first obj_states; any "
                  f"body that appears later is traced", flush=True)
        names = set(self._TRACE_OBJ)
        if self._CUT_DEBUG:
            names |= (keys - self._trace_baseline) | {n for n in self._trace_seen if n not in names}
        for name in sorted(names):
            st = (obj_states or {}).get(name)
            n = self._trace_seen.get(name, 0)
            if st is None and n == 0:
                continue                                  # not yet seen: quiet
            self._trace_seen[name] = n + 1
            if n == 0:
                path = self._objs.get(name)
                vis_prim = self._stage.GetPrimAtPath(f"{path}/visual") if path else None
                print(f"[cut_debug] FIRST ARRIVAL {name}: prim_path={path} "
                      f"spawned_at_boot={name in self._objs and name in self._dyn_all} "
                      f"unspawnable={name in self._unspawnable} "
                      f"xform_ops={'real' if self._xform_ops(path) else 'EMPTY ()' if path else 'n/a'} "
                      f"visual_instanceable={bool(vis_prim and vis_prim.IsInstanceable())} "
                      f"was_hidden={name not in self._visible}", flush=True)
            if n > 20 and n % 250:
                continue
            path = self._objs.get(name)
            cache = self._xform_cache.get(path) if path else None
            prim = self._stage.GetPrimAtPath(path) if path else None
            vis = self._UsdGeom.Imageable(prim).ComputeVisibility() if prim else "NOPRIM"
            tr = prim.GetAttribute("xformOp:translate").Get() if prim and prim.HasAttribute(
                "xformOp:translate") else None
            pos = st.get("position") if st else None
            recv = None if pos is None else [round(v, 4) for v in pos]
            auth = None if tr is None else [round(v, 4) for v in tr]
            same = "" if recv is None or auth is None else (
                "  MATCH" if max(abs(a - b) for a, b in zip(recv, auth)) < 1e-3 else "  MISMATCH")
            print(f"[cut_debug] #{n:4d} {name}: received={recv} authored={auth}{same} "
                  f"vis={vis} ops={'ok' if cache else repr(cache)}", flush=True)

    def write_pose(self, robot_links: dict, obj_states: dict) -> None:
        self.t_parts = 0.0
        self._pose_written = 0
        self._nparts_seen = self._nparts_written = 0
        # Select the visible variants before applying their poses.
        self._sync_variants((obj_states or {}).keys())
        self._pose_robot(robot_links)

        # Deliberately NOT wrapped in Sdf.ChangeBlock: _xform_ops authors op order on first
        # sight of a prim and _find_part_prim traverses the stage, and reading or creating
        # while a change block is open is exactly what USD says not to do. _pose_robot can
        # use one because its prims are a fixed set it primes up front; the object loop
        # meets new names whenever a variant spawns.
        for name, st in (obj_states or {}).items():
            path = self._objs.get(name)
            if path is None:
                continue
            if "position" in st:
                # Avoid rewriting unchanged transforms on every frame. Set
                # BH_ISAAC_POSE_ALWAYS=1 to force writes for comparison.
                pos = st["position"]
                quat = st.get("quaternion", (1.0, 0.0, 0.0, 0.0))
                prev = self._pose_last.get(name)
                if (self._pose_always or prev is None
                        or any(abs(a - b) > _POSE_EPS for a, b in zip(prev[0], pos))
                        or any(abs(a - b) > _POSE_EPS for a, b in zip(prev[1], quat))):
                    self._set_prim_pose(path, pos, quat)
                    self._pose_last[name] = (tuple(pos), tuple(quat))
                    self._pose_written += 1
            # The liquid effects are re-sized every frame, and their SIZE changes while
            # their pose does not -- a rising column stands still and grows -- so this
            # cannot sit inside the moved-since-last-frame guard above.
            if self._carries_scale(name):
                ch = tuple(st.get("linear_velocity") or ()) + \
                     tuple(st.get("angular_velocity") or ())
                # A parked effect body reports all zeros -- `_place` zeroes the joint on
                # its way to z = -100 m. A zero size is a degenerate transform, and the
                # prim is 100 m underground anyway, so keep the last real one.
                if len(ch) >= 6 and ch[-1] > 1e-6:
                    # The body's own orientation matters now: the top discs are turned
                    # back to horizontal by the tilt it carries, so a glass that rotates
                    # without changing size still needs re-shaping.
                    ch = ch + tuple(st.get("quaternion", (1.0, 0.0, 0.0, 0.0)))
                    prev = self._scale_last.get(name)
                    if prev is None or any(abs(a - b) > 1e-5 for a, b in zip(prev, ch)):
                        self._shape_effect(path, name, ch)
                        self._scale_last[name] = ch
            # else: a fixed-but-articulated body (a bolted-down fridge). It has no root pose
            # to send, and defaulting to the origin would teleport it there 50 times a
            # second. Its doors still move — that is what `parts` below is for.
            parts = st.get("parts")
            if parts:
                _tp = time.perf_counter()
                # A fixed body sends no root pose; its prim was placed once at spawn and
                # never moves, so the pose recorded then is still current.
                rp = st.get("position")
                root_pose = ((np.asarray(rp, dtype=np.float64),
                              np.asarray(st.get("quaternion", (1, 0, 0, 0)), dtype=np.float64))
                             if rp is not None
                             else self._static_pose.get(
                                 name, (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))))
                self._pose_parts(name, path, parts, root_pose)
                self.t_parts += time.perf_counter() - _tp

    def _authored_xform(self, path):
        """(translate, orient, authored?) as the VENDOR wrote them, before we touch the prim.

        Read before _xform_ops rewrites the op order. `authored?` says whether anything was
        actually written, which callers currently ignore — kept because "identity" and
        "nothing at all" are different facts about a prim and the distinction is cheap to
        report and expensive to recover once lost.

        Must be read before _xform_ops rewrites the op order, and it is the anchor the
        delta below is applied to. rotateXYZ counts: some vendor assets use it instead of
        an orient quat, and dropping it silently loses the part's authored rotation.
        """
        prim = self._stage.GetPrimAtPath(path)
        t = (0.0, 0.0, 0.0)
        q = (1.0, 0.0, 0.0, 0.0)
        seen = False
        if not prim:
            return t, q, seen
        a = prim.GetAttribute("xformOp:translate")
        if a and a.HasAuthoredValue():
            t = tuple(float(x) for x in a.Get())
            seen = True
        a = prim.GetAttribute("xformOp:orient")
        if a and a.HasAuthoredValue():
            seen = True
            v = a.Get()
            im = v.GetImaginary()
            q = (float(v.GetReal()), float(im[0]), float(im[1]), float(im[2]))
        else:
            a = prim.GetAttribute("xformOp:rotateXYZ")
            if a and a.HasAuthoredValue():
                seen = True
                rx, ry, rz = (np.radians(float(x)) for x in a.Get())
                cx, sx = np.cos(rx / 2), np.sin(rx / 2)
                cy, sy = np.cos(ry / 2), np.sin(ry / 2)
                cz, sz = np.cos(rz / 2), np.sin(rz / 2)
                q = (cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz,
                     cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz)
        return t, q, seen

    def _load_cloth_skin(self, obj_name: str, usd_path: str, root_path: str):
        """The deformation basis for a cloth object, or None if it is not one.

        Each cloth part corresponds to a vertex of the simulated sheet. When
        `<asset>_skin.npz` sits beside the USD, use it to deform the mesh points.
        Objects without this file keep the usual per-part transforms.
        """
        import os
        skin_path = os.path.splitext(usd_path)[0] + "_skin.npz"
        if not os.path.exists(skin_path):
            return None            # not a cloth; the overwhelmingly common case
        import numpy as _np
        z = _np.load(skin_path, allow_pickle=True)
        mesh = None
        for prim in self._stage.Traverse():
            if prim.GetTypeName() == "Mesh" and str(prim.GetPath()).startswith(root_path):
                mesh = prim
                break
        if mesh is None:
            print(f"[isaac_renderer] WARNING: {obj_name} has a cloth skin but no Mesh prim "
                  f"under {root_path} — it will not deform", flush=True)
            return None
        from pxr import UsdGeom, Vt
        # Pinned vertices never arrive on the parts channel; they are welded into the
        # parent body and their body-frame displacement is zero by construction.
        pinned = z["pinned"] if "pinned" in z.files else _np.zeros(len(z["parts"]), bool)
        # Keyed on the ASSET-level name, matched by suffix. Scene assembly prefixes every
        # body with its instance ("towel_p00_1" arrives as "towel_1_towel_p00_1"),
        # and the sidecar is written from the asset in isolation, so equality matched
        # nothing and the towel drew rigid while every rate line stayed green.
        order = {str(n): i for i, n in enumerate(z["parts"]) if not pinned[i]}
        Wf = z["W"].astype(_np.float64)
        print(f"[isaac_renderer] {obj_name}: cloth skin, {z['W'].shape[0]} points driven by "
              f"{z['W'].shape[1]} vertices", flush=True)
        # Per-driver FRAMES from the lattice. A flex vertex is a point mass: the physics
        # streams its position and an identity quaternion, so the rotational blend below
        # has nothing to blend and the translation path keeps every render point's offset
        # from the sheet -- the patty's +-9 mm of thickness -- pinned to world z. Measured
        # on the real 202-point mesh: after a 180 deg physics flip the original top face
        # was still at +9 mm (a flip puts it at -9), and a 90 deg carry drew the thickness
        # smeared along world z. With the lattice triangles in the sidecar each driver gets
        # a rotation from its 1-ring every frame (Kabsch, _frames_from_neighbours), and the
        # mesh turns over with the sheet.
        nbrs = None
        if "tris" in z.files:
            tris = z["tris"].astype(_np.intp)
            ring = [set() for _ in range(Wf.shape[1])]
            for a, b, c in tris:
                ring[a].update((b, c)); ring[b].update((a, c)); ring[c].update((a, b))
            k = max(len(r) for r in ring)
            idx = _np.zeros((len(ring), k), dtype=_np.intp)
            mask = _np.zeros((len(ring), k), dtype=_np.float64)
            for i, r in enumerate(ring):
                idx[i, :len(r)] = sorted(r); mask[i, :len(r)] = 1.0
            nbrs = (idx, mask)
        faces = self._make_face_materials(obj_name, mesh, root_path, z) if "face_top" in z.files else None
        # Collider band for flex sheets (see _cloth_band_clamp); absent for every other cloth.
        clamp = None
        if "clamp_radius" in z.files:
            tris = z["clamp_tris"].astype(_np.intp)
            cand = z["clamp_cand"].astype(_np.intp)
            clamp = {"radius": float(z["clamp_radius"]),
                     "own": tris[z["clamp_tri"].astype(_np.intp)],
                     "bary": z["clamp_bary"].astype(_np.float64),
                     "cand": tris[_np.where(cand >= 0, cand, 0)],
                     "valid": cand >= 0}
            # Half the drawn thickness: how far a face sits off its image on the sheet at
            # rest. The finger push-out moves a whole column by what its nearer face needs.
            _b0 = _np.einsum("nk,nkd->nd", clamp["bary"], z["cloth_rest"][clamp["own"]])
            clamp["half"] = float(_np.linalg.norm(z["rest"] - _b0, axis=1).max())
            print(f"[isaac_renderer] {obj_name}: render points clamped inside the collider "
                  f"(radius {clamp['radius']*1000:.1f} mm)", flush=True)
        return {"W": z["W"].astype(_np.float32), "rest": z["rest"].astype(_np.float32),
                "nbrs": nbrs, "faces": faces, "clamp": clamp,
                "cloth_rest": z["cloth_rest"].astype(_np.float32), "order": order,
                # part name (instance-prefixed) -> driver index, filled on first sight
                "lookup": {},
                "q0": (z["cloth_rest_quat"].astype(_np.float64)
                       if "cloth_rest_quat" in z.files else None),
                "slots": _skin_slots(Wf),
                # Seeded with the REST orientations, not identity: a driver that has not
                # reported yet must contribute no rotation, and that is q0, not 1,0,0,0.
                # The pinned root never reports at all and stays here forever.
                "qbuf": (z["cloth_rest_quat"].astype(_np.float64).copy()
                         if "cloth_rest_quat" in z.files
                         else _np.tile(_np.array([1.0, 0.0, 0.0, 0.0]), (Wf.shape[1], 1))),
                # The PATH, not a live attribute: a Usd.Attribute does not survive its
                # prim being replaced, and both instancing and a variant respawn do that.
                # Resolved per frame, re-resolved when it dies.
                "mesh_path": str(mesh.GetPath()), "points": None,
                "UsdGeom": UsdGeom, "Vt": Vt,
                # Seeded with the rest pose, so a pinned vertex sits at zero
                # displacement instead of collapsing the mesh toward the origin.
                "buf": z["cloth_rest"].astype(_np.float32).copy()}

    def _deform_cloth(self, skin, parts: dict, root_pose) -> bool:
        """Drive the render mesh from the cloth vertices. True if it wrote anything.

        Vertices arrive as WORLD positions on the same `parts` channel a fridge door uses,
        so they cost nothing extra to transport. They are expressed in the object's own
        frame before skinning, which is what lets the towel be carried and turned without
        the deformation inheriting the carry.

        Written as a DISPLACEMENT on the vendor points rather than as positions: the sheet
        is 15 vertices and the mesh is 2796, so replacing the points outright would flatten
        away the towel's thickness and stitching.
        """
        rp, rq = root_pose
        rq_inv = _quat_conj(rq)
        order, buf, lookup = skin["order"], skin["buf"], skin["lookup"]
        q0, qbuf = skin["q0"], skin["qbuf"]
        seen = 0
        for part_name, pst in parts.items():
            # Resolved once per name, not per frame. Scene assembly prefixes every body
            # with its instance, so the direct lookup ALWAYS misses and the suffix scan
            # runs over every driver: at 169 drivers that is ~14k endswith() calls per
            # frame at 50 Hz, for an answer that never changes.
            i = lookup.get(part_name, _MISS)
            if i is _MISS:
                i = order.get(part_name)
                if i is None:
                    i = next((j for n, j in order.items()
                              if part_name.endswith(n)), None)   # instance-prefixed
                lookup[part_name] = i
            if i is None:
                if _CLOTH_AUDIT:
                    skin.setdefault("audit_unresolved", set()).add(str(part_name))
                continue
            pos = pst.get("position")
            if pos is None:
                continue
            if _CLOTH_AUDIT:
                skin.setdefault("audit_seen", set()).add(int(i))
            d = (pos[0] - rp[0], pos[1] - rp[1], pos[2] - rp[2])
            buf[i] = _quat_rot(rq_inv, d)
            q = pst.get("quaternion")
            if q is not None and qbuf is not None:
                qbuf[i] = _quat_mul(rq_inv, q)
            seen += 1
        # `parts` carries only the drivers that MOVED, so a settled towel sends none and a
        # wiped one sends the two or three near the hand. That is not a partial frame to be
        # rejected: `buf` persists, it is seeded with the asset's rest pose, and the
        # segments spawn at that same qpos0 — so a driver that never reports is a driver
        # still at rest, and its entry is already right. Requiring all of them instead left
        # the mesh rigid for the whole episode, since a far corner never crosses the
        # threshold. Omission is safe in the OBJECT frame too: a part is dropped only when
        # it did not move in WORLD, and while the root is still those agree; a moving root
        # drags every child past the threshold, so a carry always arrives complete.
        if _CLOTH_AUDIT:
            # A driver that never resolves keeps its REST entry in `buf` for the whole
            # episode while its neighbours move, which draws as one corner of the sheet
            # frozen out of shape -- the failure this audit exists to catch. Note that a
            # LOW per-frame count is normal and not reported: `parts` carries only the
            # drivers that moved, so a settled sheet legitimately sends none.
            skin["audit_frames"] = skin.get("audit_frames", 0) + 1
            if skin["audit_frames"] % _CLOTH_AUDIT == 0:
                total = len(order)
                ever = len(skin.get("audit_seen", ()))
                missing = sorted(set(order.values()) - skin.get("audit_seen", set()))
                bad = skin.get("audit_unresolved", ())
                print(f"[isaac_renderer] cloth driver audit after "
                      f"{skin['audit_frames']} deformed frames: {ever}/{total} drivers "
                      f"ever updated" + (f", NEVER updated: {missing}" if missing else "")
                      + (f", unresolved names: {sorted(bad)[:4]}" if bad else ""),
                      flush=True)
        if seen == 0:
            return False
        nbrs = skin.get("nbrs")
        if q0 is None and nbrs is None:
            pts = skin["rest"] + skin["W"] @ (buf - skin["cloth_rest"])
        elif q0 is None:
            # Point-mass drivers: rotation per driver from how its lattice 1-ring moved.
            rest, cr = skin["rest"], skin["cloth_rest"]
            sidx, sw = skin["slots"]
            rot = _frames_from_neighbours(buf.astype(np.float64), cr.astype(np.float64), *nbrs)
            pts = np.zeros_like(rest)
            for j in range(sidx.shape[1]):
                k = sidx[:, j]
                pts += sw[:, j, None] * (np.einsum("nij,nj->ni", rot[k], rest - cr[k])
                                         + buf[k])
        else:
            # Linear blend skinning with the drivers' ROTATIONS, not just their positions.
            # A cell that turns in place moves its origin barely at all, so a translation
            # blend renders a gathering sheet as a shrinking one -- measured at 0.938x
            # edge length when the towel hangs, i.e. it deflates by 6% instead of pleating.
            rest, cr = skin["rest"], skin["cloth_rest"]
            sidx, sw = skin["slots"]
            # Relative rotation for every driver at once: q_now * conj(q_rest).
            c = q0 * np.array([1.0, -1.0, -1.0, -1.0])
            w1, x1, y1, z1 = qbuf.T
            w2, x2, y2, z2 = c.T
            w0 = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
            x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
            y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
            z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
            rot = np.empty((len(w0), 3, 3))
            rot[:, 0, 0] = 1 - 2 * (y * y + z * z); rot[:, 0, 1] = 2 * (x * y - z * w0)
            rot[:, 0, 2] = 2 * (x * z + y * w0);    rot[:, 1, 0] = 2 * (x * y + z * w0)
            rot[:, 1, 1] = 1 - 2 * (x * x + z * z); rot[:, 1, 2] = 2 * (y * z - x * w0)
            rot[:, 2, 0] = 2 * (x * z - y * w0);    rot[:, 2, 1] = 2 * (y * z + x * w0)
            rot[:, 2, 2] = 1 - 2 * (x * x + y * y)
            pts = np.zeros_like(rest)
            for j in range(sidx.shape[1]):
                k = sidx[:, j]
                pts += sw[:, j, None] * (np.einsum("nij,nj->ni", rot[k], rest - cr[k])
                                         + buf[k])
        if skin.get("clamp") is not None:
            cur = buf.astype(np.float64)
            pts = _cloth_band_clamp(pts, cur, skin["clamp"])
        attr = skin["points"]
        if attr is None or not attr.GetPrim().IsValid():
            prim = self._stage.GetPrimAtPath(skin["mesh_path"])
            if not prim or not prim.IsValid():
                return False
            attr = skin["UsdGeom"].Mesh(prim).GetPointsAttr()
            skin["points"] = attr
        attr.Set(skin["Vt"].Vec3fArray.FromNumpy(pts))
        return True

    def _pose_parts(self, obj_name: str, root_path: str, parts: dict, root_pose) -> None:
        """Move an object's articulated sub-parts — fridge doors, cart wheels.

        The two halves anchor the same door differently, which is the whole difficulty:
        MuJoCo reports the part's WORLD pose about its own body frame (origin at the hinge),
        while the vendor USD places it in the OBJECT's frame with its own convention.
        Writing that world pose straight on throws the door metres away. (The robot's links
        are the opposite case — there the USD frames ARE the MJCF body frames.)

        So: never an absolute pose. Record the part's pose relative to the object root once,
        then each frame apply only the CHANGE since, on top of the vendor's transform.
        A door that has not moved gets its authored transform back unchanged, and we never
        have to know where the hinge is.
        """
        skin = self._cloth_skins.get(obj_name)
        if skin is not None:
            if self._deform_cloth(skin, parts, root_pose):
                self._nparts_written += len(skin["order"])
            return
        rp, rq = root_pose
        rq_inv = _quat_conj(rq)
        for part_name, pst in parts.items():
            key = (obj_name, part_name)
            prim_path = self._part_paths.get(key)
            if prim_path is None:
                prim_path = self._find_part_prim(root_path, obj_name, part_name)
                self._part_paths[key] = prim_path or ""
                if not prim_path and part_name not in self._unposable_parts:
                    # Once per part, not per frame. Silence here would look exactly like a
                    # working fridge whose doors happen never to move.
                    self._unposable_parts.add(part_name)
                    print(f"[isaac_renderer] WARNING: no prim for part {part_name!r} under "
                          f"{root_path} — it will stay at its authored pose", flush=True)
            if not prim_path:
                continue
            # Skip parts that have not moved, exactly as the root poses do.
            # The delta posing below is what makes skipping safe: a prim that is not
            # rewritten keeps the transform it was last given.
            self._nparts_seen += 1
            pos, quat = pst.get("position"), pst.get("quaternion")
            prev = self._part_last.get(key)
            if (prev is not None and not self._pose_always
                    and all(abs(a - b) <= _POSE_EPS for a, b in zip(prev[0], pos or ()))
                    and all(abs(a - b) <= _POSE_EPS for a, b in zip(prev[1], quat or ()))):
                continue
            wp = pos if pos is not None else (0.0, 0.0, 0.0)
            wq = quat if quat is not None else (1.0, 0.0, 0.0, 0.0)
            # Part pose expressed in the object root's frame — the same frame the prim's
            # local transform lives in, so the delta below composes directly.
            rel_p = _quat_rot(rq_inv, _vec_sub(wp, rp))
            rel_q = _quat_mul(rq_inv, wq)
            ref = self._part_ref.get(key)
            if ref is None:
                t_a, q_a, _seen = self._authored_xform(prim_path)
                # Rest comes from qpos0, the configuration the vendor authored the asset
                # in — NOT from this first message, which arrives after the task's initial
                # conditions and would make a seeded-open door read as "rest" and render
                # closed for the whole episode. Falls back to the first frame only if the
                # physics node sent no snapshot, which is the old, wrong-for-seeded-tasks
                # behaviour and is announced when it happens.
                r_part, r_root = self._rest.get(part_name), self._rest.get(obj_name)
                if r_part is not None and r_root is not None:
                    r_qi = _quat_conj(r_root["quaternion"])
                    p0 = _quat_rot(r_qi, _vec_sub(r_part["position"],
                                                  r_root["position"]))
                    q0 = _quat_mul(r_qi, r_part["quaternion"])
                elif self._expects_rest and not self._rest:
                    continue
                else:
                    if key not in self._rest_missing:
                        self._rest_missing.add(key)
                        print(f"[isaac_renderer] no qpos0 rest for {part_name!r} — "
                              f"anchoring it on its first reported pose", flush=True)
                    p0, q0 = tuple(rel_p), tuple(rel_q)
                ref = (p0, q0, tuple(t_a), tuple(q_a),
                       self._parent_chain(prim_path, root_path))
                self._part_ref[key] = ref
            p0, q0, t_auth, q_auth, chain = ref
            # Motion since rest, in the root frame: M = rel * rel0^-1.
            m_q = _quat_mul(rel_q, _quat_conj(q0))
            m_p = _vec_sub(rel_p, _quat_rot(m_q, p0))
            if chain is not None:
                # M is measured in the object root's frame but written into the prim's
                # local transform, which lives in its PARENT's frame. Conjugate it across
                # the authored prims in between: M' = P^-1 . M . P (see _parent_chain).
                c_p, c_q = chain
                c_qi = _quat_conj(c_q)
                m_p = _quat_rot(c_qi, _vec_sub(_vec_add(_quat_rot(m_q, c_p), m_p), c_p))
                m_q = _quat_mul(c_qi, _quat_mul(m_q, c_q))
            self._set_prim_pose(prim_path, _vec_add(_quat_rot(m_q, t_auth), m_p),
                                _quat_mul(m_q, q_auth))
            self._part_last[key] = (tuple(pos or ()), tuple(quat or ()))
            self._nparts_written += 1

    def _parent_chain(self, prim_path: str, root_path: str):
        """Constant transform from the object root's frame to the part prim's parent's.

        _pose_parts measures a part's motion in the object root's frame and writes it
        into the prim's LOCAL transform, which lives in the prim's parent's frame. The
        two frames coincide only while every prim between root and part is identity.
        A vendor USD that carries the asset's 180-degree yaw on the file's root prim
        instead of on the part prims breaks that quietly and spectacularly: the delta
        acts in a flipped frame, so a spinning wheel rotates about the MIRRORED hinge
        and orbits visibly detached from the cart (janitor_cart, measured up to 1.7 m).
        Read the chain once per part so the delta can be conjugated into the parent
        frame; None means identity, which keeps the well-formed case a no-op.
        """
        from pxr import Usd, UsdGeom
        prim = self._stage.GetPrimAtPath(prim_path)
        root = self._stage.GetPrimAtPath(root_path)
        if not prim or not root:
            return None
        parent = prim.GetParent()
        if parent == root:
            return None
        mat, _ = UsdGeom.XformCache(Usd.TimeCode.Default()).ComputeRelativeTransform(
            parent, root)
        if np.allclose(np.asarray(mat), np.eye(4), atol=1e-9):
            return None
        Gf = self._Gf
        tr = Gf.Transform(mat)
        q = tr.GetRotation().GetQuat()
        im = q.GetImaginary()
        scale = tr.GetScale()
        if any(abs(float(v) - 1.0) > 1e-4 for v in scale):
            print(f"[isaac_renderer] WARNING: part {prim_path} sits in a SCALED frame "
                  f"(scale {tuple(round(float(v), 5) for v in scale)} relative to "
                  f"{root_path}). Part deltas are world metres and this frame multiplies "
                  f"them, so the part will pivot about a displaced hinge and can vanish "
                  "into its shell when opened wide. Apply the scale to each child "
                  "and keep the root rigid.", flush=True)
        print(f"[isaac_renderer] part chain {prim_path} is not identity relative to "
              f"{root_path} — conjugating its deltas through it", flush=True)
        return (tuple(tr.GetTranslation()),
                (float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])))

    def _find_part_prim(self, root_path: str, obj_name: str, part_name: str):
        """Prim under root_path whose name matches this part, or None."""
        from pxr import Usd
        stem = part_name[len(obj_name) + 1:] if part_name.startswith(obj_name + "_") \
            else part_name
        root = self._stage.GetPrimAtPath(root_path)
        if not root or not root.IsValid():
            return None
        # The two halves share neither case nor prefix: the MJCF part is named for the
        # ASSEMBLED object ("glass_door_display_fridge_1_Door001"), the USD prim for the VENDOR's
        # model ("Refrigerator110_Door001"). An exact match finds nothing and every door
        # then silently stays shut while physics swings it open. Match the trailing segment
        # instead, shortest wins so "Door001" is not captured by "..._Inner_Door001".
        wanted = {stem.lower(), part_name.lower()}
        tail = stem.rsplit("_", 1)[-1].lower()
        best = None
        for prim in Usd.PrimRange(root):
            n = prim.GetName().lower()
            if n in wanted:
                return prim.GetPath().pathString
            if tail and n.endswith("_" + tail) and (best is None or len(n) < len(best[0])):
                best = (n, prim.GetPath().pathString)
        return best[1] if best else None

    def render_eyes(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return separate left and right ZED images."""
        return self.render_stereo(split=True)

    def render_stereo(self, split: bool = False):
        """The head-mounted ZED pair, concatenated left|right — this backend's vision_frame.

        `split=True` returns (left, right) instead, the two halves of the same tiled image.

        Both cameras are parented to their mount link, which _pose_robot placed from
        MuJoCo's world pose, composed with the MJCF's local offset. That offset IS the
        stereo baseline, so the two eyes differ exactly as they do in MuJoCo, and nothing
        here has to author a camera transform.
        """
        torch = self.torch
        if not self.cams:
            img = self._render_follow(self._last_root)
            if split:
                return img, img
            return np.hstack([img, img])           # degraded: no ZED in the scene xml
        _t = time.perf_counter
        # Drain the queue explicitly first, so the stages below time their own work instead
        # of inheriting the previous frame's tail. Whatever lands in `wait` is the renderer
        # blocked on the GPU, which no amount of Python restructuring can remove.
        _w = _t()
        torch.cuda.synchronize()
        self.t["wait"] = _t() - _w
        # camread/campose are kept as stages although both are now zero.
        _a = _a2 = _b = _t()
        # Pulsed here rather than in _apply_rig_look because update_burners runs between
        # the two and writes the same DLSS key, so this has to be the last word before the
        # frame the new colour belongs to.
        if self._rig_look_dirty:
            self._reset_rig_render_history(True)
        self.sim.render()
        if self._rig_look_dirty:
            self._reset_rig_render_history(False)
            self._rig_look_dirty = False
        if self._pump_ui:
            # Kit's GUI only initialises its swapchain if the app loop is pumped; without
            # this it floods "advanceCurrentFrame: backbuffers are not initialized".
            self._app.update()
        _c = _t()
        if self._tiled is not None:
            # The tiled product IS the left|right layout: tile 0 left, tile 1 right.
            if self._wp is None:
                import warp as wp
                self._wp = wp
            img = np.ascontiguousarray(
                self._wp.to_torch(self._tiled[1].get_data())[..., :3].cpu().numpy())
            w = img.shape[1] // 2
            out = (img[:, :w].copy(), img[:, w:].copy()) if split else img
            self.t["camread"], self.t["campose"] = _a2 - _a, _b - _a2
            self.t["gpu"], self.t["readback"] = _c - _b, _t() - _c
            return out
        # A single ZED supplies both halves of the stereo frame.
        # Read the annotator directly instead of Camera.update(), which copies the eye's
        # 921 KB into Camera._data.output — a buffer nothing here reads.
        #
        # _rep_registry is Isaac Lab's PRIVATE attribute, so losing it on a future version
        # is expected, not a bug: fall back to the supported path, once, loudly.
        cam = self.cams.get("zed_camera_left") or self.cams.get("zed_camera_right")
        if cam is None:
            return None
        if self._eye_anns is None:
            try:
                import warp as wp
                self._wp = wp
                self._eye_anns = [cam._rep_registry["rgb"][0]]
            except Exception as exc:                       # noqa: BLE001 - version drift
                print(f"[isaac_renderer] annotator fast path unavailable ({exc}) — using "
                      f"Camera.update(), 0.57 ms/frame slower", flush=True)
                self._eye_anns, self._wp = [], None
        if self._eye_anns:
            eye = self._wp.to_torch(self._eye_anns[0].get_data())[..., :3]
        else:
            cam.update(0.0)
            eye = cam.data.output["rgb"][0][..., :3]
        img = np.ascontiguousarray(eye.cpu().numpy())
        out = (img, img) if split else np.hstack([img, img])
        # `gpu` is only the CPU time spent in sim.render(); Kit submits asynchronously, so
        # work it does not wait for lands in `readback` instead, where .cpu() syncs. Read
        # the two together as "the render", and their split as a hint about which one to
        # attack, not as a hard attribution. Exclusive, so the stages sum to `render`.
        self.t["camread"], self.t["campose"] = _a2 - _a, _b - _a2
        self.t["gpu"], self.t["readback"] = _c - _b, _t() - _c
        return out

    def render_wrist(self) -> dict[str, np.ndarray]:
        """Separate left/right wrist images from the frame render_stereo drew.

        Call this after render_stereo runs sim.render(). This method reads the
        wrist images without rendering another frame.
        """
        frames = {}
        for side, name in zip(("left", "right"), WRIST_CAMERAS):
            cam = self.cams.get(name)
            if cam is not None:
                cam.update(0.0)
                frames[side] = np.ascontiguousarray(
                    cam.data.output["rgb"][0][..., :3].cpu().numpy())
        return frames

    def _render_follow(self, target) -> np.ndarray:
        """Third-person follow camera — this backend's vision_3rd."""
        torch = self.torch
        cam = self.cam3
        if cam is None:
            return None
        t = np.asarray(target, dtype=np.float64)
        # Glide, do not hop. This used to re-pose only once the robot had moved 5 cm, on the
        # reasoning that re-posing resets Omniverse's temporal AA — but that made the camera
        # TELEPORT in 5 cm steps whenever the robot walked, and a discontinuous jump is
        # exactly what invalidates a temporal denoiser's history, whereas smooth per-frame
        # motion is what it is built to track (the ZEDs re-pose every frame and stay clean).
        # An EMA gives continuous motion AND filters the per-footstep bob of the root link,
        # which was the other thing the threshold was accidentally suppressing.
        if self._cam_target is None:
            self._cam_target = t.copy()
        else:
            self._cam_target += _FOLLOW_SMOOTH * (t - self._cam_target)
        s = self._cam_target
        # Straight BEHIND the robot, in world -x: the G1 spawns and works facing +x (the
        # recorded base yaw stays within a few degrees of 0), so -x is its back.
        cam.set_world_poses_from_view(
            torch.tensor([[float(s[0] - 2.85), float(s[1]), float(s[2] + 1.2)]],
                         device="cuda:0"),
            torch.tensor([[float(s[0]), float(s[1]), float(s[2]) + 0.2]], device="cuda:0"))
        cam.update(0.0)
        return np.ascontiguousarray(cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3])

    def render_third(self, target):
        return self._render_follow(target) if self.cam3 is not None else None



def main() -> None:
    for _sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(_sig, lambda *_: os._exit(0))

    res = (int(os.environ.get("SIM_RENDER_W", "640")),
           int(os.environ.get("SIM_RENDER_H", "360")))
    emit_third = any(os.environ.get(v, "0") == "1"
                     for v in ("SIM_EMIT_VISION_3RD_FRAME", "SIM_EMIT_VISION_3RD",
                               "SIM_EMIT_VISION_DEBUG"))   # --debug falls back to this view
    require_observation_generation = (
        os.environ.get("SIM_REQUIRE_OBSERVATION_GENERATION", "0") == "1"
    )
    render_mode = _resolve_render_mode()
    print(f"[isaac_renderer] backend=isaac res={res[0]}x{res[1]} "
          f"render_mode={render_mode}", flush=True)

    cached_state = None
    cached_obj_states: dict = {}
    cached_robot_links: dict = {}
    got_robot_links = False
    cached_info = None
    got_obj_states = False
    pending_texture_sets = None   # next episode's map, applied with its first pose
    success_count = 0
    render_acc, render_frames = 0.0, 0
    drift_n = 0
    observation_buffer = (
        GenerationChannelBuffer()
        if require_observation_generation
        else None
    )

    def _refresh_observation_cache() -> None:
        nonlocal cached_state, cached_obj_states, cached_robot_links
        nonlocal cached_info, got_obj_states, got_robot_links
        if observation_buffer is None:
            return
        cached_state = observation_buffer.get("state")
        cached_obj_states = observation_buffer.get("obj_states", {})
        cached_robot_links = observation_buffer.get("robot_links", {})
        got_robot_links = observation_buffer.has("robot_links")
        cached_info = observation_buffer.get("info")
        got_obj_states = observation_buffer.has("obj_states")

    def _author_pose(on_tick: bool) -> bool:
        """Write the USD poses for the newest complete observation. True if it ran.

        The tick retries if the observation was incomplete when robot_links arrived.
        """
        nonlocal pose_dirty, pending_texture_sets
        if not pose_dirty:
            return False
        if cached_state is None or not got_obj_states or not got_robot_links:
            return False
        if pending_texture_sets is not None:
            # Deferred from reset_event because record_snapshot holds one item.
            # Applying the map before buffering the full snapshot lets the first
            # delta overwrite it. The first frame still renders with the new map.
            sets, pending_texture_sets = pending_texture_sets, None
            engine.apply_texture_sets(sets)
        t = time.perf_counter()
        engine.write_pose(cached_robot_links, cached_obj_states)
        engine._trace_objects(cached_obj_states)
        stage_acc["pose" if on_tick else "hpose"] += (
            time.perf_counter() - t - engine.t_parts)
        stage_acc["parts"] += engine.t_parts
        stage_acc["nwrite"] += engine._pose_written
        stage_acc["nparts"] += engine._nparts_written
        stage_acc["nparts_seen"] += engine._nparts_seen
        pose_dirty = False
        return True

    stage_acc = {"pose": 0.0, "hpose": 0.0, "parts": 0.0, "wait": 0.0, "camread": 0.0,
                 "campose": 0.0, "gpu": 0.0, "readback": 0.0, "third": 0.0, "send": 0.0,
                 "nwrite": 0.0, "nparts": 0.0, "nparts_seen": 0.0}
    #: True when the stage does not yet reflect the newest complete observation. Authoring
    #: happens as soon as that observation lands (see _author_pose) rather than on the tick,
    #: so `pose` is the on-tick fallback and `hpose` the off-tick work. `render=` therefore
    #: stays equal to the sum of the on-tick stages, which is what the 20 ms budget is.
    pose_dirty = True
    _trace_present_last: list = []

    def _render_extra() -> str:
        nonlocal render_acc, render_frames
        n = max(render_frames, 1)
        ms = render_acc / n * 1000.0
        parts = " ".join(f"{k}={v / n:.1f}" if k.startswith("nwrite") or k.startswith("nparts")
                         else f"{k}={v / n * 1000.0:.2f}" for k, v in stage_acc.items())
        render_acc, render_frames = 0.0, 0
        for k in stage_acc:
            stage_acc[k] = 0.0
        return f"render={ms:.1f} ms/frame · {parts}"

    node = PauseNode(Node(), "renderer")
    # Kit FIRST, then wait for the scene: booting it needs nothing from the xml, so it
    # runs while the physics node is still assembling and compiling the MuJoCo scene.
    t_boot = time.perf_counter()
    engine = IsaacRenderer.boot(render_mode)
    print(f"[isaac_renderer] kit booted in {time.perf_counter()-t_boot:.1f} s", flush=True)
    # Build BEFORE any pose arrives (see the handshake note in the module docstring): the
    # scene and every variant come from the xml, so no POSE is needed to build.
    early = {}
    scene_xml = _await_scene_ready(
        node, float(os.environ.get("SIM_SCENE_READY_TIMEOUT_S", "120")), early)
    if scene_xml is None:
        # Kit is already up on behalf of a dataflow that is gone. Close it rather than
        # leaving a GPU context and 83 rect lights behind for the process teardown.
        engine._app.close()
        return
    t_build = time.perf_counter()
    engine.build(res=res, scene_xml=scene_xml,
                 dynamic_names=_dynamic_body_names(scene_xml),
                 emit_third=emit_third)
    print(f"[isaac_renderer] scene ready in {time.perf_counter()-t_build:.1f} s", flush=True)
    if "rest" in early:
        engine.set_rest_poses(early["rest"])
    # Before render_ready: the first pour must not pay for the liquid import and shaders.
    engine.warm_liquids()
    # Flow runs in this renderer, not in the physics node. Capture effective
    # settings before controls change and stamp its observed clock on each image.
    flow_config = capture_config(engine._stage, engine._objs,
                                 engine.sim.get_rendering_dt(), engine.FLOW_DECAY_S)
    flow_capture = FlowCapture(flow_config, make_time_reader()) if flow_config else None
    node.send_output("render_ready", pa.array([1], type=pa.int64()))
    print("[isaac_renderer] render_ready sent", flush=True)

    freq = FreqMonitor("isaac_renderer", expected_hz=50, interval_s=2.0,
                       is_active=lambda: cached_state is not None)
    # Only the optional Kit debug GUI needs pumping; no camera readback or
    # scene authoring occurs here. Headless rendering does no work while paused.
    node.idle = lambda: engine._app.update() if engine._pump_ui else None
    render_metadata = {}
    print("[isaac_renderer] entering dora event loop", flush=True)
    for event in expand_snapshots(node, renderer=True):
        if event["type"] != "INPUT":
            continue
        eid = event["id"]
        if eid == "pause_control":
            freq.reset_window()
            continue
        if eid == "state":
            value = np.asarray(event["value"].to_numpy(), dtype=np.float32)
            if observation_buffer is None:
                cached_state = value
            elif observation_buffer.put("state", event, value):
                _refresh_observation_cache()
            else:
                continue
            render_metadata = ({k: event["metadata"][k] for k in
                                ("snapshot_id", "generation", "run_epoch", "sim_step")}
                               if "snapshot_id" in event.get("metadata", {}) else {})
            continue
        if eid == "obj_states":
            value = event_json(event)
            if engine._TRACE_OBJ:
                _present = [n for n in engine._TRACE_OBJ if n in value]
                if _present != _trace_present_last:
                    print(f"[isaac_trace] obj_states now carries {_present} "
                          f"(of {list(engine._TRACE_OBJ)}); keys={len(value)} "
                          f"metadata={event.get('metadata')} buffer_current="
                          f"{None if observation_buffer is None else observation_buffer.current}",
                          flush=True)
                    _trace_present_last = _present
            if observation_buffer is None:
                cached_obj_states = value
                got_obj_states = True
            elif observation_buffer.put("obj_states", event, value):
                _refresh_observation_cache()
            elif engine._TRACE_OBJ:
                print(f"[isaac_trace] obj_states REJECTED by generation buffer: "
                      f"metadata={event.get('metadata')} current={observation_buffer.current}",
                      flush=True)
            # Marked, not authored: the physics node sends obj_states BEFORE robot_links
            # in the same 50 Hz boundary, so authoring here would pose the new objects
            # against the previous frame's links and then redo the whole thing 100 us
            # later. Authoring happens once, on robot_links, with both halves fresh.
            pose_dirty = True
            continue
        if eid == "rest_poses":
            # One-time, before the first obj_states. Seeds the articulated parts' rest
            # reference so it does not have to be guessed from a post-initial-conditions
            # frame (see _pose_parts).
            engine.set_rest_poses(json.loads(event["value"][0].as_py()))
            continue
        if eid == "robot_links":
            # World poses of the robot's own links. This node draws them; it does not
            # derive them — see _pose_robot.
            value = event_json(event)
            if observation_buffer is None:
                cached_robot_links = value
                got_robot_links = True
            elif observation_buffer.put("robot_links", event, value):
                _refresh_observation_cache()
            pose_dirty = True
            _author_pose(on_tick=False)
            continue
        if eid == "info":
            value = event_json(event)
            if observation_buffer is None:
                cached_info = value
            elif observation_buffer.put("info", event, value):
                _refresh_observation_cache()
            continue
        if eid == "reset_event":
            render_metadata = {}
            md = event.get("metadata", {}) or {}
            if md.get("reason", "") == "success":
                success_count += 1
            # The next episode's texture-set map rides every reset_event (both the
            # controller reset and the automatic post-success one). Re-skin in place:
            # an in-memory rewrite on the pinned vendor layers + Hydra's material
            # resync — no respawn, nothing to re-prime (see apply_texture_sets).
            # A contract violation inside still hard-fails, same as at startup — and so
            # does an unparseable map: sim_1k_physics json.dumps it a moment earlier.
            ts = md.get("texture_sets")
            if ts:
                pending_texture_sets = json.loads(ts)   # applied in _author_pose
            if observation_buffer is not None:
                observation_buffer.advance(event)
                _refresh_observation_cache()
            pose_dirty = True
            continue
        if eid != "tick":
            continue

        # Wait for the robot and object poses so the first frame includes the room.
        if cached_state is None or not got_obj_states or not got_robot_links:
            continue

        t0 = time.perf_counter()
        # Normally already done when the observation landed; this covers the first frame
        # and any tick that arrived before its observation did.
        _author_pose(on_tick=True)
        # Self-check: what we drew must be what the physics node sent. This used to read the
        # height back out of PhysX, which caught a stepped physics frame moving the
        # articulation after our write. There is no articulation and no physics here any
        # more, so the failure it guarded against cannot happen; what CAN happen is the two
        # messages disagreeing, and comparing the pelvis link against flat-103's root is
        # exactly that check.
        drift_n += 1
        if drift_n % 250 == 0 and cached_robot_links:                   # ~5 s at 50 Hz
            pelvis = cached_robot_links.get(ROOT_LINK)
            if pelvis is not None:
                got, want = float(pelvis["position"][2]), float(cached_state[2])
                if abs(got - want) > 0.01:
                    print(f"[isaac_renderer] POSE DRIFT: pelvis z {got:.3f} vs flat-103 root "
                          f"{want:.3f} ({(got - want) * 1000:+.0f} mm) — the two messages "
                          f"disagree", flush=True)
        if cached_info:
            engine.update_lights(cached_info.get("lights") or {})
            engine.update_appearance(cached_info.get("appearance") or {})
            engine.update_burners(cached_info.get("burners") or {})
        stereo = engine.render_stereo()
        flow_metadata = flow_capture.metadata(engine._burner_state) if flow_capture else {}
        _t3 = time.perf_counter()
        third = engine.render_third(cached_state[0:3]) if emit_third else None
        stage_acc["third"] += time.perf_counter() - _t3
        render_acc += time.perf_counter() - t0
        render_frames += 1
        for _k in ("wait", "camread", "campose", "gpu", "readback"):
            stage_acc[_k] += engine.t[_k]

        t_send = time.perf_counter()
        h, w2 = stereo.shape[:2]
        stage = cached_info.get("stage") if cached_info is not None else None
        metadata = {
            "h": str(h), "w": str(w2), "layout": "stereo_lr",
            "stage": str(int(stage)) if stage is not None else "",
            "episode": str(success_count),
            "action_ms": f"{(time.perf_counter() - t0) * 1000.0:.2f}",
            **flow_metadata,
            **render_metadata,
        }
        if observation_buffer is not None:
            metadata["generation"] = str(observation_buffer.current)
        node.send_output(
            "vision_frame",
            pa.array(stereo.ravel(), type=pa.uint8()),
            metadata=metadata,
        )
        if third is not None:
            h3, w3 = third.shape[:2]
            third_metadata = {"h": str(h3), "w": str(w3), "layout": "rgb", **render_metadata}
            if observation_buffer is not None:
                third_metadata["generation"] = str(observation_buffer.current)
            node.send_output("vision_3rd", pa.array(third.ravel(), type=pa.uint8()),
                             metadata=third_metadata)
        # Outside render_acc but inside the loop, so it eats into the 20 ms budget all the
        # same — 1.4 MB of stereo through Arrow every frame is not free by assumption.
        stage_acc["send"] += time.perf_counter() - t_send
        freq.tick(extra=_render_extra)

    dropped = observation_buffer.dropped if observation_buffer is not None else 0
    print(f"[isaac_renderer] exiting (stale_observations={dropped})", flush=True)
    # Kit does not exit cleanly on script end (it hangs holding the GPU).
    os._exit(0)


if __name__ == "__main__":
    main()

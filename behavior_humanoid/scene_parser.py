"""Read assembled BHDDL scenes with the Python standard library.

Live teleop passes XML text through ``scene_ready``.
The Isaac renderer reads object geometry, poses, lighting and camera clipping
distances.

BHDDL marks robot bodies so ``parse_scene_objects`` can exclude them. The robot's
visual assets, joint order and link anchors live in ``behavior_humanoid.g1``.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def scene_root(scene):
    """Read a scene from XML text or a file path."""
    import xml.etree.ElementTree as ET
    text = str(scene)
    return ET.fromstring(text) if text.lstrip().startswith("<") else ET.parse(text).getroot()


def _scene_dir(scene) -> str:
    """Directory that a scene's RELATIVE asset paths resolve against.

    A path-backed scene resolves against its own directory. Text-backed scenes carry
    absolute paths (make_portable_xml(..., None)), so there is nothing to resolve against
    and "" is correct: os.path.join("", "/abs") is "/abs".
    """
    text = str(scene)
    return "" if text.lstrip().startswith("<") else os.path.dirname(os.path.abspath(text))


def scene_lighting(root):
    """The room's lighting rig, or {} when the scene has none.

    The scene XML points to `layout.json`, which preserves the vendor's area lights
    and HDRI dome. These lights let PBR materials reflect their surroundings.

    Returns {"dome": {...}|None, "rects": [...]} with paths already absolute.
    """
    text = root.find("custom/text[@name='bh_scene_layout']")
    if text is None or not text.get("data"):
        return {}
    layout_path = REPO / text.get("data")
    if not layout_path.exists():
        return {}
    import json
    with open(layout_path) as fh:
        light = (json.load(fh).get("lighting") or {})
    dome = light.get("dome")
    if dome and dome.get("texture"):
        # Stored relative to the layout so a scene folder is self-contained.
        dome["texture"] = str(layout_path.parent / dome["texture"])
    return light


def scene_robot_bodies(root):
    """Robot link names recorded by scene assembly, or an empty set for older scenes.

    `bhddl.mujoco.scene.scene` writes them into the assembled XML precisely so readers outside
    the bhddl package — the renderers, which read scenes but never build them — do not
    have to guess which bodies are the robot.
    """
    text = root.find("custom/text[@name='bh_robot_bodies']")
    if text is None or not text.get("data"):
        return frozenset()
    return frozenset(n for n in text.get("data").split(",") if n.strip())


def scene_clip_range(root):
    """(near, far) in METRES, derived the way MuJoCo derives them, or None.

    MuJoCo states its clipping planes in units of model extent, not in metres:
    `near = visual.map.znear * statistic.extent`, `far = zfar * extent`. Isaac's USD camera
    takes metres and cannot read MJCF, so this does that arithmetic on the same three
    attributes MuJoCo reads. Not a second source of truth — a translation of the first.

    The alternative, a number copied into the renderer, has been wrong twice: an inherited
    0.02/60.0 that matched nothing, then a hand-measured 0.008/40.0 taken off the
    robot-only MJCF while the renderer renders the assembled scene (40 m against MuJoCo's
    80 m, silently, for every episode).

    Return None if any attribute is missing. The caller chooses the fallback.
    """
    st = root.find("statistic")
    mp = root.find("visual/map")
    extent = st.get("extent") if st is not None else None
    znear = mp.get("znear") if mp is not None else None
    zfar = mp.get("zfar") if mp is not None else None
    if not (extent and znear and zfar):
        return None
    return float(znear) * float(extent), float(zfar) * float(extent)


def scene_texture_sets(root):
    """Per-run texture-set choice recorded by scene assembly: class -> set index.

    ``bhddl.mujoco.scene.textures`` draws it from a dedicated seed stream and stamps it into
    the assembled XML; this follows the same reader contract as the markers above.
    Empty dict for scenes stamped before the feature existed (they render set 1, the
    vendor default). Applying the choice is the Isaac renderer's job — the sets are
    alternate OmniPBR maps inside the vendor USDs, which MJCF cannot express.
    """
    text = root.find("custom/text[@name='bh_texture_sets']")
    if text is None or not text.get("data"):
        return {}
    import json
    raw = json.loads(text.get("data"))
    return {str(cls): int(idx) for cls, idx in raw.items()}


def _floats(text, default):
    return [float(x) for x in (text or default).split()]


def _mesh_files(root, xml_dir):
    """mesh name -> (absolute path, scale), for every <mesh> that names a file."""
    out = {}
    for m in root.iter("mesh"):
        f = m.get("file")
        if f:
            out[m.get("name")] = (os.path.normpath(os.path.join(xml_dir, f)),
                                  _floats(m.get("scale"), "1 1 1"))
    return out


def _material_rgba(root):
    """material name -> rgba, or None for a material that sets no colour."""
    out = {}
    for m in root.iter("material"):
        rgba = m.get("rgba")
        out[m.get("name")] = _floats(rgba, "") if rgba else None
    return out


def _geoms(body, mesh_files, materials):
    """(visual, boxes, collision_meshes, has_visual) for one body, including nested parts.

    This parser treats geoms with `contype="0"` as visual and collects the other
    boxes and meshes as collision shapes. A body can have visuals without mesh
    files. For example, dust uses six cylinders and still needs its USD asset.
    """
    visual, boxes, collision = [], [], []
    has_visual = False
    for g in body.iter("geom"):
        kind, mesh, solid = g.get("type"), g.get("mesh"), g.get("contype") != "0"
        if not solid:
            has_visual = True
        if kind == "mesh" and mesh in mesh_files:
            path, scale = mesh_files[mesh]
            if solid:
                collision.append({"file": path, "scale": scale})
            else:
                visual.append({"file": path, "scale": scale,
                               "rgba": materials.get(g.get("material"))})
        elif kind == "box" and solid:
            boxes.append({"pos": _floats(g.get("pos"), "0 0 0"),
                          "size": _floats(g.get("size"), "0 0 0"),
                          "quat": _floats(g.get("quat"), "1 0 0 0")})
    return visual, boxes, collision, has_visual


def _inertial(body):
    """(mass, com, diaginertia) from a body's <inertial>; None for whatever it omits.

    MuJoCo can infer inertia from geometry. This parser leaves missing values
    unset so callers can distinguish them from explicit values.
    """
    inert = body.find("inertial")
    if inert is None:
        return None, None, None
    mass, diag = inert.get("mass"), inert.get("diaginertia")
    return (float(mass) if mass else None,
            _floats(inert.get("pos"), "0 0 0"),
            _floats(diag, "") if diag else None)


def parse_scene_objects(scene, dynamic_names):
    """Specs for every top-level body in a BHDDL scene that is not the robot.

    `scene` is a path to a scene xml or the xml text itself (see scene_root). Each spec:

        {name, pos, quat(wxyz), dynamic, has_parts,
         meshes[{file, scale, rgba}], boxes[...], col_meshes[...],
         mass, com, diaginertia}

    `dynamic` when the body is named in `dynamic_names` — those are posed every frame from
    the stream; the rest are placed once and left. A body with no visual geometry is
    skipped: there is nothing to draw.

    The rule is EXCLUDE THE ROBOT, not include a list of furniture. It used to be the
    latter — keep bodies whose name contained "workbench", "table", "shelf", "rack",
    "counter" or "cart" — written when a scene held two kinds of furniture. The
    supermarket has sixteen, and what the list missed (walls, ceiling, refrigerators, all
    four doors, the queue barriers) was absent from the render while perfectly solid in
    physics: the robot walked into a wall that was not there, and nothing reported it,
    because a name not matching a keyword is not an error. Excluding inverts that — a body
    added tomorrow is drawn without anyone editing a list, and the one thing that must NOT
    be drawn (the robot has its own USD) is identified from the marker assembly writes.
    """
    root = scene_root(scene)
    robot = scene_robot_bodies(root)
    if not robot:
        raise ValueError("scene has no bh_robot_bodies marker — re-assemble it")
    mesh_files = _mesh_files(root, _scene_dir(scene))
    materials = _material_rgba(root)

    objs = []
    for body in root.find("worldbody").findall("body"):
        name = body.get("name")
        if not name or name in robot:
            continue
        visual, boxes, collision, has_visual = _geoms(body, mesh_files, materials)
        if not has_visual:
            # Say so. Dropping a body here removes it from the render ENTIRELY -- no prim,
            # no pose, no later warning -- and the scene looks otherwise healthy, which is
            # how a cloth towel stayed invisible through four green end-to-end runs: a
            # flexcomp is not visual geometry to this scan, and the body carried nothing
            # else. Silence and "correctly absent" must not look the same.
            if body.find("flexcomp") is not None:
                print(f"[scene_parser] WARNING: body {name!r} has a <flexcomp> but no visual "
                      f"geom, so it is NOT DRAWN. Give it a visual geom (alpha 0 is fine) "
                      f"if the renderer should carry it.", flush=True)
            continue
        mass, com, diaginertia = _inertial(body)
        objs.append({
            "name": name,
            "pos": _floats(body.get("pos"), "0 0 0"),
            "quat": _floats(body.get("quat"), "1 0 0 0"),
            "dynamic": name in dynamic_names,
            "has_parts": body.find("body") is not None,
            "meshes": visual, "boxes": boxes, "col_meshes": collision,
            "mass": mass, "com": com, "diaginertia": diaginertia,
        })
    return objs

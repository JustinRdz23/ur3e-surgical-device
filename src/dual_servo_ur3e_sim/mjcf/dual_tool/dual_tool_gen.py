#!/usr/bin/env python3
"""Dual-tool training scene: the Operation board (from operation_scene.xml) in
the centre, seen from an endoscope-style camera, with two dVRK Large Needle
Drivers entering from the lower-left and lower-right of the view.

    python3 dual_tool_gen.py

Generates:
  mjcf/dual_tool/operation_assets.xml  board + piece meshes, copied from operation_scene.xml
  mjcf/dual_tool/operation_bodies.xml  board + 12 free pieces, copied from operation_scene.xml
  mjcf/dual_tool/trays.xml             static silver tray behind the board's far-left corner (also
                                       included by teleop_dual_tool_scene.xml / teleop_dual_IK.xml)
  mjcf/dual_tool_scene.xml             board, both tools (attached from hello_unity.xml with
                                       prefixes left_ / right_), camera, "home" keyframe
  <unity>/Assets/Models/Operation/<body>.obj + .mtl
                                       visual mesh of the board and each piece, one file per
                                       MuJoCo body, in that body's frame (bind as Free Bodies)
  mesh/high_res/cavity.obj + <unity>/Assets/Models/Operation/cavity_body.obj
                                       visual-only abdominal cavity around the board
  <unity>/Assets/Models/Operation/dual_tool_layout.json
                                       "home" poses of board, pieces, tool mounts and camera in
                                       Unity axes, plus the tray boxes; read by Tools > DVRK >
                                       Build Dual Tool Scene and Tools > DVRK > Sync Trays

operation_scene.xml is only read, never modified: its own tool, mocap body and
weld are left out. Re-run this script after the board or pieces change there.

World frame: origin = centre of the board's footprint, Z up, +Y away from the
camera. "left" / "right" are as seen from the endoscope camera; which arm drives
which tool (Justi / Gracie) is decided later in the bridge.
"""

import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

# ---- tools -----------------------------------------------------------------
# Jaw centre at q = 0, in the tool's own frame (measured with mj_forward on
# hello_unity.xml): the shaft runs along +X and the jaws open along Z.
TOOL_TIP_LOCAL = np.array([0.4817, 0.0, 0.0])
# Jaw positions relative to the board centre (x, y) and above the pieces (z),
# and the direction each shaft points (root -> tip). Azimuth is measured from
# +Y (into the view) towards +X; elevation is downward. Keep the elevation below
# the camera's so the shafts enter from the bottom corners of the view.
TOOLS = {
    "left":  {"tip": (-0.035, -0.005, 0.015), "azimuth_deg": 28.0, "elevation_deg": 50.0},
    "right": {"tip": (0.035, -0.005, 0.015), "azimuth_deg": -28.0, "elevation_deg": 50.0},
}
JAW_HOME = 0.3  # rad, jaws slightly open at start

# ---- ports (remote centre of motion) ---------------------------------------
# Each tool pivots where its shaft crosses the cavity wall, like a laparoscopic
# trocar: yaw and pitch about that point, then insertion along the shaft.
PORT_RANGES = {"yaw": (-0.6, 0.6), "pitch": (-0.45, 0.6), "insert": (-0.06, 0.10)}  # rad, rad, m
# Position servos. The tool is ~0.41 kg hanging ~0.25 m from the port: kp keeps
# its gravity sag under ~0.3 deg / 0.5 mm; kv ~ critical damping.
PORT_GAINS = {"yaw": (300.0, 6.0, 8.0), "pitch": (300.0, 6.0, 8.0), "insert": (3000.0, 70.0, 30.0)}  # kp, kv, |force|

# ---- camera (relative to the board centre, z from the board's pieces level) --
CAM_POS = (0.0, -0.09, 0.19)
CAM_TARGET = (0.0, 0.0, 0.0)
CAM_FOVY = 50.0

# ---- cavity (visual only, MuJoCo world frame) ------------------------------
# Half-dome of tissue around the board, seen from inside. The camera must be
# inside it and the tool bases outside, so the shafts cross the wall like ports.
CAVITY_RADII = (0.32, 0.30, 0.24)  # semi-axes x, y, z [m]
CAVITY_CENTRE_Y = 0.02             # [m], pushed back a little so the far wall frames the view
CAVITY_FOLDS = 0.05                # bump amplitude, relative to the radius
CAVITY_SEED = 3                    # fixed: the same folds on every run
CAVITY_RGBA = (0.78, 0.36, 0.38, 1.0)
N_CAVITY_U, N_CAVITY_V = 128, 40   # around / up the dome
CAVITY_CREASE_DEG = 60.0           # organic surface: smooth almost everything

# ---- trays (MuJoCo world frame) ----------------------------------------------
# Open boxes beside the board to drop pieces into or take them from. Static
# bodies (no joint): no qpos, so keyframes are unaffected. Box geoms in group 0
# reach Unity as primitives through the bridge's "scene" field.
TRAY_INNER = (0.05, 0.05)   # inner footprint x, y [m]
TRAY_WALL = 0.004           # wall and floor thickness [m]; thinner lets pieces tunnel through
TRAY_HEIGHT = 0.018         # wall height above the floor [m]; taller walls block the shafts
TRAY_GAP = 0.012            # board far edge to tray outer wall [m]
# One tray behind the board's far edge, centred on its far-left corner: it shows up in
# the upper-left of the endoscope view from the start, opening included.
TRAY_RGBA = (0.75, 0.75, 0.78, 1.0)  # silver
# Same contact parameters as the board's collision geoms.
TRAY_CONTACT = 'friction="1 0.005 0.0001" solref="0.002 1" solimp="0.95 0.99 0.001" condim="3"'

# ---- Unity meshes ----------------------------------------------------------
# Faces meeting at more than this angle keep a hard edge; flatter ones are smoothed.
CREASE_ANGLE_DEG = 30.0

GEN_DIR = Path(__file__).resolve().parent
MJCF_DIR = GEN_DIR.parent
MESH_DIR = MJCF_DIR.parent / "mesh" / "high_res"
REPO_ROOT = MJCF_DIR.parents[2]
UNITY_MESH_DIR = REPO_ROOT / "unity-sim" / "UR3-medical-robot" / "Assets" / "Models" / "Operation"
OPERATION_XML = MJCF_DIR / "operation_scene.xml"
BOARD_BODY = "operation_board_body"

HEADER = "<!-- Generated by dual_tool_gen.py from operation_scene.xml — edit the script, not this file. -->\n"


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def mat_to_quat(R):
    """Rotation matrix -> MuJoCo quaternion (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = np.copysign(np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


# ---- Operation board -------------------------------------------------------
def expand_includes(elem, base_dir, depth=0):
    """Replace every <include file=...> under elem by the children of that file's
    root (<mujoco> or <mujocoinclude>), recursively. Like MuJoCo, paths are relative
    to the directory of the top-level model (operation_scene.xml)."""
    assert depth < 10, "include nesting too deep (cycle?)"
    for i, child in reversed(list(enumerate(elem))):
        if child.tag == "include":
            inc = ET.parse(base_dir / child.get("file")).getroot()
            expand_includes(inc, base_dir, depth + 1)
            elem.remove(child)
            for j, sub in enumerate(inc):
                elem.insert(i + j, sub)
        else:
            expand_includes(child, base_dir, depth)


def extract_operation():
    """Board + pieces (top-level bodies ending in _body) and the meshes they use."""
    root = ET.parse(OPERATION_XML).getroot()
    expand_includes(root, OPERATION_XML.parent)
    bodies = [b for b in root.find("worldbody").findall("body") if b.get("name", "").endswith("_body")]
    used = {g.get("mesh") for b in bodies for g in b.iter("geom") if g.get("mesh")}
    meshes = [m for a in root.findall("asset") for m in a.findall("mesh") if m.get("name") in used]
    missing = used - {m.get("name") for m in meshes}
    assert not missing, f"meshes referenced but not defined in operation_scene.xml: {missing}"
    bodies = [copy.deepcopy(b) for b in bodies]
    # Collision geoms (convex parts, pocket floors) are semi-transparent and in the
    # default group there, so they tint the render; move them to group 3 like the
    # tool's collision geoms. Physics is unchanged.
    for b in bodies:
        for g in b.iter("geom"):
            if g.get("contype", "1") != "0" and g.get("group") is None:
                g.set("group", "3")
    return [copy.deepcopy(m) for m in meshes], bodies


def operation_compiler_attrs():
    """Compiler options of operation_scene.xml that change how its geoms compile
    (e.g. fitaabb resizes the box fitted to writers_cramp). meshdir and angle are
    the dual scene's own; the pieces use neither angles nor relative mesh paths."""
    comp = ET.parse(OPERATION_XML).getroot().find("compiler")
    attrs = dict(comp.attrib) if comp is not None else {}
    for own in ("meshdir", "angle", "autolimits"):
        attrs.pop(own, None)
    return attrs


def write_fragment(path, tag, elements):
    root = ET.Element("mujoco")
    parent = ET.SubElement(root, tag) if tag else root
    parent.extend(elements)
    ET.indent(root, space="  ")
    path.write_text(HEADER + ET.tostring(root, encoding="unicode") + "\n")


def load_operation():
    """Compile just the board and pieces (no tools)."""
    probe = MJCF_DIR / "_dual_tool_probe.xml"
    extra = "".join(f' {k}="{v}"' for k, v in operation_compiler_attrs().items())
    probe.write_text(f"""<mujoco><compiler meshdir="../mesh/high_res"{extra}/>
  <include file="dual_tool/operation_assets.xml"/>
  <worldbody><include file="dual_tool/operation_bodies.xml"/></worldbody></mujoco>""")
    try:
        return mujoco.MjModel.from_xml_path(str(probe))
    finally:
        probe.unlink()


def measure_board(m):
    """Footprint centre, bottom and piece level of the board, in operation_scene.xml coords."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def aabb(body):
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != body:
                continue
            R, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                pts.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.T + c)
            else:
                pts.append(c + np.outer([1, -1], m.geom_size[g][:3]) @ R.T)
        pts = np.vstack(pts)
        return pts.min(0), pts.max(0)

    board = m.body(BOARD_BODY).id
    lo, hi = aabb(board)
    piece_tops = [aabb(b)[1][2] for b in range(1, m.nbody) if b != board and m.body_parentid[b] == 0]
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]), lo[2], float(np.median(piece_tops)), hi - lo


def crease_normals(v, f, crease_deg=CREASE_ANGLE_DEG):
    """Per-corner normals: average the normals of the faces around each vertex,
    but only those within crease_deg of the corner's own face. MuJoCo (and
    Unity's import) keep one normal per vertex, which on these extruded pieces
    bends the 90-degree top/wall edges into dark streaks."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # area-weighted
    unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    around = [[] for _ in range(len(v))]
    for i, face in enumerate(f):
        for vi in face:
            around[vi].append(i)
    cos_t = np.cos(np.radians(crease_deg))
    corner = np.zeros((len(f), 3, 3))
    for i, face in enumerate(f):
        for c, vi in enumerate(face):
            near = [j for j in around[vi] if unit[j] @ unit[i] >= cos_t]
            n = fn[near].sum(0)
            corner[i, c] = n / max(np.linalg.norm(n), 1e-30)
    # Deduplicate so the OBJ stays small.
    keys, index = np.unique(np.round(corner.reshape(-1, 3), 5), axis=0, return_inverse=True)
    return keys, index.reshape(len(f), 3)


def export_unity_meshes(m):
    """One OBJ (+ MTL with the geom colour) per body, from its visual mesh geoms.

    Uses the compiled model, not the STLs: MuJoCo re-centres every mesh on its
    centroid and moves the geom to compensate, so the vertices are written as
    geom_pos + geom_quat * mesh_vert, i.e. in the body frame the bridge streams."""
    UNITY_MESH_DIR.mkdir(exist_ok=True)
    written = []
    for b in range(1, m.nbody):
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b
                 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] == 0]
        if not geoms:
            continue
        name = m.body(b).name
        obj, mtl = UNITY_MESH_DIR / f"{name}.obj", UNITY_MESH_DIR / f"{name}.mtl"
        R = np.zeros(9)
        with open(obj, "w") as fo, open(mtl, "w") as fm:
            fo.write(f"# dual_tool_gen.py — {name}: MuJoCo body frame (Z-up), metres\nmtllib {mtl.name}\n")
            base = nbase = 1
            for g in geoms:
                k = m.geom_dataid[g]
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.reshape(3, 3).T + m.geom_pos[g]
                f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
                normals, corner = crease_normals(v, f)
                mat = m.geom(g).name or f"geom{g}"
                r, gg, bb, a = m.geom_rgba[g]
                fm.write(f"newmtl {mat}\nKd {r:.3f} {gg:.3f} {bb:.3f}\nd {a:.3f}\n\n")
                fo.write(f"o {mat}\nusemtl {mat}\n")
                fo.writelines(f"v {x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in v)
                fo.writelines(f"vn {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in normals)
                fo.writelines(" ".join(["f"] + [f"{vi + base}//{ni + nbase}" for vi, ni in zip(fv, fc)]) + "\n"
                              for fv, fc in zip(f, corner))
                base += len(v)
                nbase += len(normals)
        written.append(obj)
    return written


def build_cavity(floor_z):
    """Dome (ellipsoid top half) with smooth folds plus a floor disc, all faces
    pointing inwards: it is only ever seen from inside."""
    rng = np.random.default_rng(CAVITY_SEED)
    # integer frequency around the dome keeps the surface closed at u = 0 / 2*pi
    waves = [(int(rng.integers(2, 9)), rng.uniform(1.0, 6.0), rng.uniform(0, 2 * np.pi), rng.uniform(0.4, 1.0))
             for _ in range(7)]
    total = sum(w[3] for w in waves)
    a, b, c = CAVITY_RADII
    centre = np.array([0.0, CAVITY_CENTRE_Y, floor_z])

    def point(u, v):
        # cos(v) fades the folds to zero at the apex so it stays a single point
        bump = CAVITY_FOLDS * np.cos(v) * sum(A * np.sin(k * u + f * v + ph) for k, f, ph, A in waves) / total
        return centre + (1.0 + bump) * np.array([a * np.cos(v) * np.cos(u), b * np.cos(v) * np.sin(u), c * np.sin(v)])

    verts, wall, floor = [], [], []
    for j in range(N_CAVITY_V):
        v = 0.5 * np.pi * j / N_CAVITY_V
        verts += [point(2 * np.pi * i / N_CAVITY_U, v) for i in range(N_CAVITY_U)]
    apex = len(verts)
    verts.append(centre + np.array([0.0, 0.0, c]))
    ring = lambda j, i: j * N_CAVITY_U + i % N_CAVITY_U
    for j in range(N_CAVITY_V - 1):
        for i in range(N_CAVITY_U):
            wall += [(ring(j, i), ring(j + 1, i), ring(j + 1, i + 1)), (ring(j, i), ring(j + 1, i + 1), ring(j, i + 1))]
    for i in range(N_CAVITY_U):
        wall.append((ring(N_CAVITY_V - 1, i), apex, ring(N_CAVITY_V - 1, i + 1)))
    hub = len(verts)
    verts.append(centre.copy())
    for i in range(N_CAVITY_U):
        floor.append((hub, ring(0, i), ring(0, i + 1)))

    verts = np.array(verts)

    def inward(faces, toward):
        f = np.array(faces)
        n = np.cross(verts[f[:, 1]] - verts[f[:, 0]], verts[f[:, 2]] - verts[f[:, 0]])
        if np.sum(n * toward(verts[f].mean(1))) < 0:   # mostly the wrong way: flip the group
            f = f[:, [0, 2, 1]]
        return f
    wall = inward(wall, lambda m: centre - m)                                   # towards the middle
    floor = inward(floor, lambda m: np.tile([0.0, 0.0, 1.0], (len(m), 1)))      # upwards
    return verts, np.vstack([wall, floor])


def inside_cavity(p):
    a, b, c = CAVITY_RADII
    q = (np.asarray(p) - [0.0, CAVITY_CENTRE_Y, 0.0]) / [a, b, c]
    return float(q @ q)


def write_cavity(floor_z):
    """MuJoCo mesh (meshdir) and the same surface with crease normals for Unity."""
    verts, faces = build_cavity(floor_z)
    write_obj_plain(MESH_DIR / "cavity.obj", verts, faces)
    out = [MESH_DIR / "cavity.obj"]
    if UNITY_MESH_DIR.parent.is_dir():
        normals, corner = crease_normals(verts, faces, CAVITY_CREASE_DEG)
        obj, mtl = UNITY_MESH_DIR / "cavity_body.obj", UNITY_MESH_DIR / "cavity_body.mtl"
        r, g, b, al = CAVITY_RGBA
        mtl.write_text(f"newmtl cavity\nKd {r:.3f} {g:.3f} {b:.3f}\nd {al:.3f}\n")
        with open(obj, "w") as fo:
            fo.write("# dual_tool_gen.py — cavity_body: MuJoCo body frame (Z-up), metres\nmtllib cavity_body.mtl\n"
                     "o cavity\nusemtl cavity\n")
            fo.writelines(f"v {x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in verts)
            fo.writelines(f"vn {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in normals)
            fo.writelines(" ".join(["f"] + [f"{vi + 1}//{ni + 1}" for vi, ni in zip(fv, fc)]) + "\n"
                          for fv, fc in zip(faces, corner))
        out.append(obj)
    return out


def write_obj_plain(path, verts, faces):
    with open(path, "w") as f:
        f.write("# dual_tool_gen.py — visual-only cavity, MuJoCo world frame (Z-up), metres\n")
        f.writelines(f"v {x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in verts)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)


# Same conversion as mujoco_unity_bridge.py: MuJoCo (x, y, z) -> Unity (x, z, y).
def pos_to_unity(p):
    return [float(p[0]), float(p[2]), float(p[1])]


def quat_to_unity(q):
    w, x, y, z = q
    return [float(-x), float(-z), float(-y), float(w)]


def write_unity_layout(scene_path, op):
    """Poses at the "home" keyframe, so Unity starts exactly where MuJoCo does."""
    m = mujoco.MjModel.from_xml_path(str(scene_path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    r6 = lambda v: [round(x, 7) for x in v]
    bodies = {op.body(b).name: r6(pos_to_unity(d.xpos[m.body(op.body(b).name).id])
                                  + quat_to_unity(d.xquat[m.body(op.body(b).name).id]))
              for b in range(1, op.nbody)}
    cav = m.body("cavity_body").id
    bodies["cavity_body"] = r6(pos_to_unity(d.xpos[cav]) + quat_to_unity(d.xquat[cav]))
    level = np.array([0.0, 0.0, measure_board(op)[2]])
    tools = {}
    for name, spec in TOOLS.items():
        pos, quat = tool_frame(level + spec["tip"], spec)
        tools[name] = r6(pos_to_unity(pos) + quat_to_unity(quat))
    # Tray boxes read back from the compiled scene, so Unity builds exactly what MuJoCo
    # collides with. Names match the bridge's "scene" prims (mj_<geom>), which reuses them.
    trays = []
    q = np.zeros(4)
    for g in range(m.ngeom):
        if not m.body(m.geom_bodyid[g]).name.startswith("tray_"):
            continue
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        s = m.geom_size[g]
        trays.append({"name": m.geom(g).name, "pose": r6(pos_to_unity(d.geom_xpos[g]) + quat_to_unity(q)),
                      "size": r6([2 * s[0], 2 * s[2], 2 * s[1]]), "rgba": r6(map(float, m.geom_rgba[g]))})  # float32 is not JSON
    cam = m.camera("endoscope").id
    R = d.cam_xmat[cam].reshape(3, 3)  # MuJoCo camera looks along -Z, up is +Y
    layout = {
        "note": "Generated by dual_tool_gen.py. Unity axes: pos [x,y,z], rot [x,y,z,w].",
        "bodies": bodies,
        "trays": trays,
        "tools": tools,
        "camera": {"pos": r6(pos_to_unity(d.cam_xpos[cam])), "forward": r6(pos_to_unity(-R[:, 2])),
                   "up": r6(pos_to_unity(R[:, 1])), "fovy": float(m.cam_fovy[cam])},
    }
    path = UNITY_MESH_DIR / "dual_tool_layout.json"
    path.write_text(json.dumps(layout, indent=1) + "\n")
    return path


# ---- tools and camera ------------------------------------------------------
def write_trays(path, board_size, bottom_z):
    """One tray behind the board's far-left corner (upper-left in the view)."""
    hx, hy = TRAY_INNER[0] / 2 + TRAY_WALL, TRAY_INNER[1] / 2 + TRAY_WALL  # outer half sizes
    hw, hz = TRAY_WALL / 2, TRAY_HEIGHT / 2
    parts = {  # name: (half sizes, centre in the tray frame)
        "floor": ((hx, hy, hw), (0.0, 0.0, hw)),
        "wall_n": ((hx, hw, hz), (0.0, hy - hw, TRAY_WALL + hz)),
        "wall_s": ((hx, hw, hz), (0.0, -(hy - hw), TRAY_WALL + hz)),
        "wall_e": ((hw, hy - TRAY_WALL, hz), (hx - hw, 0.0, TRAY_WALL + hz)),
        "wall_w": ((hw, hy - TRAY_WALL, hz), (-(hx - hw), 0.0, TRAY_WALL + hz)),
    }
    x = -board_size[0] / 2
    y = board_size[1] / 2 + TRAY_GAP + hy
    geoms = "\n".join(
        f'    <geom name="tray_left_{p}" type="box" size="{fmt(s)}" pos="{fmt(c)}" '
        f'rgba="{fmt(TRAY_RGBA)}" {TRAY_CONTACT} contype="1" conaffinity="1"/>'
        for p, (s, c) in parts.items())
    body = f'  <body name="tray_left" pos="{x:.6g} {y:.6g} {bottom_z:.6g}">\n{geoms}\n  </body>'
    path.write_text(HEADER + "<mujoco>\n" + body + "\n</mujoco>\n")


def tool_frame(tip, spec):
    """Frame that puts the tool's jaws at `tip` with its shaft along the given
    approach direction, jaws opening as close to world-up as possible."""
    az, el = np.radians(spec["azimuth_deg"]), np.radians(spec["elevation_deg"])
    x = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])
    z = normalize(np.array([0.0, 0.0, 1.0]) - x[2] * x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    return np.asarray(tip) - R @ TOOL_TIP_LOCAL, mat_to_quat(R)


def find_port(tip, spec):
    """Where the shaft (from the jaws back to the tool base) leaves the cavity."""
    base, q = tool_frame(tip, spec)
    x = normalize(np.asarray(tip) - base)
    for s in np.linspace(0.0, np.linalg.norm(np.asarray(tip) - base), 4000):
        if inside_cavity(np.asarray(tip) - s * x) >= 1.0:
            return np.asarray(tip) - s * x, q, np.linalg.norm(np.asarray(tip) - s * x - base)
    raise SystemExit("tool shaft never leaves the cavity: no port")


def camera_xyaxes(pos, target):
    fwd = normalize(np.subtract(target, pos))
    right = normalize(np.cross(fwd, [0.0, 0.0, 1.0]))
    return np.concatenate([right, np.cross(right, fwd)])


def write_scene_xml(path, centre_xy, bottom_z, level_z):
    level = np.array([0.0, 0.0, level_z])
    frames = []
    actuators = []
    for name, spec in TOOLS.items():
        port, quat, back = find_port(level + spec["tip"], spec)
        lo = {k: v[0] for k, v in PORT_RANGES.items()}
        hi = {k: v[1] for k, v in PORT_RANGES.items()}
        # joints in one body apply in order: yaw about the port's Z, pitch about the
        # yawed Y, insertion along the pitched shaft (X) -> the port point never moves
        frames.append(f"""    <frame name="{name}_mount" pos="{fmt(port)}" quat="{fmt(quat)}">
      <body name="{name}_port">
        <inertial pos="0 0 0" mass="0.001" diaginertia="1e-7 1e-7 1e-7"/>
        <joint name="{name}_port_yaw" type="hinge" axis="0 0 1" range="{lo['yaw']:g} {hi['yaw']:g}"/>
        <joint name="{name}_port_pitch" type="hinge" axis="0 1 0" range="{lo['pitch']:g} {hi['pitch']:g}"/>
        <joint name="{name}_port_insert" type="slide" axis="1 0 0" range="{lo['insert']:g} {hi['insert']:g}"/>
        <frame pos="{-back:.6g} 0 0">
          <attach model="dvrk_tool" body="tool_main_insert_Shape_IndexedFaceSet.030" prefix="{name}_"/>
        </frame>
      </body>
    </frame>""")
        for k, (kp, kv, f) in PORT_GAINS.items():
            actuators.append(f'    <position name="{name}_act_port_{k}" joint="{name}_port_{k}" kp="{kp:g}" kv="{kv:g}" '
                             f'ctrlrange="{lo[k]:g} {hi[k]:g}" forcerange="{-f:g} {f:g}"/>')
    cam_pos, cam_target = level + CAM_POS, level + CAM_TARGET
    extra = "".join(f' {k}="{v}"' for k, v in operation_compiler_attrs().items())
    path.write_text(HEADER + f"""<!-- Run: python3 mujoco_unity_bridge.py (model arg) ../mjcf/dual_tool_scene.xml
     Tools come from hello_unity.xml via <attach>, so their joints/actuators are
     prefixed: left_joint_roll, right_act_gripper_left, ... -->
<mujoco model="dual_tool_scene">
  <!-- Extra attributes copied from operation_scene.xml's compiler. -->
  <compiler angle="radian" meshdir="../mesh/high_res" autolimits="true"{extra}/>

  <!-- Same as operation_scene.xml: 0.5 ms, Newton; plus elliptic cones and noslip for grasping. -->
  <option timestep="0.0005" solver="Newton" iterations="100" tolerance="1e-10"
          integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <map znear="0.001"/>
    <quality shadowsize="4096"/>
  </visual>

  <statistic center="{fmt(level)}" extent="0.25"/>

  <asset>
    <model name="dvrk_tool" file="hello_unity.xml"/>
    <texture name="backdrop" type="2d" builtin="checker" rgb1="0.30 0.12 0.12" rgb2="0.36 0.15 0.15"
             width="256" height="256"/>
    <material name="backdrop_mat" texture="backdrop" texrepeat="8 8"/>
    <!-- open surface: shell inertia, otherwise MuJoCo rejects its "volume" -->
    <mesh name="cavity_mesh" file="cavity.obj" inertia="shell"/>
    <material name="tissue" rgba="{fmt(CAVITY_RGBA)}" specular="0.6" shininess="0.7"/>
  </asset>
  <include file="dual_tool/operation_assets.xml"/>

  <worldbody>
    <!-- Lights inside the cavity (it is 0.24 m tall): from outside, the dome would shadow everything. -->
    <light name="key" pos="0 -0.12 0.2" dir="0 0.5 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <light name="fill" pos="0 0.15 0.18" dir="0 -0.6 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <!-- Physical floor for pieces that leave the board; hidden so the cavity floor shows. -->
    <geom name="ground" type="plane" size="0.6 0.6 0.01" pos="0 0 {bottom_z:.6g}" material="backdrop_mat"
          group="3" rgba="0 0 0 0"/>

    <!-- Visual only: the tool shafts cross it like ports, so it must not collide. -->
    <body name="cavity_body">
      <geom name="cavity" type="mesh" mesh="cavity_mesh" material="tissue" group="1"
            contype="0" conaffinity="0" mass="0"/>
    </body>

    <camera name="endoscope" pos="{fmt(cam_pos)}" xyaxes="{fmt(camera_xyaxes(cam_pos, cam_target))}" fovy="{CAM_FOVY:g}"/>

    <!-- Board centred on the origin; operation_scene.xml places it at {fmt(centre_xy)}. -->
    <frame name="operation_mount" pos="{fmt([-centre_xy[0], -centre_xy[1], 0.0])}">
      <include file="dual_tool/operation_bodies.xml"/>
    </frame>

    <!-- Silver tray behind the board's far-left corner, in the board-centred world frame. -->
    <include file="dual_tool/trays.xml"/>

{chr(10).join(frames)}
  </worldbody>

  <!-- Port servos (the tools' own roll/pitch/jaw actuators come from hello_unity.xml). -->
  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>
""")


def add_home_key(path):
    """"home": everything at qpos0 (pieces where operation_scene.xml puts them,
    ports centred) but the jaws slightly open; every position actuator starts at
    its joint's home value so nothing jumps on the first step."""
    m = mujoco.MjModel.from_xml_path(str(path))
    qpos = m.qpos0.copy()
    for j in range(m.njnt):
        if "joint_gripper" in m.joint(j).name:
            qpos[m.jnt_qposadr[j]] = JAW_HOME
    ctrl = [qpos[m.jnt_qposadr[m.actuator_trnid[a][0]]] for a in range(m.nu)]
    text = path.read_text().replace("</mujoco>\n", f"""
  <!-- Bridge loads "home" on start and on reset (generated from the compiled model). -->
  <keyframe>
    <key name="home" qpos="{fmt(qpos)}" ctrl="{fmt(ctrl)}"/>
  </keyframe>
</mujoco>
""")
    path.write_text(text)


def main():
    meshes, bodies = extract_operation()
    write_fragment(GEN_DIR / "operation_assets.xml", "asset", meshes)
    write_fragment(GEN_DIR / "operation_bodies.xml", None, bodies)
    op = load_operation()
    centre_xy, bottom_z, level_z, size = measure_board(op)
    unity_objs = export_unity_meshes(op) if UNITY_MESH_DIR.parent.is_dir() else []
    cavity_files = write_cavity(bottom_z - 0.0005)  # just under the board, no z-fighting
    level = np.array([0.0, 0.0, level_z])
    assert inside_cavity(level + CAM_POS) < 0.9, "camera outside (or on) the cavity wall"
    for name, spec in TOOLS.items():
        base, _ = tool_frame(level + spec["tip"], spec)
        assert inside_cavity(base) > 1.1, f"{name} tool base inside the cavity: no port to cross"
    write_trays(GEN_DIR / "trays.xml", size, bottom_z)
    scene = MJCF_DIR / "dual_tool_scene.xml"
    write_scene_xml(scene, centre_xy, bottom_z, level_z)
    add_home_key(scene)
    if unity_objs:
        unity_objs.append(write_unity_layout(scene, op))

    print(f"board:  {size[0]*1e3:.0f} x {size[1]*1e3:.0f} mm, {len(bodies) - 1} pieces, "
          f"pieces level z = {level_z*1e3:.1f} mm, ground z = {bottom_z*1e3:.1f} mm")
    for name, spec in TOOLS.items():
        port, _, _ = find_port(level + spec["tip"], spec)
        print(f"tool {name:5s}: jaws at {fmt(np.add(spec['tip'], [0, 0, level_z]) * 1e3)} mm, port at {fmt(port * 1e3)} mm")
    for p in [GEN_DIR / "operation_assets.xml", GEN_DIR / "operation_bodies.xml", GEN_DIR / "trays.xml",
              scene] + cavity_files:
        print(f"wrote:  {p.relative_to(REPO_ROOT)}")
    if unity_objs:
        print(f"wrote:  {len(unity_objs) - 1} OBJ+MTL and dual_tool_layout.json in {UNITY_MESH_DIR.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()

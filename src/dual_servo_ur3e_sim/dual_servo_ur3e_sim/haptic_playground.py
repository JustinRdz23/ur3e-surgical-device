import argparse
import time
from fnmatch import fnmatch
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import rtde_control
import rtde_receive
import trimesh
from trimesh.proximity import ProximityQuery

ROBOT_IPS = {
    "ur3": "192.168.0.1",
    "ur3e": "192.168.0.3",
}
MJCF_PATH = Path(__file__).resolve().parent.parent / "mjcf" / "haptic_playground.xml"

# ---------------------------------------------------------------- UR force mode
TASK_FRAME = [0, 0, 0, 0, 0, 0]
SELECTION_VECTOR = [1, 1, 1, 1, 1, 1]
WRENCH = [0, 0, 0, 0, 0, 0]  # [Fx, Fy, Fz, Tx, Ty, Tz], base frame
FORCE_TYPE = 2
LIMITS = [0.1, 0.1, 1.5, 3.14, 3.14, 0.5]
DAMPING = 0.004
GAIN_SCALING = 1.0

CONTROL_PERIOD_S = 0.002
RENDER_EVERY_N_STEPS = 20
PRINT_EVERY_N_STEPS = 100
STARTUP_DELAY_S = 2.0

# ---------------------------------------------------------------- frames
Q_OFFSET = np.array([0.0, 0.0, 1.0, 0.0])
Q_OFFSET_INV = np.array([Q_OFFSET[0], -Q_OFFSET[1], -Q_OFFSET[2], -Q_OFFSET[3]])
FRAME_OFFSET_POS = np.array([0, 0.3, 0.6])

# Default motion scale: sim displacement = MOTION_SCALE * robot displacement,
# measured from the TCP pose at startup. Override with --scale.
MOTION_SCALE = 2

# ---------------------------------------------------------------- visuals
ARROW_LENGTH_SCALE = 0.01    # m per N
TORQUE_ARROW_SCALE = 0.15    # m per N*m
ARROW_WIDTH = 0.004

# ---------------------------------------------------------------- god-object
SPHERE_RADIUS = 0.03         # overwritten from the MJCF
PROJECTION_ITERS = 6
FORCE_SCALE = 0.6
MAX_FORCE = 100.0
INTERNAL_MAX_FORCE = 100.0

# ---------------------------------------------------------------- torque haptics
# Effective lever arm between the contact patch and the TCP. The physical value
# would be the sphere radius (10 mm), which gives very small torques, so it is
# enlarged here. Raise it for a stronger torque feel.
TORQUE_LEVER = 0.03          # m
TORQUE_SCALE = 1.0
MAX_TORQUE = 1.5             # N*m, clip on the commanded torque
OMEGA_EPS = 0.2              # rad/s, smoothing width of the torsional Coulomb friction

# ---------------------------------------------------------------- material model
D_REF = 0.005                # m, depth scale for nonlinear (hardening) stiffness
TANGENT_DAMP_RATIO = 0.25    # tangential damping = ratio * normal damping
ZONE_RAMP = 0.004            # m, ramp-in depth for volume zones (avoids force steps)


@dataclass(frozen=True)
class HapticMaterial:
    name: str
    stiffness: float = 3000.0      # N/m, normal (and tangential) spring
    damping: float = 20.0          # N/(m/s), normal damping
    friction: float = 0.3          # Coulomb mu, 0 = ice
    nonlinear: float = 0.0         # hardening: F = k*d*(1 + nonlinear*(d/D_REF)^2)
    texture_amp: float = 0.0       # relative modulation of the normal force
    texture_freq: float = 0.0      # cycles per meter
    viscosity: float = 0.0         # N/(m/s), drag inside volume zones
    rot_viscosity: float = 0.0     # N*m/(rad/s), rotational drag inside volume zones


MARBLE = HapticMaterial("marble", stiffness=4000, damping=20, friction=0.15)
WALNUT = HapticMaterial("walnut", stiffness=3500, damping=20, friction=0.30)
OAK = HapticMaterial("oak", stiffness=3500, damping=20, friction=0.45)
RUBBER = HapticMaterial("rubber", stiffness=2500, damping=25, friction=1.00)
SPONGE = HapticMaterial("sponge", stiffness=500, damping=12, friction=0.80, nonlinear=1.0)
GLASS = HapticMaterial("glass", stiffness=4000, damping=20, friction=0.03)
PORCELAIN = HapticMaterial("porcelain", stiffness=4000, damping=20, friction=0.12)
FELT = HapticMaterial("felt", stiffness=3000, damping=20, friction=0.60, texture_amp=0.05, texture_freq=200)
CORK = HapticMaterial("cork", stiffness=2500, damping=20, friction=0.70, texture_amp=0.10, texture_freq=180)
STEEL = HapticMaterial("steel", stiffness=4000, damping=20, friction=0.20)
LINEN = HapticMaterial("linen", stiffness=3000, damping=20, friction=0.45, texture_amp=0.06, texture_freq=220)
GEL = HapticMaterial("gel", viscosity=18.0, rot_viscosity=0.04)

FLOOR_MATERIAL = MARBLE  # plinth top outside any liner

# Geom name pattern -> (kind, material). Kinds:
#   solid : collision obstacle for the god-object
#   liner : floor patch (xy rectangle) that sets the floor material
#   zone  : volume with viscous drag, no surface
RULES = [
    ("wall_*", "solid", WALNUT),
    ("divider_*", "solid", WALNUT),
    ("sponge_geom", "solid", SPONGE),
    ("rubber_geom", "solid", RUBBER),
    ("glass_geom", "solid", GLASS),
    ("ribs_plate", "solid", OAK),
    ("rib[0-9]", "solid", OAK),
    ("bunny_geom", "solid", PORCELAIN),
    ("liner_sponge", "liner", FELT),
    ("liner_rubber", "liner", CORK),
    ("liner_glass", "liner", STEEL),
    ("liner_ribs", "liner", FELT),
    ("liner_bunny", "liner", LINEN),
    ("liner_gel", "liner", STEEL),
    ("gel_geom", "zone", GEL),
]


# ====================================================================== obstacles
class BoxObstacle:
    """Oriented box. Returns the closest surface point, with face selection by
    the previous proxy side when the query point is inside (no tunneling)."""

    def __init__(self, name, material, center, rot, half):
        self.name, self.material = name, material
        self.center, self.rot, self.half = center, rot, half
        ext = np.abs(rot) @ half
        self.lo, self.hi = center - ext, center + ext

    def closest(self, p, p_prev=None):
        local = self.rot.T @ (p - self.center)
        half = self.half
        if np.all(np.abs(local) <= half):
            # inside: pick the face on the side the previous proxy was on
            axis = None
            if p_prev is not None:
                lp = self.rot.T @ (p_prev - self.center)
                out = np.abs(lp) - half
                if np.max(out) > 0.0:
                    axis = int(np.argmax(out))
                    sign = 1.0 if lp[axis] >= 0.0 else -1.0
            if axis is None:
                axis = int(np.argmin(half - np.abs(local)))
                sign = 1.0 if local[axis] >= 0.0 else -1.0
            cp_local = local.copy()
            cp_local[axis] = sign * half[axis]
            n_local = np.zeros(3)
            n_local[axis] = sign
        else:
            cp_local = np.clip(local, -half, half)
            diff = local - cp_local
            n_local = diff / np.linalg.norm(diff)
        cp = self.center + self.rot @ cp_local
        n = self.rot @ n_local
        return cp, float(np.linalg.norm(p - cp)), n, n


class SphereObstacle:
    def __init__(self, name, material, center, radius):
        self.name, self.material = name, material
        self.center, self.radius = center, radius
        self.lo, self.hi = center - radius, center + radius

    def closest(self, p, p_prev=None):
        d = p - self.center
        dl = np.linalg.norm(d)
        u = d / dl if dl > 1e-9 else np.array([0.0, 0.0, 1.0])
        cp = self.center + u * self.radius
        return cp, abs(dl - self.radius), u, u


class MeshObstacle:
    """Triangle-mesh obstacle from a static mesh geom (e.g. the bunny)."""

    def __init__(self, model, data, geom_id, name, material):
        self.name, self.material = name, material
        mesh_id = int(model.geom_dataid[geom_id])
        v0, nv = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
        f0, nf = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
        verts = np.array(model.mesh_vert[v0:v0 + nv], dtype=float)
        faces = np.array(model.mesh_face[f0:f0 + nf], dtype=int)
        rot = np.array(data.geom_xmat[geom_id]).reshape(3, 3)
        pos = np.array(data.geom_xpos[geom_id])
        verts = verts @ rot.T + pos

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        if not mesh.is_watertight:
            print("WARNING: mesh is not watertight; inside/outside tests may be unreliable.")
        print(f"Mesh '{name}': {len(mesh.faces)} faces, bounds={np.round(mesh.bounds, 3).tolist()}")
        if len(mesh.faces) > 10000:
            print("WARNING: >10k faces may be too slow for a 500 Hz loop. Consider decimating.")
        self.mesh = mesh
        self.lo, self.hi = mesh.bounds[0].copy(), mesh.bounds[1].copy()
        self.query = ProximityQuery(mesh)
        self.vertex_normals = np.array(mesh.vertex_normals)

    def closest(self, p, p_prev=None):
        cp, dist, tri = self.query.on_surface(np.asarray(p, dtype=float).reshape(1, 3))
        cp = cp[0]
        tri = int(tri[0])
        n_face = self.mesh.face_normals[tri]

        tri_pts = self.mesh.triangles[tri]
        bary = trimesh.triangles.points_to_barycentric(tri_pts[None], cp[None])[0]
        bary = np.clip(bary, 0.0, 1.0)
        s = bary.sum()
        if s > 1e-9:
            bary = bary / s
            n_smooth = bary @ self.vertex_normals[self.mesh.faces[tri]]
            n_len = np.linalg.norm(n_smooth)
            n_smooth = n_smooth / n_len if n_len > 1e-9 else n_face
        else:
            n_smooth = n_face
        return cp, float(dist[0]), n_face, n_smooth


class BoxZone:
    """Box-shaped volume with drag (gel). No collision surface."""

    def __init__(self, name, material, center, rot, half):
        self.name, self.material = name, material
        self.center, self.rot, self.half = center, rot, half

    def depth_factor(self, p):
        local = self.rot.T @ (p - self.center)
        depth = float(np.min(self.half - np.abs(local)))
        if depth <= 0.0:
            return 0.0
        return min(1.0, depth / ZONE_RAMP)


class Scene:
    """Built from the compiled MJCF using the RULES table, so XML and haptics stay in sync."""

    def __init__(self, model, data):
        mujoco.mj_forward(model, data)
        self.obstacles, self.liners, self.zones = [], [], []

        for gid in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if not name:
                continue
            rule = next(((k, m) for pat, k, m in RULES if fnmatch(name, pat)), None)
            if rule is None:
                continue
            kind, mat = rule
            gtype = model.geom_type[gid]
            center = np.array(data.geom_xpos[gid], dtype=float)
            rot = np.array(data.geom_xmat[gid], dtype=float).reshape(3, 3)
            size = np.array(model.geom_size[gid], dtype=float)

            if kind == "solid":
                if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                    self.obstacles.append(BoxObstacle(name, mat, center, rot, size))
                elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                    self.obstacles.append(SphereObstacle(name, mat, center, float(size[0])))
                elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
                    self.obstacles.append(MeshObstacle(model, data, gid, name, mat))
                else:
                    raise RuntimeError(f"Geom '{name}': unsupported type for a solid obstacle.")
            elif kind == "liner":
                self.liners.append((center[:2].copy(), size[:2].copy(), mat))
            elif kind == "zone":
                self.zones.append(BoxZone(name, mat, center, rot, size))

        self.lo = np.array([o.lo for o in self.obstacles])
        self.hi = np.array([o.hi for o in self.obstacles])
        print(f"Scene: {len(self.obstacles)} obstacles, {len(self.liners)} liners, {len(self.zones)} zones")

    def near(self, p, radius):
        mask = np.all((p >= self.lo - radius) & (p <= self.hi + radius), axis=1)
        return [self.obstacles[i] for i in np.nonzero(mask)[0]]

    def floor_material(self, p):
        for c, h, mat in self.liners:
            if abs(p[0] - c[0]) <= h[0] and abs(p[1] - c[1]) <= h[1]:
                return mat
        return FLOOR_MATERIAL

    def zone_at(self, p):
        best, best_s = None, 0.0
        for z in self.zones:
            s = z.depth_factor(p)
            if s > best_s:
                best, best_s = z, s
        return best, best_s


# ====================================================================== helpers
def rotvec_to_quat(rotvec):
    """UR rotation vector (axis-angle) to MuJoCo quaternion [w, x, y, z]."""
    angle = np.linalg.norm(rotvec)
    quat = np.zeros(4)
    if angle < 1e-6:
        quat[0] = 1.0
    else:
        axis = rotvec / angle
        quat[0] = np.cos(angle / 2.0)
        quat[1:4] = axis * np.sin(angle / 2.0)
    return quat


def rot_vec(vec, quat):
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(vec, dtype=float), quat)
    return out


def device_position(pose, ref_pose, scale):
    """Sim-frame device position. Motion is scaled about the reference pose, so
    the sim starts at the same place for any scale."""
    ref = np.array(ref_pose[0:3], dtype=float)
    delta = np.array(pose[0:3], dtype=float) - ref
    return rot_vec(ref, Q_OFFSET) + FRAME_OFFSET_POS + scale * rot_vec(delta, Q_OFFSET)


def project_god_object(scene, p_device, p_proxy_prev, sphere_radius, use_floor=True):
    """Projects the proxy out of all obstacles (and the z=0 floor).

    Returns (p_proxy, contacts) where contacts maps a key (obstacle name or
    'floor') to (material, normal, shaded_normal).
    """
    contacts = {}
    p = p_device.copy()
    up = np.array([0.0, 0.0, 1.0])

    def clamp_floor(point):
        if use_floor and point[2] < sphere_radius:
            point[2] = sphere_radius
            contacts["floor"] = (scene.floor_material(point), up, up)
        return point

    p = clamp_floor(p)

    for _ in range(PROJECTION_ITERS):
        moved = False
        for obs in scene.near(p, sphere_radius):
            cp, dist, n_face, n_smooth = obs.closest(p, p_proxy_prev)
            to_p = p - cp
            facing_out = np.dot(to_p, n_face) >= 0.0

            if facing_out and dist >= sphere_radius:
                continue  # free space for this obstacle

            if facing_out and dist > 1e-9:
                n = to_p / dist
            else:
                side = np.dot(p_proxy_prev - cp, n_face)
                n = n_face if side >= 0.0 else -n_face

            n_shaded = n_smooth if np.dot(n_smooth, n) >= 0.0 else -n_smooth
            if np.dot(n_shaded, n) < 0.2:
                n_shaded = n

            p = cp + n * sphere_radius
            moved = True
            contacts[obs.name] = (obs.material, n, n_shaded)
            p = clamp_floor(p)
        if not moved:
            break

    return p, contacts


class FrictionState:
    """Anchor point for the stick-slip (bristle / friction-cone) model."""

    def __init__(self):
        self.anchor = None
        self.key = None

    def reset(self):
        self.anchor = None
        self.key = None


def texture_factor(mat, p):
    if mat.texture_amp <= 0.0 or mat.texture_freq <= 0.0:
        return 1.0
    w = 2.0 * np.pi * mat.texture_freq
    return 1.0 + mat.texture_amp * np.sin(w * p[0]) * np.sin(w * p[1])


def contact_response(mat, key, p_proxy, depth, v, w, n, fric, use_friction):
    """Force and torque on the device from one surface contact (sim frame).

    Friction cone: a tangential spring k_t = stiffness pulls the device toward
    an anchor stuck to the surface. Its magnitude is clamped to mu * Fn. The
    anchor is dragged along when it slips, giving stick-slip.

    Returns (force, torque, slip_offset). slip_offset = proxy - anchor
    (tangential), used to draw a proxy that lags behind during sticking.
    """
    # Normal spring (with optional hardening and texture)
    fn_spring = mat.stiffness * depth * (1.0 + mat.nonlinear * (depth / D_REF) ** 2)
    fn_spring *= texture_factor(mat, p_proxy)

    v_n = float(np.dot(v, n))
    v_t = v - v_n * n
    fn = max(0.0, fn_spring - mat.damping * v_n)  # never pull into the surface

    # Friction cone
    mu = mat.friction if use_friction else 0.0
    if fric.anchor is None or fric.key != key:
        fric.anchor = p_proxy.copy()
        fric.key = key
    e = p_proxy - fric.anchor
    e_t = e - n * np.dot(e, n)
    k_t = mat.stiffness
    e_max = mu * fn_spring / k_t
    e_len = float(np.linalg.norm(e_t))
    if e_len > e_max:
        e_t = e_t * (e_max / e_len) if e_len > 1e-12 else np.zeros(3)
    fric.anchor = p_proxy - e_t
    f_friction = -k_t * e_t

    f_tangent = f_friction - TANGENT_DAMP_RATIO * mat.damping * v_t
    force = fn * n + f_tangent

    # Torque: tangential force acts at the contact patch, a lever arm below the TCP
    lever = -n * TORQUE_LEVER
    torque = np.cross(lever, f_tangent)
    # Torsional (spin) friction about the contact normal, smooth Coulomb
    w_n = float(np.dot(w, n))
    torque += -n * (mu * fn_spring * TORQUE_LEVER) * np.tanh(w_n / OMEGA_EPS)

    return force, torque, e_t


def draw_arrows(viewer, start, force_vec, torque_vec):
    scn = viewer.user_scn
    count = 0
    specs = (
        (force_vec, ARROW_LENGTH_SCALE, [1.0, 0.0, 0.0, 1.0]),
        (torque_vec, TORQUE_ARROW_SCALE, [0.1, 0.9, 0.2, 1.0]),
    )
    for vec, scale, rgba in specs:
        if start is None or np.linalg.norm(vec) < 1e-6:
            continue
        mujoco.mjv_initGeom(
            scn.geoms[count],
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(
            scn.geoms[count], mujoco.mjtGeom.mjGEOM_ARROW, ARROW_WIDTH, start, start + vec * scale
        )
        count += 1
    scn.ngeom = count


# ====================================================================== main
def main():
    global SPHERE_RADIUS
    parser = argparse.ArgumentParser(description="Haptic playground: god-object, materials, friction, torque.")
    parser.add_argument("--robot", choices=ROBOT_IPS, default="ur3e")
    parser.add_argument("--mjcf", default=str(MJCF_PATH), help="path to the playground MJCF")
    parser.add_argument("--no-floor", action="store_true", help="disable the z=0 floor constraint")
    parser.add_argument("--no-force-shading", action="store_true")
    parser.add_argument("--no-friction", action="store_true", help="frictionless surfaces")
    parser.add_argument("--no-torque", action="store_true", help="send zero torque to the robot")
    parser.add_argument("--scale", type=float, default=MOTION_SCALE,
                        help="sim motion / robot motion (2 = sim moves twice as far). Default: %(default)s")
    args = parser.parse_args()
    robot_ip = ROBOT_IPS[args.robot]

    motion_scale = args.scale
    if motion_scale <= 0.0:
        raise SystemExit("--scale must be > 0")

    use_floor = not args.no_floor
    use_shading = not args.no_force_shading
    use_friction = not args.no_friction
    use_torque = not args.no_torque

    model = mujoco.MjModel.from_xml_path(args.mjcf)
    data = mujoco.MjData(model)

    scene = Scene(model, data)

    sphere_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
    if sphere_id < 0:
        raise RuntimeError("Could not find body named 'sphere' in the MJCF.")
    sphere_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sphere_geom")
    if sphere_geom_id < 0:
        raise RuntimeError("Could not find geom named 'sphere_geom' in the MJCF.")
    SPHERE_RADIUS = float(model.geom_size[sphere_geom_id][0])
    print(f"Sphere radius from MJCF: {SPHERE_RADIUS * 1000:.1f} mm")

    print(f"Connecting to {args.robot.upper()} at {robot_ip}...")
    rtde_c = rtde_control.RTDEControlInterface(robot_ip)
    rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)

    time.sleep(1.0)

    rtde_c.zeroFtSensor()
    rtde_c.forceModeSetDamping(DAMPING)
    rtde_c.forceModeSetGainScaling(GAIN_SCALING)

    running = True
    startup_complete = False
    step_count = 0

    p_proxy = None
    prev_time = None
    fric = FrictionState()
    ref_pose = list(rtde_r.getActualTCPPose())  # motion is scaled about this pose
    program_start_time = time.time()

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while running and viewer.is_running():
                loop_start = time.time()

                current_pose = rtde_r.getActualTCPPose()

                # --- 1. Device position (unconstrained hand target) ---
                pos_transformed = device_position(current_pose, ref_pose, motion_scale)
                data.mocap_pos[0] = pos_transformed

                # --- 2. Device orientation ---
                quat_tcp = rotvec_to_quat(np.array(current_pose[3:6]))
                quat_transformed = np.zeros(4)
                mujoco.mju_mulQuat(quat_transformed, Q_OFFSET, quat_tcp)
                data.mocap_quat[0] = quat_transformed

                elapsed_since_start = time.time() - program_start_time

                if not startup_complete:
                    WRENCH[0:6] = [0.0] * 6
                    data.xfrc_applied[sphere_id, :] = 0.0

                    if elapsed_since_start >= STARTUP_DELAY_S:
                        p_proxy, _ = project_god_object(
                            scene,
                            p_device=data.mocap_pos[0].copy(),
                            p_proxy_prev=data.mocap_pos[0].copy(),
                            sphere_radius=SPHERE_RADIUS,
                            use_floor=use_floor,
                        )
                        data.qpos[0:3] = p_proxy
                        data.qpos[3:7] = data.mocap_quat[0]
                        data.qvel[0:6] = 0.0
                        mujoco.mj_forward(model, data)

                        prev_time = time.time()
                        startup_complete = True

                        print("\n==========================================")
                        print("HAPTIC PLAYGROUND STARTED")
                        print("==========================================")
                        print(f"Friction:     {'on' if use_friction else 'off'}")
                        print(f"Torque:       {'on' if use_torque else 'off'} (lever {TORQUE_LEVER * 1000:.0f} mm)")
                        print(f"Motion scale: {motion_scale:.2f}x (felt stiffness ~ k / scale^2)")
                        print("==========================================\n")

                    elapsed = time.time() - loop_start
                    if CONTROL_PERIOD_S - elapsed > 0:
                        time.sleep(CONTROL_PERIOD_S - elapsed)
                    continue

                rtde_c.forceMode(TASK_FRAME, SELECTION_VECTOR, WRENCH, FORCE_TYPE, LIMITS)

                now = time.time()
                dt = max(now - prev_time, 1e-4)
                prev_time = now

                p_device = data.mocap_pos[0].copy()

                # Device twist from the controller, rotated into the sim frame
                speed = rtde_r.getActualTCPSpeed()
                v_dev = motion_scale * rot_vec(speed[0:3], Q_OFFSET)
                w_dev = rot_vec(speed[3:6], Q_OFFSET)

                p_proxy_next, contacts = project_god_object(
                    scene,
                    p_device=p_device,
                    p_proxy_prev=p_proxy,
                    sphere_radius=SPHERE_RADIUS,
                    use_floor=use_floor,
                )
                proxy_vel = (p_proxy_next - p_proxy) / dt
                p_proxy = p_proxy_next

                pen_vec = p_proxy - p_device
                pen_depth = float(np.linalg.norm(pen_vec))

                force_world = np.zeros(3)
                torque_world = np.zeros(3)
                p_visual = p_proxy
                mat_name = "-"

                # --- Surface contact ---
                if contacts and pen_depth > 1e-6:
                    key = max(contacts, key=lambda k: float(np.dot(contacts[k][1], pen_vec)))
                    mat = contacts[key][0]
                    mat_name = mat.name
                    if use_shading and len(contacts) == 1:
                        n = contacts[key][2]
                    else:
                        n = pen_vec / pen_depth
                    f, tau, slip = contact_response(
                        mat, key, p_proxy, pen_depth, v_dev, w_dev, n, fric, use_friction
                    )
                    force_world += f
                    torque_world += tau
                    p_visual = p_proxy - slip  # proxy lags behind while sticking
                else:
                    fric.reset()

                # --- Volume zones (gel) ---
                zone, s = scene.zone_at(p_device)
                if zone is not None:
                    force_world += -zone.material.viscosity * s * v_dev
                    torque_world += -zone.material.rot_viscosity * s * w_dev
                    mat_name = zone.material.name if mat_name == "-" else f"{mat_name}+{zone.material.name}"

                force_world = np.clip(force_world, -INTERNAL_MAX_FORCE, INTERNAL_MAX_FORCE)
                if not use_torque:
                    torque_world = np.zeros(3)

                # Visual proxy
                data.qpos[0:3] = p_visual
                data.qpos[3:7] = data.mocap_quat[0]
                data.qvel[0:3] = proxy_vel
                data.qvel[3:6] = 0.0
                data.xfrc_applied[sphere_id, :] = 0.0
                mujoco.mj_forward(model, data)

                # To robot frame, scale, limit
                # Power conservation: F_robot * dx_robot = F_sim * dx_sim, so F_robot = F_sim / scale
                force_robot = np.clip(
                    rot_vec(force_world, Q_OFFSET_INV) * FORCE_SCALE / motion_scale, -MAX_FORCE, MAX_FORCE
                )
                torque_robot = np.clip(
                    rot_vec(torque_world, Q_OFFSET_INV) * TORQUE_SCALE, -MAX_TORQUE, MAX_TORQUE
                )

                WRENCH[0:3] = force_robot.tolist()
                WRENCH[3:6] = torque_robot.tolist()

                step_count += 1

                if step_count % PRINT_EVERY_N_STEPS == 0:
                    print(
                        f"Step {step_count} | {mat_name:<10} | pen={pen_depth * 1000:.2f} mm | "
                        f"F={np.round(force_robot, 2)} N | T={np.round(torque_robot, 3)} Nm | "
                        f"loop={(time.time() - loop_start) * 1000:.2f} ms"
                    )

                if step_count % RENDER_EVERY_N_STEPS == 0:
                    with viewer.lock():
                        draw_arrows(viewer, p_visual, force_world, torque_world)
                    viewer.sync()

                elapsed = time.time() - loop_start
                if CONTROL_PERIOD_S - elapsed > 0:
                    time.sleep(CONTROL_PERIOD_S - elapsed)

    finally:
        rtde_c.forceModeStop()
        rtde_c.stopScript()


if __name__ == "__main__":
    main()
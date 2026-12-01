import argparse
import time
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
MJCF_PATH = Path(__file__).resolve().parent.parent / "mjcf" / "bunny_test.xml"

TASK_FRAME = [0, 0, 0, 0, 0, 0]
SELECTION_VECTOR = [1, 1, 1, 1, 1, 1]
WRENCH = [0, 0, 0, 0, 0, 0]
FORCE_TYPE = 2
LIMITS = [0.1, 0.1, 1.5, 3.14, 3.14, 0.5]
DAMPING = 0.004
GAIN_SCALING = 1.0

CONTROL_PERIOD_S = 0.002
RENDER_EVERY_N_STEPS = 20
PRINT_EVERY_N_STEPS = 100

STARTUP_DELAY_S = 2.0

Q_OFFSET = np.array([0.0, 0.0, 1.0, 0.0])
Q_OFFSET_INV = np.array([
    Q_OFFSET[0],
    -Q_OFFSET[1],
    -Q_OFFSET[2],
    -Q_OFFSET[3],
])

FRAME_OFFSET_POS = np.array([0.0, 0.0, 0.8])

ARROW_LENGTH_SCALE = 0.01
ARROW_WIDTH = 0.004

SPHERE_RADIUS = 0.03
PROJECTION_ITERS = 4  # constraint-resolution passes per step (handles edges/corners)

# God-object spring-damper gains (tune higher for firmer wall feel)
STIFFNESS_LIN = 4000.0
DAMPING_LIN = 20.0
FORCE_SCALE = 0.6
MAX_FORCE = 100.0
INTERNAL_MAX_FORCE = 100.0


class MeshObstacle:
    """Triangle-mesh obstacle taken from a mesh geom of the loaded MJCF.

    Scale, rotation and position come from the compiled MuJoCo model, so the
    haptic surface always matches what is rendered. The geom must be static.
    """

    def __init__(self, model, data, geom_name):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if geom_id < 0:
            raise RuntimeError(f"Could not find geom named '{geom_name}' in the MJCF.")
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            raise RuntimeError(f"Geom '{geom_name}' is not a mesh geom.")

        mesh_id = int(model.geom_dataid[geom_id])
        v0, nv = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
        f0, nf = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
        verts = np.array(model.mesh_vert[v0:v0 + nv], dtype=float)
        faces = np.array(model.mesh_face[f0:f0 + nf], dtype=int)

        # Place mesh in the world using the geom's pose
        mujoco.mj_forward(model, data)
        rot = np.array(data.geom_xmat[geom_id]).reshape(3, 3)
        pos = np.array(data.geom_xpos[geom_id])
        verts = verts @ rot.T + pos

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        if not mesh.is_watertight:
            print("WARNING: mesh is not watertight; inside/outside tests may be unreliable.")
        print(f"Mesh loaded: {len(mesh.faces)} faces, bounds={np.round(mesh.bounds, 3).tolist()}")
        if len(mesh.faces) > 10000:
            print("WARNING: >10k faces may be too slow for a 500 Hz loop. Consider decimating.")
        self.mesh = mesh
        self.query = ProximityQuery(mesh)
        self.vertex_normals = np.array(mesh.vertex_normals)  # smooth, merged-vertex normals

    def closest(self, p):
        """Returns (closest_point, distance, face_normal, smooth_normal) for point p.

        smooth_normal is the vertex normals interpolated (barycentric) at the
        closest point, used for force shading.
        """
        cp, dist, tri = self.query.on_surface(np.asarray(p, dtype=float).reshape(1, 3))
        cp = cp[0]
        tri = int(tri[0])
        n_face = self.mesh.face_normals[tri]

        tri_pts = self.mesh.triangles[tri]
        bary = trimesh.triangles.points_to_barycentric(tri_pts[None], cp[None])[0]
        bary = np.clip(bary, 0.0, 1.0)
        bary_sum = bary.sum()
        if bary_sum > 1e-9:
            bary = bary / bary_sum
            n_smooth = bary @ self.vertex_normals[self.mesh.faces[tri]]
            n_len = np.linalg.norm(n_smooth)
            n_smooth = n_smooth / n_len if n_len > 1e-9 else n_face
        else:
            n_smooth = n_face

        return cp, float(dist[0]), n_face, n_smooth


def rotvec_to_quat(rotvec):
    """Converts a rotation vector (Axis-Angle) from UR RTDE to a MuJoCo quaternion [w, x, y, z]."""
    angle = np.linalg.norm(rotvec)
    quat = np.zeros(4)
    if angle < 1e-6:
        quat[0] = 1.0
    else:
        axis = rotvec / angle
        half_angle = angle / 2.0
        quat[0] = np.cos(half_angle)
        quat[1:4] = axis * np.sin(half_angle)
    return quat


def project_god_object(obstacle, p_device, p_proxy_prev, sphere_radius, use_floor=True):
    """Projects the proxy onto/outside a triangle mesh (and optional floor at z=0).

    The previous proxy position decides which side of the surface the proxy
    belongs on, so the proxy does not tunnel through thin walls.

    Returns (p_proxy, in_contact, normal_out, shaded_normal_out).
    normal_out is the geometric contact normal; shaded_normal_out uses
    interpolated vertex normals for smooth force direction.
    """
    in_contact = False
    normal_sum = np.zeros(3)
    shaded_sum = np.zeros(3)
    floor_min_z = sphere_radius

    p = p_device.copy()

    def clamp_floor(point):
        nonlocal in_contact, normal_sum, shaded_sum
        if use_floor and point[2] < floor_min_z:
            point[2] = floor_min_z
            in_contact = True
            normal_sum += np.array([0.0, 0.0, 1.0])
            shaded_sum += np.array([0.0, 0.0, 1.0])
        return point

    p = clamp_floor(p)

    for _ in range(PROJECTION_ITERS):
        cp, dist, n_face, n_smooth = obstacle.closest(p)
        to_p = p - cp
        facing_out = np.dot(to_p, n_face) >= 0.0

        if facing_out and dist >= sphere_radius:
            break  # free space, constraint satisfied

        if facing_out and dist > 1e-9:
            # Outside the surface but closer than the sphere radius
            n = to_p / dist
        else:
            # Inside the mesh: push out on the side the previous proxy was on
            side = np.dot(p_proxy_prev - cp, n_face)
            n = n_face if side >= 0.0 else -n_face

        # Shaded normal: interpolated normal on the same side as the geometric one
        n_shaded = n_smooth if np.dot(n_smooth, n) >= 0.0 else -n_smooth
        if np.dot(n_shaded, n) < 0.2:  # too far from geometric normal, don't trust it
            n_shaded = n

        p = cp + n * sphere_radius
        in_contact = True
        normal_sum += n
        shaded_sum += n_shaded
        p = clamp_floor(p)

    norm_len = np.linalg.norm(normal_sum)
    normal_out = normal_sum / norm_len if norm_len > 1e-9 else np.zeros(3)
    shaded_len = np.linalg.norm(shaded_sum)
    shaded_out = shaded_sum / shaded_len if shaded_len > 1e-9 else normal_out

    return p, in_contact, normal_out, shaded_out


def draw_force_arrow(viewer, start, force_vec):
    scn = viewer.user_scn

    if start is None or np.linalg.norm(force_vec) < 1e-6:
        scn.ngeom = 0
        return

    end = start + force_vec * ARROW_LENGTH_SCALE

    mujoco.mjv_initGeom(
        scn.geoms[0],
        type=mujoco.mjtGeom.mjGEOM_ARROW,
        size=np.zeros(3),
        pos=np.zeros(3),
        mat=np.eye(3).flatten(),
        rgba=np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )

    mujoco.mjv_connector(
        scn.geoms[0],
        mujoco.mjtGeom.mjGEOM_ARROW,
        ARROW_WIDTH,
        start,
        end,
    )

    scn.ngeom = 1


def main():
    global SPHERE_RADIUS
    parser = argparse.ArgumentParser(
        description="Surface-projected god-object proxy for an arbitrary mesh, with MuJoCo and UR RTDE."
    )
    parser.add_argument("--robot", choices=ROBOT_IPS, default="ur3e",
                        help="robot to connect to (default: ur3e)")
    parser.add_argument("--mesh-geom", default="bunny_geom",
                        help="name of the static mesh geom in the MJCF to use as obstacle "
                             "(default: bunny_geom)")
    parser.add_argument("--no-floor", action="store_true",
                        help="disable the z=0 floor constraint")
    parser.add_argument("--no-force-shading", action="store_true",
                        help="disable force shading (use flat triangle normals for force direction)")
    args = parser.parse_args()
    robot_ip = ROBOT_IPS[args.robot]

    use_floor = not args.no_floor
    use_shading = not args.no_force_shading

    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    data = mujoco.MjData(model)

    obstacle = MeshObstacle(model, data, args.mesh_geom)

    sphere_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
    if sphere_id < 0:
        raise RuntimeError("Could not find body named 'sphere' in the MJCF.")

    # Use the visual sphere's radius so haptic contact matches what is rendered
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
    prev_mocap_pos = None
    prev_time = None
    program_start_time = time.time()

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while running and viewer.is_running():
                loop_start = time.time()

                current_pose = rtde_r.getActualTCPPose()

                # --- 1. Device (unconstrained hand target) Position ---
                pos_transformed = np.zeros(3)
                mujoco.mju_rotVecQuat(pos_transformed, np.array(current_pose[0:3]), Q_OFFSET)
                pos_transformed += FRAME_OFFSET_POS
                data.mocap_pos[0] = pos_transformed

                # --- 2. Rotation Transformation ---
                quat_tcp = rotvec_to_quat(np.array(current_pose[3:6]))
                quat_transformed = np.zeros(4)
                mujoco.mju_mulQuat(quat_transformed, Q_OFFSET, quat_tcp)
                data.mocap_quat[0] = quat_transformed

                elapsed_since_start = time.time() - program_start_time

                if not startup_complete:
                    WRENCH[0:3] = [0.0, 0.0, 0.0]
                    data.xfrc_applied[sphere_id, :] = 0.0

                    if elapsed_since_start >= STARTUP_DELAY_S:
                        p_proxy, _, _, _ = project_god_object(
                            obstacle,
                            p_device=data.mocap_pos[0].copy(),
                            p_proxy_prev=data.mocap_pos[0].copy(),
                            sphere_radius=SPHERE_RADIUS,
                            use_floor=use_floor,
                        )
                        data.qpos[0:3] = p_proxy
                        data.qpos[3:7] = data.mocap_quat[0]
                        data.qvel[0:3] = 0.0
                        data.qvel[3:6] = 0.0
                        mujoco.mj_forward(model, data)

                        prev_mocap_pos = data.mocap_pos[0].copy()
                        prev_time = time.time()
                        startup_complete = True

                        print("\n==========================================")
                        print("MESH GOD-OBJECT PROXY STARTED")
                        print("==========================================")
                        print(f"Stiffness:    {STIFFNESS_LIN:.2f} N/m")
                        print(f"Damping:      {DAMPING_LIN:.2f} N/(m/s)")
                        print(f"Mesh geom:    {args.mesh_geom}")
                        print("==========================================\n")

                    elapsed = time.time() - loop_start
                    sleep_time = CONTROL_PERIOD_S - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                    continue

                rtde_c.forceMode(
                    TASK_FRAME,
                    SELECTION_VECTOR,
                    WRENCH,
                    FORCE_TYPE,
                    LIMITS,
                )

                now = time.time()
                dt = max(now - prev_time, 1e-4)
                prev_time = now

                p_device = data.mocap_pos[0].copy()
                mocap_vel = (p_device - prev_mocap_pos) / dt
                prev_mocap_pos = p_device.copy()

                p_proxy_next, in_contact, n_out, n_shaded = project_god_object(
                    obstacle,
                    p_device=p_device,
                    p_proxy_prev=p_proxy,
                    sphere_radius=SPHERE_RADIUS,
                    use_floor=use_floor,
                )
                proxy_vel = (p_proxy_next - p_proxy) / dt
                p_proxy = p_proxy_next

                penetration_vec = p_proxy - p_device
                pen_depth = float(np.linalg.norm(penetration_vec))

                if in_contact and pen_depth > 1e-6:
                    if use_shading and np.linalg.norm(n_shaded) > 1e-6:
                        # Force shading: same magnitude, direction from interpolated normal
                        n_force = n_shaded
                        spring = STIFFNESS_LIN * pen_depth * n_force
                    else:
                        n_force = n_out
                        spring = STIFFNESS_LIN * penetration_vec
                    force_on_device_world = spring - DAMPING_LIN * mocap_vel
                    # Prevent negative/pulling force into the wall
                    if np.linalg.norm(n_force) > 1e-6 and np.dot(force_on_device_world, n_force) < 0.0:
                        force_on_device_world -= np.dot(force_on_device_world, n_force) * n_force
                else:
                    force_on_device_world = np.zeros(3)

                force_on_device_world = np.clip(
                    force_on_device_world,
                    -INTERNAL_MAX_FORCE,
                    INTERNAL_MAX_FORCE,
                )

                data.qpos[0:3] = p_proxy
                data.qpos[3:7] = data.mocap_quat[0]
                data.qvel[0:3] = proxy_vel
                data.qvel[3:6] = 0.0
                data.xfrc_applied[sphere_id, :] = 0.0
                mujoco.mj_forward(model, data)

                force_robot_frame = np.zeros(3)
                mujoco.mju_rotVecQuat(
                    force_robot_frame,
                    force_on_device_world,
                    Q_OFFSET_INV,
                )

                force_robot_scaled = force_robot_frame * FORCE_SCALE
                force_robot_limited = np.clip(
                    force_robot_scaled,
                    -MAX_FORCE,
                    MAX_FORCE,
                )

                WRENCH[0:3] = force_robot_limited.tolist()

                step_count += 1

                if step_count % PRINT_EVERY_N_STEPS == 0:
                    print(
                        f"Step {step_count} | contact={in_contact} | "
                        f"pen={pen_depth * 1000:.2f} mm | "
                        f"F_world={np.round(force_on_device_world, 2)} N | "
                        f"WRENCH={np.round(WRENCH[0:3], 2)} N | "
                        f"loop={(time.time() - loop_start) * 1000:.2f} ms"
                    )

                if step_count % RENDER_EVERY_N_STEPS == 0:
                    with viewer.lock():
                        draw_force_arrow(viewer, p_proxy, force_on_device_world)
                    viewer.sync()

                elapsed = time.time() - loop_start
                sleep_time = CONTROL_PERIOD_S - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    finally:
        rtde_c.forceModeStop()
        rtde_c.stopScript()


if __name__ == "__main__":
    main()
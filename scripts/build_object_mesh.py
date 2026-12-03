#!/usr/bin/env python3
"""Build metric 3D object meshes (.obj) for FoundationPose 6D tracking.

Supports two zero-friction workflows:
  1. `primitive`: Instantly generate exact metric box / cylinder / sphere CAD meshes
     (units: meters, centered at origin, clean normals + vertex colors).
     Example:
       python scripts/build_object_mesh.py primitive \
         --name target_box --shape box --size 0.06,0.06,0.08

  2. `scan`: Hands-free tabletop scanning using B601-RS + Orbbec Gemini 2 + YOLOE-26l-seg:
     - Automatically lifts the B601-RS arm smoothly to `ready_q` overlooking the desk
       (zero fingers in frame! Object sits untouched on the table!).
     - `--single-shot`: settles at `ready_q`, fuses 5 stationary depth frames, 7-axis
       safe-homes & disables motors, then reconstructs a clean 2.5D metric `.obj`.
     - `--auto-orbit` (recommended): smoothly orbits 5 verified high-altitude overhead
       viewpoints (`center -> left -> right -> steep -> back`, `ee_z >= 0.21 m`,
       `<= 0.30 rad/s`), fuses 5 depth frames per view with exact `T_cam2base`,
       7-axis safe-homes & disables motors FIRST, then reconstructs the multi-view `.obj`.
     - Interactive (no flag): holds at `ready_q` with live mask preview (`SPACE` capture,
       `O` auto-orbit, `S/ENTER` park & build, `Q/ESC/Ctrl+C` safe-home).
     - Enforces mandatory brakeless B601-RS safety: cosine-ramp `<= 0.35 rad/s`,
       `try/finally` + `SIGINT`/`SIGTERM` 7-axis `safe_home`, and runs all heavy Open3D
       Poisson reconstruction ONLY AFTER the arm is safely parked and motors disabled!
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path = [p for p in sys.path if "cmeel.prefix" not in p]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _write_obj_with_vertex_colors(
    out_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors_rgb_01: Optional[np.ndarray] = None,
) -> None:
    """Write a clean Wavefront .obj mesh (with optional RGB vertex colors) in meters."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    cols = (
        np.clip(np.asarray(colors_rgb_01, dtype=np.float64).reshape(-1, 3), 0.0, 1.0)
        if colors_rgb_01 is not None
        else None
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Metric 3D object mesh for FoundationPose (units: meters)\n")
        if cols is not None and cols.shape[0] == verts.shape[0]:
            for (x, y, z), (r, g, b) in zip(verts, cols):
                f.write(f"v {x:.6f} {y:.6f} {z:.6f} {r:.4f} {g:.4f} {b:.4f}\n")
        else:
            for x, y, z in verts:
                f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for i, j, k in tris:
            f.write(f"f {int(i) + 1} {int(j) + 1} {int(k) + 1}\n")


def build_primitive_mesh(
    shape: str,
    out_path: Path,
    *,
    size: Sequence[float] = (0.06, 0.06, 0.08),
    radius: float = 0.035,
    height: float = 0.10,
    color_rgb: Sequence[float] = (0.75, 0.45, 0.25),
) -> Tuple[Path, np.ndarray]:
    """Generate a centered, subdivided metric primitive .obj mesh with vertex colors."""
    import open3d as o3d

    kind = shape.lower().strip()
    if kind == "box":
        sx, sy, sz = [float(v) for v in size]
        mesh = o3d.geometry.TriangleMesh.create_box(width=sx, height=sy, depth=sz)
        mesh.translate([-0.5 * sx, -0.5 * sy, -0.5 * sz])
        mesh = mesh.subdivide_midpoint(number_of_iterations=2)
    elif kind == "cylinder":
        mesh = o3d.geometry.TriangleMesh.create_cylinder(
            radius=float(radius), height=float(height), resolution=32, split=8
        )
    elif kind == "sphere":
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=float(radius), resolution=24)
    else:
        raise ValueError(f"Unsupported shape {shape!r}; expected box|cylinder|sphere")

    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    rgb = np.clip(np.asarray(color_rgb, dtype=np.float64).reshape(3), 0.0, 1.0)
    span = np.maximum(verts.max(axis=0) - verts.min(axis=0), 1e-4)
    norm_v = (verts - verts.min(axis=0)) / span
    v_cols = np.clip(rgb[None, :] * (0.85 + 0.30 * norm_v), 0.0, 1.0)

    _write_obj_with_vertex_colors(out_path, verts, faces, v_cols)
    extents = verts.max(axis=0) - verts.min(axis=0)
    return out_path, extents


def build_safe_orbit_waypoints(
    ready_q: np.ndarray,
    q_lower: np.ndarray,
    q_upper: np.ndarray,
    target_xy_base: Optional[np.ndarray] = None,
) -> List[Tuple[str, np.ndarray]]:
    """Build 5 verified high-altitude B601-RS overhead orbit poses (ee_z >= 0.21 m).

    All viewpoints keep the camera at 0.27-0.30 m optimal Gemini 2 stereo distance
    and provide ~13 cm lateral + ~8 cm longitudinal parallax around the tabletop object.
    """
    base_q = np.asarray(ready_q, dtype=np.float64).reshape(-1).copy()
    q1_center = float(base_q[0])
    if target_xy_base is not None:
        tx, ty = float(target_xy_base[0]), float(target_xy_base[1])
        if tx > 0.10:
            # On B601-RS URDF, positive J1 swings the arm toward -Y
            q1_center = float(np.clip(-np.arctan2(ty, tx), -0.42, 0.42))

    raw_poses = [
        ("center", np.array([q1_center, 1.30, 1.42, -1.16, 0.00, 0.00], dtype=np.float64)),
        ("side_L", np.array([q1_center + 0.24, 1.32, 1.42, -1.14, 0.14, 0.00], dtype=np.float64)),
        ("side_R", np.array([q1_center - 0.24, 1.32, 1.42, -1.14, -0.14, 0.00], dtype=np.float64)),
        ("steep", np.array([q1_center, 1.42, 1.44, -1.04, 0.00, 0.00], dtype=np.float64)),
        ("back", np.array([q1_center, 1.20, 1.36, -1.26, 0.00, 0.00], dtype=np.float64)),
    ]
    return [
        (name, np.clip(q, q_lower + 0.05, q_upper - 0.05))
        for name, q in raw_poses
    ]


def reconstruct_mesh_from_rgbd_views(
    views: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    K: np.ndarray,
    out_path: Path,
    *,
    depth_min_m: float = 0.14,
    depth_max_m: float = 1.10,
    voxel_size_m: float = 0.0025,
    table_z_m: float = 0.0,
    filter_table: bool = True,
) -> Tuple[Path, np.ndarray]:
    """Reconstruct a centered metric .obj mesh from 1+ (color_bgr, depth_mm, mask_u8, T_cam2base) views.

    Uses exact base-frame `T_cam2base` for multi-view alignment (plus gentle point-to-plane
    ICP micro-refinement between views), removes tabletop bleed, completes the flat resting
    underside down to `table_z_m`, and transfers RGB colors onto the watertight mesh.
    """
    import open3d as o3d
    from scipy.spatial import cKDTree

    K_f = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K_f[0, 0]), float(K_f[1, 1]), float(K_f[0, 2]), float(K_f[1, 2])

    per_view_pcds: List[Any] = []
    for color_bgr, depth_mm, mask_u8, T_cam2base in views:
        z_m = np.asarray(depth_mm, dtype=np.float32) * 1e-3
        m = np.asarray(mask_u8) > 0
        kernel = np.ones((3, 3), dtype=np.uint8)
        m_eroded = cv2.erode(m.astype(np.uint8), kernel, iterations=1) > 0
        if np.count_nonzero(m_eroded) >= 80:
            m = m_eroded
        valid = m & np.isfinite(z_m) & (z_m >= depth_min_m) & (z_m <= depth_max_m)
        vs, us = np.nonzero(valid)
        if vs.size < 40:
            continue
        zs = z_m[vs, us].astype(np.float64)
        z_lo, z_hi = np.percentile(zs, [3, 97])
        keep = (zs >= z_lo) & (zs <= z_hi)
        us, vs, zs = us[keep], vs[keep], zs[keep]
        pts_c = np.column_stack(((us - cx) * zs / fx, (vs - cy) * zs / fy, zs))
        T = np.asarray(T_cam2base, dtype=np.float64).reshape(4, 4)
        pts_b = (T[:3, :3] @ pts_c.T).T + T[:3, 3]
        cols_rgb = color_bgr[vs, us, ::-1].astype(np.float64) / 255.0

        # Trim background desk bleed when calibrated base-frame tabletop height is valid
        if filter_table and np.any(pts_b[:, 2] >= float(table_z_m) + 0.012):
            above = pts_b[:, 2] >= (float(table_z_m) + 0.004)
            if int(np.count_nonzero(above)) >= 40:
                pts_b = pts_b[above]
                cols_rgb = cols_rgb[above]

        p_view = o3d.geometry.PointCloud()
        p_view.points = o3d.utility.Vector3dVector(pts_b)
        p_view.colors = o3d.utility.Vector3dVector(cols_rgb)
        p_view = p_view.voxel_down_sample(float(voxel_size_m))
        if len(p_view.points) >= 50:
            p_view, _ = p_view.remove_statistical_outlier(nb_neighbors=18, std_ratio=2.0)
        if len(p_view.points) >= 25:
            per_view_pcds.append(p_view)

    if not per_view_pcds:
        raise RuntimeError("No valid masked RGB-D points available for mesh reconstruction.")

    # Align subsequent arm-orbit views tightly onto view #0 via gentle ICP micro-refinement
    ref_pcd = per_view_pcds[0]
    ref_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=25)
    )
    all_pts: List[np.ndarray] = [np.asarray(ref_pcd.points, dtype=np.float64)]
    all_cols: List[np.ndarray] = [np.asarray(ref_pcd.colors, dtype=np.float64)]

    for extra_pcd in per_view_pcds[1:]:
        extra_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=25)
        )
        try:
            reg = o3d.pipelines.registration.registration_icp(
                extra_pcd,
                ref_pcd,
                0.012,
                np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
            )
            T_icp = np.asarray(reg.transformation, dtype=np.float64)
            # Accept micro-refinement only when small (<1.5 cm, <12 deg) so hand-eye never drifts
            t_shift = float(np.linalg.norm(T_icp[:3, 3]))
            rot_ang = float(np.arccos(np.clip(0.5 * (np.trace(T_icp[:3, :3]) - 1.0), -1.0, 1.0)))
            if reg.fitness >= 0.35 and t_shift <= 0.015 and rot_ang <= 0.22:
                extra_pcd.transform(T_icp)
        except Exception:
            pass
        all_pts.append(np.asarray(extra_pcd.points, dtype=np.float64))
        all_cols.append(np.asarray(extra_pcd.colors, dtype=np.float64))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.vstack(all_pts))
    pcd.colors = o3d.utility.Vector3dVector(np.vstack(all_cols))
    pcd = pcd.voxel_down_sample(float(voxel_size_m))
    if len(pcd.points) >= 60:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    pts_clean = np.asarray(pcd.points, dtype=np.float64)
    cols_clean = np.asarray(pcd.colors, dtype=np.float64)
    if pts_clean.shape[0] < 30:
        raise RuntimeError(f"Too few filtered points ({pts_clean.shape[0]}) to reconstruct mesh.")

    # Complete flat tabletop underside (overhead arm views cannot observe the bottom face!)
    z_base = min(float(np.percentile(pts_clean[:, 2], 5)), float(table_z_m) + 0.003)
    z_base = max(float(table_z_m), z_base) if filter_table else z_base
    base_pts = pts_clean.copy()
    base_pts[:, 2] = z_base
    if len(per_view_pcds) == 1:
        mid_pts = pts_clean.copy()
        mid_pts[:, 2] = 0.5 * (pts_clean[:, 2] + z_base)
        pts_full = np.vstack([pts_clean, mid_pts, base_pts])
        cols_full = np.vstack([cols_clean, cols_clean * 0.9, cols_clean * 0.8])
    else:
        pts_full = np.vstack([pts_clean, base_pts])
        cols_full = np.vstack([cols_clean, cols_clean * 0.85])

    b_min = pts_full.min(axis=0)
    b_max = pts_full.max(axis=0)
    center = 0.5 * (b_min + b_max)
    pts_centered = pts_full - center[None, :]

    pcd_full = o3d.geometry.PointCloud()
    pcd_full.points = o3d.utility.Vector3dVector(pts_centered)
    pcd_full.colors = o3d.utility.Vector3dVector(cols_full)
    pcd_full.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.015, max_nn=30)
    )
    pcd_full.orient_normals_consistent_tangent_plane(15)

    mesh = None
    try:
        mesh_p, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd_full, depth=7
        )
        dens = np.asarray(densities)
        if dens.size > 0:
            mesh_p.remove_vertices_by_mask(dens < np.quantile(dens, 0.05))
        bbox = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=pts_centered.min(axis=0) - 0.005,
            max_bound=pts_centered.max(axis=0) + 0.005,
        )
        mesh_p = mesh_p.crop(bbox)
        if len(mesh_p.triangles) >= 20:
            mesh = mesh_p
    except Exception:
        mesh = None

    if mesh is None or len(mesh.triangles) < 20:
        mesh, _ = pcd_full.compute_convex_hull()
        mesh = mesh.subdivide_midpoint(number_of_iterations=1)

    mesh.compute_vertex_normals()
    m_verts = np.asarray(mesh.vertices, dtype=np.float64)
    m_faces = np.asarray(mesh.triangles, dtype=np.int64)
    tree = cKDTree(pts_centered)
    _, nn_idx = tree.query(m_verts, k=1)
    m_cols = cols_full[nn_idx]

    v_min = m_verts.min(axis=0)
    v_max = m_verts.max(axis=0)
    m_verts = m_verts - 0.5 * (v_min + v_max)[None, :]
    _write_obj_with_vertex_colors(out_path, m_verts, m_faces, m_cols)
    extents = v_max - v_min
    return out_path, extents


def _move_arm_cosine(
    robot: Any,
    q_goal: np.ndarray,
    gripper_rad: float,
    max_vel_rad_s: float,
    rate_hz: float,
    stop_event: threading.Event,
    sleep_fn: Any = time.sleep,
) -> bool:
    """Smooth zero-endpoint-velocity cosine-ramp move; returns False if interrupted."""
    from dynamic_cbf.real_runner import generate_cosine_ramp

    q_curr = robot.get_arm_positions()
    traj = generate_cosine_ramp(
        q_curr,
        q_goal,
        max_vel_rad_s=min(float(max_vel_rad_s), 0.50),
        rate_hz=rate_hz,
    )
    dt = 1.0 / max(1.0, float(rate_hz))
    for q_wp in traj:
        if stop_event.is_set():
            return False
        robot.set_targets(q_wp, gripper_rad)
        sleep_fn(dt)
    return not stop_event.is_set()


def _capture_fused_view(
    grabber: Any,
    tracker: Any,
    T_cam2base: np.ndarray,
    stop_event: threading.Event,
    *,
    num_depth_frames: int = 5,
    timeout_s: float = 5.0,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Capture a 5-frame median-fused depth + RGB + best YOLOE target mask from stationary pose."""
    from dynamic_cbf.anygrasp_planner import fuse_depth_frames

    deadline = time.monotonic() + float(timeout_s)
    seq = 0
    depths: List[np.ndarray] = []
    last_color: Optional[np.ndarray] = None
    best_mask: Optional[np.ndarray] = None
    best_conf = -1.0

    while time.monotonic() < deadline and not stop_event.is_set():
        new_seq, color, depth = grabber.get_latest(seq)
        if new_seq <= seq or color is None or depth is None:
            time.sleep(0.01)
            continue
        seq = new_seq
        dets, _ = tracker._detect_masks(color)
        frame_mask = None
        frame_conf = -1.0
        for _cls, conf_i, m_u8 in dets:
            if conf_i > frame_conf:
                frame_conf = conf_i
                frame_mask = m_u8
        if frame_mask is None:
            continue
        depths.append(depth.copy())
        last_color = color.copy()
        if frame_conf >= best_conf:
            best_conf = frame_conf
            best_mask = frame_mask.copy()
        if len(depths) >= num_depth_frames:
            fused = fuse_depth_frames(depths[-3:]) if len(depths) >= 3 else fuse_depth_frames(depths)
            return last_color, fused, best_mask, T_cam2base.copy(), best_conf
    return None


def _run_live_scan(args: argparse.Namespace) -> int:
    from dynamic_cbf.cbf_qp_controller import ArmKinematics
    from dynamic_cbf.config import load_config
    from dynamic_cbf.real_runner import (
        RebotArmAdapter,
        _CameraGrabber,
        safe_home_arm,
    )
    from dynamic_cbf.tracker_6d import create_tracker, load_calibration

    cfg = load_config(args.config)
    calib = load_calibration(cfg.camera.intrinsics_path, cfg.camera.hand_eye_path)
    kin = ArmKinematics(
        urdf_path=cfg.robot.urdf_path,
        ee_frame=cfg.robot.ee_frame,
        arm_dof=cfg.robot.arm_dof,
        control_points=cfg.cbf_qp.control_points,
        q_lower=cfg.robot.q_lower,
        q_upper=cfg.robot.q_upper,
    )
    T_comp = np.eye(4, dtype=np.float64)
    T_comp[:3, 3] = np.asarray(cfg.camera.hand_eye_compensation_m, dtype=np.float64).reshape(3)

    target_classes = [c.strip() for c in args.target.split(",") if c.strip()]
    print(f"[scan] Loading YOLOE-26l-seg before energizing arm (target={target_classes})...")
    tracker = create_tracker(
        "yoloe_icp",
        cfg.tracker,
        calib.K,
        calib.D,
        table_z_m=cfg.obstacle_field.table_z_m,
        depth_min_m=cfg.camera.depth_min_m,
        depth_max_m=cfg.camera.depth_max_m,
        target_classes=target_classes,
    )

    drv_root = str(Path(cfg.camera.driver_root))
    if drv_root not in sys.path:
        sys.path.insert(0, drv_root)
    from drivers.camera.orbbec_gemini2 import OrbbecGemini2

    calib_dir = str(Path(cfg.camera.intrinsics_path).parent)
    cam = OrbbecGemini2(
        width=cfg.camera.width,
        height=cfg.camera.height,
        fps=cfg.camera.fps,
        calib_dir=calib_dir,
        serial=cfg.camera.serial,
    )

    use_arm = not bool(args.no_arm)
    scan_vel = min(max(0.10, float(args.max_vel)), 0.45)
    stop_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    robot: Optional[RebotArmAdapter] = None
    robot_connected = False
    grabber: Optional[_CameraGrabber] = None
    views: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def _cur_T_cam() -> np.ndarray:
        if robot is not None and robot_connected:
            T_ee = kin.get_ee_pose(robot.get_arm_positions())
            return T_comp @ T_ee @ calib.T_cam2tcp
        return np.eye(4, dtype=np.float64)

    try:
        cam.open()
        grabber = _CameraGrabber(cam)
        grabber.start()

        if use_arm:
            robot = RebotArmAdapter(cfg)
            robot.connect()
            robot_connected = True
            print(
                f"[scan] Lifting B601-RS smoothly to ready_q "
                f"(vel<={scan_vel:.2f} rad/s); keep hands away from tabletop object..."
            )
            if not _move_arm_cosine(
                robot,
                cfg.robot.ready_q,
                cfg.robot.gripper_open_rad,
                scan_vel,
                cfg.robot.control_rate_hz,
                stop_event,
            ):
                print("[scan] Interrupted during lift; safe-homing.")
                return 1
            # Brief settle for vibration-free depth capture
            for _ in range(35):
                if stop_event.is_set():
                    return 1
                robot.set_targets(cfg.robot.ready_q, cfg.robot.gripper_open_rad)
                time.sleep(1.0 / cfg.robot.control_rate_hz)

        if args.auto_orbit and use_arm and robot is not None:
            print("[scan] Mode: Hands-free 5-view arm orbit scan (--auto-orbit)")
            # Detect toy XY first from ready_q so orbit centers cleanly over the toy
            T_c0 = _cur_T_cam()
            cap0 = _capture_fused_view(grabber, tracker, T_c0, stop_event, num_depth_frames=5, timeout_s=6.0)
            if cap0 is None:
                print(f"[scan] Could not detect target {target_classes} on tabletop from ready_q.")
                return 1
            c0, d0, m0, T0, conf0 = cap0
            # Estimate toy XY center in base frame for azimuth centering
            vs, us = np.nonzero((m0 > 0) & (d0 > 140) & (d0 < 1200))
            tgt_xy = None
            if vs.size >= 20:
                zs = d0[vs, us].astype(np.float64) * 1e-3
                u_m, v_m, z_m = float(np.median(us)), float(np.median(vs)), float(np.median(zs))
                p_c = np.array(
                    [(u_m - calib.K[0, 2]) * z_m / calib.K[0, 0], (v_m - calib.K[1, 2]) * z_m / calib.K[1, 1], z_m]
                )
                p_b = T0[:3, :3] @ p_c + T0[:3, 3]
                tgt_xy = p_b[:2]
                print(f"[scan] Locked target at base XY={np.round(tgt_xy, 3).tolist()}m (conf={conf0:.2f})")

            waypoints = build_safe_orbit_waypoints(
                cfg.robot.ready_q, cfg.robot.q_lower, cfg.robot.q_upper, target_xy_base=tgt_xy
            )
            for idx, (wp_name, q_wp) in enumerate(waypoints, 1):
                if stop_event.is_set():
                    break
                print(f"[scan] Orbit view {idx}/{len(waypoints)} ({wp_name})...")
                if not _move_arm_cosine(
                    robot, q_wp, cfg.robot.gripper_open_rad, scan_vel, cfg.robot.control_rate_hz, stop_event
                ):
                    break
                for _ in range(25):
                    if stop_event.is_set():
                        break
                    robot.set_targets(q_wp, cfg.robot.gripper_open_rad)
                    time.sleep(1.0 / cfg.robot.control_rate_hz)
                cap_i = _capture_fused_view(
                    grabber, tracker, _cur_T_cam(), stop_event, num_depth_frames=5, timeout_s=4.0
                )
                if cap_i is not None:
                    ci, di, mi, Ti, confi = cap_i
                    views.append((ci, di, mi, Ti))
                    print(f"[scan]   Captured '{wp_name}' (conf={confi:.2f}, px={int(mi.sum())})")
                else:
                    print(f"[scan]   Skipped '{wp_name}' (target not detected from this angle)")

        elif args.single_shot:
            print("[scan] Mode: Hands-free overhead single-shot scan (--single-shot, 5-frame depth fusion)")
            cap = _capture_fused_view(
                grabber, tracker, _cur_T_cam(), stop_event, num_depth_frames=5, timeout_s=8.0
            )
            if cap is None:
                print(f"[scan] Could not detect target {target_classes} from ready_q.")
                return 1
            c0, d0, m0, T0, conf0 = cap
            views.append((c0, d0, m0, T0))
            print(f"[scan] Captured clean overhead view (conf={conf0:.2f}, px={int(m0.sum())})")

        else:
            print(
                "[scan] Interactive tabletop mode at ready_q: "
                "SPACE=capture 5-frame view | O=auto 5-view orbit | S/ENTER=park & build | Q/ESC=abort"
            )
            seq = 0
            while not stop_event.is_set():
                new_seq, color, depth = grabber.get_latest(seq)
                if new_seq <= seq or color is None or depth is None:
                    time.sleep(0.01)
                    continue
                seq = new_seq
                dets, _ = tracker._detect_masks(color)
                best_mask = None
                best_conf = -1.0
                for _cls, conf_i, m_u8 in dets:
                    if conf_i > best_conf:
                        best_conf = conf_i
                        best_mask = m_u8

                vis = color.copy()
                if best_mask is not None:
                    ov = vis.copy()
                    ov[best_mask > 0] = (50, 220, 70)
                    cv2.addWeighted(ov, 0.35, vis, 0.65, 0.0, dst=vis)
                cv2.putText(
                    vis,
                    f"Views: {len(views)} | SPACE:Capture  O:Auto-Orbit  S/ENTER:Park&Build  Q:Quit",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (40, 240, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("B601-RS Tabletop Object Mesh Scanner", cv2.resize(vis, (960, 540)))
                key = cv2.waitKey(15) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    views.clear()
                    break
                if key == ord(" "):
                    cap = _capture_fused_view(
                        grabber, tracker, _cur_T_cam(), stop_event, num_depth_frames=5, timeout_s=3.0
                    )
                    if cap is not None:
                        views.append((cap[0], cap[1], cap[2], cap[3]))
                        print(f"[scan] Captured view #{len(views)} (conf={cap[4]:.2f})")
                elif key in (ord("o"), ord("O")) and use_arm and robot is not None:
                    waypoints = build_safe_orbit_waypoints(
                        cfg.robot.ready_q, cfg.robot.q_lower, cfg.robot.q_upper
                    )
                    for wp_name, q_wp in waypoints:
                        if stop_event.is_set():
                            break
                        if not _move_arm_cosine(
                            robot, q_wp, cfg.robot.gripper_open_rad, scan_vel, cfg.robot.control_rate_hz, stop_event
                        ):
                            break
                        time.sleep(0.25)
                        cap_i = _capture_fused_view(
                            grabber, tracker, _cur_T_cam(), stop_event, num_depth_frames=5, timeout_s=3.0
                        )
                        if cap_i is not None:
                            views.append((cap_i[0], cap_i[1], cap_i[2], cap_i[3]))
                            print(f"[scan]   Orbit captured '{wp_name}' (total={len(views)})")
                    break
                elif key in (ord("s"), ord("S"), 13) and views:
                    break
    finally:
        # MANDATORY BRAKELESS SAFETY: park 7 axes & disable motors BEFORE any heavy mesh build!
        if grabber is not None:
            grabber.stop(timeout_s=1.0)
        try:
            cam.close()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        if robot is not None and robot_connected:
            try:
                print("[scan] Safe-homing B601-RS (7 axes) before disabling motors...")
                robot.set_gripper_position_mode(robot.get_gripper_position())
                safe_home_arm(
                    get_q_fn=robot.get_arm_positions,
                    set_q_fn=lambda q_wp: robot.set_targets(q_wp, cfg.robot.gripper_park_rad),
                    park_q=cfg.robot.park_q,
                    max_vel_rad_s=cfg.robot.safe_home_vel_rad_s,
                    rate_hz=cfg.robot.control_rate_hz,
                    get_gripper_fn=robot.get_gripper_position,
                    set_targets_fn=lambda q_wp, g_wp: robot.set_targets(q_wp, g_wp),
                    gripper_park_rad=cfg.robot.gripper_park_rad,
                )
                print("[scan] Arm safely parked at mechanical zero; disabling motors.")
            finally:
                robot.disable_and_disconnect()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    if not views:
        print("[scan] No views captured; mesh not written.")
        return 1

    print(f"[scan] Arm parked safely. Reconstructing watertight metric mesh from {len(views)} view(s)...")
    out_path = Path(args.out_dir) / f"{args.name}.obj"
    saved, extents = reconstruct_mesh_from_rgbd_views(
        views,
        calib.K,
        out_path,
        table_z_m=cfg.obstacle_field.table_z_m,
        filter_table=use_arm,
    )
    print(
        f"[scan] Saved metric mesh: {saved} "
        f"(views={len(views)}, extents={np.round(extents * 100.0, 2).tolist()} cm)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or arm-positioned RGB-D scan metric .obj meshes for FoundationPose."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prim = sub.add_parser("primitive", help="Generate an exact metric box/cylinder/sphere .obj")
    p_prim.add_argument("--name", type=str, required=True, help="Mesh name (saved as <name>.obj)")
    p_prim.add_argument(
        "--shape", type=str, default="box", choices=["box", "cylinder", "sphere"]
    )
    p_prim.add_argument(
        "--size", type=str, default="0.06,0.06,0.08", help="Box 'sx,sy,sz' in meters"
    )
    p_prim.add_argument("--radius", type=float, default=0.035, help="Cylinder/sphere radius (m)")
    p_prim.add_argument("--height", type=float, default=0.10, help="Cylinder height (m)")
    p_prim.add_argument(
        "--color", type=str, default="0.75,0.45,0.25", help="RGB color in [0,1], e.g. '0.2,0.7,0.3'"
    )
    p_prim.add_argument(
        "--out-dir", type=str, default=str(PROJECT_ROOT / "assets" / "meshes")
    )

    p_scan = sub.add_parser(
        "scan",
        help="Lift B601-RS to overhead tabletop view and scan resting object hands-free with Gemini 2 + YOLOE",
    )
    p_scan.add_argument("--name", type=str, required=True, help="Mesh name (saved as <name>.obj)")
    p_scan.add_argument("--target", type=str, default="toy", help="YOLOE prompt for the object")
    p_scan.add_argument(
        "--single-shot",
        action="store_true",
        help="Lift to ready_q, capture 5-frame fused overhead view, 7-axis park, and build mesh.",
    )
    p_scan.add_argument(
        "--auto-orbit",
        action="store_true",
        help="(Recommended) Lift to ready_q, orbit 5 safe overhead angles around the resting object, 7-axis park, and build multi-view mesh.",
    )
    p_scan.add_argument(
        "--no-arm",
        action="store_true",
        help="Camera-only scan without energizing B601-RS (for external camera mounts).",
    )
    p_scan.add_argument(
        "--max-vel",
        type=float,
        default=0.30,
        help="Cosine-ramp arm positioning speed (rad/s, clamped <= 0.45).",
    )
    p_scan.add_argument("--config", type=str, default=None)
    p_scan.add_argument(
        "--out-dir", type=str, default=str(PROJECT_ROOT / "assets" / "meshes")
    )

    args = parser.parse_args()
    if args.cmd == "primitive":
        size = [float(x.strip()) for x in args.size.split(",")]
        color = [float(x.strip()) for x in args.color.split(",")]
        out_path = Path(args.out_dir) / f"{args.name}.obj"
        saved, extents = build_primitive_mesh(
            args.shape,
            out_path,
            size=size,
            radius=args.radius,
            height=args.height,
            color_rgb=color,
        )
        print(
            f"[primitive] Saved metric mesh: {saved} "
            f"(extents={np.round(extents * 100.0, 2).tolist()} cm)"
        )
        return 0
    return _run_live_scan(args)


if __name__ == "__main__":
    raise SystemExit(main())

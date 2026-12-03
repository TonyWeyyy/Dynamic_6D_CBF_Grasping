"""Real-time non-blocking camera preview window with 6D tracking & CBF-QP HUD.

Design for brakeless 100 Hz / 500 Hz robot safety + Linux Qt5 OpenCV compliance:
  - `render_preview_frame(...)` is a pure NumPy/OpenCV HUD renderer (fully testable
    headlessly without any X11 display).
  - `LivePreviewWindow` spawns a dedicated lightweight `multiprocessing` ('spawn')
    child process that owns the Qt5 HighGUI window on its own main thread:
      * Zero Qt5 cross-thread crashes.
      * Zero `fork()` after CUDA/CAN initialization.
      * Zero blocking of the 100 Hz control / 500 Hz CAN motor heartbeat loop
        (uses a non-blocking drop-oldest 1-slot Queue).
      * Pressing `q` / `ESC` or closing the preview window signals `stop_requested`
        so the runner triggers the exact same 7-axis drop-proof `safe_home` as Ctrl+C.
      * Pressing `d` toggles the bottom-right Picture-in-Picture depth heatmap.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import signal
import sys
import time
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from ..perception.se3_ekf import se3_inv


_STATE_COLORS_BGR = {
    "HOLD_ONLY": (235, 165, 60),       # Steel blue
    "SEARCH": (230, 210, 40),          # Cyan
    "TRACK_APPROACH": (40, 215, 245),  # Yellow
    "VELOCITY_MATCH": (30, 145, 255),  # Orange
    "GRASP_CLOSE": (60, 225, 60),      # Green
    "RETREAT": (80, 255, 120),         # Bright green
    "PLACE_APPROACH": (245, 185, 50),  # Sky blue
    "PLACE_DESCEND": (245, 120, 45),   # Royal blue
    "PLACE_RELEASE": (225, 95, 245),   # Magenta
    "PLACE_RETRACT": (140, 245, 140),  # Mint green
    "DONE": (80, 255, 120),            # Bright green
    "ABORTED": (60, 60, 245),          # Red
}


def _project_points(
    pts_base: np.ndarray,
    K: np.ndarray,
    T_base2cam: np.ndarray,
    scale_x: float,
    scale_y: float,
    min_z: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) base-frame points into scaled preview pixel coords (M, 2) + valid mask."""
    if pts_base is None or pts_base.size == 0:
        return np.empty((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
    pts_b = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    pts_c = (T_base2cam[:3, :3] @ pts_b.T).T + T_base2cam[:3, 3]
    valid = pts_c[:, 2] > float(min_z)
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float64), valid
    p_v = pts_c[valid]
    u = (float(K[0, 0]) * (p_v[:, 0] / p_v[:, 2]) + float(K[0, 2])) * scale_x
    v = (float(K[1, 1]) * (p_v[:, 1] / p_v[:, 2]) + float(K[1, 2])) * scale_y
    return np.column_stack((u, v)), valid


def _project_point(
    pt_base: np.ndarray,
    K: np.ndarray,
    T_base2cam: np.ndarray,
    scale_x: float,
    scale_y: float,
) -> Optional[Tuple[int, int]]:
    uv, valid = _project_points(pt_base.reshape(1, 3), K, T_base2cam, scale_x, scale_y)
    if uv.shape[0] == 0:
        return None
    u, v = float(uv[0, 0]), float(uv[0, 1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return int(round(u)), int(round(v))


def _draw_3d_axes(
    canvas: np.ndarray,
    T_obj2base: np.ndarray,
    K: np.ndarray,
    T_base2cam: np.ndarray,
    scale_x: float,
    scale_y: float,
    axis_len_m: float = 0.055,
) -> None:
    p0 = T_obj2base[:3, 3]
    R = T_obj2base[:3, :3]
    o_px = _project_point(p0, K, T_base2cam, scale_x, scale_y)
    if o_px is None:
        return
    colors = [(40, 40, 255), (40, 235, 40), (255, 130, 40)]  # X=R, Y=G, Z=B
    for i, col in enumerate(colors):
        p_end = p0 + R[:, i] * axis_len_m
        e_px = _project_point(p_end, K, T_base2cam, scale_x, scale_y)
        if e_px is not None:
            cv2.arrowedLine(canvas, o_px, e_px, col, 2, cv2.LINE_AA, tipLength=0.22)
    cv2.circle(canvas, o_px, 4, (255, 255, 255), -1, cv2.LINE_AA)


def _draw_3d_obb(
    canvas: np.ndarray,
    T_obj2base: np.ndarray,
    extents_m: np.ndarray,
    K: np.ndarray,
    T_base2cam: np.ndarray,
    scale_x: float,
    scale_y: float,
) -> None:
    """Project a 3D Oriented Bounding Box wireframe (e.g. FoundationPose 6D OBB)."""
    ext = np.asarray(extents_m, dtype=np.float64).reshape(3)
    if not np.isfinite(ext).all() or np.any(ext <= 0.0):
        return
    hx, hy, hz = 0.5 * ext
    corners_local = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    corners_base = (T_obj2base[:3, :3] @ corners_local.T).T + T_obj2base[:3, 3]
    proj = [_project_point(pt, K, T_base2cam, scale_x, scale_y) for pt in corners_base]
    if any(pt is None for pt in proj):
        return
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        cv2.line(canvas, proj[i], proj[j], (20, 20, 20), 4, cv2.LINE_AA)
        cv2.line(canvas, proj[i], proj[j], (90, 255, 190), 2, cv2.LINE_AA)


def _draw_grasp_fork(
    canvas: np.ndarray,
    T_grasp_base: np.ndarray,
    width_m: float,
    depth_m: float,
    K: np.ndarray,
    T_base2cam: np.ndarray,
    scale_x: float,
    scale_y: float,
    *,
    score: Optional[float] = None,
) -> None:
    """Project a 3D parallel-jaw gripper fork onto the live RGB preview.

    reBotArm TCP frame: +X = approach (into object), +Y = jaw opening axis.
    """
    p = np.asarray(T_grasp_base[:3, 3], dtype=np.float64)
    R = np.asarray(T_grasp_base[:3, :3], dtype=np.float64)
    x_hat = R[:, 0]
    y_hat = R[:, 1]
    half_w = 0.5 * float(np.clip(width_m, 0.015, 0.10))
    tip_len = float(np.clip(depth_m if depth_m > 0.005 else 0.020, 0.012, 0.045))
    back_len = 0.030
    stem_len = 0.045

    pts_3d = np.array(
        [
            p + half_w * y_hat + tip_len * x_hat,       # 0: left tip
            p + half_w * y_hat - back_len * x_hat,      # 1: left base
            p - half_w * y_hat - back_len * x_hat,      # 2: right base
            p - half_w * y_hat + tip_len * x_hat,       # 3: right tip
            p - back_len * x_hat,                       # 4: crossbar center
            p - (back_len + stem_len) * x_hat,          # 5: stem end
            p,                                          # 6: grasp center
        ],
        dtype=np.float64,
    )
    proj = [_project_point(pt, K, T_base2cam, scale_x, scale_y) for pt in pts_3d]
    if any(pt is None for pt in proj[:6]):
        return

    segments = [(0, 1), (1, 2), (2, 3), (4, 5)]
    for i, j in segments:
        cv2.line(canvas, proj[i], proj[j], (20, 20, 20), 5, cv2.LINE_AA)
        cv2.line(canvas, proj[i], proj[j], (255, 220, 40), 2, cv2.LINE_AA)

    if proj[6] is not None:
        cv2.drawMarker(
            canvas, proj[6], (40, 255, 255), cv2.MARKER_DIAMOND, 10, 2, cv2.LINE_AA
        )
        if score is not None:
            tag = f"AG {score:.2f} w={width_m * 100.0:.1f}cm"
            cv2.putText(
                canvas,
                tag,
                (proj[6][0] + 10, max(72, proj[6][1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (20, 20, 20),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                tag,
                (proj[6][0] + 10, max(72, proj[6][1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 235, 80),
                1,
                cv2.LINE_AA,
            )


def _draw_obstacle_boxes(
    canvas: np.ndarray,
    obstacle_boxes: List[Any],
    K: np.ndarray,
    T_base2cam: np.ndarray,
    scale_x: float,
    scale_y: float,
    out_w: int,
    out_h: int,
) -> None:
    """Project recognized 3D tabletop ObstacleBoxes (width x depth x height) onto live preview."""
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for box in obstacle_boxes[:6]:
        b_min = np.asarray(box.min_xyz, dtype=np.float64).reshape(3)
        b_max = np.asarray(box.max_xyz, dtype=np.float64).reshape(3)
        x0, y0, z0 = float(b_min[0]), float(b_min[1]), float(b_min[2])
        x1, y1, z1 = float(b_max[0]), float(b_max[1]), float(b_max[2])
        corners = np.array(
            [
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ],
            dtype=np.float64,
        )
        proj = [_project_point(c, K, T_base2cam, scale_x, scale_y) for c in corners]
        for i, j in edges:
            if proj[i] is not None and proj[j] is not None:
                cv2.line(canvas, proj[i], proj[j], (20, 20, 20), 3, cv2.LINE_AA)
                cv2.line(canvas, proj[i], proj[j], (30, 110, 255), 1, cv2.LINE_AA)

        top_c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), z1], dtype=np.float64)
        tp = _project_point(top_c, K, T_base2cam, scale_x, scale_y)
        if tp is not None and 0 <= tp[0] < out_w and 0 <= tp[1] < out_h:
            sz = np.asarray(box.size_xyz, dtype=np.float64).reshape(3) * 100.0
            oid = int(getattr(box, "obs_id", 1))
            tag = f"OBS#{oid} {sz[0]:.0f}x{sz[1]:.0f}x{sz[2]:.0f}cm"
            tx = int(np.clip(tp[0] - 42, 6, max(6, out_w - 170)))
            ty = int(np.clip(tp[1] - 8, 72, max(72, out_h - 14)))
            cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (60, 175, 255), 1, cv2.LINE_AA)


def render_preview_frame(
    color_bgr: np.ndarray,
    depth_mm: Optional[np.ndarray],
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    state: str = "SEARCH",
    tracker_type: str = "aruco",
    tracker_hits: int = 0,
    vision_frames: int = 0,
    T_tgt_base: Optional[np.ndarray] = None,
    p_pred_base: Optional[np.ndarray] = None,
    T_grasp_base: Optional[np.ndarray] = None,
    grasp_width_m: float = 0.05,
    grasp_depth_m: float = 0.02,
    grasp_score: Optional[float] = None,
    anygrasp_status: str = "",
    gripper_status: str = "",
    ee_z_m: float = 0.0,
    obs_points_base: Optional[np.ndarray] = None,
    closest_obs_point: Optional[np.ndarray] = None,
    closest_obs_frame: str = "",
    min_clr_m: float = float("inf"),
    qp_ms: float = 0.0,
    dq_max: float = 0.0,
    label: str = "",
    conf: float = 0.0,
    mask_u8: Optional[np.ndarray] = None,
    aruco_corners: Optional[np.ndarray] = None,
    all_detections: Optional[List[Tuple[str, float, Tuple[int, int, int, int]]]] = None,
    container_bbox: Optional[Tuple[int, int, int, int]] = None,
    container_mask_u8: Optional[np.ndarray] = None,
    container_label: str = "",
    container_conf: float = 0.0,
    T_place_base: Optional[np.ndarray] = None,
    p_place_base: Optional[np.ndarray] = None,
    place_status: str = "",
    cycles_completed: int = 0,
    path_waypoints_base: Optional[np.ndarray] = None,
    path_subgoal_base: Optional[np.ndarray] = None,
    path_status: str = "",
    obstacle_boxes: Optional[List[Any]] = None,
    obb_extents_m: Optional[np.ndarray] = None,
    fps: float = 0.0,
    depth_min_m: float = 0.16,
    depth_max_m: float = 1.00,
    bottom_finger_v_frac: float = 0.76,
    out_size: Tuple[int, int] = (960, 540),
    show_depth_pip: bool = True,
) -> np.ndarray:
    """Render annotated BGR camera preview frame with 6D pose, mask, obstacles, and HUD."""
    src_h, src_w = int(color_bgr.shape[0]), int(color_bgr.shape[1])
    out_w, out_h = int(out_size[0]), int(out_size[1])
    sx = out_w / max(1.0, float(src_w))
    sy = out_h / max(1.0, float(src_h))

    canvas = cv2.resize(color_bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    T_base2cam = se3_inv(T_cam2base)

    # 1. All raw YOLOE candidate boxes (faint slate blue so user sees raw detections)
    if all_detections:
        for det_cls, det_conf, (x1, y1, x2, y2) in all_detections:
            p1 = (int(round(x1 * sx)), int(round(y1 * sy)))
            p2 = (int(round(x2 * sx)), int(round(y2 * sy)))
            cv2.rectangle(canvas, p1, p2, (200, 170, 90), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"{det_cls} {det_conf:.2f}",
                (p1[0], max(68, p1[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 200, 120),
                1,
                cv2.LINE_AA,
            )

    # 2. Winning YOLOE segmentation mask translucent emerald overlay + contour
    if mask_u8 is not None and mask_u8.size > 0:
        m_small = cv2.resize(
            (mask_u8 > 0).astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST
        )
        fg = m_small > 0
        if np.any(fg):
            overlay = canvas.copy()
            overlay[fg] = (50, 215, 70)
            cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, dst=canvas)
            contours, _ = cv2.findContours(m_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, (60, 255, 90), 2, cv2.LINE_AA)

    # 2b. Container segmentation mask & bounding box overlay (Pick-and-Place)
    if container_mask_u8 is not None and container_mask_u8.size > 0:
        cm_small = cv2.resize(
            (container_mask_u8 > 0).astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST
        )
        cfg_fg = cm_small > 0
        if np.any(cfg_fg):
            overlay_c = canvas.copy()
            overlay_c[cfg_fg] = (235, 160, 40)
            cv2.addWeighted(overlay_c, 0.28, canvas, 0.72, 0.0, dst=canvas)
            c_contours, _ = cv2.findContours(cm_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, c_contours, -1, (255, 195, 55), 2, cv2.LINE_AA)

    if container_bbox is not None:
        cx1, cy1, cx2, cy2 = container_bbox
        cp1 = (int(round(cx1 * sx)), int(round(cy1 * sy)))
        cp2 = (int(round(cx2 * sx)), int(round(cy2 * sy)))
        cv2.rectangle(canvas, cp1, cp2, (255, 190, 40), 2, cv2.LINE_AA)
        c_tag = (
            f"CONTAINER: {container_label} ({container_conf:.2f})"
            if container_label
            else "CONTAINER"
        )
        cv2.putText(
            canvas,
            c_tag,
            (cp1[0], max(68, cp1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 20, 20),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            c_tag,
            (cp1[0], max(68, cp1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 215, 75),
            1,
            cv2.LINE_AA,
        )

    # 3. ArUco quad outline
    if aruco_corners is not None and aruco_corners.shape == (4, 2):
        pts_q = np.column_stack((aruco_corners[:, 0] * sx, aruco_corners[:, 1] * sy))
        pts_i = np.rint(pts_q).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_i], isClosed=True, color=(50, 255, 90), thickness=2, lineType=cv2.LINE_AA)

    # 4. Obstacle point-cloud & recognized 3D ObstacleBox wireframe overlay
    if obs_points_base is not None and obs_points_base.shape[0] > 0:
        obs_uv, _ = _project_points(obs_points_base, K, T_base2cam, sx, sy)
        if obs_uv.shape[0] > 0:
            # Cap drawn dots for constant <1ms rendering even with dense clutter
            step = max(1, obs_uv.shape[0] // 260)
            dot_col = (40, 60, 255) if min_clr_m < 0.065 else (30, 165, 255)
            for u_f, v_f in obs_uv[::step]:
                ui, vi = int(round(u_f)), int(round(v_f))
                if 0 <= ui < out_w and 0 <= vi < out_h:
                    cv2.circle(canvas, (ui, vi), 3, dot_col, -1)

    if obstacle_boxes:
        _draw_obstacle_boxes(canvas, obstacle_boxes, K, T_base2cam, sx, sy, out_w, out_h)

    if closest_obs_point is not None:
        c_px = _project_point(closest_obs_point, K, T_base2cam, sx, sy)
        if c_px is not None and 0 <= c_px[0] < out_w and 0 <= c_px[1] < out_h:
            ring_col = (30, 40, 255) if min_clr_m < 0.065 else (20, 180, 255)
            cv2.circle(canvas, c_px, 11, ring_col, 2, cv2.LINE_AA)
            cv2.circle(canvas, c_px, 3, (255, 255, 255), -1, cv2.LINE_AA)
            tag = f"OBS {min_clr_m * 1000.0:.0f}mm ({closest_obs_frame})"
            cv2.putText(
                canvas,
                tag,
                (min(out_w - 190, c_px[0] + 12), max(75, c_px[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                ring_col,
                2,
                cv2.LINE_AA,
            )

    # 5. Tracked 6D target axes + optional 3D OBB wireframe + SE(3) EKF lead prediction vector
    if T_tgt_base is not None:
        if obb_extents_m is not None:
            _draw_3d_obb(canvas, T_tgt_base, obb_extents_m, K, T_base2cam, sx, sy)
        _draw_3d_axes(canvas, T_tgt_base, K, T_base2cam, sx, sy, axis_len_m=0.055)
        tgt_px = _project_point(T_tgt_base[:3, 3], K, T_base2cam, sx, sy)
        if tgt_px is not None and p_pred_base is not None:
            pred_px = _project_point(p_pred_base, K, T_base2cam, sx, sy)
            if pred_px is not None and (abs(pred_px[0] - tgt_px[0]) + abs(pred_px[1] - tgt_px[1])) >= 3:
                cv2.arrowedLine(canvas, tgt_px, pred_px, (245, 70, 245), 2, cv2.LINE_AA, tipLength=0.25)
                cv2.drawMarker(
                    canvas, pred_px, (245, 70, 245), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA
                )

    # 5b. AnyGrasp 6D parallel-jaw gripper fork overlay
    if T_grasp_base is not None:
        _draw_grasp_fork(
            canvas,
            T_grasp_base,
            grasp_width_m,
            grasp_depth_m,
            K,
            T_base2cam,
            sx,
            sy,
            score=grasp_score,
        )

    # 5c. 3D Placement drop-zone target marker (Pick-and-Place)
    p_pl_eff: Optional[np.ndarray] = None
    if T_place_base is not None:
        p_pl_eff = np.asarray(T_place_base[:3, 3], dtype=np.float64)
    elif p_place_base is not None:
        p_pl_eff = np.asarray(p_place_base, dtype=np.float64).reshape(3)
    if p_pl_eff is not None:
        p_pl = p_pl_eff
        p_pre_vis = p_pl + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        pl_px = _project_point(p_pl, K, T_base2cam, sx, sy)
        pre_px = _project_point(p_pre_vis, K, T_base2cam, sx, sy)
        if pl_px is not None and pre_px is not None:
            cv2.arrowedLine(canvas, pre_px, pl_px, (255, 175, 50), 2, cv2.LINE_AA, tipLength=0.22)
        if pl_px is not None and 0 <= pl_px[0] < out_w and 0 <= pl_px[1] < out_h:
            cv2.drawMarker(
                canvas, pl_px, (20, 20, 20), cv2.MARKER_DIAMOND, 16, 4, cv2.LINE_AA
            )
            cv2.drawMarker(
                canvas, pl_px, (255, 195, 55), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA
            )
            pl_tag = f"PLACE z={p_pl[2]:.2f}m"
            cv2.putText(
                canvas,
                pl_tag,
                (min(out_w - 135, pl_px[0] + 10), max(72, pl_px[1] + 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (20, 20, 20),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                pl_tag,
                (min(out_w - 135, pl_px[0] + 10), max(72, pl_px[1] + 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 220, 90),
                1,
                cv2.LINE_AA,
            )

    # 5d. Planned 3D Collision-Free Detour Path overlay (VoxelPathPlanner)
    if path_waypoints_base is not None and np.asarray(path_waypoints_base).size >= 6:
        wps = np.asarray(path_waypoints_base, dtype=np.float64).reshape(-1, 3)
        proj_wps = [_project_point(pt, K, T_base2cam, sx, sy) for pt in wps]
        for i in range(len(proj_wps) - 1):
            a_px, b_px = proj_wps[i], proj_wps[i + 1]
            if a_px is not None and b_px is not None:
                cv2.line(canvas, a_px, b_px, (20, 20, 20), 5, cv2.LINE_AA)
                cv2.line(canvas, a_px, b_px, (255, 110, 245), 2, cv2.LINE_AA)
        for pt_px in proj_wps[1:-1]:
            if pt_px is not None and 0 <= pt_px[0] < out_w and 0 <= pt_px[1] < out_h:
                cv2.circle(canvas, pt_px, 4, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt_px, 3, (255, 180, 255), -1, cv2.LINE_AA)
        if path_subgoal_base is not None:
            sub_px = _project_point(
                np.asarray(path_subgoal_base, dtype=np.float64).reshape(3),
                K,
                T_base2cam,
                sx,
                sy,
            )
            if sub_px is not None and 0 <= sub_px[0] < out_w and 0 <= sub_px[1] < out_h:
                cv2.circle(canvas, sub_px, 8, (20, 20, 20), 3, cv2.LINE_AA)
                cv2.circle(canvas, sub_px, 7, (80, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    "DETOUR",
                    (min(out_w - 80, sub_px[0] + 10), max(72, sub_px[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (20, 20, 20),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "DETOUR",
                    (min(out_w - 80, sub_px[0] + 10), max(72, sub_px[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (110, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    # 6. Bottom gripper-finger mask band guide line
    if 0.0 < bottom_finger_v_frac < 1.0:
        y_cut = int(round(out_h * bottom_finger_v_frac))
        for x0 in range(0, out_w, 18):
            cv2.line(canvas, (x0, y_cut), (min(out_w - 1, x0 + 9), y_cut), (140, 140, 140), 1)
        cv2.putText(
            canvas,
            "finger-mask band (z<0.28m)",
            (8, min(out_h - 8, y_cut + 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )

    # 7. Picture-in-Picture depth heatmap (bottom-right; resize depth first for ~0.2ms speed!)
    if show_depth_pip and depth_mm is not None and depth_mm.size > 0:
        pip_w, pip_h = 224, 126
        d_small = cv2.resize(depth_mm, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST)
        d_m = d_small.astype(np.float32) * 1e-3
        d_norm = np.clip((d_m - float(depth_min_m)) / max(0.05, float(depth_max_m - depth_min_m)), 0.0, 1.0)
        d_u8 = (d_norm * 255.0).astype(np.uint8)
        d_pip = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
        d_pip[(d_m < float(depth_min_m)) | (d_m > float(depth_max_m))] = (25, 25, 25)
        x0 = out_w - pip_w - 10
        y0 = out_h - pip_h - 10
        canvas[y0 : y0 + pip_h, x0 : x0 + pip_w] = d_pip
        cv2.rectangle(canvas, (x0, y0), (x0 + pip_w, y0 + pip_h), (210, 210, 210), 1)
        cv2.putText(
            canvas,
            f"DEPTH {depth_min_m:.2f}-{depth_max_m:.2f}m [D]",
            (x0 + 5, y0 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    # 8. Translucent Top HUD Bar
    hud_h = 56
    bar = canvas[:hud_h, :].copy()
    bar[:] = (22, 24, 28)
    cv2.addWeighted(bar, 0.78, canvas[:hud_h, :], 0.22, 0.0, dst=canvas[:hud_h, :])

    st_col = _STATE_COLORS_BGR.get(state, (220, 220, 220))
    cv2.rectangle(canvas, (8, 7), (168, 30), st_col, -1)
    cv2.putText(
        canvas,
        state[:14],
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )

    cls_txt = f" | {label} ({conf:.2f})" if label else ""
    line1 = (
        f"Tracker: {tracker_type}{cls_txt} | Hits: {tracker_hits}/{vision_frames} | "
        f"FPS: {fps:.1f} | [G:Replan R:Reset Q:Park]"
    )
    cv2.putText(
        canvas,
        line1,
        (180, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    tgt_txt = (
        f"[{T_tgt_base[0, 3]:.3f},{T_tgt_base[1, 3]:.3f},{T_tgt_base[2, 3]:.3f}]"
        if T_tgt_base is not None
        else "None"
    )
    obs_cnt = 0 if obs_points_base is None else int(obs_points_base.shape[0])
    clr_txt = f"{min_clr_m * 1000.0:.1f}mm" if min_clr_m < 1e6 else "inf"
    clr_col = (70, 80, 255) if min_clr_m < 0.060 else (170, 240, 170)

    line2_left = f"p_tgt={tgt_txt} ee_z={ee_z_m:.3f}m obs={obs_cnt}"
    cv2.putText(
        canvas,
        line2_left,
        (10, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (215, 220, 225),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"clr={clr_txt}",
        (385, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        clr_col,
        2 if min_clr_m < 0.060 else 1,
        cv2.LINE_AA,
    )
    extra_parts = [f"QP={qp_ms:.2f}ms", f"dq={dq_max:.2f}"]
    if gripper_status:
        extra_parts.append(f"G:{gripper_status}")
    if path_status:
        extra_parts.append(path_status)
    if place_status:
        extra_parts.append(place_status)
    if anygrasp_status:
        extra_parts.append(anygrasp_status)
    if cycles_completed > 0:
        extra_parts.append(f"C#{cycles_completed}")
    cv2.putText(
        canvas,
        "  ".join(extra_parts),
        (495, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (215, 225, 235),
        1,
        cv2.LINE_AA,
    )

    return canvas


def _preview_process_main(
    title: str,
    frame_queue: Any,
    stop_event: Any,
    close_event: Any,
    depth_toggle_event: Any,
    replan_event: Any,
    reset_event: Any,
    ready_event: Any,
    init_error_queue: Any,
) -> None:
    """Dedicated Qt5 HighGUI process (runs cv2.imshow on its own main thread)."""
    # Let the parent robot runner handle terminal Ctrl+C cleanly via safe_home!
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.path = [p for p in sys.path if "cmeel.prefix" not in p]
    try:
        import cv2 as _cv2

        _cv2.namedWindow(title, _cv2.WINDOW_NORMAL)
        _cv2.resizeWindow(title, 960, 540)
        # Show initial splash frame immediately so window appears cleanly right away
        splash = np.full((540, 960, 3), 24, dtype=np.uint8)
        _cv2.putText(
            splash,
            "Dynamic 6D CBF-QP Camera Preview - Waiting for frames...",
            (130, 270),
            _cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (220, 230, 240),
            2,
            _cv2.LINE_AA,
        )
        _cv2.imshow(title, splash)
        _cv2.waitKey(1)
        ready_event.set()
    except Exception as exc:
        try:
            init_error_queue.put_nowait(f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
        ready_event.set()
        return

    try:
        while not close_event.is_set():
            try:
                frame = frame_queue.get(timeout=0.03)
                if frame is None:
                    break
                _cv2.imshow(title, frame)
            except queue.Empty:
                pass
            except Exception:
                break

            key = _cv2.waitKey(10) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # q / ESC -> trigger drop-proof safe_home
                stop_event.set()
                break
            if key in (ord("d"), ord("D")):
                if depth_toggle_event.is_set():
                    depth_toggle_event.clear()
                else:
                    depth_toggle_event.set()
            elif key in (ord("g"), ord("G")):
                replan_event.set()
            elif key in (ord("r"), ord("R")):
                reset_event.set()

            try:
                if _cv2.getWindowProperty(title, _cv2.WND_PROP_VISIBLE) < 1:
                    stop_event.set()
                    break
            except Exception:
                pass
    finally:
        try:
            _cv2.destroyAllWindows()
            _cv2.waitKey(1)
        except Exception:
            pass


class LivePreviewWindow:
    """Non-blocking, Qt5-safe, CUDA-safe live OpenCV camera window."""

    def __init__(self, title: str = "B601-RS Dynamic 6D CBF-QP Preview") -> None:
        self.title = str(title)
        self._ctx = mp.get_context("spawn")
        self._queue: Any = None
        self._stop_event: Any = None
        self._close_event: Any = None
        self._depth_toggle_event: Any = None
        self._replan_event: Any = None
        self._reset_event: Any = None
        self._proc: Any = None
        self._active = False
        self._last_fps_t = time.monotonic()
        self._frame_cnt = 0
        self._fps = 0.0

    @property
    def active(self) -> bool:
        return self._active and self._proc is not None and self._proc.is_alive()

    @property
    def stop_requested(self) -> bool:
        return bool(self._stop_event is not None and self._stop_event.is_set())

    @property
    def show_depth_pip(self) -> bool:
        return bool(self._depth_toggle_event is None or self._depth_toggle_event.is_set())

    @property
    def fps(self) -> float:
        return self._fps

    def consume_replan_request(self) -> bool:
        if self._replan_event is not None and self._replan_event.is_set():
            self._replan_event.clear()
            return True
        return False

    def consume_reset_request(self) -> bool:
        if self._reset_event is not None and self._reset_event.is_set():
            self._reset_event.clear()
            return True
        return False

    def start(self, timeout_s: float = 4.0) -> bool:
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            print("[LivePreviewWindow] No DISPLAY detected; running without preview window.")
            return False

        self._queue = self._ctx.Queue(maxsize=1)
        self._stop_event = self._ctx.Event()
        self._close_event = self._ctx.Event()
        self._depth_toggle_event = self._ctx.Event()
        self._depth_toggle_event.set()  # PiP depth enabled by default
        self._replan_event = self._ctx.Event()
        self._reset_event = self._ctx.Event()
        ready_event = self._ctx.Event()
        err_queue = self._ctx.Queue(maxsize=1)

        self._proc = self._ctx.Process(
            target=_preview_process_main,
            args=(
                self.title,
                self._queue,
                self._stop_event,
                self._close_event,
                self._depth_toggle_event,
                self._replan_event,
                self._reset_event,
                ready_event,
                err_queue,
            ),
            daemon=True,
        )
        self._proc.start()
        ready_event.wait(timeout=timeout_s)
        try:
            err_msg = err_queue.get_nowait()
            print(f"[LivePreviewWindow] Disabled (GUI init failed: {err_msg})")
            self.close()
            return False
        except queue.Empty:
            pass

        self._active = self._proc.is_alive()
        if not self._active:
            print("[LivePreviewWindow] Preview window process exited early; continuing headless.")
        return self._active

    def update(self, frame_bgr: np.ndarray) -> None:
        """Non-blocking drop-oldest frame push (never stalls 100 Hz robot control)."""
        if not self.active or self._queue is None:
            return
        self._frame_cnt += 1
        now = time.monotonic()
        if now - self._last_fps_t >= 1.0:
            self._fps = self._frame_cnt / (now - self._last_fps_t)
            self._frame_cnt = 0
            self._last_fps_t = now

        # Drop stale queued frame if viewer hasn't consumed it yet
        try:
            self._queue.get_nowait()
        except Exception:
            pass
        try:
            self._queue.put_nowait(frame_bgr)
        except Exception:
            pass

    def close(self) -> None:
        self._active = False
        if self._close_event is not None:
            self._close_event.set()
        if self._queue is not None:
            try:
                self._queue.get_nowait()
            except Exception:
                pass
            try:
                self._queue.put_nowait(None)
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.join(timeout=1.5)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=0.5)
            except Exception:
                pass
            self._proc = None

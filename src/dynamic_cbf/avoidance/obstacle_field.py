"""Real-time depth point-cloud obstacle field processor for multi-link CBF-QP.

Pipeline per depth frame (or external obstacle cloud):
  1. Strided vectorized back-projection from Gemini 2 depth_mm -> camera -> base frame
     (with bottom-strip near-field gripper-finger stereo-wrap artifact masking).
  2. Workspace AABB crop + tabletop plane filter (tabletop is protected analytically by CBF).
  3. Pinocchio link-capsule self-robot masking (removes the robot's own body/gripper).
  4. Flat-top cylinder target masking (masks target/ArUco corners while keeping hands >3.6 cm
     directly above the target fully visible to CBF-QP).
  5. Fast pure-NumPy hashed voxel downsampling with speckle rejection + noise-guarded
     temporal velocity estimation + free-space ray-carved rolling blind-zone memory.
  6. cKDTree nearest-obstacle query returning top-K closest obstacle points, signed distances,
     and unit normal vectors for every arm control point (link3, link4, link5, gripper_end, ...).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .cbf_qp import ArmKinematics
from ..config import ObstacleFieldConfig


@dataclass
class ControlPointObstacle:
    """Closest obstacle sample associated with a specific arm control sphere."""

    cp_index: int
    frame: str
    obstacle_point: np.ndarray   # (3,) base frame
    obstacle_vel: np.ndarray     # (3,) estimated base-frame velocity (m/s)
    dist_center: float           # ||p_cp - o_k||
    surface_clearance: float     # dist_center - (r_cp + r_obs)
    unit_normal: np.ndarray      # (p_cp - o_k) / ||p_cp - o_k||
    obs_radius: float


@dataclass
class ObstacleQueryResult:
    obstacle_points_base: np.ndarray
    obstacle_velocities_base: np.ndarray
    raw_count: int
    self_masked_count: int
    target_masked_count: int
    per_cp_obstacles: Dict[int, List[ControlPointObstacle]] = field(default_factory=dict)
    min_surface_clearance_m: float = float("inf")
    process_time_ms: float = 0.0
    live_obstacle_points_base: Optional[np.ndarray] = None
    live_obstacle_velocities_base: Optional[np.ndarray] = None


def fast_voxel_downsample(
    points: np.ndarray,
    voxel_size: float,
    velocities: Optional[np.ndarray] = None,
    min_points_per_voxel: int = 1,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Fast vectorized voxel-centroid downsampling in pure NumPy with optional speckle rejection."""
    if points.shape[0] == 0 or voxel_size <= 0.0:
        return points, velocities

    coords = np.floor(points / voxel_size).astype(np.int64)
    # Shift to non-negative indices and pack into 1D int64 key
    mins = coords.min(axis=0)
    shifted = coords - mins
    dims = shifted.max(axis=0) + 1
    keys = (shifted[:, 0] * dims[1] + shifted[:, 1]) * dims[2] + shifted[:, 2]

    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_vox = counts.shape[0]
    centroids = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(centroids, inv, points)
    centroids /= counts[:, None]

    min_pts = max(1, int(min_points_per_voxel))
    keep_vox = counts >= min_pts if min_pts > 1 else None

    if velocities is None:
        if keep_vox is not None:
            return centroids[keep_vox], None
        return centroids, None

    vel_avg = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(vel_avg, inv, velocities)
    vel_avg /= counts[:, None]
    if keep_vox is not None:
        return centroids[keep_vox], vel_avg[keep_vox]
    return centroids, vel_avg


def detect_near_lens_intrusion(
    color_bgr: Optional[np.ndarray],
    prev_gray_small: Optional[np.ndarray],
    depth_mm: Optional[np.ndarray],
    cam_z_m: float,
    *,
    check_rgb_motion: bool = False,
    upper_v_frac: float = 0.72,
    depth_blackout_cam_z_m: float = 0.205,
    depth_blackout_valid_thresh: float = 0.25,
    rgb_pixel_diff_thresh: int = 30,
    rgb_motion_frac_thresh: float = 0.22,
) -> Tuple[bool, str, Optional[np.ndarray]]:
    """Detect hands intruding inside the Eye-in-Hand stereo near blind zone (< 10-15 cm).

    Combines two zero-latency (<0.3 ms) physical cues above the bottom gripper-finger strip:
      1. Stereo depth blackout while camera is well above tabletop & tall obstacles
         (cam_z >= 20.5 cm, strictly above 16 cm stereo min range; valid fraction < 0.25
         indicates a hand blanketing the stereo lenses).
      2. Auto-exposure-invariant structural RGB coverage change during low final descent /
         early grasp close: subtracts per-frame mean brightness so Gemini 2 hardware
         auto-exposure steps produce 0.0 false alarms while a hand sweeping across the ROI
         (>= 22% of pixels shifting by >= 30 gray levels relative to frame mean, or a palm
         completely darkening the lens) triggers immediately.
    """
    reason = ""
    intruded = False

    if depth_mm is not None and depth_mm.size > 0 and float(cam_z_m) >= float(depth_blackout_cam_z_m):
        h_d, w_d = int(depth_mm.shape[0]), int(depth_mm.shape[1])
        r0 = int(0.05 * h_d)
        r1 = max(r0 + 1, int(float(upper_v_frac) * h_d))
        c0 = int(0.10 * w_d)
        c1 = max(c0 + 1, int(0.90 * w_d))
        roi_d = depth_mm[r0:r1:4, c0:c1:4]
        if roi_d.size > 0:
            valid_frac = float(np.mean((roi_d >= 85) & (roi_d <= 2500)))
            if valid_frac < float(depth_blackout_valid_thresh):
                intruded = True
                reason = f"depth_blackout({valid_frac:.2f})"

    gray_small: Optional[np.ndarray] = None
    if color_bgr is not None and color_bgr.size > 0:
        h_c = int(color_bgr.shape[0])
        r1_c = max(1, int(float(upper_v_frac) * h_c))
        roi_bgr = color_bgr[:r1_c, :]
        small_bgr = cv2.resize(roi_bgr, (160, 72), interpolation=cv2.INTER_AREA)
        gray_small = cv2.GaussianBlur(
            cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0
        )
        if check_rgb_motion and prev_gray_small is not None and prev_gray_small.shape == gray_small.shape:
            g_cur_f = gray_small.astype(np.float32)
            g_prv_f = prev_gray_small.astype(np.float32)
            mean_cur = float(np.mean(g_cur_f))
            mean_prv = float(np.mean(g_prv_f))
            # Mean-centered structural diff: immune to uniform Gemini 2 auto-exposure jumps!
            diff_struct = np.abs((g_cur_f - mean_cur) - (g_prv_f - mean_prv))
            motion_frac = float(np.mean(diff_struct >= float(rgb_pixel_diff_thresh)))
            lens_darkened = (mean_prv >= 55.0) and (mean_cur <= 28.0)
            if motion_frac >= float(rgb_motion_frac_thresh) or lens_darkened:
                intruded = True
                tag = (
                    f"rgb_lens_cover({mean_cur:.0f})"
                    if lens_darkened and motion_frac < float(rgb_motion_frac_thresh)
                    else f"rgb_intrusion({motion_frac:.2f})"
                )
                reason = f"{reason}+{tag}" if reason else tag

    return intruded, reason, gray_small


class ObstacleFieldProcessor:
    """Self-masked, target-masked real-time obstacle distance field for CBF-QP."""

    def __init__(
        self,
        kinematics: ArmKinematics,
        cfg: ObstacleFieldConfig,
    ) -> None:
        self.kin = kinematics
        self.cfg = cfg
        self._prev_pts: Optional[np.ndarray] = None
        self._prev_time: Optional[float] = None
        self._prev_vel_est: Optional[np.ndarray] = None
        self._prev_raw_vel: Optional[np.ndarray] = None
        self._prev_motion_streak: Optional[np.ndarray] = None
        self._prev_cam_pos: Optional[np.ndarray] = None
        self._prev_cam_time: Optional[float] = None
        self._obs_memory: List[Tuple[float, np.ndarray, np.ndarray]] = []

    def reset_temporal_state(self) -> None:
        self._prev_pts = None
        self._prev_time = None
        self._prev_vel_est = None
        self._prev_raw_vel = None
        self._prev_motion_streak = None
        self._prev_cam_pos = None
        self._prev_cam_time = None
        self._obs_memory.clear()

    def backproject_depth_to_base(
        self,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        depth_min_m: float = 0.12,
        depth_max_m: float = 1.50,
        bottom_finger_v_frac: float = 0.76,
        bottom_finger_max_depth_m: float = 0.28,
        near_upper_depth_min_m: Optional[float] = 0.095,
    ) -> np.ndarray:
        """Vectorized strided depth back-projection into robot base frame.

        Masks out wrapped-stereo near-field depth artifacts from the robot's own
        gripper fingers sitting in the bottom occlusion strip (v >= 0.76*H, z < 0.28 m),
        while preserving genuine near-field hands down to `near_upper_depth_min_m`
        (9.5 cm) in the clean upper 76% of the frame during low descent.
        """
        if depth_mm is None or depth_mm.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        h_img = int(depth_mm.shape[0])
        stride = max(1, self.cfg.stride)
        d_sub = depth_mm[::stride, ::stride].astype(np.float64) * 1e-3
        eff_min_m = (
            min(float(depth_min_m), float(near_upper_depth_min_m))
            if (near_upper_depth_min_m is not None and bottom_finger_v_frac < 1.0)
            else float(depth_min_m)
        )
        valid = (d_sub >= eff_min_m) & (d_sub <= depth_max_m)
        if bottom_finger_v_frac < 1.0 and bottom_finger_max_depth_m > 0.0:
            v_cut_sub = int(np.floor((h_img * float(bottom_finger_v_frac)) / stride))
            if v_cut_sub < valid.shape[0]:
                valid[v_cut_sub:, :] &= d_sub[v_cut_sub:, :] >= float(bottom_finger_max_depth_m)
        ys_idx, xs_idx = np.nonzero(valid)
        if ys_idx.size == 0:
            return np.empty((0, 3), dtype=np.float64)

        u = (xs_idx * stride).astype(np.float64)
        v = (ys_idx * stride).astype(np.float64)
        z = d_sub[ys_idx, xs_idx]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        pts_cam = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
        return (T_cam2base[:3, :3] @ pts_cam.T).T + T_cam2base[:3, 3]

    def _carve_memory_with_depth(
        self,
        pts_base: np.ndarray,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        depth_min_m: float,
        clear_margin_m: float = 0.04,
    ) -> np.ndarray:
        """Remove remembered base-frame points where the current depth frame sees free space behind them.

        Points outside camera FOV, inside the < depth_min_m near blind zone, or on invalid depth pixels
        are retained so genuine close-range blind-zone obstacles remain protected.
        """
        if pts_base.shape[0] == 0 or depth_mm is None or depth_mm.size == 0:
            return np.ones(pts_base.shape[0], dtype=bool)

        h_img, w_img = int(depth_mm.shape[0]), int(depth_mm.shape[1])
        R_cb = T_cam2base[:3, :3]
        t_cb = T_cam2base[:3, 3]
        pts_cam = (pts_base - t_cb[None, :]) @ R_cb
        z_mem = pts_cam[:, 2]

        # Only test points clearly beyond the camera near blind zone
        in_range = z_mem >= (float(depth_min_m) + 0.02)
        keep = np.ones(pts_base.shape[0], dtype=bool)
        if not np.any(in_range):
            return keep

        idx_r = np.nonzero(in_range)[0]
        p_r = pts_cam[idx_r]
        u = np.rint(float(K[0, 0]) * (p_r[:, 0] / p_r[:, 2]) + float(K[0, 2])).astype(np.int64)
        v = np.rint(float(K[1, 1]) * (p_r[:, 1] / p_r[:, 2]) + float(K[1, 2])).astype(np.int64)
        in_fov = (u >= 0) & (u < w_img) & (v >= 0) & (v < h_img)
        if not np.any(in_fov):
            return keep

        idx_fov = idx_r[in_fov]
        u_f = u[in_fov]
        v_f = v[in_fov]
        z_meas = depth_mm[v_f, u_f].astype(np.float64) * 1e-3
        # Camera sees solid background/table behind where the remembered point used to be -> free space!
        cleared = (z_meas > 0.10) & (z_meas > (z_mem[idx_fov] + float(clear_margin_m)))
        keep[idx_fov[cleared]] = False
        return keep

    def _estimate_point_velocities(
        self,
        pts: np.ndarray,
        timestamp: Optional[float],
        cam_speed_m_s: float = 0.0,
    ) -> np.ndarray:
        """Estimate per-voxel obstacle velocity with 2-frame directional & ego-motion debounce.

        Rejects single-frame Eye-in-Hand camera-motion parallax shifts, back-and-forth stereo
        edge flicker, AND monotonic grazing-angle silhouette creep on stationary tabletop
        obstacles while the Eye-in-Hand camera slews rapidly (`cam_speed_m_s`), while confirming
        genuinely moving hands within 2 consecutive frames (~33 ms at 30 Hz) at full speed.
        """
        n = pts.shape[0]
        vels = np.zeros((n, 3), dtype=np.float64)
        raw_vels_out = np.zeros((n, 3), dtype=np.float64)
        streaks_out = np.zeros(n, dtype=np.int32)
        if (
            timestamp is None
            or self._prev_pts is None
            or self._prev_time is None
            or self._prev_pts.shape[0] == 0
            or n == 0
        ):
            self._prev_pts = pts.copy()
            self._prev_time = timestamp
            self._prev_vel_est = vels.copy()
            self._prev_raw_vel = raw_vels_out
            self._prev_motion_streak = streaks_out
            return vels

        dt = float(timestamp) - self._prev_time
        if dt <= 1e-4 or dt > 0.35:
            self._prev_pts = pts.copy()
            self._prev_time = timestamp
            self._prev_vel_est = vels.copy()
            self._prev_raw_vel = raw_vels_out
            self._prev_motion_streak = streaks_out
            return vels

        cam_spd = float(np.clip(float(cam_speed_m_s), 0.0, 0.25))
        disp_thresh = 0.005 + 0.040 * cam_spd
        speed_thresh = 0.090 + 0.650 * cam_spd

        prev_tree = cKDTree(self._prev_pts)
        max_match_dist = min(0.08, max(0.03, 0.8 * dt))
        dists, idxs = prev_tree.query(pts, k=1, distance_upper_bound=max_match_dist)
        valid = np.isfinite(dists) & (idxs < self._prev_pts.shape[0])
        if np.any(valid):
            v_idxs = idxs[valid]
            disp = pts[valid] - self._prev_pts[v_idxs]
            disp_norm = np.linalg.norm(disp, axis=1, keepdims=True)
            raw_v = disp / dt
            # Clamp max velocity & suppress quantization / ego-motion silhouette-creep jitter
            speeds = np.linalg.norm(raw_v, axis=1, keepdims=True)
            scale = np.minimum(1.0, 0.60 / np.maximum(speeds, 1e-6))
            raw_v = raw_v * scale
            moving_now = (disp_norm[:, 0] >= disp_thresh) & (speeds[:, 0] >= speed_thresh)
            raw_v = np.where(moving_now[:, None], raw_v, 0.0)
            raw_vels_out[valid] = raw_v

            # Directional consistency debounce: require >= 2 consecutive frames moving in a
            # consistent direction (cos_sim >= 0.25) so single-frame ego-motion parallax or
            # oscillating stereo edges on a stationary bottle stay strictly zero!
            m_valid = int(np.sum(valid))
            new_streak = np.zeros(m_valid, dtype=np.int32)
            has_prev_raw = (
                self._prev_raw_vel is not None
                and self._prev_raw_vel.shape[0] == self._prev_pts.shape[0]
                and self._prev_motion_streak is not None
                and self._prev_motion_streak.shape[0] == self._prev_pts.shape[0]
            )
            prev_rv = self._prev_raw_vel[v_idxs] if has_prev_raw else np.zeros_like(raw_v)
            prev_st = self._prev_motion_streak[v_idxs] if has_prev_raw else np.zeros(m_valid, dtype=np.int32)
            prev_spd = np.linalg.norm(prev_rv, axis=1)
            cur_spd = np.linalg.norm(raw_v, axis=1)
            dot_dir = np.sum(raw_v * prev_rv, axis=1)
            consistent = (
                moving_now
                & (prev_spd >= speed_thresh)
                & (dot_dir >= 0.25 * np.maximum(cur_spd * prev_spd, 1e-9))
            )
            new_streak = np.where(consistent, prev_st + 1, np.where(moving_now, 1, 0)).astype(np.int32)
            streaks_out[valid] = new_streak

            has_prev_ema = (
                self._prev_vel_est is not None
                and self._prev_vel_est.shape[0] == self._prev_pts.shape[0]
            )
            prev_ema = self._prev_vel_est[v_idxs] if has_prev_ema else np.zeros_like(raw_v)
            prev_ema_spd = np.linalg.norm(prev_ema, axis=1)
            confirmed = (new_streak >= 2) | (moving_now & (prev_ema_spd >= 0.10))

            # On first confirmation frame (prev_ema == 0), average raw_v & prev_rv to emit full
            # hand velocity immediately without 0.40 EMA startup attenuation
            init_v = 0.50 * raw_v + 0.50 * prev_rv
            ema_v = 0.40 * raw_v + 0.60 * prev_ema
            est_v = np.where((prev_ema_spd >= 0.06)[:, None], ema_v, init_v)
            est_v = np.where(confirmed[:, None], est_v, 0.0)
            # Post-EMA deadband so stationary depth quantization noise stays strictly zero
            v_mag = np.linalg.norm(est_v, axis=1, keepdims=True)
            vels[valid] = np.where(v_mag >= 0.06, est_v, 0.0)

        self._prev_pts = pts.copy()
        self._prev_time = timestamp
        self._prev_vel_est = vels.copy()
        self._prev_raw_vel = raw_vels_out
        self._prev_motion_streak = streaks_out
        return vels

    def process_points(
        self,
        points_base: np.ndarray,
        q6: np.ndarray,
        target_pos_base: Optional[np.ndarray] = None,
        target_radius_m: Optional[float] = None,
        target_top_z_m: Optional[float] = None,
        obstacle_velocities: Optional[np.ndarray] = None,
        timestamp: Optional[float] = None,
        filter_table: bool = True,
        obs_point_radius_m: Optional[float] = None,
        memory_horizon_s: float = 0.0,
        min_points_per_voxel: int = 1,
        carve_depth_info: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = None,
        held_object_sphere: Optional[Any] = None,
        remembered_static_points_base: Optional[np.ndarray] = None,
        payload_control_sphere: Optional[Tuple[np.ndarray, float]] = None,
        cam_pos_base: Optional[np.ndarray] = None,
    ) -> ObstacleQueryResult:
        """Filter base-frame point cloud and query closest obstacles per arm control point."""
        t0 = time.perf_counter()
        cam_speed_m_s = 0.0
        if cam_pos_base is not None and timestamp is not None:
            c_pos = np.asarray(cam_pos_base, dtype=np.float64).reshape(3)
            t_c = float(timestamp)
            if self._prev_cam_pos is not None and self._prev_cam_time is not None:
                dt_c = t_c - self._prev_cam_time
                if 1e-4 < dt_c <= 0.35:
                    cam_speed_m_s = float(
                        min(0.40, float(np.linalg.norm(c_pos - self._prev_cam_pos)) / dt_c)
                    )
            self._prev_cam_pos = c_pos.copy()
            self._prev_cam_time = t_c
        pts = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
        vels_in = (
            None
            if obstacle_velocities is None
            else np.asarray(obstacle_velocities, dtype=np.float64).reshape(-1, 3)
        )
        raw_count = int(pts.shape[0])

        # 1. Workspace AABB + tabletop filter
        if pts.shape[0] > 0:
            ws_min = self.cfg.workspace_min_m
            ws_max = self.cfg.workspace_max_m
            keep = (
                (pts[:, 0] >= ws_min[0])
                & (pts[:, 0] <= ws_max[0])
                & (pts[:, 1] >= ws_min[1])
                & (pts[:, 1] <= ws_max[1])
                & (pts[:, 2] >= ws_min[2])
                & (pts[:, 2] <= ws_max[2])
            )
            if filter_table:
                keep &= pts[:, 2] >= (self.cfg.table_z_m + self.cfg.table_filter_margin_m)
            pts = pts[keep]
            if vels_in is not None:
                vels_in = vels_in[keep]

        # Update Pinocchio kinematics once for both self-masking and control-point queries
        self.kin.update(q6)
        self_centers, self_radii = self.kin.get_self_mask_spheres(
            q6,
            self.cfg.self_mask_links,
            segment_samples=self.cfg.self_mask_segment_samples,
            already_updated=True,
        )

        # 2. Self-robot link-capsule masking (+ optional held object sphere(s) during RETREAT/PLACE)
        self_masked_count = 0
        if held_object_sphere is not None:
            # Support either a single (center, radius) tuple or a sequence of (center, radius) tuples
            if (
                isinstance(held_object_sphere, (list, tuple))
                and len(held_object_sphere) == 2
                and not isinstance(held_object_sphere[1], (list, tuple, np.ndarray))
            ):
                held_list = [held_object_sphere]
            else:
                held_list = list(held_object_sphere)
            extra_c = [np.asarray(hc, dtype=np.float64).reshape(1, 3) for hc, _ in held_list]
            extra_r = [float(hr) for _, hr in held_list]
            if extra_c:
                self_centers = np.vstack([self_centers] + extra_c)
                self_radii = np.concatenate([self_radii, np.asarray(extra_r, dtype=np.float64)])
        if pts.shape[0] > 0:
            # Vectorized squared distance (N, S)
            diff = pts[:, None, :] - self_centers[None, :, :]
            d2 = np.einsum("nsd,nsd->ns", diff, diff)
            inside_self = np.any(d2 <= (self_radii[None, :] ** 2), axis=1)
            self_masked_count = int(np.sum(inside_self))
            keep_self = ~inside_self
            pts = pts[keep_self]
            if vels_in is not None:
                vels_in = vels_in[keep_self]

        # 3. Tracked target object masking (flat-top cylinder so hands above target stay visible!)
        target_masked_count = 0
        t_top_cap_z = None
        if target_pos_base is not None:
            t_pos_tmp = np.asarray(target_pos_base, dtype=np.float64).reshape(3)
            t_top_cap_z = (
                max(float(t_pos_tmp[2]) + 0.036, float(target_top_z_m) + 0.022)
                if target_top_z_m is not None
                else float(t_pos_tmp[2]) + 0.036
            )
        if pts.shape[0] > 0 and target_pos_base is not None:
            t_pos = np.asarray(target_pos_base, dtype=np.float64).reshape(3)
            t_rad = (
                self.cfg.target_mask_radius_m
                if target_radius_m is None
                else float(target_radius_m)
            )
            d2_xy = np.sum((pts[:, :2] - t_pos[None, :2]) ** 2, axis=1)
            inside_tgt = (
                (d2_xy <= (t_rad**2))
                & (pts[:, 2] >= self.cfg.table_z_m - 0.01)
                & (pts[:, 2] <= t_top_cap_z)
            )
            target_masked_count = int(np.sum(inside_tgt))
            keep_tgt = ~inside_tgt
            pts = pts[keep_tgt]
            if vels_in is not None:
                vels_in = vels_in[keep_tgt]

        # 4. Voxel grid downsampling (+ optional speckle rejection for real depth clouds)
        pts, vels_ds = fast_voxel_downsample(
            pts,
            self.cfg.voxel_size_m,
            velocities=vels_in,
            min_points_per_voxel=min_points_per_voxel,
        )
        if vels_ds is None:
            vels_ds = self._estimate_point_velocities(
                pts, timestamp, cam_speed_m_s=cam_speed_m_s
            )

        # 4b. Ray-carved rolling base-frame obstacle memory (guards Eye-in-Hand blind zone / FOV exits
        # without leaving ghost obstacles once the hand leaves and the camera sees free space behind it!)
        if memory_horizon_s > 0.0 and timestamp is not None:
            t_now = float(timestamp)
            if self._obs_memory and t_now < self._obs_memory[-1][0] - 1e-6:
                self._obs_memory.clear()
            cutoff = t_now - float(memory_horizon_s)

            # Prune expired entries and carve out any remembered points now visible as empty space
            pruned_memory: List[Tuple[float, np.ndarray, np.ndarray]] = []
            for ts_m, p_m, v_m in self._obs_memory:
                if ts_m < cutoff or p_m.shape[0] == 0:
                    continue
                if carve_depth_info is not None:
                    d_mm_c, K_c, T_c2b_c, d_min_c = carve_depth_info
                    keep_carve = self._carve_memory_with_depth(
                        p_m, d_mm_c, K_c, T_c2b_c, depth_min_m=d_min_c
                    )
                    p_m = p_m[keep_carve]
                    v_m = v_m[keep_carve]
                if p_m.shape[0] > 0:
                    pruned_memory.append((ts_m, p_m, v_m))
            self._obs_memory = pruned_memory

            if pts.shape[0] > 0:
                self._obs_memory.append((t_now, pts.copy(), vels_ds.copy()))

            if self._obs_memory:
                mem_pts_list = []
                mem_vels_list = []
                for ts_m, p_m, v_m in self._obs_memory:
                    mem_pts_list.append(p_m)
                    if abs(t_now - ts_m) < 1e-9:
                        mem_vels_list.append(v_m)
                    else:
                        # Older remembered blind-zone points act as static barriers (zero chasing vel)
                        mem_vels_list.append(np.zeros_like(v_m))
                pts_merged = np.vstack(mem_pts_list)
                vels_merged = np.vstack(mem_vels_list)

                # Re-apply current self-robot mask so past points never collide with moving links
                if pts_merged.shape[0] > 0:
                    diff_m = pts_merged[:, None, :] - self_centers[None, :, :]
                    d2_self_m = np.einsum("nsd,nsd->ns", diff_m, diff_m)
                    keep_self_m = ~np.any(d2_self_m <= (self_radii[None, :] ** 2), axis=1)
                    pts_merged = pts_merged[keep_self_m]
                    vels_merged = vels_merged[keep_self_m]

                # Re-apply current target flat-top cylinder mask on remembered points
                if target_pos_base is not None and pts_merged.shape[0] > 0:
                    t_pos = np.asarray(target_pos_base, dtype=np.float64).reshape(3)
                    t_rad = (
                        self.cfg.target_mask_radius_m
                        if target_radius_m is None
                        else float(target_radius_m)
                    )
                    d2_xy_m = np.sum((pts_merged[:, :2] - t_pos[None, :2]) ** 2, axis=1)
                    keep_m = ~(
                        (d2_xy_m <= (t_rad**2))
                        & (pts_merged[:, 2] >= self.cfg.table_z_m - 0.01)
                        & (pts_merged[:, 2] <= t_top_cap_z)
                    )
                    pts_merged = pts_merged[keep_m]
                    vels_merged = vels_merged[keep_m]

                pts, vels_out = fast_voxel_downsample(
                    pts_merged, self.cfg.voxel_size_m, velocities=vels_merged
                )
                vels_ds = (
                    vels_out
                    if vels_out is not None
                    else np.zeros((pts.shape[0], 3), dtype=np.float64)
                )

        # Preserve live (+ short rolling memory) cloud BEFORE merging long-horizon static memory
        # so the upper-layer path planner ingests only freshly observed points (zero timestamp feedback loop!)
        live_pts_out = pts.copy()
        live_vels_out = vels_ds.copy()

        # 4c. Merge long-horizon ray-carved static obstacles (e.g. from VoxelPathPlanner 2.5D memory)
        # so 100 Hz CBF-QP stays protective when static tabletop obstacles leave the Eye-in-Hand FOV.
        if remembered_static_points_base is not None:
            rem_arr = np.asarray(remembered_static_points_base, dtype=np.float64)
            if rem_arr.size > 0:
                rem_pts = rem_arr.reshape(-1, 3)
                ws_min = self.cfg.workspace_min_m
                ws_max = self.cfg.workspace_max_m
                keep_rem = (
                    (rem_pts[:, 0] >= ws_min[0])
                    & (rem_pts[:, 0] <= ws_max[0])
                    & (rem_pts[:, 1] >= ws_min[1])
                    & (rem_pts[:, 1] <= ws_max[1])
                    & (rem_pts[:, 2] >= ws_min[2])
                    & (rem_pts[:, 2] <= ws_max[2])
                )
                if filter_table:
                    keep_rem &= rem_pts[:, 2] >= (self.cfg.table_z_m + self.cfg.table_filter_margin_m)
                rem_pts = rem_pts[keep_rem]

                # Mask against current robot + held-object spheres
                if rem_pts.shape[0] > 0:
                    diff_r = rem_pts[:, None, :] - self_centers[None, :, :]
                    d2_self_r = np.einsum("nsd,nsd->ns", diff_r, diff_r)
                    rem_pts = rem_pts[~np.any(d2_self_r <= (self_radii[None, :] ** 2), axis=1)]

                # Mask against current active target/container flat-top cylinder
                if target_pos_base is not None and rem_pts.shape[0] > 0:
                    t_pos = np.asarray(target_pos_base, dtype=np.float64).reshape(3)
                    t_rad = (
                        self.cfg.target_mask_radius_m
                        if target_radius_m is None
                        else float(target_radius_m)
                    )
                    d2_xy_r = np.sum((rem_pts[:, :2] - t_pos[None, :2]) ** 2, axis=1)
                    keep_tr = ~(
                        (d2_xy_r <= (t_rad**2))
                        & (rem_pts[:, 2] >= self.cfg.table_z_m - 0.01)
                        & (rem_pts[:, 2] <= t_top_cap_z)
                    )
                    rem_pts = rem_pts[keep_tr]

                # Suppress residual grazing-angle parallax velocities (< 0.28 m/s) on live voxels
                # lying directly on an already-confirmed stationary obstacle surface (<= 3.5 cm),
                # while keeping genuinely fast human hands (>= 0.28 m/s) 100% dynamic!
                if rem_pts.shape[0] > 0 and pts.shape[0] > 0 and vels_in is None:
                    d_to_stat, _ = cKDTree(rem_pts).query(pts, k=1)
                    sp_live = np.linalg.norm(vels_ds, axis=1)
                    stat_edge = (np.atleast_1d(d_to_stat) <= 0.035) & (sp_live < 0.28)
                    if np.any(stat_edge):
                        vels_ds[stat_edge] = 0.0
                        live_vels_out = vels_ds.copy()

                # Append only remembered points not already represented by a live voxel (preserves live vel!)
                if rem_pts.shape[0] > 0:
                    if pts.shape[0] > 0:
                        d_live, _ = cKDTree(pts).query(rem_pts, k=1)
                        rem_pts = rem_pts[np.atleast_1d(d_live) > 0.75 * float(self.cfg.voxel_size_m)]
                    if rem_pts.shape[0] > 0:
                        rem_vels = np.zeros((rem_pts.shape[0], 3), dtype=np.float64)
                        pts = np.vstack((pts, rem_pts)) if pts.shape[0] > 0 else rem_pts
                        vels_ds = (
                            np.vstack((vels_ds, rem_vels)) if vels_ds.shape[0] > 0 else rem_vels
                        )

        # 5. Query top-K closest obstacle points per arm control point
        cp_list = self.kin.get_control_points(q6, already_updated=True)
        per_cp: Dict[int, List[ControlPointObstacle]] = {}
        min_surface_clr = float("inf")
        r_obs = (
            self.cfg.obstacle_point_radius_m
            if obs_point_radius_m is None
            else float(obs_point_radius_m)
        )

        if pts.shape[0] > 0:
            tree = cKDTree(pts)
            k_query = min(self.cfg.top_k_per_control_point, pts.shape[0])
            for cp_idx, (spec, p_cp, _) in enumerate(cp_list):
                dists, idxs = tree.query(
                    p_cp, k=k_query, distance_upper_bound=self.cfg.max_consider_dist_m
                )
                dists_arr = np.atleast_1d(dists)
                idxs_arr = np.atleast_1d(idxs)
                cp_obs: List[ControlPointObstacle] = []
                for d_val, pt_idx in zip(dists_arr, idxs_arr):
                    if not np.isfinite(d_val) or int(pt_idx) >= pts.shape[0]:
                        continue
                    o_pt = pts[int(pt_idx)]
                    o_vel = vels_ds[int(pt_idx)]
                    vec = p_cp - o_pt
                    dist = float(np.linalg.norm(vec))
                    normal = vec / dist if dist > 1e-6 else np.array([0.0, 0.0, 1.0])
                    surf_clr = dist - (spec.radius_m + r_obs)
                    min_surface_clr = min(min_surface_clr, surf_clr)
                    cp_obs.append(
                        ControlPointObstacle(
                            cp_index=cp_idx,
                            frame=spec.frame,
                            obstacle_point=o_pt,
                            obstacle_vel=o_vel,
                            dist_center=dist,
                            surface_clearance=surf_clr,
                            unit_normal=normal,
                            obs_radius=r_obs,
                        )
                    )
                if cp_obs:
                    per_cp[cp_idx] = cp_obs

            # Optional dynamic held-payload control sphere (active during PLACE_APPROACH transit)
            if payload_control_sphere is not None:
                p_pay = np.asarray(payload_control_sphere[0], dtype=np.float64).reshape(3)
                r_pay = float(payload_control_sphere[1])
                pay_idx = len(cp_list)
                dists, idxs = tree.query(
                    p_pay, k=k_query, distance_upper_bound=self.cfg.max_consider_dist_m
                )
                dists_arr = np.atleast_1d(dists)
                idxs_arr = np.atleast_1d(idxs)
                pay_obs: List[ControlPointObstacle] = []
                for d_val, pt_idx in zip(dists_arr, idxs_arr):
                    if not np.isfinite(d_val) or int(pt_idx) >= pts.shape[0]:
                        continue
                    o_pt = pts[int(pt_idx)]
                    o_vel = vels_ds[int(pt_idx)]
                    vec = p_pay - o_pt
                    dist = float(np.linalg.norm(vec))
                    normal = vec / dist if dist > 1e-6 else np.array([0.0, 0.0, 1.0])
                    surf_clr = dist - (r_pay + r_obs)
                    min_surface_clr = min(min_surface_clr, surf_clr)
                    pay_obs.append(
                        ControlPointObstacle(
                            cp_index=pay_idx,
                            frame="held_payload",
                            obstacle_point=o_pt,
                            obstacle_vel=o_vel,
                            dist_center=dist,
                            surface_clearance=surf_clr,
                            unit_normal=normal,
                            obs_radius=r_obs,
                        )
                    )
                if pay_obs:
                    per_cp[pay_idx] = pay_obs

        return ObstacleQueryResult(
            obstacle_points_base=pts,
            obstacle_velocities_base=vels_ds,
            raw_count=raw_count,
            self_masked_count=self_masked_count,
            target_masked_count=target_masked_count,
            per_cp_obstacles=per_cp,
            min_surface_clearance_m=min_surface_clr,
            process_time_ms=(time.perf_counter() - t0) * 1e3,
            live_obstacle_points_base=live_pts_out,
            live_obstacle_velocities_base=live_vels_out,
        )

    def process_depth(
        self,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        q6: np.ndarray,
        target_pos_base: Optional[np.ndarray] = None,
        target_radius_m: Optional[float] = None,
        target_top_z_m: Optional[float] = None,
        timestamp: Optional[float] = None,
        depth_min_m: float = 0.12,
        depth_max_m: float = 1.50,
        memory_horizon_s: float = 0.50,
        min_points_per_voxel: int = 3,
        held_object_sphere: Optional[Any] = None,
        extra_obstacle_points_base: Optional[np.ndarray] = None,
        remembered_static_points_base: Optional[np.ndarray] = None,
        payload_control_sphere: Optional[Tuple[np.ndarray, float]] = None,
    ) -> ObstacleQueryResult:
        """Full depth-image -> base-frame obstacle field pipeline with ray-carved memory."""
        pts_base = self.backproject_depth_to_base(
            depth_mm, K, T_cam2base, depth_min_m=depth_min_m, depth_max_m=depth_max_m
        )
        if extra_obstacle_points_base is not None and extra_obstacle_points_base.size > 0:
            extra = np.asarray(extra_obstacle_points_base, dtype=np.float64).reshape(-1, 3)
            pts_base = np.vstack([pts_base, extra]) if pts_base.shape[0] > 0 else extra
        return self.process_points(
            pts_base,
            q6,
            target_pos_base=target_pos_base,
            target_radius_m=target_radius_m,
            target_top_z_m=target_top_z_m,
            timestamp=timestamp,
            memory_horizon_s=memory_horizon_s,
            min_points_per_voxel=min_points_per_voxel,
            carve_depth_info=(depth_mm, K, T_cam2base, min(float(depth_min_m), 0.095)),
            held_object_sphere=held_object_sphere,
            remembered_static_points_base=remembered_static_points_base,
            payload_control_sphere=payload_control_sphere,
            cam_pos_base=T_cam2base[:3, 3],
        )

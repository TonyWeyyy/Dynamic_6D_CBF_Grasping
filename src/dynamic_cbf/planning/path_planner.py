"""Upper-Layer 3D Voxel A* Collision-Free Path Planner with Multi-Link Verification.

Upgrades the reactive 100 Hz Multi-Link CBF-QP safety shield into a two-layer
hierarchical motion planner for B601-RS + Eye-in-Hand Orbbec Gemini 2:

  1. Ray-Carved Static Obstacle Memory (`update_obstacles`, `get_static_memory_points`):
     Persists quasi-static obstacles (e.g. tall bottles, boxes, dividers) for up to
     `static_memory_horizon_s` (25.0 s) so obstacles remain remembered across the entire
     pick -> grasp -> retreat -> place -> return cycle even after leaving the Eye-in-Hand
     camera FOV, yet are carved out immediately (< 0.1 s) if removed while visible.
     Remembered static points (with 2.5D column fill) are also fed into the 100 Hz CBF-QP
     safety shield so out-of-FOV obstacles stay protected at the reactive control layer.
  2. 2.5D Column-Extruded Anisotropic EDT + 26-Connected Voxel A* (`plan_path`):
     Checks straight 2.5D anisotropic line-of-sight first (zero overhead when clear).
     Extrudes tabletop obstacles solidly down to the table (`extrude_25d_columns=True`)
     so RGB-D depth shadows underneath/behind an obstacle top are never treated as free air,
     and enforces anisotropic `(r_xy, r_z)` envelopes (including extra vertical over-top
     clearance when carrying a hanging grasped object). Runs 26-connected A* (~1-5 ms) with
     soft clearance penalties, exact 2.5D string-pulling shortcutting, and collision-checked
     Chaikin corner smoothing.
  3. Pinocchio Multi-Link 2.5D Kinematic Verification & Automatic Repair:
     Evaluates all arm control spheres (`link3..gripper_end`) against the 2.5D obstacle
     columns via warm-started damped-LS IK along the candidate detour path. If the
     forearm/wrist clips a tall obstacle while the TCP is clear, blocks the offending local
     zone and re-plans to climb higher or swing around the clearer side.
  4. Pure-Pursuit Lookahead Guidance (`guide_command`):
     Runs at 100 Hz (< 0.05 ms/tick) during `TRACK_APPROACH`, `PLACE_APPROACH`, and
     long `DONE`/`SEARCH` returns to `ready_q`, emitting smoothly advancing SE(3) subgoals
     `T_des` into the 100 Hz CBF-QP safety shield, with path hysteresis and deadlock recovery.
"""

from __future__ import annotations

import heapq
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from ..avoidance.cbf_qp import ArmKinematics
from ..config import PathPlannerConfig, ProjectConfig
from ..grasping.anygrasp import solve_pinocchio_ik
from ..perception.se3_ekf import se3_from_rp, so3_exp, so3_log


def _state_name(state: Any) -> str:
    return str(state.value) if hasattr(state, "value") else str(state)


def _polyline_length(pts: np.ndarray) -> float:
    if pts.shape[0] < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _project_and_lookahead(
    waypoints: np.ndarray,
    p_curr: np.ndarray,
    lookahead_m: float,
    min_arc_m: float = 0.0,
) -> Tuple[np.ndarray, float, float, float]:
    """Project `p_curr` onto a 3D polyline and advance by `lookahead_m`.

    Returns:
        `(p_subgoal, progress_s, remaining_length_m, best_arc_m)` where `progress_s in [0, 1]`.
    """
    pts = np.asarray(waypoints, dtype=np.float64).reshape(-1, 3)
    p = np.asarray(p_curr, dtype=np.float64).reshape(3)
    if pts.shape[0] == 0:
        return p.copy(), 1.0, 0.0, 0.0
    if pts.shape[0] == 1:
        return pts[0].copy(), 1.0, float(np.linalg.norm(pts[0] - p)), 0.0

    segs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-6:
        return pts[-1].copy(), 1.0, float(np.linalg.norm(pts[-1] - p)), 0.0

    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))

    # Closest point on polyline
    best_dist2 = float("inf")
    best_arc = 0.0
    for i in range(segs.shape[0]):
        L = float(seg_lens[i])
        if L < 1e-9:
            t_seg = 0.0
            proj = pts[i]
        else:
            t_seg = float(np.clip(np.dot(p - pts[i], segs[i]) / (L * L), 0.0, 1.0))
            proj = pts[i] + t_seg * segs[i]
        d2 = float(np.sum((p - proj) ** 2))
        if d2 < best_dist2:
            best_dist2 = d2
            best_arc = float(cum_len[i] + t_seg * L)

    # Enforce monotonic forward progress along committed detour (prevents backward snapping)
    best_arc = max(best_arc, min(total_len, float(min_arc_m)))
    remaining = max(0.0, total_len - best_arc)
    target_arc = min(total_len, best_arc + max(0.01, float(lookahead_m)))
    progress_s = float(np.clip(target_arc / total_len, 0.0, 1.0))

    if target_arc >= total_len - 1e-9:
        return pts[-1].copy(), 1.0, remaining, best_arc

    seg_idx = int(np.searchsorted(cum_len, target_arc, side="right")) - 1
    seg_idx = int(np.clip(seg_idx, 0, segs.shape[0] - 1))
    L = float(seg_lens[seg_idx])
    alpha = (target_arc - float(cum_len[seg_idx])) / max(L, 1e-9)
    p_sub = pts[seg_idx] + float(np.clip(alpha, 0.0, 1.0)) * segs[seg_idx]
    return p_sub, progress_s, remaining, best_arc


def _slerp_rot(R_start: np.ndarray, R_goal: np.ndarray, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 1e-6:
        return np.asarray(R_start, dtype=np.float64).copy()
    if a >= 1.0 - 1e-6:
        return np.asarray(R_goal, dtype=np.float64).copy()
    return R_start @ so3_exp(a * so3_log(R_start.T @ R_goal))


@dataclass
class ObstacleBox:
    """Recognized 3D tabletop obstacle with explicit width, depth, height, and position."""

    obs_id: int
    min_xyz: np.ndarray      # (3,) base frame [x_min, y_min, z_bottom]
    max_xyz: np.ndarray      # (3,) base frame [x_max, y_max, z_top]
    center_xyz: np.ndarray   # (3,) geometric box center
    size_xyz: np.ndarray     # (3,) [width_x, width_y, height_z] in meters
    top_z_m: float
    point_count: int
    is_compact: bool = True

    def summary_str(self) -> str:
        wx, wy, hz = self.size_xyz * 100.0
        cx, cy = float(self.center_xyz[0]), float(self.center_xyz[1])
        return f"#{self.obs_id}:{wx:.0f}x{wy:.0f}x{hz:.0f}cm@({cx:.2f},{cy:.2f})"


def extract_obstacle_boxes(
    obs_pts: Optional[np.ndarray],
    *,
    table_z_m: float = 0.0,
    cam_pos_base: Optional[np.ndarray] = None,
    cluster_eps_m: float = 0.045,
    side_margin_m: float = 0.010,
    top_margin_m: float = 0.012,
    shadow_pad_m: float = 0.025,
    min_footprint_m: float = 0.045,
    min_height_m: float = 0.042,
    min_cluster_points: int = 2,
    exclude_cylinders: Optional[List[Tuple[np.ndarray, float, float]]] = None,
) -> List[ObstacleBox]:
    """Cluster tabletop obstacle points into solid 3D bounding boxes (position, width, depth, height).

    Applies:
      - Low tabletop-ripple rejection (`z < table_z_m + min_height_m`) BEFORE clustering so
        shallow stereo desk noise never bridges separate real obstacles into a mega-blob.
      - XY connected-component clustering (`cluster_eps_m`) to separate distinct physical obstacles.
      - Grounding to `table_z_m` + top-edge stereo rounding margin (`top_margin_m`).
      - Camera-ray depth-shadow back-face completion (`shadow_pad_m`) when a single-view RGB-D
        camera only observes the thin front/top shell of an opaque bottle or box.
      - Safe clamping against `exclude_cylinders` (tracked target / placement container) so padding
        never expands an obstacle box into a nearby graspable object or container opening.
    """
    if obs_pts is None:
        return []
    pts = np.asarray(obs_pts, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return []

    # Drop shallow tabletop stereo ripples (< min_height_m) before clustering so low noise
    # never bridges separate objects/obstacles into a giant phantom cluster.
    pts = pts[pts[:, 2] >= (float(table_z_m) + float(min_height_m))]
    if pts.shape[0] == 0:
        return []

    # Fast XY deduplication if dense raw cloud (>600 pts) while preserving max Z per 1.5 cm bin
    if pts.shape[0] > 600:
        xy_idx = np.floor(pts[:, :2] / 0.015).astype(np.int64)
        mins = xy_idx.min(axis=0)
        sh = xy_idx - mins
        dm = sh.max(axis=0) + 1
        flat = sh[:, 0] * dm[1] + sh[:, 1]
        order = np.argsort(-pts[:, 2])
        _, first_pos = np.unique(flat[order], return_index=True)
        work_pts = pts[order[first_pos]]
    else:
        work_pts = pts

    n = work_pts.shape[0]
    tree_xy = cKDTree(work_pts[:, :2])
    nbrs = tree_xy.query_ball_tree(tree_xy, r=max(0.02, float(cluster_eps_m)))

    visited = np.zeros(n, dtype=bool)
    raw_boxes: List[ObstacleBox] = []
    cam_xy = (
        None
        if cam_pos_base is None
        else np.asarray(cam_pos_base, dtype=np.float64).reshape(3)[:2]
    )

    for i in range(n):
        if visited[i]:
            continue
        comp_idx: List[int] = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp_idx.append(cur)
            for nb in nbrs[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)

        c_pts = work_pts[comp_idx]
        if c_pts.shape[0] < max(1, int(min_cluster_points)):
            continue
        raw_x_lo = float(np.min(c_pts[:, 0]))
        raw_x_hi = float(np.max(c_pts[:, 0]))
        raw_y_lo = float(np.min(c_pts[:, 1]))
        raw_y_hi = float(np.max(c_pts[:, 1]))
        z_bot = float(table_z_m)
        z_top = max(z_bot + 0.025, float(np.max(c_pts[:, 2])) + float(top_margin_m))

        x_lo = raw_x_lo - float(side_margin_m)
        x_hi = raw_x_hi + float(side_margin_m)
        y_lo = raw_y_lo - float(side_margin_m)
        y_hi = raw_y_hi + float(side_margin_m)

        # Back-face depth-shadow completion along horizontal camera viewing ray
        if cam_xy is not None and shadow_pad_m > 0.0:
            c_xy = np.array([0.5 * (raw_x_lo + raw_x_hi), 0.5 * (raw_y_lo + raw_y_hi)], dtype=np.float64)
            ray = c_xy - cam_xy
            ray_n = float(np.linalg.norm(ray))
            if ray_n > 1e-3:
                u_ray = ray / ray_n
                if (x_hi - x_lo) < 0.065:
                    px = float(shadow_pad_m) * abs(float(u_ray[0]))
                    if u_ray[0] >= 0.0:
                        x_hi += px
                    else:
                        x_lo -= px
                if (y_hi - y_lo) < 0.065:
                    py = float(shadow_pad_m) * abs(float(u_ray[1]))
                    if u_ray[1] >= 0.0:
                        y_hi += py
                    else:
                        y_lo -= py

        # Enforce minimum physical footprint for thin observed poles/edges
        min_fp = max(0.02, float(min_footprint_m))
        if (x_hi - x_lo) < min_fp:
            mx = 0.5 * (x_lo + x_hi)
            x_lo, x_hi = mx - 0.5 * min_fp, mx + 0.5 * min_fp
        if (y_hi - y_lo) < min_fp:
            my = 0.5 * (y_lo + y_hi)
            y_lo, y_hi = my - 0.5 * min_fp, my + 0.5 * min_fp

        # Clamp ADDED padding so it never encroaches into tracked target or container opening
        if exclude_cylinders:
            for ex_xy_raw, ex_r_raw, _ in exclude_cylinders:
                ex_xy = np.asarray(ex_xy_raw, dtype=np.float64).reshape(2)
                ex_r = float(ex_r_raw)
                if y_lo <= ex_xy[1] + ex_r and y_hi >= ex_xy[1] - ex_r:
                    if raw_x_hi <= ex_xy[0] - ex_r:
                        x_hi = min(x_hi, max(raw_x_hi, ex_xy[0] - ex_r - 0.005))
                    if raw_x_lo >= ex_xy[0] + ex_r:
                        x_lo = max(x_lo, min(raw_x_lo, ex_xy[0] + ex_r + 0.005))
                if x_lo <= ex_xy[0] + ex_r and x_hi >= ex_xy[0] - ex_r:
                    if raw_y_hi <= ex_xy[1] - ex_r:
                        y_hi = min(y_hi, max(raw_y_hi, ex_xy[1] - ex_r - 0.005))
                    if raw_y_lo >= ex_xy[1] + ex_r:
                        y_lo = max(y_lo, min(raw_y_lo, ex_xy[1] + ex_r + 0.005))

        min_xyz = np.array([x_lo, y_lo, z_bot], dtype=np.float64)
        max_xyz = np.array([x_hi, y_hi, z_top], dtype=np.float64)
        size_xyz = np.maximum(0.01, max_xyz - min_xyz)
        center_xyz = 0.5 * (min_xyz + max_xyz)
        # Compact box or straight wall (avoid filling interior of huge L-shaped clusters)
        is_compact = bool(size_xyz[0] <= 0.26 or size_xyz[1] <= 0.26)
        raw_boxes.append(
            ObstacleBox(
                obs_id=0,
                min_xyz=min_xyz,
                max_xyz=max_xyz,
                center_xyz=center_xyz,
                size_xyz=size_xyz,
                top_z_m=float(z_top),
                point_count=int(len(comp_idx)),
                is_compact=is_compact,
            )
        )

    raw_boxes.sort(key=lambda b: (round(float(b.center_xyz[0]), 2), round(float(b.center_xyz[1]), 2)))
    for idx_b, box in enumerate(raw_boxes, start=1):
        box.obs_id = idx_b
    return raw_boxes


def sample_obstacle_box_surface(
    boxes: List[ObstacleBox],
    *,
    step_m: float = 0.035,
    z_floor_m: float = 0.035,
) -> np.ndarray:
    """Sample solid top + 4 vertical side faces of recognized `ObstacleBox`es for 100 Hz CBF-QP."""
    if not boxes:
        return np.empty((0, 3), dtype=np.float64)
    step = max(0.020, float(step_m))
    zf = float(z_floor_m)
    chunks: List[np.ndarray] = []
    for box in boxes:
        if not box.is_compact:
            continue
        x0, y0, _ = box.min_xyz
        x1, y1, z1 = box.max_xyz
        z0 = min(z1, max(float(box.min_xyz[2]), zf))
        nx = max(2, int(math.ceil((x1 - x0) / step)) + 1)
        ny = max(2, int(math.ceil((y1 - y0) / step)) + 1)
        nz = max(2, int(math.ceil(max(0.0, z1 - z0) / step)) + 1)
        xs = np.linspace(x0, x1, nx)
        ys = np.linspace(y0, y1, ny)
        zs = np.linspace(z0, z1, nz)
        # Top face
        tx, ty = np.meshgrid(xs, ys, indexing="ij")
        chunks.append(np.column_stack((tx.ravel(), ty.ravel(), np.full(tx.size, z1))))
        # 4 vertical faces (x=x0, x=x1, y=y0, y=y1)
        sy, sz = np.meshgrid(ys, zs, indexing="ij")
        chunks.append(np.column_stack((np.full(sy.size, x0), sy.ravel(), sz.ravel())))
        chunks.append(np.column_stack((np.full(sy.size, x1), sy.ravel(), sz.ravel())))
        if nx > 2:
            sx, sz2 = np.meshgrid(xs[1:-1], zs, indexing="ij")
            chunks.append(np.column_stack((sx.ravel(), np.full(sx.size, y0), sz2.ravel())))
            chunks.append(np.column_stack((sx.ravel(), np.full(sx.size, y1), sz2.ravel())))
    if not chunks:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(chunks)


@dataclass
class PathPlanResult:
    """Result returned by `VoxelPathPlanner.plan_path(...)`."""

    waypoints: np.ndarray
    is_detour: bool
    success: bool
    plan_time_ms: float
    expansions: int
    min_ee_clearance_m: float
    min_multilink_clearance_m: float
    multilink_repaired: bool = False
    reason: str = "direct"


@dataclass
class GuidedCommand:
    """100 Hz guided command returned by `VoxelPathPlanner.guide_command(...)`."""

    T_des: np.ndarray
    v_ff: np.ndarray
    omega_ff: np.ndarray
    is_detour: bool
    waypoints: Optional[np.ndarray] = None
    subgoal_pos: Optional[np.ndarray] = None
    plan_time_ms: float = 0.0
    status_text: str = ""


class VoxelPathPlanner:
    """Plug-and-play 3D Voxel A* + Multi-Link Verified Path Planner.

    Sits above `ObstacleAvoidanceModule` (100 Hz CBF-QP) to route around static
    obstacles during `TRACK_APPROACH` and `PLACE_APPROACH` without local-minimum
    stalls.
    """

    def __init__(
        self,
        cfg: PathPlannerConfig,
        kin: Optional[ArmKinematics] = None,
        *,
        obs_point_radius_m: float = 0.015,
        table_z_m: float = 0.0,
        enabled: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg
        self.kin = kin
        self.obs_point_radius_m = float(obs_point_radius_m)
        self.table_z_m = float(table_z_m)
        self.enabled: bool = bool(cfg.enabled if enabled is None else enabled)
        self._pin_data = kin.model.createData() if kin is not None else None
        self._worker_pin_data = kin.model.createData() if kin is not None else None

        # Precompute 3D planning voxel grid geometry
        self.ws_min = np.asarray(cfg.workspace_min_m, dtype=np.float64).reshape(3)
        self.ws_max = np.asarray(cfg.workspace_max_m, dtype=np.float64).reshape(3)
        self.res = max(0.010, float(cfg.voxel_size_m))
        self.dims = np.maximum(
            2, np.ceil((self.ws_max - self.ws_min) / self.res).astype(np.int64)
        )
        self.nx, self.ny, self.nz = int(self.dims[0]), int(self.dims[1]), int(self.dims[2])
        self.n_cells = self.nx * self.ny * self.nz
        self._stride_x = self.ny * self.nz
        self._stride_y = self.nz

        xs = self.ws_min[0] + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.res
        ys = self.ws_min[1] + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.res
        zs = self.ws_min[2] + (np.arange(self.nz, dtype=np.float64) + 0.5) * self.res
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        self._cell_centers = np.stack((gx, gy, gz), axis=-1)  # (nx, ny, nz, 3)

        # Workspace radial + shoulder reachability mask
        r_xy = np.hypot(gx, gy)
        r_shoulder = np.sqrt(gx * gx + gy * gy + (gz - 0.14) ** 2)
        self._reach_valid = (
            (r_xy >= float(cfg.min_radial_reach_m))
            & (r_xy <= float(cfg.max_radial_reach_m))
            & (r_shoulder <= float(cfg.max_radial_reach_m) + 0.05)
        )

        # Precompute 26-connected neighbor offsets & step costs
        self._neighbors: List[Tuple[int, int, int, int, float]] = []
        zw = max(0.5, float(cfg.z_climb_weight))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    flat_delta = dx * self._stride_x + dy * self._stride_y + dz
                    step_cost = math.sqrt(dx * dx + dy * dy + (zw * dz) * (zw * dz)) * self.res
                    self._neighbors.append((dx, dy, dz, flat_delta, step_cost))

        # Static obstacle memory, active merged point cloud, & recognized 3D ObstacleBoxes
        self._mem_voxel_size = 0.020
        self._static_mem: Dict[Tuple[int, int, int], Tuple[float, np.ndarray]] = {}
        self._mem_candidates: Dict[Tuple[int, int, int], Tuple[float, int, np.ndarray]] = {}
        self._active_obstacles: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._active_tree: Optional[cKDTree] = None
        self._obstacle_boxes: List[ObstacleBox] = []
        self._last_cam_pos_base: Optional[np.ndarray] = None
        self._held_object_size_m: Optional[np.ndarray] = None

        # Active tracking / replanning state
        self._active_plan: Optional[PathPlanResult] = None
        self._active_phase: str = ""
        self._active_goal_pos: Optional[np.ndarray] = None
        self._active_R_start: Optional[np.ndarray] = None
        self._active_arc_m: float = 0.0
        self._last_plan_t: float = -1e9
        self._deadlock_start_t: float = -1e9
        self._last_status_text: str = "PP:ready" if self.enabled else "PP:OFF"
        self.total_replans: int = 0
        self.total_detours: int = 0

        # Optional background worker thread so 100 Hz control NEVER blocks on A* / multi-link IK repair
        self._async_lock = threading.Lock()
        self._async_cond = threading.Condition(self._async_lock)
        self._async_running: bool = False
        self._worker_stop: bool = False
        self._worker_thread: Optional[threading.Thread] = None
        self._plan_generation: int = 0
        self._worker_busy: bool = False
        self._pending_req: Optional[Dict[str, Any]] = None
        self._completed_resp: Optional[Dict[str, Any]] = None
        self._last_worker_error: Optional[str] = None

    @classmethod
    def from_config(
        cls,
        cfg: ProjectConfig,
        kin: Optional[ArmKinematics] = None,
        *,
        enabled: Optional[bool] = None,
    ) -> "VoxelPathPlanner":
        return cls(
            cfg=cfg.path_planner,
            kin=kin,
            obs_point_radius_m=cfg.obstacle_field.obstacle_point_radius_m,
            table_z_m=cfg.obstacle_field.table_z_m,
            enabled=enabled,
        )

    @property
    def active_plan(self) -> Optional[PathPlanResult]:
        return self._active_plan

    @property
    def obstacle_boxes(self) -> List[ObstacleBox]:
        return list(self._obstacle_boxes)

    def obstacle_summary(self, max_boxes: int = 3) -> str:
        """Compact human-readable summary of recognized 3D obstacle dimensions."""
        if not self._obstacle_boxes:
            return ""
        shown = [b.summary_str() for b in self._obstacle_boxes[: max(1, int(max_boxes))]]
        suffix = f"+{len(self._obstacle_boxes) - len(shown)}" if len(self._obstacle_boxes) > len(shown) else ""
        return "obs_box=[" + ",".join(shown) + suffix + "]"

    @property
    def is_detour_active(self) -> bool:
        return bool(
            self.enabled
            and self._active_plan is not None
            and self._active_plan.is_detour
            and self._active_plan.success
        )

    @property
    def active_obstacle_count(self) -> int:
        return int(self._active_obstacles.shape[0])

    @property
    def status_text(self) -> str:
        return self._last_status_text

    @property
    def is_async_running(self) -> bool:
        return bool(self._async_running)

    def start_async(self) -> None:
        """Start daemon background thread for non-blocking 3D A* + multi-link replanning."""
        if not self.enabled:
            return
        with self._async_cond:
            if self._async_running and self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._worker_stop = False
            self._worker_busy = False
            self._pending_req = None
            self._completed_resp = None
            self._last_worker_error = None
            self._async_running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name="VoxelPathPlannerWorker", daemon=True
            )
            self._worker_thread.start()

    def start(self) -> None:
        """Alias for `start_async()` matching GraspingModule / PerceptionModule lifecycle."""
        self.start_async()

    def stop_async(self, timeout_s: float = 1.0) -> None:
        """Stop background planning thread cleanly."""
        with self._async_cond:
            self._worker_stop = True
            self._async_running = False
            self._pending_req = None
            self._completed_resp = None
            self._plan_generation += 1
            self._async_cond.notify_all()
            th = self._worker_thread
            self._worker_thread = None
        if th is not None and th.is_alive():
            th.join(timeout=max(0.1, float(timeout_s)))

    def stop(self, timeout_s: float = 1.0) -> None:
        """Alias for `stop_async()` matching GraspingModule / PerceptionModule lifecycle."""
        self.stop_async(timeout_s=timeout_s)

    def _invalidate_async(self) -> None:
        with self._async_lock:
            self._plan_generation += 1
            self._pending_req = None
            self._completed_resp = None

    def _worker_loop(self) -> None:
        while True:
            with self._async_cond:
                while (not self._worker_stop) and (self._pending_req is None):
                    self._async_cond.wait(timeout=0.25)
                if self._worker_stop:
                    self._worker_busy = False
                    return
                req = self._pending_req
                self._pending_req = None
                if req is None:
                    continue
                self._worker_busy = True

            try:
                plan = self.plan_path(
                    req["p_start"],
                    req["p_goal"],
                    q_curr=req["q_curr"],
                    R_start=req["R_start"],
                    R_goal=req["R_goal"],
                    is_holding=req["is_holding"],
                    held_object_size_m=req["held_obj_size"],
                    obstacle_points=req["obs_pts"],
                    obstacle_boxes=req["obs_boxes"],
                    force_astar=req["force_astar"],
                    pin_data=self._worker_pin_data,
                )
                err_msg = None
            except Exception as exc:
                plan = None
                err_msg = f"{type(exc).__name__}: {exc}"

            with self._async_cond:
                self._worker_busy = False
                if err_msg is not None:
                    self._last_worker_error = err_msg
                elif (
                    (not self._worker_stop)
                    and plan is not None
                    and int(req["generation"]) == self._plan_generation
                ):
                    self._completed_resp = {
                        "generation": int(req["generation"]),
                        "phase": str(req["phase"]),
                        "plan": plan,
                        "R_start": req["R_start"],
                        "p_goal": req["p_goal"],
                        "deadlocked": bool(req["force_astar"]),
                        "t_req": float(req["t_req"]),
                    }

    def reset(self, *, clear_static_memory: bool = False) -> None:
        """Reset active path state (optionally also clearing static obstacle memory)."""
        self._invalidate_async()
        self._active_plan = None
        self._active_phase = ""
        self._active_goal_pos = None
        self._active_R_start = None
        self._active_arc_m = 0.0
        self._last_plan_t = -1e9
        self._deadlock_start_t = -1e9
        self._held_object_size_m = None
        self._last_status_text = "PP:ready" if self.enabled else "PP:OFF"
        if clear_static_memory:
            self._static_mem.clear()
            self._mem_candidates.clear()
            self._active_obstacles = np.empty((0, 3), dtype=np.float64)
            self._active_tree = None
            self._obstacle_boxes = []

    # ------------------------------------------------------------------
    # 1. Ray-Carved Static Obstacle Memory
    # ------------------------------------------------------------------

    @staticmethod
    def _carve_points_with_depth(
        pts_base: np.ndarray,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        depth_min_m: float,
        clear_margin_m: float = 0.04,
    ) -> np.ndarray:
        """Return boolean mask of remembered points that are NOT contradicted by current depth."""
        if pts_base.shape[0] == 0 or depth_mm is None or depth_mm.size == 0:
            return np.ones(pts_base.shape[0], dtype=bool)

        h_img, w_img = int(depth_mm.shape[0]), int(depth_mm.shape[1])
        R_cb = T_cam2base[:3, :3]
        t_cb = T_cam2base[:3, 3]
        pts_cam = (pts_base - t_cb[None, :]) @ R_cb
        z_mem = pts_cam[:, 2]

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
        z_meas = depth_mm[v[in_fov], u[in_fov]].astype(np.float64) * 1e-3
        cleared = (z_meas > 0.10) & (z_meas > (z_mem[idx_fov] + float(clear_margin_m)))
        keep[idx_fov[cleared]] = False
        return keep

    @staticmethod
    def _normalize_held_spheres(held_sphere: Optional[Any]) -> List[Tuple[np.ndarray, float]]:
        if held_sphere is None:
            return []
        if (
            isinstance(held_sphere, (list, tuple))
            and len(held_sphere) == 2
            and not isinstance(held_sphere[1], (list, tuple, np.ndarray))
        ):
            return [(np.asarray(held_sphere[0], dtype=np.float64).reshape(3), float(held_sphere[1]))]
        return [
            (np.asarray(hc, dtype=np.float64).reshape(3), float(hr))
            for hc, hr in held_sphere
        ]

    def update_obstacles(
        self,
        obs_points_base: Optional[np.ndarray],
        obs_velocities_base: Optional[np.ndarray] = None,
        timestamp_s: Optional[float] = None,
        *,
        p_ee: Optional[np.ndarray] = None,
        cam_pos_base: Optional[np.ndarray] = None,
        is_holding: bool = False,
        held_object_size_m: Optional[np.ndarray] = None,
        allow_persist: bool = True,
        min_persist_hits: int = 1,
        carve_depth_info: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = None,
        target_exclude: Optional[Tuple[np.ndarray, float, float]] = None,
        container_exclude: Optional[Tuple[np.ndarray, float, float]] = None,
        held_sphere: Optional[Any] = None,
    ) -> int:
        """Update merged obstacle map, ray-carved static memory, and recognized 3D ObstacleBoxes."""
        if not self.enabled:
            self._active_obstacles = np.empty((0, 3), dtype=np.float64)
            self._active_tree = None
            self._obstacle_boxes = []
            return 0

        t_now = float(time.monotonic() if timestamp_s is None else timestamp_s)
        horizon = max(0.0, float(self.cfg.static_memory_horizon_s))
        held_list = self._normalize_held_spheres(held_sphere)
        if cam_pos_base is not None:
            self._last_cam_pos_base = np.asarray(cam_pos_base, dtype=np.float64).reshape(3).copy()
        elif carve_depth_info is not None:
            self._last_cam_pos_base = np.asarray(carve_depth_info[2][:3, 3], dtype=np.float64).reshape(3).copy()
        if held_object_size_m is not None:
            self._held_object_size_m = np.asarray(held_object_size_m, dtype=np.float64).reshape(3).copy()

        # 1. Prune expired static memory and carve free space visible in current depth frame
        if self._static_mem:
            if horizon <= 0.0:
                self._static_mem.clear()
            else:
                cutoff = t_now - horizon
                expired = [k for k, (ts, _) in self._static_mem.items() if ts < cutoff or ts > t_now + 1.0]
                for k in expired:
                    del self._static_mem[k]

        if self._static_mem and carve_depth_info is not None:
            keys_list = list(self._static_mem.keys())
            pts_mem = np.vstack([self._static_mem[k][1] for k in keys_list])
            d_mm, K, T_c2b, d_min = carve_depth_info
            keep_mask = self._carve_points_with_depth(pts_mem, d_mm, K, T_c2b, d_min)
            if not np.all(keep_mask):
                for k, keep in zip(keys_list, keep_mask):
                    if not keep:
                        del self._static_mem[k]

        # 2. Ingest current live obstacle points; persist quasi-static ones into memory
        live_pts = (
            np.empty((0, 3), dtype=np.float64)
            if obs_points_base is None or np.asarray(obs_points_base).size == 0
            else np.asarray(obs_points_base, dtype=np.float64).reshape(-1, 3)
        )
        if live_pts.shape[0] > 0:
            # Keep points near planning workspace (with padding for inflation radius)
            pad = float(self.cfg.inflation_radius_m) + float(self.cfg.soft_clearance_m) + 0.04
            in_box = (
                (live_pts[:, 0] >= self.ws_min[0] - pad)
                & (live_pts[:, 0] <= self.ws_max[0] + pad)
                & (live_pts[:, 1] >= self.ws_min[1] - pad)
                & (live_pts[:, 1] <= self.ws_max[1] + pad)
                & (live_pts[:, 2] >= self.ws_min[2] - pad)
                & (live_pts[:, 2] <= self.ws_max[2] + pad)
            )
            live_pts = live_pts[in_box]
            if obs_velocities_base is not None and np.asarray(obs_velocities_base).size > 0:
                live_vels = np.asarray(obs_velocities_base, dtype=np.float64).reshape(-1, 3)[in_box]
                speeds = np.linalg.norm(live_vels, axis=1)
                static_mask = speeds < float(self.cfg.static_vel_thresh_m_s)
            else:
                static_mask = np.ones(live_pts.shape[0], dtype=bool)

            # NEVER persist near-gripper, held-object fringe, or tracked target into static memory!
            # Prevents a carried toy from painting a phantom ghost trail behind the moving arm.
            if p_ee is not None and live_pts.shape[0] > 0:
                ee_v = np.asarray(p_ee, dtype=np.float64).reshape(3)
                guard_r = 0.175 if is_holding else 0.085
                static_mask &= np.sum((live_pts - ee_v[None, :]) ** 2, axis=1) > (guard_r * guard_r)
            for hc, hr in held_list:
                static_mask &= np.sum((live_pts - hc[None, :]) ** 2, axis=1) > ((hr + 0.025) ** 2)
            if target_exclude is not None and live_pts.shape[0] > 0:
                t_p_s = np.asarray(target_exclude[0], dtype=np.float64).reshape(3)
                t_r_s = float(target_exclude[1])
                t_top_s = float(target_exclude[2])
                d2_ts = np.sum((live_pts[:, :2] - t_p_s[None, :2]) ** 2, axis=1)
                static_mask &= ~((d2_ts <= t_r_s * t_r_s) & (live_pts[:, 2] <= t_top_s))
            if container_exclude is not None and live_pts.shape[0] > 0:
                c_xy_s = np.asarray(container_exclude[0], dtype=np.float64).reshape(2)
                c_r_s = float(container_exclude[1]) + 0.015
                c_top_s = float(container_exclude[2]) + 0.020
                d2_cs = np.sum((live_pts[:, :2] - c_xy_s[None, :]) ** 2, axis=1)
                static_mask &= ~((d2_cs <= c_r_s * c_r_s) & (live_pts[:, 2] <= c_top_s))

            if allow_persist and horizon > 0.0 and np.any(static_mask):
                req_hits = max(1, int(min_persist_hits))
                if req_hits > 1 and self._mem_candidates:
                    cand_cut = t_now - 0.55
                    stale_c = [
                        k for k, (ts_c, _, _) in self._mem_candidates.items()
                        if ts_c < cand_cut or ts_c > t_now + 1.0
                    ]
                    for k in stale_c:
                        del self._mem_candidates[k]
                s_pts = live_pts[static_mask]
                v_keys = np.floor(s_pts / self._mem_voxel_size).astype(np.int64)
                for pt, vk in zip(s_pts, v_keys):
                    key = (int(vk[0]), int(vk[1]), int(vk[2]))
                    if key in self._static_mem:
                        _, old_p = self._static_mem[key]
                        self._static_mem[key] = (t_now, 0.5 * old_p + 0.5 * pt)
                    elif req_hits <= 1:
                        self._static_mem[key] = (t_now, pt.copy())
                    else:
                        prev_c = self._mem_candidates.get(key)
                        if prev_c is not None:
                            _, cnt_c, avg_c = prev_c
                            new_cnt = cnt_c + 1
                            new_avg = 0.5 * avg_c + 0.5 * pt
                            if new_cnt >= req_hits:
                                self._static_mem[key] = (t_now, new_avg)
                                del self._mem_candidates[key]
                            else:
                                self._mem_candidates[key] = (t_now, new_cnt, new_avg)
                        else:
                            self._mem_candidates[key] = (t_now, 1, pt.copy())

        # Purge any previously remembered voxels falling inside the locked container or target
        # (prevents a 6 cm box rim from ever merging with a nearby tall obstacle into a phantom roof!)
        if self._static_mem and (container_exclude is not None or target_exclude is not None):
            purge_keys: List[Tuple[int, int, int]] = []
            c_xy_p = (
                np.asarray(container_exclude[0], dtype=np.float64).reshape(2)
                if container_exclude is not None
                else None
            )
            c_r2_p = ((float(container_exclude[1]) + 0.015) ** 2) if container_exclude is not None else 0.0
            c_top_p = (float(container_exclude[2]) + 0.020) if container_exclude is not None else 0.0
            t_xy_p = (
                np.asarray(target_exclude[0], dtype=np.float64).reshape(3)[:2]
                if target_exclude is not None
                else None
            )
            t_r2_p = (float(target_exclude[1]) ** 2) if target_exclude is not None else 0.0
            t_top_p = float(target_exclude[2]) if target_exclude is not None else 0.0
            for k_mem, (_, p_mem) in self._static_mem.items():
                if c_xy_p is not None and float(p_mem[2]) <= c_top_p:
                    dx_c = float(p_mem[0]) - float(c_xy_p[0])
                    dy_c = float(p_mem[1]) - float(c_xy_p[1])
                    if (dx_c * dx_c + dy_c * dy_c) <= c_r2_p:
                        purge_keys.append(k_mem)
                        continue
                if t_xy_p is not None and float(p_mem[2]) <= t_top_p:
                    dx_t = float(p_mem[0]) - float(t_xy_p[0])
                    dy_t = float(p_mem[1]) - float(t_xy_p[1])
                    if (dx_t * dx_t + dy_t * dy_t) <= t_r2_p:
                        purge_keys.append(k_mem)
            for k_mem in purge_keys:
                del self._static_mem[k_mem]

        # 3. Merge live + remembered static points
        parts: List[np.ndarray] = []
        if live_pts.shape[0] > 0:
            parts.append(live_pts)
        if self._static_mem:
            parts.append(np.vstack([v[1] for v in self._static_mem.values()]))

        if not parts:
            self._active_obstacles = np.empty((0, 3), dtype=np.float64)
            self._active_tree = None
            self._obstacle_boxes = []
            return 0

        merged = np.vstack(parts)

        # 4. Exclude target cylinder, container below-rim cylinder, held spheres, and EE bubble
        keep = np.ones(merged.shape[0], dtype=bool)
        excl_cyls: List[Tuple[np.ndarray, float, float]] = []
        if target_exclude is not None:
            t_p = np.asarray(target_exclude[0], dtype=np.float64).reshape(3)
            t_r = float(target_exclude[1])
            t_top = float(target_exclude[2])
            d2_t = np.sum((merged[:, :2] - t_p[None, :2]) ** 2, axis=1)
            keep &= ~((d2_t <= t_r * t_r) & (merged[:, 2] <= t_top))
            excl_cyls.append((t_p[:2], t_r, t_top))
        if container_exclude is not None:
            c_xy = np.asarray(container_exclude[0], dtype=np.float64).reshape(2)
            c_r = float(container_exclude[1])
            c_top = float(container_exclude[2])
            d2_c = np.sum((merged[:, :2] - c_xy[None, :]) ** 2, axis=1)
            keep &= ~((d2_c <= c_r * c_r) & (merged[:, 2] <= c_top))
            excl_cyls.append((c_xy, c_r, c_top))
        for hc, hr in held_list:
            keep &= np.sum((merged - hc[None, :]) ** 2, axis=1) > (hr * hr)
        if p_ee is not None:
            ee = np.asarray(p_ee, dtype=np.float64).reshape(3)
            ee_excl = 0.135 if is_holding else 0.045
            keep &= np.sum((merged - ee[None, :]) ** 2, axis=1) > (ee_excl * ee_excl)

        merged = merged[keep]
        if merged.shape[0] > 1:
            # Lightweight deduplication at 2 cm so cKDTree stays tiny (< 300 pts)
            coords = np.floor(merged / self._mem_voxel_size).astype(np.int64)
            mins = coords.min(axis=0)
            sh = coords - mins
            dm = sh.max(axis=0) + 1
            flat_k = (sh[:, 0] * dm[1] + sh[:, 1]) * dm[2] + sh[:, 2]
            _, uniq_idx = np.unique(flat_k, return_index=True)
            merged = merged[uniq_idx]

        self._active_obstacles = merged
        self._active_tree = cKDTree(merged) if merged.shape[0] > 0 else None
        # 5. Extract structured 3D tabletop ObstacleBoxes (width, depth, height, position + shadow fill)
        self._obstacle_boxes = extract_obstacle_boxes(
            merged,
            table_z_m=self.table_z_m,
            cam_pos_base=self._last_cam_pos_base,
            cluster_eps_m=float(self.cfg.obstacle_cluster_eps_m),
            side_margin_m=float(self.cfg.obstacle_side_margin_m),
            top_margin_m=float(self.cfg.obstacle_top_margin_m),
            shadow_pad_m=float(self.cfg.obstacle_shadow_pad_m),
            min_footprint_m=float(self.cfg.obstacle_min_footprint_m),
            exclude_cylinders=excl_cyls if excl_cyls else None,
        )
        return int(merged.shape[0])

    def get_static_memory_points(
        self,
        *,
        timestamp_s: Optional[float] = None,
        extrude_step_m: float = 0.0,
        z_floor_m: float = 0.04,
        exclude_cylinders: Optional[List[Tuple[np.ndarray, float, float]]] = None,
    ) -> np.ndarray:
        """Return remembered ray-carved static obstacles + solid ObstacleBox surface points for 100 Hz CBF-QP.

        When `extrude_step_m > 0` and `cfg.extrude_25d_columns` is True, emits:
          1. Raw remembered static points + vertical column fill down to `z_floor_m`.
          2. Complete top + 4 vertical side faces of every recognized static `ObstacleBox`
             (including back-face depth-shadow completion), giving 100 Hz CBF-QP accurate
             horizontal/vertical repulsion normals on ALL sides of every obstacle out of FOV.

        Respects `exclude_cylinders` `(center_xy, radius_m, max_z_m)` so target/container openings
        are never merged into an adjacent tall obstacle or roofed over by AABB corners!
        """
        if not self.enabled or not self._static_mem:
            return np.empty((0, 3), dtype=np.float64)

        if timestamp_s is not None:
            t_now = float(timestamp_s)
            horizon = max(0.0, float(self.cfg.static_memory_horizon_s))
            cutoff = t_now - horizon
            pts_list = [p for ts, p in self._static_mem.values() if cutoff <= ts <= t_now + 1.0]
        else:
            pts_list = [p for _, p in self._static_mem.values()]

        if not pts_list:
            return np.empty((0, 3), dtype=np.float64)
        base_pts = np.vstack(pts_list)

        norm_excl: List[Tuple[np.ndarray, float, float]] = []
        if exclude_cylinders:
            keep_base = np.ones(base_pts.shape[0], dtype=bool)
            for ex_xy_raw, ex_r_raw, ex_top_raw in exclude_cylinders:
                ex_xy = np.asarray(ex_xy_raw, dtype=np.float64).reshape(-1)[:2]
                ex_r = float(ex_r_raw)
                ex_top = float(ex_top_raw)
                norm_excl.append((ex_xy, ex_r, ex_top))
                d2_ex = np.sum((base_pts[:, :2] - ex_xy[None, :]) ** 2, axis=1)
                keep_base &= ~((d2_ex <= ex_r * ex_r) & (base_pts[:, 2] <= ex_top))
            base_pts = base_pts[keep_base]
            if base_pts.shape[0] == 0:
                return np.empty((0, 3), dtype=np.float64)

        step = float(extrude_step_m)
        if (not self.cfg.extrude_25d_columns) or step <= 1e-4:
            return base_pts

        # Group by 2.5 cm XY cells for vertical column fill
        xy_res = max(self._mem_voxel_size, 0.025)
        xy_keys = np.floor(base_pts[:, :2] / xy_res).astype(np.int64)
        col_top: Dict[Tuple[int, int], np.ndarray] = {}
        for pt, kxy in zip(base_pts, xy_keys):
            key = (int(kxy[0]), int(kxy[1]))
            prev = col_top.get(key)
            if prev is None or float(pt[2]) > float(prev[2]):
                col_top[key] = pt

        fill_pts: List[np.ndarray] = [base_pts]
        zf = float(z_floor_m)
        extra_rows: List[List[float]] = []
        for top_pt in col_top.values():
            z_cur = float(top_pt[2]) - step
            while z_cur >= zf - 1e-6:
                extra_rows.append([float(top_pt[0]), float(top_pt[1]), z_cur])
                z_cur -= step
        if extra_rows:
            fill_pts.append(np.asarray(extra_rows, dtype=np.float64))

        # Also include solid top + 4 side faces of recognized static ObstacleBoxes for CBF-QP.
        # Use side_margin=0, top_margin=0 here because CBF-QP ALREADY adds r_obs (1.5cm) +
        # static/dynamic margin beyond every point (avoids double-padding!).
        static_boxes = extract_obstacle_boxes(
            base_pts,
            table_z_m=self.table_z_m,
            cam_pos_base=self._last_cam_pos_base,
            cluster_eps_m=float(self.cfg.obstacle_cluster_eps_m),
            side_margin_m=0.0,
            top_margin_m=0.0,
            shadow_pad_m=min(0.020, float(self.cfg.obstacle_shadow_pad_m)),
            min_footprint_m=0.025,
            exclude_cylinders=(norm_excl if norm_excl else None),
        )
        box_surf = sample_obstacle_box_surface(static_boxes, step_m=max(0.035, step), z_floor_m=zf)
        if box_surf.shape[0] > 0 and norm_excl:
            # Never let an AABB corner project a phantom roof over a container or target opening!
            keep_surf = np.ones(box_surf.shape[0], dtype=bool)
            for ex_xy, ex_r, _ in norm_excl:
                d2_s = np.sum((box_surf[:, :2] - ex_xy[None, :]) ** 2, axis=1)
                # Keep surface point only if it is outside the excluded cylinder OR backed by real base_pts
                in_cyl = d2_s <= (ex_r * ex_r)
                if np.any(in_cyl):
                    base_d2 = np.sum((base_pts[:, :2] - ex_xy[None, :]) ** 2, axis=1)
                    if not np.any(base_d2 <= (ex_r * ex_r)):
                        keep_surf &= ~in_cyl
            box_surf = box_surf[keep_surf]
        if box_surf.shape[0] > 0:
            fill_pts.append(box_surf)

        out = np.vstack(fill_pts)
        # Deduplicate at 2.5 cm so CBF-QP cKDTree stays compact (<250 pts)
        if out.shape[0] > 1:
            c = np.floor(out / 0.025).astype(np.int64)
            sh = c - c.min(axis=0)
            dm = sh.max(axis=0) + 1
            fk = (sh[:, 0] * dm[1] + sh[:, 1]) * dm[2] + sh[:, 2]
            _, uidx = np.unique(fk, return_index=True)
            out = out[uidx]
        return out

    def get_grasp_obstacle_points(
        self,
        *,
        z_floor_m: float = 0.035,
        lateral_uncertainty_pad_m: float = 0.018,
        target_exclude: Optional[Tuple[np.ndarray, float, float]] = None,
    ) -> Optional[np.ndarray]:
        """Return complete 3D obstacle geometry (active points + shadow-completed ObstacleBoxes) for AnyGrasp.

        Gives overhead AnyGrasp wrist-orientation selection the true back/side thickness of every
        nearby obstacle (plus a realistic lateral single-view uncertainty pad clamped outside the
        target cylinder), so the 18.4 cm gripper rail is automatically rotated parallel to and
        tilted slightly away from adjacent obstacles BEFORE descent!
        """
        if not self.enabled:
            return None
        parts: List[np.ndarray] = []
        if self._active_obstacles.shape[0] > 0:
            parts.append(self._active_obstacles)
        if self._obstacle_boxes:
            pad_xy = max(0.0, float(lateral_uncertainty_pad_m))
            boxes_for_grasp: List[ObstacleBox] = []
            t_xy = (
                np.asarray(target_exclude[0], dtype=np.float64).reshape(-1)[:2]
                if target_exclude is not None
                else None
            )
            t_r = float(target_exclude[1]) if target_exclude is not None else 0.0
            for b in self._obstacle_boxes:
                if pad_xy > 1e-4 and b.is_compact:
                    x0, y0, z0 = float(b.min_xyz[0]), float(b.min_xyz[1]), float(b.min_xyz[2])
                    x1, y1, z1 = float(b.max_xyz[0]), float(b.max_xyz[1]), float(b.max_xyz[2])
                    nx0, ny0, nx1, ny1 = x0 - pad_xy, y0 - pad_xy, x1 + pad_xy, y1 + pad_xy
                    if t_xy is not None:
                        # Clamp added lateral pad so it never enters the target cylinder itself
                        if ny0 <= t_xy[1] + t_r and ny1 >= t_xy[1] - t_r:
                            if x1 <= t_xy[0] - t_r:
                                nx1 = min(nx1, max(x1, t_xy[0] - t_r - 0.004))
                            if x0 >= t_xy[0] + t_r:
                                nx0 = max(nx0, min(x0, t_xy[0] + t_r + 0.004))
                        if nx0 <= t_xy[0] + t_r and nx1 >= t_xy[0] - t_r:
                            if y1 <= t_xy[1] - t_r:
                                ny1 = min(ny1, max(y1, t_xy[1] - t_r - 0.004))
                            if y0 >= t_xy[1] + t_r:
                                ny0 = max(ny0, min(y0, t_xy[1] + t_r + 0.004))
                    mn = np.array([nx0, ny0, z0], dtype=np.float64)
                    mx = np.array([nx1, ny1, z1], dtype=np.float64)
                    boxes_for_grasp.append(
                        ObstacleBox(
                            obs_id=b.obs_id,
                            min_xyz=mn,
                            max_xyz=mx,
                            center_xyz=0.5 * (mn + mx),
                            size_xyz=np.maximum(0.01, mx - mn),
                            top_z_m=z1,
                            point_count=b.point_count,
                            is_compact=True,
                        )
                    )
                else:
                    boxes_for_grasp.append(b)
            surf = sample_obstacle_box_surface(
                boxes_for_grasp, step_m=0.030, z_floor_m=float(z_floor_m)
            )
            if surf.shape[0] > 0:
                parts.append(surf)
        if not parts:
            return None
        merged = np.vstack(parts)
        if merged.shape[0] > 1:
            c = np.floor(merged / 0.020).astype(np.int64)
            sh = c - c.min(axis=0)
            dm = sh.max(axis=0) + 1
            fk = (sh[:, 0] * dm[1] + sh[:, 1]) * dm[2] + sh[:, 2]
            _, uidx = np.unique(fk, return_index=True)
            merged = merged[uidx]
        return merged

    # ------------------------------------------------------------------
    # 2. Core 2.5D ObstacleBox + Anisotropic Voxel A* + Multi-Link Verification
    # ------------------------------------------------------------------

    def _clearance_radii(
        self,
        is_holding: bool,
        held_object_size_m: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """Return anisotropic `(r_xy, r_z)` accounting for B601-RS gripper rail/jaws & held object."""
        # Empty XY must cover the physical 18.4 cm gripper rail half-width (9.2 cm) + safety buffer
        base_xy = max(
            float(self.cfg.inflation_radius_m),
            float(self.cfg.gripper_rail_half_width_m) + 0.008,
            float(self.cfg.gripper_jaw_open_half_width_m) + 0.015,
        )
        r_xy = base_xy + (float(self.cfg.holding_extra_inflation_m) if is_holding else 0.0)
        r_z = float(
            self.cfg.holding_z_overtop_clearance_m
            if is_holding
            else self.cfg.z_overtop_clearance_m
        )
        # Dynamically scale holding clearance from tracked object dimensions [wx, wy, hz]
        h_sz = self._held_object_size_m if held_object_size_m is None else held_object_size_m
        if is_holding and h_sz is not None:
            sz = np.asarray(h_sz, dtype=np.float64).reshape(3)
            obj_w = float(np.clip(max(sz[0], sz[1]), 0.03, 0.16))
            obj_h = float(np.clip(sz[2], 0.03, 0.14))
            r_xy = max(r_xy, min(0.140, 0.5 * obj_w + 0.065))
            r_z = max(r_z, min(0.175, obj_h + 0.060))
        return max(0.03, r_xy), max(0.03, r_z)

    def _held_payload_geometry(
        self, held_object_size_m: Optional[np.ndarray] = None
    ) -> Tuple[float, float]:
        """Return `(hang_below_ee_m, payload_radius_m)` for held-object collision checking."""
        h_sz = self._held_object_size_m if held_object_size_m is None else held_object_size_m
        if h_sz is None:
            return 0.065, 0.042
        sz = np.asarray(h_sz, dtype=np.float64).reshape(3)
        obj_w = float(np.clip(max(sz[0], sz[1]), 0.04, 0.14))
        obj_h = float(np.clip(sz[2], 0.04, 0.14))
        hang_z = float(np.clip(0.65 * obj_h, 0.055, 0.085))
        pay_r = float(np.clip(0.50 * obj_w, 0.038, 0.055))
        return hang_z, pay_r

    def _prepare_25d_obs(self, obs_pts: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Return compact obstacle cloud for exact 2.5D/3D clearance queries."""
        if obs_pts is None or obs_pts.shape[0] == 0:
            return None
        if (not self.cfg.extrude_25d_columns) or obs_pts.shape[0] <= 600:
            return obs_pts
        xy_idx = np.floor(obs_pts[:, :2] / 0.010).astype(np.int64)
        mins = xy_idx.min(axis=0)
        sh = xy_idx - mins
        dm = sh.max(axis=0) + 1
        flat = sh[:, 0] * dm[1] + sh[:, 1]
        order = np.argsort(-obs_pts[:, 2])
        sorted_flat = flat[order]
        _, first_pos = np.unique(sorted_flat, return_index=True)
        return obs_pts[order[first_pos]]

    def _eval_25d_clearance(
        self,
        samples: np.ndarray,
        obs_pts: np.ndarray,
        r_xy: float,
        r_z: float,
        obs_boxes: Optional[List[ObstacleBox]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-sample anisotropic normalized clearance `rho` and 2.5D metric distance.

        Evaluates BOTH raw 2.5D obstacle columns AND recognized solid 3D `ObstacleBox`es
        (including full width/depth/height and depth-shadow back-face completion), returning
        the stricter minimum so paths never clip any face, edge, or shadow of a tabletop obstacle.
        """
        inv_xy = 1.0 / max(float(r_xy), 1e-4)
        inv_z = 1.0 / max(float(r_z), 1e-4)

        d_xy = np.hypot(
            samples[:, None, 0] - obs_pts[None, :, 0],
            samples[:, None, 1] - obs_pts[None, :, 1],
        )
        if self.cfg.extrude_25d_columns:
            dz = np.maximum(0.0, samples[:, None, 2] - obs_pts[None, :, 2])
        else:
            dz = np.abs(samples[:, None, 2] - obs_pts[None, :, 2])

        rho_min = np.min(np.hypot(d_xy * inv_xy, dz * inv_z), axis=1)
        dist_min = np.min(np.hypot(d_xy, dz), axis=1)

        if obs_boxes:
            compact = [b for b in obs_boxes if b.is_compact]
            if compact:
                b_min = np.vstack([b.min_xyz for b in compact])
                b_max = np.vstack([b.max_xyz for b in compact])
                dx_b = np.maximum(
                    0.0,
                    np.maximum(
                        b_min[None, :, 0] - samples[:, None, 0],
                        samples[:, None, 0] - b_max[None, :, 0],
                    ),
                )
                dy_b = np.maximum(
                    0.0,
                    np.maximum(
                        b_min[None, :, 1] - samples[:, None, 1],
                        samples[:, None, 1] - b_max[None, :, 1],
                    ),
                )
                d_xy_b = np.hypot(dx_b, dy_b)
                if self.cfg.extrude_25d_columns:
                    dz_b = np.maximum(0.0, samples[:, None, 2] - b_max[None, :, 2])
                else:
                    dz_b = np.maximum(
                        0.0,
                        np.maximum(
                            b_min[None, :, 2] - samples[:, None, 2],
                            samples[:, None, 2] - b_max[None, :, 2],
                        ),
                    )
                rho_b = np.min(np.hypot(d_xy_b * inv_xy, dz_b * inv_z), axis=1)
                dist_b = np.min(np.hypot(d_xy_b, dz_b), axis=1)
                rho_min = np.minimum(rho_min, rho_b)
                dist_min = np.minimum(dist_min, dist_b)

        return rho_min, dist_min

    def _world_to_idx(self, p: np.ndarray) -> Tuple[int, int, int]:
        idx = np.floor((p - self.ws_min) / self.res).astype(np.int64)
        ix = int(np.clip(idx[0], 0, self.nx - 1))
        iy = int(np.clip(idx[1], 0, self.ny - 1))
        iz = int(np.clip(idx[2], 0, self.nz - 1))
        return ix, iy, iz

    def _idx_to_flat(self, ix: int, iy: int, iz: int) -> int:
        return ix * self._stride_x + iy * self._stride_y + iz

    def _flat_to_idx(self, fid: int) -> Tuple[int, int, int]:
        ix = fid // self._stride_x
        rem = fid - ix * self._stride_x
        iy = rem // self._stride_y
        iz = rem - iy * self._stride_y
        return ix, iy, iz

    def _is_segment_clear(
        self,
        p_a: np.ndarray,
        p_b: np.ndarray,
        obs_pts: Optional[np.ndarray],
        r_xy: float,
        r_z: float,
        *,
        obs_boxes: Optional[List[ObstacleBox]] = None,
        goal_pos: Optional[np.ndarray] = None,
        goal_relax_radius_m: float = 0.065,
        hard_min_ratio: float = 0.58,
    ) -> Tuple[bool, float]:
        """Exact 2.5D ObstacleBox + point-cloud anisotropic clearance test along `p_a -> p_b`."""
        if obs_pts is None or obs_pts.shape[0] == 0:
            return True, float("inf")
        dist = float(np.linalg.norm(p_b - p_a))
        step = max(0.008, float(self.cfg.direct_check_step_m))
        n_samp = max(2, int(math.ceil(dist / step)) + 1)
        ts = np.linspace(0.0, 1.0, n_samp)
        samples = p_a[None, :] + ts[:, None] * (p_b - p_a)[None, :]
        rho, metric_d = self._eval_25d_clearance(samples, obs_pts, r_xy, r_z, obs_boxes=obs_boxes)
        min_d = float(np.min(metric_d))

        if goal_pos is not None:
            d_to_goal = np.linalg.norm(samples - goal_pos[None, :], axis=1)
            req = np.where(d_to_goal <= goal_relax_radius_m, hard_min_ratio, 1.0)
            return bool(np.all(rho >= req)), min_d
        return bool(np.all(rho >= 1.0)), min_d

    def _is_polyline_clear(
        self,
        waypoints: np.ndarray,
        obs_pts: Optional[np.ndarray],
        r_xy: float,
        r_z: float,
        *,
        obs_boxes: Optional[List[ObstacleBox]] = None,
        goal_pos: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float]:
        if obs_pts is None or obs_pts.shape[0] == 0 or waypoints.shape[0] < 2:
            return True, float("inf")
        min_d = float("inf")
        for i in range(waypoints.shape[0] - 1):
            ok, d = self._is_segment_clear(
                waypoints[i],
                waypoints[i + 1],
                obs_pts,
                r_xy,
                r_z,
                obs_boxes=obs_boxes,
                goal_pos=goal_pos,
            )
            min_d = min(min_d, d)
            if not ok:
                return False, min_d
        return True, min_d

    def _find_nearest_free_cell(
        self,
        idx: Tuple[int, int, int],
        blocked: np.ndarray,
        norm_dist: np.ndarray,
        max_radius: int = 6,
    ) -> Optional[Tuple[int, int, int]]:
        ix0, iy0, iz0 = idx
        if not blocked[ix0, iy0, iz0]:
            return idx
        best: Optional[Tuple[int, int, int]] = None
        best_score = float("inf")
        for r in range(1, max_radius + 1):
            x_lo, x_hi = max(0, ix0 - r), min(self.nx - 1, ix0 + r)
            y_lo, y_hi = max(0, iy0 - r), min(self.ny - 1, iy0 + r)
            z_lo, z_hi = max(0, iz0 - r), min(self.nz - 1, iz0 + r)
            sub_blk = blocked[x_lo : x_hi + 1, y_lo : y_hi + 1, z_lo : z_hi + 1]
            free_coords = np.argwhere(~sub_blk)
            if free_coords.size == 0:
                continue
            for fc in free_coords:
                ix = x_lo + int(fc[0])
                iy = y_lo + int(fc[1])
                iz = z_lo + int(fc[2])
                d_cell = math.sqrt((ix - ix0) ** 2 + (iy - iy0) ** 2 + (iz - iz0) ** 2)
                # Prefer close cells with extra normalized clearance
                score = d_cell - 0.35 * float(norm_dist[ix, iy, iz])
                if score < best_score:
                    best_score = score
                    best = (ix, iy, iz)
            if best is not None:
                return best
        return None

    def _build_distance_and_cost(
        self,
        obs_pts: np.ndarray,
        r_xy: float,
        r_z: float,
        goal_pos: np.ndarray,
        *,
        obs_boxes: Optional[List[ObstacleBox]] = None,
        extra_blocked_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build solid-ObstacleBox + 2.5D column anisotropic EDT, blocked mask, and soft cost."""
        occ = np.zeros((self.nx, self.ny, self.nz), dtype=bool)
        if obs_pts.shape[0] > 0:
            idx = np.floor((obs_pts - self.ws_min[None, :]) / self.res).astype(np.int64)
            in_xy = (
                (idx[:, 0] >= 0)
                & (idx[:, 0] < self.nx)
                & (idx[:, 1] >= 0)
                & (idx[:, 1] < self.ny)
            )
            if self.cfg.extrude_25d_columns:
                valid_25d = in_xy & (obs_pts[:, 2] >= (self.ws_min[2] - 0.025))
                if np.any(valid_25d):
                    ig = idx[valid_25d]
                    iz_clamped = np.clip(ig[:, 2], 0, self.nz - 1)
                    occ[ig[:, 0], ig[:, 1], iz_clamped] = True
                    occ = np.logical_or.accumulate(occ[:, :, ::-1], axis=2)[:, :, ::-1]
            else:
                in_grid = in_xy & (idx[:, 2] >= 0) & (idx[:, 2] < self.nz)
                if np.any(in_grid):
                    ig = idx[in_grid]
                    occ[ig[:, 0], ig[:, 1], ig[:, 2]] = True

        # Rasterize every recognized solid 3D ObstacleBox (width x depth x height + shadow fill)
        if obs_boxes:
            cx_g = self._cell_centers[:, :, :, 0]
            cy_g = self._cell_centers[:, :, :, 1]
            cz_g = self._cell_centers[:, :, :, 2]
            half_v = 0.5 * self.res
            for box in obs_boxes:
                if not box.is_compact:
                    continue
                in_b = (
                    (cx_g + half_v >= float(box.min_xyz[0]))
                    & (cx_g - half_v <= float(box.max_xyz[0]))
                    & (cy_g + half_v >= float(box.min_xyz[1]))
                    & (cy_g - half_v <= float(box.max_xyz[1]))
                    & (cz_g - half_v <= float(box.max_xyz[2]))
                )
                if not self.cfg.extrude_25d_columns:
                    in_b &= cz_g + half_v >= float(box.min_xyz[2])
                occ |= in_b

        # Anisotropic normalized EDT: norm_dist < 1.0 iff inside (eff_xy, eff_z) ellipsoid
        eff_xy = float(r_xy) + 0.25 * self.res
        eff_z = float(r_z) + 0.25 * self.res
        if np.any(occ):
            norm_dist = distance_transform_edt(
                ~occ,
                sampling=(self.res / eff_xy, self.res / eff_xy, self.res / eff_z),
            )
        else:
            norm_dist = np.full((self.nx, self.ny, self.nz), 10.0, dtype=np.float64)

        blocked = (~self._reach_valid) | (norm_dist < 1.0)

        # Allow final top-down approach near the goal down to 58% clearance ratio
        # (so a target sitting 8 cm beside a bottle remains reachable without clipping)
        d_goal = np.linalg.norm(self._cell_centers - goal_pos[None, None, None, :], axis=-1)
        near_goal = (d_goal <= 0.065) & self._reach_valid & (norm_dist >= 0.58)
        blocked[near_goal] = False

        if extra_blocked_mask is not None:
            blocked |= extra_blocked_mask

        soft_norm = max(0.01, float(self.cfg.soft_clearance_m)) / max(eff_xy, 1e-4)
        pen_w = max(0.0, float(self.cfg.soft_penalty_weight))
        margin_gap = np.clip((1.0 + soft_norm - norm_dist) / soft_norm, 0.0, 1.0)
        soft_cost = (pen_w * self.res) * (margin_gap * margin_gap)
        return norm_dist, blocked, soft_cost

    def _run_astar_3d(
        self,
        start_idx: Tuple[int, int, int],
        goal_idx: Tuple[int, int, int],
        blocked: np.ndarray,
        soft_cost: np.ndarray,
    ) -> Tuple[Optional[List[Tuple[int, int, int]]], int]:
        """Fast 26-connected 3D A* on flattened voxel indices."""
        start_f = self._idx_to_flat(*start_idx)
        goal_f = self._idx_to_flat(*goal_idx)
        if start_f == goal_f:
            return [start_idx], 0

        blocked_flat = blocked.ravel()
        soft_flat = soft_cost.ravel()
        gx, gy, gz = goal_idx
        res = self.res
        nx, ny, nz = self.nx, self.ny, self.nz
        max_exp = max(100, int(self.cfg.max_expansions))

        g_score = np.full(self.n_cells, np.inf, dtype=np.float64)
        parent = np.full(self.n_cells, -1, dtype=np.int32)
        closed = np.zeros(self.n_cells, dtype=bool)

        g_score[start_f] = 0.0
        sx, sy, sz = start_idx
        h0 = math.sqrt((sx - gx) ** 2 + (sy - gy) ** 2 + (sz - gz) ** 2) * res
        open_heap: List[Tuple[float, int]] = [(h0, start_f)]
        expansions = 0

        neighbors = self._neighbors
        stride_x = self._stride_x
        stride_y = self._stride_y

        while open_heap and expansions < max_exp:
            _, cur = heapq.heappop(open_heap)
            if closed[cur]:
                continue
            if cur == goal_f:
                path_idx: List[Tuple[int, int, int]] = []
                node = cur
                while node != -1:
                    path_idx.append(self._flat_to_idx(node))
                    node = int(parent[node])
                path_idx.reverse()
                return path_idx, expansions

            closed[cur] = True
            expansions += 1

            cx = cur // stride_x
            rem = cur - cx * stride_x
            cy = rem // stride_y
            cz = rem - cy * stride_y
            g_cur = float(g_score[cur])

            for dx, dy, dz, fdelta, step_cost in neighbors:
                nx_i = cx + dx
                if nx_i < 0 or nx_i >= nx:
                    continue
                ny_i = cy + dy
                if ny_i < 0 or ny_i >= ny:
                    continue
                nz_i = cz + dz
                if nz_i < 0 or nz_i >= nz:
                    continue

                nb = cur + fdelta
                if closed[nb] or blocked_flat[nb]:
                    continue

                ng = g_cur + step_cost + float(soft_flat[nb])
                if ng < g_score[nb]:
                    g_score[nb] = ng
                    parent[nb] = cur
                    h = math.sqrt((nx_i - gx) ** 2 + (ny_i - gy) ** 2 + (nz_i - gz) ** 2) * res
                    heapq.heappush(open_heap, (ng + h, nb))

        return None, expansions

    def _shortcut_and_smooth(
        self,
        raw_pts: np.ndarray,
        obs_pts: Optional[np.ndarray],
        r_xy: float,
        r_z: float,
        goal_pos: np.ndarray,
        *,
        obs_boxes: Optional[List[ObstacleBox]] = None,
    ) -> np.ndarray:
        """Greedy exact 2.5D ObstacleBox string-pulling + collision-checked corner smoothing."""
        if raw_pts.shape[0] <= 2 or obs_pts is None or obs_pts.shape[0] == 0:
            return raw_pts

        # 1. Greedy string-pulling shortcut (furthest visible waypoint first)
        short: List[np.ndarray] = [raw_pts[0]]
        i = 0
        n = raw_pts.shape[0]
        while i < n - 1:
            next_idx = i + 1
            for j in range(n - 1, i + 1, -1):
                ok, _ = self._is_segment_clear(
                    raw_pts[i], raw_pts[j], obs_pts, r_xy, r_z, obs_boxes=obs_boxes, goal_pos=goal_pos
                )
                if ok:
                    next_idx = j
                    break
            short.append(raw_pts[next_idx])
            i = next_idx

        pts = np.vstack(short)
        if pts.shape[0] <= 2:
            return pts

        # 2. Single pass of collision-checked Chaikin corner rounding (keeps endpoints fixed)
        smoothed: List[np.ndarray] = [pts[0]]
        for k in range(1, pts.shape[0] - 1):
            p_prev = smoothed[-1]
            p_cur = pts[k]
            p_next = pts[k + 1]
            q1 = 0.25 * p_prev + 0.75 * p_cur
            q2 = 0.75 * p_cur + 0.25 * p_next
            ok1, _ = self._is_segment_clear(
                p_prev, q1, obs_pts, r_xy, r_z, obs_boxes=obs_boxes, goal_pos=goal_pos
            )
            ok2, _ = self._is_segment_clear(
                q1, q2, obs_pts, r_xy, r_z, obs_boxes=obs_boxes, goal_pos=goal_pos
            )
            ok3, _ = self._is_segment_clear(
                q2, p_next, obs_pts, r_xy, r_z, obs_boxes=obs_boxes, goal_pos=goal_pos
            )
            if ok1 and ok2 and ok3:
                smoothed.append(q1)
                smoothed.append(q2)
            else:
                smoothed.append(p_cur)
        smoothed.append(pts[-1])
        return np.vstack(smoothed)

    def _sphere_obstacle_clearance(
        self,
        p_cp: np.ndarray,
        radius_m: float,
        obs_pts: np.ndarray,
        compact_boxes: List[ObstacleBox],
    ) -> float:
        """Exact 2.5D surface clearance of a robot/gripper/payload sphere against obstacles & boxes."""
        extrude = bool(self.cfg.extrude_25d_columns)
        d_xy = np.hypot(p_cp[0] - obs_pts[:, 0], p_cp[1] - obs_pts[:, 1])
        dz = np.maximum(0.0, p_cp[2] - obs_pts[:, 2]) if extrude else np.abs(p_cp[2] - obs_pts[:, 2])
        d_pts = float(np.min(np.hypot(d_xy, dz)))
        clr = d_pts - (float(radius_m) + self.obs_point_radius_m)

        for box in compact_boxes:
            dx_b = max(0.0, float(box.min_xyz[0]) - float(p_cp[0]), float(p_cp[0]) - float(box.max_xyz[0]))
            dy_b = max(0.0, float(box.min_xyz[1]) - float(p_cp[1]), float(p_cp[1]) - float(box.max_xyz[1]))
            if extrude:
                dz_b = max(0.0, float(p_cp[2]) - float(box.max_xyz[2]))
            else:
                dz_b = max(0.0, float(box.min_xyz[2]) - float(p_cp[2]), float(p_cp[2]) - float(box.max_xyz[2]))
            d_box = math.sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b)
            # Box already includes top/side geometric margins, so subtract only sphere radius
            clr = min(clr, d_box - float(radius_m))
        return clr

    def _check_path_multilink(
        self,
        waypoints: np.ndarray,
        q_curr: Optional[np.ndarray],
        R_start: Optional[np.ndarray],
        R_goal: Optional[np.ndarray],
        obs_pts: Optional[np.ndarray],
        *,
        obs_boxes: Optional[List[ObstacleBox]] = None,
        is_holding: bool = False,
        held_object_size_m: Optional[np.ndarray] = None,
        pin_data: Optional[Any] = None,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        """Check full arm + 18.4cm gripper rail + open jaws + Gemini 2 camera + held payload clearance.

        Returns:
            `(all_clear, min_link_clearance_m, worst_offending_waypoint_xyz)`
        """
        p_data = self._pin_data if pin_data is None else pin_data
        if (
            not self.cfg.enable_multilink_check
            or self.kin is None
            or p_data is None
            or q_curr is None
            or obs_pts is None
            or obs_pts.shape[0] == 0
            or waypoints.shape[0] < 2
        ):
            return True, float("inf"), None

        # Sample interior points roughly every 9 cm (capped at 4 IK solves -> ~1 ms total)
        total_len = _polyline_length(waypoints)
        if total_len < 0.05:
            return True, float("inf"), None

        n_samples = int(np.clip(math.ceil(total_len / 0.095), 2, 4))
        sample_arcs = np.linspace(0.20 * total_len, 0.85 * total_len, n_samples)

        segs = np.diff(waypoints, axis=0)
        seg_lens = np.linalg.norm(segs, axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))

        R0 = np.eye(3) if R_start is None else np.asarray(R_start, dtype=np.float64)
        R1 = R0 if R_goal is None else np.asarray(R_goal, dtype=np.float64)
        q_seed = np.asarray(q_curr, dtype=np.float64).reshape(self.kin.arm_dof).copy()
        q_full = np.zeros(self.kin.model.nq, dtype=np.float64)

        min_clr = float("inf")
        worst_wp: Optional[np.ndarray] = None
        min_req = float(self.cfg.multilink_min_clearance_m)
        compact_boxes = [b for b in (obs_boxes or []) if b.is_compact]
        hang_z, pay_r = self._held_payload_geometry(held_object_size_m)

        for arc in sample_arcs:
            si = int(np.clip(np.searchsorted(cum, arc, side="right") - 1, 0, segs.shape[0] - 1))
            L = float(seg_lens[si])
            alpha = (float(arc) - float(cum[si])) / max(L, 1e-9)
            p_wp = waypoints[si] + float(np.clip(alpha, 0.0, 1.0)) * segs[si]
            s_frac = float(np.clip(arc / max(total_len, 1e-6), 0.0, 1.0))
            R_wp = _slerp_rot(R0, R1, min(1.0, s_frac / 0.80))
            T_wp = se3_from_rp(R_wp, p_wp)

            ok_ik, _, q_sol = solve_pinocchio_ik(
                self.kin,
                T_wp,
                q_seed,
                pin_data=p_data,
                max_iter=15,
                pos_tol_m=0.012,
                rot_tol_rad=0.18,
                damping=2e-3,
            )
            if not ok_ik or q_sol is None:
                # Unreachable waypoint -> treat as invalid so A* routes inside comfortable reach
                return False, -0.01, p_wp.copy()
            q_seed = q_sol

            q_full[: self.kin.arm_dof] = q_sol
            pin.forwardKinematics(self.kin.model, p_data, q_full)
            pin.updateFramePlacements(self.kin.model, p_data)

            wp_min_clr = float("inf")
            for spec, fid in zip(self.kin.control_points, self.kin._cp_fids):
                oMf = p_data.oMf[fid]
                p_cp = np.asarray(oMf.act(spec.offset_local), dtype=np.float64)
                surf_clr = self._sphere_obstacle_clearance(
                    p_cp, float(spec.radius_m), obs_pts, compact_boxes
                )
                wp_min_clr = min(wp_min_clr, surf_clr)

            # When holding an object, ALSO verify the dangling + tool-axis payload volume!
            if is_holding:
                ee_oMf = p_data.oMf[self.kin.ee_fid]
                p_ee_sol = np.asarray(ee_oMf.translation, dtype=np.float64)
                tx_sol = np.asarray(ee_oMf.rotation[:, 0], dtype=np.float64)
                p_hang = p_ee_sol + np.array([0.0, 0.0, -hang_z], dtype=np.float64)
                p_front = p_ee_sol + tx_sol * 0.040
                wp_min_clr = min(
                    wp_min_clr,
                    self._sphere_obstacle_clearance(p_hang, pay_r, obs_pts, compact_boxes),
                    self._sphere_obstacle_clearance(p_front, pay_r, obs_pts, compact_boxes),
                )

            if wp_min_clr < min_clr:
                min_clr = wp_min_clr
                if wp_min_clr < min_req:
                    worst_wp = p_wp.copy()

        return bool(min_clr >= min_req), min_clr, worst_wp

    def plan_path(
        self,
        p_start: np.ndarray,
        p_goal: np.ndarray,
        *,
        q_curr: Optional[np.ndarray] = None,
        R_start: Optional[np.ndarray] = None,
        R_goal: Optional[np.ndarray] = None,
        is_holding: bool = False,
        held_object_size_m: Optional[np.ndarray] = None,
        obstacle_points: Optional[np.ndarray] = None,
        obstacle_boxes: Optional[List[ObstacleBox]] = None,
        force_astar: bool = False,
        pin_data: Optional[Any] = None,
    ) -> PathPlanResult:
        """Compute a smooth, ObstacleBox & full-gripper verified 3D path from `p_start` to `p_goal`."""
        t0 = time.perf_counter()
        p0 = np.asarray(p_start, dtype=np.float64).reshape(3)
        p1 = np.asarray(p_goal, dtype=np.float64).reshape(3)
        direct_pts = np.vstack((p0, p1))

        if obstacle_points is not None:
            obs_pts = np.asarray(obstacle_points, dtype=np.float64).reshape(-1, 3)
            boxes_use = (
                obstacle_boxes
                if obstacle_boxes is not None
                else extract_obstacle_boxes(
                    obs_pts,
                    table_z_m=self.table_z_m,
                    cam_pos_base=self._last_cam_pos_base,
                    cluster_eps_m=float(self.cfg.obstacle_cluster_eps_m),
                    side_margin_m=float(self.cfg.obstacle_side_margin_m),
                    top_margin_m=float(self.cfg.obstacle_top_margin_m),
                    shadow_pad_m=float(self.cfg.obstacle_shadow_pad_m),
                    min_footprint_m=float(self.cfg.obstacle_min_footprint_m),
                )
            )
        else:
            obs_pts = self._active_obstacles
            boxes_use = self._obstacle_boxes if obstacle_boxes is None else obstacle_boxes
        obs_eval = self._prepare_25d_obs(obs_pts)

        dist_direct = float(np.linalg.norm(p1 - p0))
        if (
            (not self.enabled)
            or obs_eval is None
            or (dist_direct < float(self.cfg.min_direct_dist_m) and not force_astar)
        ):
            return PathPlanResult(
                waypoints=direct_pts,
                is_detour=False,
                success=True,
                plan_time_ms=(time.perf_counter() - t0) * 1e3,
                expansions=0,
                min_ee_clearance_m=float("inf"),
                min_multilink_clearance_m=float("inf"),
                reason="direct_clear",
            )

        r_xy, r_z = self._clearance_radii(is_holding, held_object_size_m=held_object_size_m)

        # Fast path: straight line is collision-free for EE, 18.4cm rail, jaws, camera, & held payload!
        if not force_astar:
            seg_ok, seg_min_d = self._is_segment_clear(
                p0, p1, obs_eval, r_xy, r_z, obs_boxes=boxes_use, goal_pos=p1
            )
            if seg_ok:
                ml_ok, ml_clr, _ = self._check_path_multilink(
                    direct_pts,
                    q_curr,
                    R_start,
                    R_goal,
                    obs_eval,
                    obs_boxes=boxes_use,
                    is_holding=is_holding,
                    held_object_size_m=held_object_size_m,
                    pin_data=pin_data,
                )
                if ml_ok:
                    return PathPlanResult(
                        waypoints=direct_pts,
                        is_detour=False,
                        success=True,
                        plan_time_ms=(time.perf_counter() - t0) * 1e3,
                        expansions=0,
                        min_ee_clearance_m=seg_min_d,
                        min_multilink_clearance_m=ml_clr,
                        reason="direct_clear",
                    )

        # Blocked! Build solid-ObstacleBox anisotropic EDT + run A* (with multi-link repair)
        extra_blocked = np.zeros((self.nx, self.ny, self.nz), dtype=bool)
        max_attempts = 1 + max(0, int(self.cfg.multilink_repair_iters))
        best_result: Optional[PathPlanResult] = None
        total_expansions = 0

        for attempt in range(max_attempts):
            norm_dist, blocked, soft_cost = self._build_distance_and_cost(
                obs_pts,
                r_xy,
                r_z,
                p1,
                obs_boxes=boxes_use,
                extra_blocked_mask=(extra_blocked if attempt > 0 else None),
            )
            s_idx = self._find_nearest_free_cell(self._world_to_idx(p0), blocked, norm_dist)
            g_idx = self._find_nearest_free_cell(self._world_to_idx(p1), blocked, norm_dist)
            if s_idx is None or g_idx is None:
                break

            path_cells, exp_cnt = self._run_astar_3d(s_idx, g_idx, blocked, soft_cost)
            total_expansions += exp_cnt
            if path_cells is None:
                break

            world_pts = [p0]
            for ix, iy, iz in path_cells:
                world_pts.append(self._cell_centers[ix, iy, iz].copy())
            world_pts.append(p1)
            raw_poly = np.vstack(world_pts)

            smooth_poly = self._shortcut_and_smooth(
                raw_poly, obs_eval, r_xy, r_z, p1, obs_boxes=boxes_use
            )
            poly_len = _polyline_length(smooth_poly)
            # Reject wildly convoluted detours (e.g. folding backward around phantom noise)
            max_sane_len = max(0.50, 2.8 * dist_direct + 0.18)
            if poly_len > max_sane_len or smooth_poly.shape[0] > 12:
                continue

            _, ee_min_d = self._is_polyline_clear(
                smooth_poly, obs_eval, r_xy, r_z, obs_boxes=boxes_use, goal_pos=p1
            )
            ml_ok, ml_clr, offending_wp = self._check_path_multilink(
                smooth_poly,
                q_curr,
                R_start,
                R_goal,
                obs_eval,
                obs_boxes=boxes_use,
                is_holding=is_holding,
                held_object_size_m=held_object_size_m,
                pin_data=pin_data,
            )

            cand = PathPlanResult(
                waypoints=smooth_poly,
                is_detour=True,
                success=True,
                plan_time_ms=(time.perf_counter() - t0) * 1e3,
                expansions=total_expansions,
                min_ee_clearance_m=ee_min_d,
                min_multilink_clearance_m=ml_clr,
                multilink_repaired=(attempt > 0 and ml_ok),
                reason=("detour_multilink_repaired" if (attempt > 0 and ml_ok) else "detour_astar"),
            )
            if best_result is None or cand.min_multilink_clearance_m > best_result.min_multilink_clearance_m:
                best_result = cand

            if ml_ok or offending_wp is None:
                return cand

            # Forearm/rail/jaw/camera/payload clipped obstacle -> block local column around
            # `offending_wp` up to +6.5 cm above it so next A* pass climbs higher or swings wider
            d_xy = np.linalg.norm(
                self._cell_centers[:, :, :, :2] - offending_wp[None, None, None, :2], axis=-1
            )
            z_blk = self._cell_centers[:, :, :, 2] <= (float(offending_wp[2]) + 0.065)
            extra_blocked |= (d_xy <= 0.090) & z_blk

        if best_result is not None:
            best_result.plan_time_ms = (time.perf_counter() - t0) * 1e3
            best_result.expansions = total_expansions
            return best_result

        # Fallback: no valid voxel detour found -> return direct pose so 100 Hz CBF-QP holds safely
        return PathPlanResult(
            waypoints=direct_pts,
            is_detour=False,
            success=False,
            plan_time_ms=(time.perf_counter() - t0) * 1e3,
            expansions=total_expansions,
            min_ee_clearance_m=0.0,
            min_multilink_clearance_m=0.0,
            reason="no_detour_found_cbf_fallback",
        )

    # ------------------------------------------------------------------
    # 3. 100 Hz Pure-Pursuit Transit Guidance
    # ------------------------------------------------------------------

    def _is_remaining_path_ahead_clear(
        self,
        waypoints: np.ndarray,
        p_ee: np.ndarray,
        obs_pts: Optional[np.ndarray],
        r_xy: float,
        r_z: float,
        goal_pos: np.ndarray,
        *,
        obs_boxes: Optional[List[ObstacleBox]] = None,
        min_ahead_dist_m: float = 0.080,
        min_rho_ratio: float = 0.85,
    ) -> bool:
        """Check only samples strictly ahead of `p_ee` (beyond `min_ahead_dist_m`).

        Local close-range proximity near the gripper is handled smoothly by 100 Hz CBF-QP
        without destroying the global detour path or causing replan storms.
        """
        if obs_pts is None or obs_pts.shape[0] == 0 or waypoints.shape[0] < 2:
            return True
        step = max(0.015, float(self.cfg.direct_check_step_m))
        samples_list: List[np.ndarray] = []
        for i in range(waypoints.shape[0] - 1):
            a, b = waypoints[i], waypoints[i + 1]
            d = float(np.linalg.norm(b - a))
            n_s = max(2, int(math.ceil(d / step)) + 1)
            ts = np.linspace(0.0, 1.0, n_s)
            samples_list.append(a[None, :] + ts[:, None] * (b - a)[None, :])
        samples = np.vstack(samples_list)
        # Ignore samples within `min_ahead_dist_m` of current EE or final 6.5 cm of goal
        d_ee = np.linalg.norm(samples - p_ee[None, :], axis=1)
        d_goal = np.linalg.norm(samples - goal_pos[None, :], axis=1)
        check_mask = (d_ee >= float(min_ahead_dist_m)) & (d_goal >= 0.065)
        if not np.any(check_mask):
            return True
        rho, _ = self._eval_25d_clearance(
            samples[check_mask], obs_pts, r_xy, r_z, obs_boxes=obs_boxes
        )
        return bool(np.all(rho >= float(min_rho_ratio)))

    def _commit_plan_result(
        self,
        new_plan: PathPlanResult,
        st: str,
        p_ee: np.ndarray,
        R_ee: np.ndarray,
        p_goal: np.ndarray,
        obs_eval: Optional[np.ndarray],
        r_xy: float,
        r_z: float,
        deadlocked: bool,
        t_now: float,
        *,
        R_start_plan: Optional[np.ndarray] = None,
    ) -> None:
        """Apply hysteresis & commit a synchronous or async background plan onto active state."""
        old_plan = self._active_plan if self._active_phase == st else None
        old_still_valid = False
        old_rem_len = float("inf")
        if (
            old_plan is not None
            and old_plan.is_detour
            and old_plan.success
            and not deadlocked
        ):
            updated_old = old_plan.waypoints.copy()
            updated_old[-1] = p_goal
            if self._is_remaining_path_ahead_clear(
                updated_old, p_ee, obs_eval, r_xy, r_z, p_goal, obs_boxes=self._obstacle_boxes
            ):
                old_still_valid = True
                _, _, old_rem_len, _ = _project_and_lookahead(
                    updated_old, p_ee, self.cfg.lookahead_dist_m, min_arc_m=self._active_arc_m
                )

        self._last_plan_t = float(t_now)
        self.total_replans += 1
        if deadlocked:
            self._deadlock_start_t = -1e9

        # Strong hysteresis: keep existing clear detour unless direct line opened up
        # or new detour is > 20% shorter -> zero left/right oscillation!
        keep_old = (
            old_still_valid
            and old_plan is not None
            and new_plan.is_detour
            and _polyline_length(new_plan.waypoints) >= 0.80 * old_rem_len
        )
        if keep_old and old_plan is not None:
            old_plan.waypoints[-1] = p_goal
            self._active_plan = old_plan
        else:
            self._active_plan = new_plan
            self._active_R_start = (
                R_start_plan.copy() if R_start_plan is not None else R_ee.copy()
            )
            self._active_arc_m = 0.0
            if new_plan.is_detour and new_plan.success:
                self.total_detours += 1

        self._active_phase = st
        self._active_goal_pos = p_goal.copy()

    def guide_command(
        self,
        state: Any,
        T_ee: np.ndarray,
        q_curr: np.ndarray,
        T_goal: np.ndarray,
        v_ff: np.ndarray,
        omega_ff: np.ndarray,
        t_now: float,
        *,
        hold_at_pregrasp: bool = False,
        dq_prev: Optional[np.ndarray] = None,
    ) -> GuidedCommand:
        """Emit a collision-free subgoal pose for transit phases (`TRACK_APPROACH`, `PLACE_APPROACH`, return)."""
        st = _state_name(state)
        v_in = np.asarray(v_ff, dtype=np.float64).reshape(3)
        w_in = np.asarray(omega_ff, dtype=np.float64).reshape(3)

        if not self.enabled:
            self._last_status_text = "PP:OFF"
            return GuidedCommand(
                T_des=T_goal.copy(),
                v_ff=v_in,
                omega_ff=w_in,
                is_detour=False,
                status_text=self._last_status_text,
            )

        p_ee = np.asarray(T_ee[:3, 3], dtype=np.float64).reshape(3)
        R_ee = np.asarray(T_ee[:3, :3], dtype=np.float64).reshape(3, 3)
        p_goal = np.asarray(T_goal[:3, 3], dtype=np.float64).reshape(3)
        R_goal = np.asarray(T_goal[:3, :3], dtype=np.float64).reshape(3, 3)
        dist_to_goal = float(np.linalg.norm(p_goal - p_ee))

        # Detour during transit states (pick approach, post-grasp transfer, and long returns to ready_q);
        # never distort final precision insertion, grasp close, or box release!
        transit_active = (
            (st == "TRACK_APPROACH" and not hold_at_pregrasp)
            or (st == "PLACE_APPROACH")
            or (st in ("DONE", "SEARCH") and dist_to_goal > max(0.08, float(self.cfg.min_direct_dist_m)))
        )
        if not transit_active:
            if self._active_plan is not None or self._active_phase:
                self._invalidate_async()
            self._active_plan = None
            self._active_phase = ""
            self._active_goal_pos = None
            self._active_R_start = None
            self._active_arc_m = 0.0
            self._deadlock_start_t = -1e9
            self._last_status_text = "PP:idle"
            return GuidedCommand(
                T_des=T_goal.copy(),
                v_ff=v_in,
                omega_ff=w_in,
                is_detour=False,
                status_text=self._last_status_text,
            )

        is_holding = st == "PLACE_APPROACH"
        r_xy, r_z = self._clearance_radii(is_holding)
        obs_eval = self._prepare_25d_obs(self._active_obstacles)

        # Phase switch within transit (e.g. TRACK_APPROACH -> PLACE_APPROACH or DONE): drop stale async jobs
        if self._active_phase and self._active_phase != st:
            self._invalidate_async()
            self._active_plan = None
            self._active_phase = ""
            self._active_goal_pos = None
            self._active_R_start = None
            self._active_arc_m = 0.0

        # Harvest completed background plan before evaluating replan triggers (< 5 us lock)
        if self._async_running:
            ready_resp: Optional[Dict[str, Any]] = None
            with self._async_lock:
                if (
                    self._completed_resp is not None
                    and int(self._completed_resp["generation"]) == self._plan_generation
                    and str(self._completed_resp["phase"]) == st
                ):
                    ready_resp = self._completed_resp
                    self._completed_resp = None
            if ready_resp is not None:
                self._commit_plan_result(
                    ready_resp["plan"],
                    st,
                    p_ee,
                    R_ee,
                    p_goal,
                    obs_eval,
                    r_xy,
                    r_z,
                    bool(ready_resp["deadlocked"]),
                    float(t_now),
                    R_start_plan=ready_resp["R_start"],
                )

        # Detect CBF-QP local-minimum stall (low joint velocity despite large position error)
        deadlocked = False
        if dq_prev is not None:
            dq_max = float(np.max(np.abs(np.asarray(dq_prev, dtype=np.float64))))
            if (
                dq_max < float(self.cfg.deadlock_speed_thresh_rad_s)
                and dist_to_goal > float(self.cfg.deadlock_pos_err_m)
            ):
                if self._deadlock_start_t < 0.0:
                    self._deadlock_start_t = float(t_now)
                elif (float(t_now) - self._deadlock_start_t) >= float(self.cfg.deadlock_trigger_s):
                    deadlocked = True
            else:
                self._deadlock_start_t = -1e9

        # Hard rate cap (<= ~3-4 Hz) so path planning NEVER stutters the 100 Hz CBF-QP loop!
        dt_since_plan = float(t_now) - self._last_plan_t
        min_replan_dt = max(0.25, float(self.cfg.replan_interval_s))
        first_in_phase = (self._active_plan is None) or (self._active_phase != st)
        need_replan = False
        if first_in_phase:
            need_replan = True
        elif dt_since_plan >= min_replan_dt:
            goal_shifted = (
                self._active_goal_pos is not None
                and float(np.linalg.norm(p_goal - self._active_goal_pos))
                >= float(self.cfg.goal_shift_replan_m)
            )
            ahead_blocked = (
                obs_eval is not None
                and self._active_plan is not None
                and not self._is_remaining_path_ahead_clear(
                    self._active_plan.waypoints,
                    p_ee,
                    obs_eval,
                    r_xy,
                    r_z,
                    p_goal,
                    obs_boxes=self._obstacle_boxes,
                )
            )
            # Replan on goal shift, deadlock, ahead blockage, or when currently on a direct path
            # that might now have an obstacle in front (or every 1.0 s to check if direct reopened)
            if (
                goal_shifted
                or deadlocked
                or ahead_blocked
                or (self._active_plan is not None and not self._active_plan.is_detour)
                or dt_since_plan >= 1.0
            ):
                need_replan = True

        if self._async_running:
            if need_replan:
                # Zero-cost fast path when workspace is empty or already near goal
                if obs_eval is None or (dist_to_goal < float(self.cfg.min_direct_dist_m) and not deadlocked):
                    direct_res = PathPlanResult(
                        waypoints=np.vstack((p_ee, p_goal)),
                        is_detour=False,
                        success=True,
                        plan_time_ms=0.0,
                        expansions=0,
                        min_ee_clearance_m=float("inf"),
                        min_multilink_clearance_m=float("inf"),
                        reason="direct_clear",
                    )
                    self._commit_plan_result(
                        direct_res, st, p_ee, R_ee, p_goal, obs_eval, r_xy, r_z, deadlocked, float(t_now)
                    )
                else:
                    with self._async_cond:
                        in_flight = self._worker_busy or (self._pending_req is not None)
                        if not (first_in_phase and in_flight):
                            self._pending_req = {
                                "generation": int(self._plan_generation),
                                "phase": st,
                                "p_start": p_ee.copy(),
                                "p_goal": p_goal.copy(),
                                "q_curr": np.asarray(q_curr, dtype=np.float64).copy(),
                                "R_start": R_ee.copy(),
                                "R_goal": R_goal.copy(),
                                "is_holding": bool(is_holding),
                                "held_obj_size": (
                                    None
                                    if self._held_object_size_m is None
                                    else self._held_object_size_m.copy()
                                ),
                                "obs_pts": self._active_obstacles.copy(),
                                "obs_boxes": list(self._obstacle_boxes),
                                "force_astar": bool(deadlocked),
                                "t_req": float(t_now),
                            }
                            self._last_plan_t = float(t_now)
                            self._async_cond.notify()

            # While the very first detour for a blocked phase is computing in the background
            # (~5-15 ms), hold T_ee steadily so the arm never lunges toward the obstacle!
            if self._active_plan is None:
                seg_ok = True
                if obs_eval is not None:
                    seg_ok, _ = self._is_segment_clear(
                        p_ee, p_goal, obs_eval, r_xy, r_z, obs_boxes=self._obstacle_boxes, goal_pos=p_goal
                    )
                if not seg_ok:
                    self._last_status_text = "PP:planning"
                    return GuidedCommand(
                        T_des=T_ee.copy(),
                        v_ff=np.zeros(3, dtype=np.float64),
                        omega_ff=np.zeros(3, dtype=np.float64),
                        is_detour=False,
                        subgoal_pos=p_ee.copy(),
                        plan_time_ms=0.0,
                        status_text=self._last_status_text,
                    )
        elif need_replan:
            new_plan = self.plan_path(
                p_ee,
                p_goal,
                q_curr=q_curr,
                R_start=R_ee,
                R_goal=R_goal,
                is_holding=is_holding,
                force_astar=deadlocked,
            )
            self._commit_plan_result(
                new_plan, st, p_ee, R_ee, p_goal, obs_eval, r_xy, r_z, deadlocked, float(t_now)
            )

        plan = self._active_plan
        if plan is None or (not plan.is_detour) or (not plan.success):
            self._last_status_text = (
                "PP:blocked_cbf" if (plan is not None and not plan.success) else "PP:direct"
            )
            return GuidedCommand(
                T_des=T_goal.copy(),
                v_ff=v_in,
                omega_ff=w_in,
                is_detour=False,
                waypoints=(plan.waypoints if plan is not None else None),
                subgoal_pos=p_goal.copy(),
                plan_time_ms=(plan.plan_time_ms if plan is not None else 0.0),
                status_text=self._last_status_text,
            )

        # Follow the collision-free detour polyline with monotonic pure-pursuit lookahead
        p_sub, progress_s, rem_len, best_arc = _project_and_lookahead(
            plan.waypoints,
            p_ee,
            float(self.cfg.lookahead_dist_m),
            min_arc_m=self._active_arc_m,
        )
        self._active_arc_m = best_arc
        R_base = self._active_R_start if self._active_R_start is not None else R_ee
        # Pre-rotate J6 wrist earlier during detour (/ 0.62) so the gripper arrives at pregrasp
        # ALREADY aligned in orientation instead of stalling 1.5 s at pregrasp finishing wrist spin!
        R_sub = _slerp_rot(R_base, R_goal, min(1.0, progress_s / 0.62))
        T_sub = se3_from_rp(R_sub, p_sub)

        ff_blend = float(np.clip(1.0 - rem_len / max(0.05, float(self.cfg.lookahead_dist_m)), 0.0, 1.0))
        n_wp = int(plan.waypoints.shape[0])
        self._last_status_text = f"PP:detour({n_wp}wp,{plan.plan_time_ms:.1f}ms)"
        return GuidedCommand(
            T_des=T_sub,
            v_ff=ff_blend * v_in,
            omega_ff=ff_blend * w_in,
            is_detour=True,
            waypoints=plan.waypoints.copy(),
            subgoal_pos=p_sub.copy(),
            plan_time_ms=float(plan.plan_time_ms),
            status_text=self._last_status_text,
        )

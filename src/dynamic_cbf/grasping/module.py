"""Plug-and-play Dynamic 6D Grasping Module (AnyGrasp + Depth Fusion + Force Close Guard).

Encapsulates:
  1. Asynchronous AnyGrasp 6D collision-checked grasp synthesis (`AnyGraspWorker`)
     with automatic tracker-aware attachment mode (`xy_only` / `xy_yaw` / `se3`).
  2. Verified hand-free 3-frame median depth fusion (`fuse_depth_frames`) so a
     transient hand wave never contaminates grasp geometry.
  3. Overhead pre-plan hold logic (`should_hold_for_plan`) so the arm stays at
     `ready_q` until an overhead 6D grasp is verified.
  4. Early `GRASP_CLOSE` hand-intrusion safety check (`check_early_grasp_close_intrusion`)
     with single-voxel tabletop flicker filtering.

Standalone usage:
    grasper = GraspingModule.from_config(cfg, kin, tracker_type="foundationpose", enabled=True)
    grasper.start()
    grasper.record_corridor_frame(T_cam2base, depth_mm, corridor_clear=True)
    plan = grasper.maybe_plan(depth_mm, K, T_cam2base, q_curr, ekf, t_now, ...)
    grasper.stop()
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable, Deque, Optional, Tuple

import numpy as np

from ..avoidance.cbf_qp import ArmKinematics
from ..avoidance.obstacle_field import ObstacleQueryResult
from ..config import ProjectConfig
from ..perception.se3_ekf import SE3EKF
from .anygrasp import AnyGrasp6DPlan, AnyGraspWorker, fuse_depth_frames


def _state_name(state: Any) -> str:
    return str(state.value) if hasattr(state, "value") else str(state)


def resolve_attach_mode(tracker_type: str) -> str:
    """Select the optimal grasp attachment mode for a given 6D tracker backend."""
    kind = tracker_type.lower().strip()
    if kind in ("yoloe_icp", "yoloe", "icp"):
        return "xy_only"
    if kind == "foundationpose":
        return "xy_yaw"
    return "se3"


class GraspingModule:
    """Self-contained, plug-and-play dynamic 6D grasping skill module."""

    def __init__(
        self,
        cfg: ProjectConfig,
        kin: ArmKinematics,
        *,
        tracker_type: str = "aruco",
        enabled: bool = True,
        attach_mode: Optional[str] = None,
        infer_fn: Optional[Callable[..., Any]] = None,
        verbose: bool = False,
    ) -> None:
        self.cfg = cfg
        self.kin = kin
        self.tracker_type = tracker_type.lower().strip()
        self.enabled = bool(enabled)
        self.attach_mode = (
            resolve_attach_mode(self.tracker_type) if attach_mode is None else str(attach_mode)
        )
        self._infer_fn = infer_fn
        self.verbose = bool(verbose)
        self.min_table_z_m = float(
            cfg.obstacle_field.table_z_m + cfg.cbf_qp.table_safety_margin_m
        )

        self.worker: Optional[AnyGraspWorker] = None
        self.active_plan: Optional[AnyGrasp6DPlan] = None
        self.anygrasp_used: bool = False
        self.force_grasp_started: bool = False
        self._force_replan_requested: bool = False
        self._ag_clear_wait_s: float = 0.0
        self._clean_corridor_streak: int = 0
        self._depth_ring: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=3)

    @classmethod
    def from_config(
        cls,
        cfg: ProjectConfig,
        kin: ArmKinematics,
        *,
        tracker_type: str = "aruco",
        enabled: bool = True,
        attach_mode: Optional[str] = None,
        infer_fn: Optional[Callable[..., Any]] = None,
        verbose: bool = False,
    ) -> "GraspingModule":
        return cls(
            cfg=cfg,
            kin=kin,
            tracker_type=tracker_type,
            enabled=enabled,
            attach_mode=attach_mode,
            infer_fn=infer_fn,
            verbose=verbose,
        )

    @property
    def available(self) -> bool:
        return bool(self.worker is not None and self.worker.available)

    @property
    def status_text(self) -> str:
        return self.worker.status_text if self.worker is not None else ""

    @property
    def label_for_banner(self) -> str:
        if self.available:
            return "ON"
        return "fallback" if self.enabled else "OFF"

    def start(self) -> bool:
        """Initialize the background AnyGrasp worker (if enabled). Returns True if ready."""
        if not self.enabled:
            return False
        if self.worker is None:
            self.worker = AnyGraspWorker(
                self.cfg.anygrasp,
                self.cfg.robot,
                self.kin,
                min_table_z_m=self.min_table_z_m,
                attach_mode=self.attach_mode,
                infer_fn=self._infer_fn,
                verbose=self.verbose,
            )
            self.worker.initialize()
        return self.available

    def stop(self, timeout_s: float = 1.5) -> None:
        if self.worker is not None:
            self.worker.close(timeout_s=timeout_s)
            self.worker = None

    def request_replan(self) -> None:
        """Clear current plan and force an immediate fresh AnyGrasp 6D re-synthesis."""
        self._force_replan_requested = True
        if self.worker is not None:
            self.worker.clear_plan()
        self.active_plan = None

    def reset(self) -> None:
        """Reset cycle-local grasp state while keeping the background GPU worker warm."""
        if self.worker is not None:
            self.worker.clear_plan()
        self._depth_ring.clear()
        self.active_plan = None
        self._ag_clear_wait_s = 0.0
        self._clean_corridor_streak = 0
        self.force_grasp_started = False

    def poll_plan(self) -> Optional[AnyGrasp6DPlan]:
        """Non-blocking O(1) poll for any freshly completed AnyGrasp 6D plan."""
        if self.worker is not None and self.worker.available:
            polled = self.worker.get_latest_plan()
            if polled is not None:
                self.active_plan = polled
                self.anygrasp_used = True
        return self.active_plan

    def record_corridor_frame(
        self,
        T_cam2base: np.ndarray,
        depth_mm: np.ndarray,
        *,
        corridor_clear: bool,
        allow_accumulate: bool = True,
    ) -> None:
        """Maintain verified hand-free 3-frame depth ring; purge immediately on intrusion."""
        if corridor_clear and allow_accumulate:
            self._clean_corridor_streak += 1
            self._depth_ring.append((T_cam2base[:3, 3].copy(), depth_mm.copy()))
        else:
            self._clean_corridor_streak = 0
            self._depth_ring.clear()

    def maybe_plan(
        self,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        q_curr: np.ndarray,
        ekf: SE3EKF,
        timestamp_s: float,
        *,
        mask_u8: Optional[np.ndarray] = None,
        dyn_target_top_z_m: Optional[float] = None,
        obstacle_points_base: Optional[np.ndarray] = None,
        corridor_clear: bool = True,
        can_plan_state: bool = True,
        blocked: bool = False,
        sync_fast_dry: bool = False,
        detour_active: bool = False,
        ee_z_m: Optional[float] = None,
    ) -> Optional[AnyGrasp6DPlan]:
        """Trigger non-blocking AnyGrasp 6D synthesis when due on verified hand-free scenes."""
        self.poll_plan()
        if (
            blocked
            or self.worker is None
            or not self.worker.available
            or self.worker.is_busy
        ):
            return self.active_plan

        ekf_ready = ekf.initialized and ekf.get_state().update_count >= 2
        corridor_verified = corridor_clear and (
            self._clean_corridor_streak >= 3 or self._force_replan_requested
        )
        if not (ekf_ready and can_plan_state and corridor_verified):
            return self.active_plan

        ekf_st = ekf.get_state()
        dist_cam_obj = float(np.linalg.norm(ekf_st.p - T_cam2base[:3, 3]))
        # Never trigger a mid-detour or low-altitude partial-FOV AnyGrasp replan from oblique drift!
        can_replan_moved = (
            (not detour_active)
            and (ee_z_m is None or float(ee_z_m) >= 0.165)
            and dist_cam_obj >= max(0.21, float(self.cfg.anygrasp.min_plan_dist_m))
        )
        moved_far = (
            can_replan_moved
            and self.active_plan is not None
            and self.active_plan.p_obj_snap is not None
            and float(np.linalg.norm(ekf_st.p[:2] - self.active_plan.p_obj_snap[:2])) > 0.08
            and (timestamp_s - self.worker.last_submit_time)
            >= float(self.cfg.anygrasp.replan_interval_s)
        )
        due_for_plan = (
            self._force_replan_requested
            or (
                self.active_plan is None
                and (timestamp_s - self.worker.last_submit_time) >= 0.45
            )
            or moved_far
        )
        if not due_for_plan:
            return self.active_plan
        if not (
            self._force_replan_requested
            or dist_cam_obj >= float(self.cfg.anygrasp.min_plan_dist_m)
        ):
            return self.active_plan

        steady_depths = [
            d_f
            for p_c, d_f in self._depth_ring
            if float(np.linalg.norm(p_c - T_cam2base[:3, 3])) <= 0.015
        ]
        depth_for_ag = (
            fuse_depth_frames(steady_depths) if len(steady_depths) >= 2 else depth_mm
        )
        max_z_cap = (
            float(dyn_target_top_z_m) + 0.015 if dyn_target_top_z_m is not None else None
        )
        submitted = self.worker.submit_async(
            depth_for_ag,
            K,
            T_cam2base,
            q_curr,
            T_obj2base=ekf_st.T,
            mask_u8=mask_u8,
            timestamp_s=timestamp_s,
            max_grasp_z_m=max_z_cap,
            obstacle_points_base=obstacle_points_base,
        )
        if submitted:
            self._force_replan_requested = False
            if sync_fast_dry:
                wait_end = time.monotonic() + 0.5
                while self.worker.is_busy and time.monotonic() < wait_end:
                    time.sleep(0.002)
                self.poll_plan()
        return self.active_plan

    def should_hold_for_plan(
        self,
        state: Any,
        dt_step: float,
        *,
        corridor_clear: bool,
        recovery_wait_clean: bool = False,
    ) -> bool:
        """Hold at overhead ready_q while waiting for initial AnyGrasp 6D synthesis."""
        in_approach = _state_name(state) == "TRACK_APPROACH"
        if (
            self.available
            and self.active_plan is None
            and in_approach
            and corridor_clear
            and not recovery_wait_clean
        ):
            self._ag_clear_wait_s += float(dt_step)
        elif (
            self.active_plan is not None
            or not corridor_clear
            or not in_approach
        ):
            self._ag_clear_wait_s = 0.0

        ag_fallback_wait = max(float(self.cfg.anygrasp.wait_for_initial_plan_s), 3.5)
        return bool(
            self.available
            and self.active_plan is None
            and (not corridor_clear or self._ag_clear_wait_s < ag_fallback_wait)
        )

    def effective_target_mask_radius(
        self,
        ekf: SE3EKF,
        base_radius_m: Optional[float],
    ) -> Optional[float]:
        """Expand target cylinder slightly to include AnyGrasp's dynamic grasp center."""
        if self.active_plan is None or not ekf.initialized:
            return base_radius_m
        ekf_st = ekf.get_state()
        T_g_mask, _ = self.active_plan.compute_dynamic_poses(
            ekf_st.T,
            self.cfg.intercept.target_workspace_min_m,
            self.cfg.intercept.target_workspace_max_m,
            self.min_table_z_m,
            obj_vel_base=ekf_st.v,
        )
        grasp_xy_span = float(np.linalg.norm(T_g_mask[:2, 3] - ekf_st.p[:2]) + 0.045)
        base_r = (
            float(base_radius_m)
            if base_radius_m is not None
            else float(self.cfg.obstacle_field.target_mask_radius_m)
        )
        return float(np.clip(max(base_r, grasp_xy_span), 0.055, 0.115))

    def check_early_grasp_close_intrusion(
        self,
        state: Any,
        *,
        is_holding: bool,
        gripper_state_label: str,
        near_lens_occluded: bool,
        near_lens_reason: str,
        latest_obs: Optional[ObstacleQueryResult],
        obs_clr: float,
        target_mask_p: Optional[np.ndarray],
        dyn_target_top_z_m: Optional[float],
        container_exclude: Optional[Tuple[np.ndarray, float, float]] = None,
    ) -> Tuple[bool, str]:
        """Return (intruded, reason) if a hand enters during early force-closing before grip locks.

        Distinguishes moving human hands (`||v|| >= 0.10 m/s`) from stationary tabletop obstacles
        (`||v|| < 0.10 m/s`) so a stationary bottle sitting 8-12 cm beside the target NEVER aborts
        GRASP_CLOSE, while an intruding hand (moving within 12 cm / <45 mm of arm, hovering <=6 cm
        directly over the target, physically grazing <12 mm, or triggering near-lens occlusion)
        immediately reopens the gripper and backs off!
        """
        if not (
            _state_name(state) == "GRASP_CLOSE"
            and not is_holding
            and gripper_state_label in ("POS", "CLOSE")
        ):
            return False, ""
        if near_lens_occluded:
            return True, (near_lens_reason or "near_lens")
        if latest_obs is None:
            return False, ""

        z_elev = max(
            float(self.cfg.obstacle_field.table_z_m) + 0.045,
            (
                float(dyn_target_top_z_m) + 0.015
                if dyn_target_top_z_m is not None
                else float(self.cfg.obstacle_field.table_z_m) + 0.055
            ),
        )
        # Moving hands trigger at < 45 mm across ALL links; stationary obstacles only trigger on
        # real physical graze (< 10 mm on gripper_end fingertips/rail, < 5 mm on upper arm link3..link6
        # so slight MIT gravity sag on link6 during jaw tightening never aborts a clean grasp!).
        close_obs = []
        for lst in latest_obs.per_cp_obstacles.values():
            for o in lst:
                v_mag = float(np.linalg.norm(o.obstacle_vel))
                c_val = float(o.surface_clearance)
                static_graze_m = 0.010 if o.frame == "gripper_end" else 0.005
                if (v_mag >= 0.10 and c_val < 0.045) or (c_val < static_graze_m):
                    close_obs.append(o)
        unique_close = {tuple(np.round(o.obstacle_point, 3).tolist()) for o in close_obs}
        any_elev_close = any(float(o.obstacle_point[2]) >= z_elev for o in close_obs)

        corridor_elev_blocked = False
        pts_src = (
            latest_obs.live_obstacle_points_base
            if latest_obs.live_obstacle_points_base is not None
            else latest_obs.obstacle_points_base
        )
        vels_src = (
            latest_obs.live_obstacle_velocities_base
            if latest_obs.live_obstacle_points_base is not None
            else latest_obs.obstacle_velocities_base
        )
        if target_mask_p is not None and pts_src.shape[0] > 0:
            pts_gc = pts_src
            vels_gc = vels_src
            has_vels = vels_gc is not None and vels_gc.shape == pts_gc.shape
            if container_exclude is not None:
                ex_xy, ex_r, ex_z = container_exclude
                ex_d2 = np.sum((pts_gc[:, :2] - ex_xy[None, :]) ** 2, axis=1)
                not_box = ~((ex_d2 <= ex_r * ex_r) & (pts_gc[:, 2] <= ex_z))
                pts_gc = pts_gc[not_box]
                if has_vels:
                    vels_gc = vels_gc[not_box]
            if pts_gc.shape[0] > 0:
                d2_gc = np.sum((pts_gc[:, :2] - target_mask_p[None, :2]) ** 2, axis=1)
                elev = pts_gc[:, 2] >= z_elev
                # Static obstacle only blocks if overhanging directly above target center (<= 3.8 cm)
                if np.any(elev & (d2_gc <= 0.038**2)):
                    corridor_elev_blocked = True
                # Moving human hand blocks across full 12 cm corridor
                elif has_vels:
                    speeds = np.linalg.norm(vels_gc, axis=1)
                    if np.any(elev & (speeds >= 0.10) & (d2_gc <= 0.12**2)):
                        corridor_elev_blocked = True

        if corridor_elev_blocked or any_elev_close or len(unique_close) >= 3:
            return True, f"clr={obs_clr * 1000.0:.0f}mm"
        return False, ""


__all__ = ["resolve_attach_mode", "GraspingModule"]

"""Plug-and-play Real-Time Multi-Link Obstacle Avoidance & CBF-QP Safety Shield.

Combines:
  1. Real-time depth point-cloud obstacle field (`ObstacleFieldProcessor`) with
     self-robot capsule masking, dynamic target/container masking, held-object
     masking, and ray-carved blind-zone memory.
  2. Near-lens RGB-D intrusion detection (`detect_near_lens_intrusion`) for the
     Orbbec Gemini 2 stereo near blind zone.
  3. Vertical target/container approach corridor clearance checking with
     post-intrusion cooldown debounce (`is_target_corridor_clear`).
  4. 100 Hz Multi-Link Control Barrier Function QP (`CBFQPController`) with
     joint limits, tabletop barrier, and dynamic obstacle velocity feedforward.

Can be plugged into ANY robot controller (manipulation, teleop, RL, visual servoing)
with `enabled=True/False` hot toggling:
    shield = ObstacleAvoidanceModule.from_config(cfg, kin, enabled=True)
    state = shield.update_from_depth(depth_mm, K, T_cam2base, q_curr, t_now, color_bgr=color_bgr)
    res = shield.filter_velocity(q_curr, dq_nom)  # or shield.compute_safe_velocity(q_curr, T_des)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..config import ProjectConfig
from .cbf_qp import ArmKinematics, CBFQPController, CBFQPResult
from .obstacle_field import (
    ObstacleFieldProcessor,
    ObstacleQueryResult,
    detect_near_lens_intrusion,
)


def is_target_corridor_clear(
    obs: Optional[ObstacleQueryResult],
    target_pos_base: Optional[np.ndarray],
    yield_clearance_m: float,
    table_z_m: float = 0.0,
    corridor_radius_m: float = 0.11,
    target_top_z_m: Optional[float] = None,
    exclude_cylinder: Optional[Tuple[np.ndarray, float, float]] = None,
) -> bool:
    """Return True only when both the arm AND the vertical column above the target are hand-free.

    Prevents a hand hovering/withdrawing above a tabletop object (while the arm dodged
    upward so `min_surface_clearance_m >= yield_clearance_m`) from contaminating EKF
    height, 3-frame depth fusion, or AnyGrasp 6D synthesis with mid-air hand points.

    When `exclude_cylinder = (center_xy, radius_m, max_z_m)` is provided (e.g. a known
    static placement container sitting beside the target object), static box points below
    its rim are ignored here so the box never blocks picking while remaining 100% active
    in the CBF-QP collision constraints and keeping hands ABOVE the rim 100% visible!
    """
    if obs is None:
        return True
    # 1. Critically close physical graze (< 1.2 cm beyond 12-sphere surface) ALWAYS blocks corridor
    hard_crit_m = min(float(yield_clearance_m), 0.012)
    if float(obs.min_surface_clearance_m) < hard_crit_m:
        return False
    # 2. Moving obstacle (human hand, ||v|| >= 0.10 m/s) within yield_clearance_m of ANY arm link
    for cp_obs_list in obs.per_cp_obstacles.values():
        for o in cp_obs_list:
            if float(o.surface_clearance) < float(yield_clearance_m):
                v_mag = float(np.linalg.norm(o.obstacle_vel))
                if v_mag >= 0.10:
                    return False
    # 3. Live obstacle points inside the vertical column above target_pos_base:
    #    - Uses `live_obstacle_points_base` when available so 25 s static memory inside the
    #      < 14 cm stereo blind zone never permanently deadlocks PLACE_DESCEND / VELOCITY_MATCH,
    #      while CBF-QP still enforces 100% collision avoidance on ALL live + remembered points.
    #    - Static obstacles only block when overhanging the target itself (<= 6.0 cm).
    #    - Moving obstacles (hands, ||v|| >= 0.10 m/s) block across the full corridor_radius_m.
    pts_src = (
        obs.live_obstacle_points_base
        if obs.live_obstacle_points_base is not None
        else obs.obstacle_points_base
    )
    vels_src = (
        obs.live_obstacle_velocities_base
        if obs.live_obstacle_points_base is not None
        else obs.obstacle_velocities_base
    )
    if target_pos_base is not None and pts_src.shape[0] > 0:
        pts = pts_src
        vels = vels_src
        has_vels = vels is not None and vels.shape == pts.shape
        if exclude_cylinder is not None:
            ex_xy = np.asarray(exclude_cylinder[0], dtype=np.float64).reshape(2)
            ex_r = float(exclude_cylinder[1])
            ex_top_z = float(exclude_cylinder[2])
            ex_d2 = np.sum((pts[:, :2] - ex_xy[None, :]) ** 2, axis=1)
            is_box = (ex_d2 <= ex_r * ex_r) & (pts[:, 2] <= ex_top_z)
            pts = pts[~is_box]
            if has_vels:
                vels = vels[~is_box]
            if pts.shape[0] == 0:
                return True
        p_t = np.asarray(target_pos_base, dtype=np.float64).reshape(3)
        d2_xy = np.sum((pts[:, :2] - p_t[None, :2]) ** 2, axis=1)
        z_floor = float(table_z_m) + 0.030
        if target_top_z_m is not None:
            z_floor = max(
                z_floor,
                min(float(target_top_z_m) + 0.018, float(table_z_m) + 0.075),
            )
        above = pts[:, 2] >= z_floor
        # Static obstacle only blocks if overhanging directly over the target center (<= 3.8 cm);
        # a stationary bottle/box sitting 4-12 cm beside the toy is handled by 100 Hz CBF-QP + AnyGrasp!
        static_rad = min(float(corridor_radius_m), 0.038)
        if np.any(above & (d2_xy <= static_rad * static_rad)):
            return False
        if has_vels:
            speeds = np.linalg.norm(vels, axis=1)
            if np.any(above & (speeds >= 0.10) & (d2_xy <= float(corridor_radius_m) ** 2)):
                return False
    return True


@dataclass
class AvoidanceState:
    """Snapshot produced by ObstacleAvoidanceModule on each perception frame."""

    obs_query: Optional[ObstacleQueryResult]
    min_clearance_m: float
    corridor_clear: bool
    corridor_safe_debounced: bool
    near_lens_occluded: bool
    near_lens_reason: str
    last_intrusion_t: float


class ObstacleAvoidanceModule:
    """Self-contained, plug-and-play multi-link CBF-QP obstacle avoidance shield."""

    def __init__(
        self,
        cfg: ProjectConfig,
        kin: ArmKinematics,
        *,
        enabled: bool = True,
        enable_near_lens_guard: bool = True,
        post_intrusion_cooldown_s: float = 0.55,
    ) -> None:
        self.cfg = cfg
        self.kin = kin
        self.enabled = bool(enabled)
        self.enable_near_lens_guard = bool(enable_near_lens_guard)
        self.post_intrusion_cooldown_s = float(post_intrusion_cooldown_s)

        self.obs_proc = ObstacleFieldProcessor(kin, cfg.obstacle_field)
        self.cbf_ctrl = CBFQPController(
            kin, cfg.cbf_qp, cfg.robot, table_z_m=cfg.obstacle_field.table_z_m
        )

        self._prev_gray_small: Optional[np.ndarray] = None
        self._last_cam_frame_t: float = -1e9
        self._last_intrusion_t: float = -1e9
        self._latest_obs: Optional[ObstacleQueryResult] = None
        self._near_lens_occluded: bool = False
        self._near_lens_reason: str = ""
        self._target_corridor_clear: bool = True
        self.min_clearance_seen_m: float = float("inf")

    @classmethod
    def from_config(
        cls,
        cfg: ProjectConfig,
        kin: ArmKinematics,
        *,
        enabled: bool = True,
        enable_near_lens_guard: bool = True,
        post_intrusion_cooldown_s: float = 0.55,
    ) -> "ObstacleAvoidanceModule":
        return cls(
            cfg=cfg,
            kin=kin,
            enabled=enabled,
            enable_near_lens_guard=enable_near_lens_guard,
            post_intrusion_cooldown_s=post_intrusion_cooldown_s,
        )

    @property
    def latest_obs(self) -> Optional[ObstacleQueryResult]:
        return self._latest_obs

    @property
    def last_intrusion_t(self) -> float:
        return self._last_intrusion_t

    def mark_intrusion(self, timestamp_s: float) -> None:
        self._last_intrusion_t = float(timestamp_s)

    def reset_temporal(self) -> None:
        self.obs_proc.reset_temporal_state()
        self._prev_gray_small = None
        self._last_cam_frame_t = -1e9
        self._last_intrusion_t = -1e9
        self._latest_obs = None
        self._near_lens_occluded = False
        self._near_lens_reason = ""
        self._target_corridor_clear = True

    def update_from_depth(
        self,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        q_curr: np.ndarray,
        timestamp_s: float,
        *,
        color_bgr: Optional[np.ndarray] = None,
        T_ee: Optional[np.ndarray] = None,
        target_pos_base: Optional[np.ndarray] = None,
        target_radius_m: Optional[float] = None,
        target_top_z_m: Optional[float] = None,
        corridor_pos_base: Optional[np.ndarray] = None,
        corridor_floor_z_m: Optional[float] = None,
        corridor_radius_m: Optional[float] = None,
        corridor_top_z_m: Optional[float] = None,
        corridor_exclude: Optional[Tuple[np.ndarray, float, float]] = None,
        is_holding: bool = False,
        suppress_near_lens: bool = False,
        check_rgb_motion: bool = False,
        remembered_static_points_base: Optional[np.ndarray] = None,
        payload_control_sphere: Optional[Tuple[np.ndarray, float]] = None,
    ) -> AvoidanceState:
        """Update 3D obstacle field, near-lens intrusion detector, and corridor status."""
        if not self.enabled:
            self._latest_obs = None
            self._near_lens_occluded = False
            self._near_lens_reason = ""
            self._target_corridor_clear = True
            return AvoidanceState(
                obs_query=None,
                min_clearance_m=float("inf"),
                corridor_clear=True,
                corridor_safe_debounced=True,
                near_lens_occluded=False,
                near_lens_reason="",
                last_intrusion_t=self._last_intrusion_t,
            )

        near_lens_occ = False
        near_lens_why = ""
        extra_obs_pts = None
        if self.enable_near_lens_guard and color_bgr is not None:
            rgb_ok = (
                bool(check_rgb_motion)
                and (not is_holding)
                and (not suppress_near_lens)
                and ((float(timestamp_s) - self._last_cam_frame_t) <= 0.12)
            )
            near_lens_occ, near_lens_why, self._prev_gray_small = detect_near_lens_intrusion(
                color_bgr,
                self._prev_gray_small,
                depth_mm,
                float(T_cam2base[2, 3]),
                check_rgb_motion=rgb_ok,
            )
            if near_lens_occ and (not is_holding) and (not suppress_near_lens):
                # Place virtual barrier at 14.5 cm along camera optical axis (outside cp[11]
                # camera sphere so CBF-QP yields cleanly without artificial -20..-35 mm penetration).
                p_virt = T_cam2base[:3, 3] + T_cam2base[:3, 2] * 0.145
                min_virt_z = (
                    float(target_top_z_m) + 0.045
                    if target_top_z_m is not None
                    else (
                        float(target_pos_base[2]) + 0.055
                        if target_pos_base is not None
                        else 0.09
                    )
                )
                p_virt[2] = max(float(p_virt[2]), min_virt_z)
                extra_obs_pts = np.repeat(p_virt[None, :], 3, axis=0)
        self._last_cam_frame_t = float(timestamp_s)

        held_sphere = None
        if is_holding and T_ee is not None:
            p_ee_h = np.asarray(T_ee[:3, 3], dtype=np.float64).reshape(3)
            tx_h = np.asarray(T_ee[:3, 0], dtype=np.float64).reshape(3)
            # 3-sphere held-object capsule covering grasped plush/rigid toy (up to ~10-12 cm)
            # + gravity-dangling body + close stereo depth bloom, without masking hands > 12 cm away
            held_sphere = [
                (p_ee_h, 0.095),
                (p_ee_h + tx_h * 0.045, 0.115),
                (p_ee_h + np.array([0.0, 0.0, -0.060], dtype=np.float64), 0.095),
            ]

        obs_q = self.obs_proc.process_depth(
            depth_mm,
            K,
            T_cam2base,
            q_curr,
            target_pos_base=target_pos_base,
            target_radius_m=target_radius_m,
            target_top_z_m=target_top_z_m,
            timestamp=timestamp_s,
            depth_min_m=self.cfg.camera.depth_min_m,
            depth_max_m=self.cfg.camera.depth_max_m,
            held_object_sphere=held_sphere,
            extra_obstacle_points_base=extra_obs_pts,
            remembered_static_points_base=remembered_static_points_base,
            payload_control_sphere=payload_control_sphere,
        )
        self._latest_obs = obs_q

        near_active = near_lens_occ and (not is_holding) and (not suppress_near_lens)
        self._near_lens_occluded = near_active
        self._near_lens_reason = near_lens_why if near_active else ""

        c_p = corridor_pos_base if corridor_pos_base is not None else target_pos_base
        c_floor = (
            float(corridor_floor_z_m)
            if corridor_floor_z_m is not None
            else float(self.cfg.obstacle_field.table_z_m)
        )
        c_rad = (
            float(corridor_radius_m)
            if corridor_radius_m is not None
            else (
                float(np.clip(float(target_radius_m) + 0.025, 0.095, 0.125))
                if target_radius_m is not None
                else 0.11
            )
        )
        c_top = corridor_top_z_m if corridor_pos_base is not None else target_top_z_m

        corridor_clr = (not near_active) and is_target_corridor_clear(
            obs_q,
            c_p,
            yield_clearance_m=self.cfg.intercept.yield_clearance_m,
            table_z_m=c_floor,
            corridor_radius_m=c_rad,
            target_top_z_m=c_top,
            exclude_cylinder=corridor_exclude,
        )
        self._target_corridor_clear = corridor_clr

        min_clr = float(obs_q.min_surface_clearance_m)
        if near_active:
            min_clr = min(min_clr, 0.025)
        self.min_clearance_seen_m = min(self.min_clearance_seen_m, min_clr)

        if not corridor_clr or near_active:
            self._last_intrusion_t = float(timestamp_s)

        debounced = (
            corridor_clr
            and (not near_active)
            and ((float(timestamp_s) - self._last_intrusion_t) >= self.post_intrusion_cooldown_s)
        )
        return AvoidanceState(
            obs_query=obs_q,
            min_clearance_m=min_clr,
            corridor_clear=corridor_clr,
            corridor_safe_debounced=debounced,
            near_lens_occluded=near_active,
            near_lens_reason=self._near_lens_reason,
            last_intrusion_t=self._last_intrusion_t,
        )

    def current_clearance_m(self) -> float:
        if not self.enabled or self._latest_obs is None:
            return float("inf")
        clr = float(self._latest_obs.min_surface_clearance_m)
        if self._near_lens_occluded:
            clr = min(clr, 0.025)
        return clr

    def planner_clearance_m(
        self,
        exclude_cylinder: Optional[Tuple[np.ndarray, float, float]] = None,
    ) -> float:
        """Clearance metric for state-machine yield pausing (distinguishes hands vs static fixtures).

        Note: 100 Hz CBF-QP ALWAYS enforces full collision avoidance against EVERY obstacle point
        (including static obstacles and container rims). This helper only prevents a stationary
        tabletop barrier or adjacent container rim calmly sitting at 35-54 mm CBF equilibrium
        from permanently deadlocking `VELOCITY_MATCH` or `PLACE_APPROACH`.
        """
        if not self.enabled or self._latest_obs is None:
            return float("inf")
        if self._near_lens_occluded:
            return 0.025
        obs = self._latest_obs
        if not obs.per_cp_obstacles:
            return float(obs.min_surface_clearance_m)

        yield_clr = float(self.cfg.intercept.yield_clearance_m)
        best = float("inf")
        for cp_list in obs.per_cp_obstacles.values():
            for o in cp_list:
                v_mag = float(np.linalg.norm(o.obstacle_vel))
                c_val = float(o.surface_clearance)
                # Static box rim inside exclude_cylinder: CBF protects it, never pauses grasp descent
                if exclude_cylinder is not None and v_mag < 0.10:
                    ex_xy = np.asarray(exclude_cylinder[0], dtype=np.float64).reshape(2)
                    ex_r = float(exclude_cylinder[1]) + 0.015
                    ex_top_z = float(exclude_cylinder[2]) + 0.015
                    d_xy = float(np.linalg.norm(o.obstacle_point[:2] - ex_xy))
                    if d_xy <= ex_r and float(o.obstacle_point[2]) <= ex_top_z:
                        continue
                # Moving obstacles (hands >= 10 cm/s) or physical graze (< 1.1 cm) report raw clearance
                if v_mag >= 0.10 or c_val < 0.011:
                    best = min(best, c_val)
                else:
                    # Stationary obstacle safely held by 100 Hz CBF-QP (>= 1.1 cm beyond 12-sphere surface):
                    # never pause descent (>= yield_clr) or deadlock close-range FOV-exit coast-commit (>= 0.120 m).
                    best = min(best, max(c_val, yield_clr, 0.120))
        return best

    def current_corridor_safe(self, timestamp_s: float) -> bool:
        if not self.enabled:
            return True
        return (
            self._target_corridor_clear
            and (not self._near_lens_occluded)
            and ((float(timestamp_s) - self._last_intrusion_t) >= self.post_intrusion_cooldown_s)
        )

    def has_dynamic_or_graze_hazard(
        self,
        dynamic_clr_m: float = 0.060,
        graze_clr_m: float = 0.015,
        moving_speed_thresh_m_s: float = 0.10,
    ) -> bool:
        """True only when a moving hand (< dynamic_clr_m), near-lens intrusion, or graze (< graze_clr_m) occurs.

        Prevents calm stationary tabletop obstacles (20-55 mm away) from spuriously activating
        emergency `evasion_boost` spikes above the user's `--max-vel` setting.
        """
        if not self.enabled:
            return False
        if self._near_lens_occluded:
            return True
        obs = self._latest_obs
        if obs is None:
            return False
        if not obs.per_cp_obstacles:
            return float(obs.min_surface_clearance_m) < float(graze_clr_m)
        for cp_list in obs.per_cp_obstacles.values():
            for o in cp_list:
                c_val = float(o.surface_clearance)
                if c_val < float(graze_clr_m):
                    return True
                if (
                    c_val < float(dynamic_clr_m)
                    and float(np.linalg.norm(o.obstacle_vel)) >= float(moving_speed_thresh_m_s)
                ):
                    return True
        return False

    def filter_velocity(
        self,
        q_curr: np.ndarray,
        dq_nom: np.ndarray,
        *,
        dq_prev: Optional[np.ndarray] = None,
        dt_step: Optional[float] = None,
        rate_limit_rad_s2: float = 2.5,
        allow_evasion_boost: bool = False,
        max_vel_rad_s: Optional[float] = None,
    ) -> CBFQPResult:
        """Pass ANY nominal joint velocity through the 100 Hz multi-link CBF-QP safety filter."""
        dq_in = np.asarray(dq_nom, dtype=np.float64).reshape(self.cfg.robot.arm_dof)
        if dq_prev is not None and dt_step is not None and rate_limit_rad_s2 > 0.0:
            max_delta = float(rate_limit_rad_s2) * float(dt_step)
            dq_in = dq_prev + np.clip(dq_in - dq_prev, -max_delta, max_delta)

        base_cap = (
            float(self.cfg.robot.max_joint_vel_rad_s)
            if max_vel_rad_s is None
            else float(max_vel_rad_s)
        )
        eff_vel = (
            min(max(base_cap, 0.65), self.cfg.robot.hard_max_joint_vel_rad_s)
            if (self.enabled and allow_evasion_boost and self.has_dynamic_or_graze_hazard())
            else base_cap
        )
        return self.cbf_ctrl.solve(
            q_curr,
            dq_in,
            obstacle_query=(self._latest_obs if self.enabled else None),
            max_vel_rad_s=eff_vel,
            enable_cbf=True,
        )

    def compute_safe_velocity(
        self,
        q_curr: np.ndarray,
        T_des: np.ndarray,
        *,
        v_ff: Optional[np.ndarray] = None,
        omega_ff: Optional[np.ndarray] = None,
        q_posture: Optional[np.ndarray] = None,
        dq_prev: Optional[np.ndarray] = None,
        dt_step: Optional[float] = None,
        rate_limit_rad_s2: float = 2.5,
        allow_evasion_boost: bool = False,
        max_vel_rad_s: Optional[float] = None,
    ) -> CBFQPResult:
        """Compute CLIK tracking velocity for `T_des` and filter it through the CBF-QP shield."""
        dq_nom, _, _ = self.cbf_ctrl.compute_nominal_dq(
            q_curr,
            T_des,
            v_ff=v_ff,
            omega_ff=omega_ff,
            q_posture=(self.cfg.robot.ready_q if q_posture is None else q_posture),
            max_vel_rad_s=max_vel_rad_s,
        )
        return self.filter_velocity(
            q_curr,
            dq_nom,
            dq_prev=dq_prev,
            dt_step=dt_step,
            rate_limit_rad_s2=rate_limit_rad_s2,
            allow_evasion_boost=allow_evasion_boost,
            max_vel_rad_s=max_vel_rad_s,
        )

    def closest_obstacle_info(self) -> Tuple[Optional[np.ndarray], str]:
        """Return (closest_obstacle_point_base, link_frame_name) for HUD or logging."""
        if self._latest_obs is None or not self._latest_obs.per_cp_obstacles:
            return None, ""
        all_cp_obs = [o for lst in self._latest_obs.per_cp_obstacles.values() for o in lst]
        if not all_cp_obs:
            return None, ""
        closest = min(all_cp_obs, key=lambda o: o.surface_clearance)
        return closest.obstacle_point, closest.frame


__all__ = [
    "is_target_corridor_clear",
    "AvoidanceState",
    "ObstacleAvoidanceModule",
]

"""Dynamic intercept grasping & pick-and-place state machine with SE(3) EKF prediction.

States:
    Pick-only:
        SEARCH -> TRACK_APPROACH -> VELOCITY_MATCH -> GRASP_CLOSE -> RETREAT -> DONE
    Pick-and-Place (when `place_plan` is supplied):
        ... -> RETREAT -> PLACE_APPROACH -> PLACE_DESCEND -> PLACE_RELEASE
            -> PLACE_RETRACT -> DONE
    (with ABORTED fallback on target loss, empty grasp, object slip, or workspace exit)

Key behaviors:
    - Computes adaptive intercept horizon tau = clip(||p_ee - p_obj|| / v_approach, tau_min, tau_max).
    - Queries SE3EKF.predict_pose(tau) for lead target pose + feed-forward velocity (v_ff, omega_ff).
    - Smoothly yields descent if a dynamic obstacle enters within yield_clearance_m,
      allowing the CBF-QP layer to dodge safely before resuming intercept or placement.
    - Continues velocity-matched tracking throughout GRASP_CLOSE so moving objects do
      not slip while the parallel jaws close.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Optional

import numpy as np

from ..config import InterceptConfig, PlaceConfig, RobotConfig
from ..perception.se3_ekf import SE3EKF, se3_from_rp, so3_exp, so3_log

if TYPE_CHECKING:
    from ..grasping.anygrasp import AnyGrasp6DPlan
    from ..placement.planner import PlacePlan


class InterceptState(str, Enum):
    SEARCH = "SEARCH"
    TRACK_APPROACH = "TRACK_APPROACH"
    VELOCITY_MATCH = "VELOCITY_MATCH"
    GRASP_CLOSE = "GRASP_CLOSE"
    RETREAT = "RETREAT"
    PLACE_APPROACH = "PLACE_APPROACH"
    PLACE_DESCEND = "PLACE_DESCEND"
    PLACE_RELEASE = "PLACE_RELEASE"
    PLACE_RETRACT = "PLACE_RETRACT"
    DONE = "DONE"
    ABORTED = "ABORTED"


@dataclass
class InterceptCommand:
    state: InterceptState
    T_des: np.ndarray
    v_ff: np.ndarray
    omega_ff: np.ndarray
    gripper_target_rad: float
    lead_time_s: float
    target_pos_est: Optional[np.ndarray]
    target_vel_est: np.ndarray
    pos_error_m: float
    rot_error_rad: float
    rel_vel_m_s: float
    yielding_to_obstacle: bool
    reason: str = ""
    using_anygrasp: bool = False


def _rot_z(yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_x(roll: float) -> np.ndarray:
    c, s = float(np.cos(roll)), float(np.sin(roll))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(pitch: float) -> np.ndarray:
    c, s = float(np.cos(pitch)), float(np.sin(pitch))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def compute_grasp_orientation(
    R_obj: np.ndarray,
    pitch_rad: float = 1.05,
    prev_yaw: Optional[float] = None,
    max_yaw_rad: float = 0.55,
    target_pos_base: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute top-angled B601-RS grasp rotation without sideways shoulder twist.

    When target_pos_base is provided, aligns the arm's approach plane radially
    along azimuth = atan2(p_y, p_x) (keeping J1 aimed straight at the object and
    J5 ~= 0 for linear Cartesian motion) and aligns the parallel jaws purely via
    local wrist roll around +X (J6 only), with continuous 180-deg branch selection.
    """
    # Extract horizontal heading without gimbal blow-up if R_obj[:, 0] is vertical (e.g. OBB X = height)
    h0 = float(R_obj[0, 0] ** 2 + R_obj[1, 0] ** 2)
    h1 = float(R_obj[0, 1] ** 2 + R_obj[1, 1] ** 2)
    h2 = float(R_obj[0, 2] ** 2 + R_obj[1, 2] ** 2)
    if h0 >= 0.25:
        raw_yaw = float(np.arctan2(R_obj[1, 0], R_obj[0, 0]))
    elif h1 >= h2:
        raw_yaw = float(np.arctan2(R_obj[1, 1], R_obj[0, 1]))
    else:
        raw_yaw = float(np.arctan2(R_obj[1, 2], R_obj[0, 2]))
    if target_pos_base is not None:
        p = np.asarray(target_pos_base, dtype=np.float64).reshape(3)
        az = float(np.arctan2(p[1], p[0])) if (p[0] ** 2 + p[1] ** 2) > 1e-6 else 0.0
        rel = _wrap_pi(raw_yaw - az)
        # Choose closest 180-deg symmetric jaw roll around local +X (negative rel maps to world yaw)
        c1 = _wrap_pi(-rel)
        c2 = _wrap_pi(-rel + np.pi)
        if prev_yaw is not None:
            roll = c1 if abs(_wrap_pi(c1 - prev_yaw)) <= abs(_wrap_pi(c2 - prev_yaw)) else c2
        else:
            roll = c1 if abs(c1) <= abs(c2) else c2
        roll = float(np.clip(roll, -max_yaw_rad, max_yaw_rad))
        return _rot_z(az) @ _rot_y(pitch_rad) @ _rot_x(roll)

    c1 = _wrap_pi(raw_yaw)
    c2 = _wrap_pi(raw_yaw + np.pi)
    if prev_yaw is not None:
        yaw = c1 if abs(_wrap_pi(c1 - prev_yaw)) <= abs(_wrap_pi(c2 - prev_yaw)) else c2
    else:
        yaw = c1 if abs(c1) <= abs(c2) else c2
    yaw = float(np.clip(yaw, -max_yaw_rad, max_yaw_rad))
    return _rot_z(yaw) @ _rot_y(pitch_rad)


class InterceptPlanner:
    """Velocity-matched predictive intercept state machine."""

    def __init__(
        self,
        cfg: InterceptConfig,
        robot_cfg: RobotConfig,
        enable_prediction: bool = True,
        place_cfg: Optional[PlaceConfig] = None,
    ) -> None:
        self.cfg = cfg
        self.robot_cfg = robot_cfg
        self.place_cfg = place_cfg if place_cfg is not None else PlaceConfig()
        self.enable_prediction = bool(enable_prediction)
        self.reset()

    def reset(self) -> None:
        self.state = InterceptState.SEARCH
        self._grasp_close_start: Optional[float] = None
        self._retreat_pose: Optional[np.ndarray] = None
        self._place_release_start: Optional[float] = None
        self._place_hold_pose: Optional[np.ndarray] = None
        self._place_completed: bool = False
        self._grasp_trigger_time: Optional[float] = None
        self._grasp_trigger_pos_err: Optional[float] = None
        self._grasp_trigger_rel_vel: Optional[float] = None
        self._abort_reason: str = ""
        self._prev_grasp_yaw: Optional[float] = None
        self._last_seen_update_count: int = 0
        self._last_seen_dist_m: float = float("inf")
        self._close_range_committed: bool = False
        self._grasp_hold_pose: Optional[np.ndarray] = None
        self._vm_settled_start: Optional[float] = None
        self._place_settled_start: Optional[float] = None

    @property
    def place_completed(self) -> bool:
        return self._place_completed

    @property
    def grasp_trigger_time(self) -> Optional[float]:
        return self._grasp_trigger_time

    @property
    def grasp_trigger_pos_err(self) -> Optional[float]:
        return self._grasp_trigger_pos_err

    @property
    def grasp_trigger_rel_vel(self) -> Optional[float]:
        return self._grasp_trigger_rel_vel

    def _in_workspace(self, p: np.ndarray) -> bool:
        return bool(
            np.all(p >= self.cfg.target_workspace_min_m)
            and np.all(p <= self.cfg.target_workspace_max_m)
        )

    def step(
        self,
        now_s: float,
        T_ee: np.ndarray,
        v_ee: np.ndarray,
        ekf: SE3EKF,
        min_obstacle_clearance_m: float,
        T_ready: np.ndarray,
        *,
        grasp_plan: Optional["AnyGrasp6DPlan"] = None,
        hold_at_pregrasp: bool = False,
        gripper_grasp_done: Optional[bool] = None,
        min_grasp_z_m: float = 0.015,
        target_corridor_clear: bool = True,
        place_plan: Optional["PlacePlan"] = None,
        is_holding_object: Optional[bool] = None,
        detour_active: bool = False,
    ) -> InterceptCommand:
        """Advance intercept/place state machine and emit desired Cartesian pose + feed-forward twist."""
        p_ee = T_ee[:3, 3]
        R_ee = T_ee[:3, :3]
        v_ee = np.asarray(v_ee, dtype=np.float64).reshape(3)
        use_ag = grasp_plan is not None
        open_rad = (
            float(grasp_plan.gripper_open_rad)
            if use_ag
            else float(self.robot_cfg.gripper_open_rad)
        )

        # Terminal states hold safely
        if self.state == InterceptState.DONE:
            if self._place_completed:
                hold_T = self._place_hold_pose if self._place_hold_pose is not None else T_ready
                done_grip = self.robot_cfg.gripper_open_rad
                done_reason = "pick_and_place_complete"
            else:
                hold_T = self._retreat_pose if self._retreat_pose is not None else T_ready
                done_grip = self.robot_cfg.gripper_close_rad
                done_reason = "intercept_complete"
            return InterceptCommand(
                state=self.state,
                T_des=hold_T.copy(),
                v_ff=np.zeros(3),
                omega_ff=np.zeros(3),
                gripper_target_rad=done_grip,
                lead_time_s=0.0,
                target_pos_est=None,
                target_vel_est=np.zeros(3),
                pos_error_m=float(np.linalg.norm(hold_T[:3, 3] - p_ee)),
                rot_error_rad=float(np.linalg.norm(so3_log(hold_T[:3, :3] @ R_ee.T))),
                rel_vel_m_s=float(np.linalg.norm(v_ee)),
                yielding_to_obstacle=False,
                reason=done_reason,
                using_anygrasp=use_ag,
            )

        if self.state == InterceptState.ABORTED:
            return InterceptCommand(
                state=self.state,
                T_des=T_ready.copy(),
                v_ff=np.zeros(3),
                omega_ff=np.zeros(3),
                gripper_target_rad=self.robot_cfg.gripper_open_rad,
                lead_time_s=0.0,
                target_pos_est=None,
                target_vel_est=np.zeros(3),
                pos_error_m=float(np.linalg.norm(T_ready[:3, 3] - p_ee)),
                rot_error_rad=float(np.linalg.norm(so3_log(T_ready[:3, :3] @ R_ee.T))),
                rel_vel_m_s=float(np.linalg.norm(v_ee)),
                yielding_to_obstacle=False,
                reason=self._abort_reason,
                using_anygrasp=use_ag,
            )

        # RETREAT does not require ongoing target tracking
        if self.state == InterceptState.RETREAT:
            assert self._retreat_pose is not None
            pos_err = float(np.linalg.norm(self._retreat_pose[:3, 3] - p_ee))
            rot_err = float(np.linalg.norm(so3_log(self._retreat_pose[:3, :3] @ R_ee.T)))
            if p_ee[2] >= self._retreat_pose[2, 3] - 0.015:
                if place_plan is None:
                    self.state = InterceptState.DONE
                elif is_holding_object is False:
                    self.state = InterceptState.ABORTED
                    self._abort_reason = "empty_grasp_or_slipped"
                    return InterceptCommand(
                        state=self.state,
                        T_des=T_ready.copy(),
                        v_ff=np.zeros(3),
                        omega_ff=np.zeros(3),
                        gripper_target_rad=self.robot_cfg.gripper_open_rad,
                        lead_time_s=0.0,
                        target_pos_est=None,
                        target_vel_est=np.zeros(3),
                        pos_error_m=float(np.linalg.norm(T_ready[:3, 3] - p_ee)),
                        rot_error_rad=float(np.linalg.norm(so3_log(T_ready[:3, :3] @ R_ee.T))),
                        rel_vel_m_s=float(np.linalg.norm(v_ee)),
                        yielding_to_obstacle=False,
                        reason=self._abort_reason,
                        using_anygrasp=use_ag,
                    )
                else:
                    self.state = InterceptState.PLACE_APPROACH
            return InterceptCommand(
                state=self.state,
                T_des=self._retreat_pose.copy(),
                v_ff=np.zeros(3),
                omega_ff=np.zeros(3),
                gripper_target_rad=self.robot_cfg.gripper_close_rad,
                lead_time_s=0.0,
                target_pos_est=p_ee.copy(),
                target_vel_est=np.zeros(3),
                pos_error_m=pos_err,
                rot_error_rad=rot_err,
                rel_vel_m_s=float(np.linalg.norm(v_ee)),
                yielding_to_obstacle=min_obstacle_clearance_m < self.cfg.yield_clearance_m,
                reason="retreating",
                using_anygrasp=use_ag,
            )

        # Placement states (all executed through continuous 100 Hz CBF-QP avoidance)
        if self.state in (
            InterceptState.PLACE_APPROACH,
            InterceptState.PLACE_DESCEND,
            InterceptState.PLACE_RELEASE,
            InterceptState.PLACE_RETRACT,
        ):
            if place_plan is None:
                self.state = InterceptState.ABORTED
                self._abort_reason = "missing_place_plan"
                return InterceptCommand(
                    state=self.state,
                    T_des=T_ready.copy(),
                    v_ff=np.zeros(3),
                    omega_ff=np.zeros(3),
                    gripper_target_rad=self.robot_cfg.gripper_open_rad,
                    lead_time_s=0.0,
                    target_pos_est=None,
                    target_vel_est=np.zeros(3),
                    pos_error_m=float(np.linalg.norm(T_ready[:3, 3] - p_ee)),
                    rot_error_rad=float(np.linalg.norm(so3_log(T_ready[:3, :3] @ R_ee.T))),
                    rel_vel_m_s=float(np.linalg.norm(v_ee)),
                    yielding_to_obstacle=False,
                    reason=self._abort_reason,
                    using_anygrasp=use_ag,
                )

            yielding_place = (min_obstacle_clearance_m < self.cfg.yield_clearance_m) or (
                not target_corridor_clear
            )
            T_pre = place_plan.T_pre_place
            T_pl = place_plan.T_place

            if self.state == InterceptState.PLACE_APPROACH:
                if is_holding_object is False:
                    self.state = InterceptState.ABORTED
                    self._abort_reason = "object_slipped_during_transfer"
                    return InterceptCommand(
                        state=self.state,
                        T_des=T_ready.copy(),
                        v_ff=np.zeros(3),
                        omega_ff=np.zeros(3),
                        gripper_target_rad=self.robot_cfg.gripper_open_rad,
                        lead_time_s=0.0,
                        target_pos_est=None,
                        target_vel_est=np.zeros(3),
                        pos_error_m=float(np.linalg.norm(T_ready[:3, 3] - p_ee)),
                        rot_error_rad=float(np.linalg.norm(so3_log(T_ready[:3, :3] @ R_ee.T))),
                        rel_vel_m_s=float(np.linalg.norm(v_ee)),
                        yielding_to_obstacle=False,
                        reason=self._abort_reason,
                        using_anygrasp=use_ag,
                    )
                pos_err = float(np.linalg.norm(T_pre[:3, 3] - p_ee))
                rot_err = float(np.linalg.norm(so3_log(T_pre[:3, :3] @ R_ee.T)))
                if (
                    pos_err <= float(self.place_cfg.place_pos_tol_m)
                    and rot_err <= float(self.place_cfg.place_rot_tol_rad)
                    and not yielding_place
                ):
                    self.state = InterceptState.PLACE_DESCEND
                    self._place_settled_start = None
                return InterceptCommand(
                    state=self.state,
                    T_des=T_pre.copy(),
                    v_ff=np.zeros(3),
                    omega_ff=np.zeros(3),
                    gripper_target_rad=self.robot_cfg.gripper_close_rad,
                    lead_time_s=0.0,
                    target_pos_est=T_pl[:3, 3].copy(),
                    target_vel_est=np.zeros(3),
                    pos_error_m=pos_err,
                    rot_error_rad=rot_err,
                    rel_vel_m_s=float(np.linalg.norm(v_ee)),
                    yielding_to_obstacle=yielding_place,
                    reason="obstacle_yield_place_approach" if yielding_place else "moving_to_pre_place",
                    using_anygrasp=use_ag,
                )

            if self.state == InterceptState.PLACE_DESCEND:
                if is_holding_object is False:
                    self.state = InterceptState.ABORTED
                    self._abort_reason = "object_slipped_during_place_descend"
                    return InterceptCommand(
                        state=self.state,
                        T_des=T_ready.copy(),
                        v_ff=np.zeros(3),
                        omega_ff=np.zeros(3),
                        gripper_target_rad=self.robot_cfg.gripper_open_rad,
                        lead_time_s=0.0,
                        target_pos_est=None,
                        target_vel_est=np.zeros(3),
                        pos_error_m=float(np.linalg.norm(T_ready[:3, 3] - p_ee)),
                        rot_error_rad=float(np.linalg.norm(so3_log(T_ready[:3, :3] @ R_ee.T))),
                        rel_vel_m_s=float(np.linalg.norm(v_ee)),
                        yielding_to_obstacle=False,
                        reason=self._abort_reason,
                        using_anygrasp=use_ag,
                    )
                pos_err = float(np.linalg.norm(T_pl[:3, 3] - p_ee))
                rot_err = float(np.linalg.norm(so3_log(T_pl[:3, :3] @ R_ee.T)))
                if yielding_place:
                    self._place_settled_start = None
                    return InterceptCommand(
                        state=self.state,
                        T_des=T_pre.copy(),
                        v_ff=np.zeros(3),
                        omega_ff=np.zeros(3),
                        gripper_target_rad=self.robot_cfg.gripper_close_rad,
                        lead_time_s=0.0,
                        target_pos_est=T_pl[:3, 3].copy(),
                        target_vel_est=np.zeros(3),
                        pos_error_m=pos_err,
                        rot_error_rad=rot_err,
                        rel_vel_m_s=float(np.linalg.norm(v_ee)),
                        yielding_to_obstacle=True,
                        reason="obstacle_yield_pause_place",
                        using_anygrasp=use_ag,
                    )
                # Graceful settled release when centered over the open container if a tall obstacle
                # flush against the container wall makes CBF-QP settle slightly above T_pl[2, 3].
                xy_pl_err = float(np.linalg.norm(T_pl[:2, 3] - p_ee[:2]))
                dz_above_pl = float(p_ee[2] - T_pl[2, 3])
                place_near_settled = (
                    xy_pl_err <= 0.030
                    and -0.025 <= dz_above_pl <= 0.065
                    and rot_err <= max(float(self.place_cfg.place_rot_tol_rad), 0.35)
                    and float(np.linalg.norm(v_ee)) <= 0.015
                )
                if place_near_settled:
                    if self._place_settled_start is None:
                        self._place_settled_start = now_s
                    place_settled_commit = (now_s - float(self._place_settled_start)) >= 0.65
                else:
                    self._place_settled_start = None
                    place_settled_commit = False

                if (
                    pos_err <= float(self.place_cfg.place_pos_tol_m)
                    and rot_err <= float(self.place_cfg.place_rot_tol_rad)
                ) or place_settled_commit:
                    self._place_settled_start = None
                    self.state = InterceptState.PLACE_RELEASE
                    self._place_release_start = now_s
                return InterceptCommand(
                    state=self.state,
                    T_des=T_pl.copy(),
                    v_ff=np.zeros(3),
                    omega_ff=np.zeros(3),
                    gripper_target_rad=self.robot_cfg.gripper_open_rad
                    if self.state == InterceptState.PLACE_RELEASE
                    else self.robot_cfg.gripper_close_rad,
                    lead_time_s=0.0,
                    target_pos_est=T_pl[:3, 3].copy(),
                    target_vel_est=np.zeros(3),
                    pos_error_m=pos_err,
                    rot_error_rad=rot_err,
                    rel_vel_m_s=float(np.linalg.norm(v_ee)),
                    yielding_to_obstacle=False,
                    reason="releasing_in_container"
                    if self.state == InterceptState.PLACE_RELEASE
                    else "descending_to_place",
                    using_anygrasp=use_ag,
                )

            if self.state == InterceptState.PLACE_RELEASE:
                assert self._place_release_start is not None
                pos_err = float(np.linalg.norm(T_pl[:3, 3] - p_ee))
                rot_err = float(np.linalg.norm(so3_log(T_pl[:3, :3] @ R_ee.T)))
                elapsed = now_s - self._place_release_start
                if elapsed >= float(self.place_cfg.release_wait_s):
                    if place_plan.retract_to_pre_place:
                        self.state = InterceptState.PLACE_RETRACT
                    else:
                        self._place_hold_pose = T_ready.copy()
                        self._place_completed = True
                        self.state = InterceptState.DONE
                return InterceptCommand(
                    state=self.state,
                    T_des=T_pl.copy(),
                    v_ff=np.zeros(3),
                    omega_ff=np.zeros(3),
                    gripper_target_rad=self.robot_cfg.gripper_open_rad,
                    lead_time_s=0.0,
                    target_pos_est=T_pl[:3, 3].copy(),
                    target_vel_est=np.zeros(3),
                    pos_error_m=pos_err,
                    rot_error_rad=rot_err,
                    rel_vel_m_s=float(np.linalg.norm(v_ee)),
                    yielding_to_obstacle=yielding_place,
                    reason="releasing_object",
                    using_anygrasp=use_ag,
                )

            # PLACE_RETRACT: lift straight up with open jaws before DONE / next cycle
            pos_err = float(np.linalg.norm(T_pre[:3, 3] - p_ee))
            rot_err = float(np.linalg.norm(so3_log(T_pre[:3, :3] @ R_ee.T)))
            if p_ee[2] >= T_pre[2, 3] - 0.020:
                self._place_hold_pose = T_ready.copy()
                self._place_completed = True
                self.state = InterceptState.DONE
            return InterceptCommand(
                state=self.state,
                T_des=T_pre.copy(),
                v_ff=np.zeros(3),
                omega_ff=np.zeros(3),
                gripper_target_rad=self.robot_cfg.gripper_open_rad,
                lead_time_s=0.0,
                target_pos_est=T_pre[:3, 3].copy(),
                target_vel_est=np.zeros(3),
                pos_error_m=pos_err,
                rot_error_rad=rot_err,
                rel_vel_m_s=float(np.linalg.norm(v_ee)),
                yielding_to_obstacle=yielding_place,
                reason="retracting_after_place",
                using_anygrasp=use_ag,
            )

        # Check EKF readiness and target freshness for SEARCH / TRACK / MATCH / CLOSE
        if not ekf.initialized:
            return InterceptCommand(
                state=InterceptState.SEARCH,
                T_des=T_ready.copy(),
                v_ff=np.zeros(3),
                omega_ff=np.zeros(3),
                gripper_target_rad=self.robot_cfg.gripper_open_rad,
                lead_time_s=0.0,
                target_pos_est=None,
                target_vel_est=np.zeros(3),
                pos_error_m=float(np.linalg.norm(T_ready[:3, 3] - p_ee)),
                rot_error_rad=float(np.linalg.norm(so3_log(T_ready[:3, :3] @ R_ee.T))),
                rel_vel_m_s=float(np.linalg.norm(v_ee)),
                yielding_to_obstacle=False,
                reason="waiting_for_target",
                using_anygrasp=False,
            )

        ekf_state = ekf.get_state()
        if ekf_state.update_count > self._last_seen_update_count:
            self._last_seen_update_count = ekf_state.update_count
            self._last_seen_dist_m = float(np.linalg.norm(ekf_state.p - p_ee))

        age = (now_s - ekf.last_update_time) if ekf.last_update_time is not None else 0.0
        # Allow smooth SE(3) EKF open-loop coasting through Eye-in-Hand close-range FOV exit
        # during unobstructed final approach / insertion; NEVER abort once jaws are closing!
        close_dist_m = float(np.linalg.norm(ekf_state.p - p_ee))
        ag_stationary = False
        if use_ag:
            ag_stationary = grasp_plan.is_target_stationary(ekf_state.T, obj_vel_base=ekf_state.v)
            T_g_chk, _ = grasp_plan.compute_dynamic_poses(
                ekf_state.T,
                self.cfg.target_workspace_min_m,
                self.cfg.target_workspace_max_m,
                min_grasp_z_m,
                obj_vel_base=ekf_state.v,
            )
            close_dist_m = min(close_dist_m, float(np.linalg.norm(T_g_chk[:3, 3] - p_ee)))
        in_close_range = (
            (
                self.state in (InterceptState.VELOCITY_MATCH, InterceptState.GRASP_CLOSE)
                or (
                    use_ag
                    and self.state == InterceptState.TRACK_APPROACH
                    and (ag_stationary or self._last_seen_dist_m <= 0.185)
                )
            )
            and close_dist_m < (0.22 if (use_ag and ag_stationary) else (0.185 if use_ag else 0.155))
            and target_corridor_clear
            and min_obstacle_clearance_m >= 0.035
        )
        # Latch close-range commitment once entered so a single-tick clearance dip, brief
        # hand-yield pause, or detour->pregrasp transition NEVER instantaneously collapses
        # effective_timeout from 4.0 s down to 1.20 s and fires a spurious target_lost abort!
        if self.state == InterceptState.SEARCH:
            self._close_range_committed = False
            self._grasp_hold_pose = None
        elif self.state in (InterceptState.VELOCITY_MATCH, InterceptState.GRASP_CLOSE):
            self._close_range_committed = True
        elif (
            use_ag
            and self.state == InterceptState.TRACK_APPROACH
            and ekf_state.update_count >= max(self.cfg.min_ekf_updates, 8)
            and close_dist_m < 0.22
            and (ag_stationary or self._last_seen_dist_m <= 0.185)
        ):
            self._close_range_committed = True

        effective_timeout = (
            max(self.cfg.target_lost_timeout_s, 4.0)
            if (
                in_close_range
                or self._close_range_committed
                or self.state == InterceptState.VELOCITY_MATCH
            )
            else self.cfg.target_lost_timeout_s
        )
        # Allow completing an active collision-free detour around a static obstacle even if the
        # obstacle temporarily occludes the Eye-in-Hand camera while arcing around/over it.
        if (
            detour_active
            and self.state == InterceptState.TRACK_APPROACH
            and ekf_state.update_count >= self.cfg.min_ekf_updates
            and (use_ag or float(np.linalg.norm(ekf_state.v)) < 0.06)
        ):
            effective_timeout = max(effective_timeout, 3.5)
        if (
            self.state not in (InterceptState.SEARCH, InterceptState.GRASP_CLOSE)
            and age > effective_timeout
        ):
            self.state = InterceptState.ABORTED
            self._abort_reason = f"target_lost_{age:.2f}s"
            return self.step(
                now_s,
                T_ee,
                v_ee,
                ekf,
                min_obstacle_clearance_m,
                T_ready,
                grasp_plan=grasp_plan,
                hold_at_pregrasp=hold_at_pregrasp,
                gripper_grasp_done=gripper_grasp_done,
                min_grasp_z_m=min_grasp_z_m,
            )

        # Target acquisition gate in SEARCH
        if self.state == InterceptState.SEARCH:
            in_ws = self._in_workspace(ekf_state.p) or (
                use_ag and self._in_workspace(grasp_plan.T_grasp_base[:3, 3])
            )
            ekf_ready = (
                ekf_state.update_count >= self.cfg.min_ekf_updates
                and ekf_state.pos_std <= self.cfg.max_init_pos_std_m
            )
            if ekf_ready and in_ws:
                self.state = InterceptState.TRACK_APPROACH
            else:
                return InterceptCommand(
                    state=InterceptState.SEARCH,
                    T_des=T_ready.copy(),
                    v_ff=np.zeros(3),
                    omega_ff=np.zeros(3),
                    gripper_target_rad=open_rad,
                    lead_time_s=0.0,
                    target_pos_est=ekf_state.p.copy(),
                    target_vel_est=ekf_state.v.copy(),
                    pos_error_m=float(np.linalg.norm(T_ready[:3, 3] - p_ee)),
                    rot_error_rad=float(np.linalg.norm(so3_log(T_ready[:3, :3] @ R_ee.T))),
                    rel_vel_m_s=float(np.linalg.norm(v_ee)),
                    yielding_to_obstacle=False,
                    reason=("target_out_of_workspace" if (ekf_ready and not in_ws) else "converging_ekf"),
                    using_anygrasp=use_ag,
                )

        # Compute lead time and predicted target pose/velocity
        dist_now = float(np.linalg.norm(ekf_state.p - p_ee))
        if self.enable_prediction:
            if self.state == InterceptState.TRACK_APPROACH:
                tau = float(
                    np.clip(
                        dist_now / max(0.05, self.cfg.approach_speed_m_s),
                        self.cfg.min_lead_time_s,
                        self.cfg.max_lead_time_s,
                    )
                )
            else:
                # Short lookahead to compensate control/vision latency during final match & grasp
                tau = float(self.cfg.min_lead_time_s)
            T_pred, v_pred, omega_pred, _ = ekf.predict_pose(tau, use_decay=True)
            v_ff = v_pred.copy()
            # Track yaw angular rate only so pitch remains stable
            omega_ff = np.array([0.0, 0.0, float(omega_pred[2])], dtype=np.float64)
        else:
            tau = 0.0
            T_pred = ekf_state.T
            v_pred = np.zeros(3, dtype=np.float64)
            v_ff = np.zeros(3, dtype=np.float64)
            omega_ff = np.zeros(3, dtype=np.float64)

        p_obj_pred = T_pred[:3, 3].copy()
        R_obj_pred = T_pred[:3, :3].copy()

        # Compute desired pregrasp & grasp SE(3) poses (AnyGrasp 6D vs fallback top-angled pose)
        if use_ag:
            ag_alpha = grasp_plan.motion_blend_alpha(ekf_state.T, obj_vel_base=ekf_state.v)
            T_grasp_des, T_pregrasp_des = grasp_plan.compute_dynamic_poses(
                T_pred,
                self.cfg.target_workspace_min_m,
                self.cfg.target_workspace_max_m,
                min_grasp_z_m,
                obj_vel_base=ekf_state.v,
            )
            T_grasp_now, T_pregrasp_now = grasp_plan.compute_dynamic_poses(
                ekf_state.T,
                self.cfg.target_workspace_min_m,
                self.cfg.target_workspace_max_m,
                min_grasp_z_m,
                obj_vel_base=ekf_state.v,
            )
            # Smoothly attenuate EKF velocity feedforward within stationary lock deadband
            v_ff = ag_alpha * v_ff
            omega_ff = ag_alpha * omega_ff
            p_grasp_now = T_grasp_now[:3, 3]
            R_grasp_now = T_grasp_now[:3, :3]
        else:
            # Clamp desired XY/Z into reachable workspace envelope
            p_obj_clamped = np.clip(
                p_obj_pred, self.cfg.target_workspace_min_m, self.cfg.target_workspace_max_m
            )
            az = (
                float(np.arctan2(p_obj_clamped[1], p_obj_clamped[0]))
                if (p_obj_clamped[0] ** 2 + p_obj_clamped[1] ** 2) > 1e-6
                else 0.0
            )
            R_des_raw = compute_grasp_orientation(
                R_obj_pred,
                pitch_rad=self.cfg.grasp_pitch_rad,
                prev_yaw=self._prev_grasp_yaw,
                target_pos_base=p_obj_clamped,
            )
            # Extract local +X wrist roll from R_des_raw = Rz(az) @ Ry(pitch) @ Rx(roll)
            R_local = (_rot_z(az) @ _rot_y(self.cfg.grasp_pitch_rad)).T @ R_des_raw
            des_roll = float(np.arctan2(R_local[2, 1], R_local[1, 1]))
            if self._prev_grasp_yaw is None:
                smooth_roll = des_roll
            else:
                smooth_roll = float(
                    self._prev_grasp_yaw + 0.25 * _wrap_pi(des_roll - self._prev_grasp_yaw)
                )
            self._prev_grasp_yaw = smooth_roll
            R_des = _rot_z(az) @ _rot_y(self.cfg.grasp_pitch_rad) @ _rot_x(smooth_roll)

            T_pregrasp_des = se3_from_rp(
                R_des, p_obj_clamped + np.array([0.0, 0.0, self.cfg.pregrasp_z_offset_m])
            )
            T_grasp_des = se3_from_rp(
                R_des, p_obj_clamped + np.array([0.0, 0.0, self.cfg.grasp_z_offset_m])
            )
            p_now_clamped = np.clip(
                ekf_state.p, self.cfg.target_workspace_min_m, self.cfg.target_workspace_max_m
            )
            p_grasp_now = p_now_clamped + np.array([0.0, 0.0, self.cfg.grasp_z_offset_m])
            R_grasp_now = compute_grasp_orientation(
                ekf_state.R,
                pitch_rad=self.cfg.grasp_pitch_rad,
                prev_yaw=self._prev_grasp_yaw,
                target_pos_base=p_now_clamped,
            )
            T_pregrasp_now = se3_from_rp(
                R_grasp_now, p_now_clamped + np.array([0.0, 0.0, self.cfg.pregrasp_z_offset_m])
            )

        true_pos_err = float(np.linalg.norm(p_grasp_now - p_ee))
        true_rot_err = float(np.linalg.norm(so3_log(R_grasp_now @ R_ee.T)))
        rel_vel = float(np.linalg.norm(v_ee - ekf_state.v))

        yielding = (min_obstacle_clearance_m < self.cfg.yield_clearance_m) or (
            not target_corridor_clear
        )

        if self.state == InterceptState.TRACK_APPROACH:
            # Hold steady at overhead T_ready while waiting for initial AnyGrasp 6D synthesis
            # or visual container verification — NEVER dive blindly down to z=0.11m before the
            # overhead plan is ready (which blurs depth fusion and loses target/container FOV!).
            if hold_at_pregrasp:
                return InterceptCommand(
                    state=self.state,
                    T_des=T_ready.copy(),
                    v_ff=np.zeros(3),
                    omega_ff=np.zeros(3),
                    gripper_target_rad=open_rad,
                    lead_time_s=0.0,
                    target_pos_est=ekf_state.p.copy(),
                    target_vel_est=ekf_state.v.copy(),
                    pos_error_m=true_pos_err,
                    rot_error_rad=true_rot_err,
                    rel_vel_m_s=rel_vel,
                    yielding_to_obstacle=yielding,
                    reason="awaiting_overhead_plan",
                    using_anygrasp=use_ag,
                )

            # Commit TRACK_APPROACH -> VELOCITY_MATCH on a fresh sighting (<=0.35s), OR if the
            # target naturally exited the Eye-in-Hand FOV / touched the lower gripper-finger
            # occlusion band (<=18.5 cm) on a hand-free corridor after solid EKF lock (note:
            # planner_clearance_m reports raw clearance for moving hands & grazes, while safely
            # CBF-cleared stationary tabletop obstacles report >= 0.120 m).
            fov_exit_coast_ok = (
                (
                    self._last_seen_dist_m <= 0.185
                    or (use_ag and ag_stationary and close_dist_m <= 0.22)
                )
                and ekf_state.update_count >= max(self.cfg.min_ekf_updates, 8)
                and not yielding
                and target_corridor_clear
                and min_obstacle_clearance_m >= max(self.cfg.yield_clearance_m, 0.115)
            )
            slow_ag_coast = use_ag and float(np.linalg.norm(ekf_state.v)) < 0.06
            max_commit_age = (
                (2.5 if (use_ag and ag_stationary) else (2.0 if slow_ag_coast else 1.15))
                if fov_exit_coast_ok
                else 0.35
            )
            if use_ag:
                pre_pos_err = float(np.linalg.norm(T_pregrasp_now[:3, 3] - p_ee))
                pre_rot_err = float(np.linalg.norm(so3_log(T_pregrasp_now[:3, :3] @ R_ee.T)))
                aligned_for_insert = (
                    pre_pos_err <= max(self.cfg.xy_align_tol_m, 0.048)
                    and pre_rot_err <= 0.35
                )
            else:
                xy_err = float(np.linalg.norm(T_pregrasp_des[:2, 3] - p_ee[:2]))
                aligned_for_insert = xy_err <= self.cfg.xy_align_tol_m

            if aligned_for_insert and not yielding and age <= max_commit_age:
                self.state = InterceptState.VELOCITY_MATCH
                self._vm_settled_start = None

            reason = "yielding" if yielding else (
                "approaching_anygrasp_pregrasp" if use_ag else "approaching_lead_pose"
            )
            return InterceptCommand(
                state=self.state,
                T_des=T_pregrasp_des,
                v_ff=v_ff,
                omega_ff=omega_ff,
                gripper_target_rad=open_rad,
                lead_time_s=tau,
                target_pos_est=ekf_state.p.copy(),
                target_vel_est=ekf_state.v.copy(),
                pos_error_m=true_pos_err,
                rot_error_rad=true_rot_err,
                rel_vel_m_s=rel_vel,
                yielding_to_obstacle=yielding,
                reason=reason,
                using_anygrasp=use_ag,
            )

        if self.state == InterceptState.VELOCITY_MATCH:
            if yielding:
                self._vm_settled_start = None
                # Pause descent while an obstacle intrudes into the approach corridor
                return InterceptCommand(
                    state=self.state,
                    T_des=T_pregrasp_des,
                    v_ff=v_ff,
                    omega_ff=omega_ff,
                    gripper_target_rad=open_rad,
                    lead_time_s=tau,
                    target_pos_est=ekf_state.p.copy(),
                    target_vel_est=ekf_state.v.copy(),
                    pos_error_m=true_pos_err,
                    rot_error_rad=true_rot_err,
                    rel_vel_m_s=rel_vel,
                    yielding_to_obstacle=True,
                    reason="obstacle_yield_pause_descent",
                    using_anygrasp=use_ag,
                )

            rot_tol = max(self.cfg.grasp_rot_tol_rad, 0.25) if use_ag else self.cfg.grasp_rot_tol_rad
            # When AnyGrasp pushes +20mm deep along tool +X (`insertion_depth_m`), a nearby static
            # obstacle held gently at 16mm CBF equilibrium can settle the fingertips ~18-26mm from
            # the deep insertion point while already straddling the toy cleanly between wide-open jaws.
            xy_grasp_err = float(np.linalg.norm(p_grasp_now[:2] - p_ee[:2]))
            wide_jaws = use_ag and float(grasp_plan.width_m) >= 0.065
            settled_xy_tol = 0.026 if wide_jaws else 0.022
            settled_pos_tol = max(self.cfg.grasp_pos_tol_m, 0.030 if wide_jaws else 0.028)
            near_settled = (
                use_ag
                and xy_grasp_err <= settled_xy_tol
                and true_pos_err <= settled_pos_tol
                and true_rot_err <= max(rot_tol, 0.30)
                and rel_vel <= 0.025
                and target_corridor_clear
                and min_obstacle_clearance_m >= self.cfg.grasp_min_clearance_m
            )
            if near_settled:
                if self._vm_settled_start is None:
                    self._vm_settled_start = now_s
                settled_commit = (now_s - float(self._vm_settled_start)) >= 0.45
            else:
                self._vm_settled_start = None
                settled_commit = False

            exact_grasp_ok = (
                true_pos_err <= self.cfg.grasp_pos_tol_m
                and true_rot_err <= rot_tol
                and rel_vel <= self.cfg.grasp_vel_tol_m_s
                and target_corridor_clear
                and min_obstacle_clearance_m >= self.cfg.grasp_min_clearance_m
            )
            can_grasp = exact_grasp_ok or settled_commit
            if can_grasp:
                self._vm_settled_start = None
                self.state = InterceptState.GRASP_CLOSE
                self._grasp_close_start = now_s
                self._grasp_trigger_time = now_s
                self._grasp_trigger_pos_err = true_pos_err
                self._grasp_trigger_rel_vel = rel_vel
                # If CBF-QP gently held the arm at a safe equilibrium around a stationary target,
                # freeze T_des at T_ee during jaw closing so MIT gravity compliance does not creep
                # deeper toward the neighboring obstacle and trigger false link6 static-graze aborts!
                self._grasp_hold_pose = (
                    T_ee.copy()
                    if (settled_commit and not exact_grasp_ok and use_ag and ag_stationary)
                    else None
                )

            T_cmd_vm = (
                self._grasp_hold_pose.copy()
                if (self.state == InterceptState.GRASP_CLOSE and self._grasp_hold_pose is not None)
                else T_grasp_des
            )
            return InterceptCommand(
                state=self.state,
                T_des=T_cmd_vm,
                v_ff=(
                    np.zeros(3)
                    if (self.state == InterceptState.GRASP_CLOSE and self._grasp_hold_pose is not None)
                    else v_ff
                ),
                omega_ff=(
                    np.zeros(3)
                    if (self.state == InterceptState.GRASP_CLOSE and self._grasp_hold_pose is not None)
                    else omega_ff
                ),
                gripper_target_rad=self.robot_cfg.gripper_close_rad
                if self.state == InterceptState.GRASP_CLOSE
                else open_rad,
                lead_time_s=tau,
                target_pos_est=ekf_state.p.copy(),
                target_vel_est=ekf_state.v.copy(),
                pos_error_m=true_pos_err,
                rot_error_rad=true_rot_err,
                rel_vel_m_s=rel_vel,
                yielding_to_obstacle=False,
                reason="closing_jaws"
                if self.state == InterceptState.GRASP_CLOSE
                else ("inserting_along_anygrasp_axis" if use_ag else "velocity_matching"),
                using_anygrasp=use_ag,
            )

        # GRASP_CLOSE: keep matching target velocity while parallel jaws force-close & tighten
        assert self._grasp_close_start is not None
        elapsed = now_s - self._grasp_close_start
        if gripper_grasp_done is not None:
            close_done = bool(gripper_grasp_done) or (
                elapsed >= float(self.robot_cfg.gripper_force_close_timeout_s)
            )
        else:
            close_done = elapsed >= self.cfg.grasp_close_duration_s

        if close_done:
            self._grasp_hold_pose = None
            if use_ag:
                retreat_dist = max(float(grasp_plan.retreat_offset_m), 0.10)
                p_retreat = p_ee - R_ee[:, 0] * retreat_dist
                p_retreat[0] = float(
                    np.clip(
                        p_retreat[0],
                        self.cfg.target_workspace_min_m[0] - 0.04,
                        self.cfg.target_workspace_max_m[0] + 0.04,
                    )
                )
                p_retreat[1] = float(
                    np.clip(
                        p_retreat[1],
                        self.cfg.target_workspace_min_m[1] - 0.04,
                        self.cfg.target_workspace_max_m[1] + 0.04,
                    )
                )
                p_retreat[2] = float(
                    min(0.24, max(p_retreat[2], p_ee[2] + min(self.cfg.retreat_height_m, 0.12)))
                )
                # Gently relax wrist pitch 45% toward ready_q orientation so J4 stays far from -1.57 limit
                R_retreat = R_ee @ so3_exp(0.45 * so3_log(R_ee.T @ T_ready[:3, :3]))
            else:
                p_retreat = p_ee.copy()
                p_retreat[2] = min(0.26, p_retreat[2] + self.cfg.retreat_height_m)
                R_retreat = R_ee @ so3_exp(0.35 * so3_log(R_ee.T @ T_ready[:3, :3]))
            self._retreat_pose = se3_from_rp(R_retreat, p_retreat)
            self.state = InterceptState.RETREAT

        use_hold_gc = self._grasp_hold_pose is not None and (not use_ag or ag_stationary)
        return InterceptCommand(
            state=self.state,
            T_des=(self._grasp_hold_pose.copy() if use_hold_gc else T_grasp_des),
            v_ff=(np.zeros(3) if use_hold_gc else v_ff),
            omega_ff=(np.zeros(3) if use_hold_gc else omega_ff),
            gripper_target_rad=self.robot_cfg.gripper_close_rad,
            lead_time_s=tau,
            target_pos_est=ekf_state.p.copy(),
            target_vel_est=ekf_state.v.copy(),
            pos_error_m=true_pos_err,
            rot_error_rad=true_rot_err,
            rel_vel_m_s=rel_vel,
            yielding_to_obstacle=yielding,
            reason="force_closing_jaws" if gripper_grasp_done is not None else "tracking_during_grasp_close",
            using_anygrasp=use_ag,
        )

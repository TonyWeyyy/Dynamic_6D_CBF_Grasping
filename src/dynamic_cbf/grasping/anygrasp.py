"""Asynchronous AnyGrasp 6D collision-checked grasp planner for dynamic CBF-QP control.

Ported from `rebot_grasp`'s proven AnyGrasp + reBotArm TCP pipeline and extended for
dynamic moving-target grasping:
  - Runs AnyGrasp (`gsnet.create_detector`, collision_detection=True) with target
    mask/ROI region steering and downward approach steering on a dedicated background
    daemon thread so the 100 Hz CBF-QP / 500 Hz CAN motor loops never stall.
  - Converts GraspNet/AnyGrasp camera-frame poses into canonicalized reBotArm TCP
    poses with `+insertion_depth_m` along tool `+X` and `-pregrasp_offset_m` /
    `-retreat_offset_m` along tool `-X`.
  - Validates base-frame geometry (width, downward tilt <= 45 deg, floor z >= min_base_z,
    workspace bounds, proximity to EKF-tracked target) and thread-safe chained Pinocchio
    IK (`pregrasp -> grasp -> retreat`), ranking top feasible candidates by composite
    `score - w_tilt * (tilt / 90) - w_travel * travel`.
  - Attaches the selected 6D grasp rigidly to the EKF-tracked object frame via
    `T_grasp_in_obj = inv(T_obj2base_snap) @ T_grasp_base` so moving/rotating targets
    carry the collision-checked 6D grasp pose continuously at 100 Hz.
  - Gracefully degrades when CUDA or the machine's AnyGrasp license is unavailable,
    allowing the runner to keep hand-eye compensation + 3-stage force-tightening active.
"""

from __future__ import annotations

import sys
import threading
import time
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pinocchio as pin

from ..avoidance.cbf_qp import ArmKinematics
from ..config import AnyGraspConfig, RobotConfig
from ..perception.se3_ekf import se3_from_rp, se3_inv

_ROT_X_PI = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

_PIXEL_GRID_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


# ---------------------------------------------------------------------------
# Exact rebot_grasp SE(3) & Gripper Geometry Helpers
# ---------------------------------------------------------------------------


def _nearest_rotation_matrix(R: np.ndarray) -> np.ndarray:
    """Project a near-rotation matrix onto SO(3)."""
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"rotation matrix must be (3, 3), got {R.shape}")
    if not np.all(np.isfinite(R)):
        raise ValueError("rotation matrix contains non-finite values")
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0.0:
        U[:, -1] *= -1.0
        R_ortho = U @ Vt
    return R_ortho.astype(np.float64)


def rotation_matrix_to_euler_zyx(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to intrinsic ZYX Euler angles [roll, pitch, yaw]."""
    R = _nearest_rotation_matrix(R)
    sy = float(np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    if sy > 1e-6:
        rx = float(np.arctan2(R[2, 1], R[2, 2]))
        ry = float(np.arctan2(-R[2, 0], sy))
        rz = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        rx = float(np.arctan2(-R[1, 2], R[1, 1]))
        ry = float(np.arctan2(-R[2, 0], sy))
        rz = 0.0
    return np.array([rx, ry, rz], dtype=np.float64)


def graspnet_rotation_to_rebot_tcp_rotation(grasp_rotation: np.ndarray) -> np.ndarray:
    """Convert a GraspNet/AnyGrasp rotation matrix to reBotArm TCP rotation.

    Both GraspNet/AnyGrasp and reBotArm TCP use:
      - +X: tool-forward / approach direction pointing INTO the object
      - +Y: parallel gripper opening direction
      - +Z: right-handed completion (X x Y)
    """
    R = np.asarray(grasp_rotation, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"grasp_rotation must be (3, 3), got {R.shape}")
    return _nearest_rotation_matrix(
        np.column_stack([R[:, 0], R[:, 1], np.cross(R[:, 0], R[:, 1])])
    )


def canonicalize_parallel_gripper_tcp_rotation(
    R: np.ndarray,
    ref_R: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Choose the stable branch between `R` and `R @ Rx(pi)` for a symmetric parallel jaw.

    When `ref_R` is None, picks the branch with smaller |roll| (exact `rebot_grasp` rule).
    When `ref_R` is provided (during dynamic replanning), picks the branch closest to
    `ref_R` to prevent 180-deg wrist flips mid-approach.
    """
    R = _nearest_rotation_matrix(R)
    alt = R @ _ROT_X_PI
    if ref_R is not None:
        ref = np.asarray(ref_R, dtype=np.float64).reshape(3, 3)
        sim_r = float(np.trace(R.T @ ref))
        sim_alt = float(np.trace(alt.T @ ref))
        return alt if sim_alt > sim_r else R

    roll = float(rotation_matrix_to_euler_zyx(R)[0])
    alt_roll = float(rotation_matrix_to_euler_zyx(alt)[0])
    return alt if abs(alt_roll) < abs(roll) else R


def offset_along_tool_x(T: np.ndarray, offset_m: float) -> np.ndarray:
    """Shift pose T by `-offset_m` along its local +X approach axis.

    Matches `rebot_grasp.utils.transforms._offset_along_tool_x`:
      - Positive `pregrasp_offset_m` backs off along `-X` (away from object).
      - Negative `-insertion_depth_m` pushes forward along `+X` (into object).
    """
    T_out = np.asarray(T, dtype=np.float64).copy()
    T_out[:3, 3] = T_out[:3, 3] - T_out[:3, 0] * float(offset_m)
    return T_out


def fuse_depth_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Fast vectorized non-zero depth median fusion over 1-5 frames (matches rebot_grasp).

    Eliminates single-frame Orbbec Gemini 2 stereo holes and speckle spikes before
    running AnyGrasp 6D synthesis.
    """
    valid_frames = [np.asarray(f) for f in frames if f is not None and np.asarray(f).size > 0]
    if not valid_frames:
        raise ValueError("fuse_depth_frames requires at least one depth frame")
    if len(valid_frames) == 1:
        return valid_frames[0].copy()

    stack = np.stack(valid_frames, axis=0).astype(np.float32)
    nonzero = stack > 0.0
    any_valid = np.any(nonzero, axis=0)
    if not np.any(any_valid):
        return np.zeros_like(valid_frames[0])

    # Fast exact non-zero median for 2-3 frames without slow np.nanmedian warnings
    if stack.shape[0] == 2:
        a, b = stack[0], stack[1]
        out = np.where((a > 0) & (b > 0), 0.5 * (a + b), np.where(a > 0, a, b))
        return np.rint(out).astype(valid_frames[0].dtype)
    if stack.shape[0] == 3:
        a, b, c = stack[0], stack[1], stack[2]
        cnt = nonzero.sum(axis=0)
        # 3 valid -> median = sum - min - max; 2 valid -> mean of the 2; 1 valid -> that value
        s3 = a + b + c
        mn3 = np.minimum(np.minimum(a, b), c)
        mx3 = np.maximum(np.maximum(a, b), c)
        med3 = s3 - mn3 - mx3
        out = np.where(cnt == 3, med3, np.where(cnt == 2, 0.5 * s3, s3))
        return np.rint(out).astype(valid_frames[0].dtype)

    masked = np.where(nonzero, stack, np.nan)
    out = np.zeros(valid_frames[0].shape, dtype=np.float32)
    out[any_valid] = np.nanmedian(masked[:, any_valid], axis=0)
    return np.rint(out).astype(valid_frames[0].dtype)


def width_to_gripper_open_rad(
    width_m: float,
    robot_cfg: RobotConfig,
    clearance_m: float = 0.030,
) -> float:
    """Map predicted grasp width (m) + clearance into B601-RS gripper open angle (rad)."""
    max_w = max(0.02, float(robot_cfg.gripper_max_width_m))
    angle_open = abs(float(robot_cfg.gripper_angle_open_rad))
    desired_w = float(np.clip(float(width_m) + float(clearance_m), 0.035, max_w))
    frac = float(np.clip(desired_w / max_w, 0.35, 0.98))
    return float(frac * angle_open)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class AnyGraspCandidate:
    """Normalized camera-frame 6D grasp candidate produced by AnyGrasp (or mock)."""

    score: float
    width_m: float
    height_m: float
    depth_m: float
    translation_cam: np.ndarray  # (3,)
    rotation_cam: np.ndarray  # (3, 3)


def _rot_z(yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _world_z_delta_yaw(R_snap: np.ndarray, R_now: np.ndarray) -> float:
    """Singularity-free world-Z yaw delta from R_snap to R_now (exact for ANY OBB axis order).

    Unlike `atan2(R[1, 0], R[0, 0])` — which suffers catastrophic ±180 deg gimbal noise
    whenever a mesh OBB's local X-axis points vertically (e.g. shortest axis = height) —
    projecting `R_rel = R_now @ R_snap.T` onto SO(2) around world Z is globally smooth,
    exact for all 3D orientations, and immune to small pitch/roll estimation noise.
    """
    R_s = np.asarray(R_snap, dtype=np.float64).reshape(3, 3)
    R_n = np.asarray(R_now, dtype=np.float64).reshape(3, 3)
    R_rel = R_n @ R_s.T
    # Ignore impossible >60 deg upside-down pitch/roll flip glitches on a tabletop object
    if float(R_rel[2, 2]) < 0.50:
        return 0.0
    return float(np.arctan2(R_rel[1, 0] - R_rel[0, 1], R_rel[0, 0] + R_rel[1, 1]))


@dataclass
class AnyGrasp6DPlan:
    """Validated base-frame 6D grasp plan rigidly attachable to a moving SE(3) target."""

    T_grasp_base: np.ndarray
    T_pregrasp_base: np.ndarray
    T_retreat_base: np.ndarray
    T_grasp_in_obj: Optional[np.ndarray]
    width_m: float
    score: float
    composite_score: float
    tilt_deg: float
    depth_m: float
    pregrasp_offset_m: float
    retreat_offset_m: float
    insertion_depth_m: float
    gripper_open_rad: float
    q_pregrasp: Optional[np.ndarray] = None
    q_grasp: Optional[np.ndarray] = None
    p_obj_snap: Optional[np.ndarray] = None
    R_obj_snap: Optional[np.ndarray] = None
    attach_mode: str = "se3"  # "xy_only" (yoloe_icp/icp) | "xy_yaw" (foundationpose tabletop) | "se3" (aruco)
    timestamp_s: float = 0.0
    source: str = "anygrasp"

    def motion_blend_alpha(
        self,
        T_obj_base: Optional[np.ndarray],
        obj_vel_base: Optional[np.ndarray] = None,
        deadband_m: Optional[float] = None,
    ) -> float:
        """Continuous [0, 1] blend weight between locked overhead grasp (0) and live transport (1).

        Eliminates the discontinuous step cliff at the deadband edge that otherwise causes
        self-excited back-and-forth wobbling when close-range partial-view centroids drift ~2.5 cm.
        """
        if T_obj_base is None or self.p_obj_snap is None:
            return 0.0
        p_now = np.asarray(T_obj_base[:3, 3], dtype=np.float64).reshape(3)
        speed_xy = (
            float(np.linalg.norm(np.asarray(obj_vel_base, dtype=np.float64).reshape(3)[:2]))
            if obj_vel_base is not None
            else 0.0
        )
        if self.attach_mode in ("xy_only", "xy_yaw"):
            d_lo = float(deadband_m) if deadband_m is not None else 0.028
            d_hi = max(d_lo + 0.022, 0.050)
            dp_xy = float(np.linalg.norm(p_now[:2] - self.p_obj_snap[:2]))
            u_pos = float(np.clip((dp_xy - d_lo) / max(1e-4, d_hi - d_lo), 0.0, 1.0))
            u_vel = float(np.clip((speed_xy - 0.030) / 0.030, 0.0, 1.0))
            u_yaw = 0.0
            if self.attach_mode == "xy_yaw" and self.R_obj_snap is not None:
                dyaw = abs(_world_z_delta_yaw(self.R_obj_snap, T_obj_base[:3, :3]))
                u_yaw = float(np.clip((dyaw - 0.20) / 0.18, 0.0, 1.0))
            u = max(u_pos, u_vel, u_yaw)
            return float(u * u * (3.0 - 2.0 * u))

        if self.is_target_stationary(T_obj_base, obj_vel_base=obj_vel_base, deadband_m=deadband_m):
            return 0.0
        return 1.0

    def is_target_stationary(
        self,
        T_obj_base: Optional[np.ndarray],
        obj_vel_base: Optional[np.ndarray] = None,
        deadband_m: Optional[float] = None,
    ) -> bool:
        """Return True when tracked target stays within stationary lock deadband of snapshot."""
        if T_obj_base is None or self.p_obj_snap is None:
            return True
        p_now = np.asarray(T_obj_base[:3, 3], dtype=np.float64).reshape(3)
        tol = (
            float(deadband_m)
            if deadband_m is not None
            else (0.028 if self.attach_mode in ("xy_only", "xy_yaw") else 0.012)
        )
        speed_xy = (
            float(np.linalg.norm(np.asarray(obj_vel_base, dtype=np.float64).reshape(3)[:2]))
            if obj_vel_base is not None
            else 0.0
        )
        if self.attach_mode == "xy_only":
            dp_xy = float(np.linalg.norm(p_now[:2] - self.p_obj_snap[:2]))
            return dp_xy < tol and speed_xy < 0.030

        if self.attach_mode == "xy_yaw":
            dp_xy = float(np.linalg.norm(p_now[:2] - self.p_obj_snap[:2]))
            yaw_small = True
            if self.R_obj_snap is not None:
                dyaw = abs(_world_z_delta_yaw(self.R_obj_snap, T_obj_base[:3, :3]))
                yaw_small = dyaw < 0.20
            return dp_xy < tol and yaw_small and speed_xy < 0.030

        dp = float(np.linalg.norm(p_now - self.p_obj_snap))
        rot_small = True
        if self.R_obj_snap is not None:
            tr = float(np.trace(self.R_obj_snap.T @ T_obj_base[:3, :3]))
            cos_ang = float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
            rot_small = float(np.arccos(cos_ang)) < 0.04
        return dp < tol and rot_small and speed_xy < 0.020

    def compute_dynamic_poses(
        self,
        T_obj_base: Optional[np.ndarray],
        ws_min: np.ndarray,
        ws_max: np.ndarray,
        min_z_m: float,
        *,
        obj_vel_base: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute current/predicted (T_grasp_base, T_pregrasp_base) for stationary or moving targets.

        - When stationary within deadband, locks to the clean overhead-verified AnyGrasp
          6D pose (zero partial-view drift or wrist spin).
        - `xy_only`: shifts smoothly in planar XY preserving AnyGrasp's metric Z & 6D R.
        - `xy_yaw` (FoundationPose tabletop): smoothly tracks planar XY translation AND
          singularity-free tabletop yaw rotation while preserving AnyGrasp's clean overhead Z & tilt.
        - `se3`: rigid full 6-DoF attachment via T_grasp_in_obj.
        """
        alpha = self.motion_blend_alpha(T_obj_base, obj_vel_base=obj_vel_base)
        if T_obj_base is None or alpha <= 1e-6:
            T_g = self.T_grasp_base.copy()
        elif self.attach_mode == "xy_only" and self.p_obj_snap is not None:
            T_g = self.T_grasp_base.copy()
            dp_xy = np.asarray(T_obj_base[:2, 3], dtype=np.float64) - self.p_obj_snap[:2]
            T_g[:2, 3] = T_g[:2, 3] + alpha * dp_xy
        elif self.attach_mode == "xy_yaw" and self.p_obj_snap is not None:
            T_g = self.T_grasp_base.copy()
            dp_xy = np.asarray(T_obj_base[:2, 3], dtype=np.float64) - self.p_obj_snap[:2]
            dyaw = (
                _world_z_delta_yaw(self.R_obj_snap, T_obj_base[:3, :3])
                if self.R_obj_snap is not None
                else 0.0
            )
            R_dy = _rot_z(alpha * dyaw)
            r_rel = self.T_grasp_base[:3, 3] - self.p_obj_snap
            p_rot = self.p_obj_snap + R_dy @ r_rel
            T_g[:2, 3] = p_rot[:2] + alpha * dp_xy
            T_g[2, 3] = float(self.T_grasp_base[2, 3])
            T_g[:3, :3] = canonicalize_parallel_gripper_tcp_rotation(
                R_dy @ self.T_grasp_base[:3, :3], ref_R=self.T_grasp_base[:3, :3]
            )
        elif self.T_grasp_in_obj is not None:
            T_g = np.asarray(T_obj_base, dtype=np.float64) @ self.T_grasp_in_obj
        else:
            T_g = self.T_grasp_base.copy()

        R_g = _nearest_rotation_matrix(T_g[:3, :3])
        # Guard against upside-down rotation drift from noisy object yaw estimates
        if float(R_g[2, 0]) > -0.25:
            R_g = self.T_grasp_base[:3, :3].copy()

        p_g = np.clip(T_g[:3, 3], ws_min, ws_max)
        p_g[2] = max(float(p_g[2]), float(min_z_m))
        T_grasp = se3_from_rp(R_g, p_g)

        T_pre = offset_along_tool_x(T_grasp, self.pregrasp_offset_m)
        p_pre = T_pre[:3, 3].copy()
        p_pre[0] = float(np.clip(p_pre[0], ws_min[0] - 0.05, ws_max[0] + 0.05))
        p_pre[1] = float(np.clip(p_pre[1], ws_min[1] - 0.05, ws_max[1] + 0.05))
        p_pre[2] = float(np.clip(p_pre[2], max(min_z_m + 0.04, ws_min[2]), max(ws_max[2], 0.40)))
        T_pregrasp = se3_from_rp(R_g, p_pre)
        return T_grasp, T_pregrasp


# ---------------------------------------------------------------------------
# Thread-Safe Chained Pinocchio IK Verification
# ---------------------------------------------------------------------------


def solve_pinocchio_ik(
    kin: ArmKinematics,
    T_target: np.ndarray,
    q_seed: np.ndarray,
    *,
    pin_data: Optional[Any] = None,
    max_iter: int = 160,
    pos_tol_m: float = 4e-3,
    rot_tol_rad: float = 0.025,
    damping: float = 1e-3,
    step_size: float = 0.65,
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Solve 6-DoF SE(3) damped-LS IK on Pinocchio without mutating `kin.data`."""
    data = pin_data if pin_data is not None else kin.model.createData()
    model = kin.model
    ee_fid = kin.ee_fid
    dof = kin.arm_dof

    T_des = np.asarray(T_target, dtype=np.float64).reshape(4, 4)
    oMdes = pin.SE3(T_des[:3, :3], T_des[:3, 3])
    q_cur = np.clip(
        np.asarray(q_seed, dtype=np.float64).reshape(dof).copy(),
        kin.q_lower,
        kin.q_upper,
    )
    q_full = np.zeros(model.nq, dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)
    lam2 = float(damping) ** 2

    best_err = float("inf")
    for _ in range(int(max_iter)):
        q_full[:dof] = q_cur
        pin.forwardKinematics(model, data, q_full)
        pin.updateFramePlacement(model, data, ee_fid)
        oMf = data.oMf[ee_fid]
        iMd = oMf.actInv(oMdes)
        err = pin.log6(iMd).vector
        pos_err = float(np.linalg.norm(err[:3]))
        rot_err = float(np.linalg.norm(err[3:6]))
        err_norm = float(np.linalg.norm(err))
        best_err = min(best_err, err_norm)
        if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
            return True, err_norm, q_cur.copy()

        J = np.asarray(
            pin.computeFrameJacobian(model, data, q_full, ee_fid, pin.ReferenceFrame.LOCAL)[
                :, :dof
            ],
            dtype=np.float64,
        )
        dq = J.T @ np.linalg.solve(J @ J.T + lam2 * eye6, err)
        dq_max = float(np.max(np.abs(dq)))
        if dq_max > 0.35:
            dq = dq * (0.35 / dq_max)
        q_next = np.clip(q_cur + float(step_size) * dq, kin.q_lower, kin.q_upper)
        if float(np.max(np.abs(q_next - q_cur))) < 1e-7:
            break
        q_cur = q_next

    return False, best_err, None


def solve_chained_pinocchio_ik(
    kin: ArmKinematics,
    poses_se3: Sequence[np.ndarray],
    q_seed: np.ndarray,
    *,
    pin_data: Optional[Any] = None,
    fallback_seed: Optional[np.ndarray] = None,
    max_step_jump_rad: float = 1.6,
) -> Tuple[bool, float, List[np.ndarray], float]:
    """Verify chained IK reachability (`pregrasp -> grasp -> retreat`) and travel cost."""
    data = pin_data if pin_data is not None else kin.model.createData()
    q_start = np.asarray(q_seed, dtype=np.float64).reshape(kin.arm_dof)

    seeds = [q_start]
    if fallback_seed is not None:
        q_fb = np.asarray(fallback_seed, dtype=np.float64).reshape(kin.arm_dof)
        if float(np.linalg.norm(q_fb - q_start)) > 0.05:
            seeds.append(q_fb)

    worst_err = float("inf")
    for seed_idx, initial_seed in enumerate(seeds):
        q_curr = initial_seed
        sols: List[np.ndarray] = []
        errs: List[float] = []
        ok_all = True
        for i, T_pose in enumerate(poses_se3):
            ok, err, q_sol = solve_pinocchio_ik(kin, T_pose, q_curr, pin_data=data)
            errs.append(err)
            if not ok or q_sol is None:
                ok_all = False
                break
            # Guard against huge configuration branch flips between consecutive poses
            if i > 0 and float(np.max(np.abs(q_sol - q_curr))) > float(max_step_jump_rad):
                ok_all = False
                break
            sols.append(q_sol)
            q_curr = q_sol
        if ok_all and len(sols) == len(poses_se3):
            travel = float(np.linalg.norm(sols[0] - q_start))
            for a, b in zip(sols[:-1], sols[1:]):
                travel += float(np.linalg.norm(b - a))
            return True, float(max(errs) if errs else 0.0), sols, travel
        if errs:
            worst_err = min(worst_err, float(max(errs)))
        if seed_idx == 0 and fallback_seed is None:
            break

    return False, worst_err, [], float("inf")


# ---------------------------------------------------------------------------
# Candidate Safety Filtering & Multi-Criteria Selection
# ---------------------------------------------------------------------------


def _evaluate_grasp_obstacle_clearance(
    kin: ArmKinematics,
    pin_data: Any,
    q_sols: Sequence[np.ndarray],
    obs_pts: Optional[np.ndarray],
    obs_point_radius_m: float = 0.015,
) -> float:
    """Return worst-case 2.5D surface clearance of ALL 12 arm/rail/jaw/camera spheres at q_sols."""
    if obs_pts is None or obs_pts.shape[0] == 0:
        return float("inf")
    q_full = np.zeros(kin.model.nq, dtype=np.float64)
    min_clr = float("inf")
    for q_s in q_sols[:2]:
        q_full[: kin.arm_dof] = q_s[: kin.arm_dof]
        pin.forwardKinematics(kin.model, pin_data, q_full)
        pin.updateFramePlacements(kin.model, pin_data)
        for spec, fid in zip(kin.control_points, kin._cp_fids):
            p_cp = np.asarray(pin_data.oMf[fid].act(spec.offset_local), dtype=np.float64)
            d_xy = np.hypot(p_cp[0] - obs_pts[:, 0], p_cp[1] - obs_pts[:, 1])
            dz = np.maximum(0.0, p_cp[2] - obs_pts[:, 2])
            d_25d = float(np.min(np.hypot(d_xy, dz)))
            clr = d_25d - (float(spec.radius_m) + float(obs_point_radius_m))
            if clr < min_clr:
                min_clr = clr
    return min_clr


def select_best_anygrasp_plan(
    candidates: Sequence[AnyGraspCandidate],
    T_cam2base: np.ndarray,
    kin: ArmKinematics,
    cfg: AnyGraspConfig,
    robot_cfg: RobotConfig,
    q_seed: np.ndarray,
    *,
    T_obj2base_snap: Optional[np.ndarray] = None,
    prev_R_grasp: Optional[np.ndarray] = None,
    pin_data: Optional[Any] = None,
    timestamp_s: float = 0.0,
    min_table_z_m: Optional[float] = None,
    max_grasp_z_m: Optional[float] = None,
    obstacle_points_base: Optional[np.ndarray] = None,
    attach_mode: str = "se3",
    source: str = "anygrasp",
) -> Tuple[Optional[AnyGrasp6DPlan], Dict[str, int]]:
    """Filter, safety-check, chained-IK verify, and select best 6D AnyGrasp plan."""
    T_c2b = np.asarray(T_cam2base, dtype=np.float64).reshape(4, 4)
    stats = {
        "total": len(candidates),
        "skipped_geom": 0,
        "skipped_target_dist": 0,
        "skipped_ik": 0,
        "feasible": 0,
    }
    if not candidates or not np.isfinite(T_c2b).all():
        return None, stats

    data = pin_data if pin_data is not None else kin.model.createData()
    sorted_cands = sorted(candidates, key=lambda c: float(c.score), reverse=True)

    max_w = min(float(cfg.max_gripper_width_m), float(robot_cfg.gripper_max_width_m))
    max_safe_w = max_w - float(cfg.width_margin_m)
    min_z = float(cfg.min_base_z_m)
    if min_table_z_m is not None:
        min_z = max(min_z, float(min_table_z_m))
    ws_min = np.asarray(cfg.base_workspace_min_m, dtype=np.float64).reshape(3)
    ws_max = np.asarray(cfg.base_workspace_max_m, dtype=np.float64).reshape(3)
    downward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    p_target_snap = (
        np.asarray(T_obj2base_snap[:3, 3], dtype=np.float64).reshape(3)
        if T_obj2base_snap is not None
        else None
    )

    obs_arr = (
        None
        if obstacle_points_base is None or np.asarray(obstacle_points_base).size == 0
        else np.asarray(obstacle_points_base, dtype=np.float64).reshape(-1, 3)
    )

    feasible: List[AnyGrasp6DPlan] = []
    feasible_clrs: List[float] = []
    best_obs_clr_seen = -float("inf")
    ik_checked = 0

    for cand in sorted_cands:
        if cfg.max_ik_candidates > 0 and ik_checked >= int(cfg.max_ik_candidates):
            break

        # 1. Validate score, width, and orthonormal rotation
        if float(cand.score) < float(cfg.score_threshold):
            stats["skipped_geom"] += 1
            continue
        if not (0.0 < float(cand.width_m) <= max_safe_w):
            stats["skipped_geom"] += 1
            continue
        R_cam = np.asarray(cand.rotation_cam, dtype=np.float64)
        p_cam = np.asarray(cand.translation_cam, dtype=np.float64).reshape(3)
        if (
            R_cam.shape != (3, 3)
            or not np.isfinite(R_cam).all()
            or not np.isfinite(p_cam).all()
            or not np.allclose(R_cam.T @ R_cam, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(R_cam), 1.0, atol=1e-3)
        ):
            stats["skipped_geom"] += 1
            continue

        # 2. Convert GraspNet camera pose -> canonicalized reBotArm TCP poses in base frame
        R_tcp_cam = graspnet_rotation_to_rebot_tcp_rotation(R_cam)
        T_grasp_cam = se3_from_rp(R_tcp_cam, p_cam)
        T_grasp_raw = T_c2b @ T_grasp_cam
        T_grasp_raw[:3, :3] = canonicalize_parallel_gripper_tcp_rotation(
            T_grasp_raw[:3, :3], ref_R=prev_R_grasp
        )

        # Apply +insertion_depth_m along tool +X and pregrasp/retreat along tool -X
        T_grasp = offset_along_tool_x(T_grasp_raw, -float(cfg.insertion_depth_m))
        T_pregrasp = offset_along_tool_x(T_grasp, float(cfg.pregrasp_offset_m))
        T_retreat = offset_along_tool_x(T_grasp, float(cfg.retreat_offset_m))

        # 3. Downward approach tilt guard (approach axis is tool +X)
        approach_base = T_grasp[:3, 0]
        approach_base = approach_base / max(float(np.linalg.norm(approach_base)), 1e-12)
        tilt_deg = float(
            np.rad2deg(np.arccos(np.clip(float(np.dot(approach_base, downward)), -1.0, 1.0)))
        )
        if tilt_deg > float(cfg.max_tilt_deg):
            stats["skipped_geom"] += 1
            continue

        # 4. Floor z and workspace bounds across center, tip, pregrasp, grasp, retreat
        tip_cam = p_cam + float(cand.depth_m) * R_cam[:, 0]
        tip_base = T_c2b[:3, :3] @ tip_cam + T_c2b[:3, 3]
        center_base = T_c2b[:3, :3] @ p_cam + T_c2b[:3, 3]
        check_pts = (
            T_pregrasp[:3, 3],
            T_grasp[:3, 3],
            T_retreat[:3, 3],
            tip_base,
            center_base,
        )
        if any(not np.isfinite(p).all() for p in check_pts):
            stats["skipped_geom"] += 1
            continue
        if any(float(p[2]) < min_z for p in (T_pregrasp[:3, 3], T_grasp[:3, 3], T_retreat[:3, 3], tip_base)):
            stats["skipped_geom"] += 1
            continue
        # Reject floating mid-air grasps (e.g. lingering hand above tabletop object)
        if max_grasp_z_m is not None and float(T_grasp[2, 3]) > float(max_grasp_z_m):
            stats["skipped_geom"] += 1
            continue
        if any(np.any(p < ws_min) or np.any(p > ws_max) for p in check_pts):
            stats["skipped_geom"] += 1
            continue

        # 5. Reject background grasps far from EKF-tracked target
        if p_target_snap is not None and float(cfg.max_target_dist_m) > 0.0:
            if float(np.linalg.norm(center_base - p_target_snap)) > float(cfg.max_target_dist_m):
                stats["skipped_target_dist"] += 1
                continue

        # 6. Chained Pinocchio IK verification: pregrasp -> grasp -> retreat
        # Check BOTH 180-deg symmetric parallel-jaw branches (R and R @ Rx(pi)) in actual
        # B601-RS joint space so Euler gimbal lock near top-down pitch NEVER picks a
        # -2.6 rad (-150 deg) upside-down J6 wrist twist when the +0.5 rad twin is identical!
        ik_checked += 1
        ok_ik, _err, sols, travel = solve_chained_pinocchio_ik(
            kin,
            (T_pregrasp, T_grasp, T_retreat),
            q_seed,
            pin_data=data,
            fallback_seed=robot_cfg.ready_q,
        )
        obs_clr_cur = (
            _evaluate_grasp_obstacle_clearance(kin, data, sols, obs_arr)
            if (ok_ik and len(sols) >= 2 and obs_arr is not None)
            else float("inf")
        )
        if prev_R_grasp is None:
            need_twin = (
                (not ok_ik)
                or (obs_clr_cur < 0.045)
                or (
                    len(sols) >= 2
                    and sols[1].size >= 6
                    and abs(float(sols[1][5]) - float(q_seed[5])) > 1.25
                )
            )
            if need_twin:
                R_flip = T_grasp[:3, :3] @ _ROT_X_PI
                T_g_alt = se3_from_rp(R_flip, T_grasp[:3, 3])
                T_pre_alt = se3_from_rp(R_flip, T_pregrasp[:3, 3])
                T_ret_alt = se3_from_rp(R_flip, T_retreat[:3, 3])
                ok_alt, _err_alt, sols_alt, travel_alt = solve_chained_pinocchio_ik(
                    kin,
                    (T_pre_alt, T_g_alt, T_ret_alt),
                    q_seed,
                    pin_data=data,
                    fallback_seed=robot_cfg.ready_q,
                )
                if ok_alt and len(sols_alt) >= 2:
                    obs_clr_alt = (
                        _evaluate_grasp_obstacle_clearance(kin, data, sols_alt, obs_arr)
                        if obs_arr is not None
                        else float("inf")
                    )
                    # Prefer 180-deg twin if original failed IK, or moves protruding Gemini 2 camera
                    # noticeably further from adjacent obstacle (+1.2cm) without forcing an extreme
                    # >1.70 rad (~97 deg) J6 wind-up, or avoids a large J6 wrist twist!
                    j6_cur_abs = abs(float(sols[1][5])) if (ok_ik and len(sols) >= 2 and sols[1].size >= 6) else 0.0
                    j6_alt_abs = abs(float(sols_alt[1][5])) if sols_alt[1].size >= 6 else 0.0
                    alt_extreme_j6 = (j6_alt_abs > 1.70) and (j6_cur_abs <= 1.55)
                    critical_obs_escape = (obs_clr_cur < 0.020) and (obs_clr_alt >= 0.036)
                    better_obs = (
                        obs_arr is not None
                        and (obs_clr_alt > obs_clr_cur + 0.012)
                        and ((not alt_extreme_j6) or critical_obs_escape)
                    )
                    worse_obs = obs_arr is not None and (obs_clr_alt < obs_clr_cur - 0.012)
                    better_j6 = (
                        (not worse_obs)
                        and abs(float(sols_alt[1][5]) - float(q_seed[5]))
                        < abs(float(sols[1][5]) - float(q_seed[5])) - 0.10
                    )
                    if (not ok_ik) or better_obs or better_j6:
                        ok_ik, sols, travel = ok_alt, sols_alt, travel_alt
                        T_grasp, T_pregrasp, T_retreat = T_g_alt, T_pre_alt, T_ret_alt
                        obs_clr_cur = obs_clr_alt

        if not ok_ik or len(sols) < 2:
            stats["skipped_ik"] += 1
            continue

        # Prefer kinematically comfortable & obstacle-clear grasps: reward score, penalize tilt,
        # travel, J5/J6 twist (strongly above 1.55 rad since parallel jaws are 180-deg symmetric!),
        # joint limits, AND 18.4cm gripper-rail / camera proximity to obstacles!
        min_jl_margin = min(
            float(np.min(np.minimum(q_s - kin.q_lower, kin.q_upper - q_s))) for q_s in sols
        )
        jl_penalty = 0.60 * max(0.0, 0.16 - min_jl_margin)
        j5_twist_penalty = 0.08 * abs(float(sols[1][4])) if sols[1].size >= 5 else 0.0
        j6_abs = abs(float(sols[1][5])) if sols[1].size >= 6 else 0.0
        j6_roll_penalty = 0.08 * j6_abs + 0.65 * max(0.0, j6_abs - 1.55)
        obs_penalty = 0.0
        if np.isfinite(obs_clr_cur) and obs_clr_cur < 0.052:
            obs_penalty = 8.0 * (0.052 - obs_clr_cur)
            if obs_clr_cur < 0.024:
                obs_penalty += 2.5 + 30.0 * (0.024 - obs_clr_cur)
        composite = (
            float(cand.score)
            - float(cfg.tilt_penalty_weight) * (tilt_deg / 90.0)
            - float(cfg.travel_penalty_weight) * float(travel)
            - jl_penalty
            - j5_twist_penalty
            - j6_roll_penalty
            - obs_penalty
        )
        T_grasp_in_obj = (
            se3_inv(np.asarray(T_obj2base_snap, dtype=np.float64)) @ T_grasp
            if T_obj2base_snap is not None
            else None
        )
        g_open = width_to_gripper_open_rad(
            float(cand.width_m), robot_cfg, clearance_m=float(cfg.width_clearance_m)
        )
        feasible.append(
            AnyGrasp6DPlan(
                T_grasp_base=T_grasp,
                T_pregrasp_base=T_pregrasp,
                T_retreat_base=T_retreat,
                T_grasp_in_obj=T_grasp_in_obj,
                width_m=float(cand.width_m),
                score=float(cand.score),
                composite_score=composite,
                tilt_deg=tilt_deg,
                depth_m=float(cand.depth_m),
                pregrasp_offset_m=float(cfg.pregrasp_offset_m),
                retreat_offset_m=float(cfg.retreat_offset_m),
                insertion_depth_m=float(cfg.insertion_depth_m),
                gripper_open_rad=g_open,
                q_pregrasp=sols[0].copy(),
                q_grasp=sols[1].copy(),
                p_obj_snap=(
                    np.asarray(T_obj2base_snap[:3, 3], dtype=np.float64).copy()
                    if T_obj2base_snap is not None
                    else None
                ),
                R_obj_snap=(
                    np.asarray(T_obj2base_snap[:3, :3], dtype=np.float64).copy()
                    if T_obj2base_snap is not None
                    else None
                ),
                attach_mode=str(attach_mode),
                timestamp_s=float(timestamp_s),
                source=source,
            )
        )
        feasible_clrs.append(float(obs_clr_cur))
        if np.isfinite(obs_clr_cur):
            best_obs_clr_seen = max(best_obs_clr_seen, float(obs_clr_cur))
        if len(feasible) >= max(1, int(cfg.feasible_pool_size)) and (
            obs_arr is None or best_obs_clr_seen >= 0.045
        ):
            break

    # Universal obstacle-aware gripper-rail re-orientation & away-lean synthesis:
    # If EVERY neural AnyGrasp candidate near an obstacle points the 18.4 cm gripper rail,
    # camera, or tilted wrist too close to the obstacle (< 48 mm 12-sphere clearance), test:
    #   1) Wrist-roll twists around existing approach axis (+X),
    #   2) Obstacle-away tilted orientations (-X leans wrist/rail/camera AWAY from nearest obstacle,
    #      while rail axis +-Y runs PARALLEL to the obstacle wall!),
    #   3) Straightened 10 deg radial top-down orientations.
    if feasible and obs_arr is not None and best_obs_clr_seen < 0.048:
        anchor = max(feasible, key=lambda p: float(p.score))
        p_g_anc = anchor.T_grasp_base[:3, 3].copy()
        R_anc = anchor.T_grasp_base[:3, :3].copy()
        rot_variants: List[Tuple[np.ndarray, float]] = []
        # 1) Wrist-roll twists around existing approach axis (+X)
        for deg in (-90.0, 90.0, -60.0, 60.0, -120.0, 120.0, -30.0, 30.0):
            rad = float(np.deg2rad(deg))
            c_r, s_r = float(np.cos(rad)), float(np.sin(rad))
            Rx = np.array([[1.0, 0.0, 0.0], [0.0, c_r, -s_r], [0.0, s_r, c_r]], dtype=np.float64)
            rot_variants.append((R_anc @ Rx, float(anchor.tilt_deg)))

        # 2) Kinematically natural radial + obstacle-away tilted grasps:
        #    B601-RS J2-J3-J4 planar pitch reaches naturally with slight radial outward tilt (+u_rad),
        #    while adding a sideways -u_away component tilts the 18.4 cm rail, camera, and link6 (-X)
        #    safely AWAY from the nearest obstacle while keeping the rail (+-Y) parallel to the wall!
        az_a = float(np.arctan2(p_g_anc[1], p_g_anc[0])) if (p_g_anc[0] ** 2 + p_g_anc[1] ** 2) > 1e-6 else 0.0
        u_rad_a = np.array([np.cos(az_a), np.sin(az_a), 0.0], dtype=np.float64)
        d_xy_all = np.hypot(obs_arr[:, 0] - p_g_anc[0], obs_arr[:, 1] - p_g_anc[1])
        near_idx = int(np.argmin(d_xy_all))
        away_vec = np.array(
            [p_g_anc[0] - float(obs_arr[near_idx, 0]), p_g_anc[1] - float(obs_arr[near_idx, 1]), 0.0],
            dtype=np.float64,
        )
        away_n = float(np.linalg.norm(away_vec))
        if away_n > 1e-4:
            u_away = away_vec / away_n
            u_par_raw = np.array([-u_away[1], u_away[0], 0.0], dtype=np.float64)
            for rad_deg in (12.0, 20.0):
                for away_deg in (10.0, 18.0, 25.0):
                    x_aw = (
                        np.sin(np.deg2rad(rad_deg)) * u_rad_a
                        - np.sin(np.deg2rad(away_deg)) * u_away
                        + np.array([0.0, 0.0, -np.cos(np.deg2rad(max(rad_deg, away_deg)))], dtype=np.float64)
                    )
                    x_aw = x_aw / max(float(np.linalg.norm(x_aw)), 1e-12)
                    tilt_tot = float(np.rad2deg(np.arccos(np.clip(-float(x_aw[2]), -1.0, 1.0))))
                    if tilt_tot > float(cfg.max_tilt_deg):
                        continue
                    u_p = u_par_raw - float(np.dot(u_par_raw, x_aw)) * x_aw
                    u_pn = float(np.linalg.norm(u_p))
                    u_p = (u_p / u_pn) if u_pn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    u_q = np.cross(x_aw, u_p)
                    for deg_off in (0.0, -20.0, 20.0):
                        r_o = float(np.deg2rad(deg_off))
                        y_aw = np.cos(r_o) * u_p + np.sin(r_o) * u_q
                        z_aw = np.cross(x_aw, y_aw)
                        R_aw = _nearest_rotation_matrix(np.column_stack([x_aw, y_aw, z_aw]))
                        rot_variants.append((R_aw, tilt_tot))

        # 3) Top-down straightened orientations (10 deg gentle radial tilt) turning 18.4 cm rail sideways
        t_rad = float(np.deg2rad(10.0))
        x_td = np.array(
            [np.sin(t_rad) * np.cos(az_a), np.sin(t_rad) * np.sin(az_a), -np.cos(t_rad)],
            dtype=np.float64,
        )
        u1 = np.cross(x_td, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        u1_n = float(np.linalg.norm(u1))
        u1 = (u1 / u1_n) if u1_n > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u2 = np.cross(x_td, u1)
        for deg in (0.0, 30.0, 60.0, 90.0, 120.0, 150.0):
            rad = float(np.deg2rad(deg))
            y_td = np.cos(rad) * u1 + np.sin(rad) * u2
            z_td = np.cross(x_td, y_td)
            R_td = _nearest_rotation_matrix(np.column_stack([x_td, y_td, z_td]))
            rot_variants.append((R_td, 10.0))

        for R_try, tilt_try in rot_variants:
            T_g_try = se3_from_rp(R_try, p_g_anc)
            T_pre_try = offset_along_tool_x(T_g_try, float(cfg.pregrasp_offset_m))
            T_ret_try = offset_along_tool_x(T_g_try, float(cfg.retreat_offset_m))
            if any(
                float(p[2]) < min_z or np.any(p < ws_min) or np.any(p > ws_max)
                for p in (T_pre_try[:3, 3], T_g_try[:3, 3], T_ret_try[:3, 3])
            ):
                continue
            ok_r, _, sols_r, travel_r = solve_chained_pinocchio_ik(
                kin,
                (T_pre_try, T_g_try, T_ret_try),
                q_seed,
                pin_data=data,
                fallback_seed=robot_cfg.ready_q,
            )
            clr_r = (
                _evaluate_grasp_obstacle_clearance(kin, data, sols_r, obs_arr)
                if (ok_r and len(sols_r) >= 2)
                else -float("inf")
            )
            # Also check 180-deg twin to flip protruding Gemini 2 camera away from obstacle
            # while guarding against extreme |J6| > 1.70 rad wind-ups!
            R_try_flip = R_try @ _ROT_X_PI
            T_g_rf = se3_from_rp(R_try_flip, p_g_anc)
            T_pre_rf = se3_from_rp(R_try_flip, T_pre_try[:3, 3])
            T_ret_rf = se3_from_rp(R_try_flip, T_ret_try[:3, 3])
            ok_rf, _, sols_rf, travel_rf = solve_chained_pinocchio_ik(
                kin,
                (T_pre_rf, T_g_rf, T_ret_rf),
                q_seed,
                pin_data=data,
                fallback_seed=robot_cfg.ready_q,
            )
            if ok_rf and len(sols_rf) >= 2:
                clr_rf = _evaluate_grasp_obstacle_clearance(kin, data, sols_rf, obs_arr)
                j6_r_abs = abs(float(sols_r[1][5])) if (ok_r and len(sols_r) >= 2 and sols_r[1].size >= 6) else 0.0
                j6_rf_abs = abs(float(sols_rf[1][5])) if sols_rf[1].size >= 6 else 0.0
                rf_extreme = (j6_rf_abs > 1.70) and (j6_r_abs <= 1.55)
                rf_critical_escape = (clr_r < 0.020) and (clr_rf >= 0.036)
                rf_better_obs = (clr_rf > clr_r + 0.010) and ((not rf_extreme) or rf_critical_escape)
                rf_better_j6 = (
                    abs(clr_rf - clr_r) <= 0.012
                    and sols_rf[1].size >= 6
                    and abs(float(sols_rf[1][5]) - float(q_seed[5]))
                    < abs(float(sols_r[1][5]) - float(q_seed[5])) - 0.10
                )
                if (not ok_r) or rf_better_obs or rf_better_j6:
                    ok_r, sols_r, travel_r, clr_r = ok_rf, sols_rf, travel_rf, clr_rf
                    T_g_try, T_pre_try, T_ret_try = T_g_rf, T_pre_rf, T_ret_rf

            if not ok_r or len(sols_r) < 2 or clr_r <= best_obs_clr_seen + 0.008:
                continue

            min_jl_r = min(
                float(np.min(np.minimum(q_s - kin.q_lower, kin.q_upper - q_s))) for q_s in sols_r
            )
            jl_pen_r = 0.60 * max(0.0, 0.16 - min_jl_r)
            j5_pen_r = 0.08 * abs(float(sols_r[1][4])) if sols_r[1].size >= 5 else 0.0
            j6_r_fin = abs(float(sols_r[1][5])) if sols_r[1].size >= 6 else 0.0
            j6_pen_r = 0.08 * j6_r_fin + 0.65 * max(0.0, j6_r_fin - 1.55)
            obs_pen_r = 0.0
            if clr_r < 0.052:
                obs_pen_r = 8.0 * (0.052 - clr_r)
                if clr_r < 0.024:
                    obs_pen_r += 2.5 + 30.0 * (0.024 - clr_r)
            comp_r = (
                float(anchor.score)
                - 0.04
                - float(cfg.tilt_penalty_weight) * (tilt_try / 90.0)
                - float(cfg.travel_penalty_weight) * float(travel_r)
                - jl_pen_r
                - j5_pen_r
                - j6_pen_r
                - obs_pen_r
            )
            w_rot = min(max_w, max(float(anchor.width_m) + 0.015, 0.072))
            g_open_r = width_to_gripper_open_rad(
                w_rot, robot_cfg, clearance_m=float(cfg.width_clearance_m)
            )
            T_g_in_obj_r = (
                se3_inv(np.asarray(T_obj2base_snap, dtype=np.float64)) @ T_g_try
                if T_obj2base_snap is not None
                else None
            )
            feasible.append(
                AnyGrasp6DPlan(
                    T_grasp_base=T_g_try,
                    T_pregrasp_base=T_pre_try,
                    T_retreat_base=T_ret_try,
                    T_grasp_in_obj=T_g_in_obj_r,
                    width_m=float(w_rot),
                    score=float(anchor.score),
                    composite_score=comp_r,
                    tilt_deg=float(tilt_try),
                    depth_m=float(anchor.depth_m),
                    pregrasp_offset_m=float(cfg.pregrasp_offset_m),
                    retreat_offset_m=float(cfg.retreat_offset_m),
                    insertion_depth_m=float(cfg.insertion_depth_m),
                    gripper_open_rad=g_open_r,
                    q_pregrasp=sols_r[0].copy(),
                    q_grasp=sols_r[1].copy(),
                    p_obj_snap=(
                        np.asarray(T_obj2base_snap[:3, 3], dtype=np.float64).copy()
                        if T_obj2base_snap is not None
                        else None
                    ),
                    R_obj_snap=(
                        np.asarray(T_obj2base_snap[:3, :3], dtype=np.float64).copy()
                        if T_obj2base_snap is not None
                        else None
                    ),
                    attach_mode=str(attach_mode),
                    timestamp_s=float(timestamp_s),
                    source=f"{source}_obs_rot",
                )
            )
            feasible_clrs.append(float(clr_r))

    stats["feasible"] = len(feasible)
    if not feasible:
        return None, stats
    best_plan = max(feasible, key=lambda p: p.composite_score)
    return best_plan, stats


# ---------------------------------------------------------------------------
# Camera Point-Cloud & Target Region-Steering Builders
# ---------------------------------------------------------------------------


def _get_pixel_grid(height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
    key = (int(height), int(width))
    cached = _PIXEL_GRID_CACHE.get(key)
    if cached is None:
        us, vs = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        if len(_PIXEL_GRID_CACHE) >= 8:
            _PIXEL_GRID_CACHE.clear()
        cached = (us, vs)
        _PIXEL_GRID_CACHE[key] = cached
    return cached


def build_anygrasp_cloud_and_region(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    cfg: AnyGraspConfig,
    *,
    mask_u8: Optional[np.ndarray] = None,
    target_pos_base: Optional[np.ndarray] = None,
    bottom_finger_v_frac: float = 0.76,
    bottom_finger_max_z_m: float = 0.28,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Build camera-frame float32 point cloud and boolean region_steering mask."""
    depth = np.asarray(depth_mm)
    h, w = int(depth.shape[0]), int(depth.shape[1])
    us, vs = _get_pixel_grid(h, w)

    z = depth.astype(np.float32) * 1e-3
    valid = (
        np.isfinite(z)
        & (z > max(0.01, float(cfg.min_depth_m)))
        & (z < float(cfg.max_depth_m))
    )
    # Exclude wrapped-stereo open gripper fingertips at the bottom edge of Gemini 2
    if 0.0 < bottom_finger_v_frac < 1.0:
        finger_band = (vs >= float(bottom_finger_v_frac) * float(h)) & (
            z < float(bottom_finger_max_z_m)
        )
        valid &= ~finger_band

    if int(valid.sum()) < 100:
        return np.empty((0, 3), dtype=np.float32), np.zeros(0, dtype=bool), "empty"

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    z_v = z[valid]
    u_v = us[valid]
    v_v = vs[valid]
    x_v = (u_v - cx) * z_v / fx
    y_v = (v_v - cy) * z_v / fy
    points = np.stack((x_v, y_v, z_v), axis=-1).astype(np.float32)

    max_pts = int(cfg.max_input_points)
    if max_pts > 0 and points.shape[0] > max_pts:
        rng = np.random.default_rng(0)
        idx = rng.choice(points.shape[0], max_pts, replace=False)
        points = points[idx]
        u_v = u_v[idx]
        v_v = v_v[idx]

    x0, x1, y0, y1, z0, z1 = [float(v) for v in cfg.lims]
    ws_mask = (
        (points[:, 0] >= x0)
        & (points[:, 0] <= x1)
        & (points[:, 1] >= y0)
        & (points[:, 1] <= y1)
        & (points[:, 2] >= z0)
        & (points[:, 2] <= z1)
    )
    min_pts = int(cfg.min_region_points)

    # Priority 1: Dilated 2D YOLOE segmentation mask steering (exact rebot_grasp strategy)
    if cfg.use_mask_steering and mask_u8 is not None and np.any(mask_u8 > 0):
        m = (np.asarray(mask_u8) > 0).astype(np.uint8)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        dil = int(cfg.mask_dilate_px)
        if dil > 0:
            ksize = 2 * dil + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            m = cv2.dilate(m, kernel, iterations=1)
        ui = np.clip(np.rint(u_v).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v_v).astype(np.int32), 0, h - 1)
        seg_region = ws_mask & (m[vi, ui] > 0)
        if int(seg_region.sum()) >= min_pts:
            return points, seg_region, "mask"

    # Priority 2: Spherical 3D ROI around EKF-tracked target position (ArUco / ICP)
    if target_pos_base is not None:
        T_b2c = se3_inv(np.asarray(T_cam2base, dtype=np.float64))
        p_tgt_cam = (
            T_b2c[:3, :3] @ np.asarray(target_pos_base, dtype=np.float64).reshape(3)
            + T_b2c[:3, 3]
        ).astype(np.float32)
        d2 = np.sum((points - p_tgt_cam[None, :]) ** 2, axis=1)
        roi_region = ws_mask & (d2 <= float(cfg.target_radius_cam_m) ** 2)
        if int(roi_region.sum()) >= min_pts:
            return points, roi_region, "target_roi"

    return points, ws_mask, "workspace"


# ---------------------------------------------------------------------------
# Asynchronous Non-Blocking AnyGrasp Worker
# ---------------------------------------------------------------------------


@dataclass
class _PlanRequest:
    depth_mm: np.ndarray
    K: np.ndarray
    T_cam2base: np.ndarray
    q_curr: np.ndarray
    T_obj2base: Optional[np.ndarray]
    mask_u8: Optional[np.ndarray]
    timestamp_s: float
    max_grasp_z_m: Optional[float] = None
    obstacle_points_base: Optional[np.ndarray] = None


class AnyGraspWorker:
    """Single-thread asynchronous AnyGrasp 6D planner with graceful fallback."""

    def __init__(
        self,
        cfg: AnyGraspConfig,
        robot_cfg: RobotConfig,
        kin: ArmKinematics,
        *,
        min_table_z_m: Optional[float] = None,
        attach_mode: str = "se3",
        infer_fn: Optional[
            Callable[
                [np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                Sequence[AnyGraspCandidate],
            ]
        ] = None,
        verbose: bool = True,
    ) -> None:
        self.cfg = cfg
        self.robot_cfg = robot_cfg
        self.kin = kin
        self.min_table_z_m = min_table_z_m
        self.attach_mode = str(attach_mode)
        self._infer_fn = infer_fn
        self.verbose = bool(verbose)

        self._detector: Any = None
        self._pin_data = kin.model.createData()
        self._available = False
        self._unavailable_reason = "not initialized"
        self._initialized = False

        self._lock = threading.Lock()
        self._req_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_req: Optional[_PlanRequest] = None
        self._busy = False
        self._latest_plan: Optional[AnyGrasp6DPlan] = None
        self._last_submit_t: float = -1e9
        self._last_infer_ms: float = 0.0
        self._plan_count: int = 0
        self._fail_count: int = 0
        self._status_text: str = "AG idle"
        self._thread: Optional[threading.Thread] = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def unavailable_reason(self) -> str:
        return self._unavailable_reason

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._busy or self._pending_req is not None

    @property
    def status_text(self) -> str:
        with self._lock:
            return self._status_text

    @property
    def last_submit_time(self) -> float:
        with self._lock:
            return self._last_submit_t

    @property
    def plan_count(self) -> int:
        with self._lock:
            return self._plan_count

    def _resolve_paths(self) -> Tuple[Path, Path]:
        sdk_root = Path(str(self.cfg.sdk_root)).expanduser()
        if not sdk_root.is_absolute():
            sdk_root = Path(self.cfg.rebot_grasp_root) / sdk_root
        sdk_root = sdk_root.resolve()
        det_dir = sdk_root if sdk_root.name == "grasp_detection" else sdk_root / "grasp_detection"

        ckpt = Path(str(self.cfg.checkpoint)).expanduser()
        if not ckpt.is_absolute():
            ckpt = det_dir / ckpt if len(ckpt.parts) <= 2 else Path(self.cfg.rebot_grasp_root) / ckpt
        return det_dir.resolve(), ckpt.resolve()

    def initialize(self) -> bool:
        """Load AnyGrasp SDK detector lazily (never raises on missing license/CUDA)."""
        if self._initialized:
            return self._available
        self._initialized = True

        if not self.cfg.enabled:
            self._available = False
            self._unavailable_reason = "disabled by config"
            self._status_text = "AG off"
            return False

        if self._infer_fn is not None:
            self._available = True
            self._unavailable_reason = ""
            self._status_text = "AG ready (custom)"
            self._start_thread()
            return True

        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA not available for AnyGrasp")

            det_dir, ckpt = self._resolve_paths()
            gsnet_so = det_dir / "gsnet.so"
            lic_dir = det_dir / "license"
            for p in (gsnet_so, lic_dir, ckpt):
                if not p.exists():
                    raise FileNotFoundError(f"AnyGrasp path missing: {p}")

            if not bool(self.cfg.collision_detection):
                raise ValueError("collision_detection=False is forbidden for real-robot safety")

            det_str = str(det_dir)
            if det_str in sys.path:
                sys.path.remove(det_str)
            sys.path.insert(0, det_str)
            from gsnet import create_detector  # type: ignore[import-not-found]

            detector_cfg = Namespace(
                checkpoint_path=str(ckpt),
                max_gripper_width=float(self.cfg.max_gripper_width_m),
                gripper_height=float(self.cfg.gripper_height_m),
            )
            detector = create_detector(detector_cfg)
            if detector is None:
                raise RuntimeError(
                    "AnyGrasp create_detector() returned None (license/feature-id mismatch; "
                    f"see {Path(self.cfg.rebot_grasp_root) / 'AnyGrasp通行证问题解决.md'})"
                )
            self._detector = detector
            self._available = True
            self._unavailable_reason = ""
            self._status_text = "AG ready"
            self._start_thread()
            if self.verbose:
                print(f"[AnyGraspWorker] Detector ready: {ckpt}")
            return True
        except Exception as exc:
            self._available = False
            self._unavailable_reason = f"{type(exc).__name__}: {exc}"
            self._status_text = "AG fallback"
            if self.verbose:
                print(
                    f"[AnyGraspWorker] Unavailable ({self._unavailable_reason}); "
                    "falling back to built-in 6D grasp + hand-eye comp + 3-stage force gripper."
                )
            return False

    def _start_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop, name="anygrasp-planner", daemon=True
        )
        self._thread.start()

    def submit_async(
        self,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        q_curr: np.ndarray,
        *,
        T_obj2base: Optional[np.ndarray] = None,
        mask_u8: Optional[np.ndarray] = None,
        timestamp_s: float = 0.0,
        max_grasp_z_m: Optional[float] = None,
        obstacle_points_base: Optional[np.ndarray] = None,
    ) -> bool:
        """Queue a non-blocking 6D grasp planning request (returns False if busy/unavailable)."""
        if not self._available:
            return False
        with self._lock:
            if self._busy or self._pending_req is not None:
                return False
            self._pending_req = _PlanRequest(
                depth_mm=np.asarray(depth_mm).copy(),
                K=np.asarray(K, dtype=np.float64).copy(),
                T_cam2base=np.asarray(T_cam2base, dtype=np.float64).copy(),
                q_curr=np.asarray(q_curr, dtype=np.float64).copy(),
                T_obj2base=(
                    np.asarray(T_obj2base, dtype=np.float64).copy()
                    if T_obj2base is not None
                    else None
                ),
                mask_u8=(np.asarray(mask_u8).copy() if mask_u8 is not None else None),
                timestamp_s=float(timestamp_s),
                max_grasp_z_m=(float(max_grasp_z_m) if max_grasp_z_m is not None else None),
                obstacle_points_base=(
                    np.asarray(obstacle_points_base, dtype=np.float64).reshape(-1, 3).copy()
                    if obstacle_points_base is not None and np.asarray(obstacle_points_base).size > 0
                    else None
                ),
            )
            self._last_submit_t = float(timestamp_s)
            self._status_text = "AG planning..."
        self._req_event.set()
        return True

    def get_latest_plan(self) -> Optional[AnyGrasp6DPlan]:
        with self._lock:
            return self._latest_plan

    def clear_plan(self) -> None:
        with self._lock:
            self._latest_plan = None
            self._last_submit_t = -1e9
            if self._available:
                self._status_text = "AG ready"

    def _run_detector_candidates(
        self,
        points: np.ndarray,
        region: np.ndarray,
        T_cam2base: np.ndarray,
        req: _PlanRequest,
    ) -> List[AnyGraspCandidate]:
        approach_cam = (
            np.asarray(T_cam2base[:3, :3], dtype=np.float64).T
            @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        ).astype(np.float32)
        norm = float(np.linalg.norm(approach_cam))
        if norm > 1e-6:
            approach_cam = approach_cam / norm
        else:
            approach_cam = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        if self._infer_fn is not None:
            return list(self._infer_fn(points, region, approach_cam, T_cam2base))

        if int(region.sum()) < int(self.cfg.min_region_points):
            return []

        dense = bool(self.cfg.dense_grasp)
        grasps = self._detector.get_grasp(
            points.astype(np.float32),
            {
                "dense_grasp": dense,
                "collision_detection": True,
                "region_steering": np.asarray(region, dtype=bool),
                "approach_steering": approach_cam,
                "approach_thresh": float(np.deg2rad(float(self.cfg.approach_thresh_deg))),
            },
        )
        if grasps is None or len(grasps) == 0:
            return []
        if not dense:
            grasps = grasps.nms()
        sorted_g = grasps.sort_by_score()
        if sorted_g is not None:
            grasps = sorted_g

        top_limit = max(int(self.cfg.top_k), int(self.cfg.max_ik_candidates), 20)
        out: List[AnyGraspCandidate] = []
        for idx in range(min(len(grasps), top_limit)):
            g = grasps[idx]
            out.append(
                AnyGraspCandidate(
                    score=float(g.score),
                    width_m=float(g.width),
                    height_m=float(g.height),
                    depth_m=float(g.depth),
                    translation_cam=np.asarray(g.translation, dtype=np.float64).reshape(3),
                    rotation_cam=np.asarray(g.rotation_matrix, dtype=np.float64).reshape(3, 3),
                )
            )
        return out

    def _process_request(self, req: _PlanRequest) -> None:
        t0 = time.perf_counter()
        target_pos = req.T_obj2base[:3, 3] if req.T_obj2base is not None else None
        points, region, region_mode = build_anygrasp_cloud_and_region(
            req.depth_mm,
            req.K,
            req.T_cam2base,
            self.cfg,
            mask_u8=req.mask_u8,
            target_pos_base=target_pos,
        )
        if points.shape[0] < 100 or int(region.sum()) < int(self.cfg.min_region_points):
            with self._lock:
                self._fail_count += 1
                self._last_infer_ms = (time.perf_counter() - t0) * 1e3
                self._status_text = f"AG few pts ({int(region.sum())})"
            return

        cands = self._run_detector_candidates(points, region, req.T_cam2base, req)
        with self._lock:
            prev_R = (
                self._latest_plan.T_grasp_base[:3, :3].copy()
                if self._latest_plan is not None
                else None
            )

        plan, stats = select_best_anygrasp_plan(
            cands,
            req.T_cam2base,
            self.kin,
            self.cfg,
            self.robot_cfg,
            req.q_curr,
            T_obj2base_snap=req.T_obj2base,
            prev_R_grasp=prev_R,
            pin_data=self._pin_data,
            timestamp_s=req.timestamp_s,
            min_table_z_m=self.min_table_z_m,
            max_grasp_z_m=req.max_grasp_z_m,
            obstacle_points_base=req.obstacle_points_base,
            attach_mode=self.attach_mode,
            source=f"anygrasp:{region_mode}",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        with self._lock:
            self._last_infer_ms = elapsed_ms
            if plan is not None:
                self._latest_plan = plan
                self._plan_count += 1
                self._status_text = (
                    f"AG s={plan.score:.2f} w={plan.width_m * 100:.1f}cm "
                    f"t={plan.tilt_deg:.0f}d ({elapsed_ms:.0f}ms)"
                )
            else:
                self._fail_count += 1
                self._status_text = (
                    f"AG 0/{stats['total']} (g={stats['skipped_geom']} ik={stats['skipped_ik']})"
                )
        if self.verbose:
            if plan is not None:
                print(
                    f"[AnyGraspWorker] Plan #{self._plan_count} ({region_mode}, {elapsed_ms:.0f}ms): "
                    f"score={plan.score:.3f} width={plan.width_m * 100:.1f}cm "
                    f"tilt={plan.tilt_deg:.1f}deg open={plan.gripper_open_rad:.2f}rad "
                    f"p_grasp={np.round(plan.T_grasp_base[:3, 3], 3)}"
                )
            else:
                print(
                    f"[AnyGraspWorker] No feasible grasp ({region_mode}, {elapsed_ms:.0f}ms): "
                    f"cands={stats['total']} geom_rej={stats['skipped_geom']} "
                    f"dist_rej={stats['skipped_target_dist']} ik_rej={stats['skipped_ik']}"
                )

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._req_event.wait(timeout=0.10):
                continue
            self._req_event.clear()
            with self._lock:
                req = self._pending_req
                self._pending_req = None
                if req is None:
                    continue
                self._busy = True
            try:
                self._process_request(req)
            except Exception as exc:
                with self._lock:
                    self._fail_count += 1
                    self._status_text = f"AG err: {type(exc).__name__}"
                if self.verbose:
                    print(f"[AnyGraspWorker] Inference error: {type(exc).__name__}: {exc}")
            finally:
                with self._lock:
                    self._busy = False

    def close(self, timeout_s: float = 1.5) -> None:
        self._stop_event.set()
        self._req_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self._thread = None

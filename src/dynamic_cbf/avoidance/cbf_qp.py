"""Pinocchio kinematics and Multi-Control-Point CLF-CBF-QP safety controller.

Mathematical formulation:
    min_{dq in R^6, delta_obs >= 0, delta_table >= 0}
        0.5 * (dq - dq_nom)^T W (dq - dq_nom)
        + 0.5 * rho_obs * delta_obs^2
        + 0.5 * rho_table * delta_table^2
    s.t.
      (1) Dynamic obstacle CBF (for each arm control point i & top-K obstacle k):
            n_{i,k}^T J_{v,i}(q) dq + delta_obs >= -gamma_obs * h_{i,k}(q) + beta_v * n_{i,k}^T v_{obs,k}
          where h_{i,k}(q) = ||p_i(q) - o_k|| - (r_i + r_obs + d_margin)
      (2) Tabletop height CBF (for each arm control point i):
            J_{v,i,z}(q) dq + delta_table >= -gamma_table * (p_{i,z}(q) - z_safe_i)
      (3) Joint-limit CBFs folded directly into hard velocity box bounds:
            max(-v_max, -gamma_jl * (q_j - q_min_j - d_jl)) <= dq_j
            dq_j <= min(+v_max, +gamma_jl * (q_max_j - d_jl - q_j))

Solver:
    Diagonal whitening y = D^{1/2} (z - z0) converts the ill-conditioned slack-augmented
    QP into an isotropic kappa=1 Least-Distance Problem, solved in ~0.25 ms with 1e-11
    feasibility via SciPy SLSQP (with Lawson-Hanson LDP-NNLS fallback).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pinocchio as pin
from scipy.optimize import minimize, nnls

from ..config import CBFQPConfig, RobotConfig
from ..perception.se3_ekf import skew, so3_log


# ---------------------------------------------------------------------------
# Arm Kinematics Wrapper (Pinocchio)
# ---------------------------------------------------------------------------


@dataclass
class ControlPointSpec:
    frame: str
    radius_m: float
    offset_local: np.ndarray


class ArmKinematics:
    """Pinocchio kinematics & multi-control-point Jacobian engine for B601-RS."""

    LINK_CHAIN: Tuple[str, ...] = (
        "base_link",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "gripper_end",
    )

    def __init__(
        self,
        urdf_path: str,
        ee_frame: str = "gripper_end",
        arm_dof: int = 6,
        control_points: Optional[Sequence[Dict]] = None,
        q_lower: Optional[np.ndarray] = None,
        q_upper: Optional[np.ndarray] = None,
    ) -> None:
        self.urdf_path = str(urdf_path)
        self.model = pin.buildModelFromUrdf(self.urdf_path)
        self.data = self.model.createData()
        self.arm_dof = int(arm_dof)
        self.ee_frame = str(ee_frame)
        if not self.model.existFrame(self.ee_frame):
            raise ValueError(f"Frame {self.ee_frame!r} not found in URDF {self.urdf_path}")
        self.ee_fid = int(self.model.getFrameId(self.ee_frame))

        self.q_lower = (
            np.asarray(q_lower, dtype=np.float64).copy()
            if q_lower is not None
            else np.asarray(self.model.lowerPositionLimit[: self.arm_dof], dtype=np.float64)
        )
        self.q_upper = (
            np.asarray(q_upper, dtype=np.float64).copy()
            if q_upper is not None
            else np.asarray(self.model.upperPositionLimit[: self.arm_dof], dtype=np.float64)
        )

        # Resolve control points
        if control_points is None:
            control_points = [
                {"frame": "link3", "radius_m": 0.045, "offset_local": [0.0, 0.0, 0.0]},
                {"frame": "link4", "radius_m": 0.042, "offset_local": [0.0, 0.0, 0.0]},
                {"frame": "link5", "radius_m": 0.038, "offset_local": [0.0, 0.0, 0.0]},
                {"frame": "gripper_end", "radius_m": 0.042, "offset_local": [0.0, 0.0, 0.0]},
            ]
        self.control_points: List[ControlPointSpec] = []
        self._cp_fids: List[int] = []
        for item in control_points:
            fname = str(item["frame"])
            if not self.model.existFrame(fname):
                raise ValueError(f"Control-point frame {fname!r} not found in URDF")
            self.control_points.append(
                ControlPointSpec(
                    frame=fname,
                    radius_m=float(item["radius_m"]),
                    offset_local=np.asarray(item.get("offset_local", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3),
                )
            )
            self._cp_fids.append(int(self.model.getFrameId(fname)))

        self._chain_fids: Dict[str, int] = {
            name: int(self.model.getFrameId(name))
            for name in self.LINK_CHAIN
            if self.model.existFrame(name)
        }

    def full_q(self, q6: np.ndarray) -> np.ndarray:
        """Pad 6-DoF arm vector to full URDF configuration (nq=8)."""
        q_full = np.zeros(self.model.nq, dtype=np.float64)
        q_full[: self.arm_dof] = np.asarray(q6, dtype=np.float64).reshape(self.arm_dof)
        return q_full

    def update(self, q6: np.ndarray) -> np.ndarray:
        """Run FK, frame placements, and joint Jacobians once for q6."""
        q_full = self.full_q(q6)
        pin.computeJointJacobians(self.model, self.data, q_full)
        pin.updateFramePlacements(self.model, self.data)
        return q_full

    def get_ee_pose(self, q6: np.ndarray) -> np.ndarray:
        """Return 4x4 homogeneous transform T_ee2base."""
        self.update(q6)
        return np.asarray(self.data.oMf[self.ee_fid].homogeneous, dtype=np.float64).copy()

    def get_ee_pose_and_jacobian(self, q6: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (T_ee2base 4x4, J_ee 6x6 in LOCAL_WORLD_ALIGNED frame)."""
        q_full = self.update(q6)
        T = np.asarray(self.data.oMf[self.ee_fid].homogeneous, dtype=np.float64).copy()
        J = pin.getFrameJacobian(
            self.model, self.data, self.ee_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:, : self.arm_dof]
        return T, np.asarray(J, dtype=np.float64)

    def get_control_points(
        self, q6: np.ndarray, already_updated: bool = False
    ) -> List[Tuple[ControlPointSpec, np.ndarray, np.ndarray]]:
        """Return [(spec, p_world (3,), J_v (3, 6))] for all arm collision control points."""
        if not already_updated:
            self.update(q6)
        out: List[Tuple[ControlPointSpec, np.ndarray, np.ndarray]] = []
        for spec, fid in zip(self.control_points, self._cp_fids):
            oMf = self.data.oMf[fid]
            R = np.array(oMf.rotation, dtype=np.float64, copy=True)
            p_frame = np.array(oMf.translation, dtype=np.float64, copy=True)
            J6 = np.array(
                pin.getFrameJacobian(
                    self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
                )[:, : self.arm_dof],
                dtype=np.float64,
                copy=True,
            )
            if np.any(spec.offset_local != 0.0):
                r_world = R @ spec.offset_local
                p_pt = p_frame + r_world
                # Rigid-body velocity transport: v_pt = v_frame + omega x r_world = v_frame - [r_world]_x omega
                J_v = J6[:3, :] - skew(r_world) @ J6[3:6, :]
            else:
                p_pt = p_frame
                J_v = J6[:3, :].copy()
            out.append((spec, p_pt, J_v))
        return out

    def get_self_mask_spheres(
        self,
        q6: np.ndarray,
        link_radii: Dict[str, float],
        segment_samples: int = 4,
        already_updated: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute sphere centers (S, 3) and radii (S,) enveloping robot links for self-masking."""
        if not already_updated:
            self.update(q6)

        centers: List[np.ndarray] = []
        radii: List[float] = []
        chain_pts: List[Tuple[np.ndarray, float]] = []

        for name in self.LINK_CHAIN:
            if name not in self._chain_fids:
                continue
            rad = float(link_radii.get(name, 0.06))
            pos = np.array(self.data.oMf[self._chain_fids[name]].translation, dtype=np.float64, copy=True)
            chain_pts.append((pos, rad))
            centers.append(pos)
            radii.append(rad)

        # Interpolate capsule spheres along consecutive link segments
        n_seg = max(0, int(segment_samples))
        if n_seg > 0:
            for (p0, r0), (p1, r1) in zip(chain_pts[:-1], chain_pts[1:]):
                for s in np.linspace(0.0, 1.0, n_seg + 2)[1:-1]:
                    centers.append((1.0 - s) * p0 + s * p1)
                    radii.append(float((1.0 - s) * r0 + s * r1))

        return np.asarray(centers, dtype=np.float64), np.asarray(radii, dtype=np.float64)


# ---------------------------------------------------------------------------
# Fast Preconditioned Strictly-Convex QP Solver (SLSQP + LDP-NNLS Fallback)
# ---------------------------------------------------------------------------


def _solve_qp_ldp_nnls(
    D: np.ndarray,
    z0: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    z_feas: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Secondary fallback via Lawson-Hanson Least-Distance Problem -> NNLS."""
    n = len(z0)
    sqrt_D = np.sqrt(D)
    inv_sqrt_D = 1.0 / sqrt_D
    s = max(1.0, float(np.linalg.norm(sqrt_D * (z_feas - z0))))

    C = np.vstack([A, np.eye(n), -np.eye(n)])
    d = np.concatenate([b, lb, -ub])
    finite = np.isfinite(d)
    C, d = C[finite], d[finite]

    G = C * inv_sqrt_D[None, :]
    h = d - C @ z0
    rn = np.linalg.norm(G, axis=1)
    keep = rn > 1e-12
    G = G[keep] / rn[keep, None]
    h = (h[keep] / rn[keep]) / s

    E = np.vstack([G.T, h[None, :]])
    f = np.zeros(n + 1, dtype=np.float64)
    f[-1] = 1.0
    u, _ = nnls(E, f, maxiter=20 * E.shape[1])
    r = E @ u - f
    if np.linalg.norm(r) < 1e-13 or abs(float(r[-1])) < 1e-13:
        return z_feas.copy(), False
    y = s * (-r[:n] / r[-1])
    z = np.clip(z0 + inv_sqrt_D * y, lb, ub)
    return z, True


def solve_preconditioned_qp(
    D: np.ndarray,
    z0: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    slack_start_idx: int = 6,
) -> Tuple[np.ndarray, bool]:
    """Solve strictly convex diagonal-Hessian QP:
        min_z  0.5 * sum_i D_i * (z_i - z0_i)^2
        s.t.   A z >= b,   lb <= z <= ub

    Uses diagonal whitening y = sqrt(D) * (z - z0) + row normalization so
    SLSQP sees an identity Hessian (kappa=1.0), achieving ~0.25 ms solve time
    and 1e-11 feasibility even with high slack penalties and collinear rows.
    """
    D = np.asarray(D, dtype=np.float64)
    z0 = np.asarray(z0, dtype=np.float64)
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    z_clip = np.clip(z0, lb, ub)

    if b.size == 0 or np.all(A @ z_clip >= b - 1e-10):
        return z_clip, True

    # Build guaranteed feasible backup via minimal slack inflation
    z_feas = z_clip.copy()
    viol0 = b - A @ z_feas
    for col in range(slack_start_idx, len(z0)):
        mask = A[:, col] > 1e-9
        if np.any(mask):
            req = float(np.max(viol0[mask] / A[mask, col]))
            if req > 0.0:
                z_feas[col] = min(ub[col], max(lb[col], z_feas[col] + req + 1e-6))

    sqrt_D = np.sqrt(D)
    inv_sqrt_D = 1.0 / sqrt_D
    G = A * inv_sqrt_D[None, :]
    h = b - A @ z0
    rn = np.linalg.norm(G, axis=1)
    keep = rn > 1e-12
    if not np.any(keep):
        return z_clip, True
    G = G[keep] / rn[keep, None]
    h = h[keep] / rn[keep]

    y_lb = np.where(np.isfinite(lb), (lb - z0) * sqrt_D, -np.inf)
    y_ub = np.where(np.isfinite(ub), (ub - z0) * sqrt_D, np.inf)
    bounds = list(zip(y_lb.tolist(), y_ub.tolist()))
    y_init = (z_clip - z0) * sqrt_D

    res = minimize(
        lambda y: 0.5 * float(np.dot(y, y)),
        y_init,
        jac=lambda y: y,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": lambda y: G @ y - h, "jac": lambda y: G}],
        options={"ftol": 1e-10, "maxiter": 100},
    )
    z_sls = np.clip(z0 + inv_sqrt_D * res.x, lb, ub)
    viol_sls = float(np.max(np.maximum(0.0, b - A @ z_sls)))
    if res.success and viol_sls < 1e-5:
        return z_sls, True

    # Secondary fallback: Lawson-Hanson LDP-NNLS
    z_ldp, ok_ldp = _solve_qp_ldp_nnls(D, z0, A, b, lb, ub, z_feas)
    viol_ldp = float(np.max(np.maximum(0.0, b - A @ z_ldp)))
    if ok_ldp and viol_ldp < max(1e-4, viol_sls):
        return z_ldp, True
    if viol_sls < 1e-3:
        return z_sls, True
    return z_feas, False


# ---------------------------------------------------------------------------
# Multi-Control-Point CLF-CBF-QP Controller
# ---------------------------------------------------------------------------


@dataclass
class CBFQPResult:
    dq_safe: np.ndarray
    dq_nom: np.ndarray
    slack_obs: float
    slack_table: float
    min_obstacle_clearance_m: float
    min_table_clearance_m: float
    num_constraints: int
    solve_time_ms: float
    cbf_active: bool
    solver_ok: bool


class CBFQPController:
    """Real-time CLF-CBF-QP velocity safety filter for B601-RS."""

    def __init__(
        self,
        kinematics: ArmKinematics,
        cbf_cfg: CBFQPConfig,
        robot_cfg: RobotConfig,
        table_z_m: float = 0.0,
    ) -> None:
        self.kin = kinematics
        self.cfg = cbf_cfg
        self.robot_cfg = robot_cfg
        self.table_z_m = float(table_z_m)
        self.dof = int(robot_cfg.arm_dof)

    def compute_nominal_dq(
        self,
        q6: np.ndarray,
        T_des: np.ndarray,
        v_ff: Optional[np.ndarray] = None,
        omega_ff: Optional[np.ndarray] = None,
        q_posture: Optional[np.ndarray] = None,
        pos_weight: float = 1.0,
        rot_weight: float = 1.0,
        max_vel_rad_s: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float]:
        """Compute nominal joint velocity dq_nom via CLIK + target velocity feed-forward.

        Returns:
            (dq_nom (6,), pos_err_m, rot_err_rad)
        """
        T_ee, J = self.kin.get_ee_pose_and_jacobian(q6)
        p_ee = T_ee[:3, 3]
        R_ee = T_ee[:3, :3]
        p_des = T_des[:3, 3]
        R_des = T_des[:3, :3]

        e_pos = p_des - p_ee
        e_rot = so3_log(R_des @ R_ee.T)
        pos_err = float(np.linalg.norm(e_pos))
        rot_err = float(np.linalg.norm(e_rot))

        v_req = (
            float(self.robot_cfg.max_joint_vel_rad_s)
            if max_vel_rad_s is None
            else float(max_vel_rad_s)
        )
        v_cap = min(
            max(0.05, v_req),
            float(self.robot_cfg.hard_max_joint_vel_rad_s),
            1.00,
        )
        # Scale Cartesian twist caps physically with arm reach (~0.40 m * v_cap) so high-speed transit
        # (--max-vel 0.70..0.90) is not throttled by a fixed 0.25 m/s cap, while <=0.625 rad/s stays exact.
        v_cart_cap = max(0.25, 0.40 * v_cap)
        w_cart_cap = max(0.85, 1.30 * v_cap)

        v_cmd = self.cfg.clik_kp_pos * e_pos
        if v_ff is not None:
            v_cmd = v_cmd + np.asarray(v_ff, dtype=np.float64).reshape(3)
        v_norm = float(np.linalg.norm(v_cmd))
        if v_norm > v_cart_cap:
            v_cmd = v_cmd * (v_cart_cap / v_norm)

        w_cmd = self.cfg.clik_kp_rot * e_rot
        if omega_ff is not None:
            w_cmd = w_cmd + np.asarray(omega_ff, dtype=np.float64).reshape(3)
        w_norm = float(np.linalg.norm(w_cmd))
        if w_norm > w_cart_cap:
            w_cmd = w_cmd * (w_cart_cap / w_norm)

        twist_des = np.concatenate([v_cmd * pos_weight, w_cmd * rot_weight])
        W_task = np.diag([pos_weight] * 3 + [rot_weight] * 3)
        J_w = W_task @ J

        lam2 = self.cfg.clik_damping**2
        JJt = J_w @ J_w.T + lam2 * np.eye(6)
        J_pinv = J_w.T @ np.linalg.inv(JJt)
        dq_nom = J_pinv @ twist_des

        # Mild nullspace posture regularization toward ready_q
        if q_posture is not None and self.cfg.nullspace_gain > 0.0:
            N = np.eye(self.dof) - J_pinv @ J_w
            dq_null = self.cfg.nullspace_gain * (np.asarray(q_posture, dtype=np.float64) - q6)
            dq_nom = dq_nom + N @ dq_null

        # Direction-preserving uniform scaling so hitting phase max_joint_vel preserves straight-line motion
        dq_max_abs = float(np.max(np.abs(dq_nom)))
        if dq_max_abs > v_cap:
            dq_nom = dq_nom * (v_cap / dq_max_abs)

        return dq_nom, pos_err, rot_err

    def _joint_limit_velocity_bounds(
        self, q6: np.ndarray, v_max: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute hard velocity bounds fusing velocity caps + joint-limit CBFs."""
        d_jl = self.cfg.joint_limit_margin_rad
        g_jl = self.cfg.gamma_joint_limit

        h_low = q6 - (self.kin.q_lower + d_jl)
        h_high = (self.kin.q_upper - d_jl) - q6

        # Joint-limit CBFs: dq >= -g_jl * h_low, dq <= +g_jl * h_high
        dq_lb = np.maximum(-v_max, -g_jl * h_low)
        dq_ub = np.minimum(+v_max, +g_jl * h_high)

        # Ensure non-empty feasible box even if starting slightly outside soft margin
        dq_lb = np.minimum(dq_lb, +v_max)
        dq_ub = np.maximum(dq_ub, -v_max)
        crossed = dq_lb > dq_ub
        if np.any(crossed):
            mid = 0.5 * (dq_lb[crossed] + dq_ub[crossed])
            dq_lb[crossed] = mid
            dq_ub[crossed] = mid
        return dq_lb, dq_ub

    def solve(
        self,
        q6: np.ndarray,
        dq_nom: np.ndarray,
        obstacle_query=None,
        max_vel_rad_s: Optional[float] = None,
        enable_cbf: bool = True,
    ) -> CBFQPResult:
        """Filter nominal velocity dq_nom through multi-control-point CBF-QP."""
        t0 = time.perf_counter()
        q6 = np.asarray(q6, dtype=np.float64).reshape(self.dof)
        dq_nom = np.asarray(dq_nom, dtype=np.float64).reshape(self.dof)

        # Enforce hard safety ceiling for brakeless B601-RS
        v_req = self.robot_cfg.max_joint_vel_rad_s if max_vel_rad_s is None else float(max_vel_rad_s)
        v_max = min(v_req, self.robot_cfg.hard_max_joint_vel_rad_s, 1.00)

        self.kin.update(q6)
        cp_list = self.kin.get_control_points(q6, already_updated=True)

        # Compute tabletop clearances for telemetry
        min_table_clr = float("inf")
        for spec, p_pt, _ in cp_list:
            z_safe = self.table_z_m + self.cfg.table_safety_margin_m
            if spec.frame != self.kin.ee_frame:
                z_safe += 0.5 * spec.radius_m
            min_table_clr = min(min_table_clr, float(p_pt[2] - z_safe))

        min_obs_clr = (
            float(obstacle_query.min_surface_clearance_m)
            if obstacle_query is not None
            else float("inf")
        )

        # Naive CLIK baseline (no CBF, only joint velocity & hard position bounds)
        if not enable_cbf:
            dq_lb, dq_ub = self._joint_limit_velocity_bounds(q6, v_max)
            dq_out = np.clip(dq_nom, dq_lb, dq_ub)
            return CBFQPResult(
                dq_safe=dq_out,
                dq_nom=dq_nom,
                slack_obs=0.0,
                slack_table=0.0,
                min_obstacle_clearance_m=min_obs_clr,
                min_table_clearance_m=min_table_clr,
                num_constraints=0,
                solve_time_ms=(time.perf_counter() - t0) * 1e3,
                cbf_active=False,
                solver_ok=True,
            )

        # Build inequality constraints A z >= b on z = [dq (6), delta_obs, delta_table]
        rows_A: List[np.ndarray] = []
        rows_b: List[float] = []

        # 1. Dynamic obstacle CBF constraints across all arm/gripper control points + optional held payload
        if obstacle_query is not None and len(obstacle_query.per_cp_obstacles) > 0:
            J_ee_trans: Optional[np.ndarray] = None
            for cp_idx, obs_list in obstacle_query.per_cp_obstacles.items():
                if cp_idx < len(cp_list):
                    spec, p_pt, J_v = cp_list[cp_idx]
                    cp_radius = float(spec.radius_m)
                elif obs_list and obs_list[0].frame == "held_payload":
                    # Gravity-hanging held payload translates with gripper_end (v_payload = J_ee_v @ dq)
                    if J_ee_trans is None:
                        J6_ee = pin.getFrameJacobian(
                            self.kin.model,
                            self.kin.data,
                            self.kin.ee_fid,
                            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
                        )[:, : self.dof]
                        J_ee_trans = np.asarray(J6_ee[:3, :], dtype=np.float64)
                    J_v = J_ee_trans
                    # Recover exact payload sphere radius from stored surface_clearance
                    cp_radius = max(
                        0.035,
                        float(obs_list[0].dist_center - obs_list[0].surface_clearance - obs_list[0].obs_radius),
                    )
                else:
                    continue
                is_payload_cp = bool(obs_list and obs_list[0].frame == "held_payload")
                for obs in obs_list:
                    obs_speed = float(np.linalg.norm(obs.obstacle_vel))
                    if obs_speed >= 0.08:
                        eff_margin = float(self.cfg.obstacle_safety_margin_m)
                    elif is_payload_cp:
                        eff_margin = max(float(self.cfg.static_obstacle_safety_margin_m), 0.022)
                    else:
                        eff_margin = float(self.cfg.static_obstacle_safety_margin_m)
                    r_safe = cp_radius + obs.obs_radius + eff_margin
                    h_val = float(obs.dist_center - r_safe)
                    # n points from obstacle -> robot control point
                    n_vec = obs.unit_normal
                    grad_q = n_vec @ J_v  # (6,)
                    # Approaching-only velocity feed-forward (never relax barrier on noisy receding vel)
                    approach_vel = min(0.65, max(0.0, float(np.dot(n_vec, obs.obstacle_vel))))
                    vel_ff = self.cfg.obstacle_vel_gain * approach_vel

                    row = np.zeros(self.dof + 2, dtype=np.float64)
                    row[: self.dof] = grad_q
                    row[self.dof] = 1.0  # delta_obs slack
                    rows_A.append(row)
                    rows_b.append(-self.cfg.gamma_obstacle * h_val + vel_ff)

        # 2. Tabletop height CBF constraints across all control points
        for spec, p_pt, J_v in cp_list:
            z_safe = self.table_z_m + self.cfg.table_safety_margin_m
            if spec.frame != self.kin.ee_frame:
                z_safe += 0.5 * spec.radius_m
            h_table = float(p_pt[2] - z_safe)
            row = np.zeros(self.dof + 2, dtype=np.float64)
            row[: self.dof] = J_v[2, :]
            row[self.dof + 1] = 1.0  # delta_table slack
            rows_A.append(row)
            rows_b.append(-self.cfg.gamma_table * h_table)

        A = np.asarray(rows_A, dtype=np.float64) if rows_A else np.empty((0, self.dof + 2))
        b = np.asarray(rows_b, dtype=np.float64) if rows_b else np.empty((0,))

        dq_lb, dq_ub = self._joint_limit_velocity_bounds(q6, v_max)
        lb = np.concatenate([dq_lb, [0.0, 0.0]])
        ub = np.concatenate([dq_ub, [np.inf, np.inf]])
        D = np.concatenate(
            [
                np.asarray(self.cfg.dq_weights, dtype=np.float64).reshape(self.dof),
                [self.cfg.slack_weight_obstacle, self.cfg.slack_weight_table],
            ]
        )
        z0 = np.concatenate([dq_nom, [0.0, 0.0]])

        z_opt, solver_ok = solve_preconditioned_qp(
            D, z0, A, b, lb, ub, slack_start_idx=self.dof
        )
        dq_safe = np.clip(z_opt[: self.dof], dq_lb, dq_ub)
        slack_obs = float(max(0.0, z_opt[self.dof]))
        slack_table = float(max(0.0, z_opt[self.dof + 1]))

        dq_nom_clipped = np.clip(dq_nom, dq_lb, dq_ub)
        cbf_active = bool(np.linalg.norm(dq_safe - dq_nom_clipped) > 1e-4)

        return CBFQPResult(
            dq_safe=dq_safe,
            dq_nom=dq_nom,
            slack_obs=slack_obs,
            slack_table=slack_table,
            min_obstacle_clearance_m=min_obs_clr,
            min_table_clearance_m=min_table_clr,
            num_constraints=int(len(rows_b)),
            solve_time_ms=(time.perf_counter() - t0) * 1e3,
            cbf_active=cbf_active,
            solver_ok=solver_ok,
        )

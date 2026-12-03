"""SE(3) Error-State Kalman Filter (ESKF) for 6D dynamic object tracking and prediction.

State on manifold M = R^3 x SO(3) x R^3 x R^3:
    p     in R^3   : object position in base (world) frame
    R     in SO(3) : object orientation (object -> base)
    v     in R^3   : linear velocity in base frame
    omega in R^3   : angular velocity in object body frame

Right-perturbation error state delta_x = [dp, dtheta, dv, domega]^T in R^12:
    p_true     = p_hat + dp
    R_true     = R_hat @ Exp(dtheta)
    v_true     = v_hat + dv
    omega_true = omega_hat + domega

Why ESKF on the Lie algebra se(3) instead of Euler angles?
    1. Globally singularity-free (no gimbal lock at pitch = +-90 deg).
    2. Minimal 3-DoF rotation uncertainty covariance (no rank-deficient 4x4 quaternion cov).
    3. Exact SO(3) manifold closure via R <- R @ Exp(dtheta) with zero re-orthogonalization drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..config import EKFConfig


# ---------------------------------------------------------------------------
# SO(3) / SE(3) Lie Group Primitives
# ---------------------------------------------------------------------------


def skew(v: np.ndarray) -> np.ndarray:
    """Hat operator [v]_x mapping R^3 -> so(3)."""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def vee(W: np.ndarray) -> np.ndarray:
    """Vee operator mapping skew-symmetric so(3) -> R^3."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=np.float64)


def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Exact exponential map so(3) -> SO(3) via Rodrigues formula."""
    phi = np.asarray(phi, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(phi, phi))
    K = skew(phi)
    if theta2 < 1e-12:
        # 4th-order Taylor expansion for smooth small-angle behavior
        return np.eye(3) + K * (1.0 - theta2 / 6.0) + (K @ K) * (0.5 - theta2 / 24.0)
    theta = np.sqrt(theta2)
    A = np.sin(theta) / theta
    B = (1.0 - np.cos(theta)) / theta2
    return np.eye(3) + A * K + B * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Exact logarithm map SO(3) -> so(3) with small-angle and near-pi stability."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    cos_theta = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_theta))

    if theta < 1e-7:
        # Small angle: log(R) ~ 0.5 * vee(R - R^T) * (1 + theta^2 / 6)
        w = 0.5 * vee(R - R.T)
        return w * (1.0 + (theta * theta) / 6.0)

    if np.pi - theta < 1e-5:
        # Near pi: extract unit rotation axis from R + I = 2 u u^T (up to sign)
        diag = np.clip(0.5 * (np.diag(R) + 1.0), 0.0, 1.0)
        idx = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[idx] = np.sqrt(diag[idx])
        denom = 2.0 * max(axis[idx], 1e-12)
        for j in range(3):
            if j != idx:
                axis[j] = (R[idx, j] + R[j, idx]) / (2.0 * denom)
        nrm = float(np.linalg.norm(axis))
        if nrm > 1e-12:
            axis /= nrm
        # Disambiguate sign against skew part when non-zero
        w_skew = 0.5 * vee(R - R.T)
        if np.dot(axis, w_skew) < 0.0:
            axis = -axis
        return theta * axis

    factor = theta / (2.0 * np.sin(theta))
    return factor * vee(R - R.T)


def so3_left_jacobian(phi: np.ndarray) -> np.ndarray:
    """Left Jacobian J_l(phi) of SO(3)."""
    phi = np.asarray(phi, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(phi, phi))
    K = skew(phi)
    if theta2 < 1e-12:
        return np.eye(3) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    theta = np.sqrt(theta2)
    c1 = (1.0 - np.cos(theta)) / theta2
    c2 = (theta - np.sin(theta)) / (theta2 * theta)
    return np.eye(3) + c1 * K + c2 * (K @ K)


def so3_right_jacobian(phi: np.ndarray) -> np.ndarray:
    """Right Jacobian J_r(phi) = J_l(-phi) of SO(3)."""
    return so3_left_jacobian(-np.asarray(phi, dtype=np.float64))


def so3_left_jacobian_inv(phi: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian J_l^{-1}(phi) of SO(3)."""
    phi = np.asarray(phi, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(phi, phi))
    K = skew(phi)
    if theta2 < 1e-12:
        return np.eye(3) - 0.5 * K + (1.0 / 12.0) * (K @ K)
    theta = np.sqrt(theta2)
    half_theta = 0.5 * theta
    cot_half = np.cos(half_theta) / np.sin(half_theta)
    c2 = (1.0 / theta2) - (cot_half / (2.0 * theta))
    return np.eye(3) - 0.5 * K + c2 * (K @ K)


def se3_from_rp(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Construct 4x4 homogeneous SE(3) matrix from rotation and translation."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


def se3_inv(T: np.ndarray) -> np.ndarray:
    """Exact inverse of a 4x4 rigid transform in SE(3)."""
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ p
    return T_inv


def project_to_so3(R: np.ndarray) -> np.ndarray:
    """Project near-rotation matrix onto SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0.0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    return R_proj


# ---------------------------------------------------------------------------
# SE(3) Error-State Kalman Filter
# ---------------------------------------------------------------------------


@dataclass
class EKFState:
    """Snapshot of the estimated 6D pose, twist, and covariance."""

    p: np.ndarray
    R: np.ndarray
    v: np.ndarray          # linear velocity in base frame (m/s)
    omega: np.ndarray      # angular velocity in body frame (rad/s)
    P: np.ndarray          # 12x12 error covariance
    timestamp: float
    initialized: bool
    update_count: int
    consecutive_rejects: int

    @property
    def T(self) -> np.ndarray:
        return se3_from_rp(self.R, self.p)

    @property
    def omega_world(self) -> np.ndarray:
        return self.R @ self.omega

    @property
    def pos_std(self) -> float:
        return float(np.sqrt(max(0.0, np.trace(self.P[:3, :3]) / 3.0)))


class SE3EKF:
    """12-DoF Error-State Kalman Filter on SE(3) x R^6 with outlier gating and prediction."""

    def __init__(self, cfg: Optional[EKFConfig] = None) -> None:
        if cfg is None:
            cfg = EKFConfig(
                sigma_acc_linear=0.35,
                sigma_acc_angular=1.20,
                sigma_meas_pos=0.004,
                sigma_meas_rot=0.035,
                init_pos_std=0.02,
                init_rot_std=0.10,
                init_vel_std=0.25,
                init_omega_std=0.50,
                mahalanobis_gate=36.0,
                max_consecutive_rejects=6,
                linear_vel_decay=0.15,
                angular_vel_decay=0.30,
                max_linear_speed_m_s=0.80,
                max_angular_speed_rad_s=3.00,
            )
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._p = np.zeros(3, dtype=np.float64)
        self._R = np.eye(3, dtype=np.float64)
        self._v = np.zeros(3, dtype=np.float64)
        self._omega = np.zeros(3, dtype=np.float64)
        self._P = np.eye(12, dtype=np.float64)
        self._timestamp: Optional[float] = None
        self._last_update_time: Optional[float] = None
        self._initialized: bool = False
        self._update_count: int = 0
        self._consecutive_rejects: int = 0
        self._last_mahalanobis_sq: float = 0.0

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def update_count(self) -> int:
        return self._update_count

    @property
    def last_update_time(self) -> Optional[float]:
        return self._last_update_time

    @property
    def last_mahalanobis_sq(self) -> float:
        return self._last_mahalanobis_sq

    def get_state(self) -> EKFState:
        return EKFState(
            p=self._p.copy(),
            R=self._R.copy(),
            v=self._v.copy(),
            omega=self._omega.copy(),
            P=self._P.copy(),
            timestamp=0.0 if self._timestamp is None else self._timestamp,
            initialized=self._initialized,
            update_count=self._update_count,
            consecutive_rejects=self._consecutive_rejects,
        )

    def initialize(
        self,
        T_obj2base: np.ndarray,
        timestamp: float = 0.0,
        v_init: Optional[np.ndarray] = None,
        omega_init: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize filter state from an initial 6D pose measurement."""
        self._p = np.asarray(T_obj2base[:3, 3], dtype=np.float64).copy()
        self._R = project_to_so3(T_obj2base[:3, :3])
        self._v = np.zeros(3, dtype=np.float64) if v_init is None else np.asarray(v_init, dtype=np.float64).copy()
        self._omega = (
            np.zeros(3, dtype=np.float64)
            if omega_init is None
            else np.asarray(omega_init, dtype=np.float64).copy()
        )
        c = self.cfg
        self._P = np.diag(
            [c.init_pos_std**2] * 3
            + [c.init_rot_std**2] * 3
            + [c.init_vel_std**2] * 3
            + [c.init_omega_std**2] * 3
        )
        self._timestamp = float(timestamp)
        self._last_update_time = float(timestamp)
        self._initialized = True
        self._update_count = 1
        self._consecutive_rejects = 0
        self._last_mahalanobis_sq = 0.0

    def _build_F_and_Q(self, dt: float, omega: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact linearized 12x12 error transition Jacobian F and process noise Q."""
        F = np.eye(12, dtype=np.float64)
        # Position block: dp_{k+1} = dp_k + dt * dv_k
        F[0:3, 6:9] = dt * np.eye(3)

        # Rotation block: dtheta_{k+1} = Exp(omega*dt)^T dtheta_k + J_r(omega*dt) * dt * domega_k
        phi = omega * dt
        F[3:6, 3:6] = so3_exp(phi).T
        F[3:6, 9:12] = so3_right_jacobian(phi) * dt

        # Continuous white acceleration noise integrated over [0, dt]
        qa = self.cfg.sigma_acc_linear**2
        qalpha = self.cfg.sigma_acc_angular**2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2

        Q = np.zeros((12, 12), dtype=np.float64)
        # Linear (p, v) coupled block
        Q[0:3, 0:3] = (0.25 * dt4 * qa + 1e-10) * np.eye(3)
        Q[0:3, 6:9] = (0.5 * dt3 * qa) * np.eye(3)
        Q[6:9, 0:3] = (0.5 * dt3 * qa) * np.eye(3)
        Q[6:9, 6:9] = (dt2 * qa + 1e-9) * np.eye(3)
        # Angular (theta, omega) coupled block
        Q[3:6, 3:6] = (0.25 * dt4 * qalpha + 1e-10) * np.eye(3)
        Q[3:6, 9:12] = (0.5 * dt3 * qalpha) * np.eye(3)
        Q[9:12, 3:6] = (0.5 * dt3 * qalpha) * np.eye(3)
        Q[9:12, 9:12] = (dt2 * qalpha + 1e-9) * np.eye(3)
        return F, Q

    def predict(self, dt: float) -> EKFState:
        """Propagate nominal state on SE(3) and error covariance by dt seconds."""
        if not self._initialized:
            raise RuntimeError("SE3EKF must be initialized before predict()")
        dt = float(dt)
        if dt <= 0.0:
            return self.get_state()

        F, Q = self._build_F_and_Q(dt, self._omega)
        # Nominal propagation: constant-twist integration on SE(3)
        self._p = self._p + self._v * dt
        self._R = project_to_so3(self._R @ so3_exp(self._omega * dt))
        # Covariance propagation
        self._P = F @ self._P @ F.T + Q
        self._P = 0.5 * (self._P + self._P.T)
        if self._timestamp is not None:
            self._timestamp += dt
        return self.get_state()

    def predict_to(
        self,
        timestamp: float,
        stale_decay_after_s: Optional[float] = None,
        stale_vel_decay_rate: float = 3.0,
        min_z_m: Optional[float] = None,
    ) -> EKFState:
        """Propagate state forward to target timestamp.

        When stale_decay_after_s is provided and no measurement update has arrived
        for longer than that threshold (e.g. prolonged hand occlusion or close-range
        Eye-in-Hand FOV exit), exponentially damps internal twist so open-loop
        coasting locks smoothly onto the target rather than drifting off the table.
        When min_z_m is provided, enforces the physical tabletop floor so stale
        downward velocity never extrapolates an object underground.
        """
        if not self._initialized or self._timestamp is None:
            raise RuntimeError("SE3EKF must be initialized before predict_to()")
        dt = float(timestamp) - self._timestamp
        if dt > 0.0:
            if (
                stale_decay_after_s is not None
                and self._last_update_time is not None
                and (float(timestamp) - self._last_update_time) > float(stale_decay_after_s)
            ):
                damp = float(np.exp(-max(0.0, float(stale_vel_decay_rate)) * dt))
                self._v = self._v * damp
                self._omega = self._omega * damp
            st = self.predict(dt)
            if min_z_m is not None and float(self._p[2]) < float(min_z_m):
                self._p[2] = float(min_z_m)
                if float(self._v[2]) < 0.0:
                    self._v[2] = 0.0
                return self.get_state()
            return st
        return self.get_state()

    def update(
        self,
        T_meas: np.ndarray,
        timestamp: Optional[float] = None,
        pos_std: Optional[float] = None,
        rot_std: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Incorporate a 6D pose measurement in base frame using SE(3) tangent innovation.

        Returns:
            (accepted, mahalanobis_sq)
        """
        T_meas = np.asarray(T_meas, dtype=np.float64).reshape(4, 4)
        p_meas = T_meas[:3, 3]
        R_meas = project_to_so3(T_meas[:3, :3])

        if not self._initialized:
            self.initialize(T_meas, timestamp=0.0 if timestamp is None else float(timestamp))
            return True, 0.0

        if timestamp is not None and self._timestamp is not None:
            dt = float(timestamp) - self._timestamp
            if dt > 1e-6:
                self.predict(dt)

        # Measurement innovation in tangent space R^6
        y_p = p_meas - self._p
        y_theta = so3_log(self._R.T @ R_meas)
        y = np.concatenate([y_p, y_theta])

        sigma_p = self.cfg.sigma_meas_pos if pos_std is None else float(pos_std)
        sigma_r = self.cfg.sigma_meas_rot if rot_std is None else float(rot_std)
        R_cov = np.diag([sigma_p**2] * 3 + [sigma_r**2] * 3)

        H = np.zeros((6, 12), dtype=np.float64)
        H[0:6, 0:6] = np.eye(6)

        S = self._P[0:6, 0:6] + R_cov
        S = 0.5 * (S + S.T)
        try:
            S_inv_y = np.linalg.solve(S, y)
        except np.linalg.LinAlgError:
            S_inv_y = np.linalg.pinv(S) @ y
        d_maha_sq = float(np.dot(y, S_inv_y))
        self._last_mahalanobis_sq = d_maha_sq

        # Mahalanobis outlier rejection gate
        if d_maha_sq > self.cfg.mahalanobis_gate and self._update_count >= 3:
            self._consecutive_rejects += 1
            if self._consecutive_rejects >= self.cfg.max_consecutive_rejects:
                # Re-initialize cleanly if object actually jumped to a new track
                self.initialize(T_meas, timestamp=self._timestamp or 0.0)
                return True, d_maha_sq
            return False, d_maha_sq

        self._consecutive_rejects = 0

        # Kalman gain K = P H^T S^{-1}
        K = np.linalg.solve(S, self._P[0:6, :]).T  # shape (12, 6)
        dx = K @ y

        # Inject error state onto SE(3) x R^6 manifold
        self._p = self._p + dx[0:3]
        self._R = project_to_so3(self._R @ so3_exp(dx[3:6]))
        self._v = self._v + dx[6:9]
        self._omega = self._omega + dx[9:12]

        # Clamp physically implausible velocity spikes
        v_norm = float(np.linalg.norm(self._v))
        if v_norm > self.cfg.max_linear_speed_m_s:
            self._v *= self.cfg.max_linear_speed_m_s / v_norm
        w_norm = float(np.linalg.norm(self._omega))
        if w_norm > self.cfg.max_angular_speed_rad_s:
            self._omega *= self.cfg.max_angular_speed_rad_s / w_norm

        # Joseph-form covariance update for numerical symmetry & PSD guarantee
        I_KH = np.eye(12) - K @ H
        P_upd = I_KH @ self._P @ I_KH.T + K @ R_cov @ K.T

        # ESKF reset Jacobian G for right-perturbation SO(3) tangent frame shift
        G = np.eye(12, dtype=np.float64)
        G[3:6, 3:6] = np.eye(3) - 0.5 * skew(dx[3:6])
        self._P = G @ P_upd @ G.T
        self._P = 0.5 * (self._P + self._P.T)

        self._update_count += 1
        self._last_update_time = self._timestamp
        return True, d_maha_sq

    def predict_pose(
        self, horizon_s: float, use_decay: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lookahead prediction without mutating internal filter state.

        Uses exact exponentially damped twist integration when use_decay=True
        (prevents overshoot on curved trajectories for large horizons) or pure
        constant-twist SE(3) integration T(t+h) = (p + v*h, R @ Exp(omega*h)).

        Returns:
            (T_pred, v_pred_world, omega_pred_world, pos_cov_3x3)
        """
        if not self._initialized:
            raise RuntimeError("SE3EKF must be initialized before predict_pose()")
        h = max(0.0, float(horizon_s))
        if h == 0.0:
            return (
                se3_from_rp(self._R, self._p),
                self._v.copy(),
                self._R @ self._omega,
                self._P[:3, :3].copy(),
            )

        if use_decay and self.cfg.linear_vel_decay > 1e-6:
            lam_v = self.cfg.linear_vel_decay
            eff_dt_v = (1.0 - np.exp(-lam_v * h)) / lam_v
            v_pred = self._v * np.exp(-lam_v * h)
        else:
            eff_dt_v = h
            v_pred = self._v.copy()

        if use_decay and self.cfg.angular_vel_decay > 1e-6:
            lam_w = self.cfg.angular_vel_decay
            eff_dt_w = (1.0 - np.exp(-lam_w * h)) / lam_w
            omega_body_pred = self._omega * np.exp(-lam_w * h)
        else:
            eff_dt_w = h
            omega_body_pred = self._omega.copy()

        p_pred = self._p + self._v * eff_dt_v
        R_pred = project_to_so3(self._R @ so3_exp(self._omega * eff_dt_w))
        omega_world_pred = R_pred @ omega_body_pred

        # Propagate covariance over horizon for uncertainty-aware intercept gating
        F, Q = self._build_F_and_Q(h, self._omega)
        P_pred = F @ self._P @ F.T + Q
        return se3_from_rp(R_pred, p_pred), v_pred, omega_world_pred, P_pred[:3, :3].copy()

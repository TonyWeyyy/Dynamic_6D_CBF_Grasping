"""Unit tests for SO(3)/SE(3) Lie group primitives and SE(3) Error-State Kalman Filter."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf.config import load_config
from dynamic_cbf.se3_ekf import (
    SE3EKF,
    se3_from_rp,
    se3_inv,
    skew,
    so3_exp,
    so3_left_jacobian,
    so3_left_jacobian_inv,
    so3_log,
    so3_right_jacobian,
    vee,
)


class TestSO3SE3Primitives(unittest.TestCase):
    def test_exp_log_roundtrip_small_normal_and_pi(self) -> None:
        rng = np.random.default_rng(123)
        test_vecs = [
            np.zeros(3),
            np.array([1e-9, -2e-9, 1.5e-9]),
            np.array([1e-5, 2e-5, -1e-5]),
            np.array([0.4, -0.7, 0.9]),
            np.array([np.pi - 1e-6, 0.0, 0.0]),
            np.array([0.0, -(np.pi - 2e-6), 0.0]),
            np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0) * (np.pi - 3e-6),
        ]
        for _ in range(25):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = rng.uniform(0.0, np.pi - 1e-3)
            test_vecs.append(axis * angle)

        for phi in test_vecs:
            R = so3_exp(phi)
            # Orthogonality & right-handedness
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)
            phi_rec = so3_log(R)
            R_rec = so3_exp(phi_rec)
            np.testing.assert_allclose(R_rec, R, atol=1e-6)
            if np.linalg.norm(phi) < np.pi - 1e-4:
                np.testing.assert_allclose(phi_rec, phi, atol=1e-7)

    def test_jacobians_and_se3_inv(self) -> None:
        for phi in [np.zeros(3), np.array([1e-8, 0.0, 0.0]), np.array([0.5, -0.3, 0.8])]:
            Jl = so3_left_jacobian(phi)
            Jl_inv = so3_left_jacobian_inv(phi)
            Jr = so3_right_jacobian(phi)
            np.testing.assert_allclose(Jl @ Jl_inv, np.eye(3), atol=1e-11)
            np.testing.assert_allclose(Jr, so3_exp(phi).T @ Jl, atol=1e-11)
            np.testing.assert_allclose(vee(skew(phi)), phi, atol=1e-14)

        T = se3_from_rp(so3_exp(np.array([0.3, -0.5, 0.2])), np.array([0.4, -0.2, 0.15]))
        np.testing.assert_allclose(T @ se3_inv(T), np.eye(4), atol=1e-12)


class TestSE3EKF(unittest.TestCase):
    def test_constant_twist_tracking_and_prediction_accuracy(self) -> None:
        cfg = load_config().ekf
        ekf = SE3EKF(cfg)
        rng = np.random.default_rng(77)

        dt = 1.0 / 30.0
        p_true = np.array([0.32, -0.15, 0.10], dtype=np.float64)
        R_true = so3_exp(np.array([0.1, -0.2, 0.3]))
        v_true = np.array([0.03, 0.08, -0.01], dtype=np.float64)
        omega_true = np.array([0.05, -0.04, 0.35], dtype=np.float64)

        pos_errs = []
        vel_errs = []
        omega_errs = []
        pred_errs_ekf = []
        pred_errs_zoh = []
        horizon = 0.30

        for k in range(90):
            t = k * dt
            p_k = p_true + v_true * t
            R_k = R_true @ so3_exp(omega_true * t)
            T_meas = se3_from_rp(
                R_k @ so3_exp(rng.normal(0.0, 0.02, size=3)),
                p_k + rng.normal(0.0, 0.003, size=3),
            )
            accepted, _ = ekf.update(T_meas, timestamp=t)
            self.assertTrue(accepted)

            if k >= 25:
                st = ekf.get_state()
                pos_errs.append(float(np.linalg.norm(st.p - p_k)))
                vel_errs.append(float(np.linalg.norm(st.v - v_true)))
                omega_errs.append(float(np.linalg.norm(st.omega - omega_true)))

                # Compare 0.30s lookahead prediction vs zero-order hold
                T_future_true = se3_from_rp(
                    R_true @ so3_exp(omega_true * (t + horizon)),
                    p_true + v_true * (t + horizon),
                )
                T_pred, _, _, P_pos = ekf.predict_pose(horizon, use_decay=False)
                pred_errs_ekf.append(float(np.linalg.norm(T_pred[:3, 3] - T_future_true[:3, 3])))
                pred_errs_zoh.append(float(np.linalg.norm(st.p - T_future_true[:3, 3])))
                # Covariance must remain symmetric PSD
                eigvals = np.linalg.eigvalsh(P_pos)
                self.assertTrue(np.all(eigvals > 0.0))

        self.assertLess(float(np.sqrt(np.mean(np.square(pos_errs)))), 0.005)
        self.assertLess(float(np.sqrt(np.mean(np.square(vel_errs)))), 0.020)
        self.assertLess(float(np.sqrt(np.mean(np.square(omega_errs)))), 0.12)
        # Predictive lookahead must dramatically beat zero-order hold (> 3x error reduction)
        self.assertLess(float(np.mean(pred_errs_ekf)), 0.35 * float(np.mean(pred_errs_zoh)))

    def test_mahalanobis_outlier_rejection_and_recovery(self) -> None:
        cfg = load_config().ekf
        ekf = SE3EKF(cfg)
        dt = 1.0 / 30.0
        v_true = np.array([0.0, 0.05, 0.0])

        for k in range(20):
            t = k * dt
            T = se3_from_rp(np.eye(3), np.array([0.33, -0.10, 0.09]) + v_true * t)
            ok, _ = ekf.update(T, timestamp=t)
            self.assertTrue(ok)

        st_before = ekf.get_state()
        # Inject sudden 25 cm tracking glitch
        T_glitch = se3_from_rp(so3_exp(np.array([0.6, 0.0, 0.0])), st_before.p + np.array([0.25, -0.15, 0.10]))
        ok_glitch, d2 = ekf.update(T_glitch, timestamp=20 * dt)
        self.assertFalse(ok_glitch)
        self.assertGreater(d2, cfg.mahalanobis_gate)
        # State should not jump toward glitch
        st_after = ekf.get_state()
        self.assertLess(float(np.linalg.norm(st_after.p - (st_before.p + v_true * dt))), 1e-3)

        # Sustained jump exceeding max_consecutive_rejects triggers automatic track re-init
        T_new = se3_from_rp(np.eye(3), np.array([0.38, 0.12, 0.11]))
        reinit_accepted = False
        for j in range(1, cfg.max_consecutive_rejects + 2):
            ok_j, _ = ekf.update(T_new, timestamp=(20 + j) * dt)
            if ok_j:
                reinit_accepted = True
                break
        self.assertTrue(reinit_accepted)
        np.testing.assert_allclose(ekf.get_state().p, T_new[:3, 3], atol=1e-6)

    def test_stale_occlusion_velocity_damping(self) -> None:
        cfg = load_config().ekf
        ekf = SE3EKF(cfg)
        p0 = np.array([0.40, 0.0, 0.05], dtype=np.float64)
        ekf.initialize(se3_from_rp(np.eye(3), p0), timestamp=0.0, v_init=np.array([0.10, 0.0, 0.15]))

        # Short normal inter-frame gap (< 0.25s) preserves full constant velocity
        st_fresh = ekf.predict_to(0.10, stale_decay_after_s=0.25, stale_vel_decay_rate=3.0)
        np.testing.assert_allclose(st_fresh.v, np.array([0.10, 0.0, 0.15]), atol=1e-9)

        # Prolonged 2.0s occlusion smoothly damps velocity near zero and bounds drift
        for step in range(1, 201):
            st = ekf.predict_to(0.10 + 0.01 * step, stale_decay_after_s=0.25, stale_vel_decay_rate=3.0)
        self.assertLess(float(np.linalg.norm(st.v)), 0.005)
        self.assertLess(float(np.linalg.norm(st.p - p0)), 0.12)


if __name__ == "__main__":
    unittest.main()

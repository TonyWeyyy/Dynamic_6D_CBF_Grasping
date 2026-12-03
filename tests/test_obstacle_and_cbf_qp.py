"""Unit tests for ArmKinematics, ObstacleFieldProcessor, and CBFQPController."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf.cbf_qp_controller import (
    ArmKinematics,
    CBFQPController,
    solve_preconditioned_qp,
)
from dynamic_cbf.config import load_config
from dynamic_cbf.obstacle_field import ObstacleFieldProcessor
from dynamic_cbf.sim_scenario import DynamicGraspSimulator, build_default_scenarios
from dynamic_cbf.tracker_6d import load_calibration


class TestKinematicsAndObstacleField(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        self.obs_proc = ObstacleFieldProcessor(self.kin, self.cfg.obstacle_field)

    def test_control_point_offset_jacobian_matches_finite_difference(self) -> None:
        q = np.array([0.25, 1.35, 1.40, -1.05, 0.15, -0.30], dtype=np.float64)
        cps = self.kin.get_control_points(q)
        eps = 1e-6
        for cp_idx, (_, _, J_analytic) in enumerate(cps):
            J_fd = np.zeros((3, 6), dtype=np.float64)
            for j in range(6):
                dq = np.zeros(6)
                dq[j] = eps
                p_plus = self.kin.get_control_points(q + dq)[cp_idx][1]
                p_minus = self.kin.get_control_points(q - dq)[cp_idx][1]
                J_fd[:, j] = (p_plus - p_minus) / (2.0 * eps)
            np.testing.assert_allclose(J_analytic, J_fd, atol=1e-5)

    def test_self_masking_and_target_masking_preserve_real_obstacle(self) -> None:
        q = self.cfg.robot.ready_q.copy()
        self.kin.update(q)
        T_ee = self.kin.get_ee_pose(q)
        p_ee = T_ee[:3, 3]

        # 1) Points sitting directly on robot links (should be masked!)
        self_centers, _ = self.kin.get_self_mask_spheres(
            q, self.cfg.obstacle_field.self_mask_links, segment_samples=2, already_updated=True
        )
        # 2) Points on the tracked grasp target (should be masked!)
        p_target = np.array([0.34, 0.0, 0.09], dtype=np.float64)
        target_pts = p_target[None, :] + np.array([[0, 0, 0], [0.02, 0, 0], [-0.02, 0, 0.01]])
        # 3) Real intruding obstacle 10 cm from TCP in +y (MUST be kept!)
        p_hand = p_ee + np.array([0.0, 0.10, 0.0])
        hand_pts = p_hand[None, :] + np.array([[0, 0, 0], [0, 0.01, 0], [0, 0, 0.01]])

        all_pts = np.vstack([self_centers, target_pts, hand_pts])
        res = self.obs_proc.process_points(all_pts, q, target_pos_base=p_target, timestamp=0.0)

        self.assertGreaterEqual(res.self_masked_count, self_centers.shape[0] - 2)
        self.assertEqual(res.target_masked_count, target_pts.shape[0])
        self.assertGreater(res.obstacle_points_base.shape[0], 0)
        # Closest remaining obstacle point must be near p_hand
        dists_to_hand = np.linalg.norm(res.obstacle_points_base - p_hand[None, :], axis=1)
        self.assertLess(float(np.min(dists_to_hand)), 0.02)

    def test_depth_backprojection_with_real_calibration(self) -> None:
        calib = load_calibration(self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path)
        q = self.cfg.robot.ready_q.copy()
        T_ee = self.kin.get_ee_pose(q)
        T_cam2base = T_ee @ calib.T_cam2tcp

        # Synthesize a depth patch corresponding to a known obstacle in front of the camera
        p_obs_cam = np.array([0.02, -0.05, 0.28], dtype=np.float64)
        p_obs_base_true = T_cam2base[:3, :3] @ p_obs_cam + T_cam2base[:3, 3]
        uv = calib.K @ p_obs_cam
        u = int(round(uv[0] / uv[2]))
        v = int(round(uv[1] / uv[2]))
        w, h = calib.resolution
        depth_mm = np.zeros((h, w), dtype=np.uint16)
        depth_mm[max(0, v - 12) : min(h, v + 12), max(0, u - 12) : min(w, u + 12)] = int(
            round(p_obs_cam[2] * 1000.0)
        )

        res = self.obs_proc.process_depth(
            depth_mm, calib.K, T_cam2base, q, target_pos_base=None, timestamp=0.0
        )
        self.assertGreater(res.obstacle_points_base.shape[0], 0)
        mean_pt = np.mean(res.obstacle_points_base, axis=0)
        self.assertLess(float(np.linalg.norm(mean_pt - p_obs_base_true)), 0.015)

    def test_flat_top_target_mask_and_rolling_obstacle_memory(self) -> None:
        q = self.cfg.robot.ready_q.copy()
        p_target = np.array([0.40, 0.0, 0.05], dtype=np.float64)
        # Board edge (7 cm from center) and box body beneath must be masked,
        # while a hand hovering 4.5 cm directly ABOVE the board MUST remain visible!
        pts = np.array(
            [
                [0.47, 0.0, 0.05],     # board edge -> masked
                [0.40, 0.0, 0.035],    # box body beneath -> masked
                [0.40, 0.0, 0.095],    # hand 4.5 cm above target -> KEPT!
            ],
            dtype=np.float64,
        )
        self.obs_proc.reset_temporal_state()
        r0 = self.obs_proc.process_points(
            pts, q, target_pos_base=p_target, timestamp=1.00, memory_horizon_s=0.35
        )
        self.assertEqual(r0.target_masked_count, 2)
        self.assertEqual(r0.obstacle_points_base.shape[0], 1)

        # Next frame: hand briefly enters blind zone (0 raw pts), memory retains it at t=1.20s
        r1 = self.obs_proc.process_points(
            np.empty((0, 3)), q, target_pos_base=p_target, timestamp=1.20, memory_horizon_s=0.35
        )
        self.assertEqual(r1.obstacle_points_base.shape[0], 1)

        # After memory horizon expires (t=1.40s), obstacle clears cleanly
        r2 = self.obs_proc.process_points(
            np.empty((0, 3)), q, target_pos_base=p_target, timestamp=1.40, memory_horizon_s=0.35
        )
        self.assertEqual(r2.obstacle_points_base.shape[0], 0)

    def test_bottom_gripper_finger_mask_and_ray_carved_memory(self) -> None:
        calib = load_calibration(self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path)
        q = self.cfg.robot.ready_q.copy()
        T_ee = self.kin.get_ee_pose(q)
        T_cam2base = T_ee @ calib.T_cam2tcp
        w, h = calib.resolution

        # 1) Wrapped-stereo gripper finger artifact at (u=419, v=652, z=182mm) must be masked out!
        depth_finger = np.zeros((h, w), dtype=np.uint16)
        depth_finger[630:680, 390:450] = 182
        self.obs_proc.reset_temporal_state()
        r_finger = self.obs_proc.process_depth(
            depth_finger,
            calib.K,
            T_cam2base,
            q,
            target_pos_base=None,
            timestamp=1.00,
            depth_min_m=self.cfg.camera.depth_min_m,
            depth_max_m=self.cfg.camera.depth_max_m,
        )
        self.assertEqual(r_finger.obstacle_points_base.shape[0], 0)

        # 2) Real hand patch in center-upper image (z=260mm) must be detected!
        p_hand_cam = np.array([0.02, -0.04, 0.26], dtype=np.float64)
        uv = calib.K @ p_hand_cam
        u, v = int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))
        depth_hand = np.full((h, w), 550, dtype=np.uint16)
        depth_hand[v - 20 : v + 20, u - 20 : u + 20] = 260
        r_hand = self.obs_proc.process_depth(
            depth_hand,
            calib.K,
            T_cam2base,
            q,
            target_pos_base=None,
            timestamp=1.03,
            depth_min_m=self.cfg.camera.depth_min_m,
            depth_max_m=self.cfg.camera.depth_max_m,
        )
        self.assertGreater(r_hand.obstacle_points_base.shape[0], 0)

        # 3) Hand ducks into invalid near-field (depth=0 at hand pixels): memory RETAINS it!
        depth_blind = np.zeros((h, w), dtype=np.uint16)
        r_blind = self.obs_proc.process_depth(
            depth_blind,
            calib.K,
            T_cam2base,
            q,
            target_pos_base=None,
            timestamp=1.10,
            depth_min_m=self.cfg.camera.depth_min_m,
            depth_max_m=self.cfg.camera.depth_max_m,
        )
        self.assertGreater(r_blind.obstacle_points_base.shape[0], 0)

        # 4) Hand leaves and camera sees empty space behind it (depth=550mm): ray carving CLEARS it immediately!
        depth_clear = np.full((h, w), 550, dtype=np.uint16)
        # Put background below table filter by using far wall 1.40m (outside workspace_max x=0.65)
        depth_clear[:, :] = 1400
        r_clear = self.obs_proc.process_depth(
            depth_clear,
            calib.K,
            T_cam2base,
            q,
            target_pos_base=None,
            timestamp=1.13,
            depth_min_m=self.cfg.camera.depth_min_m,
            depth_max_m=self.cfg.camera.depth_max_m,
        )
        self.assertEqual(r_clear.obstacle_points_base.shape[0], 0)


class TestCBFQPController(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        self.obs_proc = ObstacleFieldProcessor(self.kin, self.cfg.obstacle_field)
        self.ctrl = CBFQPController(
            self.kin, self.cfg.cbf_qp, self.cfg.robot, table_z_m=self.cfg.obstacle_field.table_z_m
        )

    def test_preconditioned_qp_handles_collinear_rows_and_high_slack(self) -> None:
        rng = np.random.default_rng(19)
        D = np.array([1, 1, 1, 1, 1, 1, 12000.0, 25000.0], dtype=np.float64)
        lb = np.array([-0.5] * 6 + [0.0, 0.0])
        ub = np.array([0.5] * 6 + [np.inf, np.inf])
        for _ in range(40):
            z0 = np.concatenate([rng.uniform(-0.8, 0.8, size=6), [0.0, 0.0]])
            A = rng.normal(size=(16, 8))
            A[1] = A[0] * 1.0001
            A[2] = A[0]
            A[:, 6] = 1.0
            A[:, 7] = 0.0
            A[-1, 6] = 0.0
            A[-1, 7] = 1.0
            b = rng.uniform(-0.4, 1.2, size=16)
            z, ok = solve_preconditioned_qp(D, z0, A, b, lb, ub)
            self.assertTrue(ok)
            self.assertLess(float(np.max(np.maximum(0.0, b - A @ z))), 1e-6)
            self.assertTrue(np.all(z >= lb - 1e-9))
            self.assertTrue(np.all(z <= ub + 1e-9))

    def test_velocity_cap_joint_limits_and_tabletop_cbf_invariance(self) -> None:
        # 1) Joint-limit invariance under adversarial velocity pushing beyond upper/lower limits
        q = self.cfg.robot.ready_q.copy()
        q[0] = self.kin.q_upper[0] - 0.06  # right near upper limit
        q[1] = self.kin.q_lower[1] + 0.06  # right near lower limit
        dt = 0.01
        for _ in range(150):
            dq_adv = np.array([2.0, -2.0, 0.0, 0.0, 0.0, 0.0])
            res = self.ctrl.solve(q, dq_adv, obstacle_query=None, enable_cbf=True)
            self.assertLessEqual(float(np.max(np.abs(res.dq_safe))), self.cfg.robot.max_joint_vel_rad_s + 1e-6)
            q = q + res.dq_safe * dt
            self.assertTrue(np.all(q >= self.kin.q_lower))
            self.assertTrue(np.all(q <= self.kin.q_upper))

        # 2) Tabletop z-height barrier prevents crashing into z = 0 under downward push
        q_tab = np.array([0.0, 1.35, 1.05, -0.75, 0.0, 0.0], dtype=np.float64)
        for _ in range(200):
            T_ee, J_ee = self.kin.get_ee_pose_and_jacobian(q_tab)
            # Adversarial pure downward velocity command (-0.25 m/s in Z)
            v_down = np.array([0.0, 0.0, -0.25, 0.0, 0.0, 0.0])
            dq_down = J_ee.T @ np.linalg.solve(J_ee @ J_ee.T + 1e-3 * np.eye(6), v_down)
            res = self.ctrl.solve(q_tab, dq_down, obstacle_query=None, enable_cbf=True)
            q_tab = np.clip(q_tab + res.dq_safe * dt, self.kin.q_lower, self.kin.q_upper)
            z_ee = float(self.kin.get_ee_pose(q_tab)[2, 3])
            self.assertGreaterEqual(
                z_ee,
                self.cfg.obstacle_field.table_z_m + self.cfg.cbf_qp.table_safety_margin_m - 0.004,
            )

    def test_cbf_qp_prevents_intruding_hand_collision_where_naive_clik_collides(self) -> None:
        sim = DynamicGraspSimulator(self.cfg)
        scens = build_default_scenarios()

        for name in ("intruding_hand_linear", "curved_target_fast_hand"):
            sc = scens[name]
            m_naive = sim.run(sc, enable_cbf=False, enable_prediction=True)
            m_cbf = sim.run(sc, enable_cbf=True, enable_prediction=True)

            # Naive CLIK must genuinely collide in the obstacle scenario
            self.assertGreater(m_naive.collision_steps, 50)
            self.assertLess(m_naive.min_obstacle_clearance_m, -0.02)

            # CBF-QP must achieve ZERO collisions, full dynamic intercept, fast solve, & strict vel bounds
            self.assertEqual(m_cbf.collision_steps, 0)
            self.assertGreater(m_cbf.min_obstacle_clearance_m, 0.01)
            self.assertTrue(m_cbf.intercept_success)
            self.assertEqual(m_cbf.final_state, "DONE")
            self.assertLess(m_cbf.avg_qp_solve_ms, 10.0)
            self.assertLessEqual(m_cbf.max_joint_vel_rad_s, self.cfg.robot.max_joint_vel_rad_s + 1e-5)
            self.assertEqual(m_cbf.joint_limit_violations, 0)


if __name__ == "__main__":
    unittest.main()

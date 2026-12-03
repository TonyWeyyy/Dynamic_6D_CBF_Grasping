"""Unit tests for 6D trackers, intercept planner ablation, and brakeless safe_home."""

from __future__ import annotations

import os
import signal
import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf.anygrasp_planner import (
    AnyGraspCandidate,
    fuse_depth_frames,
    rotation_matrix_to_euler_zyx,
    select_best_anygrasp_plan,
    width_to_gripper_open_rad,
)
from dynamic_cbf.cbf_qp_controller import ArmKinematics
from dynamic_cbf.config import load_config
from dynamic_cbf.intercept_planner import InterceptPlanner, InterceptState
from dynamic_cbf.place_planner import (
    build_place_plan_from_detection,
    build_place_plan_from_xyz,
    estimate_container_center_and_extent,
)
from dynamic_cbf.real_runner import (
    DynamicGraspRunner,
    MockGemini2Camera,
    MockRebotArm,
    RSForceGripperController,
    cradle_zero_fade,
    generate_cosine_ramp,
    is_target_corridor_clear,
)
from dynamic_cbf.se3_ekf import SE3EKF, se3_from_rp, se3_inv, so3_exp, so3_log
from dynamic_cbf.sim_scenario import DynamicGraspSimulator, build_default_scenarios
from dynamic_cbf.tracker_6d import (
    ArUcoDepthTracker,
    FoundationPoseClientTracker,
    Open3DPointCloudICPTracker,
    YoloEICPTracker,
    load_calibration,
)


class TestTrackers6D(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        self.kin = ArmKinematics(self.cfg.robot.urdf_path)

    def test_aruco_depth_tracker_recovers_pose_from_synthetic_gemini2_frame(self) -> None:
        cam = MockGemini2Camera(self.calib, marker_length_m=0.05, marker_id=0, inject_hand=False)
        cam.open()
        T_cam2base = self.kin.get_ee_pose(self.cfg.robot.ready_q) @ self.calib.T_cam2tcp
        color, depth_mm, T_true = cam.render_frame(T_cam2base, t_s=1.0)

        tracker = ArUcoDepthTracker(
            K=self.calib.K,
            D=self.calib.D,
            marker_length_m=0.05,
            marker_id=0,
            dict_name="DICT_4X4_50",
        )
        res = tracker.track(color, depth_mm, T_cam2base)
        self.assertTrue(res.success)
        self.assertIsNotNone(res.T_obj2base)
        pos_err = float(np.linalg.norm(res.T_obj2base[:3, 3] - T_true[:3, 3]))
        rot_err_deg = float(np.degrees(np.linalg.norm(so3_log(res.T_obj2base[:3, :3].T @ T_true[:3, :3]))))
        self.assertLess(pos_err, 0.010)
        self.assertLess(rot_err_deg, 5.0)

    def test_open3d_icp_tracker_tracks_rigid_6d_motion(self) -> None:
        # Build synthetic 3D box surface cloud and project into depth image
        K = self.calib.K
        w, h = self.calib.resolution
        T_cam2base = self.kin.get_ee_pose(self.cfg.robot.ready_q) @ self.calib.T_cam2tcp

        xs = np.linspace(-0.04, 0.04, 18)
        ys = np.linspace(-0.03, 0.03, 14)
        gx, gy = np.meshgrid(xs, ys)
        top_face = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, 0.025)))
        front_face = np.column_stack((np.full(ys.size * 8, 0.04), np.tile(ys, 8), np.repeat(np.linspace(-0.02, 0.025, 8), ys.size)))
        side_face = np.column_stack((np.tile(xs, 8), np.full(xs.size * 8, 0.03), np.repeat(np.linspace(-0.02, 0.025, 8), xs.size)))
        model_pts = np.vstack([top_face, front_face, side_face])

        def render_depth_for_pose(T_obj2base: np.ndarray) -> np.ndarray:
            T_obj2cam = se3_inv(T_cam2base) @ T_obj2base
            pts_cam = (T_obj2cam[:3, :3] @ model_pts.T).T + T_obj2cam[:3, 3]
            depth_mm = np.zeros((h, w), dtype=np.uint16)
            uv = (K @ pts_cam.T).T
            us = np.rint(uv[:, 0] / uv[:, 2]).astype(int)
            vs = np.rint(uv[:, 1] / uv[:, 2]).astype(int)
            for u, v, z in zip(us, vs, pts_cam[:, 2]):
                if 2 <= u < w - 2 and 2 <= v < h - 2 and z > 0.12:
                    z_mm = int(round(z * 1000.0))
                    depth_mm[v - 1 : v + 2, u - 1 : u + 2] = z_mm
            return depth_mm

        tracker = Open3DPointCloudICPTracker(
            K=K, voxel_size_m=0.004, max_correspondence_dist_m=0.04, min_fitness=0.35, stride=1
        )
        tracker.set_template_points(model_pts)

        T0 = se3_from_rp(so3_exp(np.array([0.0, 0.0, 0.1])), np.array([0.36, 0.0, 0.09]))
        T1 = se3_from_rp(so3_exp(np.array([0.0, 0.0, 0.22])), np.array([0.368, 0.012, 0.092]))
        depth1 = render_depth_for_pose(T1)
        res = tracker.track(np.zeros((h, w, 3), dtype=np.uint8), depth1, T_cam2base, T_prior_obj2base=T0)
        self.assertTrue(res.success)
        self.assertIsNotNone(res.T_obj2base)
        pos_err = float(np.linalg.norm(res.T_obj2base[:3, 3] - T1[:3, 3]))
        rot_err_deg = float(np.degrees(np.linalg.norm(so3_log(res.T_obj2base[:3, :3].T @ T1[:3, :3]))))
        self.assertLess(pos_err, 0.008)
        self.assertLess(rot_err_deg, 6.0)

    def test_foundationpose_client_protocol_and_fallback(self) -> None:
        routes_called = []
        T_cam2base = self.kin.get_ee_pose(self.cfg.robot.ready_q) @ self.calib.T_cam2tcp
        T_fake_cam = se3_from_rp(np.eye(3), np.array([0.0, 0.0, 0.30]))

        def mock_transport(route: str, payload: dict) -> dict:
            routes_called.append(route)
            self.assertIn("K", payload)
            return {"ok": True, "T_obj2cam": T_fake_cam.tolist(), "confidence": 0.96}

        client = FoundationPoseClientTracker(
            K=self.calib.K,
            mesh_name="cube",
            transport_fn=mock_transport,
        )
        color = np.zeros((64, 64, 3), dtype=np.uint8)
        depth = np.full((64, 64), 300, dtype=np.uint16)

        r1 = client.track(color, depth, T_cam2base)
        r2 = client.track(color, depth, T_cam2base)
        self.assertTrue(r1.success and r2.success)
        self.assertEqual(routes_called, ["register", "track_one"])
        np.testing.assert_allclose(r2.T_obj2base, T_cam2base @ T_fake_cam, atol=1e-6)

        # Fallback test when server is unreachable
        def failing_transport(_route: str, _payload: dict) -> dict:
            raise TimeoutError("server offline")

        cam = MockGemini2Camera(self.calib, inject_hand=False)
        cam.open()
        c_img, d_img, _ = cam.render_frame(T_cam2base, t_s=0.5)
        aruco_fb = ArUcoDepthTracker(self.calib.K, self.calib.D)
        client_fb = FoundationPoseClientTracker(
            K=self.calib.K,
            fallback_tracker=aruco_fb,
            transport_fn=failing_transport,
        )
        r_fb = client_fb.track(c_img, d_img, T_cam2base)
        self.assertTrue(r_fb.success)
        self.assertEqual(r_fb.source, "foundationpose_fallback:aruco")

    def test_yoloe_icp_tracker_semantic_mask_reacquisition_and_dynamic_extent(self) -> None:
        from dynamic_cbf.obstacle_field import ObstacleFieldProcessor

        K = self.calib.K
        w, h = self.calib.resolution
        T_cam2base = self.kin.get_ee_pose(self.cfg.robot.ready_q) @ self.calib.T_cam2tcp

        # Synthetic tall cup/box cloud (8 cm wide, 9 cm tall) + distractor clutter outside workspace
        xs = np.linspace(-0.035, 0.035, 16)
        ys = np.linspace(-0.025, 0.025, 12)
        gx, gy = np.meshgrid(xs, ys)
        top_face = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, 0.045)))
        front_face = np.column_stack(
            (np.full(ys.size * 10, 0.035), np.tile(ys, 10), np.repeat(np.linspace(-0.045, 0.045, 10), ys.size))
        )
        obj_pts = np.vstack([top_face, front_face])

        def render_depth_and_mask(T_obj2base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            T_obj2cam = se3_inv(T_cam2base) @ T_obj2base
            pts_cam = (T_obj2cam[:3, :3] @ obj_pts.T).T + T_obj2cam[:3, 3]
            depth_mm = np.zeros((h, w), dtype=np.uint16)
            mask = np.zeros((h, w), dtype=np.uint8)
            uv = (K @ pts_cam.T).T
            us = np.rint(uv[:, 0] / uv[:, 2]).astype(int)
            vs = np.rint(uv[:, 1] / uv[:, 2]).astype(int)
            for u, v, z in zip(us, vs, pts_cam[:, 2]):
                if 3 <= u < w - 3 and 3 <= v < h - 3 and z > 0.16:
                    depth_mm[v - 2 : v + 3, u - 2 : u + 3] = int(round(z * 1000.0))
                    mask[v - 2 : v + 3, u - 2 : u + 3] = 1
            # Inject bottom-strip gripper-finger artifact (must be ignored!)
            depth_mm[640:690, 400:460] = 180
            return depth_mm, mask

        icp = Open3DPointCloudICPTracker(
            K=K,
            voxel_size_m=0.004,
            max_correspondence_dist_m=0.04,
            min_fitness=0.25,
            stride=1,
            workspace_min_m=np.array([0.20, -0.28, 0.01]),
            workspace_max_m=np.array([0.52, 0.28, 0.30]),
            allow_centroid_pca_fallback=True,
        )

        mask_box = {"mask": np.zeros((h, w), dtype=np.uint8)}

        def fake_detector(_color: np.ndarray):
            # Include a false-positive mask sitting in the bottom gripper strip + the real object
            bad_mask = np.zeros((h, w), dtype=np.uint8)
            bad_mask[640:690, 400:460] = 1
            return [("cup", 0.99, bad_mask), ("cup", 0.88, mask_box["mask"])]

        tracker = YoloEICPTracker(
            K=K,
            target_classes=["cup"],
            icp_tracker=icp,
            detector_fn=fake_detector,
        )

        # Frame 1: initial acquisition at [0.36, -0.02, 0.065]
        T0 = se3_from_rp(np.eye(3), np.array([0.36, -0.02, 0.065]))
        d0, m0 = render_depth_and_mask(T0)
        mask_box["mask"] = m0
        r0 = tracker.track(np.zeros((h, w, 3), dtype=np.uint8), d0, T_cam2base)
        self.assertTrue(r0.success)
        self.assertEqual(r0.label, "cup")
        self.assertIsNotNone(r0.object_radius_m)
        self.assertIsNotNone(r0.object_top_z_m)
        self.assertLess(float(np.linalg.norm(r0.T_obj2base[:3, 3] - T0[:3, 3])), 0.03)

        # Frame 2: object jumped 12 cm laterally (e.g. moved during hand occlusion) -> re-acquires cleanly!
        T1 = se3_from_rp(so3_exp(np.array([0.0, 0.0, 0.20])), np.array([0.38, 0.10, 0.065]))
        d1, m1 = render_depth_and_mask(T1)
        mask_box["mask"] = m1
        r1 = tracker.track(np.zeros((h, w, 3), dtype=np.uint8), d1, T_cam2base, T_prior_obj2base=r0.T_obj2base)
        self.assertTrue(r1.success)
        self.assertLess(float(np.linalg.norm(r1.T_obj2base[:3, 3] - T1[:3, 3])), 0.03)

        # Dynamic target extent masks the tall cup's top rim (z=0.11m) while keeping a hand above (z=0.16m) visible!
        obs_proc = ObstacleFieldProcessor(self.kin, self.cfg.obstacle_field)
        pts_test = np.array(
            [
                [0.38, 0.10, 0.110],  # cup rim -> masked by dynamic target_top_z_m
                [0.38, 0.10, 0.165],  # hand 5.5 cm above cup rim -> KEPT!
            ],
            dtype=np.float64,
        )
        obs = obs_proc.process_points(
            pts_test,
            self.cfg.robot.ready_q,
            target_pos_base=r1.T_obj2base[:3, 3],
            target_radius_m=float(np.clip(r1.object_radius_m + 0.025, 0.055, 0.130)),
            target_top_z_m=r1.object_top_z_m,
            timestamp=1.0,
        )
        self.assertEqual(obs.target_masked_count, 1)
        self.assertEqual(obs.obstacle_points_base.shape[0], 1)

    def test_preview_hud_renderer_handles_all_overlays(self) -> None:
        from dynamic_cbf.visualizer import render_preview_frame

        w, h = self.calib.resolution
        color = np.full((h, w, 3), 120, dtype=np.uint8)
        depth = np.full((h, w), 350, dtype=np.uint16)
        T_cam2base = self.kin.get_ee_pose(self.cfg.robot.ready_q) @ self.calib.T_cam2tcp
        T_tgt = se3_from_rp(np.eye(3), np.array([0.40, 0.0, 0.05]))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[260:380, 560:700] = 1
        corners = np.array([[580, 280], [680, 280], [680, 360], [580, 360]], dtype=np.float64)
        obs_pts = np.array([[0.38, 0.06, 0.12], [0.42, -0.05, 0.14]], dtype=np.float64)

        T_grasp_vis = se3_from_rp(
            np.array([[0.35, 0.0, 0.9367], [0.0, 1.0, 0.0], [-0.9367, 0.0, 0.35]]),
            np.array([0.40, 0.0, 0.055]),
        )
        out = render_preview_frame(
            color,
            depth,
            self.calib.K,
            T_cam2base,
            state="VELOCITY_MATCH",
            tracker_type="yoloe_icp",
            tracker_hits=20,
            vision_frames=22,
            T_tgt_base=T_tgt,
            p_pred_base=np.array([0.42, 0.02, 0.05]),
            T_grasp_base=T_grasp_vis,
            grasp_width_m=0.052,
            grasp_depth_m=0.020,
            grasp_score=0.48,
            anygrasp_status="AG s=0.48 w=5.2cm",
            gripper_status="HOLD",
            ee_z_m=0.18,
            obs_points_base=obs_pts,
            closest_obs_point=obs_pts[0],
            closest_obs_frame="gripper_end",
            min_clr_m=0.048,
            qp_ms=0.12,
            dq_max=0.40,
            label="green block",
            conf=0.84,
            mask_u8=mask,
            aruco_corners=corners,
            all_detections=[("green block", 0.84, (560, 260, 700, 380))],
            fps=29.5,
            show_depth_pip=True,
        )
        self.assertEqual(out.shape, (540, 960, 3))
        self.assertEqual(out.dtype, np.uint8)
        # Ensure HUD and overlays actually modified the uniform gray image
        self.assertGreater(float(np.std(out)), 15.0)


class TestInterceptAndBrakelessSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()

    def test_ekf_predictive_intercept_outperforms_reactive_baseline(self) -> None:
        sim = DynamicGraspSimulator(self.cfg)
        sc = build_default_scenarios()["fast_conveyor_ekf_ablation"]
        m_nopred = sim.run(sc, enable_cbf=True, enable_prediction=False)
        m_pred = sim.run(sc, enable_cbf=True, enable_prediction=True)

        self.assertFalse(m_nopred.intercept_success)
        self.assertTrue(m_pred.intercept_success)
        self.assertEqual(m_pred.final_state, "DONE")
        self.assertIsNotNone(m_pred.grasp_time_s)
        self.assertLess(m_pred.grasp_time_s, 3.0)

    def test_dry_run_end_to_end_and_cosine_ramp_velocity_bound(self) -> None:
        traj = generate_cosine_ramp(
            self.cfg.robot.ready_q,
            self.cfg.robot.park_q,
            max_vel_rad_s=self.cfg.robot.safe_home_vel_rad_s,
            rate_hz=100.0,
        )
        max_step_vel = float(np.max(np.abs(np.diff(traj, axis=0))) * 100.0)
        self.assertLessEqual(max_step_vel, self.cfg.robot.safe_home_vel_rad_s + 0.01)
        np.testing.assert_allclose(traj[-1], self.cfg.robot.park_q, atol=1e-9)

        cfg_dry = load_config()
        cfg_dry.tracker["aruco"]["marker_length_m"] = 0.05
        runner = DynamicGraspRunner(
            cfg_dry, mode="dry-run", tracker_type="aruco", max_duration_s=8.0
        )
        rep = runner.run(install_signal_handlers=False, fast_dry_run=True)
        self.assertEqual(rep.final_state, "DONE")
        self.assertTrue(rep.safe_home_executed)
        self.assertGreater(rep.safe_home_steps, 100)
        self.assertLessEqual(rep.max_joint_vel_rad_s, self.cfg.robot.max_joint_vel_rad_s + 1e-5)
        self.assertGreater(rep.tracker_hits, 10)
        self.assertIsNone(rep.exception_caught)

    def test_brakeless_safe_home_executes_on_mid_run_exception(self) -> None:
        mock_arm = MockRebotArm(self.cfg)

        def fail_at_step_30(step: int) -> None:
            if step == 30:
                raise RuntimeError("simulated sensor disconnect")

        runner = DynamicGraspRunner(
            self.cfg,
            mode="dry-run",
            tracker_type="aruco",
            robot=mock_arm,
            max_duration_s=5.0,
            step_hook=fail_at_step_30,
        )
        rep = runner.run(install_signal_handlers=False, fast_dry_run=True)

        self.assertIsNotNone(rep.exception_caught)
        self.assertIn("simulated sensor disconnect", rep.exception_caught)
        self.assertTrue(rep.safe_home_executed)
        self.assertTrue(mock_arm.disabled)
        self.assertFalse(mock_arm.connected)
        # Robot MUST be parked smoothly at park_q before disable!
        np.testing.assert_allclose(mock_arm.q, self.cfg.robot.park_q, atol=1e-4)
        # Verify smooth ramp velocities never spiked during safe_home
        cmds = np.asarray(mock_arm.command_history)
        step_vels = np.max(np.abs(np.diff(cmds, axis=0)), axis=1) * self.cfg.robot.control_rate_hz
        self.assertLessEqual(float(np.max(step_vels)), self.cfg.robot.hard_max_joint_vel_rad_s + 0.02)

    def test_brakeless_safe_home_executes_on_sigint(self) -> None:
        mock_arm = MockRebotArm(self.cfg)

        def send_sigint_at_step_25(step: int) -> None:
            if step == 25:
                os.kill(os.getpid(), signal.SIGINT)

        runner = DynamicGraspRunner(
            self.cfg,
            mode="dry-run",
            tracker_type="aruco",
            robot=mock_arm,
            max_duration_s=5.0,
            step_hook=send_sigint_at_step_25,
        )
        rep = runner.run(install_signal_handlers=True, fast_dry_run=True)

        self.assertTrue(rep.stopped_by_signal)
        self.assertTrue(rep.safe_home_executed)
        self.assertTrue(mock_arm.disabled)
        np.testing.assert_allclose(mock_arm.q, self.cfg.robot.park_q, atol=1e-4)
        self.assertAlmostEqual(mock_arm.gripper_rad, self.cfg.robot.gripper_park_rad, places=4)

    def test_gravity_sag_does_not_cause_integrator_droop(self) -> None:
        class SaggingMockArm(MockRebotArm):
            def __init__(self, cfg) -> None:
                super().__init__(cfg)
                self.sag = np.array([0.0, 0.04, 0.04, 0.03, 0.0, 0.0], dtype=np.float64)

            def get_arm_positions(self) -> np.ndarray:
                return self.q - self.sag

        for hold_only in (True, False):
            mock_arm = SaggingMockArm(self.cfg)
            pre_home_qs = []

            def _hook(step: int, arm=mock_arm, buf=pre_home_qs) -> None:
                if step == 0 and runner._camera is not None:
                    runner._camera.inject_hand = False
                buf.append(arm.q.copy())

            runner = DynamicGraspRunner(
                self.cfg,
                mode="dry-run",
                tracker_type="aruco",
                robot=mock_arm,
                max_duration_s=2.0,
                hold_only=hold_only,
                step_hook=_hook,
            )
            if not hold_only:
                # Keep planner in SEARCH (no target) so any integrator droop would show up
                runner.tracker.track = lambda *_args, **_kwargs: type(
                    "NoHit", (), {"success": False, "T_obj2base": None}
                )()

            rep = runner.run(install_signal_handlers=False, fast_dry_run=True)
            self.assertTrue(rep.safe_home_executed)
            self.assertIsNone(rep.exception_caught)
            self.assertGreater(len(pre_home_qs), 50)
            max_dev = max(
                float(np.max(np.abs(q - self.cfg.robot.ready_q))) for q in pre_home_qs
            )
            self.assertLess(max_dev, 0.05)

    def test_hold_only_mode_holds_ready_and_safe_homes(self) -> None:
        mock_arm = MockRebotArm(self.cfg)
        runner = DynamicGraspRunner(
            self.cfg,
            mode="dry-run",
            tracker_type="aruco",
            robot=mock_arm,
            max_duration_s=1.5,
            hold_only=True,
        )
        rep = runner.run(install_signal_handlers=False, fast_dry_run=True)
        self.assertTrue(rep.safe_home_executed)
        self.assertGreater(rep.tracker_hits, 0)
        self.assertEqual(rep.final_state, "SEARCH")
        self.assertIsNone(rep.exception_caught)
        np.testing.assert_allclose(mock_arm.q, self.cfg.robot.park_q, atol=1e-4)
        self.assertAlmostEqual(mock_arm.gripper_rad, self.cfg.robot.gripper_park_rad, places=4)

    def test_cradle_zero_fade_zeros_gravity_at_park_pose(self) -> None:
        self.assertEqual(cradle_zero_fade(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])), 0.0)
        self.assertEqual(cradle_zero_fade(np.array([0.0, 0.03, 0.03, 0.0, 0.0, 0.0])), 0.0)
        mid = cradle_zero_fade(np.array([0.0, 0.08, 0.05, 0.0, 0.0, 0.0]))
        self.assertGreater(mid, 0.0)
        self.assertLess(mid, 1.0)
        self.assertEqual(cradle_zero_fade(np.array([0.0, 0.13, 0.13, 0.0, 0.0, 0.0])), 1.0)

    def test_recover_on_abort_returns_to_search_instead_of_exiting(self) -> None:
        cfg_slow = load_config()
        cfg_slow.robot.max_joint_vel_rad_s = 0.20
        mock_arm = MockRebotArm(cfg_slow)
        runner = DynamicGraspRunner(
            cfg_slow,
            mode="dry-run",
            tracker_type="aruco",
            robot=mock_arm,
            max_duration_s=4.5,
            recover_on_abort=True,
        )
        orig_track = runner.tracker.track
        step_box = {"step": 0, "saw_track": False, "saw_recovery": False}

        def _hook(step: int) -> None:
            step_box["step"] = step
            if step == 0 and runner._camera is not None:
                runner._camera.inject_hand = False
            if runner.planner.state.value == "TRACK_APPROACH":
                step_box["saw_track"] = True
            if step_box["saw_track"] and runner.planner.state.value == "SEARCH":
                step_box["saw_recovery"] = True

        def _occluded_track(*args, **kwargs):
            # Allow initial lock (steps 0..20), then simulate 1.8s occlusion (21..200)
            if 21 <= step_box["step"] <= 200:
                return type("Occluded", (), {"success": False, "T_obj2base": None})()
            return orig_track(*args, **kwargs)

        runner._step_hook = _hook
        runner.tracker.track = _occluded_track
        rep = runner.run(install_signal_handlers=False, fast_dry_run=True)

        self.assertTrue(rep.safe_home_executed)
        self.assertIsNone(rep.exception_caught)
        self.assertNotEqual(rep.final_state, "ABORTED")
        self.assertGreater(rep.total_control_steps, 200)
        self.assertTrue(step_box["saw_track"])
        self.assertTrue(step_box["saw_recovery"])

    def test_close_range_fov_exit_commits_to_velocity_match_without_stalling(self) -> None:
        cfg = load_config()
        planner = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True)
        ekf = SE3EKF(cfg.ekf)
        p_tgt = np.array([0.435, 0.0, 0.040], dtype=np.float64)
        T_tgt = se3_from_rp(np.eye(3), p_tgt)
        T_ready = se3_from_rp(np.eye(3), np.array([0.32, 0.0, 0.22]))

        # Feed 10 clean updates while approaching down to dist = 16.0 cm (where 10 cm ArUco
        # hits the lower gripper-finger occlusion band on the real B601-RS + Gemini 2)
        for k in range(10):
            t = 0.03 * k
            ekf.update(T_tgt, timestamp=t)
            frac = k / 9.0
            p_ee = np.array([0.33 + 0.052 * frac, 0.0, 0.22 - 0.032 * frac])
            cmd = planner.step(t, se3_from_rp(np.eye(3), p_ee), np.zeros(3), ekf, float("inf"), T_ready)
        self.assertEqual(cmd.state, InterceptState.TRACK_APPROACH)

        # If a hand is nearby (clr = 80 mm < 115 mm), MUST NOT coast-commit into VELOCITY_MATCH
        t_align = 0.27 + 0.60
        ekf.predict_to(t_align, stale_decay_after_s=0.25)
        p_ee_aligned = np.array([0.430, 0.0, 0.135])
        cmd_hand = planner.step(
            t_align, se3_from_rp(np.eye(3), p_ee_aligned), np.zeros(3), ekf, 0.080, T_ready
        )
        self.assertEqual(cmd_hand.state, InterceptState.TRACK_APPROACH)

        # When corridor is completely clear (clr = inf), smoothly commits to VELOCITY_MATCH!
        cmd_align = planner.step(
            t_align, se3_from_rp(np.eye(3), p_ee_aligned), np.zeros(3), ekf, float("inf"), T_ready
        )
        self.assertEqual(cmd_align.state, InterceptState.VELOCITY_MATCH)

        # Contrast: if target was lost far away (dist = 20 cm), MUST NOT blindly enter VELOCITY_MATCH!
        planner2 = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True)
        ekf2 = SE3EKF(cfg.ekf)
        for k in range(10):
            t = 0.03 * k
            ekf2.update(T_tgt, timestamp=t)
            planner2.step(t, T_ready, np.zeros(3), ekf2, float("inf"), T_ready)
        ekf2.predict_to(0.27 + 0.60, stale_decay_after_s=0.25)
        cmd_far_lost = planner2.step(
            0.27 + 0.60, se3_from_rp(np.eye(3), p_ee_aligned), np.zeros(3), ekf2, float("inf"), T_ready
        )
        self.assertEqual(cmd_far_lost.state, InterceptState.TRACK_APPROACH)

    def test_anygrasp_selection_geometry_canonicalization_and_chained_ik(self) -> None:
        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        T_cam2base = kin.get_ee_pose(self.cfg.robot.ready_q) @ calib.T_cam2tcp
        T_base2cam = se3_inv(T_cam2base)

        # Build a valid reachable top-angled grasp around [0.36, 0.0, 0.075] (tilt ~20 deg)
        pitch = np.deg2rad(70.0)  # +X tilted 20 deg from straight down (-Z)
        R_valid_base = np.array(
            [
                [np.cos(pitch), 0.0, np.sin(pitch)],
                [0.0, 1.0, 0.0],
                [-np.sin(pitch), 0.0, np.cos(pitch)],
            ],
            dtype=np.float64,
        )
        # Deliberately flip roll by pi around local +X to verify canonicalization
        R_flipped_base = R_valid_base @ np.diag([1.0, -1.0, -1.0])
        p_valid_base = np.array([0.36, 0.0, 0.075], dtype=np.float64)

        def to_cam_cand(
            R_b: np.ndarray, p_b: np.ndarray, score: float, width_m: float
        ) -> AnyGraspCandidate:
            T_c = T_base2cam @ se3_from_rp(R_b, p_b)
            return AnyGraspCandidate(
                score=score,
                width_m=width_m,
                height_m=0.02,
                depth_m=0.02,
                translation_cam=T_c[:3, 3],
                rotation_cam=T_c[:3, :3],
            )

        # Bad candidates (higher raw scores) must all be rejected:
        # 1) Too wide (> 0.087m), 2) Over-tilted (horizontal approach = 90 deg),
        # 3) Floor violation (z=0.005m), 4) Distractor far from target
        R_horiz_base = np.eye(3, dtype=np.float64)
        cands = [
            to_cam_cand(R_valid_base, p_valid_base, score=0.95, width_m=0.091),
            to_cam_cand(R_horiz_base, p_valid_base, score=0.92, width_m=0.045),
            to_cam_cand(R_valid_base, np.array([0.36, 0.0, 0.005]), score=0.90, width_m=0.045),
            to_cam_cand(R_valid_base, np.array([0.36, 0.22, 0.075]), score=0.88, width_m=0.045),
            to_cam_cand(R_flipped_base, p_valid_base, score=0.55, width_m=0.048),
        ]
        T_obj_snap = se3_from_rp(np.eye(3), np.array([0.36, 0.0, 0.065]))
        plan, stats = select_best_anygrasp_plan(
            cands,
            T_cam2base,
            kin,
            self.cfg.anygrasp,
            self.cfg.robot,
            self.cfg.robot.ready_q,
            T_obj2base_snap=T_obj_snap,
            min_table_z_m=0.015,
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertAlmostEqual(plan.score, 0.55, places=4)
        self.assertEqual(stats["feasible"], 1)
        self.assertGreaterEqual(stats["skipped_geom"], 3)
        self.assertEqual(stats["skipped_target_dist"], 1)

        # Verify canonicalized roll is near 0 (not +/-pi)
        rpy = rotation_matrix_to_euler_zyx(plan.T_grasp_base[:3, :3])
        self.assertLess(abs(float(rpy[0])), 0.20)

        # Verify +insertion_depth_m along +X and -pregrasp_offset_m along -X
        expected_grasp_p = p_valid_base + R_valid_base[:, 0] * self.cfg.anygrasp.insertion_depth_m
        expected_pre_p = expected_grasp_p - R_valid_base[:, 0] * self.cfg.anygrasp.pregrasp_offset_m
        np.testing.assert_allclose(plan.T_grasp_base[:3, 3], expected_grasp_p, atol=1e-4)
        np.testing.assert_allclose(plan.T_pregrasp_base[:3, 3], expected_pre_p, atol=1e-4)

        # Verify dynamic gripper opening scales with object width
        self.assertAlmostEqual(
            plan.gripper_open_rad,
            width_to_gripper_open_rad(0.048, self.cfg.robot, self.cfg.anygrasp.width_clearance_m),
            places=5,
        )
        self.assertGreater(plan.gripper_open_rad, 3.8)
        self.assertLessEqual(plan.gripper_open_rad, 4.90)

        # Verify rigid attachment T_grasp_in_obj translates and rotates cleanly with moving object
        T_obj_moved = se3_from_rp(
            so3_exp(np.array([0.0, 0.0, 0.25])),
            np.array([0.38, 0.05, 0.065]),
        )
        T_g_dyn, T_pre_dyn = plan.compute_dynamic_poses(
            T_obj_moved,
            self.cfg.intercept.target_workspace_min_m,
            self.cfg.intercept.target_workspace_max_m,
            0.015,
        )
        expected_shift = T_obj_moved @ plan.T_grasp_in_obj
        np.testing.assert_allclose(T_g_dyn[:3, 3], expected_shift[:3, 3], atol=1e-4)
        np.testing.assert_allclose(
            T_pre_dyn[:3, 3],
            T_g_dyn[:3, 3] - T_g_dyn[:3, 0] * plan.pregrasp_offset_m,
            atol=1e-4,
        )

    def test_rs_force_gripper_three_stage_tightening_and_empty_hard_stop(self) -> None:
        ctrl = RSForceGripperController(self.cfg.robot)
        ctrl.set_position_mode(4.5)
        pos, vel, kp, kd, tau = ctrl.step((4.5, 0.0, 0.0), now_s=0.0)
        self.assertAlmostEqual(pos, 4.5, places=3)
        self.assertAlmostEqual(tau, 0.0, places=4)
        self.assertEqual(ctrl.state, ctrl.STATE_POSITION)

        # Stage 1: start pure-torque closing
        ctrl.start_force_grasp(current_pos=4.5, now_s=1.0)
        self.assertEqual(ctrl.state, ctrl.STATE_CLOSING)
        self.assertFalse(ctrl.is_done())
        # Transient spike before moving startup_dist (0.30 rad) must NOT trigger early contact
        _, _, kp_c, kd_c, tau_c = ctrl.step((4.35, -1.0, 0.90), now_s=1.05)
        self.assertEqual(ctrl.state, ctrl.STATE_CLOSING)
        self.assertAlmostEqual(kp_c, 0.0)
        self.assertAlmostEqual(kd_c, self.cfg.robot.gripper_kd_close)
        self.assertAlmostEqual(tau_c, -self.cfg.robot.gripper_close_torque_nm)

        # Contact at pos=2.20 rad (moved=2.30 >= 0.30, |torq|=0.75 > 0.35*1.5) -> Stage 2 TIGHTENING
        tgt_t, _, kp_t, kd_t, tau_t = ctrl.step((2.20, -0.15, -0.75), now_s=1.30)
        self.assertEqual(ctrl.state, ctrl.STATE_TIGHTENING)
        self.assertFalse(ctrl.is_done())
        self.assertAlmostEqual(tgt_t, 2.20 - self.cfg.robot.gripper_post_contact_close_rad, places=4)
        self.assertAlmostEqual(kp_t, self.cfg.robot.gripper_kp_move)
        self.assertAlmostEqual(tau_t, -self.cfg.robot.gripper_hold_torque_nm)

        # Arriving at tightened target -> Stage 3 HOLDING
        _, _, _, _, tau_h = ctrl.step((tgt_t + 0.01, 0.0, -0.80), now_s=1.42)
        self.assertEqual(ctrl.state, ctrl.STATE_HOLDING)
        self.assertTrue(ctrl.is_done())
        self.assertTrue(ctrl.grasp_result)
        self.assertTrue(ctrl.is_holding())
        self.assertAlmostEqual(tau_h, -self.cfg.robot.gripper_hold_torque_nm)

        # Routine position updates during HOLDING must NOT disturb active grasp hold
        ctrl.update_position_target(4.5)
        self.assertEqual(ctrl.state, ctrl.STATE_HOLDING)

        # Explicit position mode switch releases force-hold cleanly (used before safe_home)
        ctrl.set_position_mode(0.0)
        self.assertEqual(ctrl.state, ctrl.STATE_POSITION)
        self.assertFalse(ctrl.is_holding())

        # Empty close reaching hard_stop (-0.65 rad) -> rejected as caught=False
        ctrl.set_position_mode(4.5)
        ctrl.start_force_grasp(current_pos=4.5, now_s=2.0)
        ctrl.step((-0.70, -0.02, -0.90), now_s=2.45)
        self.assertTrue(ctrl.is_done())
        self.assertFalse(ctrl.grasp_result)
        self.assertFalse(ctrl.is_holding())
        self.assertEqual(ctrl.state, ctrl.STATE_POSITION)

    def test_dynamic_runner_with_anygrasp_6d_and_force_gripper_end_to_end(self) -> None:
        cfg_ag = load_config()
        cfg_ag.tracker["aruco"]["marker_length_m"] = 0.05
        mock_arm = MockRebotArm(cfg_ag, simulate_force_gripper=True, mock_object_contact_rad=1.6)

        pitch = np.deg2rad(68.0)
        R_down_base = np.array(
            [
                [np.cos(pitch), 0.0, np.sin(pitch)],
                [0.0, 1.0, 0.0],
                [-np.sin(pitch), 0.0, np.cos(pitch)],
            ],
            dtype=np.float64,
        )

        def mock_anygrasp_infer(
            points: np.ndarray,
            region: np.ndarray,
            _approach_cam: np.ndarray,
            T_cam2base: np.ndarray,
        ):
            reg_pts = points[region]
            center_cam = np.median(reg_pts, axis=0)
            R_cam = T_cam2base[:3, :3].T @ R_down_base
            return [
                AnyGraspCandidate(
                    score=0.72,
                    width_m=0.050,
                    height_m=0.025,
                    depth_m=0.020,
                    translation_cam=center_cam,
                    rotation_cam=R_cam,
                )
            ]

        runner = DynamicGraspRunner(
            cfg_ag,
            mode="dry-run",
            tracker_type="aruco",
            robot=mock_arm,
            max_duration_s=9.0,
            use_anygrasp=True,
            anygrasp_infer_fn=mock_anygrasp_infer,
        )
        rep = runner.run(install_signal_handlers=False, fast_dry_run=True)

        self.assertIsNone(rep.exception_caught)
        self.assertTrue(rep.anygrasp_used)
        self.assertEqual(rep.final_state, "DONE")
        self.assertEqual(mock_arm.force_grasp_calls, 1)
        self.assertTrue(rep.grasp_caught)
        self.assertTrue(rep.safe_home_executed)
        self.assertLessEqual(rep.max_joint_vel_rad_s, cfg_ag.robot.max_joint_vel_rad_s + 1e-5)
        np.testing.assert_allclose(mock_arm.q, cfg_ag.robot.park_q, atol=1e-4)
        self.assertAlmostEqual(mock_arm.gripper_rad, cfg_ag.robot.gripper_park_rad, places=4)

    def test_anygrasp_xy_only_stationary_lock_prevents_icp_drift_and_wrist_spin(self) -> None:
        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        T_cam2base = kin.get_ee_pose(self.cfg.robot.ready_q) @ calib.T_cam2tcp
        T_base2cam = se3_inv(T_cam2base)

        pitch = np.deg2rad(74.0)
        R_valid = np.array(
            [
                [np.cos(pitch), 0.0, np.sin(pitch)],
                [0.0, 1.0, 0.0],
                [-np.sin(pitch), 0.0, np.cos(pitch)],
            ],
            dtype=np.float64,
        )
        T_c = T_base2cam @ se3_from_rp(R_valid, np.array([0.39, -0.02, 0.065]))
        cand = AnyGraspCandidate(
            score=0.45,
            width_m=0.060,
            height_m=0.025,
            depth_m=0.020,
            translation_cam=T_c[:3, 3],
            rotation_cam=T_c[:3, :3],
        )
        T_obj_snap = se3_from_rp(np.eye(3), np.array([0.39, -0.02, 0.065]))
        plan, _ = select_best_anygrasp_plan(
            [cand],
            T_cam2base,
            kin,
            self.cfg.anygrasp,
            self.cfg.robot,
            self.cfg.robot.ready_q,
            T_obj2base_snap=T_obj_snap,
            min_table_z_m=0.015,
            attach_mode="xy_only",
        )
        self.assertIsNotNone(plan)
        assert plan is not None

        # 1) Simulate noisy close-up ICP drift: 1.5 cm XY jitter, -5 cm Z collapse, 80 deg wrist spin!
        T_noisy = se3_from_rp(
            so3_exp(np.array([0.1, -0.2, 1.40])),
            np.array([0.376, -0.015, 0.012]),
        )
        self.assertTrue(plan.is_target_stationary(T_noisy, obj_vel_base=np.zeros(3)))
        T_g_lock, _ = plan.compute_dynamic_poses(
            T_noisy,
            self.cfg.intercept.target_workspace_min_m,
            self.cfg.intercept.target_workspace_max_m,
            0.015,
            obj_vel_base=np.zeros(3),
        )
        np.testing.assert_allclose(T_g_lock, plan.T_grasp_base, atol=1e-6)

        # 2) Genuine 6 cm slide on table: shifts XY accurately while keeping AnyGrasp Z & 6D R intact!
        T_slid = se3_from_rp(
            so3_exp(np.array([0.0, 0.0, 1.2])),
            np.array([0.39 + 0.02, -0.02 + 0.06, 0.012]),
        )
        self.assertFalse(plan.is_target_stationary(T_slid, obj_vel_base=np.zeros(3)))
        T_g_slid, _ = plan.compute_dynamic_poses(
            T_slid,
            self.cfg.intercept.target_workspace_min_m,
            self.cfg.intercept.target_workspace_max_m,
            0.015,
            obj_vel_base=np.zeros(3),
        )
        np.testing.assert_allclose(
            T_g_slid[:2, 3], plan.T_grasp_base[:2, 3] + np.array([0.02, 0.06]), atol=1e-4
        )
        self.assertAlmostEqual(float(T_g_slid[2, 3]), float(plan.T_grasp_base[2, 3]), places=4)
        np.testing.assert_allclose(T_g_slid[:3, :3], plan.T_grasp_base[:3, :3], atol=1e-5)

    def test_grasp_close_never_aborts_on_occlusion_and_fuse_depth_frames(self) -> None:
        # 1) 3-frame non-zero depth median fusion removes holes and single-frame spikes
        f1 = np.array([[0, 350, 900], [400, 0, 0]], dtype=np.uint16)
        f2 = np.array([[360, 352, 350], [402, 0, 0]], dtype=np.uint16)
        f3 = np.array([[364, 348, 354], [0, 500, 0]], dtype=np.uint16)
        fused = fuse_depth_frames([f1, f2, f3])
        self.assertEqual(int(fused[0, 0]), 362)  # mean of 2 valid (360, 364)
        self.assertEqual(int(fused[0, 1]), 350)  # median of (348, 350, 352)
        self.assertEqual(int(fused[0, 2]), 354)  # spike 900 rejected -> median of (350, 354, 900)
        self.assertEqual(int(fused[1, 0]), 401)  # hole filled
        self.assertEqual(int(fused[1, 1]), 500)  # single valid preserved
        self.assertEqual(int(fused[1, 2]), 0)

        # 2) GRASP_CLOSE MUST NEVER abort on camera occlusion; waits cleanly for force-close done
        planner = InterceptPlanner(self.cfg.intercept, self.cfg.robot, enable_prediction=True)
        ekf = SE3EKF(self.cfg.ekf)
        T_tgt = se3_from_rp(np.eye(3), np.array([0.38, 0.0, 0.05]))
        for k in range(8):
            ekf.update(T_tgt, timestamp=0.03 * k)
        T_ready = se3_from_rp(
            np.array([[0.50, 0.0, 0.866], [0.0, 1.0, 0.0], [-0.866, 0.0, 0.50]]),
            np.array([0.32, 0.0, 0.22]),
        )
        T_grasp_ee = se3_from_rp(
            np.array([[0.1736, 0.0, 0.9848], [0.0, 1.0, 0.0], [-0.9848, 0.0, 0.1736]]),
            np.array([0.38, 0.0, 0.06]),
        )
        planner.state = InterceptState.GRASP_CLOSE
        planner._grasp_close_start = 0.25

        # Even 5.0 seconds after last camera frame, MUST stay in GRASP_CLOSE (never ABORTED!)
        cmd_wait = planner.step(
            now_s=1.0,
            T_ee=T_grasp_ee,
            v_ee=np.zeros(3),
            ekf=ekf,
            min_obstacle_clearance_m=float("inf"),
            T_ready=T_ready,
            gripper_grasp_done=False,
        )
        self.assertEqual(cmd_wait.state, InterceptState.GRASP_CLOSE)

        cmd_done = planner.step(
            now_s=5.5,
            T_ee=T_grasp_ee,
            v_ee=np.zeros(3),
            ekf=ekf,
            min_obstacle_clearance_m=float("inf"),
            T_ready=T_ready,
            gripper_grasp_done=True,
        )
        self.assertEqual(cmd_done.state, InterceptState.RETREAT)
        # Verify retreat orientation relaxed pitch toward T_ready (not stuck straight down)
        pitch_ee = float(np.arcsin(np.clip(-T_grasp_ee[2, 0], -1.0, 1.0)))
        pitch_ret = float(np.arcsin(np.clip(-planner._retreat_pose[2, 0], -1.0, 1.0)))
        self.assertLess(pitch_ret, pitch_ee - 0.10)

    def test_held_object_sphere_masks_grasped_object_without_hiding_external_hand(self) -> None:
        from dynamic_cbf.obstacle_field import ObstacleFieldProcessor

        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        obs_proc = ObstacleFieldProcessor(kin, self.cfg.obstacle_field)
        q = self.cfg.robot.ready_q
        T_ee = kin.get_ee_pose(q)
        held_center = T_ee[:3, 3] + T_ee[:3, :3][:, 0] * 0.04
        hand_pt = T_ee[:3, 3] + np.array([0.0, 0.16, 0.0])
        pts = np.vstack([held_center, hand_pt])
        res = obs_proc.process_points(
            pts, q, held_object_sphere=(held_center, 0.075), timestamp=1.0
        )
        self.assertEqual(res.self_masked_count, 1)
        self.assertEqual(res.obstacle_points_base.shape[0], 1)

    def test_long_hand_occlusion_blocks_midair_grasp_and_rejects_floating_hand_plan(self) -> None:
        from dynamic_cbf.obstacle_field import ObstacleQueryResult

        p_tgt = np.array([0.39, -0.02, 0.06], dtype=np.float64)

        # 1) Hand hovering over target at z=0.14m MUST mark corridor NOT clear even if arm dodged high (clr=0.12m)
        obs_hand_over_tgt = ObstacleQueryResult(
            obstacle_points_base=np.array([[0.40, -0.01, 0.14]], dtype=np.float64),
            obstacle_velocities_base=np.zeros((1, 3), dtype=np.float64),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.12,
            process_time_ms=0.1,
        )
        self.assertFalse(is_target_corridor_clear(obs_hand_over_tgt, p_tgt, yield_clearance_m=0.055))

        # Far background desk clutter 25 cm away MUST NOT block the target corridor
        obs_far_bg = ObstacleQueryResult(
            obstacle_points_base=np.array([[0.54, -0.22, 0.045]], dtype=np.float64),
            obstacle_velocities_base=np.zeros((1, 3), dtype=np.float64),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.22,
            process_time_ms=0.1,
        )
        self.assertTrue(is_target_corridor_clear(obs_far_bg, p_tgt, yield_clearance_m=0.055))

        # 2) AnyGrasp max_grasp_z_m rejects floating mid-air hand grasp (z=0.14m) and selects real tabletop grasp
        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        T_cam2base = kin.get_ee_pose(self.cfg.robot.ready_q) @ calib.T_cam2tcp
        T_base2cam = se3_inv(T_cam2base)
        pitch = np.deg2rad(74.0)
        R_down = np.array(
            [
                [np.cos(pitch), 0.0, np.sin(pitch)],
                [0.0, 1.0, 0.0],
                [-np.sin(pitch), 0.0, np.cos(pitch)],
            ],
            dtype=np.float64,
        )
        T_hand_c = T_base2cam @ se3_from_rp(R_down, np.array([0.39, -0.02, 0.145]))
        T_obj_c = T_base2cam @ se3_from_rp(R_down, np.array([0.39, -0.02, 0.060]))
        cands = [
            AnyGraspCandidate(0.95, 0.055, 0.025, 0.02, T_hand_c[:3, 3], T_hand_c[:3, :3]),
            AnyGraspCandidate(0.50, 0.055, 0.025, 0.02, T_obj_c[:3, 3], T_obj_c[:3, :3]),
        ]
        plan, _ = select_best_anygrasp_plan(
            cands,
            T_cam2base,
            kin,
            self.cfg.anygrasp,
            self.cfg.robot,
            self.cfg.robot.ready_q,
            T_obj2base_snap=se3_from_rp(np.eye(3), p_tgt),
            min_table_z_m=0.015,
            max_grasp_z_m=0.095,
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertAlmostEqual(plan.score, 0.50, places=4)
        self.assertLessEqual(float(plan.T_grasp_base[2, 3]), 0.095)

        # 3) InterceptPlanner MUST NOT trigger GRASP_CLOSE when target_corridor_clear=False
        planner = InterceptPlanner(self.cfg.intercept, self.cfg.robot, enable_prediction=True)
        ekf = SE3EKF(self.cfg.ekf)
        T_tgt = se3_from_rp(np.eye(3), p_tgt)
        for k in range(8):
            ekf.update(T_tgt, timestamp=0.03 * k)
        T_ready = kin.get_ee_pose(self.cfg.robot.ready_q)
        planner.state = InterceptState.VELOCITY_MATCH
        cmd_blocked = planner.step(
            now_s=0.25,
            T_ee=plan.T_grasp_base,
            v_ee=np.zeros(3),
            ekf=ekf,
            min_obstacle_clearance_m=0.12,
            T_ready=T_ready,
            grasp_plan=plan,
            target_corridor_clear=False,
        )
        self.assertEqual(cmd_blocked.state, InterceptState.VELOCITY_MATCH)

        cmd_clear = planner.step(
            now_s=0.26,
            T_ee=plan.T_grasp_base,
            v_ee=np.zeros(3),
            ekf=ekf,
            min_obstacle_clearance_m=0.12,
            T_ready=T_ready,
            grasp_plan=plan,
            target_corridor_clear=True,
        )
        self.assertEqual(cmd_clear.state, InterceptState.GRASP_CLOSE)

    def test_near_field_upper_depth_and_near_lens_rgbd_intrusion_block_low_descent(self) -> None:
        from dynamic_cbf.obstacle_field import ObstacleFieldProcessor, detect_near_lens_intrusion

        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        obs_proc = ObstacleFieldProcessor(kin, self.cfg.obstacle_field)
        w, h = calib.resolution
        q = self.cfg.robot.ready_q
        T_cam2base = kin.get_ee_pose(q) @ calib.T_cam2tcp

        # 1) Upper-frame hand at 12 cm (< depth_min_m=0.16 m) MUST be detected, while
        #    bottom-strip gripper finger wrap artifact (v>=76%, z=18 cm) MUST remain masked!
        depth_mix = np.zeros((h, w), dtype=np.uint16)
        depth_mix[260:340, 560:660] = 120  # hand 12 cm from lens in upper ROI
        depth_mix[610:690, 520:620] = 180  # finger artifact in bottom strip
        res_mix = obs_proc.process_depth(
            depth_mix,
            calib.K,
            T_cam2base,
            q,
            timestamp=1.0,
            depth_min_m=0.16,
            depth_max_m=1.50,
            memory_horizon_s=0.0,
        )
        self.assertGreater(res_mix.obstacle_points_base.shape[0], 0)
        # Only bottom finger strip -> 0 obstacles
        depth_finger_only = np.zeros((h, w), dtype=np.uint16)
        depth_finger_only[610:690, 520:620] = 180
        res_finger = obs_proc.process_depth(
            depth_finger_only,
            calib.K,
            T_cam2base,
            q,
            timestamp=1.1,
            depth_min_m=0.16,
            depth_max_m=1.50,
            memory_horizon_s=0.0,
        )
        self.assertEqual(res_finger.obstacle_points_base.shape[0], 0)

        # 2) Near-lens stereo blackout at cam_z >= 0.165 m vs normal unobstructed desk
        color_base = np.full((h, w, 3), 120, dtype=np.uint8)
        depth_ok = np.full((h, w), 250, dtype=np.uint16)
        hit_ok, _, g0 = detect_near_lens_intrusion(color_base, None, depth_ok, cam_z_m=0.22)
        self.assertFalse(hit_ok)

        depth_blackout = np.zeros((h, w), dtype=np.uint16)
        hit_blk, reason_blk, _ = detect_near_lens_intrusion(color_base, g0, depth_blackout, cam_z_m=0.22)
        self.assertTrue(hit_blk)
        self.assertIn("depth_blackout", reason_blk)

        # 3) Close-range RGB hand darting in during low descent (cam_z=0.13 m, stereo blind!)
        color_slight = np.full((h, w, 3), 126, dtype=np.uint8)  # smooth descent illumination shift
        hit_smooth, _, g1 = detect_near_lens_intrusion(
            color_slight, g0, depth_blackout, cam_z_m=0.13, check_rgb_motion=True
        )
        self.assertFalse(hit_smooth)

        color_hand = color_slight.copy()
        color_hand[80:460, 260:980] = (170, 195, 230)  # hand covering >35% of upper ROI
        hit_rgb, reason_rgb, _ = detect_near_lens_intrusion(
            color_hand, g1, depth_blackout, cam_z_m=0.13, check_rgb_motion=True
        )
        self.assertTrue(hit_rgb)
        self.assertIn("rgb_intrusion", reason_rgb)

        # 4) During VELOCITY_MATCH, target_corridor_clear=False (including cooldown) retreats to pregrasp!
        planner = InterceptPlanner(self.cfg.intercept, self.cfg.robot, enable_prediction=True)
        ekf = SE3EKF(self.cfg.ekf)
        p_tgt = np.array([0.38, 0.0, 0.05], dtype=np.float64)
        for k in range(8):
            ekf.update(se3_from_rp(np.eye(3), p_tgt), timestamp=0.03 * k)
        T_ready = kin.get_ee_pose(q)
        T_low = se3_from_rp(T_ready[:3, :3], np.array([0.38, 0.0, 0.065]))
        planner.state = InterceptState.VELOCITY_MATCH
        cmd_yield = planner.step(
            now_s=0.30,
            T_ee=T_low,
            v_ee=np.zeros(3),
            ekf=ekf,
            min_obstacle_clearance_m=float("inf"),
            T_ready=T_ready,
            target_corridor_clear=False,
        )
        self.assertEqual(cmd_yield.state, InterceptState.VELOCITY_MATCH)
        self.assertTrue(cmd_yield.yielding_to_obstacle)
        # Desired Z must jump back up to pregrasp height (> low EE Z + 5 cm)
        self.assertGreater(float(cmd_yield.T_des[2, 3]), float(T_low[2, 3]) + 0.05)

    def test_place_planner_visual_container_localization_separation_and_chained_ik(self) -> None:
        from dynamic_cbf.visualizer import render_preview_frame

        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        w, h = calib.resolution
        K = calib.K
        T_cam2base = kin.get_ee_pose(self.cfg.robot.ready_q) @ calib.T_cam2tcp
        T_base2cam = se3_inv(T_cam2base)

        # Render a synthetic 11cm x 11cm, 10cm tall box container fully inside ready_q FOV
        box_center = np.array([0.41, 0.12, 0.10], dtype=np.float64)
        xs = np.linspace(-0.055, 0.055, 22)
        ys = np.linspace(-0.055, 0.055, 22)
        gx, gy = np.meshgrid(xs, ys)
        pts_base = np.column_stack(
            (box_center[0] + gx.ravel(), box_center[1] + gy.ravel(), np.full(gx.size, box_center[2]))
        )
        pts_cam = (T_base2cam[:3, :3] @ pts_base.T).T + T_base2cam[:3, 3]
        uv = (K @ pts_cam.T).T
        us = np.rint(uv[:, 0] / uv[:, 2]).astype(int)
        vs = np.rint(uv[:, 1] / uv[:, 2]).astype(int)

        depth_mm = np.zeros((h, w), dtype=np.uint16)
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        for u, v, z in zip(us, vs, pts_cam[:, 2]):
            if 3 <= u < w - 3 and 3 <= v < h - 3 and z > 0.15:
                depth_mm[v - 2 : v + 3, u - 2 : u + 3] = int(round(z * 1000.0))
                mask_u8[v - 2 : v + 3, u - 2 : u + 3] = 1
        ys_m, xs_m = np.nonzero(mask_u8 > 0)
        bbox = (int(xs_m.min()), int(ys_m.min()), int(xs_m.max()), int(ys_m.max()))

        center_est, rad_est, top_z_est, status = estimate_container_center_and_extent(
            mask_u8, bbox, depth_mm, K, T_cam2base
        )
        self.assertEqual(status, "ok")
        self.assertIsNotNone(center_est)
        assert center_est is not None
        self.assertLess(float(np.linalg.norm(center_est[:2] - box_center[:2])), 0.015)
        self.assertAlmostEqual(top_z_est, 0.10, delta=0.015)
        self.assertGreaterEqual(rad_est, 0.06)

        # Separation guard rejects target sitting inside the box (< 6 cm), accepts well-separated target
        plan_reject, msg_reject = build_place_plan_from_detection(
            "box",
            0.91,
            mask_u8,
            bbox,
            depth_mm,
            K,
            T_cam2base,
            self.cfg.place,
            kin,
            self.cfg.robot.ready_q,
            target_pos_base=np.array([0.40, 0.11, 0.05]),
        )
        self.assertIsNone(plan_reject)
        self.assertIn("too close", msg_reject)

        plan_ok, msg_ok = build_place_plan_from_detection(
            "box",
            0.91,
            mask_u8,
            bbox,
            depth_mm,
            K,
            T_cam2base,
            self.cfg.place,
            kin,
            self.cfg.robot.ready_q,
            target_pos_base=np.array([0.37, -0.05, 0.05]),
        )
        self.assertEqual(msg_ok, "ok")
        self.assertIsNotNone(plan_ok)
        assert plan_ok is not None
        # Release height automatically clears container rim (top_z=0.10 -> >= 0.125m)
        self.assertGreaterEqual(float(plan_ok.T_place[2, 3]), 0.125)
        self.assertAlmostEqual(
            float(plan_ok.T_pre_place[2, 3] - plan_ok.T_place[2, 3]),
            float(self.cfg.place.pre_place_offset_m),
            places=4,
        )
        # Chained IK solutions exist and satisfy B601-RS joint limits
        self.assertIsNotNone(plan_ok.q_pre_place)
        self.assertIsNotNone(plan_ok.q_place)
        assert plan_ok.q_pre_place is not None and plan_ok.q_place is not None
        self.assertTrue(np.all(plan_ok.q_place >= kin.q_lower - 1e-4))
        self.assertTrue(np.all(plan_ok.q_place <= kin.q_upper + 1e-4))

        # Visualizer HUD renders container mask, bbox, and 3D PLACE marker without error
        frame = render_preview_frame(
            np.full((h, w, 3), 140, dtype=np.uint8),
            depth_mm,
            K,
            T_cam2base,
            state="PLACE_DESCEND",
            tracker_type="yoloe_icp",
            container_bbox=bbox,
            container_mask_u8=mask_u8,
            container_label="box",
            container_conf=0.91,
            T_place_base=plan_ok.T_place,
            place_status="PL:box(0.33,0.16)",
        )
        self.assertEqual(frame.shape, (540, 960, 3))

    def test_yoloe_icp_single_pass_target_and_container_detection(self) -> None:
        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        K = calib.K
        w, h = calib.resolution
        T_cam2base = kin.get_ee_pose(self.cfg.robot.ready_q) @ calib.T_cam2tcp
        T_base2cam = se3_inv(T_cam2base)

        def paint_patch(center_base: np.ndarray, half_m: float):
            xs = np.linspace(-half_m, half_m, 14)
            ys = np.linspace(-half_m, half_m, 14)
            gx, gy = np.meshgrid(xs, ys)
            pts_b = np.column_stack(
                (center_base[0] + gx.ravel(), center_base[1] + gy.ravel(), np.full(gx.size, center_base[2]))
            )
            pts_c = (T_base2cam[:3, :3] @ pts_b.T).T + T_base2cam[:3, 3]
            uv = (K @ pts_c.T).T
            us = np.rint(uv[:, 0] / uv[:, 2]).astype(int)
            vs = np.rint(uv[:, 1] / uv[:, 2]).astype(int)
            d = np.zeros((h, w), dtype=np.uint16)
            m = np.zeros((h, w), dtype=np.uint8)
            for u, v, z in zip(us, vs, pts_c[:, 2]):
                if 3 <= u < w - 3 and 3 <= v < h - 3 and z > 0.16:
                    d[v - 2 : v + 3, u - 2 : u + 3] = int(round(z * 1000.0))
                    m[v - 2 : v + 3, u - 2 : u + 3] = 1
            return d, m

        d_toy, m_toy = paint_patch(np.array([0.37, -0.06, 0.06]), 0.03)
        d_box, m_box = paint_patch(np.array([0.33, 0.14, 0.08]), 0.05)
        depth_all = np.maximum(d_toy, d_box)

        def fake_detector(_color: np.ndarray):
            # Include a higher-conf duplicate 'box' overlapping the toy (IoU=1.0 -> MUST be filtered!)
            # plus the true spatially separate 'box' container.
            return [
                ("toy", 0.85, m_toy),
                ("box", 0.95, m_toy.copy()),
                ("box", 0.78, m_box),
            ]

        icp = Open3DPointCloudICPTracker(
            K=K,
            voxel_size_m=0.004,
            max_correspondence_dist_m=0.04,
            min_fitness=0.25,
            stride=1,
            workspace_min_m=np.array([0.20, -0.28, 0.01]),
            workspace_max_m=np.array([0.52, 0.28, 0.30]),
            allow_centroid_pca_fallback=True,
        )
        tracker = YoloEICPTracker(
            K=K,
            target_classes=["toy"],
            container_classes=["box"],
            icp_tracker=icp,
            detector_fn=fake_detector,
        )
        res = tracker.track(np.zeros((h, w, 3), dtype=np.uint8), depth_all, T_cam2base)
        self.assertTrue(res.success)
        self.assertEqual(res.label, "toy")
        self.assertEqual(res.container_label, "box")
        self.assertAlmostEqual(res.container_conf, 0.78, places=2)
        self.assertIsNotNone(res.container_mask_u8)
        assert res.container_mask_u8 is not None
        # Container mask MUST match m_box (zero overlap with m_toy)
        self.assertEqual(int(np.count_nonzero((res.container_mask_u8 > 0) & (m_toy > 0))), 0)
        self.assertGreater(int(np.count_nonzero((res.container_mask_u8 > 0) & (m_box > 0))), 200)

    def test_pick_and_place_end_to_end_dry_run_with_cbf_and_place_yield(self) -> None:
        cfg = load_config()
        cfg.robot.max_joint_vel_rad_s = 0.45
        cfg.place.enabled = True
        mock_arm = MockRebotArm(cfg, simulate_force_gripper=True, mock_object_contact_rad=1.4)

        visited_states = set()
        runner = DynamicGraspRunner(
            cfg=cfg,
            mode="dry-run",
            tracker_type="aruco",
            robot=mock_arm,
            max_duration_s=24.0,
            show_window=False,
            use_anygrasp=False,
            place_xyz=(0.32, 0.16, 0.11),
            step_hook=lambda _s: visited_states.add(runner.planner.state),
        )
        report = runner.run(install_signal_handlers=False, fast_dry_run=True)

        self.assertIsNone(report.exception_caught)
        self.assertEqual(report.final_state, "DONE")
        self.assertTrue(report.place_completed)
        self.assertEqual(report.cycles_completed, 1)
        self.assertTrue(report.grasp_caught)
        self.assertTrue(report.safe_home_executed)
        self.assertIn(InterceptState.PLACE_APPROACH, visited_states)
        self.assertIn(InterceptState.PLACE_DESCEND, visited_states)
        self.assertIn(InterceptState.PLACE_RELEASE, visited_states)
        self.assertIn(InterceptState.PLACE_RETRACT, visited_states)
        # Gripper opened cleanly during release and parked to 0.0 on safe_home
        self.assertAlmostEqual(mock_arm.get_gripper_position(), 0.0, places=3)
        self.assertGreaterEqual(max(mock_arm.gripper_history), cfg.robot.gripper_open_rad - 0.1)

        # Verify empty-grasp guard aborts before transfer & PLACE_DESCEND yields to intruding hand
        kin = runner.kin
        plan, msg = build_place_plan_from_xyz(
            (0.32, 0.16, 0.11), cfg.place, kin, cfg.robot.ready_q
        )
        self.assertEqual(msg, "ok")
        assert plan is not None
        T_ready = kin.get_ee_pose(cfg.robot.ready_q)
        ekf = SE3EKF(cfg.ekf)

        planner = InterceptPlanner(cfg.intercept, cfg.robot, place_cfg=cfg.place)
        planner.state = InterceptState.RETREAT
        planner._retreat_pose = se3_from_rp(T_ready[:3, :3], np.array([0.36, 0.0, 0.20]))
        cmd_empty = planner.step(
            now_s=1.0,
            T_ee=planner._retreat_pose,
            v_ee=np.zeros(3),
            ekf=ekf,
            min_obstacle_clearance_m=float("inf"),
            T_ready=T_ready,
            place_plan=plan,
            is_holding_object=False,
        )
        self.assertEqual(cmd_empty.state, InterceptState.ABORTED)
        self.assertEqual(cmd_empty.reason, "empty_grasp_or_slipped")

        # Obstacle over container pauses PLACE_DESCEND and lifts back to T_pre_place
        planner.reset()
        planner.state = InterceptState.PLACE_DESCEND
        cmd_yield = planner.step(
            now_s=2.0,
            T_ee=plan.T_place,
            v_ee=np.zeros(3),
            ekf=ekf,
            min_obstacle_clearance_m=0.04,
            T_ready=T_ready,
            place_plan=plan,
            is_holding_object=True,
        )
        self.assertEqual(cmd_yield.state, InterceptState.PLACE_DESCEND)
        self.assertTrue(cmd_yield.yielding_to_obstacle)
        self.assertEqual(cmd_yield.reason, "obstacle_yield_pause_place")
        np.testing.assert_allclose(cmd_yield.T_des[:3, 3], plan.T_pre_place[:3, 3], atol=1e-6)

    def test_adjacent_box_corridor_smooth_deadband_and_overhead_preplan_hold(self) -> None:
        from dynamic_cbf.obstacle_field import ObstacleQueryResult

        # 1) Exact user-scene geometry: toy at [0.39, 0.06, 0.025], adjacent container box at
        #    [0.45, -0.15] (r=11cm, rim=6.5cm) whose near wall sits at [0.415, -0.059, 0.053]
        p_toy = np.array([0.39, 0.06, 0.025], dtype=np.float64)
        box_wall_pts = np.array([[0.415, -0.059, 0.053], [0.439, -0.075, 0.050]], dtype=np.float64)
        obs_box = ObstacleQueryResult(
            obstacle_points_base=box_wall_pts,
            obstacle_velocities_base=np.zeros_like(box_wall_pts),
            raw_count=2,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.095,
            process_time_ms=0.1,
        )
        ex_cyl = (np.array([0.45, -0.15]), 0.11 + 0.035, 0.065 + 0.025)
        self.assertTrue(
            is_target_corridor_clear(
                obs_box,
                p_toy,
                yield_clearance_m=0.055,
                table_z_m=0.0,
                corridor_radius_m=0.11,
                target_top_z_m=0.040,
                exclude_cylinder=ex_cyl,
            )
        )
        # Real hand hovering over the toy MUST still block corridor immediately!
        obs_hand = ObstacleQueryResult(
            obstacle_points_base=np.vstack([box_wall_pts, [[0.40, 0.05, 0.12]]]),
            obstacle_velocities_base=np.zeros((3, 3), dtype=np.float64),
            raw_count=3,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.10,
            process_time_ms=0.1,
        )
        self.assertFalse(
            is_target_corridor_clear(
                obs_hand,
                p_toy,
                yield_clearance_m=0.055,
                table_z_m=0.0,
                corridor_radius_m=0.11,
                target_top_z_m=0.040,
                exclude_cylinder=ex_cyl,
            )
        )

        # 2) AnyGrasp6DPlan xy_only deadband MUST transition smoothly (zero 2.5cm step cliff!)
        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        T_cam2base = kin.get_ee_pose(self.cfg.robot.ready_q) @ calib.T_cam2tcp
        T_base2cam = se3_inv(T_cam2base)
        pitch = np.deg2rad(74.0)
        R_down = np.array(
            [[np.cos(pitch), 0.0, np.sin(pitch)], [0.0, 1.0, 0.0], [-np.sin(pitch), 0.0, np.cos(pitch)]],
            dtype=np.float64,
        )
        T_c = T_base2cam @ se3_from_rp(R_down, np.array([0.40, 0.05, 0.045]))
        cand = AnyGraspCandidate(0.45, 0.060, 0.025, 0.020, T_c[:3, 3], T_c[:3, :3])
        T_snap = se3_from_rp(np.eye(3), np.array([0.40, 0.05, 0.045]))
        ag_plan, _ = select_best_anygrasp_plan(
            [cand],
            T_cam2base,
            kin,
            self.cfg.anygrasp,
            self.cfg.robot,
            self.cfg.robot.ready_q,
            T_obj2base_snap=T_snap,
            min_table_z_m=0.015,
            attach_mode="xy_only",
        )
        self.assertIsNotNone(ag_plan)
        assert ag_plan is not None
        prev_xy = ag_plan.T_grasp_base[:2, 3].copy()
        for mm in range(0, 71):
            dx = mm * 1e-3
            T_shifted = se3_from_rp(np.eye(3), np.array([0.40 - dx, 0.05, 0.045]))
            T_g, _ = ag_plan.compute_dynamic_poses(
                T_shifted,
                self.cfg.intercept.target_workspace_min_m,
                self.cfg.intercept.target_workspace_max_m,
                0.015,
                obj_vel_base=np.zeros(3),
            )
            step_jump = float(np.linalg.norm(T_g[:2, 3] - prev_xy))
            self.assertLess(step_jump, 0.0045, f"Step discontinuity at dx={dx:.3f}m: {step_jump:.4f}m")
            prev_xy = T_g[:2, 3].copy()

        # 3) TRACK_APPROACH with hold_at_pregrasp=True MUST hold at overhead T_ready (never dive early!)
        planner = InterceptPlanner(self.cfg.intercept, self.cfg.robot, place_cfg=self.cfg.place)
        ekf = SE3EKF(self.cfg.ekf)
        for k in range(8):
            ekf.update(se3_from_rp(np.eye(3), p_toy), timestamp=0.03 * k)
        T_ready = kin.get_ee_pose(self.cfg.robot.ready_q)
        planner.state = InterceptState.TRACK_APPROACH
        cmd_hold = planner.step(
            now_s=0.25,
            T_ee=T_ready,
            v_ee=np.zeros(3),
            ekf=ekf,
            min_obstacle_clearance_m=float("inf"),
            T_ready=T_ready,
            grasp_plan=None,
            hold_at_pregrasp=True,
        )
        self.assertEqual(cmd_hold.state, InterceptState.TRACK_APPROACH)
        self.assertEqual(cmd_hold.reason, "awaiting_overhead_plan")
        np.testing.assert_allclose(cmd_hold.T_des[:3, 3], T_ready[:3, 3], atol=1e-6)

    def test_foundationpose_yoloe_auto_mask_obb_and_server_roundtrip(self) -> None:
        import importlib.util
        import threading
        from http.server import ThreadingHTTPServer
        from dynamic_cbf.visualizer import render_preview_frame

        srv_path = Path(__file__).resolve().parents[1] / "scripts" / "foundationpose_server.py"
        spec = importlib.util.spec_from_file_location("fp_server_mod", srv_path)
        assert spec is not None and spec.loader is not None
        fp_srv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fp_srv)

        engine = fp_srv.FoundationPoseEngine(
            fp_root=Path("/tmp"),
            mesh_paths={"toy": Path("/tmp/toy.obj")},
            mock_mode=True,
        )
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), fp_srv.make_handler(engine))
        port = httpd.server_address[1]
        t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
        t_srv.start()

        try:
            kin = ArmKinematics(
                urdf_path=self.cfg.robot.urdf_path,
                ee_frame=self.cfg.robot.ee_frame,
                arm_dof=self.cfg.robot.arm_dof,
                control_points=self.cfg.cbf_qp.control_points,
                q_lower=self.cfg.robot.q_lower,
                q_upper=self.cfg.robot.q_upper,
            )
            calib = load_calibration(
                self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
            )
            K = calib.K
            w, h = calib.resolution
            T_cam2base = kin.get_ee_pose(self.cfg.robot.ready_q) @ calib.T_cam2tcp
            T_base2cam = se3_inv(T_cam2base)

            def paint_patch(center_base: np.ndarray, half_m: float):
                xs = np.linspace(-half_m, half_m, 14)
                ys = np.linspace(-half_m, half_m, 14)
                gx, gy = np.meshgrid(xs, ys)
                pts_b = np.column_stack(
                    (center_base[0] + gx.ravel(), center_base[1] + gy.ravel(), np.full(gx.size, center_base[2]))
                )
                pts_c = (T_base2cam[:3, :3] @ pts_b.T).T + T_base2cam[:3, 3]
                uv = (K @ pts_c.T).T
                us = np.rint(uv[:, 0] / uv[:, 2]).astype(int)
                vs = np.rint(uv[:, 1] / uv[:, 2]).astype(int)
                d = np.zeros((h, w), dtype=np.uint16)
                m = np.zeros((h, w), dtype=np.uint8)
                for u, v, z in zip(us, vs, pts_c[:, 2]):
                    if 3 <= u < w - 3 and 3 <= v < h - 3 and z > 0.16:
                        d[v - 2 : v + 3, u - 2 : u + 3] = int(round(z * 1000.0))
                        m[v - 2 : v + 3, u - 2 : u + 3] = 1
                return d, m

            d_toy, m_toy = paint_patch(np.array([0.39, 0.05, 0.05]), 0.03)
            d_box, m_box = paint_patch(np.array([0.41, -0.12, 0.07]), 0.05)
            depth_all = np.maximum(d_toy, d_box)
            color_img = np.full((h, w, 3), 130, dtype=np.uint8)

            det_calls = {"n": 0}

            def fake_det(_c: np.ndarray):
                det_calls["n"] += 1
                return [("toy", 0.88, m_toy), ("box", 0.82, m_box)]

            icp = Open3DPointCloudICPTracker(
                K=K,
                voxel_size_m=0.004,
                max_correspondence_dist_m=0.04,
                min_fitness=0.25,
                stride=1,
                workspace_min_m=np.array([0.20, -0.28, 0.01]),
                workspace_max_m=np.array([0.52, 0.28, 0.30]),
                allow_centroid_pca_fallback=True,
            )
            yoloe = YoloEICPTracker(
                K=K,
                target_classes=["toy"],
                container_classes=["box"],
                icp_tracker=icp,
                detector_fn=fake_det,
            )
            fp_client = FoundationPoseClientTracker(
                K=K,
                endpoint_url=f"http://127.0.0.1:{port}",
                mesh_name="toy",
                timeout_s=2.0,
                register_timeout_s=3.0,
                fallback_tracker=yoloe,
                mask_detector=yoloe,
            )

            # Frame 1: auto-mask via YOLOE -> HTTP /register + container detection + OBB extents
            r1 = fp_client.track(color_img, depth_all, T_cam2base)
            self.assertTrue(r1.success)
            self.assertEqual(r1.source, "foundationpose")
            self.assertEqual(r1.label, "toy")
            self.assertEqual(r1.container_label, "box")
            self.assertIsNotNone(r1.obb_extents_m)
            self.assertIsNotNone(r1.object_radius_m)
            self.assertIsNotNone(r1.object_top_z_m)
            self.assertEqual(det_calls["n"], 1)

            # Frame 2: HTTP/1.1 Keep-Alive /track_one (zero redundant YOLOE call!)
            r2 = fp_client.track(color_img, depth_all, T_cam2base, T_prior_obj2base=r1.T_obj2base)
            self.assertTrue(r2.success)
            self.assertEqual(r2.source, "foundationpose")
            self.assertEqual(det_calls["n"], 1)

            # Render 3D OBB wireframe on preview frame without error
            vis = render_preview_frame(
                color_img,
                depth_all,
                K,
                T_cam2base,
                state="TRACK_APPROACH",
                tracker_type="foundationpose",
                T_tgt_base=r2.T_obj2base,
                obb_extents_m=r2.obb_extents_m,
            )
            self.assertEqual(vis.shape, (540, 960, 3))

            # Reset sends /reset and clears _registered so next call re-registers cleanly
            fp_client.reset()
            self.assertFalse(fp_client._registered)
            fp_client.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_build_object_mesh_primitive_and_rgbd_reconstruction(self) -> None:
        import importlib.util
        import tempfile

        mesh_script = Path(__file__).resolve().parents[1] / "scripts" / "build_object_mesh.py"
        spec = importlib.util.spec_from_file_location("build_mesh_mod", mesh_script)
        assert spec is not None and spec.loader is not None
        bm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bm)

        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        K = calib.K
        w, h = calib.resolution
        with tempfile.TemporaryDirectory() as tmpd:
            p_box, ext_box = bm.build_primitive_mesh(
                "box", Path(tmpd) / "box.obj", size=(0.06, 0.05, 0.08)
            )
            self.assertTrue(p_box.is_file())
            np.testing.assert_allclose(ext_box, [0.06, 0.05, 0.08], atol=1e-3)

            # Single-shot RGB-D 2.5D tabletop mesh reconstruction
            depth = np.zeros((h, w), dtype=np.uint16)
            mask = np.zeros((h, w), dtype=np.uint8)
            color = np.full((h, w, 3), 180, dtype=np.uint8)
            depth[310:390, 580:660] = 350
            mask[310:390, 580:660] = 1
            T_cam = se3_from_rp(
                np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
                np.array([0.38, 0.0, 0.39]),
            )
            p_scan, ext_scan = bm.reconstruct_mesh_from_rgbd_views(
                [(color, depth, mask, T_cam)], K, Path(tmpd) / "toy.obj", table_z_m=0.0
            )
            self.assertTrue(p_scan.is_file())
            self.assertGreater(p_scan.stat().st_size, 500)
            self.assertTrue(np.all(ext_scan > 0.015))

            # Verify 5-view safe arm orbit waypoints stay high (ee_z >= 0.20 m) & within joint limits
            kin = ArmKinematics(
                urdf_path=self.cfg.robot.urdf_path,
                ee_frame=self.cfg.robot.ee_frame,
                arm_dof=self.cfg.robot.arm_dof,
                control_points=self.cfg.cbf_qp.control_points,
                q_lower=self.cfg.robot.q_lower,
                q_upper=self.cfg.robot.q_upper,
            )
            wps = bm.build_safe_orbit_waypoints(
                self.cfg.robot.ready_q,
                self.cfg.robot.q_lower,
                self.cfg.robot.q_upper,
                target_xy_base=np.array([0.40, 0.04]),
            )
            self.assertEqual(len(wps), 5)
            for _name, q_wp in wps:
                self.assertTrue(np.all(q_wp >= kin.q_lower))
                self.assertTrue(np.all(q_wp <= kin.q_upper))
                self.assertGreaterEqual(float(kin.get_ee_pose(q_wp)[2, 3]), 0.20)

    def test_anygrasp_dual_branch_j6_xy_yaw_and_foundationpose_mask_antidrift(self) -> None:
        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        T_cam2base = kin.get_ee_pose(self.cfg.robot.ready_q) @ calib.T_cam2tcp
        T_base2cam = se3_inv(T_cam2base)

        # 1) Dual-branch 180-deg IK selection prevents -150 deg upside-down J6 wrist twist!
        # Construct a grasp rotated 155 deg around local +X (approach axis); the symmetric
        # twin at -25 deg is physically identical and MUST be selected with |q6| < 1.6 rad!
        pitch = np.deg2rad(70.0)
        R_pitch = np.array(
            [[np.cos(pitch), 0.0, np.sin(pitch)], [0.0, 1.0, 0.0], [-np.sin(pitch), 0.0, np.cos(pitch)]],
            dtype=np.float64,
        )
        roll_bad = np.deg2rad(-155.0)
        R_roll = np.array(
            [[1.0, 0.0, 0.0], [0.0, np.cos(roll_bad), -np.sin(roll_bad)], [0.0, np.sin(roll_bad), np.cos(roll_bad)]],
            dtype=np.float64,
        )
        T_c = T_base2cam @ se3_from_rp(R_pitch @ R_roll, np.array([0.40, 0.04, 0.045]))
        cand = AnyGraspCandidate(0.55, 0.065, 0.025, 0.020, T_c[:3, 3], T_c[:3, :3])
        T_snap = se3_from_rp(np.eye(3), np.array([0.40, 0.04, 0.045]))
        plan, _ = select_best_anygrasp_plan(
            [cand],
            T_cam2base,
            kin,
            self.cfg.anygrasp,
            self.cfg.robot,
            self.cfg.robot.ready_q,
            T_obj2base_snap=T_snap,
            min_table_z_m=0.015,
            attach_mode="xy_yaw",
        )
        self.assertIsNotNone(plan)
        assert plan is not None and plan.q_grasp is not None
        self.assertLess(abs(float(plan.q_grasp[5])), 1.65)

        # 2) xy_yaw tracks tabletop slide + 45-deg yaw smoothly while keeping clean overhead Z!
        T_rot_slide = se3_from_rp(
            so3_exp(np.array([0.12, -0.10, np.deg2rad(45.0)])),
            np.array([0.45, 0.09, -0.010]),  # noisy negative Z + pitch/roll
        )
        T_g_dyn, _ = plan.compute_dynamic_poses(
            T_rot_slide,
            self.cfg.intercept.target_workspace_min_m,
            self.cfg.intercept.target_workspace_max_m,
            0.015,
            obj_vel_base=np.zeros(3),
        )
        # Overhead metric Z preserved despite noisy negative object Z!
        self.assertAlmostEqual(float(T_g_dyn[2, 3]), float(plan.T_grasp_base[2, 3]), places=4)
        # XY shifted cleanly ~[+0.05, +0.05]
        self.assertGreater(float(T_g_dyn[0, 3]), float(plan.T_grasp_base[0, 3]) + 0.03)
        self.assertGreater(float(T_g_dyn[1, 3]), float(plan.T_grasp_base[1, 3]) + 0.03)

        # 3) FoundationPoseClientTracker preserves mask_u8 on /track_one and rejects below-table drift!
        w, h = calib.resolution
        mask_init = np.zeros((h, w), dtype=np.uint8)
        mask_init[300:380, 560:640] = 1
        T_ok_cam = T_base2cam @ se3_from_rp(np.eye(3), np.array([0.40, 0.04, 0.035]))
        T_bad_cam = T_base2cam @ se3_from_rp(np.eye(3), np.array([0.40, 0.04, -0.045]))
        state = {"step": 0}

        def fake_fp(route: str, _payload):
            state["step"] += 1
            if route == "register":
                return {"ok": True, "T_obj2cam": T_ok_cam.tolist(), "extents": [0.07, 0.09, 0.06]}
            if state["step"] == 2:
                return {"ok": True, "T_obj2cam": T_ok_cam.tolist(), "extents": [0.07, 0.09, 0.06]}
            # Subsequent calls simulate below-tabletop drift!
            return {"ok": True, "T_obj2cam": T_bad_cam.tolist(), "extents": [0.07, 0.09, 0.06]}

        fp = FoundationPoseClientTracker(
            K=calib.K,
            mesh_name="toy",
            table_z_m=0.0,
            workspace_min_m=np.array([0.20, -0.28, 0.01]),
            workspace_max_m=np.array([0.52, 0.28, 0.30]),
            fallback_tracker=None,
            transport_fn=fake_fp,
        )
        color = np.zeros((h, w, 3), dtype=np.uint8)
        depth = np.full((h, w), 350, dtype=np.uint16)
        r_reg = fp.track(color, depth, T_cam2base, mask=mask_init)
        self.assertTrue(r_reg.success)
        self.assertIsNotNone(r_reg.mask_u8)

        # Frame 2 (/track_one): mask_u8 preserved so AnyGraspWorker uses (mask) steering!
        r_trk = fp.track(color, depth, T_cam2base, T_prior_obj2base=r_reg.T_obj2base)
        self.assertTrue(r_trk.success)
        self.assertIsNotNone(r_trk.mask_u8)
        self.assertGreater(int(np.count_nonzero(r_trk.mask_u8)), 500)

        # Frames 3..5: below-table drift rejected & auto-unregisters after 3 consecutive rejects!
        for _ in range(3):
            r_drift = fp.track(color, depth, T_cam2base, T_prior_obj2base=r_trk.T_obj2base)
            self.assertFalse(r_drift.success)
        self.assertFalse(fp._registered)

    def test_vertical_obb_xy_yaw_low_tabletop_search_and_fp_blindzone_yoloe_recheck(self) -> None:
        """Regression test for real-robot FoundationPose bugs:
        1. Vertical OBB X-axis (like toy.obj) must have ZERO ±180 deg gimbal noise in xy_yaw.
        2. Low tabletop OBB center (z=0.013m) must transition SEARCH -> TRACK_APPROACH immediately,
           while truly out-of-workspace targets report reason='target_out_of_workspace'.
        3. FoundationPoseClientTracker freezes cleanly in <17.5 cm depth blind zone and
           re-registers immediately when periodic YOLOE detects >9 cm semantic divergence.
        """
        from dynamic_cbf.anygrasp_planner import AnyGrasp6DPlan, _world_z_delta_yaw
        from dynamic_cbf.tracker_6d import TrackResult

        # 1) Vertical OBB local X-axis (exact toy.obj geometry where X points along -Z!)
        R_vert_snap = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]], dtype=np.float64
        )
        # Small 3-deg pitch/roll noise on stationary object -> ZERO gimbal blow-up!
        R_noisy = so3_exp(np.array([0.05, -0.04, 0.0])) @ R_vert_snap
        self.assertLess(abs(_world_z_delta_yaw(R_vert_snap, R_noisy)), 0.01)

        # True +45 deg tabletop yaw rotation around world Z -> exact +pi/4!
        R_rot45 = so3_exp(np.array([0.0, 0.0, np.pi / 4.0])) @ R_vert_snap
        self.assertAlmostEqual(_world_z_delta_yaw(R_vert_snap, R_rot45), np.pi / 4.0, places=5)

        # Upside-down 180-deg flip glitch -> safely ignored (returns 0.0)!
        R_flipped = so3_exp(np.array([np.pi, 0.0, 0.0])) @ R_vert_snap
        self.assertAlmostEqual(_world_z_delta_yaw(R_vert_snap, R_flipped), 0.0, places=6)

        R_topdown = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        p_snap = np.array([0.40, 0.08, 0.015], dtype=np.float64)
        T_g_snap = se3_from_rp(R_topdown, np.array([0.40, 0.08, 0.032]))
        plan_vert = AnyGrasp6DPlan(
            T_grasp_base=T_g_snap,
            T_pregrasp_base=se3_from_rp(R_topdown, np.array([0.40, 0.08, 0.112])),
            T_retreat_base=se3_from_rp(R_topdown, np.array([0.40, 0.08, 0.132])),
            T_grasp_in_obj=None,
            width_m=0.075,
            score=0.45,
            composite_score=0.42,
            tilt_deg=15.0,
            depth_m=0.02,
            pregrasp_offset_m=0.08,
            retreat_offset_m=0.10,
            insertion_depth_m=0.02,
            gripper_open_rad=4.8,
            p_obj_snap=p_snap,
            R_obj_snap=R_vert_snap,
            attach_mode="xy_yaw",
        )
        # Stationary noisy pose stays 100% locked (alpha=0, zero wrist oscillation!)
        T_noisy = se3_from_rp(R_noisy, p_snap + np.array([0.005, -0.004, 0.0]))
        self.assertTrue(plan_vert.is_target_stationary(T_noisy, obj_vel_base=np.zeros(3)))
        self.assertAlmostEqual(plan_vert.motion_blend_alpha(T_noisy, obj_vel_base=np.zeros(3)), 0.0, places=6)

        # Genuine +45 deg rotation activates alpha=1 cleanly
        T_rot = se3_from_rp(R_rot45, p_snap)
        self.assertAlmostEqual(plan_vert.motion_blend_alpha(T_rot, obj_vel_base=np.zeros(3)), 1.0, places=6)

        # 2) SEARCH accepts low tabletop OBB center (z=0.013m) & reports out-of-workspace honestly
        kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )
        T_ready = kin.get_ee_pose(self.cfg.robot.ready_q)
        planner = InterceptPlanner(self.cfg.intercept, self.cfg.robot)
        ekf_low = SE3EKF(self.cfg.ekf)
        T_low = se3_from_rp(R_vert_snap, np.array([0.448, 0.023, 0.013]))
        ekf_low.initialize(T_low, timestamp=0.0)
        for k in range(1, 8):
            ekf_low.predict_to(k * 0.05)
            ekf_low.update(T_low, timestamp=k * 0.05)
        cmd_low = planner.step(
            now_s=0.40,
            T_ee=T_ready,
            v_ee=np.zeros(3),
            ekf=ekf_low,
            min_obstacle_clearance_m=0.30,
            T_ready=T_ready,
        )
        self.assertEqual(cmd_low.state, InterceptState.TRACK_APPROACH)

        planner_oow = InterceptPlanner(self.cfg.intercept, self.cfg.robot)
        ekf_oow = SE3EKF(self.cfg.ekf)
        T_oow = se3_from_rp(np.eye(3), np.array([0.82, 0.0, 0.05]))
        ekf_oow.initialize(T_oow, timestamp=0.0)
        for k in range(1, 8):
            ekf_oow.predict_to(k * 0.05)
            ekf_oow.update(T_oow, timestamp=k * 0.05)
        cmd_oow = planner_oow.step(
            now_s=0.40,
            T_ee=T_ready,
            v_ee=np.zeros(3),
            ekf=ekf_oow,
            min_obstacle_clearance_m=0.30,
            T_ready=T_ready,
        )
        self.assertEqual(cmd_oow.state, InterceptState.SEARCH)
        self.assertEqual(cmd_oow.reason, "target_out_of_workspace")

        # 3) FoundationPose near-blind-zone freeze + periodic YOLOE semantic re-register
        calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        T_cam_hi = T_ready @ calib.T_cam2tcp
        T_cam_close = se3_from_rp(T_cam_hi[:3, :3], np.array([0.40, 0.04, 0.12]))
        T_obj_true = se3_from_rp(R_vert_snap, np.array([0.40, 0.04, 0.025]))
        T_obj_moved = se3_from_rp(R_vert_snap, np.array([0.38, -0.11, 0.025]))  # 15 cm away!
        w, h = calib.resolution
        mask_a = np.zeros((h, w), dtype=np.uint8)
        mask_a[300:380, 560:640] = 1
        mask_b = np.zeros((h, w), dtype=np.uint8)
        mask_b[220:300, 420:500] = 1

        routes_log = []

        class _FakeYoloe:
            container_classes = []

            def __init__(self) -> None:
                self.use_moved = False

            def reset(self) -> None:
                pass

            def track(self, _c, _d, _T_c2b, T_prior_obj2base=None, mask=None):
                del T_prior_obj2base, mask
                if self.use_moved:
                    return TrackResult(
                        success=True,
                        T_obj2base=T_obj_moved,
                        mask_u8=mask_b,
                        label="toy",
                        confidence=0.85,
                        source="yoloe_icp",
                    )
                return TrackResult(
                    success=True,
                    T_obj2base=T_obj_true,
                    mask_u8=mask_a,
                    label="toy",
                    confidence=0.85,
                    source="yoloe_icp",
                )

        def _fake_fp(route: str, _payload):
            routes_log.append(route)
            T_c = se3_inv(T_cam_hi) @ (T_obj_moved if (route == "register" and fake_y.use_moved) else T_obj_true)
            return {"ok": True, "T_obj2cam": T_c.tolist(), "extents": [0.059, 0.070, 0.095]}

        fake_y = _FakeYoloe()
        fp = FoundationPoseClientTracker(
            K=calib.K,
            mesh_name="toy",
            table_z_m=0.0,
            min_track_cam_dist_m=0.175,
            yoloe_verify_interval=2,
            yoloe_recheck_dist_m=0.09,
            mask_detector=fake_y,  # type: ignore[arg-type]
            fallback_tracker=None,
            transport_fn=_fake_fp,
        )
        color = np.zeros((h, w, 3), dtype=np.uint8)
        depth_ok = np.full((h, w), 350, dtype=np.uint16)

        # Register overhead
        r0 = fp.track(color, depth_ok, T_cam_hi)
        self.assertTrue(r0.success)
        self.assertEqual(routes_log[-1], "register")

        # Close-range camera (<17.5 cm from object) -> freezes cleanly without calling /track_one or unregistering!
        r_close = fp.track(color, depth_ok, T_cam_close, T_prior_obj2base=T_obj_true)
        self.assertFalse(r_close.success)
        self.assertEqual(r_close.source, "foundationpose_near_blind_zone")
        self.assertTrue(fp._registered)
        self.assertEqual(len(routes_log), 1)

        # Back overhead: frame 1 runs /track_one; frame 2 triggers YOLOE verify -> sees 15cm shift -> forces /register!
        r1 = fp.track(color, depth_ok, T_cam_hi, T_prior_obj2base=T_obj_true)
        self.assertTrue(r1.success)
        self.assertEqual(routes_log[-1], "track_one")

        fake_y.use_moved = True
        r2 = fp.track(color, depth_ok, T_cam_hi, T_prior_obj2base=T_obj_true)
        self.assertTrue(r2.success)
        self.assertEqual(routes_log[-1], "register")
        self.assertLess(float(np.linalg.norm(r2.T_obj2base[:2, 3] - T_obj_moved[:2, 3])), 1e-3)


if __name__ == "__main__":
    unittest.main()

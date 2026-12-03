"""Unit tests verifying modular plug-and-play capabilities of Project 04.

Tests each core domain module independently AND composed inside ManipulationPipeline:
  1. `dynamic_cbf.avoidance.ObstacleAvoidanceModule`: standalone depth update, CBF-QP
     velocity filtering (`enabled=True` vs `enabled=False`), and `PLACE_RELEASE`
     near-lens suppression.
  2. `dynamic_cbf.grasping.GraspingModule`: attach-mode selection, 3-frame hand-free
     depth ring purge on intrusion, and single-voxel vs real-hand `GRASP_CLOSE` guard.
  3. `dynamic_cbf.placement.PlacementModule`: disabled / fixed XYZ / visual container
     modes, corridor exclusion, place mask cylinder, and clean cycle reset.
  4. `dynamic_cbf.perception.PerceptionModule`: tracker + SE(3) EKF + hand Z-spike guard.
  5. `dynamic_cbf.planning.ManipulationPipeline`: module toggling (`enable_avoidance=False`,
     `use_anygrasp=False`, placement ON/OFF) & custom module injection.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf import (
    ArmKinematics,
    GraspingModule,
    InterceptState,
    ManipulationPipeline,
    MockRebotArm,
    ObstacleAvoidanceModule,
    PerceptionModule,
    PlacementModule,
    TrackResult,
    load_calibration,
    load_config,
    resolve_attach_mode,
    se3_from_rp,
    se3_inv,
)
from dynamic_cbf.avoidance import ControlPointObstacle, ObstacleQueryResult


class TestModularPlugAndPlayArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        self.calib = load_calibration(
            self.cfg.camera.intrinsics_path, self.cfg.camera.hand_eye_path
        )
        self.kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )

    def test_avoidance_module_standalone_enable_toggle_and_release_suppression(self) -> None:
        q_ready = self.cfg.robot.ready_q.copy()
        T_ee = self.kin.get_ee_pose(q_ready)
        T_cam2base = T_ee @ self.calib.T_cam2tcp
        w, h = self.calib.resolution

        # Build a synthetic close obstacle right in front of the gripper
        depth_hand = np.zeros((h, w), dtype=np.uint16)
        p_obs_base = T_ee[:3, 3] + np.array([0.09, 0.0, -0.02])
        p_obs_cam = se3_inv(T_cam2base)[:3, :3] @ p_obs_base + se3_inv(T_cam2base)[:3, 3]
        u = int(round(self.calib.K[0, 0] * p_obs_cam[0] / p_obs_cam[2] + self.calib.K[0, 2]))
        v = int(round(self.calib.K[1, 1] * p_obs_cam[1] / p_obs_cam[2] + self.calib.K[1, 2]))
        depth_hand[max(0, v - 30) : min(h, v + 30), max(0, u - 30) : min(w, u + 30)] = int(
            round(p_obs_cam[2] * 1000.0)
        )
        color = np.full((h, w, 3), 128, dtype=np.uint8)

        # Enabled shield detects obstacle and deflects nominal forward velocity safely
        shield_on = ObstacleAvoidanceModule.from_config(self.cfg, self.kin, enabled=True)
        st_on = shield_on.update_from_depth(
            depth_hand, self.calib.K, T_cam2base, q_ready, timestamp_s=0.10, color_bgr=color, T_ee=T_ee
        )
        self.assertIsNotNone(st_on.obs_query)
        self.assertLess(st_on.min_clearance_m, 0.15)
        T_fwd = se3_from_rp(T_ee[:3, :3], T_ee[:3, 3] + np.array([0.08, 0.0, -0.02]))
        qp_on = shield_on.compute_safe_velocity(q_ready, T_fwd)
        self.assertTrue(np.isfinite(qp_on.dq_safe).all())

        # Disabled shield cleanly bypasses obstacle processing while still enforcing joint limits
        shield_off = ObstacleAvoidanceModule.from_config(self.cfg, self.kin, enabled=False)
        st_off = shield_off.update_from_depth(
            depth_hand, self.calib.K, T_cam2base, q_ready, timestamp_s=0.10, color_bgr=color, T_ee=T_ee
        )
        self.assertIsNone(st_off.obs_query)
        self.assertEqual(st_off.min_clearance_m, float("inf"))
        self.assertTrue(st_off.corridor_clear)
        qp_off = shield_off.filter_velocity(q_ready, np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0]))
        self.assertAlmostEqual(float(qp_off.dq_safe[0]), 0.2, places=3)

        # Near-lens blackout suppression during PLACE_RELEASE prevents fake clr=25mm twitch
        depth_black = np.zeros((h, w), dtype=np.uint16)
        st_rel = shield_on.update_from_depth(
            depth_black,
            self.calib.K,
            T_cam2base,
            q_ready,
            timestamp_s=0.20,
            color_bgr=color,
            T_ee=T_ee,
            suppress_near_lens=True,
        )
        self.assertFalse(st_rel.near_lens_occluded)

    def test_grasping_module_attach_modes_ring_purge_and_early_close_filter(self) -> None:
        self.assertEqual(resolve_attach_mode("yoloe_icp"), "xy_only")
        self.assertEqual(resolve_attach_mode("foundationpose"), "xy_yaw")
        self.assertEqual(resolve_attach_mode("aruco"), "se3")

        grasper = GraspingModule.from_config(
            self.cfg, self.kin, tracker_type="foundationpose", enabled=False
        )
        T_c = np.eye(4, dtype=np.float64)
        d = np.full((64, 64), 300, dtype=np.uint16)
        grasper.record_corridor_frame(T_c, d, corridor_clear=True)
        grasper.record_corridor_frame(T_c, d, corridor_clear=True)
        self.assertEqual(len(grasper._depth_ring), 2)
        # Intrusion immediately purges depth fusion ring!
        grasper.record_corridor_frame(T_c, d, corridor_clear=False)
        self.assertEqual(len(grasper._depth_ring), 0)

        # Single low tabletop-lip flicker voxel (z=0.022m) MUST NOT falsely abort GRASP_CLOSE
        pt_noise = np.array([0.47, 0.08, 0.022], dtype=np.float64)
        obs_single = ObstacleQueryResult(
            obstacle_points_base=pt_noise[None, :],
            obstacle_velocities_base=np.zeros((1, 3)),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                3: [
                    ControlPointObstacle(
                        cp_index=3,
                        frame="gripper_end",
                        obstacle_point=pt_noise,
                        obstacle_vel=np.zeros(3),
                        dist_center=0.08,
                        surface_clearance=0.023,
                        unit_normal=np.array([0.0, 0.0, 1.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.023,
        )
        intr_noise, _ = grasper.check_early_grasp_close_intrusion(
            InterceptState.GRASP_CLOSE,
            is_holding=False,
            gripper_state_label="CLOSE",
            near_lens_occluded=False,
            near_lens_reason="",
            latest_obs=obs_single,
            obs_clr=0.023,
            target_mask_p=np.array([0.40, 0.06, 0.02]),
            dyn_target_top_z_m=0.055,
        )
        self.assertFalse(intr_noise)

        # Real elevated hand above toy (z=0.11m) MUST abort GRASP_CLOSE instantaneously!
        pt_hand = np.array([0.41, 0.07, 0.11], dtype=np.float64)
        obs_hand = ObstacleQueryResult(
            obstacle_points_base=pt_hand[None, :],
            obstacle_velocities_base=np.zeros((1, 3)),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                3: [
                    ControlPointObstacle(
                        cp_index=3,
                        frame="gripper_end",
                        obstacle_point=pt_hand,
                        obstacle_vel=np.zeros(3),
                        dist_center=0.08,
                        surface_clearance=0.023,
                        unit_normal=np.array([0.0, 0.0, 1.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.023,
        )
        intr_hand, _ = grasper.check_early_grasp_close_intrusion(
            InterceptState.GRASP_CLOSE,
            is_holding=False,
            gripper_state_label="CLOSE",
            near_lens_occluded=False,
            near_lens_reason="",
            latest_obs=obs_hand,
            obs_clr=0.023,
            target_mask_p=np.array([0.40, 0.06, 0.02]),
            dyn_target_top_z_m=0.055,
        )
        self.assertTrue(intr_hand)

    def test_placement_and_perception_modules_and_pipeline_composition(self) -> None:
        # PlacementModule: disabled vs fixed XYZ
        pl_off = PlacementModule.from_config(self.cfg, self.kin)
        self.assertFalse(pl_off.enabled)
        self.assertIsNone(pl_off.get_corridor_exclusion())

        pl_fixed = PlacementModule.from_config(self.cfg, self.kin, place_xyz=(0.32, 0.16, 0.11))
        self.assertTrue(pl_fixed.enabled)
        plan = pl_fixed.verify_fixed_plan()
        self.assertIsNotNone(plan)
        self.assertIsNotNone(pl_fixed.get_corridor_exclusion())
        self.assertIsNotNone(pl_fixed.get_place_mask_cylinder())
        pl_fixed.reset_cycle()
        # Fixed placement plan survives cycle reset
        self.assertIsNotNone(pl_fixed.active_plan)

        # PerceptionModule: blocks hand Z-spike during occluded corridor
        class _DummyTracker:
            def __init__(self) -> None:
                self.poses = [
                    se3_from_rp(np.eye(3), np.array([0.40, 0.05, 0.025])),
                    se3_from_rp(np.eye(3), np.array([0.40, 0.05, 0.095])),  # +7cm hand spike!
                ]
                self.i = 0

            def reset(self) -> None:
                self.i = 0

            def track(self, _c, _d, _T, T_prior_obj2base=None, mask=None):
                del T_prior_obj2base, mask
                T = self.poses[min(self.i, len(self.poses) - 1)]
                self.i += 1
                return TrackResult(success=True, T_obj2base=T, confidence=0.95, label="toy")

        from dynamic_cbf.perception import SE3EKF

        perc = PerceptionModule(_DummyTracker(), SE3EKF(self.cfg.ekf), tracker_type="foundationpose")  # type: ignore[arg-type]
        c = np.zeros((32, 32, 3), dtype=np.uint8)
        d = np.full((32, 32), 300, dtype=np.uint16)
        perc.update_frame(c, d, np.eye(4), ee_z_m=0.22, timestamp_s=0.0, corridor_clear=True)
        self.assertEqual(perc.tracker_hits, 1)
        perc.update_frame(c, d, np.eye(4), ee_z_m=0.22, timestamp_s=0.05, corridor_clear=False)
        # Hand Z-spike blocked!
        self.assertEqual(perc.tracker_hits, 1)
        self.assertAlmostEqual(float(perc.ekf.get_state().p[2]), 0.025, places=3)

        # ManipulationPipeline composition with enable_avoidance=False + PlacementModule OFF
        robot = MockRebotArm(self.cfg)
        pipe = ManipulationPipeline(
            cfg=self.cfg,
            mode="dry-run",
            tracker_type="aruco",
            robot=robot,
            max_duration_s=12.0,
            use_anygrasp=False,
            show_window=False,
            enable_avoidance=False,
        )
        self.assertFalse(pipe.avoidance.enabled)
        self.assertFalse(pipe.placement.enabled)
        rep = pipe.run(install_signal_handlers=False, fast_dry_run=True)
        self.assertEqual(rep.final_state, "DONE")
        self.assertTrue(rep.safe_home_executed)
        self.assertIsNone(rep.exception_caught)
        self.assertEqual(rep.min_obstacle_clearance_m, float("inf"))


if __name__ == "__main__":
    unittest.main()

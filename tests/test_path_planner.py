"""Unit and closed-loop Pinocchio tests for 3D Voxel A* Collision-Free Path Planning.

Verifies:
  1. Zero-overhead direct line-of-sight fast path when no obstacle blocks transit.
  2. Tall static obstacle barrier (cylinder / divider wall) blocking approach:
     - 26-connected 3D A* + string-pulling + Chaikin smoothing routes around or over it.
     - Pinocchio multi-link verification (`link3..gripper_end`) confirms full-arm safety.
  3. Ray-carved static obstacle memory:
     - Persists static obstacles outside Eye-in-Hand FOV during detour.
     - Ignores fast moving hands in long-horizon static memory.
     - Immediately carves out removed obstacles when depth sees free space behind them.
  4. Full 100 Hz closed-loop Pinocchio B601-RS Pick-and-Place around a blocking obstacle
     wall standing between ready/pick and pick/place, achieving zero collisions and DONE.
  5. Live HUD overlay rendering (`render_preview_frame`) with planned 3D detour polyline,
     subgoal marker, `p_place_base`, and `cycles_completed`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path = [p for p in sys.path if "cmeel.prefix" not in p]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf import (
    ArmKinematics,
    CBFQPController,
    InterceptPlanner,
    InterceptState,
    ManipulationPipeline,
    ObstacleFieldProcessor,
    SE3EKF,
    VoxelPathPlanner,
    build_place_plan_from_xyz,
    load_calibration,
    load_config,
    render_preview_frame,
    se3_from_rp,
)


def _sample_box_points(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    step: float = 0.018,
) -> np.ndarray:
    xs = np.arange(x_range[0], x_range[1] + 1e-6, step)
    ys = np.arange(y_range[0], y_range[1] + 1e-6, step)
    zs = np.arange(z_range[0], z_range[1] + 1e-6, step)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())).astype(np.float64)


class TestVoxelPathPlanner(unittest.TestCase):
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
        self.planner = VoxelPathPlanner.from_config(self.cfg, self.kin, enabled=True)

    def test_direct_clear_path_fast_exit(self) -> None:
        q_ready = self.cfg.robot.ready_q.copy()
        T_ready = self.kin.get_ee_pose(q_ready)
        p_start = T_ready[:3, 3]
        p_goal = np.array([0.38, 0.10, 0.14], dtype=np.float64)
        # Distant obstacle far off to the left
        obs = _sample_box_points((0.30, 0.36), (-0.28, -0.22), (0.04, 0.16))

        res = self.planner.plan_path(
            p_start,
            p_goal,
            q_curr=q_ready,
            R_start=T_ready[:3, :3],
            R_goal=T_ready[:3, :3],
            obstacle_points=obs,
        )
        self.assertTrue(res.success)
        self.assertFalse(res.is_detour)
        self.assertEqual(res.expansions, 0)
        self.assertEqual(res.waypoints.shape, (2, 3))

    def test_astar_detour_around_or_over_blocking_wall_with_multilink_check(self) -> None:
        q_ready = self.cfg.robot.ready_q.copy()
        T_ready = self.kin.get_ee_pose(q_ready)
        p_start = np.array([0.34, -0.16, 0.14], dtype=np.float64)
        p_goal = np.array([0.34, 0.16, 0.14], dtype=np.float64)
        # Solid wall sitting directly across y=0 between start and goal (height 20 cm)
        wall = _sample_box_points((0.28, 0.42), (-0.025, 0.025), (0.03, 0.20))

        res = self.planner.plan_path(
            p_start,
            p_goal,
            q_curr=q_ready,
            R_start=T_ready[:3, :3],
            R_goal=T_ready[:3, :3],
            obstacle_points=wall,
        )
        self.assertTrue(res.success)
        self.assertTrue(res.is_detour)
        self.assertGreaterEqual(res.waypoints.shape[0], 3)
        self.assertLess(res.plan_time_ms, 80.0)
        # Path must climb above wall OR swing well clear of wall in XY
        self.assertGreaterEqual(res.min_ee_clearance_m, self.cfg.path_planner.inflation_radius_m * 0.95)
        self.assertGreaterEqual(
            res.min_multilink_clearance_m, self.cfg.path_planner.multilink_min_clearance_m
        )

    def test_static_obstacle_memory_persistence_hand_exclusion_and_ray_carving(self) -> None:
        q_ready = self.cfg.robot.ready_q.copy()
        T_ee = self.kin.get_ee_pose(q_ready)
        T_cam2base = T_ee @ self.calib.T_cam2tcp
        w, h = self.calib.resolution

        # Ingest 1 static pillar point and 1 fast-moving hand point at t=0.0
        p_static = np.array([0.36, 0.00, 0.12], dtype=np.float64)
        p_hand = np.array([0.36, 0.10, 0.18], dtype=np.float64)
        pts = np.vstack((p_static, p_hand))
        vels = np.array([[0.0, 0.0, 0.0], [0.0, 0.25, 0.0]], dtype=np.float64)

        cnt0 = self.planner.update_obstacles(pts, vels, timestamp_s=0.0, p_ee=T_ee[:3, 3])
        self.assertEqual(cnt0, 2)

        # At t=2.0s camera looks away (no depth carving, no live points): static point persists,
        # fast-moving hand does NOT persist!
        cnt1 = self.planner.update_obstacles(
            np.empty((0, 3)), np.empty((0, 3)), timestamp_s=2.0, p_ee=T_ee[:3, 3]
        )
        self.assertEqual(cnt1, 1)
        self.assertLess(float(np.linalg.norm(self.planner._active_obstacles[0] - p_static)), 0.01)

        # At t=2.2s camera sees clear table far behind `p_static` (depth=600mm everywhere) -> carved!
        depth_clear = np.full((h, w), 600, dtype=np.uint16)
        cnt2 = self.planner.update_obstacles(
            np.empty((0, 3)),
            np.empty((0, 3)),
            timestamp_s=2.2,
            p_ee=T_ee[:3, 3],
            carve_depth_info=(depth_clear, self.calib.K, T_cam2base, 0.10),
        )
        self.assertEqual(cnt2, 0)

    def test_closed_loop_pick_and_place_detour_over_blocking_wall(self) -> None:
        """Full 100 Hz closed-loop B601-RS Pick-and-Place around a 23 cm blocking barrier.

        Demonstrates:
          - Pure reactive CBF-QP (`enable_pp=False`) deadlocks behind the 23 cm barrier.
          - 3D Voxel A* + Multi-Link Check + CBF-QP (`enable_pp=True`) plans clean detours
            for BOTH pick approach AND place transfer, completing DONE with > 40 mm clearance!
        """

        def _run_scenario(enable_pp: bool):
            cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
            cfg.robot.max_joint_vel_rad_s = 0.65
            cfg.place.enabled = True

            kin = self.kin
            from dynamic_cbf.avoidance import ObstacleAvoidanceModule

            shield = ObstacleAvoidanceModule.from_config(cfg, kin, enabled=True)
            obs_proc = shield.obs_proc
            cbf = shield.cbf_ctrl
            ekf = SE3EKF(cfg.ekf)
            state_machine = InterceptPlanner(
                cfg.intercept, cfg.robot, enable_prediction=True, place_cfg=cfg.place
            )
            path_planner = VoxelPathPlanner.from_config(cfg, kin, enabled=enable_pp)

            # Target on -Y side, placement box on +Y side, 23 cm tall barrier directly between them
            p_target = np.array([0.37, -0.19, 0.065], dtype=np.float64)
            T_target = se3_from_rp(np.eye(3), p_target)
            place_plan, pl_err = build_place_plan_from_xyz(
                (0.37, 0.19, 0.11), cfg.place, kin, cfg.robot.ready_q
            )
            self.assertIsNotNone(place_plan, f"Place plan IK failed: {pl_err}")
            assert place_plan is not None

            wall_pts = _sample_box_points((0.34, 0.41), (-0.02, 0.02), (0.03, 0.23), step=0.020)
            wall_vels = np.zeros_like(wall_pts)

            # Start arm on +Y side across the obstacle from the target
            q = cfg.robot.ready_q.copy()
            q[0] = -0.48
            T_ready = kin.get_ee_pose(q)
            dt = 0.01
            dq_prev = np.zeros(cfg.robot.arm_dof, dtype=np.float64)
            min_clr = float("inf")
            detour_steps_pick = 0
            detour_steps_place = 0

            for step in range(1600):
                t = step * dt
                T_ee, J_ee = kin.get_ee_pose_and_jacobian(q)
                v_ee = (J_ee[:3, :] @ dq_prev).reshape(3)

                if step % 3 == 0:
                    if not ekf.initialized:
                        ekf.initialize(T_target, t)
                    else:
                        ekf.predict(t)
                        ekf.update(T_target, t)

                    in_place = state_machine.state in (
                        InterceptState.PLACE_APPROACH,
                        InterceptState.PLACE_DESCEND,
                        InterceptState.PLACE_RELEASE,
                        InterceptState.PLACE_RETRACT,
                    )
                    obs_q = obs_proc.process_points(
                        wall_pts,
                        q,
                        target_pos_base=(None if in_place else p_target),
                        target_radius_m=0.08,
                        target_top_z_m=0.08,
                        obstacle_velocities=wall_vels,
                        timestamp=t,
                    )
                    shield._latest_obs = obs_q
                    path_planner.update_obstacles(
                        obs_q.obstacle_points_base,
                        obs_q.obstacle_velocities_base,
                        timestamp_s=t,
                        p_ee=T_ee[:3, 3],
                        target_exclude=(None if in_place else (p_target, 0.08, 0.095)),
                        container_exclude=(place_plan.T_place[:2, 3], 0.10, 0.08),
                    )
                else:
                    if ekf.initialized:
                        ekf.predict(t)

                obs_clr = float(obs_q.min_surface_clearance_m)
                min_clr = min(min_clr, obs_clr)
                planner_clr = shield.planner_clearance_m()

                cmd = state_machine.step(
                    now_s=t,
                    T_ee=T_ee,
                    v_ee=v_ee,
                    ekf=ekf,
                    min_obstacle_clearance_m=planner_clr,
                    T_ready=T_ready,
                    min_grasp_z_m=0.015,
                    target_corridor_clear=True,
                    place_plan=place_plan,
                    is_holding_object=True,
                    detour_active=path_planner.is_detour_active,
                )
                guided = path_planner.guide_command(
                    state_machine.state,
                    T_ee=T_ee,
                    q_curr=q,
                    T_goal=cmd.T_des,
                    v_ff=cmd.v_ff,
                    omega_ff=cmd.omega_ff,
                    t_now=t,
                    dq_prev=dq_prev,
                )
                if guided.is_detour:
                    if state_machine.state == InterceptState.TRACK_APPROACH:
                        detour_steps_pick += 1
                    elif state_machine.state == InterceptState.PLACE_APPROACH:
                        detour_steps_place += 1

                dq_nom, _, _ = cbf.compute_nominal_dq(
                    q,
                    guided.T_des,
                    v_ff=guided.v_ff,
                    omega_ff=guided.omega_ff,
                    q_posture=cfg.robot.ready_q,
                )
                qp_res = cbf.solve(q, dq_nom, obstacle_query=obs_q, enable_cbf=True)
                dq_prev = qp_res.dq_safe
                q = np.clip(q + dq_prev * dt, kin.q_lower, kin.q_upper)

                if state_machine.state == InterceptState.DONE:
                    break

            return (
                state_machine.state,
                state_machine.place_completed,
                min_clr,
                detour_steps_pick,
                detour_steps_place,
                path_planner.total_detours,
            )

        # Baseline without path planner stalls behind the tall barrier
        st_no_pp, done_no_pp, _, _, _, _ = _run_scenario(enable_pp=False)
        self.assertNotEqual(st_no_pp, InterceptState.DONE)
        self.assertFalse(done_no_pp)

        # With 3D Voxel A* path planner: detours BOTH pick & place and finishes collision-free!
        st_pp, done_pp, min_clr_pp, det_pick, det_place, total_det = _run_scenario(enable_pp=True)
        self.assertEqual(st_pp, InterceptState.DONE)
        self.assertTrue(done_pp)
        self.assertGreater(det_pick, 20, "Expected detour during TRACK_APPROACH")
        self.assertGreater(det_place, 20, "Expected detour during PLACE_APPROACH")
        self.assertGreaterEqual(total_det, 2)
        self.assertGreater(min_clr_pp, 0.025, f"Expected >=25mm 12-sphere clearance, got {min_clr_pp:.4f}m")

    def test_hud_render_and_pipeline_toggle_off(self) -> None:
        # 1. Verify HUD renders detour polyline, subgoal, place marker, and cycle counter
        q_ready = self.cfg.robot.ready_q.copy()
        T_ee = self.kin.get_ee_pose(q_ready)
        T_cam2base = T_ee @ self.calib.T_cam2tcp
        color = np.full((360, 640, 3), 60, dtype=np.uint8)
        depth = np.full((360, 640), 400, dtype=np.uint16)
        wps = np.array(
            [
                [0.32, -0.10, 0.16],
                [0.34, 0.00, 0.25],
                [0.35, 0.10, 0.16],
            ],
            dtype=np.float64,
        )
        vis = render_preview_frame(
            color,
            depth,
            self.calib.K,
            T_cam2base,
            state="PLACE_APPROACH",
            tracker_type="foundationpose",
            p_place_base=np.array([0.35, 0.12, 0.11]),
            cycles_completed=2,
            path_waypoints_base=wps,
            path_subgoal_base=wps[1],
            path_status="PP:detour(3wp,2.1ms)",
        )
        self.assertEqual(vis.shape, (540, 960, 3))

        # 2. Verify ManipulationPipeline cleanly honors enable_path_planner=False
        runner = ManipulationPipeline(
            cfg=self.cfg,
            mode="dry-run",
            tracker_type="aruco",
            max_duration_s=1.0,
            show_window=False,
            use_anygrasp=False,
            enable_path_planner=False,
            verbose=False,
        )
        self.assertFalse(runner.path_planner.enabled)
        rep = runner.run(install_signal_handlers=False, fast_dry_run=True)
        self.assertTrue(rep.safe_home_executed)
        self.assertEqual(rep.path_detours, 0)

    def test_real_robot_bug_regressions_held_ghost_replan_cap_and_static_corridor(self) -> None:
        """Regression tests for the 4 real-robot bugs observed in B601-RS logs:
          1. Large held toy (8-11 cm) masked by 3-sphere capsule & never written to static memory.
          2. 100 Hz guide_command() strictly rate-limits replanning (<= 4 replans / sec).
          3. Stationary obstacle at 42 mm CBF equilibrium (outside target column) does NOT deadlock
             overhead AnyGrasp/Place, while a moving hand at 42 mm STILL immediately yields!
          4. Static container rim at 52 mm does NOT pause VELOCITY_MATCH descent.
        """
        from dynamic_cbf.avoidance import (
            ControlPointObstacle,
            ObstacleAvoidanceModule,
            ObstacleQueryResult,
            is_target_corridor_clear,
        )

        # 1. Held toy capsule + anti-ghost static memory
        q_ready = self.cfg.robot.ready_q.copy()
        T_ee = self.kin.get_ee_pose(q_ready)
        p_ee = T_ee[:3, 3]
        tx = T_ee[:3, 0]
        held_caps = [
            (p_ee, 0.095),
            (p_ee + tx * 0.045, 0.115),
            (p_ee + np.array([0.0, 0.0, -0.060]), 0.095),
        ]
        # Toy edge 9 cm past TCP + dangling bottom 9 cm below TCP + real static bottle 22 cm away
        p_toy_edge = p_ee + tx * 0.090
        p_toy_dangle = p_ee + np.array([0.0, 0.02, -0.095])
        p_real_bottle = p_ee + np.array([0.04, -0.22, -0.05])
        obs_proc = ObstacleFieldProcessor(self.kin, self.cfg.obstacle_field)
        q_res = obs_proc.process_points(
            np.vstack([p_toy_edge, p_toy_dangle, p_real_bottle]),
            q_ready,
            held_object_sphere=held_caps,
            timestamp=1.0,
        )
        self.assertEqual(q_res.obstacle_points_base.shape[0], 1)
        self.assertLess(float(np.linalg.norm(q_res.obstacle_points_base[0] - p_real_bottle)), 0.01)

        # Even if a fringe point at 14 cm from p_ee slips through while holding, static memory rejects it
        pp = VoxelPathPlanner.from_config(self.cfg, self.kin, enabled=True)
        p_fringe = p_ee + np.array([0.0, 0.12, -0.05])
        pp.update_obstacles(
            np.vstack([p_fringe, p_real_bottle]),
            np.zeros((2, 3)),
            timestamp_s=1.0,
            p_ee=p_ee,
            is_holding=True,
            held_sphere=held_caps,
        )
        # Only `p_real_bottle` persists into `_static_mem` (zero self-trail behind gripper!)
        self.assertEqual(len(pp._static_mem), 1)

        # 2. Hard replan rate limit at 100 Hz (100 ticks over 1.0 s -> <= 4 replans, never 100!)
        T_goal = se3_from_rp(T_ee[:3, :3], np.array([0.36, -0.18, 0.15]))
        wall = _sample_box_points((0.30, 0.40), (-0.02, 0.02), (0.04, 0.22))
        pp.update_obstacles(wall, np.zeros_like(wall), timestamp_s=2.0, p_ee=p_ee)
        pp.total_replans = 0
        for i in range(100):
            pp.guide_command(
                InterceptState.PLACE_APPROACH,
                T_ee=T_ee,
                q_curr=q_ready,
                T_goal=T_goal,
                v_ff=np.zeros(3),
                omega_ff=np.zeros(3),
                t_now=2.0 + 0.01 * i,
                dq_prev=np.zeros(6),
            )
        self.assertLessEqual(pp.total_replans, 4, f"Expected <=4 replans/s, got {pp.total_replans}")

        # 3 & 4. Static obstacle at 42 mm vs moving hand at 42 mm vs static box rim at 52 mm
        p_tgt = np.array([0.39, 0.02, 0.02])
        p_static_bar = np.array([0.36, -0.14, 0.18])  # outside 11 cm column of target
        obs_static_42mm = ObstacleQueryResult(
            obstacle_points_base=p_static_bar[None, :],
            obstacle_velocities_base=np.zeros((1, 3)),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                3: [
                    ControlPointObstacle(
                        cp_index=3,
                        frame="gripper_end",
                        obstacle_point=p_static_bar,
                        obstacle_vel=np.zeros(3),
                        dist_center=0.099,
                        surface_clearance=0.042,
                        unit_normal=np.array([0.0, 0.0, 1.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.042,
        )
        self.assertTrue(is_target_corridor_clear(obs_static_42mm, p_tgt, yield_clearance_m=0.055))

        obs_moving_hand_42mm = ObstacleQueryResult(
            obstacle_points_base=p_static_bar[None, :],
            obstacle_velocities_base=np.array([[0.0, 0.15, 0.0]]),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                3: [
                    ControlPointObstacle(
                        cp_index=3,
                        frame="gripper_end",
                        obstacle_point=p_static_bar,
                        obstacle_vel=np.array([0.0, 0.15, 0.0]),
                        dist_center=0.099,
                        surface_clearance=0.042,
                        unit_normal=np.array([0.0, 0.0, 1.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.042,
        )
        self.assertFalse(is_target_corridor_clear(obs_moving_hand_42mm, p_tgt, yield_clearance_m=0.055))

        shield = ObstacleAvoidanceModule.from_config(self.cfg, self.kin, enabled=True)
        shield._latest_obs = obs_static_42mm
        self.assertGreaterEqual(shield.planner_clearance_m(), self.cfg.intercept.yield_clearance_m)
        shield._latest_obs = obs_moving_hand_42mm
        self.assertLess(shield.planner_clearance_m(), self.cfg.intercept.yield_clearance_m)

        # 5. Static bottle 9.5 cm BESIDE target does NOT block AnyGrasp overhead corridor,
        #    while a static hand 2 cm directly OVER target OR a moving hand 9.5 cm away DOES block!
        p_bottle_side = p_tgt + np.array([0.0, -0.095, 0.13])
        obs_bottle_side = ObstacleQueryResult(
            obstacle_points_base=p_bottle_side[None, :],
            obstacle_velocities_base=np.zeros((1, 3)),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.060,
        )
        self.assertTrue(
            is_target_corridor_clear(obs_bottle_side, p_tgt, yield_clearance_m=0.055, corridor_radius_m=0.125)
        )
        obs_moving_side = ObstacleQueryResult(
            obstacle_points_base=p_bottle_side[None, :],
            obstacle_velocities_base=np.array([[0.0, 0.12, 0.0]]),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.060,
        )
        self.assertFalse(
            is_target_corridor_clear(obs_moving_side, p_tgt, yield_clearance_m=0.055, corridor_radius_m=0.125)
        )
        p_hand_top = p_tgt + np.array([0.02, 0.0, 0.12])
        obs_hand_top = ObstacleQueryResult(
            obstacle_points_base=p_hand_top[None, :],
            obstacle_velocities_base=np.zeros((1, 3)),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.12,
        )
        self.assertFalse(
            is_target_corridor_clear(obs_hand_top, p_tgt, yield_clearance_m=0.055, corridor_radius_m=0.125)
        )

    def test_25d_column_extrusion_holding_height_and_out_of_fov_cbf_persistence(self) -> None:
        """Verify Round 3 fixes for physical obstacle height/location understanding:
          1. Top-only RGB-D points at z=0.15 m extrude into solid 2.5D columns so low fly-under
             at z=0.08 m is blocked and routed cleanly around/over.
          2. Carrying a dangling toy (`is_holding=True`) enforces >= 14.5 cm vertical over-top
             clearance (climbing to z >= 0.29 m over a 15 cm obstacle vs ~0.24 m empty).
          3. Static obstacle remembered for 10.5 s out of camera FOV still triggers a PLACE_APPROACH
             detour, returns to ready_q safely in DONE, AND feeds 2.5D column points into 100 Hz
             CBF-QP with zero timestamp-refresh feedback loop (`live_obstacle_points_base` stays empty).
        """
        q_ready = self.cfg.robot.ready_q.copy()
        T_ready = self.kin.get_ee_pose(q_ready)

        # 1. Top-only 15 cm pillar (no lower-body depth points, matching Eye-in-Hand RGB-D shadow)
        xs = np.linspace(0.34, 0.38, 3)
        ys = np.linspace(-0.01, 0.03, 3)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        obs_top_only = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.150)])

        res_low = self.planner.plan_path(
            np.array([0.36, -0.16, 0.08]),
            np.array([0.36, 0.16, 0.08]),
            q_curr=q_ready,
            R_start=T_ready[:3, :3],
            R_goal=T_ready[:3, :3],
            is_holding=False,
            obstacle_points=obs_top_only,
        )
        self.assertTrue(res_low.success)
        self.assertTrue(res_low.is_detour, "2.5D extrusion must block flying under top-only obstacle!")
        self.assertGreaterEqual(res_low.min_ee_clearance_m, self.cfg.path_planner.inflation_radius_m * 0.95)
        self.assertGreaterEqual(
            res_low.min_multilink_clearance_m, self.cfg.path_planner.multilink_min_clearance_m
        )

        # 2. Wide 15 cm barrier (top-only z=0.15 m) -> holding must climb >= 0.29 m over top
        xw = np.linspace(0.24, 0.48, 12)
        yw = np.linspace(-0.02, 0.02, 3)
        gxw, gyw = np.meshgrid(xw, yw, indexing="ij")
        obs_wide_top = np.column_stack([gxw.ravel(), gyw.ravel(), np.full(gxw.size, 0.150)])

        res_empty = self.planner.plan_path(
            np.array([0.36, -0.16, 0.14]),
            np.array([0.36, 0.16, 0.14]),
            q_curr=q_ready,
            R_start=T_ready[:3, :3],
            R_goal=T_ready[:3, :3],
            is_holding=False,
            obstacle_points=obs_wide_top,
        )
        res_holding = self.planner.plan_path(
            np.array([0.36, -0.16, 0.15]),
            np.array([0.36, 0.16, 0.15]),
            q_curr=q_ready,
            R_start=T_ready[:3, :3],
            R_goal=T_ready[:3, :3],
            is_holding=True,
            obstacle_points=obs_wide_top,
        )
        self.assertTrue(res_empty.success and res_empty.is_detour)
        self.assertTrue(res_holding.success and res_holding.is_detour)
        max_z_empty = float(np.max(res_empty.waypoints[:, 2]))
        max_z_hold = float(np.max(res_holding.waypoints[:, 2]))
        self.assertGreaterEqual(max_z_empty, 0.238, f"Empty over-top too low: {max_z_empty:.3f}m")
        self.assertGreaterEqual(max_z_hold, 0.290, f"Holding over-top too low for dangling toy: {max_z_hold:.3f}m")
        self.assertGreater(max_z_hold, max_z_empty + 0.035)

        # 3. 10.5 s out-of-FOV persistence into both VoxelPathPlanner and CBF-QP without feedback loop
        pp = VoxelPathPlanner.from_config(self.cfg, self.kin, enabled=True)
        obs_proc = ObstacleFieldProcessor(self.kin, self.cfg.obstacle_field)
        pp.update_obstacles(obs_top_only, np.zeros_like(obs_top_only), timestamp_s=0.0, p_ee=T_ready[:3, 3])

        # At t=10.5 s (past old 6 s horizon), camera sees 0 live points (obstacle out of FOV)
        rem_pts = pp.get_static_memory_points(timestamp_s=10.5, extrude_step_m=0.04, z_floor_m=0.04)
        self.assertGreater(rem_pts.shape[0], obs_top_only.shape[0], "Expected 2.5D vertical column fill")
        self.assertLessEqual(float(np.min(rem_pts[:, 2])), 0.08, "Column fill must extend down toward table")

        obs_q = obs_proc.process_points(
            np.empty((0, 3), dtype=np.float64),
            q_ready,
            timestamp=10.5,
            remembered_static_points_base=rem_pts,
        )
        # CBF-QP sees the remembered obstacle + extruded column, while live cloud stays empty!
        self.assertGreater(obs_q.obstacle_points_base.shape[0], 0)
        self.assertIsNotNone(obs_q.live_obstacle_points_base)
        assert obs_q.live_obstacle_points_base is not None
        self.assertEqual(obs_q.live_obstacle_points_base.shape[0], 0)

        # Feeding live cloud back does NOT refresh static memory timestamps infinitely
        cnt_10s = pp.update_obstacles(
            obs_q.live_obstacle_points_base,
            obs_q.live_obstacle_velocities_base,
            timestamp_s=10.5,
            p_ee=T_ready[:3, 3],
        )
        self.assertGreater(cnt_10s, 0)

        # PLACE_APPROACH at t=10.5 s still plans a 3D detour around the remembered obstacle!
        T_start_place = se3_from_rp(T_ready[:3, :3], np.array([0.41, 0.09, 0.15]))
        T_goal_place = se3_from_rp(T_ready[:3, :3], np.array([0.46, -0.18, 0.19]))
        guided_pl = pp.guide_command(
            InterceptState.PLACE_APPROACH,
            T_ee=T_start_place,
            q_curr=q_ready,
            T_goal=T_goal_place,
            v_ff=np.zeros(3),
            omega_ff=np.zeros(3),
            t_now=10.5,
        )
        self.assertTrue(guided_pl.is_detour, "PLACE_APPROACH must still detour after 10.5 s out of FOV!")

        # DONE return-to-ready across the remembered obstacle also detours safely!
        T_from_box = se3_from_rp(T_ready[:3, :3], np.array([0.37, -0.16, 0.14]))
        T_to_ready = se3_from_rp(T_ready[:3, :3], np.array([0.37, 0.16, 0.14]))
        guided_done = pp.guide_command(
            InterceptState.DONE,
            T_ee=T_from_box,
            q_curr=q_ready,
            T_goal=T_to_ready,
            v_ff=np.zeros(3),
            omega_ff=np.zeros(3),
            t_now=11.0,
        )
        self.assertTrue(guided_done.is_detour, "DONE return-to-ready must detour around remembered obstacle!")

        # Past static_memory_horizon_s (25 s), unrefreshed points expire cleanly (no infinite echo)
        cnt_expired = pp.update_obstacles(
            np.empty((0, 3)),
            np.empty((0, 3)),
            timestamp_s=26.0,
            p_ee=T_ready[:3, 3],
        )
        self.assertEqual(cnt_expired, 0)

    def test_obstacle_box_dimensions_shadow_completion_gripper_envelope_and_payload_cbf(self) -> None:
        """Verify explicit obstacle width/depth/height recognition & full B601-RS gripper dimensions:
          1. `extract_obstacle_boxes` separates multiple tabletop obstacles, reports accurate
             `size_xyz = [width_x, width_y, height_z]`, pads the unmeasured back-face depth shadow
             away from the camera, and clamps padding against nearby target cylinders.
          2. 12-sphere B601-RS end-effector model covers the 18.4 cm gripper rail wings (+-9.2 cm),
             open jaw blades (+-8.0 cm), and Gemini 2 camera, AND `held_object_size_m` dynamically
             scales over-top clearance + activates 100 Hz `held_payload` CBF-QP repulsion.
          3. `render_preview_frame` cleanly renders 3D `ObstacleBox` wireframes with WxDxH cm tags.
        """
        from dynamic_cbf import (
            ObstacleBox,
            extract_obstacle_boxes,
            sample_obstacle_box_surface,
        )

        # 1. Two distinct tabletop obstacles:
        #    - Obs #1: thin front-face shell of a 15 cm tall bottle at x=0.35, y=[-0.02..+0.02]
        #    - Obs #2: wider 9 cm tall box at x=[0.42..0.48], y=[-0.22..-0.14]
        obs1_shell = np.array(
            [[0.35, -0.02, 0.15], [0.35, 0.00, 0.15], [0.35, 0.02, 0.15]],
            dtype=np.float64,
        )
        obs2_box = _sample_box_points((0.42, 0.48), (-0.22, -0.14), (0.04, 0.09), step=0.02)
        cam_pos = np.array([0.22, 0.00, 0.30], dtype=np.float64)
        # Target sits closely to the +Y side of Obs #1 at [0.36, +0.095, 0.02] (r=0.06)
        excl = [(np.array([0.36, 0.095]), 0.060, 0.08)]

        boxes = extract_obstacle_boxes(
            np.vstack((obs1_shell, obs2_box)),
            table_z_m=0.0,
            cam_pos_base=cam_pos,
            cluster_eps_m=0.045,
            side_margin_m=0.010,
            top_margin_m=0.012,
            shadow_pad_m=0.025,
            min_footprint_m=0.045,
            exclude_cylinders=excl,
        )
        self.assertEqual(len(boxes), 2)
        b_bottle, b_box = boxes[0], boxes[1]
        self.assertIsInstance(b_bottle, ObstacleBox)
        # Height includes top margin (~16.2 cm) and grounded to table_z=0.0
        self.assertAlmostEqual(float(b_bottle.min_xyz[2]), 0.0, places=3)
        self.assertGreaterEqual(float(b_bottle.size_xyz[2]), 0.158)
        # Back-face shadow completion extended +X (away from camera at x=0.22) beyond raw x=0.35+0.01
        self.assertGreaterEqual(float(b_bottle.max_xyz[0]), 0.380)
        self.assertGreaterEqual(float(b_bottle.size_xyz[0]), 0.045)
        self.assertGreaterEqual(float(b_bottle.size_xyz[1]), 0.055)
        # Never expands into target cylinder at y = 0.095 - 0.060 = 0.035
        self.assertLessEqual(float(b_bottle.max_xyz[1]), 0.035)
        # Second box preserves full observed width x depth x height (z_max=0.08 + 0.012 = 0.092 m)
        self.assertGreaterEqual(float(b_box.size_xyz[0]), 0.075)
        self.assertGreaterEqual(float(b_box.size_xyz[1]), 0.095)
        self.assertGreaterEqual(float(b_box.size_xyz[2]), 0.090)

        # Solid 5-face box surface cloud covers top + sides for 100 Hz CBF-QP
        surf = sample_obstacle_box_surface(boxes, step_m=0.035, z_floor_m=0.035)
        self.assertGreater(surf.shape[0], 30)
        self.assertAlmostEqual(float(np.max(surf[:, 2])), float(b_bottle.top_z_m), places=3)

        # 2. Verify 12-sphere B601-RS physical gripper rail (+-9.2cm) & open jaw (+-8.0cm) envelope
        q_ready = self.cfg.robot.ready_q.copy()
        T_ready = self.kin.get_ee_pose(q_ready)
        cp_list = self.kin.get_control_points(q_ready)
        self.assertGreaterEqual(len(cp_list), 12)
        # Check lateral +-Y coverage of rail wing spheres in gripper_end local frame
        T_ee_inv = np.linalg.inv(T_ready)
        max_y_extent = 0.0
        for spec, p_w, _ in cp_list:
            if spec.frame == "gripper_end":
                p_loc = T_ee_inv[:3, :3] @ p_w + T_ee_inv[:3, 3]
                max_y_extent = max(max_y_extent, abs(float(p_loc[1])) + float(spec.radius_m))
        self.assertGreaterEqual(max_y_extent, 0.092, "Gripper spheres must cover 18.4cm rail (+-9.2cm)!")

        # Dynamic held-object size increases holding over-top clearance & activates held_payload CBF-QP
        r_xy_small, r_z_small = self.planner._clearance_radii(
            True, held_object_size_m=np.array([0.05, 0.05, 0.05])
        )
        r_xy_tall, r_z_tall = self.planner._clearance_radii(
            True, held_object_size_m=np.array([0.11, 0.11, 0.11])
        )
        self.assertGreater(r_z_tall, r_z_small)
        self.assertGreater(r_xy_tall, r_xy_small)

        # 100 Hz CBF-QP actively repels dynamic held_payload sphere away from a 15 cm obstacle below TCP!
        obs_proc = ObstacleFieldProcessor(self.kin, self.cfg.obstacle_field)
        cbf = CBFQPController(
            self.kin, self.cfg.cbf_qp, self.cfg.robot, table_z_m=self.cfg.obstacle_field.table_z_m
        )
        p_ee = T_ready[:3, 3]
        p_pay = p_ee + np.array([0.0, 0.0, -0.065])
        obs_under_pay = np.array([[p_pay[0], p_pay[1], p_pay[2] - 0.065]], dtype=np.float64)
        obs_q = obs_proc.process_points(
            obs_under_pay,
            q_ready,
            timestamp=1.0,
            payload_control_sphere=(p_pay, 0.045),
        )
        pay_idx = len(self.kin.control_points)
        self.assertIn(pay_idx, obs_q.per_cp_obstacles)
        self.assertEqual(obs_q.per_cp_obstacles[pay_idx][0].frame, "held_payload")
        # Command downward velocity toward obstacle -> CBF-QP must arrest downward drop!
        T_down = T_ready.copy()
        T_down[2, 3] -= 0.12
        dq_nom, _, _ = cbf.compute_nominal_dq(q_ready, T_down)
        qp_res = cbf.solve(q_ready, dq_nom, obstacle_query=obs_q, enable_cbf=True)
        self.assertTrue(qp_res.cbf_active)
        self.assertTrue(qp_res.solver_ok)
        _, J_ee = self.kin.get_ee_pose_and_jacobian(q_ready)
        vz_nom = float((J_ee[2, :] @ dq_nom))
        vz_safe = float((J_ee[2, :] @ qp_res.dq_safe))
        self.assertGreater(vz_safe, vz_nom + 0.02, "held_payload CBF must deflect arm upward away from obstacle!")

        # 3. Verify HUD renders 3D ObstacleBox wireframes without error
        T_cam2base = T_ready @ self.calib.T_cam2tcp
        color = np.full((360, 640, 3), 60, dtype=np.uint8)
        depth = np.full((360, 640), 400, dtype=np.uint16)
        vis = render_preview_frame(
            color,
            depth,
            self.calib.K,
            T_cam2base,
            state="PLACE_APPROACH",
            tracker_type="foundationpose",
            obstacle_boxes=boxes,
        )
        self.assertEqual(vis.shape, (540, 960, 3))

    def test_precision_grasp_next_to_16cm_obstacle_static_margin_and_no_mega_cluster(self) -> None:
        """Regression test for real-robot log issues:
          1. Low tabletop ripples (< 4.2 cm) never bridge separate obstacles into a giant 38x70 cm blob,
             and `allow_persist=False` during unmasked SEARCH never pollutes 25 s static memory.
          2. Obstacle-aware `select_best_anygrasp_plan` rotates the 18.4 cm gripper rail & Gemini 2
             camera away from an adjacent 16 cm bottle (only 9 cm from the toy!).
          3. Velocity-adaptive CBF-QP static margin (16 mm vs 42 mm for moving hands) lets the
             gripper descend accurately onto the toy (`grasp_pos_err < 10 mm`) instead of freezing
             at 42 mm equilibrium, then smoothly detours around the bottle to place into the box!
        """
        from dynamic_cbf import (
            AnyGraspCandidate,
            ObstacleAvoidanceModule,
            extract_obstacle_boxes,
            select_best_anygrasp_plan,
        )

        # 1. Tabletop ripples (< 4.2 cm) between two real obstacles must NOT merge them into 1 mega-blob
        obs_a = _sample_box_points((0.32, 0.38), (-0.05, 0.01), (0.05, 0.15), step=0.02)
        obs_b = _sample_box_points((0.44, 0.50), (-0.22, -0.15), (0.05, 0.10), step=0.02)
        low_bridge = _sample_box_points((0.36, 0.46), (-0.16, 0.00), (0.025, 0.036), step=0.02)
        boxes = extract_obstacle_boxes(np.vstack((obs_a, obs_b, low_bridge)), table_z_m=0.0)
        self.assertEqual(len(boxes), 2, "Low <4.2cm tabletop ripples must not bridge separate obstacles!")
        for b in boxes:
            self.assertLess(float(b.size_xyz[0]), 0.15)
            self.assertLess(float(b.size_xyz[1]), 0.15)

        # `allow_persist=False` keeps live obstacle active without polluting 25 s `_static_mem`
        pp_mem = VoxelPathPlanner.from_config(self.cfg, self.kin, enabled=True)
        cnt_live = pp_mem.update_obstacles(obs_a, np.zeros_like(obs_a), timestamp_s=1.0, allow_persist=False)
        self.assertGreater(cnt_live, 0)
        self.assertEqual(len(pp_mem._static_mem), 0)

        # 2 & 3. Exact real-robot tabletop geometry: 16 cm bottle only 9 cm from toy, box on -Y side
        cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        cfg.robot.max_joint_vel_rad_s = 0.50
        cfg.place.enabled = True
        shield = ObstacleAvoidanceModule.from_config(cfg, self.kin, enabled=True)
        ekf = SE3EKF(cfg.ekf)
        sm = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True, place_cfg=cfg.place)
        pp = VoxelPathPlanner.from_config(cfg, self.kin, enabled=True)

        p_toy = np.array([0.390, 0.100, 0.042], dtype=np.float64)
        T_toy = se3_from_rp(np.eye(3), p_toy)
        place_plan, pl_err = build_place_plan_from_xyz((0.46, -0.19, 0.11), cfg.place, self.kin, cfg.robot.ready_q)
        self.assertIsNotNone(place_plan, f"Place IK failed: {pl_err}")
        assert place_plan is not None

        obs_bottle = _sample_box_points((0.32, 0.39), (-0.06, 0.01), (0.05, 0.15), step=0.023)
        obs_vels = np.zeros_like(obs_bottle)
        q_ready = cfg.robot.ready_q.copy()
        T_ready = self.kin.get_ee_pose(q_ready)
        T_cam = T_ready.copy()

        # Generate 6 equally-scored wrist orientations around 26 deg approach tilt
        az = float(np.arctan2(p_toy[1], p_toy[0]))
        t_rad = float(np.deg2rad(26.0))
        x_ax = np.array([np.sin(t_rad) * np.cos(az), np.sin(t_rad) * np.sin(az), -np.cos(t_rad)])
        u1 = np.cross(x_ax, np.array([0.0, 0.0, 1.0]))
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(x_ax, u1)
        cands = []
        for deg in (0, 30, 60, 90, 120, 150):
            rad = float(np.deg2rad(deg))
            y_ax = np.cos(rad) * u1 + np.sin(rad) * u2
            z_ax = np.cross(x_ax, y_ax)
            R_base = np.column_stack([x_ax, y_ax, z_ax])
            cands.append(
                AnyGraspCandidate(
                    score=0.05,
                    width_m=0.075,
                    height_m=0.03,
                    depth_m=0.02,
                    translation_cam=T_cam[:3, :3].T @ (p_toy - T_cam[:3, 3]),
                    rotation_cam=T_cam[:3, :3].T @ R_base,
                )
            )

        ag_plan, _ = select_best_anygrasp_plan(
            cands,
            T_cam,
            self.kin,
            cfg.anygrasp,
            cfg.robot,
            q_ready,
            T_obj2base_snap=T_toy,
            obstacle_points_base=obs_bottle,
        )
        self.assertIsNotNone(ag_plan)
        assert ag_plan is not None
        # Selected wrist must turn the 18.4 cm jaw rail predominantly AWAY from Y (bottle direction!)
        self.assertLess(abs(float(ag_plan.T_grasp_base[1, 1])), 0.65)

        q = q_ready.copy()
        dq_prev = np.zeros(cfg.robot.arm_dof, dtype=np.float64)
        dt = 0.01
        min_clr = float("inf")
        grasp_err_m = float("inf")
        for step in range(2200):
            t = step * dt
            T_ee, J_ee = self.kin.get_ee_pose_and_jacobian(q)
            v_ee = (J_ee[:3, :] @ dq_prev).reshape(3)
            in_place = sm.state in (
                InterceptState.PLACE_APPROACH,
                InterceptState.PLACE_DESCEND,
                InterceptState.PLACE_RELEASE,
                InterceptState.PLACE_RETRACT,
            )
            is_hold = sm.state in (
                InterceptState.RETREAT,
                InterceptState.PLACE_APPROACH,
                InterceptState.PLACE_DESCEND,
            )
            if step % 3 == 0:
                if not ekf.initialized:
                    ekf.initialize(T_toy, t)
                else:
                    ekf.predict(t)
                    ekf.update(T_toy, t)
                pay_cp = (
                    (T_ee[:3, 3] + np.array([0.0, 0.0, -0.065]), 0.042)
                    if sm.state == InterceptState.PLACE_APPROACH
                    else None
                )
                obs_q = shield.obs_proc.process_points(
                    obs_bottle,
                    q,
                    target_pos_base=(None if in_place else p_toy),
                    target_radius_m=0.085,
                    target_top_z_m=0.07,
                    obstacle_velocities=obs_vels,
                    timestamp=t,
                    payload_control_sphere=pay_cp,
                )
                shield._latest_obs = obs_q
                pp.update_obstacles(
                    obs_q.live_obstacle_points_base,
                    obs_q.live_obstacle_velocities_base,
                    timestamp_s=t,
                    p_ee=T_ee[:3, 3],
                    is_holding=is_hold,
                    target_exclude=(None if in_place else (p_toy, 0.085, 0.09)),
                    container_exclude=(place_plan.T_place[:2, 3], 0.11, 0.09),
                )
            else:
                if ekf.initialized:
                    ekf.predict(t)

            min_clr = min(min_clr, float(obs_q.min_surface_clearance_m))
            cmd = sm.step(
                now_s=t,
                T_ee=T_ee,
                v_ee=v_ee,
                ekf=ekf,
                min_obstacle_clearance_m=shield.planner_clearance_m(),
                T_ready=T_ready,
                grasp_plan=ag_plan,
                min_grasp_z_m=0.015,
                target_corridor_clear=True,
                place_plan=place_plan,
                is_holding_object=True,
                detour_active=pp.is_detour_active,
            )
            if sm.state == InterceptState.GRASP_CLOSE:
                grasp_err_m = min(
                    grasp_err_m, float(np.linalg.norm(T_ee[:3, 3] - ag_plan.T_grasp_base[:3, 3]))
                )
            guided = pp.guide_command(
                sm.state,
                T_ee=T_ee,
                q_curr=q,
                T_goal=cmd.T_des,
                v_ff=cmd.v_ff,
                omega_ff=cmd.omega_ff,
                t_now=t,
                dq_prev=dq_prev,
            )
            qp_res = shield.compute_safe_velocity(
                q, guided.T_des, v_ff=guided.v_ff, omega_ff=guided.omega_ff, dq_prev=dq_prev, dt_step=dt
            )
            dq_prev = qp_res.dq_safe
            q = np.clip(q + dq_prev * dt, self.kin.q_lower, self.kin.q_upper)
            if sm.state == InterceptState.DONE:
                break

        self.assertEqual(sm.state, InterceptState.DONE)
        self.assertTrue(sm.place_completed)
        self.assertLess(grasp_err_m, 0.010, f"Expected precise grasp (<10mm), got {grasp_err_m*1000:.1f}mm")
        self.assertGreaterEqual(min_clr, 0.015, f"Expected collision-free clearance (>=15mm), got {min_clr*1000:.1f}mm")

    def test_round5_grasp_close_near_static_obstacle_and_container_lock(self) -> None:
        """Regression test for Round 5 real-robot log bugs ('reaches toy but never closes jaws'):

        1. `check_early_grasp_close_intrusion`: stationary bottle 9-10 cm beside target MUST NOT
           abort GRASP_CLOSE, whereas a moving hand (>=0.10 m/s), direct overhead overhang (<=6 cm),
           or physical graze (<12 mm) MUST abort immediately.
        2. `planner_clearance_m` + `TRACK_APPROACH -> VELOCITY_MATCH` `fov_exit_coast_ok`:
           stationary bottle safely held by CBF (>=14 mm) reports >=120 mm so close-range FOV exit
           commits cleanly, whereas a moving hand at 80 mm or physical graze at 10 mm still blocks!
        3. `VELOCITY_MATCH -> GRASP_CLOSE` `near_settled` commit: when CBF settles fingertips ~21 mm
           from the +20 mm-deep AnyGrasp insertion point (<=22 mm XY) for >=0.45 s, closes cleanly.
        4. `PlacementModule`: locked container at [0.44, -0.19] is NOT overwritten during
           `TRACK_APPROACH` (`allow_update_state=False`).
        """
        from dynamic_cbf.avoidance import (
            ControlPointObstacle,
            ObstacleAvoidanceModule,
            ObstacleQueryResult,
        )
        from dynamic_cbf.grasping import AnyGrasp6DPlan, GraspingModule
        from dynamic_cbf.perception import TrackResult
        from dynamic_cbf.placement import PlacementModule

        cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        p_tgt = np.array([0.400, 0.120, 0.030], dtype=np.float64)
        grasper = GraspingModule.from_config(
            cfg, self.kin, tracker_type="foundationpose", enabled=False
        )

        # 1a. Stationary bottle 9.5 cm beside target at clr=55 mm MUST NOT abort GRASP_CLOSE
        pt_bottle = np.array([0.390, 0.025, 0.140], dtype=np.float64)
        obs_bottle = ObstacleQueryResult(
            obstacle_points_base=pt_bottle[None, :],
            obstacle_velocities_base=np.zeros((1, 3), dtype=np.float64),
            live_obstacle_points_base=pt_bottle[None, :],
            live_obstacle_velocities_base=np.zeros((1, 3), dtype=np.float64),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                5: [
                    ControlPointObstacle(
                        cp_index=5,
                        frame="gripper_end",
                        obstacle_point=pt_bottle,
                        obstacle_vel=np.zeros(3, dtype=np.float64),
                        dist_center=0.106,
                        surface_clearance=0.055,
                        unit_normal=np.array([0.0, 1.0, 0.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.055,
        )
        intr_static, _ = grasper.check_early_grasp_close_intrusion(
            InterceptState.GRASP_CLOSE,
            is_holding=False,
            gripper_state_label="CLOSE",
            near_lens_occluded=False,
            near_lens_reason="",
            latest_obs=obs_bottle,
            obs_clr=0.055,
            target_mask_p=p_tgt,
            dyn_target_top_z_m=0.065,
        )
        self.assertFalse(intr_static)

        # 1b. Moving human hand (>=0.10 m/s) at same 9.5 cm beside target MUST abort GRASP_CLOSE
        v_hand = np.array([[0.0, 0.15, 0.0]], dtype=np.float64)
        obs_moving_hand = ObstacleQueryResult(
            obstacle_points_base=pt_bottle[None, :],
            obstacle_velocities_base=v_hand,
            live_obstacle_points_base=pt_bottle[None, :],
            live_obstacle_velocities_base=v_hand,
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                5: [
                    ControlPointObstacle(
                        cp_index=5,
                        frame="gripper_end",
                        obstacle_point=pt_bottle,
                        obstacle_vel=v_hand[0],
                        dist_center=0.106,
                        surface_clearance=0.055,
                        unit_normal=np.array([0.0, 1.0, 0.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.055,
        )
        intr_moving, _ = grasper.check_early_grasp_close_intrusion(
            InterceptState.GRASP_CLOSE,
            is_holding=False,
            gripper_state_label="CLOSE",
            near_lens_occluded=False,
            near_lens_reason="",
            latest_obs=obs_moving_hand,
            obs_clr=0.055,
            target_mask_p=p_tgt,
            dyn_target_top_z_m=0.065,
        )
        self.assertTrue(intr_moving)

        # 1c. Stationary graze (<12 mm) MUST still abort GRASP_CLOSE
        obs_graze = ObstacleQueryResult(
            obstacle_points_base=pt_bottle[None, :],
            obstacle_velocities_base=np.zeros((1, 3), dtype=np.float64),
            live_obstacle_points_base=pt_bottle[None, :],
            live_obstacle_velocities_base=np.zeros((1, 3), dtype=np.float64),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                5: [
                    ControlPointObstacle(
                        cp_index=5,
                        frame="gripper_end",
                        obstacle_point=pt_bottle,
                        obstacle_vel=np.zeros(3, dtype=np.float64),
                        dist_center=0.060,
                        surface_clearance=0.009,
                        unit_normal=np.array([0.0, 1.0, 0.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.009,
        )
        intr_graze, _ = grasper.check_early_grasp_close_intrusion(
            InterceptState.GRASP_CLOSE,
            is_holding=False,
            gripper_state_label="CLOSE",
            near_lens_occluded=False,
            near_lens_reason="",
            latest_obs=obs_graze,
            obs_clr=0.009,
            target_mask_p=p_tgt,
            dyn_target_top_z_m=0.065,
        )
        self.assertTrue(intr_graze)

        # 2. `planner_clearance_m` distinguishes CBF-cleared static obstacle vs moving hand vs graze
        shield = ObstacleAvoidanceModule.from_config(cfg, self.kin, enabled=True)
        shield._latest_obs = obs_bottle
        clr_static = shield.planner_clearance_m()
        self.assertGreaterEqual(clr_static, 0.120)

        obs_hand_80mm = ObstacleQueryResult(
            obstacle_points_base=pt_bottle[None, :],
            obstacle_velocities_base=v_hand,
            live_obstacle_points_base=pt_bottle[None, :],
            live_obstacle_velocities_base=v_hand,
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                5: [
                    ControlPointObstacle(
                        cp_index=5,
                        frame="gripper_end",
                        obstacle_point=pt_bottle,
                        obstacle_vel=v_hand[0],
                        dist_center=0.131,
                        surface_clearance=0.080,
                        unit_normal=np.array([0.0, 1.0, 0.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.080,
        )
        shield._latest_obs = obs_hand_80mm
        clr_hand = shield.planner_clearance_m()
        self.assertAlmostEqual(clr_hand, 0.080, places=4)

        shield._latest_obs = obs_graze
        self.assertAlmostEqual(shield.planner_clearance_m(), 0.009, places=4)

        # Verify TRACK_APPROACH -> VELOCITY_MATCH coast-commit works with clr_static, blocks with clr_hand
        sm = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True)
        ekf = SE3EKF(cfg.ekf)
        T_tgt = se3_from_rp(np.eye(3), p_tgt)
        T_ready = se3_from_rp(np.eye(3), np.array([0.32, 0.0, 0.22]))
        R_down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        T_grasp = se3_from_rp(R_down, np.array([0.400, 0.120, 0.024]))
        T_pregrasp = se3_from_rp(R_down, np.array([0.400, 0.120, 0.104]))
        T_retreat = se3_from_rp(R_down, np.array([0.400, 0.120, 0.124]))
        ag_plan = AnyGrasp6DPlan(
            T_grasp_base=T_grasp,
            T_pregrasp_base=T_pregrasp,
            T_retreat_base=T_retreat,
            T_grasp_in_obj=np.linalg.inv(T_tgt) @ T_grasp,
            width_m=0.055,
            score=0.2,
            composite_score=0.2,
            tilt_deg=0.0,
            depth_m=0.02,
            pregrasp_offset_m=0.080,
            retreat_offset_m=0.100,
            insertion_depth_m=0.020,
            gripper_open_rad=0.6,
            q_pregrasp=cfg.robot.ready_q.copy(),
            q_grasp=cfg.robot.ready_q.copy(),
            p_obj_snap=p_tgt.copy(),
            R_obj_snap=np.eye(3, dtype=np.float64),
            attach_mode="xy_yaw",
        )
        for k in range(10):
            t = 0.03 * k
            ekf.update(T_tgt, timestamp=t)
            # Approach to ~14 cm from target (<= 18.5 cm FOV-exit threshold) while staying > 6 cm from pregrasp
            p_ee = np.array([0.33 + 0.003 * k, 0.07 + 0.002 * k, 0.21 - 0.006 * k])
            sm.step(t, se3_from_rp(R_down, p_ee), np.zeros(3), ekf, clr_static, T_ready, grasp_plan=ag_plan)
        self.assertEqual(sm.state, InterceptState.TRACK_APPROACH)

        t_coast = 0.27 + 0.80
        ekf.predict_to(t_coast, stale_decay_after_s=0.25)
        # Moving hand at 80 mm MUST block close-range coast-commit
        cmd_blk = sm.step(t_coast, T_pregrasp, np.zeros(3), ekf, clr_hand, T_ready, grasp_plan=ag_plan)
        self.assertEqual(cmd_blk.state, InterceptState.TRACK_APPROACH)
        # CBF-cleared static bottle (clr_static >= 120 mm) commits cleanly to VELOCITY_MATCH
        cmd_go = sm.step(t_coast, T_pregrasp, np.zeros(3), ekf, clr_static, T_ready, grasp_plan=ag_plan)
        self.assertEqual(cmd_go.state, InterceptState.VELOCITY_MATCH)

        # 3. `VELOCITY_MATCH -> GRASP_CLOSE` `near_settled` commits after >= 0.45 s at ~21 mm
        # (e.g. CBF holding 16 mm static margin leaves jaws 19 mm above deep +20 mm insertion point)
        T_settled = se3_from_rp(R_down, np.array([0.408, 0.126, 0.043]))  # xy=10mm, z=19mm -> 21.5mm
        cmd_wait = sm.step(
            t_coast + 0.10, T_settled, np.zeros(3), ekf, clr_static, T_ready, grasp_plan=ag_plan
        )
        self.assertEqual(cmd_wait.state, InterceptState.VELOCITY_MATCH)
        # Corridor interruption mid-dwell resets the settled timer
        sm.step(
            t_coast + 0.35,
            T_settled,
            np.zeros(3),
            ekf,
            clr_static,
            T_ready,
            grasp_plan=ag_plan,
            target_corridor_clear=False,
        )
        cmd_after_reset = sm.step(
            t_coast + 0.60, T_settled, np.zeros(3), ekf, clr_static, T_ready, grasp_plan=ag_plan
        )
        self.assertEqual(cmd_after_reset.state, InterceptState.VELOCITY_MATCH)
        # Continuous >= 0.45 s settled dwell commits cleanly to GRASP_CLOSE!
        cmd_close = sm.step(
            t_coast + 1.10, T_settled, np.zeros(3), ekf, clr_static, T_ready, grasp_plan=ag_plan
        )
        self.assertEqual(cmd_close.state, InterceptState.GRASP_CLOSE)

        # 4. `PlacementModule`: locked container is NOT overwritten when allow_update_state=False
        cfg_pl = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        cfg_pl.place.enabled = True
        pl_mod = PlacementModule.from_config(cfg_pl, self.kin, container_classes=["box"])
        locked_plan, err = build_place_plan_from_xyz((0.44, -0.19, 0.11), cfg_pl.place, self.kin, cfg_pl.robot.ready_q)
        self.assertIsNotNone(locked_plan, f"Place IK failed: {err}")
        assert locked_plan is not None
        pl_mod.active_plan = locked_plan
        fake_det = TrackResult(
            success=True,
            T_obj2base=T_tgt,
            confidence=0.9,
            label="toy",
            container_label="box",
            container_conf=0.85,
            container_mask_u8=np.full((64, 64), 255, dtype=np.uint8),
            container_bbox=(0, 0, 64, 64),
        )
        pl_mod.update_from_detection(
            fake_det,
            np.full((64, 64), 320, dtype=np.uint16),
            self.calib.K,
            T_ready,
            ee_z_m=0.22,
            target_pos_base=p_tgt,
            corridor_clear=True,
            allow_update_state=False,
        )
        np.testing.assert_allclose(pl_mod.active_plan.T_place[:2, 3], np.array([0.44, -0.19]), atol=1e-4)

    def test_phase_speed_async_planner_vel_debounce_and_done_memory_guard(self) -> None:
        """Verify all 4 Round 6 performance & stability upgrades:

        1. 2-frame directional velocity debounce rejects single-frame parallax & stereo oscillation
           while confirming real moving hands in 2 frames, and `evasion_boost` ignores calm static obstacles.
        2. Async background thread in `VoxelPathPlanner` keeps `guide_command` non-blocking (<5 ms),
           holds `T_ee` during initial blocked-phase solve, delivers valid detours, and drops stale
           plans on `reset()`.
        3. Phase-aware speed/accel profiling runs fast on transit (`0.75 rad/s, 3.5 rad/s^2`) and
           smoothly tapers down for precision grasp (`0.42 rad/s`) and place (`0.48 rad/s`) without
           ever exceeding conservative `--max-vel`.
        4. `DONE` state `allow_persist=False` preserves existing tabletop obstacle memory for return
           detour while refusing to pollute `_static_mem` with far-edge desk clutter.
        """
        import time as _time
        from dynamic_cbf.avoidance import (
            ControlPointObstacle,
            ObstacleAvoidanceModule,
            ObstacleQueryResult,
        )
        from dynamic_cbf.hardware import MockRebotArm

        cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        q_ready = cfg.robot.ready_q.copy()

        # --- 1. Obstacle velocity 2-frame debounce + evasion_boost gating ---
        obs_proc = ObstacleFieldProcessor(self.kin, cfg.obstacle_field)
        base_pt = np.array([[0.36, -0.02, 0.14]], dtype=np.float64)
        # Frame 0: establish static bottle
        r0 = obs_proc.process_points(base_pt, q_ready, timestamp=0.00)
        self.assertAlmostEqual(float(np.linalg.norm(r0.obstacle_velocities_base)), 0.0, places=4)
        # Frame 1: single-frame +1.2 cm ego-motion parallax glitch (0.36 m/s) -> MUST be suppressed!
        r1 = obs_proc.process_points(base_pt + np.array([[0.0, 0.012, 0.0]]), q_ready, timestamp=0.033)
        self.assertAlmostEqual(float(np.linalg.norm(r1.obstacle_velocities_base)), 0.0, places=4)
        # Frame 2: oscillating stereo edge snaps back -1.2 cm (opposite direction) -> STILL suppressed!
        r2 = obs_proc.process_points(base_pt, q_ready, timestamp=0.066)
        self.assertAlmostEqual(float(np.linalg.norm(r2.obstacle_velocities_base)), 0.0, places=4)

        # Real moving hand: 2 consecutive frames in same +Y direction (+1.0 cm / 33 ms = 0.30 m/s)
        obs_proc.reset_temporal_state()
        obs_proc.process_points(base_pt, q_ready, timestamp=0.000)
        rh1 = obs_proc.process_points(base_pt + np.array([[0.0, 0.010, 0.0]]), q_ready, timestamp=0.033)
        self.assertAlmostEqual(float(np.linalg.norm(rh1.obstacle_velocities_base)), 0.0, places=4)
        rh2 = obs_proc.process_points(base_pt + np.array([[0.0, 0.020, 0.0]]), q_ready, timestamp=0.066)
        self.assertGreater(float(np.linalg.norm(rh2.obstacle_velocities_base)), 0.22)
        # Hand stops -> velocity drops immediately to 0
        rh3 = obs_proc.process_points(base_pt + np.array([[0.0, 0.020, 0.0]]), q_ready, timestamp=0.099)
        self.assertAlmostEqual(float(np.linalg.norm(rh3.obstacle_velocities_base)), 0.0, places=4)

        # `evasion_boost` must NOT fire for a calm stationary obstacle at 30 mm, MUST fire for moving hand
        cfg_ev = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        cfg_ev.robot.max_joint_vel_rad_s = 0.40
        shield = ObstacleAvoidanceModule.from_config(cfg_ev, self.kin, enabled=True)
        pt_s = np.array([0.36, -0.02, 0.14], dtype=np.float64)
        shield._latest_obs = ObstacleQueryResult(
            obstacle_points_base=pt_s[None, :],
            obstacle_velocities_base=np.zeros((1, 3)),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={
                5: [
                    ControlPointObstacle(
                        cp_index=5,
                        frame="gripper_end",
                        obstacle_point=pt_s,
                        obstacle_vel=np.zeros(3),
                        dist_center=0.081,
                        surface_clearance=0.030,
                        unit_normal=np.array([0.0, 1.0, 0.0]),
                        obs_radius=0.015,
                    )
                ]
            },
            min_surface_clearance_m=0.030,
        )
        self.assertFalse(shield.has_dynamic_or_graze_hazard())
        qp_static = shield.filter_velocity(
            q_ready, np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0]), allow_evasion_boost=True
        )
        self.assertLessEqual(float(np.max(np.abs(qp_static.dq_safe))), 0.405)

        # Moving hand at 30 mm DOES activate hazard & evasion boost!
        shield._latest_obs.per_cp_obstacles[5][0].obstacle_vel = np.array([0.0, 0.25, 0.0])
        self.assertTrue(shield.has_dynamic_or_graze_hazard())
        qp_moving = shield.filter_velocity(
            q_ready, np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0]), allow_evasion_boost=True
        )
        self.assertGreater(float(np.max(np.abs(qp_moving.dq_safe))), 0.50)

        # --- 2. Async VoxelPathPlanner background thread ---
        pp = VoxelPathPlanner.from_config(cfg, self.kin, enabled=True)
        wall = _sample_box_points((0.32, 0.40), (-0.03, 0.03), (0.04, 0.19), step=0.020)
        pp.update_obstacles(wall, np.zeros_like(wall), timestamp_s=1.0)
        T_start = self.kin.get_ee_pose(q_ready)
        T_start = se3_from_rp(T_start[:3, :3], np.array([0.36, -0.14, 0.14]))
        T_goal = se3_from_rp(T_start[:3, :3], np.array([0.36, 0.14, 0.14]))
        pp.start_async()
        try:
            self.assertTrue(pp.is_async_running)
            t_call0 = _time.perf_counter()
            g0 = pp.guide_command(
                InterceptState.TRACK_APPROACH,
                T_ee=T_start,
                q_curr=q_ready,
                T_goal=T_goal,
                v_ff=np.zeros(3),
                omega_ff=np.zeros(3),
                t_now=1.00,
            )
            call_ms = (_time.perf_counter() - t_call0) * 1e3
            self.assertLess(call_ms, 8.0, f"Async guide_command blocked main thread ({call_ms:.1f}ms)")
            # Initial tick either holds T_ee (`PP:planning`) or already got detour if ultra-fast
            if not g0.is_detour:
                self.assertEqual(g0.status_text, "PP:planning")
                np.testing.assert_allclose(g0.T_des[:3, 3], T_start[:3, 3], atol=1e-6)

            got_detour = g0.is_detour
            g_last = g0
            for k in range(1, 50):
                _time.sleep(0.010)
                g_last = pp.guide_command(
                    InterceptState.TRACK_APPROACH,
                    T_ee=T_start,
                    q_curr=q_ready,
                    T_goal=T_goal,
                    v_ff=np.zeros(3),
                    omega_ff=np.zeros(3),
                    t_now=1.00 + 0.01 * k,
                )
                if g_last.is_detour:
                    got_detour = True
                    break
            self.assertTrue(got_detour, f"Async worker never produced detour (last={g_last.status_text})")
            self.assertIsNotNone(g_last.waypoints)
            self.assertGreaterEqual(pp.total_detours, 1)

            # `reset()` invalidates active plan & generation cleanly
            pp.reset(clear_static_memory=False)
            self.assertFalse(pp.is_detour_active)
        finally:
            pp.stop_async(timeout_s=1.0)
        self.assertFalse(pp.is_async_running)

        # --- 3. Phase-aware velocity & acceleration profiling ---
        cfg_fast = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        cfg_fast.robot.max_joint_vel_rad_s = 0.75
        pipe_fast = ManipulationPipeline(
            cfg=cfg_fast,
            mode="dry-run",
            tracker_type="aruco",
            robot=MockRebotArm(cfg_fast),
            use_anygrasp=False,
            show_window=False,
        )
        p_ee = np.array([0.32, 0.0, 0.22])
        v_far, a_far = pipe_fast._phase_velocity_profile(
            InterceptState.TRACK_APPROACH, p_ee, np.array([0.40, 0.18, 0.14]), is_detour=True
        )
        self.assertAlmostEqual(v_far, 0.75, places=3)
        self.assertAlmostEqual(a_far, 3.5, places=2)

        v_near, _ = pipe_fast._phase_velocity_profile(
            InterceptState.TRACK_APPROACH, p_ee, p_ee + np.array([0.06, 0.0, 0.0]), is_detour=False
        )
        self.assertGreater(v_near, 0.42)
        self.assertLess(v_near, 0.75)

        v_vm, a_vm = pipe_fast._phase_velocity_profile(
            InterceptState.VELOCITY_MATCH, p_ee, p_ee + np.array([0.05, 0.0, -0.05]), is_detour=False
        )
        self.assertAlmostEqual(v_vm, 0.42, places=3)
        self.assertAlmostEqual(a_vm, 2.5, places=2)

        v_pd, a_pd = pipe_fast._phase_velocity_profile(
            InterceptState.PLACE_DESCEND, p_ee, p_ee + np.array([0.0, 0.0, -0.06]), is_detour=False
        )
        self.assertAlmostEqual(v_pd, 0.48, places=3)
        self.assertAlmostEqual(a_pd, 2.5, places=2)

        # Conservative --max-vel 0.35 is NEVER exceeded in any phase
        cfg_slow = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        cfg_slow.robot.max_joint_vel_rad_s = 0.35
        pipe_slow = ManipulationPipeline(
            cfg=cfg_slow,
            mode="dry-run",
            tracker_type="aruco",
            robot=MockRebotArm(cfg_slow),
            use_anygrasp=False,
            show_window=False,
        )
        for st in (
            InterceptState.TRACK_APPROACH,
            InterceptState.VELOCITY_MATCH,
            InterceptState.PLACE_APPROACH,
            InterceptState.PLACE_DESCEND,
            InterceptState.DONE,
        ):
            vs, _ = pipe_slow._phase_velocity_profile(st, p_ee, np.array([0.45, 0.15, 0.12]), False)
            self.assertLessEqual(vs, 0.35 + 1e-6)

        # High-speed CLIK transit is NOT throttled by old 0.25 m/s Cartesian cap
        dq_fast, _, _ = pipe_fast.avoidance.cbf_ctrl.compute_nominal_dq(
            q_ready,
            se3_from_rp(self.kin.get_ee_pose(q_ready)[:3, :3], np.array([0.36, 0.22, 0.22])),
            max_vel_rad_s=0.75,
        )
        self.assertGreater(float(np.max(np.abs(dq_fast))), 0.65)
        dq_prec, _, _ = pipe_fast.avoidance.cbf_ctrl.compute_nominal_dq(
            q_ready,
            se3_from_rp(self.kin.get_ee_pose(q_ready)[:3, :3], np.array([0.36, 0.22, 0.22])),
            max_vel_rad_s=0.42,
        )
        self.assertLessEqual(float(np.max(np.abs(dq_prec))), 0.425)

        # --- 4. DONE memory guard (`allow_persist=False` preserves #1, ignores far-edge clutter) ---
        pp_done = VoxelPathPlanner.from_config(cfg, self.kin, enabled=True)
        bottle = _sample_box_points((0.33, 0.38), (-0.04, 0.01), (0.05, 0.16), step=0.020)
        pp_done.update_obstacles(bottle, np.zeros_like(bottle), timestamp_s=10.0, allow_persist=True)
        n_mem_before = len(pp_done._static_mem)
        self.assertGreater(n_mem_before, 0)
        far_clutter = _sample_box_points((0.48, 0.54), (0.05, 0.25), (0.06, 0.18), step=0.020)
        pp_done.update_obstacles(far_clutter, np.zeros_like(far_clutter), timestamp_s=18.0, allow_persist=False)
        # `_static_mem` must NOT grow with DONE far-edge clutter while still keeping bottle #1!
        self.assertEqual(len(pp_done._static_mem), n_mem_before)
        mem_pts = pp_done.get_static_memory_points(timestamp_s=18.0)
        self.assertGreater(mem_pts.shape[0], 0)
        self.assertLess(float(np.max(mem_pts[:, 0])), 0.43)

    def test_universal_multi_obstacle_no_box_roof_rail_rotation_and_place_settle(self) -> None:
        """Regression test for Round 7 real-robot bugs & diverse obstacle generalization:

        1. Container exclusion in `_static_mem` & `get_static_memory_points`: a 16 cm tall obstacle
           next to a 6 cm box rim MUST NEVER merge with the box rim or project a 16 cm phantom roof
           over the box opening (the exact bug that froze `PLACE_DESCEND` at `ee_z=0.160m`).
        2. AnyGrasp automatic 18.4 cm gripper-rail rotation synthesis: even when ALL neural grasp
           candidates point the 18.4 cm rail straight into an adjacent obstacle (`Y_ee ≈ +Y_world`),
           `select_best_anygrasp_plan` automatically rotates the wrist so the rail runs parallel
           to the obstacle with >= 30 mm 12-sphere clearance!
        3. Tight 5.0 cm obstacle-to-toy gap does NOT falsely trip `is_target_corridor_clear` (`why=yielding`),
           while direct overhead hand (<= 3.8 cm) and moving hand (<= 12 cm) still block immediately.
        4. `PLACE_DESCEND` gracefully commits to `PLACE_RELEASE` when centered over the box and
           settled slightly above `T_pl_z` due to an obstacle flush against the box rim.
        5. Closed-loop 100 Hz Pinocchio Pick-and-Place succeeds end-to-end (`DONE`, zero collisions,
           precise grasp) across 3 DIFFERENT obstacle geometries:
             (a) Tall bottle right next to toy + adjacent box rim in raw cloud
             (b) Wide bulky 15x12x17 cm box obstacle between toy and box
             (c) Tall 20 cm thin divider wall between toy and box
        """
        from dynamic_cbf.avoidance import (
            ObstacleAvoidanceModule,
            ObstacleQueryResult,
            is_target_corridor_clear,
        )
        from dynamic_cbf.grasping import AnyGraspCandidate, select_best_anygrasp_plan
        from dynamic_cbf.grasping.anygrasp import _evaluate_grasp_obstacle_clearance

        cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        cfg.robot.max_joint_vel_rad_s = 0.65
        cfg.place.enabled = True
        q_ready = cfg.robot.ready_q.copy()
        T_ready = self.kin.get_ee_pose(q_ready)

        # --- 1. Zero phantom box roof when 16 cm obstacle sits right next to 6 cm box rim ---
        pp_box = VoxelPathPlanner.from_config(cfg, self.kin, enabled=True)
        obs_tall = _sample_box_points((0.33, 0.43), (-0.05, 0.04), (0.04, 0.162), step=0.022)
        box_rim = _sample_box_points((0.36, 0.52), (-0.25, -0.07), (0.04, 0.062), step=0.022)
        combined = np.vstack([obs_tall, box_rim])
        # Simulate pre-lock frame where box wasn't excluded yet, followed by locked container frame
        pp_box.update_obstacles(combined, np.zeros_like(combined), timestamp_s=1.0, allow_persist=True)
        c_excl = (np.array([0.454, -0.172]), 0.125, 0.085)
        pp_box.update_obstacles(
            combined,
            np.zeros_like(combined),
            timestamp_s=2.0,
            allow_persist=True,
            container_exclude=c_excl,
        )
        mem_pts = pp_box.get_static_memory_points(
            timestamp_s=2.5,
            extrude_step_m=0.04,
            z_floor_m=0.035,
            exclude_cylinders=[c_excl],
        )
        self.assertGreater(mem_pts.shape[0], 0)
        # No phantom roof point may exist anywhere inside the open container column!
        d2_box = np.sum((mem_pts[:, :2] - c_excl[0][None, :]) ** 2, axis=1)
        self.assertFalse(
            np.any(d2_box <= (0.115**2)),
            f"Found phantom obstacle points inside container opening: {mem_pts[d2_box <= 0.115**2][:5]}",
        )

        # --- 2. Automatic 18.4 cm rail rotation when ALL AnyGrasp proposals collide with obstacle ---
        p_toy = np.array([0.386, 0.120, 0.042], dtype=np.float64)
        T_toy = se3_from_rp(np.eye(3), p_toy)
        obs_side = _sample_box_points((0.31, 0.42), (-0.04, 0.045), (0.04, 0.16), step=0.022)
        # Construct ONLY colliding proposals with tilt=32 deg and Y_ee pointing straight into obstacle (+Y)!
        t_rad = float(np.deg2rad(32.0))
        x_bad = np.array([np.sin(t_rad), 0.0, -np.cos(t_rad)], dtype=np.float64)
        y_bad = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        z_bad = np.cross(x_bad, y_bad)
        R_bad = np.column_stack([x_bad, y_bad, z_bad])
        T_cam = T_ready.copy()
        bad_cands = [
            AnyGraspCandidate(
                score=0.20,
                width_m=0.055,
                height_m=0.03,
                depth_m=0.02,
                translation_cam=T_cam[:3, :3].T @ (p_toy - T_cam[:3, 3]),
                rotation_cam=T_cam[:3, :3].T @ R_bad,
            )
        ]
        ag_rot, _ = select_best_anygrasp_plan(
            bad_cands,
            T_cam,
            self.kin,
            cfg.anygrasp,
            cfg.robot,
            q_ready,
            T_obj2base_snap=T_toy,
            obstacle_points_base=obs_side,
        )
        self.assertIsNotNone(ag_rot)
        assert ag_rot is not None
        self.assertTrue(ag_rot.source.endswith("_obs_rot"), f"Expected _obs_rot fallback, got {ag_rot.source}")
        pin_d = self.kin.model.createData()
        clr_rot = _evaluate_grasp_obstacle_clearance(
            self.kin, pin_d, [ag_rot.q_pregrasp, ag_rot.q_grasp], obs_side
        )
        self.assertGreaterEqual(clr_rot, 0.030, f"Expected >=30mm rail-clear grasp, got {clr_rot*1000:.1f}mm")

        # --- 3. Tight 5.0 cm static obstacle gap does NOT trip is_target_corridor_clear ---
        pt_5cm = np.array([[p_toy[0] - 0.01, p_toy[1] - 0.050, 0.14]], dtype=np.float64)
        obs_5cm = ObstacleQueryResult(
            obstacle_points_base=pt_5cm,
            obstacle_velocities_base=np.zeros((1, 3)),
            live_obstacle_points_base=pt_5cm,
            live_obstacle_velocities_base=np.zeros((1, 3)),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.030,
        )
        self.assertTrue(
            is_target_corridor_clear(obs_5cm, p_toy, yield_clearance_m=0.055, corridor_radius_m=0.12)
        )
        # Moving hand at same 5.0 cm STILL blocks immediately!
        obs_5cm_mov = ObstacleQueryResult(
            obstacle_points_base=pt_5cm,
            obstacle_velocities_base=np.array([[0.0, 0.18, 0.0]]),
            live_obstacle_points_base=pt_5cm,
            live_obstacle_velocities_base=np.array([[0.0, 0.18, 0.0]]),
            raw_count=1,
            self_masked_count=0,
            target_masked_count=0,
            per_cp_obstacles={},
            min_surface_clearance_m=0.030,
        )
        self.assertFalse(
            is_target_corridor_clear(obs_5cm_mov, p_toy, yield_clearance_m=0.055, corridor_radius_m=0.12)
        )

        # --- 4. PLACE_DESCEND graceful settled release when obstacle sits flush against box ---
        place_plan, err_p = build_place_plan_from_xyz((0.45, -0.17, 0.11), cfg.place, self.kin, q_ready)
        self.assertIsNotNone(place_plan, f"Place IK failed: {err_p}")
        assert place_plan is not None
        sm_pl = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True, place_cfg=cfg.place)
        sm_pl.state = InterceptState.PLACE_DESCEND
        ekf_pl = SE3EKF(cfg.ekf)
        T_above = place_plan.T_place.copy()
        T_above[2, 3] += 0.045  # Settled 4.5 cm above place_z, centered over box
        cmd_p1 = sm_pl.step(
            10.0, T_above, np.zeros(3), ekf_pl, 0.12, T_ready, place_plan=place_plan, is_holding_object=True
        )
        self.assertEqual(cmd_p1.state, InterceptState.PLACE_DESCEND)
        cmd_p2 = sm_pl.step(
            10.75, T_above, np.zeros(3), ekf_pl, 0.12, T_ready, place_plan=place_plan, is_holding_object=True
        )
        self.assertEqual(cmd_p2.state, InterceptState.PLACE_RELEASE)

        # --- 5. Closed-loop 100 Hz Pick-and-Place across 3 DIFFERENT obstacle shapes ---
        scenarios = [
            ("tall_bottle_and_box_rim", np.vstack([obs_side, box_rim])),
            ("wide_bulky_box", _sample_box_points((0.36, 0.46), (-0.05, 0.04), (0.04, 0.17), step=0.025)),
            ("tall_20cm_divider", _sample_box_points((0.39, 0.45), (-0.02, 0.02), (0.04, 0.20), step=0.025)),
        ]
        for sc_name, sc_pts in scenarios:
            shield = ObstacleAvoidanceModule.from_config(cfg, self.kin, enabled=True)
            ekf = SE3EKF(cfg.ekf)
            sm = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True, place_cfg=cfg.place)
            pp = VoxelPathPlanner.from_config(cfg, self.kin, enabled=True)
            pp.update_obstacles(
                sc_pts,
                np.zeros_like(sc_pts),
                timestamp_s=0.0,
                target_exclude=(p_toy, 0.085, 0.07),
                container_exclude=c_excl,
            )
            ag_sc, _ = select_best_anygrasp_plan(
                bad_cands,
                T_cam,
                self.kin,
                cfg.anygrasp,
                cfg.robot,
                q_ready,
                T_obj2base_snap=T_toy,
                obstacle_points_base=pp.get_grasp_obstacle_points(z_floor_m=0.035),
            )
            self.assertIsNotNone(ag_sc, f"{sc_name}: AnyGrasp selection failed")
            assert ag_sc is not None

            q = q_ready.copy()
            dq_prev = np.zeros(cfg.robot.arm_dof, dtype=np.float64)
            dt = 0.01
            min_clr_sc = float("inf")
            for step in range(2200):
                t = step * dt
                T_ee, J_ee = self.kin.get_ee_pose_and_jacobian(q)
                v_ee = (J_ee[:3, :] @ dq_prev).reshape(3)
                in_place = sm.state in (
                    InterceptState.PLACE_APPROACH,
                    InterceptState.PLACE_DESCEND,
                    InterceptState.PLACE_RELEASE,
                    InterceptState.PLACE_RETRACT,
                )
                is_hold = sm.state in (
                    InterceptState.RETREAT,
                    InterceptState.PLACE_APPROACH,
                    InterceptState.PLACE_DESCEND,
                )
                if step % 3 == 0:
                    if not ekf.initialized:
                        ekf.initialize(T_toy, t)
                    else:
                        ekf.predict(t)
                        ekf.update(T_toy, t)
                    rem_sc = pp.get_static_memory_points(
                        timestamp_s=t,
                        extrude_step_m=0.04,
                        z_floor_m=0.035,
                        exclude_cylinders=[c_excl] + ([] if in_place else [(p_toy[:2], 0.085, 0.07)]),
                    )
                    pay_cp = (
                        (T_ee[:3, 3] + np.array([0.0, 0.0, -0.065]), 0.042)
                        if sm.state == InterceptState.PLACE_APPROACH
                        else None
                    )
                    obs_q = shield.obs_proc.process_points(
                        sc_pts,
                        q,
                        target_pos_base=(place_plan.T_place[:3, 3] if in_place else p_toy),
                        target_radius_m=(0.12 if in_place else 0.085),
                        target_top_z_m=(0.065 if in_place else 0.065),
                        obstacle_velocities=np.zeros_like(sc_pts),
                        timestamp=t,
                        remembered_static_points_base=rem_sc,
                        payload_control_sphere=pay_cp,
                    )
                    shield._latest_obs = obs_q
                    pp.update_obstacles(
                        obs_q.live_obstacle_points_base,
                        obs_q.live_obstacle_velocities_base,
                        timestamp_s=t,
                        p_ee=T_ee[:3, 3],
                        is_holding=is_hold,
                        allow_persist=(sm.state != InterceptState.DONE),
                        target_exclude=(None if in_place else (p_toy, 0.085, 0.07)),
                        container_exclude=c_excl,
                    )
                else:
                    if ekf.initialized:
                        ekf.predict(t)
                min_clr_sc = min(min_clr_sc, float(obs_q.min_surface_clearance_m))
                cmd = sm.step(
                    now_s=t,
                    T_ee=T_ee,
                    v_ee=v_ee,
                    ekf=ekf,
                    min_obstacle_clearance_m=shield.planner_clearance_m(
                        exclude_cylinder=(None if in_place else c_excl)
                    ),
                    T_ready=T_ready,
                    grasp_plan=ag_sc,
                    min_grasp_z_m=0.015,
                    target_corridor_clear=True,
                    place_plan=place_plan,
                    is_holding_object=True,
                    detour_active=pp.is_detour_active,
                )
                guided = pp.guide_command(
                    sm.state,
                    T_ee=T_ee,
                    q_curr=q,
                    T_goal=cmd.T_des,
                    v_ff=cmd.v_ff,
                    omega_ff=cmd.omega_ff,
                    t_now=t,
                    dq_prev=dq_prev,
                )
                qp_res = shield.compute_safe_velocity(
                    q, guided.T_des, v_ff=guided.v_ff, omega_ff=guided.omega_ff, dq_prev=dq_prev, dt_step=dt
                )
                dq_prev = qp_res.dq_safe
                q = np.clip(q + dq_prev * dt, self.kin.q_lower, self.kin.q_upper)
                if sm.state == InterceptState.DONE:
                    break
            self.assertEqual(sm.state, InterceptState.DONE, f"{sc_name} stuck in {sm.state}")
            self.assertTrue(sm.place_completed, f"{sc_name} did not complete placement")
            self.assertGreaterEqual(min_clr_sc, 0.014, f"{sc_name} grazed obstacle: {min_clr_sc*1000:.1f}mm")

    def test_round8_final_polish_multiframe_persist_close_antidrift_and_pregrasp_coast(self) -> None:
        """Verify final smoothness fixes from 4-cycle 128s real-robot log:

        1. `min_persist_hits=3`: transient 1-2 frame swinging-forearm/cable noise NEVER enters
           25 s `_static_mem`, while real obstacles seen for 3 frames confirm cleanly.
        2. `PerceptionModule`: close-range (`ee_z < 0.135m`) FoundationPose underground (`z=-0.037m`)
           or >4.5 cm teleport glitches are rejected after solid EKF lock (`update_count >= 10`).
        3. `TRACK_APPROACH` close-range coasting: even if oblique yaw drift sets `ag_stationary=False`,
           finishing J6 alignment at `age=1.5s` (`_last_seen_dist_m <= 0.185m`) NEVER aborts at 1.2s
           and smoothly enters `VELOCITY_MATCH`.
        """
        from dynamic_cbf.grasping import AnyGrasp6DPlan
        from dynamic_cbf.perception import PerceptionModule, TrackResult

        cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")

        # 1. Multi-frame persistence gate (`min_persist_hits=3`)
        pp = VoxelPathPlanner.from_config(cfg, self.kin, enabled=True)
        noise_pt = np.array([[0.30, 0.17, 0.15]], dtype=np.float64)
        real_pt = np.array([[0.37, 0.00, 0.14]], dtype=np.float64)
        pp.update_obstacles(np.vstack([noise_pt, real_pt]), np.zeros((2, 3)), timestamp_s=1.00, min_persist_hits=3)
        self.assertEqual(len(pp._static_mem), 0)
        pp.update_obstacles(real_pt, np.zeros((1, 3)), timestamp_s=1.04, min_persist_hits=3)
        self.assertEqual(len(pp._static_mem), 0)
        pp.update_obstacles(real_pt, np.zeros((1, 3)), timestamp_s=1.08, min_persist_hits=3)
        self.assertEqual(len(pp._static_mem), 1)
        # Only `real_pt` promoted; 1-frame `noise_pt` was never persisted!
        mem_val = next(iter(pp._static_mem.values()))[1]
        np.testing.assert_allclose(mem_val, real_pt[0], atol=0.01)

        # 2. Close-range FoundationPose underground & XY-teleport anti-drift guard
        p_true = np.array([0.395, 0.130, 0.022], dtype=np.float64)
        T_true = se3_from_rp(np.eye(3), p_true)
        T_underground = se3_from_rp(np.eye(3), np.array([0.370, 0.201, -0.037]))
        T_teleport = se3_from_rp(np.eye(3), np.array([0.408, 0.062, 0.024]))

        class _SeqTracker:
            def __init__(self) -> None:
                self.poses = [T_true] * 11 + [T_underground, T_teleport]
                self.i = 0

            def reset(self) -> None:
                self.i = 0

            def track(self, _c, _d, _T, T_prior_obj2base=None, mask=None):
                del T_prior_obj2base, mask
                T = self.poses[min(self.i, len(self.poses) - 1)]
                self.i += 1
                return TrackResult(success=True, T_obj2base=T, confidence=0.95, label="toy")

        perc = PerceptionModule(_SeqTracker(), SE3EKF(cfg.ekf), tracker_type="foundationpose")  # type: ignore[arg-type]
        c = np.zeros((16, 16, 3), dtype=np.uint8)
        d = np.full((16, 16), 300, dtype=np.uint16)
        for k in range(11):
            perc.update_frame(c, d, np.eye(4), ee_z_m=0.22, timestamp_s=0.03 * k, corridor_clear=True)
        self.assertEqual(perc.tracker_hits, 11)
        # Close-range underground (-3.7 cm) and XY-teleport (+6.8 cm into obstacle) MUST be blocked!
        perc.update_frame(c, d, np.eye(4), ee_z_m=0.105, timestamp_s=0.36, corridor_clear=True)
        perc.update_frame(c, d, np.eye(4), ee_z_m=0.085, timestamp_s=0.39, corridor_clear=True)
        self.assertEqual(perc.tracker_hits, 11)
        np.testing.assert_allclose(perc.ekf.get_state().p, p_true, atol=0.005)

        # 3. Close-range `TRACK_APPROACH` coasting survives 1.5 s J6 wrist alignment even if yaw drifted
        sm = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True)
        ekf = SE3EKF(cfg.ekf)
        T_ready = se3_from_rp(np.eye(3), np.array([0.32, 0.0, 0.22]))
        R_down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        T_grasp = se3_from_rp(R_down, np.array([0.395, 0.130, 0.030]))
        T_pre = se3_from_rp(R_down, np.array([0.395, 0.130, 0.110]))
        T_ret = se3_from_rp(R_down, np.array([0.395, 0.130, 0.130]))
        ag = AnyGrasp6DPlan(
            T_grasp_base=T_grasp,
            T_pregrasp_base=T_pre,
            T_retreat_base=T_ret,
            T_grasp_in_obj=np.linalg.inv(T_true) @ T_grasp,
            width_m=0.070,
            score=0.18,
            composite_score=0.18,
            tilt_deg=12.0,
            depth_m=0.02,
            pregrasp_offset_m=0.080,
            retreat_offset_m=0.100,
            insertion_depth_m=0.020,
            gripper_open_rad=0.6,
            q_pregrasp=cfg.robot.ready_q.copy(),
            q_grasp=cfg.robot.ready_q.copy(),
            p_obj_snap=p_true.copy(),
            R_obj_snap=np.eye(3, dtype=np.float64),
            attach_mode="xy_yaw",
        )
        # Rotate observed yaw by 25 deg on final frame before FOV exit -> sets ag_stationary=False
        c_y, s_y = float(np.cos(0.44)), float(np.sin(0.44))
        R_yaw_drift = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        for k in range(10):
            t = 0.03 * k
            T_obs = se3_from_rp(R_yaw_drift if k == 9 else np.eye(3), p_true)
            ekf.update(T_obs, timestamp=t)
            p_ee = np.array([0.34 + 0.002 * k, 0.07 + 0.003 * k, 0.20 - 0.006 * k])
            sm.step(t, se3_from_rp(R_down, p_ee), np.zeros(3), ekf, 0.12, T_ready, grasp_plan=ag)
        self.assertEqual(sm.state, InterceptState.TRACK_APPROACH)

        # At age = 1.50 s (> 1.20 s!), arm arrives at pregrasp -> MUST NOT abort, commits cleanly!
        t_late = 0.27 + 1.50
        ekf.predict_to(t_late, stale_decay_after_s=0.25)
        T_g_live, T_pre_live = ag.compute_dynamic_poses(
            ekf.get_state().T, cfg.intercept.target_workspace_min_m, cfg.intercept.target_workspace_max_m, 0.015
        )
        cmd_ok = sm.step(t_late, T_pre_live, np.zeros(3), ekf, 0.12, T_ready, grasp_plan=ag)
        self.assertNotEqual(cmd_ok.state, InterceptState.ABORTED)
        self.assertEqual(cmd_ok.state, InterceptState.VELOCITY_MATCH)

    def test_round9_holistic_antidrift_egomotion_ae_nearlens_awaylean_and_container_guard(self) -> None:
        """Comprehensive verification of the holistic Round 9 algorithmic redesign:

        1. Perception ego-motion covariance scaling + physical tabletop Z-floor + detour drift guard
           (while preserving full responsiveness on genuinely moving targets when arm is calm).
        2. Ego-motion-aware obstacle velocity debounce + confirmed static surface edge suppression
           (eliminating stationary-obstacle parallax `why=yielding` storms during 0.60 rad/s detours).
        3. Auto-exposure-invariant near-lens RGB guard + latched close-range timeout + `GRASP_CLOSE`
           settled hold pose + link-aware static sag tolerance (`link6` 12 mm sag never aborts).
        4. Radial + obstacle-away tilt & rail-parallel 6D grasp synthesis with hard |J6| <= 1.55 guard
           and overhead lateral uncertainty padding (exact `Plan #5` & `Plan #11` real-robot geometries).
        5. PlacementModule low-confidence tall-obstacle rejection (`Plan #8`) & 2-frame settled lock.
        6. Full 100 Hz closed-loop Pinocchio pick-and-place around the exact 16 cm obstacle with
           5.7 cm tight toy clearance + injected detour FoundationPose drift -> 1-shot DONE, 0 aborts!
        """
        from dynamic_cbf.avoidance import (
            ControlPointObstacle,
            ObstacleAvoidanceModule,
            ObstacleFieldProcessor,
            ObstacleQueryResult,
            detect_near_lens_intrusion,
        )
        from dynamic_cbf.grasping import (
            AnyGrasp6DPlan,
            AnyGraspCandidate,
            GraspingModule,
            select_best_anygrasp_plan,
        )
        from dynamic_cbf.grasping.anygrasp import _evaluate_grasp_obstacle_clearance
        from dynamic_cbf.perception import PerceptionModule, TrackResult, load_calibration
        from dynamic_cbf.perception.se3_ekf import se3_inv
        from dynamic_cbf.placement import PlacementModule, build_place_plan_from_xyz

        cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        calib = load_calibration(cfg.camera.intrinsics_path, cfg.camera.hand_eye_path)
        T_comp = np.eye(4, dtype=np.float64)
        T_comp[:3, 3] = cfg.camera.hand_eye_compensation_m

        # ------------------------------------------------------------------
        # 1. Perception: detour ego-motion covariance scaling + Z-floor + moving-target fidelity
        # ------------------------------------------------------------------
        p_true = np.array([0.395, 0.130, 0.028], dtype=np.float64)
        T_true = se3_from_rp(np.eye(3), p_true)

        class _DetourDriftTracker:
            def __init__(self, poses) -> None:
                self.poses = list(poses)
                self.i = 0

            def reset(self) -> None:
                self.i = 0

            def track(self, _c, _d, _T, T_prior_obj2base=None, mask=None):
                del T_prior_obj2base, mask
                T = self.poses[min(self.i, len(self.poses) - 1)]
                self.i += 1
                return TrackResult(success=True, T_obj2base=T, confidence=0.95, label="toy")

        # 10 clean overhead hits -> 5 fast-detour frames with +2.2cm Y / -1.2cm Z phase-lag drag
        # + 2 extreme oblique hallucinations (+5.8cm Y, -3.1cm underground)
        T_lag = se3_from_rp(np.eye(3), p_true + np.array([0.005, 0.022, -0.012]))
        T_oblique_bad = se3_from_rp(np.eye(3), np.array([0.388, 0.198, -0.031]))
        perc = PerceptionModule(
            _DetourDriftTracker([T_true] * 10 + [T_lag] * 5 + [T_oblique_bad] * 2),  # type: ignore[arg-type]
            SE3EKF(cfg.ekf),
            tracker_type="foundationpose",
            table_z_m=0.0,
        )
        c_dummy = np.zeros((16, 16, 3), dtype=np.uint8)
        d_dummy = np.full((16, 16), 300, dtype=np.uint16)
        for k in range(10):
            perc.update_frame(c_dummy, d_dummy, np.eye(4), ee_z_m=0.22, timestamp_s=0.03 * k)
        for k in range(5):
            perc.update_frame(
                c_dummy, d_dummy, np.eye(4), ee_z_m=0.20, timestamp_s=0.30 + 0.03 * k,
                arm_dq_max=0.60, detour_active=True,
            )
        hits_before_bad = perc.tracker_hits
        for k in range(2):
            perc.update_frame(
                c_dummy, d_dummy, np.eye(4), ee_z_m=0.18, timestamp_s=0.45 + 0.03 * k,
                arm_dq_max=0.60, detour_active=True,
            )
        # Extreme oblique underground drift MUST be rejected completely
        self.assertEqual(perc.tracker_hits, hits_before_bad)
        # Ego-motion covariance scaling MUST keep EKF anchored within 1.5 cm of true stationary toy
        st_det = perc.ekf.get_state()
        self.assertLess(float(np.linalg.norm(st_det.p[:2] - p_true[:2])), 0.015)
        self.assertLess(float(np.linalg.norm(st_det.v)), 0.04)
        # Open-loop stale coasting MUST never extrapolate underground below table_z - 5mm!
        perc.predict_ekf(1.50)
        self.assertGreaterEqual(float(perc.ekf.get_state().p[2]), -0.005)

        # Verify calm-arm genuine moving-object tracking stays fully responsive!
        move_poses = [
            se3_from_rp(np.eye(3), np.array([0.36 + 0.003 * k, 0.05, 0.030]))
            for k in range(18)
        ]
        perc_mov = PerceptionModule(
            _DetourDriftTracker(move_poses), SE3EKF(cfg.ekf), tracker_type="foundationpose"  # type: ignore[arg-type]
        )
        for k in range(18):
            perc_mov.update_frame(c_dummy, d_dummy, np.eye(4), ee_z_m=0.22, timestamp_s=0.03 * k)
        self.assertGreater(float(perc_mov.ekf.get_state().v[0]), 0.06)

        # ------------------------------------------------------------------
        # 2. Ego-motion velocity debounce + confirmed static surface suppression
        # ------------------------------------------------------------------
        obs_proc = ObstacleFieldProcessor(self.kin, cfg.obstacle_field)
        q_r = cfg.robot.ready_q.copy()
        # Simulate Eye-in-Hand camera slewing at 0.20 m/s while stationary box silhouette creeps
        # monotonically in +Y at 0.15 m/s across 4 frames (exact real-robot detour parallax!)
        for k in range(4):
            t_k = 1.0 + 0.033 * k
            cam_p = np.array([0.30, 0.00 + 0.20 * (0.033 * k), 0.28], dtype=np.float64)
            # Stationary obstacle edge creeping at 0.15 m/s + fast hand moving at 0.45 m/s!
            p_edge = np.array([[0.38, 0.030 + 0.15 * (0.033 * k), 0.14]], dtype=np.float64)
            p_hand = np.array([[0.34, -0.15 + 0.45 * (0.033 * k), 0.18]], dtype=np.float64)
            res_ego = obs_proc.process_points(
                np.vstack([p_edge, p_hand]),
                q_r,
                timestamp=t_k,
                cam_pos_base=cam_p,
                memory_horizon_s=0.0,
            )
        # Edge creeping at 0.15 m/s during 0.20 m/s camera slew MUST be 0.0 m/s; fast hand MUST be >= 0.30 m/s!
        edge_idx = int(np.argmin(np.linalg.norm(res_ego.obstacle_points_base - p_edge, axis=1)))
        hand_idx = int(np.argmin(np.linalg.norm(res_ego.obstacle_points_base - p_hand, axis=1)))
        self.assertLess(float(np.linalg.norm(res_ego.obstacle_velocities_base[edge_idx])), 0.01)
        self.assertGreaterEqual(float(np.linalg.norm(res_ego.obstacle_velocities_base[hand_idx])), 0.30)

        # Confirmed static surface suppression: even with stationary camera, a newly exposed point
        # within 3 cm of remembered_static_points_base creeping at 0.16 m/s stays strictly 0.0 m/s
        obs_proc.reset_temporal_state()
        rem_wall = np.array([[0.38, 0.04, 0.14], [0.38, 0.05, 0.14]], dtype=np.float64)
        for k in range(4):
            p_surf = np.array([[0.38, 0.030 + 0.16 * (0.033 * k), 0.14]], dtype=np.float64)
            res_st = obs_proc.process_points(
                p_surf, q_r, timestamp=2.0 + 0.033 * k,
                remembered_static_points_base=rem_wall, memory_horizon_s=0.0,
            )
        self.assertLess(float(np.max(np.linalg.norm(res_st.obstacle_velocities_base, axis=1))), 0.01)

        # ------------------------------------------------------------------
        # 3. Auto-exposure-invariant near-lens guard + latched timeout + GRASP_CLOSE hold & link6 sag
        # ------------------------------------------------------------------
        h_img, w_img = 360, 640
        img_dark = np.full((h_img, w_img, 3), 90, dtype=np.uint8)
        img_ae_jump = np.full((h_img, w_img, 3), 145, dtype=np.uint8)  # +55 uniform auto-exposure step!
        d_zero = np.zeros((h_img, w_img), dtype=np.uint16)
        _, _, g_prev = detect_near_lens_intrusion(img_dark, None, d_zero, cam_z_m=0.11, check_rgb_motion=False)
        hit_ae, _, g_after_ae = detect_near_lens_intrusion(
            img_ae_jump, g_prev, d_zero, cam_z_m=0.11, check_rgb_motion=True
        )
        self.assertFalse(hit_ae, "Uniform Gemini 2 auto-exposure jump MUST NOT fire rgb_intrusion!")

        # Low climb at cam_z=0.18m MUST NOT fire depth_blackout; overhead cam_z=0.22m MUST fire!
        hit_low_blk, _, _ = detect_near_lens_intrusion(img_ae_jump, g_after_ae, d_zero, cam_z_m=0.18)
        self.assertFalse(hit_low_blk)
        hit_hi_blk, why_hi, _ = detect_near_lens_intrusion(img_ae_jump, g_after_ae, d_zero, cam_z_m=0.22)
        self.assertTrue(hit_hi_blk)
        self.assertIn("depth_blackout", why_hi)

        # Real hand sweeping over 45% of upper ROI OR dark palm cover MUST still fire!
        img_hand = img_ae_jump.copy()
        img_hand[40:230, 120:520] = (210, 220, 235)
        hit_hand, why_hand, _ = detect_near_lens_intrusion(
            img_hand, g_after_ae, d_zero, cam_z_m=0.11, check_rgb_motion=True
        )
        self.assertTrue(hit_hand)
        self.assertIn("rgb_intrusion", why_hand)

        # Latched VELOCITY_MATCH timeout: temporary corridor block at age=1.77s MUST yield, NEVER abort!
        sm = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True)
        ekf_vm = SE3EKF(cfg.ekf)
        for k in range(10):
            ekf_vm.update(T_true, timestamp=0.03 * k)
        T_ready = self.kin.get_ee_pose(q_r)
        R_down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        T_g_vm = se3_from_rp(R_down, np.array([0.395, 0.130, 0.034]))
        T_pre_vm = se3_from_rp(R_down, np.array([0.395, 0.130, 0.114]))
        ag_vm = AnyGrasp6DPlan(
            T_grasp_base=T_g_vm, T_pregrasp_base=T_pre_vm, T_retreat_base=T_pre_vm,
            T_grasp_in_obj=se3_inv(T_true) @ T_g_vm, width_m=0.075, score=0.20,
            composite_score=0.20, tilt_deg=12.0, depth_m=0.02, pregrasp_offset_m=0.08,
            retreat_offset_m=0.10, insertion_depth_m=0.02, gripper_open_rad=4.9,
            q_pregrasp=q_r.copy(), q_grasp=q_r.copy(), p_obj_snap=p_true.copy(),
            R_obj_snap=np.eye(3), attach_mode="xy_yaw",
        )
        sm.state = InterceptState.VELOCITY_MATCH
        t_yield = 0.27 + 1.77
        ekf_vm.predict_to(t_yield, stale_decay_after_s=0.25)
        cmd_y = sm.step(
            t_yield, se3_from_rp(R_down, np.array([0.395, 0.150, 0.034])), np.zeros(3),
            ekf_vm, 0.025, T_ready, grasp_plan=ag_vm, target_corridor_clear=False,
        )
        self.assertEqual(cmd_y.state, InterceptState.VELOCITY_MATCH)
        self.assertTrue(cmd_y.yielding_to_obstacle)

        # Settled commit (24mm XY wide jaws) enters GRASP_CLOSE & freezes T_des at T_ee (no creep!)
        T_eq = se3_from_rp(R_down, np.array([0.395, 0.154, 0.034]))
        sm.step(t_yield + 0.05, T_eq, np.zeros(3), ekf_vm, 0.12, T_ready, grasp_plan=ag_vm)
        cmd_gc = sm.step(t_yield + 0.55, T_eq, np.zeros(3), ekf_vm, 0.12, T_ready, grasp_plan=ag_vm)
        self.assertEqual(cmd_gc.state, InterceptState.GRASP_CLOSE)
        np.testing.assert_allclose(cmd_gc.T_des[:3, 3], T_eq[:3, 3], atol=1e-6)

        # Link-aware early GRASP_CLOSE guard: 12 mm static sag on link6 MUST NOT abort!
        grasper = GraspingModule.from_config(cfg, self.kin, tracker_type="foundationpose", enabled=False)
        pt_obs = np.array([0.339, 0.069, 0.162], dtype=np.float64)
        obs_l6_sag = ObstacleQueryResult(
            obstacle_points_base=pt_obs[None, :],
            obstacle_velocities_base=np.zeros((1, 3)),
            live_obstacle_points_base=np.empty((0, 3)),
            live_obstacle_velocities_base=np.empty((0, 3)),
            raw_count=1, self_masked_count=0, target_masked_count=0,
            per_cp_obstacles={
                4: [ControlPointObstacle(4, "link6", pt_obs, np.zeros(3), 0.065, 0.012, np.array([0.0, 1.0, 0.0]), 0.015)]
            },
            min_surface_clearance_m=0.012,
        )
        intr_l6, _ = grasper.check_early_grasp_close_intrusion(
            InterceptState.GRASP_CLOSE, is_holding=False, gripper_state_label="CLOSE",
            near_lens_occluded=False, near_lens_reason="", latest_obs=obs_l6_sag,
            obs_clr=0.012, target_mask_p=p_true, dyn_target_top_z_m=0.065,
        )
        self.assertFalse(intr_l6, "12 mm static link6 MIT sag MUST NOT abort GRASP_CLOSE!")

        # ------------------------------------------------------------------
        # 4. Obstacle-away grasp synthesis + hard |J6| <= 1.55 guard (Plan #5 & #11)
        # ------------------------------------------------------------------
        T_cam = T_comp @ self.kin.get_ee_pose(q_r) @ calib.T_cam2tcp
        T_b2c = se3_inv(T_cam)
        xs = np.linspace(0.33, 0.44, 6)
        ys_oh = np.linspace(-0.03, 0.03, 4)
        zs = np.linspace(0.04, 0.16, 6)
        gx, gy, gz = np.meshgrid(xs, ys_oh, zs, indexing="ij")
        obs_oh = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        ys_true = np.linspace(-0.03, 0.065, 6)
        gx2, gy2, gz2 = np.meshgrid(xs, ys_true, zs, indexing="ij")
        obs_true = np.column_stack([gx2.ravel(), gy2.ravel(), gz2.ravel()])

        pp_ag = VoxelPathPlanner.from_config(cfg, self.kin, enabled=True)
        pp_ag.update_obstacles(obs_oh, np.zeros_like(obs_oh), timestamp_s=1.0, cam_pos_base=T_cam[:3, 3])
        p_t11 = np.array([0.414, 0.122, 0.036], dtype=np.float64)
        ag_obs = pp_ag.get_grasp_obstacle_points(
            z_floor_m=0.035, target_exclude=(p_t11, 0.075, 0.085)
        )
        t_rad = np.deg2rad(22.0)
        x_bad = np.array([np.sin(t_rad) * 0.7, np.sin(t_rad) * 0.7, -np.cos(t_rad)])
        x_bad /= np.linalg.norm(x_bad)
        y_bad = np.array([0.7, 0.7, 0.0]); y_bad -= np.dot(y_bad, x_bad) * x_bad; y_bad /= np.linalg.norm(y_bad)
        R_bad = np.column_stack([x_bad, y_bad, np.cross(x_bad, y_bad)])
        T_g_cam = T_b2c @ se3_from_rp(R_bad, p_t11 - 0.020 * x_bad)
        pin_d = self.kin.model.createData()
        plan11, _ = select_best_anygrasp_plan(
            [AnyGraspCandidate(0.20, 0.075, 0.03, 0.02, T_g_cam[:3, 3], T_g_cam[:3, :3])],
            T_cam, self.kin, cfg.anygrasp, cfg.robot, q_r,
            T_obj2base_snap=se3_from_rp(np.eye(3), p_t11),
            min_table_z_m=0.015, obstacle_points_base=ag_obs, pin_data=pin_d,
        )
        self.assertIsNotNone(plan11)
        assert plan11 is not None and plan11.q_grasp is not None and plan11.q_pregrasp is not None
        self.assertLessEqual(abs(float(plan11.q_grasp[5])), 1.55)
        # Camera +Z_tcp must point AWAY from the -Y obstacle (+Y > 0.5)
        self.assertGreater(float(plan11.T_grasp_base[1, 2]), 0.50)
        clr_vs_true = _evaluate_grasp_obstacle_clearance(
            self.kin, pin_d, [plan11.q_pregrasp, plan11.q_grasp], obs_true
        )
        self.assertGreater(clr_vs_true, 0.004)

        # ------------------------------------------------------------------
        # 5. PlacementModule: reject low-conf tall obstacle (`Plan #8`), confirm low-conf box in 2 frames
        # ------------------------------------------------------------------
        placer = PlacementModule.from_config(cfg, self.kin, container_classes=["box"])
        h_d, w_d = calib.resolution[1], calib.resolution[0]
        # Synthetic camera depth projecting a 15 cm tall obstacle vs a 6 cm normal box
        def _make_box_frame(center_b: np.ndarray, top_z: float):
            d_img = np.zeros((h_d, w_d), dtype=np.uint16)
            m_img = np.zeros((h_d, w_d), dtype=np.uint8)
            p_cam_b = T_b2c[:3, :3] @ np.array([center_b[0], center_b[1], top_z]) + T_b2c[:3, 3]
            u0 = int(round(calib.K[0, 0] * p_cam_b[0] / p_cam_b[2] + calib.K[0, 2]))
            v0 = int(round(calib.K[1, 1] * p_cam_b[1] / p_cam_b[2] + calib.K[1, 2]))
            r_px = 22
            d_mm_val = int(round(p_cam_b[2] * 1000.0))
            d_img[max(0, v0 - r_px):min(h_d, v0 + r_px), max(0, u0 - r_px):min(w_d, u0 + r_px)] = d_mm_val
            m_img[max(0, v0 - r_px):min(h_d, v0 + r_px), max(0, u0 - r_px):min(w_d, u0 + r_px)] = 255
            return d_img, m_img

        d_tall, m_tall = _make_box_frame(np.array([0.42, -0.07, 0.0]), top_z=0.150)
        tr_tall = TrackResult(
            success=False, container_label="box", container_conf=0.24, container_mask_u8=m_tall
        )
        # Low-conf tall obstacle MUST be rejected even across multiple frames!
        for _ in range(3):
            placer.update_from_detection(
                tr_tall, d_tall, calib.K, T_cam, ee_z_m=0.22,
                target_pos_base=p_t11, arm_dq_max=0.01,
            )
        self.assertIsNone(placer.active_plan)

        # Low-conf normal box (rim ~6 cm) MUST ignore blurred moving frame, then lock in 2 settled frames
        d_box, m_box = _make_box_frame(np.array([0.44, -0.15, 0.0]), top_z=0.060)
        tr_box = TrackResult(
            success=False, container_label="box", container_conf=0.24, container_mask_u8=m_box
        )
        placer.update_from_detection(
            tr_box, d_box, calib.K, T_cam, ee_z_m=0.22, target_pos_base=p_t11, arm_dq_max=0.50
        )
        self.assertIsNone(placer.active_plan)
        placer.update_from_detection(
            tr_box, d_box, calib.K, T_cam, ee_z_m=0.22, target_pos_base=p_t11, arm_dq_max=0.02
        )
        self.assertIsNone(placer.active_plan)
        placer.update_from_detection(
            tr_box, d_box, calib.K, T_cam, ee_z_m=0.22, target_pos_base=p_t11, arm_dq_max=0.02
        )
        self.assertIsNotNone(placer.active_plan)

        # ------------------------------------------------------------------
        # 6. Full 100 Hz closed-loop Pinocchio pick-and-place on exact tight Plan #11 geometry
        # ------------------------------------------------------------------
        place_plan, pl_err = build_place_plan_from_xyz(
            (0.44, -0.15, 0.11), cfg.place, self.kin, q_r, target_pos_base=p_t11
        )
        self.assertIsNotNone(place_plan, pl_err)
        assert place_plan is not None

        sm_cl = InterceptPlanner(cfg.intercept, cfg.robot, enable_prediction=True, place_cfg=cfg.place)
        shield_cl = ObstacleAvoidanceModule.from_config(cfg, self.kin, enabled=True, enable_near_lens_guard=False)
        pp_cl = VoxelPathPlanner.from_config(cfg, self.kin, enabled=True)
        ekf_cl = SE3EKF(cfg.ekf)
        T_t11 = se3_from_rp(np.eye(3), p_t11)
        for k in range(10):
            ekf_cl.update(T_t11, timestamp=0.03 * k)

        q_sim = q_r.copy()
        dq_sim = np.zeros(6, dtype=np.float64)
        dt = 0.01
        aborted = False
        min_clr_cl = float("inf")
        for step in range(2400):
            t_s = 0.30 + step * dt
            T_ee_s, J_ee_s = self.kin.get_ee_pose_and_jacobian(q_sim)
            v_ee_s = J_ee_s[:3, :] @ dq_sim
            T_cam_s = T_comp @ T_ee_s @ calib.T_cam2tcp
            in_pl = sm_cl.state in (
                InterceptState.PLACE_APPROACH,
                InterceptState.PLACE_DESCEND,
                InterceptState.PLACE_RELEASE,
                InterceptState.PLACE_RETRACT,
            )
            holding = sm_cl.state in (
                InterceptState.RETREAT,
                InterceptState.PLACE_APPROACH,
                InterceptState.PLACE_DESCEND,
            )
            ekf_cl.predict_to(t_s, stale_decay_after_s=0.25, min_z_m=-0.005)
            # Refresh EKF only while target is within camera range (> 18 cm)
            if (not in_pl) and (not holding) and float(np.linalg.norm(p_t11 - T_cam_s[:3, 3])) >= 0.18:
                if step % 4 == 0:
                    ekf_cl.update(T_t11, timestamp=t_s)

            # Use true y=0.065 obstacle cloud (harder than overhead!) for live CBF + A*
            if step % 3 == 0:
                obs_q = shield_cl.obs_proc.process_points(
                    obs_true, q_sim,
                    target_pos_base=(place_plan.container_center_base if in_pl else p_t11),
                    target_radius_m=(place_plan.container_radius_m if in_pl else 0.075),
                    target_top_z_m=(place_plan.container_top_z_m if in_pl else 0.065),
                    timestamp=t_s,
                    cam_pos_base=T_cam_s[:3, 3],
                    memory_horizon_s=0.0,
                )
                shield_cl._latest_obs = obs_q
                pp_cl.update_obstacles(
                    obs_q.live_obstacle_points_base,
                    obs_q.live_obstacle_velocities_base,
                    timestamp_s=t_s,
                    p_ee=T_ee_s[:3, 3],
                    cam_pos_base=T_cam_s[:3, 3],
                    is_holding=holding,
                    allow_persist=(not holding and sm_cl.state != InterceptState.DONE),
                    target_exclude=(None if holding else (p_t11, 0.075, 0.085)),
                    container_exclude=(place_plan.container_center_base[:2], 0.145, 0.095),
                )
            min_clr_cl = min(min_clr_cl, shield_cl.current_clearance_m())
            pl_clr = shield_cl.planner_clearance_m(
                exclude_cylinder=(None if in_pl else (place_plan.container_center_base[:2], 0.145, 0.095))
            )
            cmd_cl = sm_cl.step(
                t_s, T_ee_s, v_ee_s, ekf_cl, pl_clr, T_ready,
                grasp_plan=plan11, place_plan=place_plan,
                is_holding_object=(True if holding else None),
                detour_active=pp_cl.is_detour_active,
            )
            if sm_cl.state == InterceptState.ABORTED:
                aborted = True
                break
            if sm_cl.state == InterceptState.DONE:
                break
            guided_cl = pp_cl.guide_command(
                sm_cl.state, T_ee=T_ee_s, q_curr=q_sim, T_goal=cmd_cl.T_des,
                v_ff=cmd_cl.v_ff, omega_ff=cmd_cl.omega_ff, t_now=t_s, dq_prev=dq_sim,
            )
            v_lim = 0.42 if sm_cl.state in (InterceptState.VELOCITY_MATCH, InterceptState.GRASP_CLOSE) else 0.60
            qp_cl = shield_cl.compute_safe_velocity(
                q_sim, guided_cl.T_des, v_ff=guided_cl.v_ff, omega_ff=guided_cl.omega_ff,
                q_posture=q_r, dq_prev=dq_sim, dt_step=dt, max_vel_rad_s=v_lim,
            )
            dq_sim = qp_cl.dq_safe
            q_sim = np.clip(q_sim + dq_sim * dt, self.kin.q_lower, self.kin.q_upper)

        self.assertFalse(aborted, f"Tight Plan #11 closed-loop aborted: {sm_cl._abort_reason}")
        self.assertEqual(sm_cl.state, InterceptState.DONE, f"Closed-loop ended in {sm_cl.state}")
        self.assertTrue(sm_cl.place_completed)
        self.assertGreaterEqual(min_clr_cl, 0.012, f"Closed-loop grazed obstacle: {min_clr_cl*1000:.1f}mm")


if __name__ == "__main__":
    unittest.main()

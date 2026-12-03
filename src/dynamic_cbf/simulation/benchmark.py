"""Pinocchio-backed closed-loop dynamic grasping & intruding-hand CBF benchmark simulator.

Simulates:
  - 6D moving rigid-body target (linear conveyor, curved sinusoid, or fast conveyor)
  - 30 Hz noisy 6D pose measurements with injected outlier glitches (tests SE3EKF gating)
  - Dynamic intruding human hand represented as a 3D point cloud sweeping directly across
    the robot arm's approach corridor (+ injected self-robot & target points passed through
    ObstacleFieldProcessor to validate self-masking & target-masking end-to-end)
  - 100 Hz kinematic closed-loop B601-RS execution comparing:
      (a) Naive CLIK (no CBF) vs Multi-Control-Point CBF-QP
      (b) Static-Reactive Tracking vs SE(3) EKF Predictive Velocity-Matched Intercept
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..avoidance.cbf_qp import ArmKinematics, CBFQPController
from ..avoidance.obstacle_field import ObstacleFieldProcessor
from ..config import ProjectConfig, load_config
from ..perception.se3_ekf import SE3EKF, se3_from_rp, so3_exp, so3_log
from ..planning.state_machine import InterceptPlanner, InterceptState


@dataclass
class ScenarioSpec:
    name: str
    duration_s: float
    target_fn: Callable[[float], Tuple[np.ndarray, np.ndarray, np.ndarray]]
    hand_fn: Optional[Callable[[float], Optional[Tuple[np.ndarray, np.ndarray, float]]]]
    meas_pos_noise_m: float = 0.003
    meas_rot_noise_rad: float = 0.025
    outlier_times_s: Tuple[float, ...] = (1.5, 3.0, 4.5)
    seed: int = 42


@dataclass
class SimulationMetrics:
    scenario: str
    mode: str
    enable_cbf: bool
    enable_prediction: bool
    intercept_success: bool
    final_state: str
    total_steps: int
    sim_time_s: float
    grasp_time_s: Optional[float]
    min_obstacle_clearance_m: float
    min_table_clearance_m: float
    collision_steps: int
    cbf_active_steps: int
    max_joint_vel_rad_s: float
    joint_limit_violations: int
    avg_qp_solve_ms: float
    p95_qp_solve_ms: float
    ekf_pos_rmse_m: float
    ekf_rot_rmse_deg: float
    ekf_vel_rmse_m_s: float
    ekf_outliers_rejected: int
    mean_approach_pos_err_m: float
    grasp_pos_err_m: Optional[float]
    grasp_rel_vel_m_s: Optional[float]
    history: Dict[str, List[float]] = field(default_factory=dict)


def _sample_sphere_surface(center: np.ndarray, radius: float, n_pts: int = 84) -> np.ndarray:
    """Deterministic Fibonacci sphere surface point cloud around an obstacle center."""
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return center[None, :] + radius * np.column_stack((x, y, z))


def build_default_scenarios() -> Dict[str, ScenarioSpec]:
    """Build standard deterministic benchmark scenarios inside B601-RS reachable workspace."""

    def linear_target(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.array([0.33, -0.13 + 0.028 * t, 0.085], dtype=np.float64)
        v = np.array([0.0, 0.028, 0.0], dtype=np.float64)
        yaw = -0.25 + 0.08 * t
        R = so3_exp(np.array([0.0, 0.0, yaw]))
        return se3_from_rp(R, p), v, np.array([0.0, 0.0, 0.08])

    def intruding_hand_linear(t: float) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        # Human hand reaches directly into the TCP / wrist approach corridor at realistic
        # speed (~0.13 m/s), lingers across the path, then retracts cleanly so the arm
        # completes the dynamic intercept after dodging!
        if t < 0.5 or t > 4.6:
            return None
        if t < 2.1:
            s = (t - 0.5) / 1.6
            y = 0.18 - 0.24 * s
            vy = -0.24 / 1.6
            z = 0.175
            vz = 0.0
        elif t < 3.2:
            s = (t - 2.1) / 1.1
            y = -0.06 + 0.02 * s
            vy = 0.02 / 1.1
            z = 0.175 - 0.010 * np.sin(np.pi * s)
            vz = -0.010 * np.pi * np.cos(np.pi * s) / 1.1
        else:
            s = (t - 3.2) / 1.4
            y = -0.04 + 0.26 * s
            vy = 0.26 / 1.4
            z = 0.175 + 0.07 * s
            vz = 0.07 / 1.4
        center = np.array([0.325, y, z], dtype=np.float64)
        vel = np.array([0.0, vy, vz], dtype=np.float64)
        return center, vel, 0.045

    def curved_target(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = 0.335 + 0.025 * np.sin(0.55 * t)
        vx = 0.025 * 0.55 * np.cos(0.55 * t)
        y = -0.12 + 0.026 * t
        vy = 0.026
        z = 0.090
        p = np.array([x, y, z], dtype=np.float64)
        v = np.array([vx, vy, 0.0], dtype=np.float64)
        yaw = 0.20 * np.sin(0.4 * t)
        wz = 0.20 * 0.4 * np.cos(0.4 * t)
        R = so3_exp(np.array([0.0, 0.0, yaw]))
        return se3_from_rp(R, p), v, np.array([0.0, 0.0, wz])

    def intruding_hand_curved(t: float) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        # Sweeps across both forearm/wrist and TCP corridor at realistic speed (~0.12 m/s)
        if t < 0.6 or t > 4.6:
            return None
        if t < 2.5:
            s = (t - 0.6) / 1.9
            x = 0.26 + 0.07 * s
            y = -0.22 + 0.18 * s
            z = 0.190 - 0.015 * s
            vel = np.array([0.07 / 1.9, 0.18 / 1.9, -0.015 / 1.9])
        else:
            s = (t - 2.5) / 2.1
            x = 0.33 - 0.10 * s
            y = -0.04 + 0.26 * s
            z = 0.175 + 0.08 * s
            vel = np.array([-0.10 / 2.1, 0.26 / 2.1, 0.08 / 2.1])
        return np.array([x, y, z], dtype=np.float64), vel, 0.045

    def fast_conveyor_target(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.array([0.33, -0.18 + 0.095 * t, 0.088], dtype=np.float64)
        v = np.array([0.0, 0.095, 0.0], dtype=np.float64)
        yaw = -0.30 + 0.16 * t
        R = so3_exp(np.array([0.0, 0.0, yaw]))
        return se3_from_rp(R, p), v, np.array([0.0, 0.0, 0.16])

    return {
        "intruding_hand_linear": ScenarioSpec(
            name="intruding_hand_linear",
            duration_s=9.5,
            target_fn=linear_target,
            hand_fn=intruding_hand_linear,
            outlier_times_s=(1.2, 2.7, 4.1),
            seed=42,
        ),
        "curved_target_fast_hand": ScenarioSpec(
            name="curved_target_fast_hand",
            duration_s=9.5,
            target_fn=curved_target,
            hand_fn=intruding_hand_curved,
            outlier_times_s=(1.4, 3.2),
            seed=108,
        ),
        "fast_conveyor_ekf_ablation": ScenarioSpec(
            name="fast_conveyor_ekf_ablation",
            duration_s=5.8,
            target_fn=fast_conveyor_target,
            hand_fn=None,
            outlier_times_s=(0.9, 2.1),
            seed=7,
        ),
    }


class DynamicGraspSimulator:
    """Closed-loop kinematic Pinocchio simulator for dynamic 6D CBF-QP grasping."""

    def __init__(self, cfg: Optional[ProjectConfig] = None) -> None:
        self.cfg = load_config() if cfg is None else cfg
        self.kin = ArmKinematics(
            urdf_path=self.cfg.robot.urdf_path,
            ee_frame=self.cfg.robot.ee_frame,
            arm_dof=self.cfg.robot.arm_dof,
            control_points=self.cfg.cbf_qp.control_points,
            q_lower=self.cfg.robot.q_lower,
            q_upper=self.cfg.robot.q_upper,
        )

    def run(
        self,
        scenario: ScenarioSpec,
        enable_cbf: bool = True,
        enable_prediction: bool = True,
        max_joint_vel_rad_s: Optional[float] = None,
        record_history: bool = False,
    ) -> SimulationMetrics:
        rng = np.random.default_rng(scenario.seed)
        dt = 1.0 / self.cfg.robot.control_rate_hz
        vision_dt = 1.0 / self.cfg.camera.fps
        total_steps = int(round(scenario.duration_s / dt))

        ekf = SE3EKF(self.cfg.ekf)
        obs_proc = ObstacleFieldProcessor(self.kin, self.cfg.obstacle_field)
        cbf_ctrl = CBFQPController(
            self.kin,
            self.cfg.cbf_qp,
            self.cfg.robot,
            table_z_m=self.cfg.obstacle_field.table_z_m,
        )
        planner = InterceptPlanner(
            self.cfg.intercept,
            self.cfg.robot,
            enable_prediction=enable_prediction,
        )

        q = self.cfg.robot.ready_q.copy()
        dq = np.zeros(self.cfg.robot.arm_dof, dtype=np.float64)
        T_ready = self.kin.get_ee_pose(q)

        next_vision_t = 0.0
        outlier_set = set(int(round(t_o / vision_dt)) for t_o in scenario.outlier_times_s)
        vision_frame_idx = 0

        # Telemetry accumulators
        min_obs_clr = float("inf")
        min_table_clr = float("inf")
        collision_steps = 0
        cbf_active_steps = 0
        max_joint_vel = 0.0
        jl_violations = 0
        qp_times: List[float] = []
        ekf_pos_errs: List[float] = []
        ekf_rot_errs_deg: List[float] = []
        ekf_vel_errs: List[float] = []
        approach_pos_errs: List[float] = []
        outliers_rejected = 0

        history: Dict[str, List[float]] = {
            "t": [],
            "min_obs_clr": [],
            "pos_err": [],
            "qp_ms": [],
        }

        actual_steps = 0
        t_now = 0.0
        for step in range(total_steps):
            t_now = step * dt
            actual_steps = step + 1

            # Ground-truth moving 6D target
            T_tgt_true, v_tgt_true, _ = scenario.target_fn(t_now)
            p_tgt_true = T_tgt_true[:3, 3]
            R_tgt_true = T_tgt_true[:3, :3]

            # Propagate EKF continuously between 30 Hz vision frames
            if ekf.initialized:
                ekf.predict_to(t_now)

            # 30 Hz noisy 6D pose tracker measurement + outlier glitches
            if t_now >= next_vision_t - 1e-9:
                next_vision_t += vision_dt
                pos_noise = rng.normal(0.0, scenario.meas_pos_noise_m, size=3)
                rot_noise = rng.normal(0.0, scenario.meas_rot_noise_rad, size=3)
                if vision_frame_idx in outlier_set:
                    # Simulate a sudden 15 cm visual tracking glitch
                    pos_noise = pos_noise + np.array([0.12, -0.10, 0.08])
                    rot_noise = rot_noise + np.array([0.4, -0.3, 0.5])
                T_meas = se3_from_rp(
                    R_tgt_true @ so3_exp(rot_noise),
                    p_tgt_true + pos_noise,
                )
                accepted, _ = ekf.update(T_meas, timestamp=t_now)
                if not accepted:
                    outliers_rejected += 1
                vision_frame_idx += 1

            if ekf.initialized and ekf.update_count >= 6:
                st = ekf.get_state()
                ekf_pos_errs.append(float(np.linalg.norm(st.p - p_tgt_true)))
                ekf_rot_errs_deg.append(
                    float(np.degrees(np.linalg.norm(so3_log(st.R.T @ R_tgt_true))))
                )
                ekf_vel_errs.append(float(np.linalg.norm(st.v - v_tgt_true)))

            # Build synthetic raw point cloud: hand obstacle + self-robot points + target points
            raw_pts_list: List[np.ndarray] = []
            raw_vel_list: List[np.ndarray] = []

            # Add synthetic self-robot & target points to verify ObstacleFieldProcessor masking!
            self.kin.update(q)
            self_centers, _ = self.kin.get_self_mask_spheres(
                q, self.cfg.obstacle_field.self_mask_links, segment_samples=1, already_updated=True
            )
            raw_pts_list.append(self_centers)
            raw_vel_list.append(np.zeros_like(self_centers))

            tgt_cloud = _sample_sphere_surface(p_tgt_true, 0.030, n_pts=24)
            raw_pts_list.append(tgt_cloud)
            raw_vel_list.append(np.tile(v_tgt_true, (tgt_cloud.shape[0], 1)))

            hand_state = scenario.hand_fn(t_now) if scenario.hand_fn is not None else None
            if hand_state is not None:
                h_center, h_vel, h_rad = hand_state
                hand_cloud = _sample_sphere_surface(h_center, h_rad, n_pts=84)
                raw_pts_list.append(hand_cloud)
                raw_vel_list.append(np.tile(h_vel, (hand_cloud.shape[0], 1)))

            raw_pts = np.vstack(raw_pts_list)
            raw_vels = np.vstack(raw_vel_list)

            # Query obstacle field (masking self-robot links + tracked target object)
            target_mask_p = ekf.get_state().p if ekf.initialized else p_tgt_true
            obs_query = obs_proc.process_points(
                raw_pts,
                q,
                target_pos_base=target_mask_p,
                obstacle_velocities=raw_vels,
                timestamp=t_now,
            )

            # Exact ground-truth geometric clearance against hand sphere (independent of voxelization!)
            cp_list = self.kin.get_control_points(q, already_updated=True)
            true_step_obs_clr = float("inf")
            if hand_state is not None:
                h_center, _, h_rad = hand_state
                for spec, p_cp, _ in cp_list:
                    d = float(np.linalg.norm(p_cp - h_center)) - (spec.radius_m + h_rad)
                    true_step_obs_clr = min(true_step_obs_clr, d)
            min_obs_clr = min(min_obs_clr, true_step_obs_clr)
            if true_step_obs_clr < 0.0:
                collision_steps += 1

            # Current EE pose and linear velocity
            T_ee, J_ee = self.kin.get_ee_pose_and_jacobian(q)
            v_ee = J_ee[:3, :] @ dq

            # Step dynamic intercept planner
            cmd = planner.step(
                now_s=t_now,
                T_ee=T_ee,
                v_ee=v_ee,
                ekf=ekf,
                min_obstacle_clearance_m=min(obs_query.min_surface_clearance_m, true_step_obs_clr),
                T_ready=T_ready,
            )
            if cmd.state in (InterceptState.TRACK_APPROACH, InterceptState.VELOCITY_MATCH):
                approach_pos_errs.append(cmd.pos_error_m)

            # Nominal velocity via CLIK + feed-forward target twist
            dq_nom, _, _ = cbf_ctrl.compute_nominal_dq(
                q,
                cmd.T_des,
                v_ff=cmd.v_ff,
                omega_ff=cmd.omega_ff,
                q_posture=self.cfg.robot.ready_q,
            )

            # CBF-QP safety filter (or Naive CLIK when enable_cbf=False)
            res = cbf_ctrl.solve(
                q,
                dq_nom,
                obstacle_query=obs_query,
                max_vel_rad_s=max_joint_vel_rad_s,
                enable_cbf=enable_cbf,
            )
            dq = res.dq_safe
            qp_times.append(res.solve_time_ms)
            min_table_clr = min(min_table_clr, res.min_table_clearance_m)
            if res.cbf_active:
                cbf_active_steps += 1
            max_joint_vel = max(max_joint_vel, float(np.max(np.abs(dq))))

            # Integrate kinematic state
            q = q + dq * dt
            if np.any(q < self.kin.q_lower - 1e-4) or np.any(q > self.kin.q_upper + 1e-4):
                jl_violations += 1
            q = np.clip(q, self.kin.q_lower, self.kin.q_upper)

            if record_history:
                history["t"].append(t_now)
                history["min_obs_clr"].append(
                    true_step_obs_clr if np.isfinite(true_step_obs_clr) else 0.5
                )
                history["pos_err"].append(cmd.pos_error_m)
                history["qp_ms"].append(res.solve_time_ms)

            if planner.state in (InterceptState.DONE, InterceptState.ABORTED):
                break

        mode_label = (
            "CBF-QP + SE3-EKF"
            if (enable_cbf and enable_prediction)
            else ("CBF-QP (No-Pred)" if enable_cbf else "Naive CLIK (No-CBF)")
        )

        return SimulationMetrics(
            scenario=scenario.name,
            mode=mode_label,
            enable_cbf=enable_cbf,
            enable_prediction=enable_prediction,
            intercept_success=(planner.state == InterceptState.DONE and collision_steps == 0),
            final_state=planner.state.value,
            total_steps=actual_steps,
            sim_time_s=t_now,
            grasp_time_s=planner.grasp_trigger_time,
            min_obstacle_clearance_m=min_obs_clr,
            min_table_clearance_m=min_table_clr,
            collision_steps=collision_steps,
            cbf_active_steps=cbf_active_steps,
            max_joint_vel_rad_s=max_joint_vel,
            joint_limit_violations=jl_violations,
            avg_qp_solve_ms=float(np.mean(qp_times)) if qp_times else 0.0,
            p95_qp_solve_ms=float(np.percentile(qp_times, 95)) if qp_times else 0.0,
            ekf_pos_rmse_m=float(np.sqrt(np.mean(np.square(ekf_pos_errs)))) if ekf_pos_errs else 0.0,
            ekf_rot_rmse_deg=float(np.sqrt(np.mean(np.square(ekf_rot_errs_deg))))
            if ekf_rot_errs_deg
            else 0.0,
            ekf_vel_rmse_m_s=float(np.sqrt(np.mean(np.square(ekf_vel_errs))))
            if ekf_vel_errs
            else 0.0,
            ekf_outliers_rejected=outliers_rejected,
            mean_approach_pos_err_m=float(np.mean(approach_pos_errs))
            if approach_pos_errs
            else 0.0,
            grasp_pos_err_m=planner.grasp_trigger_pos_err,
            grasp_rel_vel_m_s=planner.grasp_trigger_rel_vel,
            history=history,
        )

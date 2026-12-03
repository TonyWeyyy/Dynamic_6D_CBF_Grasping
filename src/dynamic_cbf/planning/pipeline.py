"""Modular Manipulation Pipeline composing Hardware, Perception, Avoidance, Grasping, and Placement.

Orchestrates the decoupled 100 Hz CBF-QP real-time control loop and 30 Hz RGB-D
perception loop by wiring five independent, plug-and-play skill modules:

  - `hardware`   : B601-RS 500 Hz MIT driver / MockRebotArm, CameraGrabber, 7-axis safe-home
  - `perception` : PerceptionModule (ArUco / ICP / YOLOE-ICP / FoundationPose + SE(3) EKF)
  - `avoidance`  : ObstacleAvoidanceModule (3D depth obstacle field + near-lens + CBF-QP shield)
  - `grasping`   : GraspingModule (AnyGrasp 6D synthesis + 3-frame depth fusion + force-close guard)
  - `placement`  : PlacementModule (open-vocab visual container / fixed XYZ + corridor exclusion)

Any module can be enabled/disabled or replaced via dependency injection without
modifying the control loop!
"""

from __future__ import annotations

import signal
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..avoidance.cbf_qp import ArmKinematics
from ..avoidance.shield import ObstacleAvoidanceModule
from ..config import ProjectConfig
from ..grasping.module import GraspingModule
from ..hardware.camera import CameraGrabber, open_camera
from ..hardware.robot import MockRebotArm, RebotArmAdapter, RobotInterface
from ..hardware.safety_motion import generate_cosine_ramp, safe_home_arm
from ..perception.manager import PerceptionModule
from ..perception.trackers import load_calibration
from ..placement.module import PlacementModule
from ..visualization.hud import LivePreviewWindow, render_preview_frame
from .path_planner import VoxelPathPlanner
from .state_machine import InterceptPlanner, InterceptState


@dataclass
class RunnerReport:
    """Execution summary returned by `ManipulationPipeline.run()` / `DynamicGraspRunner.run()`."""

    mode: str
    tracker_type: str
    final_state: str
    total_control_steps: int
    vision_frames: int
    tracker_hits: int
    avg_qp_ms: float
    max_joint_vel_rad_s: float
    min_obstacle_clearance_m: float
    safe_home_executed: bool
    safe_home_steps: int
    stopped_by_signal: bool
    exception_caught: Optional[str] = None
    grasp_caught: Optional[bool] = None
    anygrasp_used: bool = False
    place_completed: bool = False
    cycles_completed: int = 0
    path_replans: int = 0
    path_detours: int = 0


class DynamicGraspRunner:
    """Modular plug-and-play manipulation pipeline with brakeless drop-proof safe_home.

    Also exported as `ManipulationPipeline`. All core capabilities (`perception`,
    `avoidance`, `grasping`, `placement`) are first-class pluggable modules that can
    be toggled or injected independently.
    """

    def __init__(
        self,
        cfg: ProjectConfig,
        mode: str = "dry-run",
        tracker_type: str = "aruco",
        robot: Optional[RobotInterface] = None,
        max_duration_s: float = 12.0,
        step_hook: Optional[Callable[[int], None]] = None,
        hold_only: bool = False,
        verbose: Optional[bool] = None,
        recover_on_abort: Optional[bool] = None,
        target_classes: Optional[List[str]] = None,
        show_window: Optional[bool] = None,
        use_anygrasp: Optional[bool] = None,
        anygrasp_infer_fn: Optional[Callable[..., Any]] = None,
        container_classes: Optional[List[str]] = None,
        place_xyz: Optional[Sequence[float]] = None,
        continuous_loop: bool = False,
        *,
        enable_avoidance: bool = True,
        enable_path_planner: Optional[bool] = None,
        perception_module: Optional[PerceptionModule] = None,
        avoidance_module: Optional[ObstacleAvoidanceModule] = None,
        grasping_module: Optional[GraspingModule] = None,
        placement_module: Optional[PlacementModule] = None,
        path_planner: Optional[VoxelPathPlanner] = None,
    ) -> None:
        self.cfg = cfg
        self.mode = mode.lower().strip()
        self.tracker_type = tracker_type.lower().strip()
        self.max_duration_s = float(max_duration_s)
        self._step_hook = step_hook
        self.hold_only = bool(hold_only)
        self.verbose = (self.mode == "real") if verbose is None else bool(verbose)
        self.recover_on_abort = (
            (self.mode == "real") if recover_on_abort is None else bool(recover_on_abort)
        )
        self.show_window = (self.mode == "real") if show_window is None else bool(show_window)
        if use_anygrasp is not None:
            self.use_anygrasp = bool(use_anygrasp)
        elif anygrasp_infer_fn is not None:
            self.use_anygrasp = True
        else:
            self.use_anygrasp = bool(cfg.anygrasp.enabled) and (self.mode == "real")
        self._anygrasp_infer_fn = anygrasp_infer_fn
        self.container_classes: Optional[List[str]] = (
            [c.strip() for c in container_classes if c.strip()] if container_classes else None
        )
        self.place_xyz: Optional[Tuple[float, ...]] = (
            tuple(float(v) for v in place_xyz) if place_xyz is not None else None
        )
        self.continuous_loop: bool = bool(continuous_loop)
        self.enable_avoidance: bool = bool(enable_avoidance)
        self.enable_path_planner: bool = (
            bool(cfg.path_planner.enabled) and self.enable_avoidance
            if enable_path_planner is None
            else (bool(enable_path_planner) and self.enable_avoidance)
        )

        # Shared calibration & URDF kinematics
        self.calib = load_calibration(cfg.camera.intrinsics_path, cfg.camera.hand_eye_path)
        self._T_hand_eye_comp = np.eye(4, dtype=np.float64)
        if self.mode == "real":
            self._T_hand_eye_comp[:3, 3] = np.asarray(
                cfg.camera.hand_eye_compensation_m, dtype=np.float64
            ).reshape(3)
        self.kin = ArmKinematics(
            urdf_path=cfg.robot.urdf_path,
            ee_frame=cfg.robot.ee_frame,
            arm_dof=cfg.robot.arm_dof,
            control_points=cfg.cbf_qp.control_points,
            q_lower=cfg.robot.q_lower,
            q_upper=cfg.robot.q_upper,
        )

        # Plug-in Module 1: Obstacle Avoidance & CBF-QP Safety Shield
        self.avoidance: ObstacleAvoidanceModule = (
            avoidance_module
            if avoidance_module is not None
            else ObstacleAvoidanceModule.from_config(
                cfg,
                self.kin,
                enabled=self.enable_avoidance,
                enable_near_lens_guard=(self.mode == "real"),
            )
        )

        # Plug-in Module 2: Perception & SE(3) EKF Prediction
        self.perception: PerceptionModule = (
            perception_module
            if perception_module is not None
            else PerceptionModule.from_config(
                cfg,
                self.calib,
                tracker_type=self.tracker_type,
                target_classes=target_classes,
                container_classes=self.container_classes,
                use_async_worker=(self.mode == "real" and self.tracker_type == "foundationpose"),
            )
        )

        # Plug-in Module 3: Dynamic 6D Grasping (AnyGrasp + Depth Fusion + Force-Close Guard)
        self.grasping: GraspingModule = (
            grasping_module
            if grasping_module is not None
            else GraspingModule.from_config(
                cfg,
                self.kin,
                tracker_type=self.tracker_type,
                enabled=self.use_anygrasp,
                infer_fn=self._anygrasp_infer_fn,
                verbose=self.verbose,
            )
        )

        # Plug-in Module 4: Placement & Visual Container Localization
        self.placement: PlacementModule = (
            placement_module
            if placement_module is not None
            else PlacementModule.from_config(
                cfg,
                self.kin,
                container_classes=self.container_classes,
                place_xyz=self.place_xyz,
                verbose=self.verbose,
            )
        )
        self.place_mode: bool = self.placement.enabled

        # Plug-in Module 5: Predictive Intercept / Pick-and-Place State Machine
        self.planner = InterceptPlanner(
            cfg.intercept, cfg.robot, enable_prediction=True, place_cfg=cfg.place
        )

        # Plug-in Module 6: Upper-Layer 3D Voxel A* Collision-Free Path Planner
        self.path_planner: VoxelPathPlanner = (
            path_planner
            if path_planner is not None
            else VoxelPathPlanner.from_config(
                cfg, self.kin, enabled=self.enable_path_planner
            )
        )

        # Direct attribute aliases for clean backward compatibility
        self.ekf = self.perception.ekf
        self.tracker = self.perception.tracker
        self.obs_proc = self.avoidance.obs_proc
        self.cbf_ctrl = self.avoidance.cbf_ctrl

        # Hardware / Mock Robot Interface
        if robot is not None:
            self.robot = robot
        elif self.mode == "real":
            self.robot = RebotArmAdapter(cfg)
        elif self.mode == "dry-run":
            self.robot = MockRebotArm(cfg)
        else:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'real' or 'dry-run'")

        self._stop_event = threading.Event()
        self._stopped_by_signal = False
        self._camera: Any = None

    def request_stop(self) -> None:
        self._stop_event.set()

    def _cam_pose_from_ee(self, T_ee: np.ndarray) -> np.ndarray:
        """Compute base-frame camera pose with real-mode empirical hand-eye compensation."""
        return self._T_hand_eye_comp @ T_ee @ self.calib.T_cam2tcp

    def _open_camera(self) -> None:
        self._camera = open_camera(self.cfg, self.calib, mode=self.mode)

    def _close_camera(self) -> None:
        if self._camera is not None:
            try:
                self._camera.close()
            finally:
                self._camera = None

    def _reset_cycle_modules(self, *, clear_static_memory: bool = False) -> None:
        """Cleanly reset all stateful skill modules between cycles or after recovery."""
        self.robot.set_gripper_position_mode(self.cfg.robot.gripper_open_rad)
        self.planner.reset()
        self.perception.reset()
        self.grasping.reset()
        self.placement.reset_cycle()
        # Manual [R] reset clears static memory cleanly; auto --loop / abort keeps memory during return
        self.path_planner.reset(clear_static_memory=clear_static_memory)

    def _phase_velocity_profile(
        self,
        state: InterceptState,
        p_ee: np.ndarray,
        p_goal: np.ndarray,
        is_detour: bool,
    ) -> Tuple[float, float]:
        """Compute phase-aware `(max_joint_vel_rad_s, rate_limit_rad_s2)`.

        - Long transit / detour phases (`TRACK_APPROACH` far from pregrasp, `RETREAT`,
          `PLACE_APPROACH`, `PLACE_RETRACT`, `DONE`, `SEARCH`) use the full configured
          `max_joint_vel_rad_s` (and responsive `transit_rate_limit_rad_s2` when > 0.45 rad/s).
        - Close-contact precision phases (`VELOCITY_MATCH`, `GRASP_CLOSE`, `PLACE_DESCEND`,
          `PLACE_RELEASE`) automatically taper down to `precision_joint_vel_rad_s` (<= 0.42 rad/s
          for grasping, <= 0.48 rad/s for box descent) with gentle `precision_rate_limit_rad_s2`.
        - Never exceeds `cfg.robot.max_joint_vel_rad_s` (respects low `--max-vel` strictly).
        """
        v_transit = min(
            float(self.cfg.robot.max_joint_vel_rad_s),
            float(self.cfg.robot.hard_max_joint_vel_rad_s),
            1.00,
        )
        v_prec = min(v_transit, float(self.cfg.robot.precision_joint_vel_rad_s))
        v_place_desc = min(v_transit, max(v_prec, 0.48))

        a_prec = float(self.cfg.robot.precision_rate_limit_rad_s2)
        a_trans_cfg = max(a_prec, float(self.cfg.robot.transit_rate_limit_rad_s2))
        # Smoothly blend accel limit between 0.45 and 0.65 rad/s so slow runs stay gentle and fast runs stay snappy
        a_alpha = float(np.clip((v_transit - 0.45) / 0.20, 0.0, 1.0))
        a_transit = a_prec + a_alpha * (a_trans_cfg - a_prec)

        if state in (InterceptState.VELOCITY_MATCH, InterceptState.GRASP_CLOSE):
            return v_prec, a_prec
        if state in (InterceptState.PLACE_DESCEND, InterceptState.PLACE_RELEASE):
            return v_place_desc, a_prec

        dist = float(np.linalg.norm(p_goal - p_ee))
        if state == InterceptState.TRACK_APPROACH and (not is_detour) and dist < 0.09:
            # Smoothly decelerate in final 9 cm approaching pregrasp while keeping J6 wrist align crisp
            t = float(np.clip((dist - 0.03) / 0.06, 0.0, 1.0))
            v_pre_align = min(v_transit, max(v_prec, 0.50))
            return v_pre_align + t * (v_transit - v_pre_align), a_prec + t * (a_transit - a_prec)
        if state == InterceptState.PLACE_APPROACH and (not is_detour) and dist < 0.10:
            # Gentle deceleration entering pre-place to prevent held-toy swing before descent
            t = float(np.clip((dist - 0.03) / 0.07, 0.0, 1.0))
            v_near_pl = min(v_transit, max(v_place_desc, 0.50))
            return v_near_pl + t * (v_transit - v_near_pl), a_prec + t * (a_transit - a_prec)

        return v_transit, a_transit

    def run(self, install_signal_handlers: bool = True, fast_dry_run: bool = True) -> RunnerReport:
        """Execute full connect -> ready -> modular CBF-QP loop -> safe_home -> disconnect."""
        self._stop_event.clear()
        self._stopped_by_signal = False
        prev_sigint = None
        prev_sigterm = None

        def _sig_handler(_signum: int, _frame: Any) -> None:
            self._stopped_by_signal = True
            self._stop_event.set()

        can_install_signals = (
            install_signal_handlers and threading.current_thread() is threading.main_thread()
        )
        if can_install_signals:
            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _sig_handler)
            signal.signal(signal.SIGTERM, _sig_handler)

        safe_home_executed = False
        safe_home_steps = 0
        exception_caught: Optional[str] = None
        grasp_caught: Optional[bool] = None
        place_completed = False
        cycles_completed = 0
        total_steps = 0
        vision_frames = 0
        qp_times: List[float] = []
        max_joint_vel = 0.0
        min_obs_clr = float("inf")
        robot_connected = False
        grabber: Optional[CameraGrabber] = None
        preview: Optional[LivePreviewWindow] = None

        is_fast_dry = self.mode == "dry-run" and fast_dry_run
        sleep_fn = (lambda _dt: None) if is_fast_dry else time.sleep
        dt = 1.0 / self.cfg.robot.control_rate_hz
        vision_stride = max(1, int(round(self.cfg.robot.control_rate_hz / self.cfg.camera.fps)))
        min_table_z_m = float(
            self.cfg.obstacle_field.table_z_m + self.cfg.cbf_qp.table_safety_margin_m
        )

        try:
            # 1. Pre-energize verification & plugin startup
            self.placement.verify_fixed_plan()
            self.grasping.start()
            if self.path_planner.enabled and not is_fast_dry:
                self.path_planner.start_async()
            self.robot.connect()
            robot_connected = True
            self._open_camera()
            if self.mode == "real":
                grabber = CameraGrabber(self._camera)
                grabber.start()
                self.perception.start()
            if self.show_window:
                win_tag = "Pick-and-Place" if self.place_mode else "Dynamic 6D CBF-QP"
                preview = LivePreviewWindow(
                    title=f"B601-RS {win_tag} ({self.tracker_type})"
                )
                preview.start()

            # 2. Smooth cosine-ramp from current/park pose to observation ready_q
            q_init = self.robot.get_arm_positions()
            if self.verbose:
                comp_mm = self._T_hand_eye_comp[:3, 3] * 1000.0
                pp_lbl = (
                    "ON(async)"
                    if (self.path_planner.enabled and self.path_planner.is_async_running)
                    else ("ON" if self.path_planner.enabled else "OFF")
                )
                prec_v = min(
                    float(self.cfg.robot.max_joint_vel_rad_s),
                    float(self.cfg.robot.precision_joint_vel_rad_s),
                )
                print(
                    f"[DynamicGraspRunner] Phase: Lifting to ready_q "
                    f"(from q_init={np.round(q_init, 3)} -> ready_q={np.round(self.cfg.robot.ready_q, 3)}, "
                    f"hand_eye_comp={np.round(comp_mm, 1)}mm, "
                    f"vel={self.cfg.robot.max_joint_vel_rad_s:.2f}/prec={prec_v:.2f}rad/s, "
                    f"avoidance={'ON' if self.avoidance.enabled else 'OFF'}, "
                    f"path_planner={pp_lbl}, "
                    f"anygrasp={self.grasping.label_for_banner}, "
                    f"place={'ON' if self.placement.enabled else 'OFF'})"
                )
            ready_traj = generate_cosine_ramp(
                q_init,
                self.cfg.robot.ready_q,
                max_vel_rad_s=self.cfg.robot.safe_home_vel_rad_s,
                rate_hz=self.cfg.robot.control_rate_hz,
            )
            lift_cam_seq = 0
            for lift_idx, q_wp in enumerate(ready_traj):
                if preview is not None and preview.stop_requested:
                    self._stopped_by_signal = True
                    self._stop_event.set()
                if self._stop_event.is_set():
                    break
                self.robot.set_targets(q_wp, self.cfg.robot.gripper_open_rad)
                if preview is not None and preview.active and grabber is not None and (lift_idx % 3 == 0):
                    new_seq, c_lift, d_lift = grabber.get_latest(lift_cam_seq)
                    if new_seq > lift_cam_seq and c_lift is not None:
                        lift_cam_seq = new_seq
                        T_ee_lift = self.kin.get_ee_pose(self.robot.get_arm_positions())
                        T_cam_lift = self._cam_pose_from_ee(T_ee_lift)
                        frame_vis = render_preview_frame(
                            c_lift,
                            d_lift,
                            self.calib.K,
                            T_cam_lift,
                            state="LIFTING",
                            tracker_type=self.tracker_type,
                            anygrasp_status=self.grasping.status_text,
                            gripper_status=self.robot.gripper_state_label(),
                            ee_z_m=float(T_ee_lift[2, 3]),
                            fps=preview.fps,
                            depth_min_m=self.cfg.camera.depth_min_m,
                            show_depth_pip=preview.show_depth_pip,
                        )
                        preview.update(frame_vis)
                sleep_fn(dt)

            # 3. Main 100 Hz control + 30 Hz perception loop
            T_ready = self.kin.get_ee_pose(self.cfg.robot.ready_q)
            q_cmd = ready_traj[-1].copy()
            dq_prev = np.zeros(self.cfg.robot.arm_dof, dtype=np.float64)
            max_steps = int(round(self.max_duration_s / dt))
            last_cam_seq = lift_cam_seq
            last_log_t = -1.0
            last_qp_ms = 0.0
            last_p_pred: Optional[np.ndarray] = None
            last_cmd_reason = ""
            last_path_waypoints: Optional[np.ndarray] = None
            last_path_subgoal: Optional[np.ndarray] = None
            last_detour_announced = False
            done_announced = False
            reset_wait_ready = False
            reset_start_t = -1e9
            recovery_wait_clean = False
            recovery_clean_streak = 0
            recovery_clear_start_t = -1e9
            last_known_target_xy: Optional[np.ndarray] = None
            last_known_top_z = 0.08
            abort_lift_mask_p: Optional[np.ndarray] = None
            abort_lift_mask_r: Optional[float] = None
            abort_lift_mask_top_z: Optional[float] = None
            abort_lift_mask_until_t = -1e9
            target_corridor_clear = True
            near_lens_occluded = False
            near_lens_reason = ""

            if self.verbose and not self._stop_event.is_set():
                phase_name = (
                    "Holding at ready_q (hold_only)"
                    if self.hold_only
                    else "Tracking & CBF-QP Control"
                )
                print(f"[DynamicGraspRunner] Phase: {phase_name}")

            t_start = time.monotonic()
            t_prev = 0.0
            next_tick = t_start
            step = 0

            while True:
                if preview is not None and preview.stop_requested:
                    self._stopped_by_signal = True
                    self._stop_event.set()
                if self._stop_event.is_set():
                    break
                if preview is not None:
                    if preview.consume_replan_request():
                        self.grasping.request_replan()
                        if self.verbose:
                            print("[DynamicGraspRunner] [G] Requested fresh AnyGrasp 6D re-plan")
                    if preview.consume_reset_request():
                        if self.verbose:
                            print(
                                "[DynamicGraspRunner] [R] Releasing gripper & returning to ready_q before next pick"
                            )
                        self._reset_cycle_modules(clear_static_memory=True)
                        done_announced = False
                        reset_wait_ready = True
                        reset_start_t = t_prev
                        recovery_wait_clean = False
                        recovery_clean_streak = 0

                if is_fast_dry:
                    if step >= max_steps:
                        break
                    t_sim = step * dt
                    dt_step = dt
                else:
                    t_sim = time.monotonic() - t_start
                    if self.max_duration_s > 0.0 and t_sim >= self.max_duration_s:
                        break
                    dt_step = dt if step == 0 else float(np.clip(t_sim - t_prev, 0.002, 0.04))
                    t_prev = t_sim

                if self._step_hook is not None:
                    self._step_hook(step)

                q_curr = self.robot.get_arm_positions()
                T_ee, J_ee = self.kin.get_ee_pose_and_jacobian(q_curr)
                v_ee = J_ee[:3, :] @ dq_prev
                T_cam2base = self._cam_pose_from_ee(T_ee)

                self.perception.predict_ekf(t_sim)
                self.grasping.poll_plan()

                # Non-blocking frame acquisition
                color_bgr = None
                depth_mm = None
                if grabber is not None:
                    new_seq, color_bgr, depth_mm = grabber.get_latest(last_cam_seq)
                    if new_seq > last_cam_seq and color_bgr is not None and depth_mm is not None:
                        last_cam_seq = new_seq
                        vision_frames += 1
                elif step % vision_stride == 0:
                    vision_frames += 1
                    color_bgr, depth_mm, _ = self._camera.render_frame(T_cam2base, t_sim)

                if reset_wait_ready:
                    q_ready_err = float(np.max(np.abs(q_curr - self.cfg.robot.ready_q)))
                    dq_reset_settle = float(np.max(np.abs(dq_prev)))
                    if (
                        (q_ready_err <= 0.12 and dq_reset_settle <= 0.15)
                        or (t_sim - reset_start_t) >= 3.2
                    ):
                        reset_wait_ready = False
                        if self.perception._async_worker is not None:
                            self.perception._async_worker.poll()

                # --- 30 Hz Perception + Avoidance + Grasp/Place Planning ---
                if color_bgr is not None and depth_mm is not None:
                    dq_max_prev = float(np.max(np.abs(dq_prev)))
                    detour_now = self.path_planner.is_detour_active
                    in_place_phase = self.placement.is_in_place_phase(self.planner.state)
                    skip_tracking = (
                        reset_wait_ready
                        or recovery_wait_clean
                        or in_place_phase
                        or self.planner.state in (InterceptState.RETREAT, InterceptState.DONE)
                    )
                    t_res = self.perception.update_frame(
                        color_bgr,
                        depth_mm,
                        T_cam2base,
                        float(T_ee[2, 3]),
                        t_sim,
                        corridor_clear=target_corridor_clear,
                        skip_tracking=skip_tracking,
                        arm_dq_max=dq_max_prev,
                        detour_active=detour_now,
                    )

                    # Visual container localization via PlacementModule:
                    # Lock container cleanly from overhead SEARCH; never let an obstacle misdetected as
                    # 'box' during sideways TRACK_APPROACH detour overwrite the already-locked container!
                    tgt_for_sep = self.ekf.get_state().p if self.ekf.initialized else None
                    self.placement.update_from_detection(
                        t_res,
                        depth_mm,
                        self.calib.K,
                        T_cam2base,
                        float(T_ee[2, 3]),
                        target_pos_base=tgt_for_sep,
                        corridor_clear=target_corridor_clear,
                        allow_update_state=(
                            not skip_tracking
                            and (
                                self.hold_only
                                or self.planner.state == InterceptState.SEARCH
                                or self.placement.active_plan is None
                            )
                        ),
                        arm_dq_max=dq_max_prev,
                    )

                    # Obstacle Avoidance Module update (depth field + near-lens + corridor check)
                    target_mask_p = self.ekf.get_state().p if self.ekf.initialized else None
                    eff_target_radius_m = self.grasping.effective_target_mask_radius(
                        self.ekf, self.perception.dyn_target_radius_m
                    )
                    place_cyl = self.placement.get_place_mask_cylinder() if in_place_phase else None
                    if place_cyl is not None:
                        obs_p, obs_r, obs_top = place_cyl
                        # During PLACE_RELEASE / PLACE_RETRACT the just-dropped object sits inside the
                        # box up to ~6 cm above rim_z; mask it cleanly so jaws retract without false graze!
                        if self.planner.state in (
                            InterceptState.PLACE_RELEASE,
                            InterceptState.PLACE_RETRACT,
                        ):
                            obs_top = float(obs_top) + 0.060
                        cor_p, cor_floor, cor_rad, cor_top = (
                            obs_p,
                            obs_top,
                            max(0.12, obs_r + 0.02),
                            None,
                        )
                        cor_exclude = None
                    else:
                        if (
                            target_mask_p is None
                            and abort_lift_mask_p is not None
                            and t_sim <= abort_lift_mask_until_t
                            and float(T_ee[2, 3]) < 0.14
                        ):
                            # Brief post-abort lift-off mask so the toy between the open fingers
                            # does not register as a -16 mm collision while retreating upward!
                            obs_p = abort_lift_mask_p
                            obs_r = abort_lift_mask_r
                            obs_top = abort_lift_mask_top_z
                        else:
                            if float(T_ee[2, 3]) >= 0.14 or t_sim > abort_lift_mask_until_t:
                                abort_lift_mask_p = None
                            obs_p = target_mask_p
                            obs_r = eff_target_radius_m
                            obs_top = self.perception.dyn_target_top_z_m
                        cor_p = target_mask_p
                        cor_floor = self.cfg.obstacle_field.table_z_m
                        cor_rad = (
                            float(np.clip(eff_target_radius_m + 0.025, 0.095, 0.125))
                            if eff_target_radius_m is not None
                            else 0.11
                        )
                        cor_top = self.perception.dyn_target_top_z_m
                        cor_exclude = self.placement.get_corridor_exclusion()

                    check_rgb_now = (
                        (not self.hold_only)
                        and (
                            self.planner.state
                            in (InterceptState.VELOCITY_MATCH, InterceptState.GRASP_CLOSE)
                        )
                        and (float(T_ee[2, 3]) < 0.145)
                    )
                    # Suppress near-lens virtual blackout while holding, releasing into box, or
                    # climbing out of a low post-abort SEARCH retreat near an obstacle/tabletop
                    suppress_near_lens = (
                        self.robot.is_holding()
                        or (self.planner.state == InterceptState.PLACE_RELEASE)
                        or (
                            self.planner.state == InterceptState.SEARCH
                            and float(T_ee[2, 3]) < 0.185
                        )
                    )
                    # Estimate tracked/grasped object 3D dimensions [wx, wy, hz] for dynamic payload clearance
                    held_obj_size_m = None
                    if self.perception.last_obb_extents_m is not None:
                        held_obj_size_m = np.asarray(
                            self.perception.last_obb_extents_m, dtype=np.float64
                        ).reshape(3)
                    elif self.perception.dyn_target_radius_m is not None:
                        w_est = float(np.clip(2.0 * float(self.perception.dyn_target_radius_m), 0.04, 0.14))
                        h_est = (
                            float(
                                np.clip(
                                    float(self.perception.dyn_target_top_z_m)
                                    - float(self.cfg.obstacle_field.table_z_m),
                                    0.04,
                                    0.14,
                                )
                            )
                            if self.perception.dyn_target_top_z_m is not None
                            else 0.085
                        )
                        held_obj_size_m = np.array([w_est, w_est, h_est], dtype=np.float64)

                    # Dynamic held-payload CBF sphere during PLACE_APPROACH transit (inactive during box descend)
                    payload_cp_sphere = None
                    if self.robot.is_holding() and self.planner.state == InterceptState.PLACE_APPROACH:
                        hang_z, pay_r = self.path_planner._held_payload_geometry(held_obj_size_m)
                        payload_cp_sphere = (
                            T_ee[:3, 3] + np.array([0.0, 0.0, -hang_z], dtype=np.float64),
                            pay_r,
                        )

                    rem_excl_cyls: List[Tuple[np.ndarray, float, float]] = []
                    pl_excl_now = self.placement.get_corridor_exclusion()
                    if pl_excl_now is not None:
                        rem_excl_cyls.append(
                            (pl_excl_now[0], float(pl_excl_now[1]) + 0.015, float(pl_excl_now[2]) + 0.020)
                        )
                    if obs_p is not None and not self.robot.is_holding() and not in_place_phase:
                        r_ex_t = (
                            float(obs_r)
                            if obs_r is not None
                            else float(self.cfg.obstacle_field.target_mask_radius_m)
                        )
                        top_ex_t = (
                            max(float(obs_p[2]) + 0.036, float(obs_top) + 0.022)
                            if obs_top is not None
                            else float(obs_p[2]) + 0.036
                        )
                        rem_excl_cyls.append((obs_p[:2], r_ex_t, top_ex_t))

                    rem_static_pts = (
                        self.path_planner.get_static_memory_points(
                            timestamp_s=t_sim,
                            extrude_step_m=0.04,
                            z_floor_m=float(self.cfg.obstacle_field.table_z_m) + 0.035,
                            exclude_cylinders=(rem_excl_cyls if rem_excl_cyls else None),
                        )
                        if self.path_planner.enabled
                        else None
                    )
                    av_state = self.avoidance.update_from_depth(
                        depth_mm,
                        self.calib.K,
                        T_cam2base,
                        q_curr,
                        t_sim,
                        color_bgr=color_bgr,
                        T_ee=T_ee,
                        target_pos_base=obs_p,
                        target_radius_m=obs_r,
                        target_top_z_m=obs_top,
                        corridor_pos_base=cor_p,
                        corridor_floor_z_m=cor_floor,
                        corridor_radius_m=cor_rad,
                        corridor_top_z_m=cor_top,
                        corridor_exclude=cor_exclude,
                        is_holding=self.robot.is_holding(),
                        suppress_near_lens=suppress_near_lens,
                        check_rgb_motion=check_rgb_now,
                        remembered_static_points_base=rem_static_pts,
                        payload_control_sphere=payload_cp_sphere,
                    )
                    target_corridor_clear = av_state.corridor_clear
                    near_lens_occluded = av_state.near_lens_occluded
                    near_lens_reason = av_state.near_lens_reason
                    latest_obs = av_state.obs_query

                    # Upper-layer 3D Voxel A* Path Planner: update ray-carved static map & 3D ObstacleBoxes
                    if self.path_planner.enabled:
                        pp_tgt_excl = None
                        if target_mask_p is not None and not self.robot.is_holding():
                            r_t_pp = (
                                float(eff_target_radius_m)
                                if eff_target_radius_m is not None
                                else float(self.cfg.obstacle_field.target_mask_radius_m)
                            )
                            top_t_pp = (
                                max(
                                    float(target_mask_p[2]) + 0.036,
                                    float(self.perception.dyn_target_top_z_m) + 0.022,
                                )
                                if self.perception.dyn_target_top_z_m is not None
                                else float(target_mask_p[2]) + 0.036
                            )
                            pp_tgt_excl = (target_mask_p, r_t_pp, top_t_pp)
                        pp_held = None
                        if self.robot.is_holding():
                            p_ee_pp = T_ee[:3, 3]
                            tx_pp = T_ee[:3, 0]
                            pp_held = [
                                (p_ee_pp, 0.095),
                                (p_ee_pp + tx_pp * 0.045, 0.115),
                                (p_ee_pp + np.array([0.0, 0.0, -0.060], dtype=np.float64), 0.095),
                            ]
                        pp_live_pts = (
                            None
                            if latest_obs is None
                            else (
                                latest_obs.live_obstacle_points_base
                                if latest_obs.live_obstacle_points_base is not None
                                else latest_obs.obstacle_points_base
                            )
                        )
                        pp_live_vels = (
                            None
                            if latest_obs is None
                            else (
                                latest_obs.live_obstacle_velocities_base
                                if latest_obs.live_obstacle_velocities_base is not None
                                else latest_obs.obstacle_velocities_base
                            )
                        )
                        # Only persist into 25 s static memory while empty-handed & actively tracking:
                        # NEVER during SEARCH/abort recovery, DONE idle, or while carrying a dangling toy
                        # (prevents held-toy fringes or far-edge desk clutter from painting phantom pillars!)
                        pp_allow_persist = (
                            (not reset_wait_ready)
                            and (not recovery_wait_clean)
                            and (not self.robot.is_holding())
                            and (self.planner.state != InterceptState.DONE)
                            and self.ekf.initialized
                        )
                        self.path_planner.update_obstacles(
                            pp_live_pts,
                            pp_live_vels,
                            timestamp_s=t_sim,
                            p_ee=T_ee[:3, 3],
                            cam_pos_base=T_cam2base[:3, 3],
                            is_holding=self.robot.is_holding(),
                            held_object_size_m=held_obj_size_m,
                            allow_persist=pp_allow_persist,
                            min_persist_hits=(3 if self.mode == "real" else 1),
                            carve_depth_info=(
                                depth_mm,
                                self.calib.K,
                                T_cam2base,
                                min(float(self.cfg.camera.depth_min_m), 0.095),
                            ),
                            target_exclude=pp_tgt_excl,
                            container_exclude=self.placement.get_corridor_exclusion(),
                            held_sphere=pp_held,
                        )

                    # Post-abort clean-scene verification before re-acquiring target:
                    # Wait until arm is actually centered back at overhead ready_q (J1/J6 aligned &
                    # settled) so oblique mid-flight frames NEVER mis-lock an obstacle as 'box'/'toy'!
                    if recovery_wait_clean:
                        j1_err = abs(float(q_curr[0] - self.cfg.robot.ready_q[0]))
                        j6_err = abs(float(q_curr[5] - self.cfg.robot.ready_q[5]))
                        dq_settle = float(np.max(np.abs(dq_prev)))
                        overhead_ready = (
                            (float(T_ee[2, 3]) >= 0.185)
                            and (j1_err <= 0.15)
                            and (j6_err <= 0.25)
                            and (dq_settle <= 0.20)
                        )
                        hand_clr_ok = bool(target_corridor_clear and (not near_lens_occluded))
                        high_hand_over_prev = False
                        if (
                            last_known_target_xy is not None
                            and latest_obs is not None
                            and latest_obs.obstacle_points_base.shape[0] > 0
                        ):
                            pts_o = latest_obs.obstacle_points_base
                            if cor_exclude is not None:
                                ex_xy, ex_r, ex_top_z = cor_exclude
                                ex_d2 = np.sum((pts_o[:, :2] - ex_xy[None, :]) ** 2, axis=1)
                                pts_o = pts_o[~((ex_d2 <= ex_r * ex_r) & (pts_o[:, 2] <= ex_top_z))]
                            if pts_o.shape[0] > 0:
                                d2_prev = np.sum(
                                    (pts_o[:, :2] - last_known_target_xy[None, :]) ** 2, axis=1
                                )
                                high_hand_over_prev = bool(
                                    np.any(
                                        (d2_prev <= 0.11**2)
                                        & (pts_o[:, 2] >= (last_known_top_z + 0.035))
                                    )
                                )
                        if hand_clr_ok and recovery_clear_start_t < 0.0:
                            recovery_clear_start_t = t_sim
                        elif not hand_clr_ok:
                            recovery_clear_start_t = -1e9
                        high_hand_ok = (not high_hand_over_prev) or (
                            recovery_clear_start_t >= 0.0
                            and (t_sim - recovery_clear_start_t) >= 2.5
                        )
                        if overhead_ready and hand_clr_ok and high_hand_ok:
                            recovery_clean_streak += 1
                            if recovery_clean_streak >= 4:
                                recovery_wait_clean = False
                                recovery_clean_streak = 0
                                recovery_clear_start_t = -1e9
                        else:
                            recovery_clean_streak = 0

                    # GraspingModule: verified hand-free depth ring + background AnyGrasp planning
                    self.grasping.record_corridor_frame(
                        T_cam2base,
                        depth_mm,
                        corridor_clear=target_corridor_clear,
                        allow_accumulate=not (reset_wait_ready or recovery_wait_clean),
                    )
                    can_plan_state = self.hold_only or self.planner.state in (
                        InterceptState.SEARCH,
                        InterceptState.TRACK_APPROACH,
                    )
                    ag_obs_pts = (
                        self.path_planner.get_grasp_obstacle_points(
                            z_floor_m=float(self.cfg.obstacle_field.table_z_m) + 0.035,
                            target_exclude=pp_tgt_excl if self.path_planner.enabled else None,
                        )
                        if self.path_planner.enabled
                        else None
                    )
                    if ag_obs_pts is None and latest_obs is not None and latest_obs.obstacle_points_base.shape[0] > 0:
                        ag_obs_pts = latest_obs.obstacle_points_base
                    self.grasping.maybe_plan(
                        depth_mm,
                        self.calib.K,
                        T_cam2base,
                        q_curr,
                        self.ekf,
                        t_sim,
                        mask_u8=self.perception.get_best_mask(t_res),
                        dyn_target_top_z_m=self.perception.dyn_target_top_z_m,
                        obstacle_points_base=ag_obs_pts,
                        corridor_clear=target_corridor_clear,
                        can_plan_state=can_plan_state,
                        blocked=(reset_wait_ready or recovery_wait_clean),
                        sync_fast_dry=is_fast_dry,
                        detour_active=detour_now,
                        ee_z_m=float(T_ee[2, 3]),
                    )

                # --- 100 Hz Control & CBF-QP Safety Execution ---
                obs_clr = self.avoidance.current_clearance_m()
                min_obs_clr = min(min_obs_clr, obs_clr)

                if self.hold_only:
                    q_cmd = ready_traj[-1].copy()
                    dq_safe = np.zeros(self.cfg.robot.arm_dof, dtype=np.float64)
                    self.robot.set_targets(q_cmd, self.cfg.robot.gripper_open_rad, dq_arm=dq_safe)
                else:
                    corridor_safe_for_planner = self.avoidance.current_corridor_safe(t_sim)
                    # Early GRASP_CLOSE hand-intrusion safety guard (via GraspingModule)
                    intruded_gc, why_gc = self.grasping.check_early_grasp_close_intrusion(
                        self.planner.state,
                        is_holding=self.robot.is_holding(),
                        gripper_state_label=self.robot.gripper_state_label(),
                        near_lens_occluded=near_lens_occluded,
                        near_lens_reason=near_lens_reason,
                        latest_obs=self.avoidance.latest_obs,
                        obs_clr=obs_clr,
                        target_mask_p=(self.ekf.get_state().p if self.ekf.initialized else None),
                        dyn_target_top_z_m=self.perception.dyn_target_top_z_m,
                        container_exclude=self.placement.get_corridor_exclusion(),
                    )
                    if intruded_gc:
                        open_abort = (
                            float(self.grasping.active_plan.gripper_open_rad)
                            if self.grasping.active_plan is not None
                            else float(self.cfg.robot.gripper_open_rad)
                        )
                        self.robot.set_gripper_position_mode(open_abort)
                        self.planner.state = InterceptState.TRACK_APPROACH
                        self.planner._grasp_close_start = None
                        self.grasping.force_grasp_started = False
                        self.avoidance.mark_intrusion(t_sim)
                        corridor_safe_for_planner = False
                        if self.verbose:
                            print(
                                f"[DynamicGraspRunner] Hand intruded during early GRASP_CLOSE ({why_gc}); "
                                "reopening gripper & backing off to pregrasp!"
                            )

                    hold_for_ag = self.grasping.should_hold_for_plan(
                        self.planner.state,
                        dt_step,
                        corridor_clear=target_corridor_clear,
                        recovery_wait_clean=recovery_wait_clean,
                    )
                    hold_for_place = self.placement.should_hold_for_container(
                        self.planner.state, self.ekf
                    )
                    grasp_done_flag = (
                        self.robot.is_grasp_done() if self.grasping.force_grasp_started else None
                    )
                    is_holding_flag = (
                        self.robot.is_holding()
                        if (self.grasping.force_grasp_started and self.robot.is_grasp_done() is not None)
                        else None
                    )
                    in_place_ctrl = self.placement.is_in_place_phase(self.planner.state)
                    planner_obs_clr = self.avoidance.planner_clearance_m(
                        exclude_cylinder=(
                            None if in_place_ctrl else self.placement.get_corridor_exclusion()
                        )
                    )
                    cmd = self.planner.step(
                        now_s=t_sim,
                        T_ee=T_ee,
                        v_ee=v_ee,
                        ekf=self.ekf,
                        min_obstacle_clearance_m=planner_obs_clr,
                        T_ready=T_ready,
                        grasp_plan=self.grasping.active_plan,
                        hold_at_pregrasp=(hold_for_ag or hold_for_place),
                        gripper_grasp_done=grasp_done_flag,
                        min_grasp_z_m=min_table_z_m,
                        target_corridor_clear=corridor_safe_for_planner,
                        place_plan=(self.placement.active_plan if self.place_mode else None),
                        is_holding_object=is_holding_flag,
                        detour_active=self.path_planner.is_detour_active,
                    )

                    # Trigger 3-stage RS force-controlled tightening on GRASP_CLOSE entry
                    if (
                        self.planner.state == InterceptState.GRASP_CLOSE
                        and not self.grasping.force_grasp_started
                    ):
                        self.robot.start_force_grasp()
                        self.grasping.force_grasp_started = True
                        if self.verbose:
                            print(
                                f"[DynamicGraspRunner] Entering GRASP_CLOSE "
                                f"(anygrasp={self.grasping.active_plan is not None}, "
                                f"force_torque={self.cfg.robot.gripper_close_torque_nm:.1f}Nm)"
                            )

                    # Announce transition to placement transfer & capture verified grasp status
                    if (
                        self.planner.state == InterceptState.PLACE_APPROACH
                        and not self.placement.transfer_announced
                    ):
                        self.placement.transfer_announced = True
                        if self.grasping.force_grasp_started and self.robot.is_grasp_done() is not None:
                            grasp_caught = self.robot.is_holding()
                        if self.verbose and self.placement.active_plan is not None:
                            p_pl = self.placement.active_plan.T_place[:3, 3]
                            print(
                                f"[DynamicGraspRunner] Grasp secured; transferring to "
                                f"'{self.placement.active_plan.label}' "
                                f"at [{p_pl[0]:.3f}, {p_pl[1]:.3f}, {p_pl[2]:.3f}]m (CBF-QP active)"
                            )

                    # Exit force-HOLD mode cleanly on PLACE_RELEASE so jaws open and drop object
                    if (
                        self.planner.state == InterceptState.PLACE_RELEASE
                        and not self.placement.release_triggered
                    ):
                        self.robot.set_gripper_position_mode(self.cfg.robot.gripper_open_rad)
                        self.placement.release_triggered = True
                        self.grasping.force_grasp_started = False
                        if self.verbose:
                            lbl_pl = (
                                self.placement.active_plan.label
                                if self.placement.active_plan is not None
                                else "container"
                            )
                            print(
                                f"[DynamicGraspRunner] Entering PLACE_RELEASE: opening gripper to "
                                f"{self.cfg.robot.gripper_open_rad:.2f} rad over '{lbl_pl}'"
                            )

                    # Upper-layer 3D Voxel A* collision-free path guidance -> feeds 100 Hz CBF-QP
                    guided = self.path_planner.guide_command(
                        self.planner.state,
                        T_ee=T_ee,
                        q_curr=q_curr,
                        T_goal=cmd.T_des,
                        v_ff=cmd.v_ff,
                        omega_ff=cmd.omega_ff,
                        t_now=t_sim,
                        hold_at_pregrasp=(hold_for_ag or hold_for_place),
                        dq_prev=(None if is_fast_dry else dq_prev),
                    )
                    if guided.is_detour:
                        last_path_waypoints = guided.waypoints
                        last_path_subgoal = guided.subgoal_pos
                        if self.verbose and not last_detour_announced:
                            last_detour_announced = True
                            n_wp = 0 if guided.waypoints is None else int(guided.waypoints.shape[0])
                            print(
                                f"[VoxelPathPlanner] Obstacle blocking {self.planner.state.value}; "
                                f"routing via {n_wp}-waypoint 3D detour ({guided.plan_time_ms:.1f}ms)"
                            )
                    else:
                        last_path_waypoints = None
                        last_path_subgoal = None
                        last_detour_announced = False

                    # Phase-aware speed & accel profile -> fast transit/detour, gentle close-range precision
                    phase_v_cap, phase_a_cap = self._phase_velocity_profile(
                        self.planner.state,
                        T_ee[:3, 3],
                        cmd.T_des[:3, 3],
                        guided.is_detour,
                    )
                    # Safe joint velocity via ObstacleAvoidanceModule (CLIK + 100 Hz CBF-QP)
                    qp_res = self.avoidance.compute_safe_velocity(
                        q_curr,
                        guided.T_des,
                        v_ff=guided.v_ff,
                        omega_ff=guided.omega_ff,
                        q_posture=self.cfg.robot.ready_q,
                        dq_prev=(None if is_fast_dry else dq_prev),
                        dt_step=(None if is_fast_dry else dt_step),
                        rate_limit_rad_s2=phase_a_cap,
                        allow_evasion_boost=(self.mode == "real"),
                        max_vel_rad_s=phase_v_cap,
                    )
                    dq_safe = qp_res.dq_safe
                    last_qp_ms = float(qp_res.solve_time_ms)
                    last_cmd_reason = str(cmd.reason)
                    last_p_pred = (
                        cmd.T_des[:3, 3].copy()
                        if self.planner.state
                        in (InterceptState.TRACK_APPROACH, InterceptState.VELOCITY_MATCH)
                        else None
                    )
                    qp_times.append(qp_res.solve_time_ms)
                    max_joint_vel = max(max_joint_vel, float(np.max(np.abs(dq_safe))))

                    q_cmd = q_cmd + dq_safe * dt_step
                    q_cmd = np.clip(q_cmd, q_curr - 0.18, q_curr + 0.18)
                    q_cmd = np.clip(q_cmd, self.kin.q_lower, self.kin.q_upper)
                    self.robot.set_targets(q_cmd, cmd.gripper_target_rad, dq_arm=dq_safe)

                dq_prev = dq_safe
                total_steps += 1
                step += 1

                # --- Live HUD Preview Frame Push ---
                if (
                    preview is not None
                    and preview.active
                    and color_bgr is not None
                    and depth_mm is not None
                ):
                    closest_pt, closest_frame = self.avoidance.closest_obstacle_info()
                    T_grasp_vis = None
                    in_place_vis = self.placement.is_in_place_phase(self.planner.state)
                    if self.grasping.active_plan is not None and not in_place_vis:
                        ekf_vis = self.ekf.get_state() if self.ekf.initialized else None
                        T_grasp_vis, _ = self.grasping.active_plan.compute_dynamic_poses(
                            ekf_vis.T if ekf_vis is not None else None,
                            self.cfg.intercept.target_workspace_min_m,
                            self.cfg.intercept.target_workspace_max_m,
                            min_table_z_m,
                            obj_vel_base=(ekf_vis.v if ekf_vis is not None else None),
                        )
                    c_bbox_vis, c_mask_vis, c_lbl_vis, c_conf_vis, p_place_vis = (
                        self.placement.get_hud_overlay(self.perception.last_result)
                    )
                    last_tr = self.perception.last_result
                    frame_vis = render_preview_frame(
                        color_bgr,
                        depth_mm,
                        self.calib.K,
                        T_cam2base,
                        state=("HOLD_ONLY" if self.hold_only else self.planner.state.value),
                        tracker_type=self.tracker_type,
                        tracker_hits=self.perception.tracker_hits,
                        vision_frames=vision_frames,
                        T_tgt_base=(
                            self.ekf.get_state().T
                            if (self.ekf.initialized and not in_place_vis)
                            else None
                        ),
                        p_pred_base=last_p_pred,
                        T_grasp_base=T_grasp_vis,
                        grasp_width_m=(
                            self.grasping.active_plan.width_m
                            if self.grasping.active_plan is not None
                            else 0.05
                        ),
                        grasp_depth_m=(
                            self.grasping.active_plan.depth_m
                            if self.grasping.active_plan is not None
                            else 0.02
                        ),
                        grasp_score=(
                            self.grasping.active_plan.score
                            if self.grasping.active_plan is not None
                            else None
                        ),
                        anygrasp_status=self.grasping.status_text,
                        gripper_status=self.robot.gripper_state_label(),
                        ee_z_m=float(T_ee[2, 3]),
                        obs_points_base=(
                            self.avoidance.latest_obs.obstacle_points_base
                            if self.avoidance.latest_obs is not None
                            else None
                        ),
                        closest_obs_point=closest_pt,
                        closest_obs_frame=closest_frame,
                        min_clr_m=obs_clr,
                        qp_ms=last_qp_ms,
                        dq_max=float(np.max(np.abs(dq_safe))),
                        label=self.perception.last_det_label,
                        conf=self.perception.last_det_conf,
                        mask_u8=(
                            last_tr.mask_u8 if (last_tr is not None and last_tr.success) else None
                        ),
                        aruco_corners=(
                            last_tr.aruco_corners
                            if (last_tr is not None and last_tr.success)
                            else None
                        ),
                        all_detections=(last_tr.all_detections if last_tr is not None else None),
                        obb_extents_m=self.perception.last_obb_extents_m,
                        fps=preview.fps,
                        depth_min_m=self.cfg.camera.depth_min_m,
                        show_depth_pip=preview.show_depth_pip,
                        container_bbox=c_bbox_vis,
                        container_mask_u8=c_mask_vis,
                        container_label=c_lbl_vis,
                        container_conf=c_conf_vis,
                        p_place_base=p_place_vis,
                        place_status=self.placement.status_text,
                        cycles_completed=cycles_completed,
                        path_waypoints_base=last_path_waypoints,
                        path_subgoal_base=last_path_subgoal,
                        path_status=(self.path_planner.status_text if self.path_planner.enabled else ""),
                        obstacle_boxes=(
                            self.path_planner.obstacle_boxes if self.path_planner.enabled else None
                        ),
                    )
                    preview.update(frame_vis)

                # --- Periodic 2 Hz Diagnostic Logging ---
                if self.verbose and (t_sim - last_log_t >= 0.50 or step == 1):
                    last_log_t = t_sim
                    latest_obs = self.avoidance.latest_obs
                    obs_pts = int(latest_obs.obstacle_points_base.shape[0]) if latest_obs is not None else 0
                    tgt_str = (
                        f"{np.round(self.ekf.get_state().p, 3)}"
                        if self.ekf.initialized
                        else "None"
                    )
                    clr_str = f"{obs_clr * 1000.0:.1f}mm" if np.isfinite(obs_clr) else "inf"
                    near_pt, near_fr = self.avoidance.closest_obstacle_info()
                    near_str = (
                        f" near={near_fr}@[{near_pt[0]:.3f},{near_pt[1]:.3f},{near_pt[2]:.3f}]"
                        if near_pt is not None
                        else ""
                    )
                    state_lbl = "HOLD_ONLY" if self.hold_only else self.planner.state.value
                    dq_max_now = float(np.max(np.abs(dq_safe)))
                    cls_str = (
                        f" cls={self.perception.last_det_label}({self.perception.last_det_conf:.2f})"
                        if self.perception.last_det_label
                        else ""
                    )
                    ag_str = f" {self.grasping.status_text}" if self.grasping.status_text else ""
                    g_str = f" grp={self.robot.gripper_state_label()}"
                    pl_str = f" {self.placement.status_text}" if self.placement.status_text else ""
                    pp_str = (
                        f" {self.path_planner.status_text}"
                        if (self.path_planner.enabled and self.path_planner.is_detour_active)
                        else ""
                    )
                    obs_box_str = (
                        f" {self.path_planner.obstacle_summary(max_boxes=2)}"
                        if (self.path_planner.enabled and self.path_planner.obstacle_boxes)
                        else ""
                    )
                    why_str = (
                        f" why={last_cmd_reason}"
                        if (not self.hold_only and last_cmd_reason)
                        else ""
                    )
                    print(
                        f"  [t={t_sim:5.2f}s] state={state_lbl:<14s} "
                        f"q={np.round(q_curr, 3)} ee_z={T_ee[2, 3]:.3f}m "
                        f"hits={self.perception.tracker_hits}/{vision_frames} p_tgt={tgt_str}{cls_str} "
                        f"obs={obs_pts} clr={clr_str}{near_str}{obs_box_str} dq={dq_max_now:.3f}{g_str}{pl_str}{ag_str}{pp_str}{why_str}"
                    )

                # --- Terminal DONE & ABORTED Lifecycle Transitions ---
                if not self.hold_only:
                    if self.planner.state == InterceptState.DONE:
                        if not done_announced:
                            done_announced = True
                            if self.place_mode and self.planner.place_completed:
                                place_completed = True
                                cycles_completed += 1
                                if self.verbose:
                                    lbl_done = (
                                        self.placement.active_plan.label
                                        if self.placement.active_plan is not None
                                        else "place"
                                    )
                                    print(
                                        f"[DynamicGraspRunner] PICK-AND-PLACE CYCLE #{cycles_completed} DONE! "
                                        f"target='{self.perception.last_det_label or self.tracker_type}' -> '{lbl_done}' "
                                        f"(anygrasp_used={self.grasping.anygrasp_used})"
                                    )
                                    if (
                                        not self.continuous_loop
                                        and self.mode == "real"
                                        and self.max_duration_s <= 0.0
                                    ):
                                        print(
                                            "[DynamicGraspRunner] Returning to ready_q (CBF-QP active). "
                                            "Press [R] to pick-and-place another object, "
                                            "[Q/ESC/Ctrl+C] for 7-axis safe-home."
                                        )
                            else:
                                grasp_caught = (
                                    self.robot.is_holding()
                                    if (
                                        self.grasping.force_grasp_started
                                        and self.robot.is_grasp_done() is not None
                                    )
                                    else None
                                )
                                if self.verbose:
                                    print(
                                        f"[DynamicGraspRunner] DONE! holding={grasp_caught} "
                                        f"anygrasp_used={self.grasping.anygrasp_used}"
                                    )
                                    if self.mode == "real" and self.max_duration_s <= 0.0:
                                        print(
                                            "[DynamicGraspRunner] Holding at retreat height (CBF-QP active). "
                                            "Take object or press [R] to release & pick again, "
                                            "[Q/ESC/Ctrl+C] to release & 7-axis safe-home."
                                        )

                        if self.place_mode and self.continuous_loop:
                            if self.verbose:
                                print(
                                    "[DynamicGraspRunner] --loop enabled: returning to ready_q for next pick-and-place cycle"
                                )
                            self._reset_cycle_modules()
                            done_announced = False
                            reset_wait_ready = True
                            reset_start_t = t_sim
                            recovery_wait_clean = False
                            recovery_clean_streak = 0
                        elif not (self.mode == "real" and self.max_duration_s <= 0.0):
                            break

                    if self.planner.state == InterceptState.ABORTED:
                        if self.recover_on_abort:
                            if self.verbose:
                                print(
                                    f"[DynamicGraspRunner] Aborted ({cmd.reason}); "
                                    "returning to SEARCH while keeping CBF-QP avoidance active"
                                )
                            if self.ekf.initialized:
                                p_abort_t = self.ekf.get_state().p.copy()
                                last_known_target_xy = p_abort_t[:2].copy()
                                if float(T_ee[2, 3]) < 0.14:
                                    abort_lift_mask_p = p_abort_t
                                    abort_lift_mask_r = self.grasping.effective_target_mask_radius(
                                        self.ekf, self.perception.dyn_target_radius_m
                                    )
                                    abort_lift_mask_top_z = (
                                        float(self.perception.dyn_target_top_z_m)
                                        if self.perception.dyn_target_top_z_m is not None
                                        else float(p_abort_t[2]) + 0.045
                                    )
                                    abort_lift_mask_until_t = t_sim + 1.5
                            if self.perception.dyn_target_top_z_m is not None:
                                last_known_top_z = float(self.perception.dyn_target_top_z_m)
                            self._reset_cycle_modules()
                            done_announced = False
                            recovery_wait_clean = True
                            recovery_clean_streak = 0
                            recovery_clear_start_t = -1e9
                        else:
                            break

                if not is_fast_dry:
                    next_tick += dt
                    rem = next_tick - time.monotonic()
                    if rem > 0.0:
                        time.sleep(rem)
                    elif rem < -dt:
                        next_tick = time.monotonic()

        except BaseException as exc:
            exception_caught = f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, Exception):
                raise
        finally:
            self.path_planner.stop_async(timeout_s=1.0)
            self.grasping.stop(timeout_s=1.5)
            self.perception.stop(timeout_s=1.5)
            if grabber is not None:
                grabber.stop(timeout_s=1.0)
            # MANDATORY BRAKELESS DROP-PROOF SAFE HOME BEFORE MOTOR DISABLE
            try:
                if robot_connected:
                    if self.mode == "real" and self.robot.is_holding():
                        if self.verbose:
                            print(
                                "[DynamicGraspRunner] Releasing held object gently before 7-axis safe-home..."
                            )
                        q_hold_now = self.robot.get_arm_positions()
                        g_from = self.robot.get_gripper_position()
                        g_open_rel = float(self.cfg.robot.gripper_open_rad)
                        self.robot.set_gripper_position_mode(g_from)
                        rel_steps = max(2, int(round(0.8 * self.cfg.robot.control_rate_hz)))
                        for s_i in np.linspace(0.0, 1.0, rel_steps):
                            alpha_r = 0.5 * (1.0 - np.cos(np.pi * s_i))
                            self.robot.set_targets(
                                q_hold_now, float(g_from + alpha_r * (g_open_rel - g_from))
                            )
                            sleep_fn(dt)

                    self.robot.set_gripper_position_mode(self.robot.get_gripper_position())
                    if self.verbose:
                        print("[DynamicGraspRunner] Phase: Safe-homing to park_q & gripper_park_rad")
                    _, safe_home_steps = safe_home_arm(
                        get_q_fn=self.robot.get_arm_positions,
                        set_q_fn=lambda q_wp: self.robot.set_targets(
                            q_wp, self.cfg.robot.gripper_park_rad
                        ),
                        park_q=self.cfg.robot.park_q,
                        max_vel_rad_s=self.cfg.robot.safe_home_vel_rad_s,
                        rate_hz=self.cfg.robot.control_rate_hz,
                        sleep_fn=sleep_fn,
                        get_gripper_fn=self.robot.get_gripper_position,
                        set_targets_fn=lambda q_wp, g_wp: self.robot.set_targets(q_wp, g_wp),
                        gripper_park_rad=self.cfg.robot.gripper_park_rad,
                    )
                    safe_home_executed = True
                    if self.verbose:
                        q_park_now = self.robot.get_arm_positions()
                        g_park_now = self.robot.get_gripper_position()
                        print(
                            f"[DynamicGraspRunner] Settled at q={np.round(q_park_now, 4)}, "
                            f"gripper={g_park_now:.4f}; disabling motors"
                        )
            finally:
                self.robot.disable_and_disconnect()
                self._close_camera()
                if preview is not None:
                    preview.close()
                if can_install_signals:
                    if prev_sigint is not None:
                        signal.signal(signal.SIGINT, prev_sigint)
                    if prev_sigterm is not None:
                        signal.signal(signal.SIGTERM, prev_sigterm)

        return RunnerReport(
            mode=self.mode,
            tracker_type=self.tracker_type,
            final_state=self.planner.state.value,
            total_control_steps=total_steps,
            vision_frames=vision_frames,
            tracker_hits=self.perception.tracker_hits,
            avg_qp_ms=float(np.mean(qp_times)) if qp_times else 0.0,
            max_joint_vel_rad_s=max_joint_vel,
            min_obstacle_clearance_m=min_obs_clr,
            safe_home_executed=safe_home_executed,
            safe_home_steps=safe_home_steps,
            stopped_by_signal=self._stopped_by_signal,
            exception_caught=exception_caught,
            grasp_caught=grasp_caught,
            anygrasp_used=self.grasping.anygrasp_used,
            place_completed=place_completed,
            cycles_completed=cycles_completed,
            path_replans=self.path_planner.total_replans,
            path_detours=self.path_planner.total_detours,
        )


ManipulationPipeline = DynamicGraspRunner

__all__ = ["RunnerReport", "DynamicGraspRunner", "ManipulationPipeline"]

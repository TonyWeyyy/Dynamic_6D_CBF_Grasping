"""YAML configuration loader and structured accessors for Project 04."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass
class RobotConfig:
    urdf_path: str
    sdk_root: str
    hardware_yaml: str
    ee_frame: str
    arm_dof: int
    control_rate_hz: float
    q_lower: np.ndarray
    q_upper: np.ndarray
    max_joint_vel_rad_s: float
    hard_max_joint_vel_rad_s: float
    safe_home_vel_rad_s: float
    park_q: np.ndarray
    ready_q: np.ndarray
    gripper_open_rad: float
    gripper_close_rad: float
    gripper_close_torque_nm: float
    gripper_park_rad: float = 0.0
    # Proven rebot_grasp B601-RS 3-stage force-controlled gripper parameters
    gripper_angle_open_rad: float = 5.0
    gripper_max_width_m: float = 0.09
    gripper_hold_torque_nm: float = 0.8
    gripper_tau_max_nm: float = 1.5
    gripper_post_contact_close_rad: float = 0.20
    gripper_hard_stop_rad: float = -0.65
    gripper_stall_vel_rad_s: float = 0.20
    gripper_contact_torque_ratio: float = 0.35
    gripper_startup_dist_rad: float = 0.30
    gripper_post_contact_arrive_tol_rad: float = 0.03
    gripper_post_contact_timeout_s: float = 0.30
    gripper_force_close_timeout_s: float = 2.20
    gripper_kp_move: float = 5.0
    gripper_kd_move: float = 1.0
    gripper_kd_close: float = 0.5
    # Phase-aware velocity & acceleration profiling (transit vs close-contact precision)
    precision_joint_vel_rad_s: float = 0.42
    transit_rate_limit_rad_s2: float = 3.5
    precision_rate_limit_rad_s2: float = 2.5


@dataclass
class CameraConfig:
    driver_root: str
    serial: Optional[str]
    width: int
    height: int
    fps: int
    intrinsics_path: str
    hand_eye_path: str
    depth_min_m: float
    depth_max_m: float
    hand_eye_compensation_m: np.ndarray = field(
        default_factory=lambda: np.array([-0.02, 0.0, 0.015], dtype=np.float64)
    )


@dataclass
class EKFConfig:
    sigma_acc_linear: float
    sigma_acc_angular: float
    sigma_meas_pos: float
    sigma_meas_rot: float
    init_pos_std: float
    init_rot_std: float
    init_vel_std: float
    init_omega_std: float
    mahalanobis_gate: float
    max_consecutive_rejects: int
    linear_vel_decay: float
    angular_vel_decay: float
    max_linear_speed_m_s: float
    max_angular_speed_rad_s: float


@dataclass
class ObstacleFieldConfig:
    stride: int
    voxel_size_m: float
    workspace_min_m: np.ndarray
    workspace_max_m: np.ndarray
    table_z_m: float
    table_filter_margin_m: float
    self_mask_links: Dict[str, float]
    self_mask_segment_samples: int
    target_mask_radius_m: float
    top_k_per_control_point: int
    max_consider_dist_m: float
    obstacle_point_radius_m: float


@dataclass
class CBFQPConfig:
    control_points: List[Dict[str, Any]]
    gamma_obstacle: float
    obstacle_safety_margin_m: float
    obstacle_vel_gain: float
    gamma_table: float
    table_safety_margin_m: float
    gamma_joint_limit: float
    joint_limit_margin_rad: float
    dq_weights: np.ndarray
    slack_weight_obstacle: float
    slack_weight_table: float
    clik_kp_pos: float
    clik_kp_rot: float
    clik_damping: float
    nullspace_gain: float
    static_obstacle_safety_margin_m: float = 0.016


@dataclass
class InterceptConfig:
    min_ekf_updates: int
    max_init_pos_std_m: float
    approach_speed_m_s: float
    min_lead_time_s: float
    max_lead_time_s: float
    grasp_pitch_rad: float
    pregrasp_z_offset_m: float
    grasp_z_offset_m: float
    xy_align_tol_m: float
    grasp_pos_tol_m: float
    grasp_rot_tol_rad: float
    grasp_vel_tol_m_s: float
    yield_clearance_m: float
    grasp_min_clearance_m: float
    grasp_close_duration_s: float
    retreat_height_m: float
    target_lost_timeout_s: float
    target_workspace_min_m: np.ndarray
    target_workspace_max_m: np.ndarray


@dataclass
class AnyGraspConfig:
    enabled: bool = True
    rebot_grasp_root: str = "/home/tony/wey/rebot_developer/rebot_grasp"
    sdk_root: str = "/home/tony/wey/rebot_developer/rebot_grasp/sdk/anygrasp_sdk"
    checkpoint: str = "log/checkpoint_detection.tar"
    max_gripper_width_m: float = 0.09
    gripper_height_m: float = 0.03
    min_depth_m: float = 0.05
    max_depth_m: float = 1.00
    max_input_points: int = 100000
    min_region_points: int = 200
    dense_grasp: bool = False
    collision_detection: bool = True
    score_threshold: float = 0.0
    top_k: int = 20
    max_ik_candidates: int = 20
    feasible_pool_size: int = 3
    use_mask_steering: bool = True
    mask_dilate_px: int = 10
    target_radius_cam_m: float = 0.11
    approach_thresh_deg: float = 45.0
    lims: List[float] = field(default_factory=lambda: [-0.25, 0.25, -0.25, 0.25, 0.10, 0.80])
    pregrasp_offset_m: float = 0.080
    retreat_offset_m: float = 0.100
    insertion_depth_m: float = 0.020
    min_base_z_m: float = 0.015
    width_margin_m: float = 0.003
    max_tilt_deg: float = 45.0
    tilt_penalty_weight: float = 0.05
    travel_penalty_weight: float = 0.02
    width_clearance_m: float = 0.030
    max_target_dist_m: float = 0.16
    base_workspace_min_m: np.ndarray = field(
        default_factory=lambda: np.array([0.14, -0.25, 0.01], dtype=np.float64)
    )
    base_workspace_max_m: np.ndarray = field(
        default_factory=lambda: np.array([0.55, 0.25, 0.45], dtype=np.float64)
    )
    replan_interval_s: float = 2.0
    min_plan_dist_m: float = 0.15
    wait_for_initial_plan_s: float = 1.5


@dataclass
class PlaceConfig:
    enabled: bool = False
    container_class: str = "box"
    height_m: float = 0.11
    pre_place_offset_m: float = 0.08
    retract_to_pre_place: bool = True
    use_mask_centroid: bool = True
    container_depth_quantile: float = 0.50
    orientation_rpy: List[float] = field(default_factory=lambda: [0.0, 0.90, 0.0])
    radial_yaw: bool = True
    min_separation_m: float = 0.06
    place_pos_tol_m: float = 0.025
    place_rot_tol_rad: float = 0.30
    release_wait_s: float = 0.45
    container_mask_radius_m: float = 0.11
    workspace_min_m: np.ndarray = field(
        default_factory=lambda: np.array([0.18, -0.26, 0.04], dtype=np.float64)
    )
    workspace_max_m: np.ndarray = field(
        default_factory=lambda: np.array([0.50, 0.26, 0.35], dtype=np.float64)
    )


@dataclass
class PathPlannerConfig:
    enabled: bool = True
    voxel_size_m: float = 0.025
    workspace_min_m: np.ndarray = field(
        default_factory=lambda: np.array([0.18, -0.28, 0.05], dtype=np.float64)
    )
    workspace_max_m: np.ndarray = field(
        default_factory=lambda: np.array([0.52, 0.28, 0.35], dtype=np.float64)
    )
    min_radial_reach_m: float = 0.18
    max_radial_reach_m: float = 0.54
    inflation_radius_m: float = 0.100
    z_overtop_clearance_m: float = 0.095
    holding_extra_inflation_m: float = 0.015
    holding_z_overtop_clearance_m: float = 0.145
    extrude_25d_columns: bool = True
    obstacle_cluster_eps_m: float = 0.045
    obstacle_side_margin_m: float = 0.010
    obstacle_top_margin_m: float = 0.012
    obstacle_shadow_pad_m: float = 0.025
    obstacle_min_footprint_m: float = 0.045
    gripper_rail_half_width_m: float = 0.092
    gripper_jaw_open_half_width_m: float = 0.080
    soft_clearance_m: float = 0.035
    soft_penalty_weight: float = 1.5
    z_climb_weight: float = 1.05
    lookahead_dist_m: float = 0.090
    waypoint_reach_tol_m: float = 0.045
    replan_interval_s: float = 0.35
    goal_shift_replan_m: float = 0.045
    min_direct_dist_m: float = 0.060
    direct_check_step_m: float = 0.015
    static_memory_horizon_s: float = 25.0
    static_vel_thresh_m_s: float = 0.08
    enable_multilink_check: bool = True
    multilink_min_clearance_m: float = 0.018
    multilink_repair_iters: int = 3
    deadlock_speed_thresh_rad_s: float = 0.05
    deadlock_pos_err_m: float = 0.065
    deadlock_trigger_s: float = 0.60
    max_expansions: int = 8000


@dataclass
class ProjectConfig:
    robot: RobotConfig
    camera: CameraConfig
    ekf: EKFConfig
    tracker: Dict[str, Any]
    obstacle_field: ObstacleFieldConfig
    cbf_qp: CBFQPConfig
    intercept: InterceptConfig
    anygrasp: AnyGraspConfig = field(default_factory=AnyGraspConfig)
    place: PlaceConfig = field(default_factory=PlaceConfig)
    path_planner: PathPlannerConfig = field(default_factory=PathPlannerConfig)
    raw: Dict[str, Any] = field(default_factory=dict)


def _enforce_velocity_safety(max_vel: float, hard_max: float) -> float:
    """Enforce hard safety ceiling for brakeless B601-RS."""
    ceiling = min(float(hard_max), 1.00)
    if ceiling <= 0.0:
        raise ValueError("hard_max_joint_vel_rad_s must be positive")
    if max_vel <= 0.0:
        raise ValueError("max_joint_vel_rad_s must be positive")
    return min(float(max_vel), ceiling)


def load_config(path: Optional[str | Path] = None) -> ProjectConfig:
    """Load YAML configuration and validate physical safety parameters."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    r = raw["robot"]
    hard_cap = min(float(r.get("hard_max_joint_vel_rad_s", 1.00)), 1.00)
    op_cap = _enforce_velocity_safety(float(r.get("max_joint_vel_rad_s", 0.50)), hard_cap)
    home_cap = _enforce_velocity_safety(float(r.get("safe_home_vel_rad_s", 0.35)), hard_cap)
    prec_cap = _enforce_velocity_safety(float(r.get("precision_joint_vel_rad_s", 0.42)), hard_cap)
    transit_rate = float(np.clip(float(r.get("transit_rate_limit_rad_s2", 3.5)), 0.5, 6.0))
    prec_rate = float(np.clip(float(r.get("precision_rate_limit_rad_s2", 2.5)), 0.5, 4.0))

    robot_cfg = RobotConfig(
        urdf_path=str(r["urdf_path"]),
        sdk_root=str(r["sdk_root"]),
        hardware_yaml=str(r["hardware_yaml"]),
        ee_frame=str(r.get("ee_frame", "gripper_end")),
        arm_dof=int(r.get("arm_dof", 6)),
        control_rate_hz=float(r.get("control_rate_hz", 100.0)),
        q_lower=np.asarray(r["q_lower"], dtype=np.float64),
        q_upper=np.asarray(r["q_upper"], dtype=np.float64),
        max_joint_vel_rad_s=op_cap,
        hard_max_joint_vel_rad_s=hard_cap,
        safe_home_vel_rad_s=home_cap,
        park_q=np.asarray(r["park_q"], dtype=np.float64),
        ready_q=np.asarray(r["ready_q"], dtype=np.float64),
        gripper_open_rad=float(r.get("gripper_open_rad", 4.5)),
        gripper_close_rad=float(r.get("gripper_close_rad", -0.45)),
        gripper_close_torque_nm=float(r.get("gripper_close_torque_nm", 1.5)),
        gripper_park_rad=float(r.get("gripper_park_rad", 0.0)),
        gripper_angle_open_rad=float(r.get("gripper_angle_open_rad", 5.0)),
        gripper_max_width_m=float(r.get("gripper_max_width_m", 0.09)),
        gripper_hold_torque_nm=float(r.get("gripper_hold_torque_nm", 0.8)),
        gripper_tau_max_nm=float(r.get("gripper_tau_max_nm", 1.5)),
        gripper_post_contact_close_rad=float(
            np.clip(float(r.get("gripper_post_contact_close_rad", 0.20)), 0.0, 0.30)
        ),
        gripper_hard_stop_rad=float(r.get("gripper_hard_stop_rad", -0.65)),
        gripper_stall_vel_rad_s=float(r.get("gripper_stall_vel_rad_s", 0.20)),
        gripper_contact_torque_ratio=float(r.get("gripper_contact_torque_ratio", 0.35)),
        gripper_startup_dist_rad=float(r.get("gripper_startup_dist_rad", 0.30)),
        gripper_post_contact_arrive_tol_rad=float(
            r.get("gripper_post_contact_arrive_tol_rad", 0.03)
        ),
        gripper_post_contact_timeout_s=float(r.get("gripper_post_contact_timeout_s", 0.30)),
        gripper_force_close_timeout_s=float(r.get("gripper_force_close_timeout_s", 2.20)),
        gripper_kp_move=float(r.get("gripper_kp_move", 5.0)),
        gripper_kd_move=float(r.get("gripper_kd_move", 1.0)),
        gripper_kd_close=float(r.get("gripper_kd_close", 0.5)),
        precision_joint_vel_rad_s=prec_cap,
        transit_rate_limit_rad_s2=transit_rate,
        precision_rate_limit_rad_s2=prec_rate,
    )

    c = raw["camera"]
    comp_raw = c.get("hand_eye_compensation_m", [-0.02, 0.0, 0.015])
    if isinstance(comp_raw, dict):
        comp_vec = np.array(
            [
                float(comp_raw.get("x", 0.0)),
                float(comp_raw.get("y", 0.0)),
                float(comp_raw.get("z", 0.0)),
            ],
            dtype=np.float64,
        )
    else:
        comp_vec = np.asarray(comp_raw, dtype=np.float64).reshape(3)
    camera_cfg = CameraConfig(
        driver_root=str(c["driver_root"]),
        serial=c.get("serial"),
        width=int(c.get("width", 1280)),
        height=int(c.get("height", 720)),
        fps=int(c.get("fps", 30)),
        intrinsics_path=str(c["intrinsics_path"]),
        hand_eye_path=str(c["hand_eye_path"]),
        depth_min_m=float(c.get("depth_min_m", 0.12)),
        depth_max_m=float(c.get("depth_max_m", 1.50)),
        hand_eye_compensation_m=comp_vec,
    )

    e = raw["ekf"]
    ekf_cfg = EKFConfig(
        sigma_acc_linear=float(e["sigma_acc_linear"]),
        sigma_acc_angular=float(e["sigma_acc_angular"]),
        sigma_meas_pos=float(e["sigma_meas_pos"]),
        sigma_meas_rot=float(e["sigma_meas_rot"]),
        init_pos_std=float(e["init_pos_std"]),
        init_rot_std=float(e["init_rot_std"]),
        init_vel_std=float(e["init_vel_std"]),
        init_omega_std=float(e["init_omega_std"]),
        mahalanobis_gate=float(e["mahalanobis_gate"]),
        max_consecutive_rejects=int(e["max_consecutive_rejects"]),
        linear_vel_decay=float(e.get("linear_vel_decay", 0.15)),
        angular_vel_decay=float(e.get("angular_vel_decay", 0.30)),
        max_linear_speed_m_s=float(e.get("max_linear_speed_m_s", 0.80)),
        max_angular_speed_rad_s=float(e.get("max_angular_speed_rad_s", 3.00)),
    )

    o = raw["obstacle_field"]
    obs_cfg = ObstacleFieldConfig(
        stride=int(o["stride"]),
        voxel_size_m=float(o["voxel_size_m"]),
        workspace_min_m=np.asarray(o["workspace_min_m"], dtype=np.float64),
        workspace_max_m=np.asarray(o["workspace_max_m"], dtype=np.float64),
        table_z_m=float(o["table_z_m"]),
        table_filter_margin_m=float(o["table_filter_margin_m"]),
        self_mask_links={str(k): float(v) for k, v in o["self_mask_links"].items()},
        self_mask_segment_samples=int(o.get("self_mask_segment_samples", 4)),
        target_mask_radius_m=float(o["target_mask_radius_m"]),
        top_k_per_control_point=int(o["top_k_per_control_point"]),
        max_consider_dist_m=float(o["max_consider_dist_m"]),
        obstacle_point_radius_m=float(o["obstacle_point_radius_m"]),
    )

    q = raw["cbf_qp"]
    cbf_cfg = CBFQPConfig(
        control_points=list(q["control_points"]),
        gamma_obstacle=float(q["gamma_obstacle"]),
        obstacle_safety_margin_m=float(q["obstacle_safety_margin_m"]),
        obstacle_vel_gain=float(q.get("obstacle_vel_gain", 1.0)),
        gamma_table=float(q["gamma_table"]),
        table_safety_margin_m=float(q["table_safety_margin_m"]),
        gamma_joint_limit=float(q["gamma_joint_limit"]),
        joint_limit_margin_rad=float(q["joint_limit_margin_rad"]),
        dq_weights=np.asarray(q["dq_weights"], dtype=np.float64),
        slack_weight_obstacle=float(q["slack_weight_obstacle"]),
        slack_weight_table=float(q["slack_weight_table"]),
        clik_kp_pos=float(q["clik_kp_pos"]),
        clik_kp_rot=float(q["clik_kp_rot"]),
        clik_damping=float(q["clik_damping"]),
        nullspace_gain=float(q["nullspace_gain"]),
        static_obstacle_safety_margin_m=float(q.get("static_obstacle_safety_margin_m", 0.016)),
    )

    ic = raw["intercept"]
    intercept_cfg = InterceptConfig(
        min_ekf_updates=int(ic["min_ekf_updates"]),
        max_init_pos_std_m=float(ic["max_init_pos_std_m"]),
        approach_speed_m_s=float(ic["approach_speed_m_s"]),
        min_lead_time_s=float(ic["min_lead_time_s"]),
        max_lead_time_s=float(ic["max_lead_time_s"]),
        grasp_pitch_rad=float(ic["grasp_pitch_rad"]),
        pregrasp_z_offset_m=float(ic["pregrasp_z_offset_m"]),
        grasp_z_offset_m=float(ic["grasp_z_offset_m"]),
        xy_align_tol_m=float(ic["xy_align_tol_m"]),
        grasp_pos_tol_m=float(ic["grasp_pos_tol_m"]),
        grasp_rot_tol_rad=float(ic["grasp_rot_tol_rad"]),
        grasp_vel_tol_m_s=float(ic["grasp_vel_tol_m_s"]),
        yield_clearance_m=float(ic["yield_clearance_m"]),
        grasp_min_clearance_m=float(ic["grasp_min_clearance_m"]),
        grasp_close_duration_s=float(ic["grasp_close_duration_s"]),
        retreat_height_m=float(ic["retreat_height_m"]),
        target_lost_timeout_s=float(ic["target_lost_timeout_s"]),
        target_workspace_min_m=np.asarray(ic["target_workspace_min_m"], dtype=np.float64),
        target_workspace_max_m=np.asarray(ic["target_workspace_max_m"], dtype=np.float64),
    )

    ag = raw.get("anygrasp") or {}
    anygrasp_cfg = AnyGraspConfig(
        enabled=bool(ag.get("enabled", True)),
        rebot_grasp_root=str(
            ag.get("rebot_grasp_root", "/home/tony/wey/rebot_developer/rebot_grasp")
        ),
        sdk_root=str(
            ag.get("sdk_root", "/home/tony/wey/rebot_developer/rebot_grasp/sdk/anygrasp_sdk")
        ),
        checkpoint=str(ag.get("checkpoint", "log/checkpoint_detection.tar")),
        max_gripper_width_m=float(ag.get("max_gripper_width_m", 0.09)),
        gripper_height_m=float(ag.get("gripper_height_m", 0.03)),
        min_depth_m=float(ag.get("min_depth_m", 0.05)),
        max_depth_m=float(ag.get("max_depth_m", 1.00)),
        max_input_points=int(ag.get("max_input_points", 100000)),
        min_region_points=int(ag.get("min_region_points", 200)),
        dense_grasp=bool(ag.get("dense_grasp", False)),
        collision_detection=bool(ag.get("collision_detection", True)),
        score_threshold=float(ag.get("score_threshold", 0.0)),
        top_k=int(ag.get("top_k", 20)),
        max_ik_candidates=int(ag.get("max_ik_candidates", 20)),
        feasible_pool_size=int(ag.get("feasible_pool_size", 3)),
        use_mask_steering=bool(ag.get("use_mask_steering", True)),
        mask_dilate_px=int(ag.get("mask_dilate_px", 10)),
        target_radius_cam_m=float(ag.get("target_radius_cam_m", 0.11)),
        approach_thresh_deg=float(ag.get("approach_thresh_deg", 45.0)),
        lims=[float(v) for v in ag.get("lims", [-0.25, 0.25, -0.25, 0.25, 0.10, 0.80])],
        pregrasp_offset_m=float(ag.get("pregrasp_offset_m", 0.080)),
        retreat_offset_m=float(ag.get("retreat_offset_m", 0.100)),
        insertion_depth_m=float(ag.get("insertion_depth_m", 0.020)),
        min_base_z_m=float(ag.get("min_base_z_m", 0.015)),
        width_margin_m=float(ag.get("width_margin_m", 0.003)),
        max_tilt_deg=float(ag.get("max_tilt_deg", 45.0)),
        tilt_penalty_weight=float(ag.get("tilt_penalty_weight", 0.05)),
        travel_penalty_weight=float(ag.get("travel_penalty_weight", 0.02)),
        width_clearance_m=float(ag.get("width_clearance_m", 0.030)),
        max_target_dist_m=float(ag.get("max_target_dist_m", 0.16)),
        base_workspace_min_m=np.asarray(
            ag.get("base_workspace_min_m", [0.14, -0.25, 0.01]), dtype=np.float64
        ),
        base_workspace_max_m=np.asarray(
            ag.get("base_workspace_max_m", [0.55, 0.25, 0.45]), dtype=np.float64
        ),
        replan_interval_s=float(ag.get("replan_interval_s", 2.0)),
        min_plan_dist_m=float(ag.get("min_plan_dist_m", 0.15)),
        wait_for_initial_plan_s=float(ag.get("wait_for_initial_plan_s", 1.5)),
    )

    pl = raw.get("place") or {}
    place_cfg = PlaceConfig(
        enabled=bool(pl.get("enabled", False)),
        container_class=str(pl.get("container_class", "box")),
        height_m=float(pl.get("height_m", 0.11)),
        pre_place_offset_m=float(pl.get("pre_place_offset_m", 0.08)),
        retract_to_pre_place=bool(pl.get("retract_to_pre_place", True)),
        use_mask_centroid=bool(pl.get("use_mask_centroid", True)),
        container_depth_quantile=float(pl.get("container_depth_quantile", 0.50)),
        orientation_rpy=[float(v) for v in pl.get("orientation_rpy", [0.0, 0.90, 0.0])],
        radial_yaw=bool(pl.get("radial_yaw", True)),
        min_separation_m=float(pl.get("min_separation_m", 0.06)),
        place_pos_tol_m=float(pl.get("place_pos_tol_m", 0.025)),
        place_rot_tol_rad=float(pl.get("place_rot_tol_rad", 0.30)),
        release_wait_s=float(pl.get("release_wait_s", 0.45)),
        container_mask_radius_m=float(pl.get("container_mask_radius_m", 0.11)),
        workspace_min_m=np.asarray(
            pl.get("workspace_min_m", [0.18, -0.26, 0.04]), dtype=np.float64
        ),
        workspace_max_m=np.asarray(
            pl.get("workspace_max_m", [0.50, 0.26, 0.35]), dtype=np.float64
        ),
    )

    pp = raw.get("path_planner") or {}
    path_planner_cfg = PathPlannerConfig(
        enabled=bool(pp.get("enabled", True)),
        voxel_size_m=float(pp.get("voxel_size_m", 0.025)),
        workspace_min_m=np.asarray(
            pp.get("workspace_min_m", [0.18, -0.28, 0.05]), dtype=np.float64
        ),
        workspace_max_m=np.asarray(
            pp.get("workspace_max_m", [0.52, 0.28, 0.35]), dtype=np.float64
        ),
        min_radial_reach_m=float(pp.get("min_radial_reach_m", 0.18)),
        max_radial_reach_m=float(pp.get("max_radial_reach_m", 0.54)),
        inflation_radius_m=float(pp.get("inflation_radius_m", 0.100)),
        z_overtop_clearance_m=float(pp.get("z_overtop_clearance_m", 0.095)),
        holding_extra_inflation_m=float(pp.get("holding_extra_inflation_m", 0.015)),
        holding_z_overtop_clearance_m=float(pp.get("holding_z_overtop_clearance_m", 0.145)),
        extrude_25d_columns=bool(pp.get("extrude_25d_columns", True)),
        obstacle_cluster_eps_m=float(pp.get("obstacle_cluster_eps_m", 0.045)),
        obstacle_side_margin_m=float(pp.get("obstacle_side_margin_m", 0.010)),
        obstacle_top_margin_m=float(pp.get("obstacle_top_margin_m", 0.012)),
        obstacle_shadow_pad_m=float(pp.get("obstacle_shadow_pad_m", 0.025)),
        obstacle_min_footprint_m=float(pp.get("obstacle_min_footprint_m", 0.045)),
        gripper_rail_half_width_m=float(pp.get("gripper_rail_half_width_m", 0.092)),
        gripper_jaw_open_half_width_m=float(pp.get("gripper_jaw_open_half_width_m", 0.080)),
        soft_clearance_m=float(pp.get("soft_clearance_m", 0.035)),
        soft_penalty_weight=float(pp.get("soft_penalty_weight", 1.5)),
        z_climb_weight=float(pp.get("z_climb_weight", 1.05)),
        lookahead_dist_m=float(pp.get("lookahead_dist_m", 0.090)),
        waypoint_reach_tol_m=float(pp.get("waypoint_reach_tol_m", 0.045)),
        replan_interval_s=float(pp.get("replan_interval_s", 0.35)),
        goal_shift_replan_m=float(pp.get("goal_shift_replan_m", 0.045)),
        min_direct_dist_m=float(pp.get("min_direct_dist_m", 0.060)),
        direct_check_step_m=float(pp.get("direct_check_step_m", 0.015)),
        static_memory_horizon_s=float(pp.get("static_memory_horizon_s", 25.0)),
        static_vel_thresh_m_s=float(pp.get("static_vel_thresh_m_s", 0.08)),
        enable_multilink_check=bool(pp.get("enable_multilink_check", True)),
        multilink_min_clearance_m=float(pp.get("multilink_min_clearance_m", 0.018)),
        multilink_repair_iters=int(pp.get("multilink_repair_iters", 3)),
        deadlock_speed_thresh_rad_s=float(pp.get("deadlock_speed_thresh_rad_s", 0.05)),
        deadlock_pos_err_m=float(pp.get("deadlock_pos_err_m", 0.065)),
        deadlock_trigger_s=float(pp.get("deadlock_trigger_s", 0.60)),
        max_expansions=int(pp.get("max_expansions", 8000)),
    )

    return ProjectConfig(
        robot=robot_cfg,
        camera=camera_cfg,
        ekf=ekf_cfg,
        tracker=dict(raw.get("tracker", {})),
        obstacle_field=obs_cfg,
        cbf_qp=cbf_cfg,
        intercept=intercept_cfg,
        anygrasp=anygrasp_cfg,
        place=place_cfg,
        path_planner=path_planner_cfg,
        raw=raw,
    )

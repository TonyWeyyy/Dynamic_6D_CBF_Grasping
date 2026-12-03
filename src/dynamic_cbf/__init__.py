"""Project 04: Modular Dynamic 6D Pose Tracking + Multi-Link CBF-QP Grasping & Pick-and-Place.

Layered plug-and-play architecture for Seeed reBot Arm B601-RS + Orbbec Gemini 2:
  - `dynamic_cbf.hardware`      : RobotInterface, RebotArmAdapter, MockRebotArm, safe_home_arm
  - `dynamic_cbf.perception`    : PerceptionModule, SE3EKF, ArUco / ICP / YOLOE-ICP / FoundationPose
  - `dynamic_cbf.avoidance`     : ObstacleAvoidanceModule, ObstacleFieldProcessor, CBFQPController
  - `dynamic_cbf.grasping`      : GraspingModule, AnyGraspWorker, AnyGrasp6DPlan
  - `dynamic_cbf.placement`     : PlacementModule, PlacePlan
  - `dynamic_cbf.planning`      : ManipulationPipeline, DynamicGraspRunner, InterceptPlanner
  - `dynamic_cbf.visualization` : LivePreviewWindow, render_preview_frame
  - `dynamic_cbf.simulation`    : DynamicGraspSimulator, build_default_scenarios
"""

import sys as _sys

# Isolate ~/.local cmeel.prefix Pinocchio 4.x from rebotarm conda's Pinocchio 3.9 ABI
_sys.path = [p for p in _sys.path if "cmeel.prefix" not in p]

from .avoidance import (
    ArmKinematics,
    AvoidanceState,
    CBFQPController,
    CBFQPResult,
    ControlPointObstacle,
    ObstacleAvoidanceModule,
    ObstacleFieldProcessor,
    ObstacleQueryResult,
    detect_near_lens_intrusion,
    fast_voxel_downsample,
    is_target_corridor_clear,
)
from .config import (
    AnyGraspConfig,
    CBFQPConfig,
    CameraConfig,
    EKFConfig,
    InterceptConfig,
    ObstacleFieldConfig,
    PathPlannerConfig,
    PlaceConfig,
    ProjectConfig,
    RobotConfig,
    load_config,
)
from .grasping import (
    AnyGrasp6DPlan,
    AnyGraspCandidate,
    AnyGraspWorker,
    GraspingModule,
    canonicalize_parallel_gripper_tcp_rotation,
    fuse_depth_frames,
    graspnet_rotation_to_rebot_tcp_rotation,
    resolve_attach_mode,
    select_best_anygrasp_plan,
    solve_chained_pinocchio_ik,
    solve_pinocchio_ik,
    width_to_gripper_open_rad,
)
from .hardware import (
    CameraGrabber,
    MockGemini2Camera,
    MockRebotArm,
    RSForceGripperController,
    RebotArmAdapter,
    RobotInterface,
    cradle_zero_fade,
    generate_cosine_ramp,
    open_camera,
    safe_home_arm,
)
from .perception import (
    ArUcoDepthTracker,
    AsyncTrackerWorker,
    CameraCalibration,
    EKFState,
    FoundationPoseClientTracker,
    Open3DPointCloudICPTracker,
    PerceptionModule,
    PoseTracker6D,
    SE3EKF,
    TrackResult,
    YoloEICPTracker,
    create_tracker,
    load_calibration,
    project_to_so3,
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
from .placement import (
    PlacePlan,
    PlacementModule,
    build_place_plan_from_detection,
    build_place_plan_from_xyz,
    estimate_container_center_and_extent,
)
from .planning import (
    DynamicGraspRunner,
    GuidedCommand,
    InterceptCommand,
    InterceptPlanner,
    InterceptState,
    ManipulationPipeline,
    ObstacleBox,
    PathPlanResult,
    RunnerReport,
    VoxelPathPlanner,
    compute_grasp_orientation,
    extract_obstacle_boxes,
    sample_obstacle_box_surface,
)
from .simulation import (
    DynamicGraspSimulator,
    ScenarioSpec,
    SimulationMetrics,
    build_default_scenarios,
)
from .visualization import LivePreviewWindow, render_preview_frame

__all__ = [
    # Config
    "RobotConfig",
    "CameraConfig",
    "EKFConfig",
    "ObstacleFieldConfig",
    "CBFQPConfig",
    "InterceptConfig",
    "AnyGraspConfig",
    "PlaceConfig",
    "PathPlannerConfig",
    "ProjectConfig",
    "load_config",
    # Plug-and-play high-level skill modules
    "PerceptionModule",
    "ObstacleAvoidanceModule",
    "AvoidanceState",
    "GraspingModule",
    "PlacementModule",
    "VoxelPathPlanner",
    "PathPlanResult",
    "GuidedCommand",
    "ManipulationPipeline",
    "DynamicGraspRunner",
    "RunnerReport",
    # Hardware & brakeless safety
    "RobotInterface",
    "RebotArmAdapter",
    "MockRebotArm",
    "RSForceGripperController",
    "MockGemini2Camera",
    "CameraGrabber",
    "open_camera",
    "cradle_zero_fade",
    "generate_cosine_ramp",
    "safe_home_arm",
    # Perception & SE(3) EKF
    "EKFState",
    "SE3EKF",
    "skew",
    "vee",
    "so3_exp",
    "so3_log",
    "so3_left_jacobian",
    "so3_right_jacobian",
    "so3_left_jacobian_inv",
    "se3_from_rp",
    "se3_inv",
    "project_to_so3",
    "CameraCalibration",
    "TrackResult",
    "PoseTracker6D",
    "ArUcoDepthTracker",
    "Open3DPointCloudICPTracker",
    "YoloEICPTracker",
    "FoundationPoseClientTracker",
    "AsyncTrackerWorker",
    "load_calibration",
    "create_tracker",
    # Avoidance & CBF-QP
    "ArmKinematics",
    "CBFQPController",
    "CBFQPResult",
    "ControlPointObstacle",
    "ObstacleQueryResult",
    "ObstacleFieldProcessor",
    "fast_voxel_downsample",
    "detect_near_lens_intrusion",
    "is_target_corridor_clear",
    # Grasping & AnyGrasp
    "AnyGraspCandidate",
    "AnyGrasp6DPlan",
    "AnyGraspWorker",
    "resolve_attach_mode",
    "graspnet_rotation_to_rebot_tcp_rotation",
    "canonicalize_parallel_gripper_tcp_rotation",
    "fuse_depth_frames",
    "width_to_gripper_open_rad",
    "solve_pinocchio_ik",
    "solve_chained_pinocchio_ik",
    "select_best_anygrasp_plan",
    # Placement
    "PlacePlan",
    "estimate_container_center_and_extent",
    "build_place_plan_from_xyz",
    "build_place_plan_from_detection",
    # State machine & 3D Path Planner
    "InterceptState",
    "InterceptCommand",
    "InterceptPlanner",
    "compute_grasp_orientation",
    "ObstacleBox",
    "extract_obstacle_boxes",
    "sample_obstacle_box_surface",
    "PathPlanResult",
    "GuidedCommand",
    "VoxelPathPlanner",
    # Visualization & Simulation
    "LivePreviewWindow",
    "render_preview_frame",
    "ScenarioSpec",
    "SimulationMetrics",
    "DynamicGraspSimulator",
    "build_default_scenarios",
]

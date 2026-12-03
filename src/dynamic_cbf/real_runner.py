"""Backward-compatible facade re-exporting hardware, avoidance, perception, and pipeline symbols.

New code should prefer importing directly from the layered subpackages:
  - `dynamic_cbf.hardware`     (RobotInterface, RebotArmAdapter, MockRebotArm, safe_home_arm)
  - `dynamic_cbf.perception`   (PerceptionModule, SE3EKF, trackers)
  - `dynamic_cbf.avoidance`    (ObstacleAvoidanceModule, CBFQPController, ObstacleFieldProcessor)
  - `dynamic_cbf.grasping`     (GraspingModule, AnyGraspWorker, AnyGrasp6DPlan)
  - `dynamic_cbf.placement`    (PlacementModule, PlacePlan)
  - `dynamic_cbf.planning`     (ManipulationPipeline, DynamicGraspRunner, InterceptPlanner)
"""

from .avoidance.shield import is_target_corridor_clear
from .hardware.camera import CameraGrabber, MockGemini2Camera, _CameraGrabber
from .hardware.robot import (
    MockRebotArm,
    RebotArmAdapter,
    RobotInterface,
    RSForceGripperController,
)
from .hardware.safety_motion import cradle_zero_fade, generate_cosine_ramp, safe_home_arm
from .perception.manager import AsyncTrackerWorker, _AsyncTrackerWorker
from .planning.pipeline import DynamicGraspRunner, ManipulationPipeline, RunnerReport

__all__ = [
    "cradle_zero_fade",
    "generate_cosine_ramp",
    "safe_home_arm",
    "RSForceGripperController",
    "RobotInterface",
    "RebotArmAdapter",
    "MockRebotArm",
    "MockGemini2Camera",
    "CameraGrabber",
    "_CameraGrabber",
    "AsyncTrackerWorker",
    "_AsyncTrackerWorker",
    "is_target_corridor_clear",
    "RunnerReport",
    "DynamicGraspRunner",
    "ManipulationPipeline",
]

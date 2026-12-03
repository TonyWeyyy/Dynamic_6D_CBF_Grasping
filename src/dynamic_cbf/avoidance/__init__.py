"""Real-time multi-link obstacle avoidance & CBF-QP safety shield layer."""

from .cbf_qp import (
    ArmKinematics,
    CBFQPController,
    CBFQPResult,
    ControlPointSpec,
    solve_preconditioned_qp,
)
from .obstacle_field import (
    ControlPointObstacle,
    ObstacleFieldProcessor,
    ObstacleQueryResult,
    detect_near_lens_intrusion,
    fast_voxel_downsample,
)
from .shield import AvoidanceState, ObstacleAvoidanceModule, is_target_corridor_clear

__all__ = [
    "ControlPointSpec",
    "ArmKinematics",
    "CBFQPController",
    "CBFQPResult",
    "solve_preconditioned_qp",
    "ControlPointObstacle",
    "ObstacleFieldProcessor",
    "ObstacleQueryResult",
    "detect_near_lens_intrusion",
    "fast_voxel_downsample",
    "is_target_corridor_clear",
    "AvoidanceState",
    "ObstacleAvoidanceModule",
]

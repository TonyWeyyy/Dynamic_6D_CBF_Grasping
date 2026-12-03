"""Backward-compatible facade for `dynamic_cbf.avoidance.obstacle_field`."""

from .avoidance.obstacle_field import (
    ControlPointObstacle,
    ObstacleFieldProcessor,
    ObstacleQueryResult,
    detect_near_lens_intrusion,
    fast_voxel_downsample,
)

__all__ = [
    "ControlPointObstacle",
    "ObstacleQueryResult",
    "ObstacleFieldProcessor",
    "fast_voxel_downsample",
    "detect_near_lens_intrusion",
]

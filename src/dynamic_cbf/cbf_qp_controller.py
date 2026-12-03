"""Backward-compatible facade for `dynamic_cbf.avoidance.cbf_qp`."""

from .avoidance.cbf_qp import (
    ArmKinematics,
    CBFQPController,
    CBFQPResult,
    ControlPointSpec,
    solve_preconditioned_qp,
)

__all__ = [
    "ControlPointSpec",
    "ArmKinematics",
    "CBFQPController",
    "CBFQPResult",
    "solve_preconditioned_qp",
]

"""Backward-compatible facade for `dynamic_cbf.simulation.benchmark`."""

from .simulation.benchmark import (
    DynamicGraspSimulator,
    ScenarioSpec,
    SimulationMetrics,
    build_default_scenarios,
)

__all__ = [
    "ScenarioSpec",
    "SimulationMetrics",
    "DynamicGraspSimulator",
    "build_default_scenarios",
]

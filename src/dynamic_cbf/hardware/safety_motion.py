"""Brakeless safe-motion primitives for Seeed reBot Arm B601-RS.

Provides zero-endpoint-velocity cosine-ramp joint trajectory generation,
cradle gravity-feedforward fade-out, and mandatory 7-axis lockstep safe-home
before motor disable.
"""

from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

import numpy as np


def _smoothstep01(x: float) -> float:
    u = float(np.clip(x, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def cradle_zero_fade(q_arm: np.ndarray) -> float:
    """Smoothly fade gravity feedforward to 0 as B601-RS lowers onto zero cradle.

    Matches rs_controller.cradle_zero_fade: 0.0 when max(|q2|, |q3|) <= 0.03 rad,
    1.0 when >= 0.13 rad, preventing upward spring/float before motor disable.
    """
    q = np.asarray(q_arm, dtype=np.float64).reshape(-1)
    if q.size < 3:
        return 0.0
    lift = max(abs(float(q[1])), abs(float(q[2])))
    return _smoothstep01((lift - 0.03) / 0.10)


def generate_cosine_ramp(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    max_vel_rad_s: float = 0.35,
    rate_hz: float = 100.0,
    min_duration_s: float = 0.8,
) -> np.ndarray:
    """Generate zero-endpoint-velocity cosine-ramp joint trajectory.

    Analytical peak joint speed:
        max |dq/dt| = (pi / (2 * T)) * ||q_goal - q_start||_inf <= max_vel_rad_s.
    """
    q0 = np.asarray(q_start, dtype=np.float64).reshape(-1)
    q1 = np.asarray(q_goal, dtype=np.float64).reshape(-1)
    max_vel = min(max(float(max_vel_rad_s), 1e-3), 1.00)
    delta_max = float(np.max(np.abs(q1 - q0)))
    if delta_max < 1e-4:
        return q1[None, :].copy()
    duration = max(float(min_duration_s), (0.5 * np.pi) * delta_max / max_vel)
    n_steps = max(2, int(np.ceil(duration * rate_hz)))
    s = np.linspace(0.0, 1.0, n_steps)
    alpha = 0.5 * (1.0 - np.cos(np.pi * s))
    return q0[None, :] + alpha[:, None] * (q1 - q0)[None, :]


def safe_home_arm(
    get_q_fn: Callable[[], np.ndarray],
    set_q_fn: Callable[[np.ndarray], None],
    park_q: np.ndarray,
    max_vel_rad_s: float = 0.35,
    rate_hz: float = 100.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    settle_steps: Optional[int] = None,
    get_gripper_fn: Optional[Callable[[], float]] = None,
    set_targets_fn: Optional[Callable[[np.ndarray, float], None]] = None,
    gripper_park_rad: float = 0.0,
    gripper_max_vel_rad_s: float = 1.5,
) -> Tuple[np.ndarray, int]:
    """Read current robot joints (and gripper) and smoothly cosine-ramp to park pose before motor disable."""
    q_curr = np.asarray(get_q_fn(), dtype=np.float64).reshape(-1)[: len(park_q)]
    park = np.asarray(park_q, dtype=np.float64).reshape(-1)
    arm_delta = float(np.max(np.abs(park - q_curr)))

    use_gripper = set_targets_fn is not None and get_gripper_fn is not None
    g_start = float(get_gripper_fn()) if use_gripper else float(gripper_park_rad)
    g_goal = float(gripper_park_rad)
    g_delta = abs(g_goal - g_start) if use_gripper else 0.0

    min_dur = (
        3.0
        if (sleep_fn is time.sleep and (arm_delta > 0.15 or g_delta > 0.3))
        else 0.8
    )
    arm_dur = (0.5 * np.pi) * arm_delta / min(max(float(max_vel_rad_s), 1e-3), 1.00)
    g_dur = (0.5 * np.pi) * g_delta / max(float(gripper_max_vel_rad_s), 1e-3)
    eff_dur = max(min_dur, arm_dur, g_dur)

    if arm_delta < 1e-4 and g_delta < 1e-4:
        traj = park[None, :].copy()
        g_traj = np.array([g_goal], dtype=np.float64)
    else:
        n_steps = max(2, int(np.ceil(eff_dur * rate_hz)))
        s = np.linspace(0.0, 1.0, n_steps)
        alpha = 0.5 * (1.0 - np.cos(np.pi * s))
        traj = q_curr[None, :] + alpha[:, None] * (park - q_curr)[None, :]
        g_traj = g_start + alpha * (g_goal - g_start)

    dt = 1.0 / max(1.0, float(rate_hz))
    for i, q_wp in enumerate(traj):
        if use_gripper:
            set_targets_fn(q_wp, float(g_traj[i]))
        else:
            set_q_fn(q_wp)
        sleep_fn(dt)

    n_min_settle = (
        (35 if sleep_fn is time.sleep else 0)
        if settle_steps is None
        else max(0, int(settle_steps))
    )
    extra_steps = 0
    for _ in range(n_min_settle):
        if use_gripper:
            set_targets_fn(park, g_goal)
        else:
            set_q_fn(park)
        sleep_fn(dt)
        extra_steps += 1

    if sleep_fn is time.sleep:
        max_extra = int(round(2.5 / dt))
        for _ in range(max_extra):
            q_now = np.asarray(get_q_fn(), dtype=np.float64).reshape(-1)[: len(park)]
            arm_settled = float(np.max(np.abs(q_now - park))) <= 0.025
            grip_settled = (
                True
                if not use_gripper
                else abs(float(get_gripper_fn()) - g_goal) <= 0.10
            )
            if arm_settled and grip_settled:
                break
            if use_gripper:
                set_targets_fn(park, g_goal)
            else:
                set_q_fn(park)
            sleep_fn(dt)
            extra_steps += 1

    return traj, int(traj.shape[0] + extra_steps)


__all__ = ["cradle_zero_fade", "generate_cosine_ramp", "safe_home_arm"]

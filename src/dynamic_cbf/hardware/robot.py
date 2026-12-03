"""Robot arm and 3-stage force-controlled gripper drivers (real B601-RS & mock).

Encapsulates the 500 Hz CAN MIT motor loop, Pinocchio gravity feedforward with
cradle zero fade, and 3-stage torque-closing/tightening/holding RS gripper
behind a clean `RobotInterface` contract so upper-level modules (avoidance,
grasping, placement, planning) remain hardware-agnostic.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import pinocchio as pin

from ..config import ProjectConfig, RobotConfig
from .safety_motion import cradle_zero_fade


class RSForceGripperController:
    """3-stage torque-closing, post-contact tightening, and holding controller for B601-RS.

    Ported from `rebot_grasp.drivers.robot.grasp_driver.GraspDriver` (`rs` config):
      - `POSITION`: MIT position tracking (`kp=5.0, kd=1.0, tau=0.0`).
      - `CLOSING`: pure torque closing (`kp=0.0, kd=0.35, tau=-1.5 Nm`) until the jaw
        moves >= 0.30 rad AND hits torque load (`|torq| > 0.35 * 1.5`) or stalls (`|vel| < 0.20`).
        Rejects empty closes hitting `hard_stop_rad = -0.65 rad`.
      - `TIGHTENING`: drives `0.20 rad` past first contact (`kp=5.0, kd=1.0, tau=-0.8 Nm`)
        with `0.30 s` timeout so compliant fingers firmly lock onto the object.
      - `HOLDING`: continuously maintains `kp=5.0, kd=1.0, tau=-0.8 Nm` throughout retreat/transfer.
    """

    STATE_POSITION = "POSITION"
    STATE_CLOSING = "CLOSING"
    STATE_TIGHTENING = "TIGHTENING"
    STATE_HOLDING = "HOLDING"

    def __init__(self, robot_cfg: RobotConfig) -> None:
        self.cfg = robot_cfg
        self._lock = threading.Lock()
        self._open_soft_limit = 0.98 * abs(float(robot_cfg.gripper_angle_open_rad))
        self._hard_stop = float(robot_cfg.gripper_hard_stop_rad)
        self._tau_max = abs(float(robot_cfg.gripper_tau_max_nm))
        self._close_torque = -min(abs(float(robot_cfg.gripper_close_torque_nm)), self._tau_max)
        self._hold_torque = -min(abs(float(robot_cfg.gripper_hold_torque_nm)), self._tau_max)
        self._post_contact_close = float(
            np.clip(float(robot_cfg.gripper_post_contact_close_rad), 0.0, 0.30)
        )
        self._kp_move = float(robot_cfg.gripper_kp_move)
        self._kd_move = float(robot_cfg.gripper_kd_move)
        self._kd_close = float(robot_cfg.gripper_kd_close)
        self._stall_vel = float(robot_cfg.gripper_stall_vel_rad_s)
        self._contact_torque_ratio = float(robot_cfg.gripper_contact_torque_ratio)
        self._startup_dist = float(robot_cfg.gripper_startup_dist_rad)
        self._post_contact_arrive_tol = float(robot_cfg.gripper_post_contact_arrive_tol_rad)
        self._post_contact_timeout_s = float(robot_cfg.gripper_post_contact_timeout_s)
        self._force_close_timeout_s = float(robot_cfg.gripper_force_close_timeout_s)

        self._state = self.STATE_POSITION
        self._target_pos = float(robot_cfg.gripper_park_rad)
        self._start_pos = self._target_pos
        self._contact_pos = self._target_pos
        self._last_pos: Optional[float] = None
        self._close_start_s = 0.0
        self._tighten_deadline_s = 0.0
        self._grasp_result: Optional[bool] = None

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def grasp_result(self) -> Optional[bool]:
        with self._lock:
            return self._grasp_result

    def is_done(self) -> bool:
        with self._lock:
            return self._grasp_result is not None

    def is_holding(self, margin_rad: float = 0.05) -> bool:
        with self._lock:
            if self._state != self.STATE_HOLDING:
                return False
            if self._last_pos is None:
                return True
            return self._last_pos > (self._hard_stop + max(0.0, float(margin_rad)))

    def set_position_mode(self, target_rad: Optional[float] = None) -> None:
        with self._lock:
            if target_rad is not None:
                self._target_pos = float(
                    np.clip(target_rad, self._hard_stop, self._open_soft_limit)
                )
            elif self._last_pos is not None:
                self._target_pos = float(
                    np.clip(self._last_pos, self._hard_stop, self._open_soft_limit)
                )
            self._state = self.STATE_POSITION
            self._grasp_result = None

    def update_position_target(self, target_rad: float) -> None:
        """Update target position ONLY when currently in POSITION mode (never disrupts grasp)."""
        with self._lock:
            if self._state == self.STATE_POSITION:
                self._target_pos = float(
                    np.clip(target_rad, self._hard_stop, self._open_soft_limit)
                )

    def start_force_grasp(
        self,
        current_pos: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> None:
        now = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            start_p = (
                float(current_pos)
                if current_pos is not None
                else (self._last_pos if self._last_pos is not None else self._target_pos)
            )
            self._start_pos = start_p
            self._contact_pos = start_p
            self._close_start_s = now
            self._tighten_deadline_s = 0.0
            self._grasp_result = None
            self._state = self.STATE_CLOSING

    def _begin_tightening_locked(
        self, pos: float, now: float
    ) -> Tuple[float, float, float, float, float]:
        target = float(
            np.clip(pos - self._post_contact_close, self._hard_stop, self._open_soft_limit)
        )
        self._target_pos = target
        if self._post_contact_close <= 0.0 or abs(target - pos) <= 1e-6:
            self._state = self.STATE_HOLDING
            self._grasp_result = True
        else:
            self._state = self.STATE_TIGHTENING
            self._tighten_deadline_s = now + self._post_contact_timeout_s
            self._grasp_result = None
        return (target, 0.0, self._kp_move, self._kd_move, self._hold_torque)

    def step(
        self,
        pos_vel_torq: Optional[Tuple[float, float, float]],
        now_s: Optional[float] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Compute one 500 Hz MIT command tuple `(pos, vel, kp, kd, tau)`."""
        now = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            if pos_vel_torq is not None and np.isfinite(pos_vel_torq[0]):
                self._last_pos = float(pos_vel_torq[0])

            if self._state == self.STATE_POSITION:
                cmd = (self._target_pos, 0.0, self._kp_move, self._kd_move, 0.0)

            elif self._state == self.STATE_CLOSING:
                cmd = (0.0, 0.0, 0.0, self._kd_close, self._close_torque)
                if pos_vel_torq is not None and all(np.isfinite(v) for v in pos_vel_torq):
                    pos, vel, torq = (
                        float(pos_vel_torq[0]),
                        float(pos_vel_torq[1]),
                        float(pos_vel_torq[2]),
                    )
                    self._contact_pos = pos
                    moved = abs(pos - self._start_pos) >= self._startup_dist
                    at_hard_stop = pos < self._hard_stop
                    torque_loaded = abs(torq) > (
                        self._contact_torque_ratio * abs(self._close_torque)
                    )
                    stopped = abs(vel) < self._stall_vel

                    if moved and torque_loaded and not at_hard_stop:
                        cmd = self._begin_tightening_locked(pos, now)
                    elif moved and stopped:
                        if at_hard_stop:
                            self._target_pos = 0.0
                            self._state = self.STATE_POSITION
                            self._grasp_result = False
                            cmd = (0.0, 0.0, self._kp_move, self._kd_move, 0.0)
                        else:
                            cmd = self._begin_tightening_locked(pos, now)

                if (
                    self._state == self.STATE_CLOSING
                    and (now - self._close_start_s) >= self._force_close_timeout_s
                ):
                    if self._contact_pos <= self._hard_stop + 0.05:
                        self._target_pos = 0.0
                        self._state = self.STATE_POSITION
                        self._grasp_result = False
                        cmd = (0.0, 0.0, self._kp_move, self._kd_move, 0.0)
                    else:
                        self._target_pos = float(
                            np.clip(self._contact_pos - 0.05, self._hard_stop, self._open_soft_limit)
                        )
                        self._state = self.STATE_HOLDING
                        self._grasp_result = True
                        cmd = (self._target_pos, 0.0, self._kp_move, self._kd_move, self._hold_torque)

            elif self._state == self.STATE_TIGHTENING:
                cmd = (self._target_pos, 0.0, self._kp_move, self._kd_move, self._hold_torque)
                arrived = False
                if pos_vel_torq is not None and np.isfinite(pos_vel_torq[0]):
                    pos = float(pos_vel_torq[0])
                    self._contact_pos = pos
                    arrived = abs(pos - self._target_pos) <= self._post_contact_arrive_tol
                if arrived or now >= self._tighten_deadline_s:
                    self._state = self.STATE_HOLDING
                    self._grasp_result = True

            else:  # STATE_HOLDING
                cmd = (self._target_pos, 0.0, self._kp_move, self._kd_move, self._hold_torque)

        pos_cmd = float(np.clip(cmd[0], self._hard_stop, self._open_soft_limit))
        tau_cmd = float(np.clip(cmd[4], -self._tau_max, self._tau_max))
        return (pos_cmd, float(cmd[1]), float(cmd[2]), float(cmd[3]), tau_cmd)


class RobotInterface:
    """Minimal unified hardware contract shared by RebotArmAdapter and MockRebotArm."""

    def connect(self) -> None:
        raise NotImplementedError

    def get_arm_positions(self) -> np.ndarray:
        raise NotImplementedError

    def get_gripper_position(self) -> float:
        raise NotImplementedError

    def set_targets(
        self,
        q_arm: np.ndarray,
        gripper_rad: float,
        dq_arm: Optional[np.ndarray] = None,
    ) -> None:
        raise NotImplementedError

    def start_force_grasp(self) -> None:
        return None

    def set_gripper_position_mode(self, target_rad: Optional[float] = None) -> None:
        del target_rad
        return None

    def is_grasp_done(self) -> Optional[bool]:
        return None

    def is_holding(self) -> bool:
        return False

    def gripper_state_label(self) -> str:
        return "POS"

    def disable_and_disconnect(self) -> None:
        raise NotImplementedError


class RebotArmAdapter(RobotInterface):
    """Adapter around Seeed reBotArm_control_py.actuator.RebotArm (500 Hz CAN loop)."""

    def __init__(self, cfg: ProjectConfig) -> None:
        self.cfg = cfg
        self._arm: Any = None
        self._gripper_motor: Any = None
        self._lock = threading.Lock()
        self._target_arm = cfg.robot.park_q.copy()
        self._latest_q = cfg.robot.park_q.copy()
        self._target_vel = np.zeros(cfg.robot.arm_dof, dtype=np.float64)
        self._target_gripper = float(cfg.robot.gripper_open_rad)
        self._latest_gripper = float(cfg.robot.gripper_park_rad)
        self._connected = False
        self._gripper_ctrl = RSForceGripperController(cfg.robot)
        self._force_grasp_active = False

        self._pin_model = pin.buildModelFromUrdf(cfg.robot.urdf_path)
        self._pin_data = self._pin_model.createData()
        self._gravity_tau_limit = np.array(
            [18.0, 28.0, 28.0, 10.0, 10.0, 10.0], dtype=np.float64
        )[: cfg.robot.arm_dof]
        self._prev_tau_ff = np.zeros(cfg.robot.arm_dof, dtype=np.float64)
        self._loop_start_mono: Optional[float] = None
        self._gravity_ramp_in_s = 0.50
        self._gravity_slew_nm_s = 30.0

    def _compute_gravity_ff(self, q_arm: np.ndarray, dt: float) -> np.ndarray:
        arm_dof = self.cfg.robot.arm_dof
        ramp_in = (
            1.0
            if self._loop_start_mono is None
            else min(
                1.0, max(0.0, (time.monotonic() - self._loop_start_mono) / self._gravity_ramp_in_s)
            )
        )
        zfade = cradle_zero_fade(q_arm)
        eff_scale = ramp_in * zfade

        target = np.zeros(arm_dof, dtype=np.float64)
        if eff_scale > 1e-4:
            q_pad = np.zeros(self._pin_model.nq, dtype=np.float64)
            n_copy = min(arm_dof, self._pin_model.nq)
            q_pad[:n_copy] = q_arm[:n_copy]
            tau_raw = pin.computeGeneralizedGravity(self._pin_model, self._pin_data, q_pad)[:arm_dof]
            tau_raw = tau_raw.copy()
            tau_raw[0] = 0.0
            target = np.clip(
                tau_raw * eff_scale,
                -self._gravity_tau_limit,
                self._gravity_tau_limit,
            )

        max_step = max(1e-3, self._gravity_slew_nm_s * max(float(dt), 1e-4))
        delta = np.clip(target - self._prev_tau_ff, -max_step, max_step)
        out = self._prev_tau_ff + delta
        out[(target == 0.0) & (np.abs(out) < 1e-3)] = 0.0
        out[0] = 0.0
        self._prev_tau_ff = out
        return out

    def _prime_feedback(self, timeout_s: float = 1.0) -> np.ndarray:
        """Poll motor feedback until all arm motors report valid initial positions."""
        arm_dof = self.cfg.robot.arm_dof
        motor_map = getattr(self._arm, "_motor_map", None)
        arm_names = (
            getattr(self._arm.arm, "joint_names", []) if hasattr(self._arm, "arm") else []
        )
        deadline = time.monotonic() + timeout_s
        pos = np.asarray(self._arm.get_state()[0], dtype=np.float64)
        while time.monotonic() < deadline:
            pos = np.asarray(self._arm.get_state()[0], dtype=np.float64)
            states_ready = (
                not motor_map
                or not arm_names
                or all(
                    motor_map[name].get_state() is not None
                    for name in arm_names
                    if name in motor_map
                )
            )
            if states_ready and pos.size >= arm_dof and np.isfinite(pos[:arm_dof]).all():
                break
            time.sleep(0.02)
        if pos.size < arm_dof or not np.isfinite(pos[:arm_dof]).all():
            raise RuntimeError(f"Invalid initial B601-RS joint feedback: {pos}")
        return pos

    def connect(self) -> None:
        sdk_root = str(Path(self.cfg.robot.sdk_root))
        if sdk_root not in sys.path:
            sys.path.insert(0, sdk_root)
        from reBotArm_control_py.actuator import RebotArm

        arm_dof = self.cfg.robot.arm_dof
        self._arm = RebotArm(self.cfg.robot.hardware_yaml)
        self._arm.connect()
        self._arm.arm.mode_mit(kp=self._arm.arm._mit_kp, kd=self._arm.arm._mit_kd)
        self._arm.arm.enable()
        if self._arm.has_gripper:
            self._arm.gripper.mode_mit()
            self._arm.gripper.enable()
            mm = getattr(self._arm.gripper, "_mm", None)
            jnames = getattr(self._arm.gripper, "joint_names", [])
            if isinstance(mm, dict) and jnames and jnames[0] in mm:
                self._gripper_motor = mm[jnames[0]]

        pos = self._prime_feedback(timeout_s=1.0)
        q_now = pos[:arm_dof].copy()
        with self._lock:
            self._target_arm = q_now.copy()
            self._latest_q = q_now.copy()
            self._target_vel = np.zeros(arm_dof, dtype=np.float64)
            if self._arm.has_gripper and pos.size > arm_dof:
                self._target_gripper = float(pos[arm_dof])
                self._latest_gripper = float(pos[arm_dof])
        self._gripper_ctrl.set_position_mode(self._latest_gripper)
        self._force_grasp_active = False

        self._prev_tau_ff[:] = 0.0
        self._loop_start_mono = time.monotonic()

        def _loop(r: Any, dt: float) -> None:
            raw_state = r.get_state(request_feedback=False)
            state_pos = np.asarray(raw_state[0], dtype=np.float64)
            state_vel = (
                np.asarray(raw_state[1], dtype=np.float64)
                if len(raw_state) > 1 and raw_state[1] is not None
                else None
            )
            state_tau = (
                np.asarray(raw_state[2], dtype=np.float64)
                if len(raw_state) > 2 and raw_state[2] is not None
                else None
            )

            g_pvt: Optional[Tuple[float, float, float]] = None
            if r.has_gripper:
                if self._gripper_motor is not None:
                    st = self._gripper_motor.get_state()
                    if st is not None:
                        g_pvt = (float(st.pos), float(st.vel), float(st.torq))
                if g_pvt is None and state_pos.size > arm_dof and np.isfinite(state_pos[arm_dof]):
                    gv = (
                        float(state_vel[arm_dof])
                        if (state_vel is not None and state_vel.size > arm_dof)
                        else 0.0
                    )
                    gt = (
                        float(state_tau[arm_dof])
                        if (state_tau is not None and state_tau.size > arm_dof)
                        else 0.0
                    )
                    g_pvt = (float(state_pos[arm_dof]), gv, gt)

            with self._lock:
                if state_pos.size >= arm_dof and np.isfinite(state_pos[:arm_dof]).all():
                    self._latest_q = state_pos[:arm_dof].copy()
                if g_pvt is not None and np.isfinite(g_pvt[0]):
                    self._latest_gripper = float(g_pvt[0])
                q_grav = self._latest_q.copy()
                q_cmd = self._target_arm.copy()
                dq_cmd = self._target_vel.copy()
            tau_ff = self._compute_gravity_ff(q_grav, dt)
            r.arm.send_mit(
                q_cmd,
                vel=dq_cmd,
                kp=r.arm._mit_kp,
                kd=r.arm._mit_kd,
                tau=tau_ff,
            )
            if r.has_gripper:
                gp, gv, gkp, gkd, gtau = self._gripper_ctrl.step(g_pvt)
                r.gripper.send_mit(
                    np.array([gp], dtype=np.float64),
                    vel=np.array([gv], dtype=np.float64),
                    kp=np.array([gkp], dtype=np.float64),
                    kd=np.array([gkd], dtype=np.float64),
                    tau=np.array([gtau], dtype=np.float64),
                )

        self._arm.start_control_loop(_loop)
        self._connected = True

    def get_arm_positions(self) -> np.ndarray:
        if self._arm is not None and self._arm.control_loop_active:
            with self._lock:
                return self._latest_q.copy()
        pos = np.asarray(self._arm.get_state(request_feedback=False)[0], dtype=np.float64)
        return pos[: self.cfg.robot.arm_dof].copy()

    def get_gripper_position(self) -> float:
        with self._lock:
            if self._arm is not None:
                return float(self._latest_gripper)
            return float(self._target_gripper)

    def set_targets(
        self,
        q_arm: np.ndarray,
        gripper_rad: float,
        dq_arm: Optional[np.ndarray] = None,
    ) -> None:
        q_clipped = np.clip(
            np.asarray(q_arm, dtype=np.float64).reshape(self.cfg.robot.arm_dof),
            self.cfg.robot.q_lower,
            self.cfg.robot.q_upper,
        )
        if dq_arm is None:
            dq_clipped = np.zeros(self.cfg.robot.arm_dof, dtype=np.float64)
        else:
            v_lim = min(float(self.cfg.robot.hard_max_joint_vel_rad_s), 1.00)
            dq_clipped = np.clip(
                np.asarray(dq_arm, dtype=np.float64).reshape(self.cfg.robot.arm_dof),
                -v_lim,
                v_lim,
            )
        with self._lock:
            self._target_arm = q_clipped
            self._target_vel = dq_clipped
            self._target_gripper = float(gripper_rad)
        self._gripper_ctrl.update_position_target(float(gripper_rad))

    def start_force_grasp(self) -> None:
        self._force_grasp_active = True
        self._gripper_ctrl.start_force_grasp(current_pos=self.get_gripper_position())

    def set_gripper_position_mode(self, target_rad: Optional[float] = None) -> None:
        self._force_grasp_active = False
        tgt = self.get_gripper_position() if target_rad is None else float(target_rad)
        with self._lock:
            self._target_gripper = tgt
        self._gripper_ctrl.set_position_mode(tgt)

    def is_grasp_done(self) -> Optional[bool]:
        if not self._force_grasp_active:
            return None
        return self._gripper_ctrl.is_done()

    def is_holding(self) -> bool:
        return self._gripper_ctrl.is_holding()

    def gripper_state_label(self) -> str:
        st = self._gripper_ctrl.state
        return {"POSITION": "POS", "CLOSING": "CLOSE", "TIGHTENING": "TIGHT", "HOLDING": "HOLD"}.get(
            st, st
        )

    def disable_and_disconnect(self) -> None:
        if self._arm is not None and self._connected:
            try:
                self._arm.disconnect()
            finally:
                self._connected = False


class MockRebotArm(RobotInterface):
    """In-memory mock B601-RS arm recording command history and safety lifecycle."""

    def __init__(
        self,
        cfg: ProjectConfig,
        initial_q: Optional[np.ndarray] = None,
        simulate_force_gripper: bool = False,
        mock_object_contact_rad: float = 1.4,
    ) -> None:
        self.cfg = cfg
        self.q = (
            cfg.robot.park_q.copy()
            if initial_q is None
            else np.asarray(initial_q, dtype=np.float64).copy()
        )
        self.gripper_rad = float(cfg.robot.gripper_open_rad)
        self.connected = False
        self.disabled = False
        self.command_history: List[np.ndarray] = []
        self.gripper_history: List[float] = []
        self.force_grasp_calls: int = 0
        self._simulate_force = bool(simulate_force_gripper)
        self._mock_contact_rad = float(mock_object_contact_rad)
        self._force_active = False
        self._force_ticks = 0
        self._holding = False

    def connect(self) -> None:
        self.connected = True
        self.disabled = False

    def get_arm_positions(self) -> np.ndarray:
        return self.q.copy()

    def get_gripper_position(self) -> float:
        return float(self.gripper_rad)

    def set_targets(
        self,
        q_arm: np.ndarray,
        gripper_rad: float,
        dq_arm: Optional[np.ndarray] = None,
    ) -> None:
        del dq_arm
        q_next = np.clip(
            np.asarray(q_arm, dtype=np.float64).reshape(self.cfg.robot.arm_dof),
            self.cfg.robot.q_lower,
            self.cfg.robot.q_upper,
        )
        self.q = q_next
        if self._force_active:
            self._force_ticks += 1
            if self._force_ticks >= 12:
                self.gripper_rad = max(
                    self._mock_contact_rad - self.cfg.robot.gripper_post_contact_close_rad,
                    self.cfg.robot.gripper_hard_stop_rad,
                )
                self._holding = self.gripper_rad > (self.cfg.robot.gripper_hard_stop_rad + 0.05)
        else:
            self.gripper_rad = float(gripper_rad)
        self.command_history.append(q_next.copy())
        self.gripper_history.append(self.gripper_rad)

    def start_force_grasp(self) -> None:
        self.force_grasp_calls += 1
        if self._simulate_force:
            self._force_active = True
            self._force_ticks = 0
            self._holding = False

    def set_gripper_position_mode(self, target_rad: Optional[float] = None) -> None:
        self._force_active = False
        self._holding = False
        if target_rad is not None:
            self.gripper_rad = float(target_rad)

    def is_grasp_done(self) -> Optional[bool]:
        if not (self._simulate_force and self._force_active):
            return None
        return self._force_ticks >= 12

    def is_holding(self) -> bool:
        return self._holding

    def gripper_state_label(self) -> str:
        if not self._force_active:
            return "POS"
        return "HOLD" if self._holding else "CLOSE"

    def disable_and_disconnect(self) -> None:
        self.disabled = True
        self.connected = False


__all__ = [
    "RSForceGripperController",
    "RobotInterface",
    "RebotArmAdapter",
    "MockRebotArm",
]

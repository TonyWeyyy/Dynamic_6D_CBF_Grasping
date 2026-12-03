#!/usr/bin/env python3
"""Standalone Plug-and-Play 100 Hz Multi-Link CBF-QP Obstacle Avoidance Demo.

Demonstrates using ONLY `dynamic_cbf.avoidance.ObstacleAvoidanceModule` +
`dynamic_cbf.hardware` — completely independent of object trackers, AnyGrasp,
or placement! The arm holds an observation/patrol pose and actively dodges any
intruding human hand or dynamic obstacle at 100 Hz via multi-link CBF-QP, then
returns smoothly to its nominal pose when the obstacle withdraws.

Always executes mandatory 7-axis brakeless safe-home on Q/ESC/Ctrl+C or exit.

Usage:
    # Offline dry-run (MockRebotArm + synthetic approaching hand):
    python scripts/run_avoidance_only.py --mode dry-run --max-duration 4.0 --no-show

    # Real B601-RS + Gemini 2 interactive obstacle avoidance shield:
    python scripts/run_avoidance_only.py --mode real --max-vel 0.40 --max-duration 0
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
# Avoid ~/.local cmeel pinocchio 4.x colliding with rebotarm conda's libpinocchio 3.9
sys.path = [p for p in sys.path if "cmeel.prefix" not in p]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf.avoidance import ArmKinematics, ObstacleAvoidanceModule
from dynamic_cbf.config import load_config
from dynamic_cbf.hardware import (
    CameraGrabber,
    MockRebotArm,
    RebotArmAdapter,
    generate_cosine_ramp,
    open_camera,
    safe_home_arm,
)
from dynamic_cbf.perception import load_calibration, se3_from_rp
from dynamic_cbf.visualization import LivePreviewWindow, render_preview_frame


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Standalone Plug-and-Play Multi-Link CBF-QP Obstacle Avoidance Demo"
    )
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--mode", choices=["dry-run", "real"], default="dry-run")
    parser.add_argument(
        "--patrol",
        action="store_true",
        help="Gently sway left/right around ready_q while actively dodging obstacles.",
    )
    parser.add_argument("--max-duration", type=float, default=6.0, help="Seconds (0 = until Ctrl+C/Q).")
    parser.add_argument("--max-vel", type=float, default=None, help="Max joint velocity cap (rad/s).")
    parser.add_argument("--show", dest="show_window", action="store_true", default=None)
    parser.add_argument("--no-show", dest="show_window", action="store_false")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.max_vel is not None:
        cfg.robot.max_joint_vel_rad_s = min(
            max(0.05, float(args.max_vel)), cfg.robot.hard_max_joint_vel_rad_s, 1.00
        )

    show_win = (args.mode == "real") if args.show_window is None else bool(args.show_window)
    is_fast_dry = args.mode == "dry-run"
    sleep_fn = (lambda _dt: None) if is_fast_dry else time.sleep
    dt = 1.0 / cfg.robot.control_rate_hz
    vision_stride = max(1, int(round(cfg.robot.control_rate_hz / cfg.camera.fps)))

    calib = load_calibration(cfg.camera.intrinsics_path, cfg.camera.hand_eye_path)
    T_comp = np.eye(4, dtype=np.float64)
    if args.mode == "real":
        T_comp[:3, 3] = np.asarray(cfg.camera.hand_eye_compensation_m, dtype=np.float64).reshape(3)

    kin = ArmKinematics(
        urdf_path=cfg.robot.urdf_path,
        ee_frame=cfg.robot.ee_frame,
        arm_dof=cfg.robot.arm_dof,
        control_points=cfg.cbf_qp.control_points,
        q_lower=cfg.robot.q_lower,
        q_upper=cfg.robot.q_upper,
    )
    # Plug in ONLY ObstacleAvoidanceModule (no tracker, no AnyGrasp, no placement!)
    shield = ObstacleAvoidanceModule.from_config(
        cfg, kin, enabled=True, enable_near_lens_guard=(args.mode == "real")
    )
    robot = RebotArmAdapter(cfg) if args.mode == "real" else MockRebotArm(cfg)

    stop_event = threading.Event()
    def _sig(_s: int, _f: Any) -> None:
        stop_event.set()
    prev_int = signal.signal(signal.SIGINT, _sig)
    prev_term = signal.signal(signal.SIGTERM, _sig)

    cam = None
    grabber: Optional[CameraGrabber] = None
    preview: Optional[LivePreviewWindow] = None
    robot_connected = False
    qp_times: List[float] = []
    min_clr = float("inf")
    max_dq = 0.0
    steps = 0
    safe_home_steps = 0

    try:
        print(
            f"[run_avoidance_only] mode={args.mode} patrol={args.patrol} show={show_win} "
            f"max_vel={cfg.robot.max_joint_vel_rad_s:.2f} rad/s"
        )
        robot.connect()
        robot_connected = True
        cam = open_camera(cfg, calib, mode=args.mode)
        if args.mode == "real":
            grabber = CameraGrabber(cam)
            grabber.start()
        if show_win:
            preview = LivePreviewWindow(title="B601-RS Standalone CBF-QP Avoidance Shield")
            preview.start()

        q_init = robot.get_arm_positions()
        ready_traj = generate_cosine_ramp(
            q_init, cfg.robot.ready_q, max_vel_rad_s=cfg.robot.safe_home_vel_rad_s, rate_hz=cfg.robot.control_rate_hz
        )
        for q_wp in ready_traj:
            if stop_event.is_set() or (preview is not None and preview.stop_requested):
                break
            robot.set_targets(q_wp, cfg.robot.gripper_open_rad)
            sleep_fn(dt)

        T_ready = kin.get_ee_pose(cfg.robot.ready_q)
        q_cmd = ready_traj[-1].copy()
        dq_prev = np.zeros(cfg.robot.arm_dof, dtype=np.float64)
        last_seq = 0
        last_log_t = -1.0
        max_steps = int(round(args.max_duration / dt))
        t0 = time.monotonic()
        next_tick = t0

        while not stop_event.is_set():
            if preview is not None and preview.stop_requested:
                break
            if is_fast_dry:
                if steps >= max_steps:
                    break
                t_sim = steps * dt
            else:
                t_sim = time.monotonic() - t0
                if args.max_duration > 0.0 and t_sim >= args.max_duration:
                    break

            q_curr = robot.get_arm_positions()
            T_ee = kin.get_ee_pose(q_curr)
            T_cam2base = T_comp @ T_ee @ calib.T_cam2tcp

            color_bgr = None
            depth_mm = None
            if grabber is not None:
                new_seq, color_bgr, depth_mm = grabber.get_latest(last_seq)
                if new_seq > last_seq:
                    last_seq = new_seq
            elif steps % vision_stride == 0:
                color_bgr, depth_mm, _ = cam.render_frame(T_cam2base, t_sim)

            if color_bgr is not None and depth_mm is not None:
                shield.update_from_depth(
                    depth_mm,
                    calib.K,
                    T_cam2base,
                    q_curr,
                    t_sim,
                    color_bgr=color_bgr,
                    T_ee=T_ee,
                )

            p_des = T_ready[:3, 3].copy()
            if args.patrol:
                p_des[1] += 0.08 * np.sin(0.8 * t_sim)
            T_des = se3_from_rp(T_ready[:3, :3], p_des)

            qp_res = shield.compute_safe_velocity(
                q_curr,
                T_des,
                q_posture=cfg.robot.ready_q,
                dq_prev=(None if is_fast_dry else dq_prev),
                dt_step=(None if is_fast_dry else dt),
                allow_evasion_boost=(args.mode == "real"),
            )
            dq_safe = qp_res.dq_safe
            qp_times.append(qp_res.solve_time_ms)
            clr_now = shield.current_clearance_m()
            min_clr = min(min_clr, clr_now)
            max_dq = max(max_dq, float(np.max(np.abs(dq_safe))))

            q_cmd = np.clip(q_cmd + dq_safe * dt, q_curr - 0.18, q_curr + 0.18)
            q_cmd = np.clip(q_cmd, kin.q_lower, kin.q_upper)
            robot.set_targets(q_cmd, cfg.robot.gripper_open_rad, dq_arm=dq_safe)
            dq_prev = dq_safe
            steps += 1

            if preview is not None and preview.active and color_bgr is not None and depth_mm is not None:
                c_pt, c_fr = shield.closest_obstacle_info()
                frame = render_preview_frame(
                    color_bgr,
                    depth_mm,
                    calib.K,
                    T_cam2base,
                    state="AVOIDANCE_SHIELD",
                    tracker_type="none",
                    ee_z_m=float(T_ee[2, 3]),
                    obs_points_base=(
                        shield.latest_obs.obstacle_points_base if shield.latest_obs is not None else None
                    ),
                    closest_obs_point=c_pt,
                    closest_obs_frame=c_fr,
                    min_clr_m=clr_now,
                    qp_ms=qp_res.solve_time_ms,
                    dq_max=float(np.max(np.abs(dq_safe))),
                    fps=preview.fps,
                    depth_min_m=cfg.camera.depth_min_m,
                    show_depth_pip=preview.show_depth_pip,
                )
                preview.update(frame)

            if args.mode == "real" and (t_sim - last_log_t >= 0.50):
                last_log_t = t_sim
                n_obs = (
                    int(shield.latest_obs.obstacle_points_base.shape[0])
                    if shield.latest_obs is not None
                    else 0
                )
                clr_s = f"{clr_now * 1000.0:.1f}mm" if np.isfinite(clr_now) else "inf"
                print(
                    f"  [t={t_sim:5.2f}s] ee_z={T_ee[2, 3]:.3f}m obs={n_obs} "
                    f"clr={clr_s} dq={float(np.max(np.abs(dq_safe))):.3f} qp={qp_res.solve_time_ms:.2f}ms"
                )

            if not is_fast_dry:
                next_tick += dt
                rem = next_tick - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)
                elif rem < -dt:
                    next_tick = time.monotonic()
    finally:
        if grabber is not None:
            grabber.stop(timeout_s=1.0)
        try:
            if robot_connected:
                robot.set_gripper_position_mode(robot.get_gripper_position())
                _, safe_home_steps = safe_home_arm(
                    get_q_fn=robot.get_arm_positions,
                    set_q_fn=lambda q_wp: robot.set_targets(q_wp, cfg.robot.gripper_park_rad),
                    park_q=cfg.robot.park_q,
                    max_vel_rad_s=cfg.robot.safe_home_vel_rad_s,
                    rate_hz=cfg.robot.control_rate_hz,
                    sleep_fn=sleep_fn,
                    get_gripper_fn=robot.get_gripper_position,
                    set_targets_fn=lambda q_wp, g_wp: robot.set_targets(q_wp, g_wp),
                    gripper_park_rad=cfg.robot.gripper_park_rad,
                )
        finally:
            robot.disable_and_disconnect()
            if cam is not None:
                cam.close()
            if preview is not None:
                preview.close()
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

    clr_str = f"{min_clr * 1000.0:.1f} mm" if min_clr < 1e6 else "inf"
    print(
        "\n=== Standalone Avoidance Shield Summary ===\n"
        f"  Mode                  : {args.mode}\n"
        f"  Control Steps         : {steps}\n"
        f"  Avg QP Solve Time     : {float(np.mean(qp_times)) if qp_times else 0.0:.3f} ms\n"
        f"  Max Joint Velocity    : {max_dq:.3f} rad/s\n"
        f"  Min Obstacle Clearance: {clr_str}\n"
        f"  Safe Home Steps       : {safe_home_steps}\n"
    )
    return 0 if safe_home_steps > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

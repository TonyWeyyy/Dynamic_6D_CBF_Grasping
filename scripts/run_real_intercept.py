#!/usr/bin/env python3
"""Real B601-RS + Orbbec Gemini 2 dynamic 6D CBF-QP intercept grasping entry point.

Usage:
    # 1. Safe hardware-free dry-run (synthetic ArUco + depth + intruding hand + safe_home)
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py --mode dry-run --tracker aruco

    # 2. Live perception & obstacle check at ready_q (no intercept motion, Ctrl+C to 7-axis park)
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
        --mode real --tracker aruco --hold-only --max-vel 0.25 --max-duration 0

    # 3. Real B601-RS + Orbbec Gemini 2 dynamic CBF-QP intercept (Ctrl+C -> 7-axis safe_home)
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
        --mode real --tracker aruco --max-vel 0.40 --max-duration 0
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
        --mode real --tracker yoloe_icp --target "green block" --max-vel 0.40 --max-duration 0
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
        --mode real --tracker icp --max-vel 0.35 --max-duration 0
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
        --mode real --tracker foundationpose --max-vel 0.45 --max-duration 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
# Avoid ~/.local cmeel pinocchio 4.x colliding with rebotarm conda's libpinocchio 3.9
sys.path = [p for p in sys.path if "cmeel.prefix" not in p]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf.config import load_config
from dynamic_cbf.real_runner import DynamicGraspRunner


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dynamic 6D pose tracking + SE(3) EKF + CBF-QP grasping runner."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="dry-run",
        choices=["dry-run", "real"],
        help="Execution mode: dry-run (mock hardware) or real (B601-RS + Gemini 2).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="aruco",
        choices=["aruco", "icp", "yoloe_icp", "foundationpose"],
        help="6D object pose tracker backend.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Comma-separated open-vocabulary target prompt(s) for yoloe_icp or foundationpose initial /register mask.",
    )
    parser.add_argument(
        "--fp-url",
        type=str,
        default=None,
        help="Optional FoundationPose HTTP server URL override (default: http://127.0.0.1:5055).",
    )
    parser.add_argument(
        "--fp-mesh",
        type=str,
        default=None,
        help="Optional FoundationPose mesh_name override (matches assets/meshes/<name>.obj).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional YOLOE detection confidence threshold override (default from config: 0.22).",
    )
    parser.add_argument(
        "--grasp-z-offset",
        type=float,
        default=None,
        help="Optional override for intercept.grasp_z_offset_m (m, default 0.010).",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    parser.add_argument(
        "--max-duration",
        type=float,
        default=12.0,
        help="Maximum run duration in seconds (0 = run until DONE/ABORTED/Ctrl+C).",
    )
    parser.add_argument(
        "--max-vel",
        type=float,
        default=None,
        help="Override operating joint velocity cap (rad/s, hard-clamped <= 1.00).",
    )
    parser.add_argument(
        "--realtime-dry-run",
        action="store_true",
        help="Sleep at real-time 100 Hz rate even in dry-run mode.",
    )
    parser.add_argument(
        "--hold-only",
        action="store_true",
        help="Lift to ready_q and hold position with gravity comp while logging perception/obstacles (no intercept motion).",
    )
    parser.add_argument(
        "--show",
        dest="show_window",
        action="store_true",
        default=None,
        help="Open live camera preview window with 6D pose, mask & obstacle HUD (enabled by default in --mode real).",
    )
    parser.add_argument(
        "--no-show",
        dest="show_window",
        action="store_false",
        help="Disable live camera preview window (headless mode).",
    )
    parser.add_argument(
        "--anygrasp",
        dest="use_anygrasp",
        action="store_true",
        default=None,
        help="Enable asynchronous AnyGrasp 6D collision-checked grasp synthesis (default ON in --mode real when available).",
    )
    parser.add_argument(
        "--no-anygrasp",
        dest="use_anygrasp",
        action="store_false",
        help="Disable AnyGrasp and use built-in 6D grasp pose + hand-eye compensation + 3-stage force gripper.",
    )
    parser.add_argument(
        "--no-avoidance",
        dest="enable_avoidance",
        action="store_false",
        default=True,
        help="Bypass dynamic depth obstacle CBF (keeps tabletop & joint-limit safety active).",
    )
    parser.add_argument(
        "--path-planner",
        dest="enable_path_planner",
        action="store_true",
        default=None,
        help="Enable upper-layer 3D Voxel A* collision-free path planning (default ON from config).",
    )
    parser.add_argument(
        "--no-path-planner",
        dest="enable_path_planner",
        action="store_false",
        help="Disable upper-layer 3D Voxel A* path planning (use pure reactive CBF-QP).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.max_vel is not None:
        cfg.robot.max_joint_vel_rad_s = min(
            max(0.05, float(args.max_vel)),
            cfg.robot.hard_max_joint_vel_rad_s,
            1.00,
        )
    if args.grasp_z_offset is not None:
        cfg.intercept.grasp_z_offset_m = float(args.grasp_z_offset)
    if args.conf is not None:
        cfg.tracker.setdefault("yoloe_icp", {})["conf_threshold"] = float(args.conf)
    if args.fp_url is not None:
        cfg.tracker.setdefault("foundationpose", {})["endpoint_url"] = str(args.fp_url)
    if args.fp_mesh is not None:
        cfg.tracker.setdefault("foundationpose", {})["mesh_name"] = str(args.fp_mesh)

    target_classes = (
        [c.strip() for c in args.target.split(",") if c.strip()]
        if args.target is not None
        else None
    )

    show_win = (args.mode == "real") if args.show_window is None else bool(args.show_window)
    use_ag = (
        (bool(cfg.anygrasp.enabled) and args.mode == "real")
        if args.use_anygrasp is None
        else bool(args.use_anygrasp)
    )
    tgt_info = f" target={target_classes}" if target_classes else ""
    use_pp = (
        bool(cfg.path_planner.enabled) and bool(args.enable_avoidance)
        if args.enable_path_planner is None
        else (bool(args.enable_path_planner) and bool(args.enable_avoidance))
    )
    print(
        f"[run_real_intercept] mode={args.mode} tracker={args.tracker}{tgt_info} "
        f"avoidance={args.enable_avoidance} path_planner={use_pp} anygrasp={use_ag} "
        f"hold_only={args.hold_only} show={show_win} "
        f"max_vel={cfg.robot.max_joint_vel_rad_s:.2f} rad/s "
        f"safe_home_vel={cfg.robot.safe_home_vel_rad_s:.2f} rad/s"
    )
    runner = DynamicGraspRunner(
        cfg=cfg,
        mode=args.mode,
        tracker_type=args.tracker,
        max_duration_s=args.max_duration,
        hold_only=args.hold_only,
        target_classes=target_classes,
        show_window=show_win,
        use_anygrasp=use_ag,
        enable_avoidance=args.enable_avoidance,
        enable_path_planner=use_pp,
    )
    report = runner.run(
        install_signal_handlers=True,
        fast_dry_run=not args.realtime_dry_run,
    )

    clr_mm = (
        f"{report.min_obstacle_clearance_m * 1000.0:.1f} mm"
        if report.min_obstacle_clearance_m < 1e6
        else "inf"
    )
    print(
        "\n=== Runner Summary ===\n"
        f"  Mode                  : {report.mode}\n"
        f"  Tracker               : {report.tracker_type}\n"
        f"  Final State           : {report.final_state}\n"
        f"  AnyGrasp Used / Caught: {report.anygrasp_used} / {report.grasp_caught}\n"
        f"  Control Steps         : {report.total_control_steps}\n"
        f"  Vision Frames / Hits  : {report.vision_frames} / {report.tracker_hits}\n"
        f"  Avg QP Solve Time     : {report.avg_qp_ms:.3f} ms\n"
        f"  Max Joint Velocity    : {report.max_joint_vel_rad_s:.3f} rad/s\n"
        f"  Min Obstacle Clearance: {clr_mm}\n"
        f"  Path Replans / Detours: {report.path_replans} / {report.path_detours}\n"
        f"  Safe Home Executed    : {report.safe_home_executed} ({report.safe_home_steps} steps)\n"
        f"  Stopped by Signal     : {report.stopped_by_signal}\n"
        f"  Exception             : {report.exception_caught}\n"
    )
    ok = report.safe_home_executed and report.exception_caught is None
    if args.mode == "dry-run" and args.tracker == "aruco" and not args.hold_only:
        ok = ok and report.final_state == "DONE"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

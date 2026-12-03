#!/usr/bin/env python3
"""Real B601-RS + Orbbec Gemini 2 dynamic 6D CBF-QP Pick-and-Place entry point.

Combines:
  - Single-pass YOLOE-26l-seg open-vocabulary target + container segmentation (or fixed --place-xyz)
  - SE(3) EKF 6D pose tracking + Async AnyGrasp 6D collision-checked grasp synthesis
  - Proven 3-stage B601-RS force-controlled gripper tightening & holding (empty/slip detection)
  - Chained Pinocchio IK pre-verification (pre_place -> place -> pre_place) BEFORE grasping
  - Continuous 100 Hz Multi-Link CBF-QP obstacle avoidance across EVERY pick AND place phase
  - Mandatory 7-axis drop-proof cosine-ramp safe_home on exit / Q / ESC / Ctrl+C

Usage:
    # 1. Hardware-free dry-run (ArUco target + fixed drop zone + intruding hand + safe_home)
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
        --mode dry-run --tracker aruco --place-xyz 0.32,0.16,0.11 --max-vel 0.40 --no-show

    # 2. Live perception & container IK verification at ready_q (no motion, Q/Ctrl+C to park)
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
        --mode real --tracker yoloe_icp --target "toy" --container "box" --hold-only --max-duration 0

    # 3. Real B601-RS single Pick-and-Place into visual container (press R for next, Q/Ctrl+C to park)
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
        --mode real --tracker yoloe_icp --target "toy" --container "box" --max-vel 0.40 --max-duration 0

    # 4. Real B601-RS continuous Pick-and-Place loop (--loop) into fixed drop coordinates
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
        --mode real --tracker yoloe_icp --target "toy" --place-xyz 0.32,0.18,0.11 --loop --max-vel 0.40 --max-duration 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
# Avoid ~/.local cmeel pinocchio 4.x colliding with rebotarm conda's libpinocchio 3.9
sys.path = [p for p in sys.path if "cmeel.prefix" not in p]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf.config import load_config
from dynamic_cbf.real_runner import DynamicGraspRunner


def _parse_place_xyz(raw: str) -> Tuple[float, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError(
            f"--place-xyz expects 'x,y' or 'x,y,z' in meters, got {raw!r}"
        )
    try:
        return tuple(float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid float in --place-xyz {raw!r}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dynamic 6D CBF-QP Pick-and-Place runner (AnyGrasp 6D + YOLOE container / fixed XYZ)."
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
        default="yoloe_icp",
        choices=["yoloe_icp", "aruco", "icp", "foundationpose"],
        help="6D object pose tracker backend (default: yoloe_icp).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Comma-separated target prompt(s) for yoloe_icp or foundationpose auto-mask (default: 'toy').",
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
        "--container",
        type=str,
        default=None,
        help="Comma-separated visual container prompt(s) (e.g. 'box' or 'bowl,tray'; default from config.place.container_class).",
    )
    parser.add_argument(
        "--place-xyz",
        type=_parse_place_xyz,
        default=None,
        help="Fixed base-frame placement coordinates 'x,y' or 'x,y,z' in meters (overrides --container).",
    )
    parser.add_argument(
        "--place-height",
        type=float,
        default=None,
        help="Minimum release Z height in base frame (m, default from config: 0.11).",
    )
    parser.add_argument(
        "--pre-place-offset",
        type=float,
        default=None,
        help="Vertical pre-place approach & retract clearance above release pose (m, default: 0.08).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Continuously return to ready_q and pick-and-place additional objects until Q/ESC/Ctrl+C.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional YOLOE detection confidence threshold override (default from config: 0.20).",
    )
    parser.add_argument(
        "--grasp-z-offset",
        type=float,
        default=None,
        help="Optional override for fallback intercept.grasp_z_offset_m (m).",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    parser.add_argument(
        "--max-duration",
        type=float,
        default=25.0,
        help="Maximum run duration in seconds (0 = interactive run until Q/ESC/Ctrl+C).",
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
        help="Lift to ready_q and hold with gravity comp to verify target/container/AnyGrasp/IK without moving.",
    )
    parser.add_argument(
        "--show",
        dest="show_window",
        action="store_true",
        default=None,
        help="Open live camera preview window with target, container & placement HUD (default ON in --mode real).",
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
        help="Enable asynchronous AnyGrasp 6D collision-checked grasp synthesis (default ON in --mode real).",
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
    cfg.place.enabled = True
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
    if args.place_height is not None:
        cfg.place.height_m = float(args.place_height)
    if args.pre_place_offset is not None:
        cfg.place.pre_place_offset_m = max(0.03, float(args.pre_place_offset))

    target_classes: Optional[List[str]] = None
    if args.target is not None:
        target_classes = [c.strip() for c in args.target.split(",") if c.strip()]
    elif args.tracker in ("yoloe_icp", "foundationpose"):
        target_classes = ["toy"]

    place_xyz = args.place_xyz
    container_classes: Optional[List[str]] = None
    if place_xyz is None:
        if args.tracker not in ("yoloe_icp", "foundationpose"):
            parser.error(
                f"Tracker {args.tracker!r} does not segment visual containers; "
                "pass --place-xyz 'x,y,z' (e.g. --place-xyz 0.32,0.16,0.11) "
                "or use --tracker yoloe_icp|foundationpose --container 'box'."
            )
        raw_c = args.container if args.container is not None else cfg.place.container_class
        container_classes = [c.strip() for c in raw_c.split(",") if c.strip()]
        if not container_classes:
            parser.error("Provide a non-empty --container prompt or --place-xyz coordinates.")

    show_win = (args.mode == "real") if args.show_window is None else bool(args.show_window)
    use_ag = (
        (bool(cfg.anygrasp.enabled) and args.mode == "real")
        if args.use_anygrasp is None
        else bool(args.use_anygrasp)
    )
    tgt_info = f" target={target_classes}" if target_classes else ""
    pl_info = (
        f" place_xyz={list(place_xyz)}"
        if place_xyz is not None
        else f" container={container_classes}"
    )
    use_pp = (
        bool(cfg.path_planner.enabled) and bool(args.enable_avoidance)
        if args.enable_path_planner is None
        else (bool(args.enable_path_planner) and bool(args.enable_avoidance))
    )
    print(
        f"[run_pick_and_place] mode={args.mode} tracker={args.tracker}{tgt_info}{pl_info} "
        f"loop={args.loop} avoidance={args.enable_avoidance} path_planner={use_pp} anygrasp={use_ag} "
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
        container_classes=container_classes,
        place_xyz=place_xyz,
        continuous_loop=args.loop,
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
        "\n=== Pick & Place Summary ===\n"
        f"  Mode                  : {report.mode}\n"
        f"  Tracker               : {report.tracker_type}\n"
        f"  Final State           : {report.final_state}\n"
        f"  Place Completed       : {report.place_completed} (cycles={report.cycles_completed})\n"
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
        ok = ok and report.place_completed and report.cycles_completed >= 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

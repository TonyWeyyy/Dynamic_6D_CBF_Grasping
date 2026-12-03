#!/usr/bin/env python3
"""Offline benchmark comparing Naive CLIK vs CBF-QP and Reactive vs SE(3)-EKF Intercept.

Usage:
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_sim_benchmark.py
    /home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_sim_benchmark.py --save-json outputs/benchmark.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import List

# Guard against user-site cmeel.prefix pinocchio ABI clash with rebotarm conda env
sys.path = [p for p in sys.path if "cmeel.prefix" not in p]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_cbf.config import load_config
from dynamic_cbf.sim_scenario import (
    DynamicGraspSimulator,
    SimulationMetrics,
    build_default_scenarios,
)


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def print_summary_table(results: List[SimulationMetrics]) -> None:
    header = (
        f"{'Scenario':26s} | {'Controller':19s} | {'Success':7s} | {'State':14s} | "
        f"{'MinClr(mm)':10s} | {'Coll':4s} | {'QP(ms)':6s} | {'MaxDq':5s} | "
        f"{'GraspT':6s} | {'EKF_p(mm)':9s} | {'EKF_v(mm/s)':11s} | {'OutRej':6s}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("Project 04 Benchmark: Dynamic 6D Tracking + SE(3) EKF + Multi-Link CBF-QP")
    print(sep)
    print(header)
    print(sep)
    for m in results:
        min_clr_str = (
            f"{m.min_obstacle_clearance_m * 1000.0:+8.1f}"
            if m.min_obstacle_clearance_m < 1e6
            else "     inf"
        )
        print(
            f"{m.scenario:26s} | {m.mode:19s} | {str(m.intercept_success):7s} | "
            f"{m.final_state:14s} | {min_clr_str:>10s} | {m.collision_steps:4d} | "
            f"{m.avg_qp_solve_ms:6.2f} | {m.max_joint_vel_rad_s:5.3f} | "
            f"{_fmt_opt(m.grasp_time_s, '.2f', 's'):>6s} | "
            f"{m.ekf_pos_rmse_m * 1000.0:9.2f} | "
            f"{m.ekf_vel_rmse_m_s * 1000.0:11.1f} | {m.ekf_outliers_rejected:6d}"
        )
    print(sep + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run dynamic 6D grasping & intruding-hand CBF-QP benchmarks."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        choices=["all", "intruding_hand_linear", "curved_target_fast_hand", "fast_conveyor_ekf_ablation"],
        help="Scenario to run.",
    )
    parser.add_argument("--save-json", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sim = DynamicGraspSimulator(cfg)
    scenarios = build_default_scenarios()
    selected = list(scenarios.keys()) if args.scenario == "all" else [args.scenario]

    results: List[SimulationMetrics] = []
    for name in selected:
        sc = scenarios[name]
        if name == "fast_conveyor_ekf_ablation":
            results.append(sim.run(sc, enable_cbf=True, enable_prediction=False))
            results.append(sim.run(sc, enable_cbf=True, enable_prediction=True))
        else:
            results.append(sim.run(sc, enable_cbf=False, enable_prediction=True))
            results.append(sim.run(sc, enable_cbf=True, enable_prediction=True))

    print_summary_table(results)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [dataclasses.asdict(m) for m in results]
        for item in payload:
            item.pop("history", None)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON metrics to {out_path}")

    # Verify all CBF-QP + SE3-EKF runs succeeded with zero collisions
    cbf_runs = [m for m in results if m.enable_cbf and m.enable_prediction]
    all_ok = all(
        m.intercept_success
        and m.collision_steps == 0
        and m.joint_limit_violations == 0
        and m.max_joint_vel_rad_s <= cfg.robot.hard_max_joint_vel_rad_s + 1e-6
        for m in cbf_runs
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

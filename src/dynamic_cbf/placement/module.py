"""Plug-and-play Placement & Visual Container Localization Module.

Supports 3 interchangeable modes with zero changes to upstream/downstream loops:
  1. Disabled (`enabled=False`): pick-only dynamic intercept.
  2. Fixed coordinates (`place_xyz=(x, y, z)`): pre-verified chained Pinocchio IK drop pose.
  3. Open-vocabulary visual container (`container_classes=["box"]`): real-time YOLOE
     container segmentation + depth rim/center localization + chained Pinocchio IK verification.

Also provides clean adapter methods for `ObstacleAvoidanceModule` (container corridor
exclusion during pickup; container rim masking during placement) so obstacle avoidance
and placement cooperate cleanly without tight coupling.

Standalone usage:
    placer = PlacementModule.from_config(cfg, kin, container_classes=["box"])
    placer.verify_fixed_plan()
    plan = placer.update_from_detection(track_res, depth_mm, K, T_cam2base, ee_z_m,
                                        corridor_clear=True)
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ..avoidance.cbf_qp import ArmKinematics
from ..config import ProjectConfig
from ..perception.se3_ekf import SE3EKF
from ..perception.trackers import TrackResult
from .planner import (
    PlacePlan,
    build_place_plan_from_detection,
    build_place_plan_from_xyz,
)


def _state_name(state: Any) -> str:
    return str(state.value) if hasattr(state, "value") else str(state)


class PlacementModule:
    """Self-contained, plug-and-play placement skill module."""

    def __init__(
        self,
        cfg: ProjectConfig,
        kin: ArmKinematics,
        *,
        container_classes: Optional[Sequence[str]] = None,
        place_xyz: Optional[Sequence[float]] = None,
        verbose: bool = False,
    ) -> None:
        self.cfg = cfg
        self.kin = kin
        self.verbose = bool(verbose)
        self.container_classes: Optional[List[str]] = (
            [str(c).strip() for c in container_classes if str(c).strip()]
            if container_classes
            else None
        )
        self.place_xyz: Optional[Tuple[float, ...]] = (
            tuple(float(v) for v in place_xyz) if place_xyz is not None else None
        )
        self.enabled: bool = (self.place_xyz is not None) or bool(self.container_classes)

        self._pin_data = kin.model.createData()
        self.fixed_plan: Optional[PlacePlan] = None
        self.active_plan: Optional[PlacePlan] = None
        self._pending_plan: Optional[PlacePlan] = None
        self._pending_hits: int = 0
        self.status_text: str = (
            f"PL:wait({self.container_classes[0]})"
            if (self.place_xyz is None and self.container_classes)
            else ""
        )
        self.transfer_announced: bool = False
        self.release_triggered: bool = False

    @classmethod
    def from_config(
        cls,
        cfg: ProjectConfig,
        kin: ArmKinematics,
        *,
        container_classes: Optional[Sequence[str]] = None,
        place_xyz: Optional[Sequence[float]] = None,
        verbose: bool = False,
    ) -> "PlacementModule":
        return cls(
            cfg=cfg,
            kin=kin,
            container_classes=container_classes,
            place_xyz=place_xyz,
            verbose=verbose,
        )

    def verify_fixed_plan(self) -> Optional[PlacePlan]:
        """Validate fixed `--place-xyz` via chained Pinocchio IK BEFORE energizing motors."""
        if self.place_xyz is None:
            if self.container_classes:
                self.status_text = f"PL:wait({self.container_classes[0]})"
            return None
        plan, err = build_place_plan_from_xyz(
            self.place_xyz,
            self.cfg.place,
            self.kin,
            self.cfg.robot.ready_q,
            pin_data=self._pin_data,
            source="fixed",
        )
        if plan is None:
            raise ValueError(f"Fixed place pose invalid/unreachable: {err}")
        self.fixed_plan = plan
        self.active_plan = plan
        p_fp = plan.T_place[:3, 3]
        self.status_text = f"PL:xyz({p_fp[0]:.2f},{p_fp[1]:.2f},{p_fp[2]:.2f})"
        if self.verbose:
            print(
                f"[PlacementModule] Fixed place target IK-verified: "
                f"p_place={np.round(p_fp, 3).tolist()}m, "
                f"p_pre={np.round(plan.T_pre_place[:3, 3], 3).tolist()}m"
            )
        return plan

    def update_from_detection(
        self,
        t_res: TrackResult,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        ee_z_m: float,
        *,
        target_pos_base: Optional[np.ndarray] = None,
        corridor_clear: bool = True,
        allow_update_state: bool = True,
        arm_dq_max: float = 0.0,
    ) -> Optional[PlacePlan]:
        """Localize & IK-verify container from overhead YOLOE segmentation mask."""
        if (
            not self.enabled
            or not self.container_classes
            or self.fixed_plan is not None
            or not corridor_clear
            or not allow_update_state
            or float(ee_z_m) < 0.165
            or (t_res.container_mask_u8 is None and t_res.container_bbox is None)
        ):
            return self.active_plan

        c_plan, c_reason = build_place_plan_from_detection(
            t_res.container_label or self.container_classes[0],
            float(t_res.container_conf),
            t_res.container_mask_u8,
            t_res.container_bbox,
            depth_mm,
            K,
            T_cam2base,
            self.cfg.place,
            self.kin,
            self.cfg.robot.ready_q,
            target_pos_base=target_pos_base,
            min_depth_m=self.cfg.camera.depth_min_m,
            max_depth_m=self.cfg.camera.depth_max_m,
            pin_data=self._pin_data,
        )
        if c_plan is not None:
            # Guard against mis-locking a tall tabletop obstacle (> 12 cm rim) as a container
            # on a low-confidence single frame (e.g. conf=0.24, rim_z=0.149m right after [R]!).
            is_tall_rim = float(c_plan.container_top_z_m) > 0.120
            is_low_conf = float(c_plan.confidence) < 0.32
            if is_tall_rim and is_low_conf:
                if self.active_plan is None:
                    self.status_text = "PL:rej_tall_obs"
                return self.active_plan

            if self.active_plan is None:
                req_hits = 3 if is_tall_rim else (2 if is_low_conf else 1)
                if req_hits > 1:
                    if float(abs(arm_dq_max)) > 0.18:
                        self.status_text = "PL:settling"
                        return None
                    if (
                        self._pending_plan is not None
                        and float(
                            np.linalg.norm(
                                c_plan.T_place[:2, 3] - self._pending_plan.T_place[:2, 3]
                            )
                        )
                        <= 0.050
                        and abs(
                            float(c_plan.container_top_z_m)
                            - float(self._pending_plan.container_top_z_m)
                        )
                        <= 0.030
                    ):
                        self._pending_hits += 1
                        self._pending_plan = c_plan
                    else:
                        self._pending_plan = c_plan
                        self._pending_hits = 1
                    if self._pending_hits < req_hits:
                        self.status_text = f"PL:confirm({self._pending_hits}/{req_hits})"
                        return None
                self._pending_plan = None
                self._pending_hits = 0
                self.active_plan = c_plan
                if self.verbose:
                    p_cp = c_plan.T_place[:3, 3]
                    print(
                        f"[PlacementModule] Container locked & IK-verified: "
                        f"label='{c_plan.label}' conf={c_plan.confidence:.2f} "
                        f"place=[{p_cp[0]:.3f}, {p_cp[1]:.3f}, {p_cp[2]:.3f}]m "
                        f"r={c_plan.container_radius_m * 100:.1f}cm rim_z={c_plan.container_top_z_m:.3f}m"
                    )
            else:
                d_xy_c = float(
                    np.linalg.norm(
                        c_plan.T_place[:2, 3] - self.active_plan.T_place[:2, 3]
                    )
                )
                if d_xy_c > 0.04 and (not is_tall_rim) and (not is_low_conf):
                    self.active_plan = c_plan
                elif d_xy_c <= 0.04:
                    self.active_plan.bbox_xyxy = c_plan.bbox_xyxy
                    self.active_plan.confidence = c_plan.confidence
            p_cp = self.active_plan.T_place[:3, 3]
            self.status_text = f"PL:{self.active_plan.label}({p_cp[0]:.2f},{p_cp[1]:.2f})"
        elif self.active_plan is None:
            self.status_text = f"PL:{c_reason[:18]}"
        return self.active_plan

    def get_corridor_exclusion(self) -> Optional[Tuple[np.ndarray, float, float]]:
        """Exclude static container footprint below rim from pickup corridor check."""
        if self.active_plan is None:
            return None
        return (
            self.active_plan.container_center_base[:2],
            float(self.active_plan.container_radius_m) + 0.035,
            float(self.active_plan.container_top_z_m) + 0.025,
        )

    def get_place_mask_cylinder(
        self,
    ) -> Optional[Tuple[np.ndarray, float, float]]:
        """Return (center_base, radius_m, rim_z_m) for obstacle masking during PLACE_* phases."""
        if self.active_plan is None:
            return None
        return (
            self.active_plan.container_center_base,
            float(self.active_plan.container_radius_m),
            float(self.active_plan.container_top_z_m),
        )

    def should_hold_for_container(self, state: Any, ekf: SE3EKF) -> bool:
        """Hold at overhead ready_q until container is locked & well-separated from target."""
        if not self.enabled or _state_name(state) not in ("SEARCH", "TRACK_APPROACH"):
            return False
        if self.active_plan is None:
            return True
        if ekf.initialized:
            sep_xy = float(
                np.linalg.norm(
                    self.active_plan.T_place[:2, 3] - ekf.get_state().p[:2]
                )
            )
            if sep_xy < float(self.cfg.place.min_separation_m):
                return True
        return False

    def is_in_place_phase(self, state: Any) -> bool:
        return _state_name(state) in (
            "PLACE_APPROACH",
            "PLACE_DESCEND",
            "PLACE_RELEASE",
            "PLACE_RETRACT",
        )

    def reset_cycle(self) -> None:
        """Reset per-cycle transfer/release flags and dynamic visual container lock."""
        self.transfer_announced = False
        self.release_triggered = False
        self._pending_plan = None
        self._pending_hits = 0
        if self.fixed_plan is None:
            self.active_plan = None
            if self.container_classes:
                self.status_text = f"PL:wait({self.container_classes[0]})"

    def get_hud_overlay(
        self, last_t_res: Optional[TrackResult]
    ) -> Tuple[
        Optional[Tuple[int, int, int, int]],
        Optional[np.ndarray],
        str,
        float,
        Optional[np.ndarray],
    ]:
        """Return (bbox, mask_u8, label, conf, p_place_base) for live HUD rendering."""
        c_bbox = (
            last_t_res.container_bbox
            if (last_t_res is not None and last_t_res.container_bbox is not None)
            else (self.active_plan.bbox_xyxy if self.active_plan is not None else None)
        )
        c_mask = (
            last_t_res.container_mask_u8
            if (last_t_res is not None and last_t_res.container_mask_u8 is not None)
            else None
        )
        c_lbl = (
            last_t_res.container_label
            if (last_t_res is not None and last_t_res.container_label)
            else (self.active_plan.label if self.active_plan is not None else "")
        )
        c_conf = (
            float(last_t_res.container_conf)
            if (last_t_res is not None and last_t_res.container_label)
            else (self.active_plan.confidence if self.active_plan is not None else 0.0)
        )
        p_place = self.active_plan.T_place[:3, 3] if self.active_plan is not None else None
        return c_bbox, c_mask, c_lbl, c_conf, p_place


__all__ = ["PlacementModule"]

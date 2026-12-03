"""Container 3D localization and chained-IK placement planner for Project 04.

Ported from `rebot_grasp.utils.place_utils` and extended for continuous 100 Hz
CBF-QP obstacle-avoiding pick-and-place on Seeed reBot Arm B601-RS:
  - Estimates visual container 3D center & physical extent from YOLOE segmentation
    mask + metric depth quantile (mask-centroid XY reduces perspective shift).
  - Supports both visual containers (`--container box`) and fixed base-frame drop
    coordinates (`--place-xyz 0.32,0.18,0.11`).
  - Aligns release yaw radially along container azimuth `atan2(y, x)` (`J5 ~= 0`)
    with comfortable downward pitch (`0.90 rad`) to maximize side-bin reachability.
  - Verifies workspace bounds, minimum target-container separation, and thread-safe
    chained Pinocchio IK (`pre_place -> place -> pre_place`) BEFORE any grasp motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..avoidance.cbf_qp import ArmKinematics
from ..config import PlaceConfig
from ..grasping.anygrasp import solve_chained_pinocchio_ik
from ..perception.se3_ekf import se3_from_rp


def _euler_zyx_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic ZYX Euler angles (roll, pitch, yaw) -> 3x3 rotation matrix."""
    cr, sr = float(np.cos(roll)), float(np.sin(roll))
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


@dataclass
class PlacePlan:
    """Validated base-frame pre-place & place plan for CBF-QP transfer and release."""

    T_pre_place: np.ndarray
    T_place: np.ndarray
    container_center_base: np.ndarray
    container_radius_m: float
    container_top_z_m: float
    label: str = "box"
    confidence: float = 1.0
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    q_pre_place: Optional[np.ndarray] = None
    q_place: Optional[np.ndarray] = None
    retract_to_pre_place: bool = True
    source: str = "visual"


def estimate_container_center_and_extent(
    mask_u8: Optional[np.ndarray],
    bbox_xyxy: Optional[Tuple[int, int, int, int]],
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    min_depth_m: float = 0.12,
    max_depth_m: float = 1.40,
    depth_quantile: float = 0.50,
    min_depth_pixels: int = 30,
    use_mask_centroid: bool = True,
    bottom_finger_v_frac: float = 0.76,
    bottom_finger_max_depth_m: float = 0.28,
) -> Tuple[Optional[np.ndarray], float, float, str]:
    """Estimate metric container center (base frame) and (radius_m, top_z_m) from RGB-D."""
    depth = np.asarray(depth_mm)
    if depth.ndim != 2 or depth.size == 0:
        return None, 0.10, 0.08, "invalid depth image"
    h, w = int(depth.shape[0]), int(depth.shape[1])

    if mask_u8 is not None and np.asarray(mask_u8).size > 0:
        m = (np.asarray(mask_u8) > 0).astype(np.uint8)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        roi_mask = m > 0
    elif bbox_xyxy is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
        x1, x2 = max(0, min(w - 1, x1)), max(0, min(w, x2))
        y1, y2 = max(0, min(h - 1, y1)), max(0, min(h, y2))
        roi_mask = np.zeros((h, w), dtype=bool)
        if x2 > x1 and y2 > y1:
            roi_mask[y1:y2, x1:x2] = True
    else:
        return None, 0.10, 0.08, "missing container mask and bbox"

    z_m = depth.astype(np.float32) * 1e-3
    valid = (
        roi_mask
        & np.isfinite(z_m)
        & (z_m > float(min_depth_m))
        & (z_m < float(max_depth_m))
    )
    if 0.0 < bottom_finger_v_frac < 1.0:
        v_cut = int(np.floor(h * float(bottom_finger_v_frac)))
        if v_cut < h:
            valid[v_cut:, :] &= z_m[v_cut:, :] >= float(bottom_finger_max_depth_m)

    cnt = int(np.count_nonzero(valid))
    if cnt < int(min_depth_pixels):
        return None, 0.10, 0.08, f"too few container depth pixels ({cnt} < {min_depth_pixels})"

    vs, us = np.nonzero(valid)
    zs = z_m[vs, us].astype(np.float64)
    z_q = float(np.quantile(zs, float(np.clip(depth_quantile, 0.05, 0.95))))

    if use_mask_centroid or bbox_xyxy is None:
        u_c = float(np.mean(us))
        v_c = float(np.mean(vs))
    else:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        u_c = 0.5 * (x1 + x2)
        v_c = 0.5 * (y1 + y2)

    K_f = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K_f[0, 0]), float(K_f[1, 1])
    cx, cy = float(K_f[0, 2]), float(K_f[1, 2])
    p_cam = np.array([(u_c - cx) * z_q / fx, (v_c - cy) * z_q / fy, z_q], dtype=np.float64)
    T = np.asarray(T_cam2base, dtype=np.float64).reshape(4, 4)
    center_base = T[:3, :3] @ p_cam + T[:3, 3]
    if not np.isfinite(center_base).all():
        return None, 0.10, 0.08, "non-finite container center"

    # Estimate physical XY radius and rim top Z using strided valid points
    step = max(1, len(vs) // 400)
    u_s = us[::step].astype(np.float64)
    v_s = vs[::step].astype(np.float64)
    z_s = zs[::step]
    pts_cam = np.column_stack(((u_s - cx) * z_s / fx, (v_s - cy) * z_s / fy, z_s))
    pts_base = (T[:3, :3] @ pts_cam.T).T + T[:3, 3]
    d_xy = np.linalg.norm(pts_base[:, :2] - center_base[None, :2], axis=1)
    radius_m = float(np.clip(np.percentile(d_xy, 92) + 0.015, 0.06, 0.16))
    top_z_m = float(np.clip(np.percentile(pts_base[:, 2], 95), 0.02, 0.22))
    return center_base, radius_m, top_z_m, "ok"


def build_place_plan_from_xyz(
    place_xyz: Sequence[float],
    cfg: PlaceConfig,
    kin: ArmKinematics,
    q_seed: np.ndarray,
    *,
    target_pos_base: Optional[np.ndarray] = None,
    container_radius_m: Optional[float] = None,
    container_top_z_m: Optional[float] = None,
    label: str = "fixed_xyz",
    confidence: float = 1.0,
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
    pin_data: Optional[Any] = None,
    source: str = "fixed",
) -> Tuple[Optional[PlacePlan], str]:
    """Construct and chained-IK verify a PlacePlan from base-frame (x, y[, z])."""
    vals = [float(v) for v in place_xyz]
    if len(vals) == 2:
        px, py = vals
        pz = float(cfg.height_m)
    elif len(vals) == 3:
        px, py, pz = vals
    else:
        return None, f"place_xyz must have 2 or 3 elements, got {len(vals)}"

    p_place = np.array([px, py, pz], dtype=np.float64)
    pre_offset = max(0.03, float(cfg.pre_place_offset_m))
    p_pre = np.array([px, py, pz + pre_offset], dtype=np.float64)
    if not (np.isfinite(p_place).all() and np.isfinite(p_pre).all()):
        return None, "non-finite place coordinates"

    ws_min = np.asarray(cfg.workspace_min_m, dtype=np.float64).reshape(3)
    ws_max = np.asarray(cfg.workspace_max_m, dtype=np.float64).reshape(3)
    if np.any(p_place < ws_min) or np.any(p_place > ws_max):
        return (
            None,
            f"place {np.round(p_place, 3).tolist()} outside workspace [{ws_min.tolist()}, {ws_max.tolist()}]",
        )
    if np.any(p_pre[:2] < ws_min[:2]) or np.any(p_pre[:2] > ws_max[:2]) or p_pre[2] > max(ws_max[2], 0.38):
        return None, f"pre_place {np.round(p_pre, 3).tolist()} outside workspace"

    if target_pos_base is not None:
        p_t = np.asarray(target_pos_base, dtype=np.float64).reshape(3)
        sep = float(np.linalg.norm(p_place[:2] - p_t[:2]))
        if sep < float(cfg.min_separation_m):
            return (
                None,
                f"container too close to target ({sep:.3f}m < {cfg.min_separation_m:.3f}m)",
            )

    rpy = list(cfg.orientation_rpy)
    roll = float(rpy[0]) if len(rpy) > 0 else 0.0
    pitch = float(rpy[1]) if len(rpy) > 1 else 0.90
    yaw = float(rpy[2]) if len(rpy) > 2 else 0.0
    if bool(cfg.radial_yaw) and (px * px + py * py) > 1e-6:
        yaw = float(np.arctan2(py, px))
    R_place = _euler_zyx_to_rot(roll, pitch, yaw)

    T_pre = se3_from_rp(R_place, p_pre)
    T_place = se3_from_rp(R_place, p_place)
    chain = (T_pre, T_place, T_pre) if bool(cfg.retract_to_pre_place) else (T_pre, T_place)
    ok_ik, err, sols, _ = solve_chained_pinocchio_ik(
        kin,
        chain,
        q_seed,
        pin_data=pin_data,
        fallback_seed=np.asarray(q_seed, dtype=np.float64),
    )
    if not ok_ik or len(sols) < 2:
        return None, f"place chained IK failed (err={err:.4f}) at {np.round(p_place, 3).tolist()}"

    c_rad = (
        float(container_radius_m)
        if container_radius_m is not None
        else float(cfg.container_mask_radius_m)
    )
    c_top = (
        float(container_top_z_m)
        if container_top_z_m is not None
        else max(0.03, pz - 0.02)
    )
    plan = PlacePlan(
        T_pre_place=T_pre,
        T_place=T_place,
        container_center_base=np.array([px, py, max(0.02, c_top * 0.5)], dtype=np.float64),
        container_radius_m=c_rad,
        container_top_z_m=c_top,
        label=str(label),
        confidence=float(confidence),
        bbox_xyxy=bbox_xyxy,
        q_pre_place=sols[0].copy(),
        q_place=sols[1].copy(),
        retract_to_pre_place=bool(cfg.retract_to_pre_place),
        source=source,
    )
    return plan, "ok"


def build_place_plan_from_detection(
    det_label: str,
    det_conf: float,
    mask_u8: Optional[np.ndarray],
    bbox_xyxy: Optional[Tuple[int, int, int, int]],
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    cfg: PlaceConfig,
    kin: ArmKinematics,
    q_seed: np.ndarray,
    *,
    target_pos_base: Optional[np.ndarray] = None,
    min_depth_m: float = 0.12,
    max_depth_m: float = 1.40,
    pin_data: Optional[Any] = None,
) -> Tuple[Optional[PlacePlan], str]:
    """Estimate container 3D location from YOLOE mask + depth and build IK-verified PlacePlan."""
    center_base, radius_m, top_z_m, reason = estimate_container_center_and_extent(
        mask_u8,
        bbox_xyxy,
        depth_mm,
        K,
        T_cam2base,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        depth_quantile=float(cfg.container_depth_quantile),
        use_mask_centroid=bool(cfg.use_mask_centroid),
    )
    if center_base is None:
        return None, reason

    # Release Z is the higher of configured place.height_m and (container rim + 3 cm)
    # so tall bowls/boxes never get clipped while dropping the object inside!
    release_z = max(float(cfg.height_m), min(0.24, float(top_z_m) + 0.030))
    return build_place_plan_from_xyz(
        (float(center_base[0]), float(center_base[1]), release_z),
        cfg,
        kin,
        q_seed,
        target_pos_base=target_pos_base,
        container_radius_m=max(float(cfg.container_mask_radius_m), radius_m),
        container_top_z_m=top_z_m,
        label=det_label,
        confidence=det_conf,
        bbox_xyxy=bbox_xyxy,
        pin_data=pin_data,
        source="visual",
    )

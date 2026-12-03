"""Modular 6D object pose trackers for Orbbec Gemini 2 RGB-D streams.

Provides three concrete PoseTracker6D implementations:
  1. ArUcoDepthTracker: Zero-dependency real-time 6D pose via OpenCV ArUco PnP
     refined by Gemini 2 median depth inside the marker polygon.
  2. Open3DPointCloudICPTracker: CAD-or-template-free RGB-D point-to-plane ICP
     tracker initialized by the SE(3) EKF prior (supports optional mask/YOLOE).
  3. FoundationPoseClientTracker: Clean HTTP JSON client adapter for an external
     FoundationPose microservice (register + track_one) with optional ICP fallback.
"""

from __future__ import annotations

import abc
import base64
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .se3_ekf import project_to_so3, se3_from_rp, se3_inv


# ---------------------------------------------------------------------------
# Calibration Loader (Orbbec Gemini 2 intrinsics + Eye-in-Hand extrinsics)
# ---------------------------------------------------------------------------


@dataclass
class CameraCalibration:
    K: np.ndarray              # 3x3 intrinsic matrix
    D: np.ndarray              # 1x5 distortion coefficients (zeros if invalid)
    resolution: Tuple[int, int]  # (width, height)
    T_cam2tcp: np.ndarray      # 4x4 hand-eye T_result (T_cam2base = T_tcp2base @ T_cam2tcp)


def load_calibration(
    intrinsics_path: str | Path,
    hand_eye_path: str | Path,
) -> CameraCalibration:
    """Load real Orbbec Gemini 2 intrinsics and Eye-in-Hand transform.

    Safely guards against degenerate distortion polynomials (|k1| > 5.0),
    matching OrbbecGemini2._load_distortion() in rebot_grasp.
    """
    intr = np.load(str(intrinsics_path))
    K = np.asarray(intr["camera_matrix"], dtype=np.float64).reshape(3, 3)
    D_raw = np.asarray(intr["dist_coeffs"], dtype=np.float64).flatten()
    if D_raw.size == 0 or abs(float(D_raw[0])) > 5.0:
        D = np.zeros((1, 5), dtype=np.float64)
    else:
        D = D_raw.reshape(1, -1)
    res_arr = np.asarray(intr["resolution"]).flatten()
    resolution = (int(res_arr[0]), int(res_arr[1]))

    he = np.load(str(hand_eye_path))
    T_cam2tcp = np.asarray(he["T_result"], dtype=np.float64).reshape(4, 4)
    return CameraCalibration(K=K, D=D, resolution=resolution, T_cam2tcp=T_cam2tcp)


# ---------------------------------------------------------------------------
# Tracker Interface
# ---------------------------------------------------------------------------


@dataclass
class TrackResult:
    success: bool
    T_obj2cam: Optional[np.ndarray] = None
    T_obj2base: Optional[np.ndarray] = None
    confidence: float = 0.0
    inlier_ratio: float = 0.0
    num_points: int = 0
    latency_ms: float = 0.0
    source: str = ""
    object_points_base: Optional[np.ndarray] = None
    label: str = ""
    object_radius_m: Optional[float] = None
    object_top_z_m: Optional[float] = None
    mask_u8: Optional[np.ndarray] = None
    aruco_corners: Optional[np.ndarray] = None
    all_detections: Optional[List[Tuple[str, float, Tuple[int, int, int, int]]]] = None
    container_label: str = ""
    container_conf: float = 0.0
    container_bbox: Optional[Tuple[int, int, int, int]] = None
    container_mask_u8: Optional[np.ndarray] = None
    obb_extents_m: Optional[np.ndarray] = None


class PoseTracker6D(abc.ABC):
    """Abstract interface for real-time 6D rigid object pose tracking."""

    @abc.abstractmethod
    def track(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        T_cam2base: np.ndarray,
        T_prior_obj2base: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> TrackResult:
        """Estimate 6D object pose in camera and base frames."""

    def reset(self) -> None:
        """Reset any stateful template/registration state."""


# ---------------------------------------------------------------------------
# 1. ArUco + Gemini 2 Depth-Refined Tracker
# ---------------------------------------------------------------------------


class ArUcoDepthTracker(PoseTracker6D):
    """Real-time 6D pose tracker using OpenCV ArUco IPPE_SQUARE + depth refinement."""

    def __init__(
        self,
        K: np.ndarray,
        D: np.ndarray,
        marker_length_m: float = 0.05,
        marker_id: int = 0,
        dict_name: str = "DICT_4X4_50",
        depth_refine_weight: float = 0.70,
        min_depth_pixels: int = 20,
    ) -> None:
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.D = np.asarray(D, dtype=np.float64).reshape(1, -1)
        self.marker_length_m = float(marker_length_m)
        self.marker_id = int(marker_id)
        self.depth_refine_weight = float(np.clip(depth_refine_weight, 0.0, 1.0))
        self.min_depth_pixels = int(min_depth_pixels)

        dict_code = getattr(cv2.aruco, dict_name, cv2.aruco.DICT_4X4_50)
        self._aruco_dict = cv2.aruco.getPredefinedDictionary(dict_code)
        if hasattr(cv2.aruco, "ArucoDetector"):
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._detector = cv2.aruco.ArucoDetector(self._aruco_dict, params)
        else:
            self._detector = None

        half = 0.5 * self.marker_length_m
        self._obj_corners = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float64,
        )

    def _detect(self, gray: np.ndarray):
        if self._detector is not None:
            return self._detector.detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self._aruco_dict)

    def track(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        T_cam2base: np.ndarray,
        T_prior_obj2base: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> TrackResult:
        t0 = time.perf_counter()
        if color_bgr is None:
            return TrackResult(success=False, source="aruco")

        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY) if color_bgr.ndim == 3 else color_bgr
        corners_list, ids, _ = self._detect(gray)
        if ids is None or len(ids) == 0:
            return TrackResult(
                success=False,
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="aruco",
            )

        ids_flat = ids.flatten()
        match_idx = None
        for idx, mid in enumerate(ids_flat):
            if int(mid) == self.marker_id:
                match_idx = idx
                break
        if match_idx is None:
            return TrackResult(
                success=False,
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="aruco",
            )

        img_corners = corners_list[match_idx].reshape(4, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            self._obj_corners,
            img_corners,
            self.K,
            self.D,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not ok:
            return TrackResult(
                success=False,
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="aruco",
            )

        R_cam, _ = cv2.Rodrigues(rvec)
        t_cam = tvec.reshape(3).astype(np.float64)

        # Refine 3D translation using aligned depth inside the marker polygon
        # Guard against foreground hand occlusion contaminating depth inside the marker box
        depth_pts_used = 0
        if depth_mm is not None and depth_mm.shape[:2] == gray.shape[:2]:
            poly_mask = np.zeros(gray.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(poly_mask, np.rint(img_corners).astype(np.int32), 1)
            ys, xs = np.nonzero(poly_mask)
            zs_m = depth_mm[ys, xs].astype(np.float64) * 1e-3
            z_pnp = float(t_cam[2])
            z_band = max(0.06, 0.22 * z_pnp)
            valid = (zs_m > 0.10) & (zs_m < 2.0) & (np.abs(zs_m - z_pnp) <= z_band)
            if int(np.sum(valid)) >= self.min_depth_pixels:
                z_med = float(np.median(zs_m[valid]))
                # Keep ray direction from PnP center and blend depth scale
                if z_pnp > 1e-3:
                    w = self.depth_refine_weight
                    scale = (1.0 - w) + w * (z_med / z_pnp)
                    t_cam = t_cam * scale
                depth_pts_used = int(np.sum(valid))

        T_obj2cam = se3_from_rp(project_to_so3(R_cam), t_cam)
        T_obj2base = T_cam2base @ T_obj2cam
        latency_ms = (time.perf_counter() - t0) * 1e3
        return TrackResult(
            success=True,
            T_obj2cam=T_obj2cam,
            T_obj2base=T_obj2base,
            confidence=0.95 if depth_pts_used >= self.min_depth_pixels else 0.80,
            inlier_ratio=1.0,
            num_points=max(4, depth_pts_used),
            latency_ms=latency_ms,
            source="aruco",
            aruco_corners=img_corners.copy(),
        )


# ---------------------------------------------------------------------------
# 2. Open3D Point-to-Plane ICP 6D Tracker (CAD or First-Frame Template)
# ---------------------------------------------------------------------------


def _backproject_masked_depth(
    depth_mm: np.ndarray,
    K: np.ndarray,
    mask: Optional[np.ndarray] = None,
    stride: int = 2,
    depth_min_m: float = 0.16,
    depth_max_m: float = 1.50,
    bottom_finger_v_frac: float = 0.76,
    bottom_finger_max_depth_m: float = 0.28,
    erode_mask: bool = True,
) -> np.ndarray:
    """Vectorized back-projection of depth_mm into camera-frame 3D points (N, 3).

    Filters near-field bottom-strip gripper-finger stereo-wrap artifacts, lightly
    erodes semantic masks to strip tabletop/background edge bleed, and rejects
    depth outliers relative to the masked median depth.
    """
    h, w = depth_mm.shape[:2]
    eff_mask = mask
    if eff_mask is not None:
        m_u8 = (eff_mask > 0).astype(np.uint8)
        if erode_mask and int(np.count_nonzero(m_u8)) >= 400:
            kernel = np.ones((3, 3), dtype=np.uint8)
            eroded = cv2.erode(m_u8, kernel, iterations=1)
            if int(np.count_nonzero(eroded)) >= 120:
                m_u8 = eroded
        eff_mask = m_u8

    d_sub = depth_mm[::stride, ::stride].astype(np.float64) * 1e-3
    valid = (d_sub >= depth_min_m) & (d_sub <= depth_max_m)
    if bottom_finger_v_frac < 1.0 and bottom_finger_max_depth_m > 0.0:
        v_cut_sub = int(np.floor((h * float(bottom_finger_v_frac)) / stride))
        if v_cut_sub < valid.shape[0]:
            valid[v_cut_sub:, :] &= d_sub[v_cut_sub:, :] >= float(bottom_finger_max_depth_m)
    if eff_mask is not None:
        m_sub = eff_mask[::stride, ::stride] > 0
        valid &= m_sub

    ys_idx, xs_idx = np.nonzero(valid)
    if ys_idx.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    u = (xs_idx * stride).astype(np.float64)
    v = (ys_idx * stride).astype(np.float64)
    z = d_sub[ys_idx, xs_idx]

    # When segmented by an explicit 2D mask, reject background/foreground bleed outliers
    if eff_mask is not None and z.size >= 15:
        z_med = float(np.median(z))
        inlier = np.abs(z - z_med) <= 0.08
        if int(np.sum(inlier)) >= 10:
            u = u[inlier]
            v = v[inlier]
            z = z[inlier]

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.column_stack((x, y, z))


def _estimate_object_extent(
    pts_base: np.ndarray, center: np.ndarray
) -> Tuple[float, float]:
    """Compute robust (xy_radius_m, top_z_m) envelope of tracked object points."""
    if pts_base.shape[0] == 0:
        return 0.06, float(center[2]) + 0.03
    d_xy = np.linalg.norm(pts_base[:, :2] - center[None, :2], axis=1)
    r_xy = float(np.percentile(d_xy, 96))
    top_z = float(np.percentile(pts_base[:, 2], 98))
    return r_xy, top_z


def _robust_object_center(
    pts_base: np.ndarray, table_z_m: float = 0.0
) -> np.ndarray:
    """Compute physical body center of a 2.5D partial-view tabletop object cloud.

    Top-down RGB-D views heavily oversample the top/front face; blending median XY
    with the [5%, 95%] bounding midpoint and computing Z midpoint from tabletop/bottom
    to the 95th-percentile top height prevents grasping empty air above tall objects.
    """
    p05 = np.percentile(pts_base, 5, axis=0)
    p95 = np.percentile(pts_base, 95, axis=0)
    med = np.median(pts_base, axis=0)
    xy = 0.5 * med[:2] + 0.25 * (p05[:2] + p95[:2])
    z_low = float(table_z_m) if float(p05[2]) <= float(table_z_m) + 0.045 else float(p05[2])
    z_mid = 0.5 * (z_low + float(p95[2]))
    return np.array([float(xy[0]), float(xy[1]), float(z_mid)], dtype=np.float64)


def _estimate_pose_from_points_pca(
    pts_base: np.ndarray,
    R_prev: Optional[np.ndarray] = None,
    table_z_m: float = 0.0,
) -> np.ndarray:
    """Compute robust 3D body center + horizontal PCA principal-axis pose from object points.

    For nearly circular/isotropic objects (XY eigenvalue ratio < 1.35), preserves R_prev
    (or identity) so the wrist does not jitter randomly on rotationally symmetric objects.
    """
    center = _robust_object_center(pts_base, table_z_m=table_z_m)
    R_out = np.eye(3, dtype=np.float64) if R_prev is None else project_to_so3(R_prev)
    if pts_base.shape[0] >= 20:
        xy = pts_base[:, :2] - center[None, :2]
        cov = (xy.T @ xy) / max(1, xy.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # eigvals sorted ascending -> index 1 is principal axis
        lam_min = float(max(eigvals[0], 1e-8))
        lam_max = float(max(eigvals[1], 1e-8))
        if lam_max / lam_min >= 1.35:
            axis = eigvecs[:, 1]
            yaw = float(np.arctan2(axis[1], axis[0]))
            if R_prev is not None:
                prev_yaw = float(np.arctan2(R_prev[1, 0], R_prev[0, 0]))
                # Continuous 180-deg symmetric branch selection
                d1 = abs((yaw - prev_yaw + np.pi) % (2.0 * np.pi) - np.pi)
                d2 = abs((yaw + np.pi - prev_yaw + np.pi) % (2.0 * np.pi) - np.pi)
                if d2 < d1:
                    yaw = float((yaw + np.pi + np.pi) % (2.0 * np.pi) - np.pi)
            c, s = float(np.cos(yaw)), float(np.sin(yaw))
            R_out = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return se3_from_rp(R_out, center)


class Open3DPointCloudICPTracker(PoseTracker6D):
    """Real-time RGB-D point-to-plane ICP 6D pose tracker using Open3D.

    Works either with:
      - A supplied CAD mesh (.ply/.obj/.stl) sampled into a model point cloud, OR
      - Template-free mode: captures the foreground object cluster on the first
        valid frame (from semantic mask or DBSCAN tabletop cluster) as reference model.
    """

    def __init__(
        self,
        K: np.ndarray,
        voxel_size_m: float = 0.005,
        max_correspondence_dist_m: float = 0.03,
        max_iterations: int = 35,
        min_fitness: float = 0.35,
        table_z_m: float = 0.0,
        table_z_margin_m: float = 0.015,
        cad_mesh_path: Optional[str | Path] = None,
        stride: int = 2,
        workspace_min_m: Optional[np.ndarray] = None,
        workspace_max_m: Optional[np.ndarray] = None,
        depth_min_m: float = 0.16,
        depth_max_m: float = 1.50,
        allow_centroid_pca_fallback: bool = False,
    ) -> None:
        import open3d as o3d

        self._o3d = o3d
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.voxel_size_m = float(voxel_size_m)
        self.max_correspondence_dist_m = float(max_correspondence_dist_m)
        self.max_iterations = int(max_iterations)
        self.min_fitness = float(min_fitness)
        self.table_z_m = float(table_z_m)
        self.table_z_margin_m = float(table_z_margin_m)
        self.stride = max(1, int(stride))
        self.workspace_min_m = (
            None
            if workspace_min_m is None
            else np.asarray(workspace_min_m, dtype=np.float64).reshape(3)
        )
        self.workspace_max_m = (
            None
            if workspace_max_m is None
            else np.asarray(workspace_max_m, dtype=np.float64).reshape(3)
        )
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        self.allow_centroid_pca_fallback = bool(allow_centroid_pca_fallback)

        self._has_cad_model = False
        self._model_pcd = None
        self._last_T_obj2base: Optional[np.ndarray] = None
        self._anchor_z_mid: Optional[float] = None
        self._anchor_top_z: Optional[float] = None
        if cad_mesh_path is not None:
            self.load_cad_model(cad_mesh_path)
            self._has_cad_model = True

    def reset(self) -> None:
        self._last_T_obj2base = None
        self._anchor_z_mid = None
        self._anchor_top_z = None
        if not self._has_cad_model:
            self._model_pcd = None

    def set_template_points(self, points_obj: np.ndarray) -> None:
        """Explicitly set object-frame template point cloud (N, 3)."""
        o3d = self._o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points_obj, dtype=np.float64))
        if self.voxel_size_m > 0.0:
            pcd = pcd.voxel_down_sample(self.voxel_size_m)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=max(0.015, 3.0 * self.voxel_size_m), max_nn=30
            )
        )
        self._model_pcd = pcd

    def load_cad_model(self, mesh_path: str | Path, num_points: int = 1200) -> None:
        """Load CAD mesh via Open3D and sample surface points."""
        o3d = self._o3d
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if mesh.is_empty():
            raise ValueError(f"Failed to load non-empty CAD mesh from {mesh_path}")
        pcd = mesh.sample_points_uniformly(number_of_points=int(num_points))
        self.set_template_points(np.asarray(pcd.points, dtype=np.float64))

    def _select_dominant_cluster(
        self, pts_base: np.ndarray, ref_center: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Isolate clean dominant object cluster via Open3D DBSCAN on voxelized points."""
        if pts_base.shape[0] < 35:
            return pts_base
        o3d = self._o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_base)
        # Voxel downsample before DBSCAN so clustering takes < 2 ms instead of 40 ms on dense masks
        ds_vox = max(0.008, self.voxel_size_m)
        pcd_ds = pcd.voxel_down_sample(ds_vox)
        pts_ds = np.asarray(pcd_ds.points, dtype=np.float64)
        if pts_ds.shape[0] < 12:
            return pts_base
        labels = np.asarray(
            pcd_ds.cluster_dbscan(eps=0.028, min_points=6, print_progress=False),
            dtype=np.int64,
        )
        valid_labels = labels[labels >= 0]
        if valid_labels.size == 0:
            return pts_ds
        uniq, counts = np.unique(valid_labels, return_counts=True)
        # Prefer largest clusters; break ties / pick closest to ref_center when available
        if ref_center is None:
            best_lbl = int(uniq[int(np.argmax(counts))])
            return pts_ds[labels == best_lbl]

        best_score = float("inf")
        best_lbl = int(uniq[0])
        for lbl, cnt in zip(uniq, counts):
            if int(cnt) < 8:
                continue
            c = np.mean(pts_ds[labels == lbl], axis=0)
            dist = float(np.linalg.norm(c - ref_center))
            score = dist - 0.015 * np.log1p(float(cnt))
            if score < best_score:
                best_score = score
                best_lbl = int(lbl)
        cluster_pts = pts_ds[labels == best_lbl]
        return cluster_pts if cluster_pts.shape[0] >= 8 else pts_ds

    def _extract_scene_points_base(
        self,
        depth_mm: np.ndarray,
        T_cam2base: np.ndarray,
        mask: Optional[np.ndarray],
        T_prior_obj2base: Optional[np.ndarray],
    ) -> np.ndarray:
        pts_cam = _backproject_masked_depth(
            depth_mm,
            self.K,
            mask=mask,
            stride=self.stride,
            depth_min_m=self.depth_min_m,
            depth_max_m=self.depth_max_m,
        )
        if pts_cam.shape[0] == 0:
            return pts_cam
        pts_base = (T_cam2base[:3, :3] @ pts_cam.T).T + T_cam2base[:3, 3]

        # Crop to reachable tabletop workspace if configured (excludes monitor/keyboard/user!)
        if self.workspace_min_m is not None and self.workspace_max_m is not None:
            in_ws = (
                (pts_base[:, 0] >= self.workspace_min_m[0])
                & (pts_base[:, 0] <= self.workspace_max_m[0])
                & (pts_base[:, 1] >= self.workspace_min_m[1])
                & (pts_base[:, 1] <= self.workspace_max_m[1])
                & (pts_base[:, 2] >= self.workspace_min_m[2])
                & (pts_base[:, 2] <= self.workspace_max_m[2])
            )
            pts_base = pts_base[in_ws]
            if pts_base.shape[0] == 0:
                return pts_base

        # Remove tabletop points (slightly tighter margin when a semantic 2D mask is given)
        z_margin = min(self.table_z_margin_m, 0.012) if mask is not None else self.table_z_margin_m
        above_table = pts_base[:, 2] >= (self.table_z_m + z_margin)
        if int(np.sum(above_table)) >= 20 or mask is None:
            pts_base = pts_base[above_table]
        if pts_base.shape[0] == 0:
            return pts_base

        # For unmasked mode, crop ROI around prior or isolate dominant cluster
        if mask is None:
            if T_prior_obj2base is not None:
                center = T_prior_obj2base[:3, 3]
                dists = np.linalg.norm(pts_base - center[None, :], axis=1)
                roi = pts_base[dists <= 0.14]
                if roi.shape[0] >= 30:
                    pts_base = roi
            else:
                ref_c = np.array([0.36, 0.0, 0.06], dtype=np.float64)
                pts_base = self._select_dominant_cluster(pts_base, ref_center=ref_c)
        else:
            # Even with a semantic mask, strip isolated background speckles via DBSCAN
            pts_base = self._select_dominant_cluster(
                pts_base,
                ref_center=(T_prior_obj2base[:3, 3] if T_prior_obj2base is not None else None),
            )
        return pts_base

    def track(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        T_cam2base: np.ndarray,
        T_prior_obj2base: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> TrackResult:
        t0 = time.perf_counter()
        o3d = self._o3d
        if depth_mm is None:
            return TrackResult(success=False, source="icp")

        pts_base = self._extract_scene_points_base(depth_mm, T_cam2base, mask, T_prior_obj2base)
        if pts_base.shape[0] < 30:
            return TrackResult(
                success=False,
                num_points=int(pts_base.shape[0]),
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="icp",
            )

        # Template-free initialization on first frame
        if self._model_pcd is None:
            T_init = _estimate_pose_from_points_pca(
                pts_base, R_prev=None, table_z_m=self.table_z_m
            )
            centroid = T_init[:3, 3]
            R_init = T_init[:3, :3]
            pts_obj = (R_init.T @ (pts_base - centroid[None, :]).T).T
            self.set_template_points(pts_obj)
            self._last_T_obj2base = T_init
            T_obj2cam = se3_inv(T_cam2base) @ T_init
            r_xy, top_z = _estimate_object_extent(pts_base, centroid)
            if pts_base.shape[0] >= 60:
                self._anchor_z_mid = float(centroid[2])
                self._anchor_top_z = float(top_z)
            return TrackResult(
                success=True,
                T_obj2cam=T_obj2cam,
                T_obj2base=T_init,
                confidence=0.85,
                inlier_ratio=1.0,
                num_points=int(pts_base.shape[0]),
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="icp",
                object_points_base=pts_base,
                object_radius_m=r_xy,
                object_top_z_m=top_z,
            )

        scene_pcd = o3d.geometry.PointCloud()
        scene_pcd.points = o3d.utility.Vector3dVector(pts_base)
        if self.voxel_size_m > 0.0:
            scene_pcd = scene_pcd.voxel_down_sample(self.voxel_size_m)
        if len(scene_pcd.points) < 20:
            return TrackResult(
                success=False,
                num_points=len(scene_pcd.points),
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="icp",
            )

        scene_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=max(0.015, 3.0 * self.voxel_size_m), max_nn=30
            )
        )

        # Initial guess from EKF prior, else last pose, else scene centroid
        if T_prior_obj2base is not None:
            T_init = np.asarray(T_prior_obj2base, dtype=np.float64).copy()
        elif self._last_T_obj2base is not None:
            T_init = self._last_T_obj2base.copy()
        else:
            T_init = _estimate_pose_from_points_pca(
                pts_base, R_prev=None, table_z_m=self.table_z_m
            )

        # If semantically masked and the object moved significantly (e.g. after occlusion),
        # re-center translation onto the clean masked cloud before running ICP!
        c_mask = _robust_object_center(pts_base, table_z_m=self.table_z_m)
        r_xy_mask, top_z_mask = _estimate_object_extent(pts_base, c_mask)
        # Guard against close-range partial-view Z-collapse (when the top of a tabletop object
        # exits the Eye-in-Hand FOV or hits depth_min_m, leaving only low table-edge pixels).
        cam_z_m = float(T_cam2base[2, 3])
        if mask is not None and self.allow_centroid_pca_fallback:
            if pts_base.shape[0] >= 80 and cam_z_m >= 0.21:
                if self._anchor_top_z is None:
                    self._anchor_top_z = float(top_z_mask)
                    self._anchor_z_mid = float(c_mask[2])
                else:
                    self._anchor_top_z = 0.85 * self._anchor_top_z + 0.15 * float(top_z_mask)
                    self._anchor_z_mid = 0.85 * self._anchor_z_mid + 0.15 * float(c_mask[2])
            elif (
                self._anchor_top_z is not None
                and self._anchor_z_mid is not None
                and float(top_z_mask) < self._anchor_top_z - 0.028
            ):
                c_mask = c_mask.copy()
                c_mask[2] = float(self._anchor_z_mid)
                top_z_mask = max(float(top_z_mask), float(self._anchor_top_z))

        if mask is not None and float(np.linalg.norm(c_mask - T_init[:3, 3])) > 0.04:
            T_init = T_init.copy()
            T_init[:3, 3] = c_mask

        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6,
            relative_rmse=1e-6,
            max_iteration=self.max_iterations,
        )
        estimation = (
            o3d.pipelines.registration.TransformationEstimationPointToPlane()
            if scene_pcd.has_normals()
            else o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )
        reg = o3d.pipelines.registration.registration_icp(
            self._model_pcd,
            scene_pcd,
            self.max_correspondence_dist_m,
            T_init,
            estimation,
            criteria,
        )

        fitness = float(reg.fitness)
        rmse = float(reg.inlier_rmse)
        if fitness < self.min_fitness:
            # When driven by a high-confidence semantic mask (YOLOE), gracefully fall back
            # to 3D body center + horizontal PCA principal-axis pose if viewpoint shift lowered ICP fitness
            if self.allow_centroid_pca_fallback and mask is not None and pts_base.shape[0] >= 35:
                R_prev = (
                    T_init[:3, :3]
                    if T_init is not None
                    else (self._last_T_obj2base[:3, :3] if self._last_T_obj2base is not None else None)
                )
                T_pca = _estimate_pose_from_points_pca(
                    pts_base, R_prev=R_prev, table_z_m=self.table_z_m
                )
                T_pca[:3, 3] = c_mask
                self._last_T_obj2base = T_pca
                T_obj2cam = se3_inv(T_cam2base) @ T_pca
                return TrackResult(
                    success=True,
                    T_obj2cam=T_obj2cam,
                    T_obj2base=T_pca,
                    confidence=0.72,
                    inlier_ratio=fitness,
                    num_points=len(scene_pcd.points),
                    latency_ms=(time.perf_counter() - t0) * 1e3,
                    source="icp_pca",
                    object_points_base=pts_base,
                    object_radius_m=r_xy_mask,
                    object_top_z_m=top_z_mask,
                )
            return TrackResult(
                success=False,
                confidence=fitness,
                inlier_ratio=fitness,
                num_points=len(scene_pcd.points),
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="icp",
            )

        T_est = np.asarray(reg.transformation, dtype=np.float64).copy()
        T_est[:3, :3] = project_to_so3(T_est[:3, :3])
        # In markerless tabletop YOLOE+ICP mode, prevent unconstrained 2.5D Point-to-Plane ICP
        # from pitching/rolling through the table or collapsing Z under partial close-up views!
        if mask is not None and self.allow_centroid_pca_fallback:
            yaw_icp = float(np.arctan2(T_est[1, 0], T_est[0, 0]))
            cy, sy = float(np.cos(yaw_icp)), float(np.sin(yaw_icp))
            T_est[:3, :3] = np.array(
                [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
            )
            if float(np.linalg.norm(T_est[:2, 3] - c_mask[:2])) > 0.025:
                T_est[:2, 3] = 0.35 * T_est[:2, 3] + 0.65 * c_mask[:2]
            if abs(float(T_est[2, 3] - c_mask[2])) > 0.015:
                T_est[2, 3] = float(c_mask[2])
        self._last_T_obj2base = T_est
        T_obj2cam = se3_inv(T_cam2base) @ T_est
        conf = float(np.clip(fitness * np.exp(-rmse / max(1e-3, self.max_correspondence_dist_m)), 0.0, 1.0))
        r_xy, top_z = _estimate_object_extent(pts_base, T_est[:3, 3])
        if mask is not None and self.allow_centroid_pca_fallback and self._anchor_top_z is not None:
            top_z = max(float(top_z), float(self._anchor_top_z))

        return TrackResult(
            success=True,
            T_obj2cam=T_obj2cam,
            T_obj2base=T_est,
            confidence=conf,
            inlier_ratio=fitness,
            num_points=len(scene_pcd.points),
            latency_ms=(time.perf_counter() - t0) * 1e3,
            source="icp",
            object_points_base=pts_base,
            object_radius_m=r_xy,
            object_top_z_m=top_z,
        )


# ---------------------------------------------------------------------------
# 2b. Open-Vocabulary YOLOE Segmentation + Open3D ICP 6D Tracker
# ---------------------------------------------------------------------------


class YoloEICPTracker(PoseTracker6D):
    """Real-time markerless 6D tracker fusing YOLOE instance masks with Open3D ICP.

    Pipeline per RGB-D frame (~6–8 ms on RTX 4090 D):
      1. Run open-vocabulary YOLOE-seg (`yoloe-26s-seg.pt`) for user target prompt(s).
      2. Filter candidate masks against reachable tabletop workspace & bottom gripper band.
      3. Lock onto the candidate consistent with `T_prior_obj2base` (or highest confidence).
      4. Feed the clean semantic mask into hardened `Open3DPointCloudICPTracker` (with
         centroid+PCA fallback under large viewpoint changes) for 6D pose + dynamic extent.
    """

    def __init__(
        self,
        K: np.ndarray,
        target_classes: List[str],
        icp_tracker: Open3DPointCloudICPTracker,
        model_path: str | Path = "/home/tony/wey/rebot_developer/rebot_grasp/models/yoloe-26l-seg.pt",
        text_encoder_dir: str | Path = "/home/tony/wey/rebot_developer/wrc/models",
        device: str = "cuda:0",
        conf: float = 0.20,
        iou: float = 0.45,
        container_classes: Optional[List[str]] = None,
        detector_fn: Optional[Callable[[np.ndarray], List[Tuple[str, float, np.ndarray]]]] = None,
    ) -> None:
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.target_classes = [str(c).strip() for c in target_classes if str(c).strip()]
        if not self.target_classes:
            self.target_classes = ["box", "block", "cup", "bottle"]
        self.container_classes = [
            str(c).strip() for c in (container_classes or []) if str(c).strip()
        ]
        self._target_class_set = {c.lower() for c in self.target_classes}
        self._container_class_set = {c.lower() for c in self.container_classes}
        self.icp = icp_tracker
        self.model_path = Path(model_path)
        self.text_encoder_dir = Path(text_encoder_dir)
        self.device = str(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self._detector_fn = detector_fn
        self._model: Any = None
        if self._detector_fn is None:
            self._init_model()

    def _init_model(self) -> None:
        from ultralytics import YOLO

        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLOE model weights not found: {self.model_path}")
        model = YOLO(str(self.model_path))

        # Ultralytics MobileCLIPTS resolves 'mobileclip2_b.ts' relative to CWD;
        # switch temporarily to text_encoder_dir so set_classes works offline from any CWD.
        prompt_classes = list(dict.fromkeys(self.target_classes + self.container_classes))
        old_cwd = os.getcwd()
        try:
            if self.text_encoder_dir.is_dir():
                os.chdir(str(self.text_encoder_dir))
            model.set_classes(prompt_classes)
        finally:
            os.chdir(old_cwd)

        # Warm up CUDA JIT once during init (before robot lifts off cradle!)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        try:
            model.predict(dummy, verbose=False, device=self.device, conf=self.conf, iou=self.iou)
        except Exception:
            # Graceful fallback to CPU if CUDA device unavailable
            self.device = "cpu"
            model.predict(dummy, verbose=False, device=self.device, conf=self.conf, iou=self.iou)
        self._model = model

    def reset(self) -> None:
        self.icp.reset()

    def _detect_masks(
        self, color_bgr: np.ndarray
    ) -> Tuple[List[Tuple[str, float, np.ndarray]], List[Tuple[str, float, Tuple[int, int, int, int]]]]:
        """Return (valid_masks [(cls, conf, mask_u8)], all_boxes [(cls, conf, xyxy)])."""
        if self._detector_fn is not None:
            dets_in = self._detector_fn(color_bgr)
            boxes_in: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
            for cls_name, conf_i, m_u8 in dets_in:
                ys_b, xs_b = np.nonzero(m_u8)
                if ys_b.size > 0:
                    boxes_in.append(
                        (
                            cls_name,
                            conf_i,
                            (int(xs_b.min()), int(ys_b.min()), int(xs_b.max()), int(ys_b.max())),
                        )
                    )
            return dets_in, boxes_in

        h, w = color_bgr.shape[:2]
        results = self._model.predict(
            color_bgr,
            verbose=False,
            device=self.device,
            conf=self.conf,
            iou=self.iou,
        )
        out: List[Tuple[str, float, np.ndarray]] = []
        all_boxes: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
        if not results:
            return out, all_boxes
        r0 = results[0]
        boxes = getattr(r0, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return out, all_boxes
        names = getattr(r0, "names", {})
        masks_obj = getattr(r0, "masks", None)
        mask_data = getattr(masks_obj, "data", None) if masks_obj is not None else None

        for i in range(len(boxes)):
            conf_i = float(boxes.conf[i].item())
            cls_id = int(boxes.cls[i].item())
            if isinstance(names, dict):
                cls_name = str(names.get(cls_id, cls_id))
            elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
                cls_name = str(names[cls_id])
            else:
                cls_name = str(cls_id)

            xyxy = boxes.xyxy[i].detach().cpu().numpy().astype(int)
            x1, y1 = max(0, int(xyxy[0])), max(0, int(xyxy[1]))
            x2, y2 = min(w - 1, int(xyxy[2])), min(h - 1, int(xyxy[3]))
            all_boxes.append((cls_name, conf_i, (x1, y1, x2, y2)))

            mask_u8: Optional[np.ndarray] = None
            if mask_data is not None and len(mask_data) > i:
                m_raw = mask_data[i].detach().cpu().numpy().astype(np.float32)
                if m_raw.shape != (h, w):
                    m_raw = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_NEAREST)
                mask_u8 = (m_raw > 0.5).astype(np.uint8)
            else:
                mask_u8 = np.zeros((h, w), dtype=np.uint8)
                mask_u8[y1 : y2 + 1, x1 : x2 + 1] = 1

            # Ignore detections sitting almost entirely in the bottom gripper-finger strip
            ys_m = np.nonzero(mask_u8)[0]
            if ys_m.size < 80 or float(np.median(ys_m)) >= 0.80 * h:
                continue
            out.append((cls_name, conf_i, mask_u8))
        return out, all_boxes

    def track(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        T_cam2base: np.ndarray,
        T_prior_obj2base: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> TrackResult:
        t0 = time.perf_counter()
        if color_bgr is None or depth_mm is None:
            return TrackResult(success=False, source="yoloe_icp")

        if mask is not None:
            # Allow caller-supplied mask override
            res = self.icp.track(
                color_bgr, depth_mm, T_cam2base, T_prior_obj2base=T_prior_obj2base, mask=mask
            )
            res.latency_ms = (time.perf_counter() - t0) * 1e3
            res.source = "yoloe_icp" if res.source == "icp" else f"yoloe_{res.source}"
            return res

        dets, all_boxes = self._detect_masks(color_bgr)
        if not dets:
            return TrackResult(
                success=False,
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="yoloe_icp",
                all_detections=all_boxes,
            )

        # Score target candidates (filtered by target_classes when container_classes are also prompted)
        ws_center = np.array([0.36, 0.0, 0.06], dtype=np.float64)
        best_cand: Optional[Tuple[str, float, np.ndarray]] = None
        best_score = -1e9
        for cls_name, conf_i, m_u8 in dets:
            if self._container_class_set and cls_name.lower() not in self._target_class_set:
                continue
            pts_cam_fast = _backproject_masked_depth(
                depth_mm,
                self.K,
                mask=m_u8,
                stride=max(4, self.icp.stride),
                depth_min_m=self.icp.depth_min_m,
                depth_max_m=self.icp.depth_max_m,
                erode_mask=False,
            )
            if pts_cam_fast.shape[0] < 10:
                continue
            pts_c = (T_cam2base[:3, :3] @ pts_cam_fast.T).T + T_cam2base[:3, 3]
            if self.icp.workspace_min_m is not None and self.icp.workspace_max_m is not None:
                in_ws = (
                    (pts_c[:, 0] >= self.icp.workspace_min_m[0])
                    & (pts_c[:, 0] <= self.icp.workspace_max_m[0])
                    & (pts_c[:, 1] >= self.icp.workspace_min_m[1])
                    & (pts_c[:, 1] <= self.icp.workspace_max_m[1])
                    & (pts_c[:, 2] >= self.icp.workspace_min_m[2])
                    & (pts_c[:, 2] <= self.icp.workspace_max_m[2])
                )
                pts_c = pts_c[in_ws]
            if pts_c.shape[0] < 8:
                continue
            c_med = np.median(pts_c, axis=0)
            if T_prior_obj2base is not None:
                d_prior = float(np.linalg.norm(c_med - T_prior_obj2base[:3, 3]))
                score = conf_i - 3.0 * min(d_prior, 0.25)
            else:
                d_ws = float(np.linalg.norm(c_med[:2] - ws_center[:2]))
                score = conf_i - 0.35 * d_ws
            if score > best_score:
                best_score = score
                best_cand = (cls_name, conf_i, m_u8)

        # Select best container detection (distinct from chosen target mask)
        best_container: Optional[Tuple[str, float, Tuple[int, int, int, int], np.ndarray]] = None
        if self._container_class_set:
            tgt_mask_bool = (best_cand[2] > 0) if best_cand is not None else None
            best_c_conf = -1.0
            for cls_name, conf_i, m_u8 in dets:
                if cls_name.lower() not in self._container_class_set:
                    continue
                m_bool = m_u8 > 0
                if tgt_mask_bool is not None:
                    inter = int(np.count_nonzero(m_bool & tgt_mask_bool))
                    union = max(1, int(np.count_nonzero(m_bool | tgt_mask_bool)))
                    if (inter / union) > 0.50:
                        continue
                if conf_i > best_c_conf:
                    ys_c, xs_c = np.nonzero(m_bool)
                    if ys_c.size > 0:
                        bbox_c = (
                            int(xs_c.min()),
                            int(ys_c.min()),
                            int(xs_c.max()),
                            int(ys_c.max()),
                        )
                        best_c_conf = conf_i
                        best_container = (cls_name, conf_i, bbox_c, m_u8)

        if best_cand is None:
            res_empty = TrackResult(
                success=False,
                latency_ms=(time.perf_counter() - t0) * 1e3,
                source="yoloe_icp",
                all_detections=all_boxes,
            )
            if best_container is not None:
                res_empty.container_label = best_container[0]
                res_empty.container_conf = float(best_container[1])
                res_empty.container_bbox = best_container[2]
                res_empty.container_mask_u8 = best_container[3]
            return res_empty

        best_cls, best_conf, best_mask = best_cand
        res = self.icp.track(
            color_bgr, depth_mm, T_cam2base, T_prior_obj2base=T_prior_obj2base, mask=best_mask
        )
        res.latency_ms = (time.perf_counter() - t0) * 1e3
        res.label = best_cls
        res.source = "yoloe_icp" if res.source == "icp" else f"yoloe_{res.source}"
        res.mask_u8 = best_mask
        res.all_detections = all_boxes
        if res.success:
            res.confidence = float(best_conf)
        if best_container is not None:
            res.container_label = best_container[0]
            res.container_conf = float(best_container[1])
            res.container_bbox = best_container[2]
            res.container_mask_u8 = best_container[3]
        return res


# ---------------------------------------------------------------------------
# 3. FoundationPose HTTP / Local Microservice Client Adapter
# ---------------------------------------------------------------------------


def _obb_extent_radius_and_top_z(
    T_obj2base: np.ndarray, extents_m: Optional[np.ndarray]
) -> Tuple[Optional[float], Optional[float]]:
    """Compute horizontal bounding radius and top Z in base frame from 3D OBB extents."""
    if extents_m is None:
        return None, None
    ext = np.asarray(extents_m, dtype=np.float64).reshape(3)
    if not np.isfinite(ext).all() or np.any(ext <= 0.0):
        return None, None
    hx, hy, hz = 0.5 * ext
    corners_local = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    corners_base = (T_obj2base[:3, :3] @ corners_local.T).T + T_obj2base[:3, 3]
    r_xy = float(np.max(np.linalg.norm(corners_base[:, :2] - T_obj2base[None, :2, 3], axis=1)))
    top_z = float(np.max(corners_base[:, 2]))
    return r_xy, top_z


def _project_obb_mask(
    T_obj2cam: np.ndarray,
    extents_m: Optional[np.ndarray],
    K: np.ndarray,
    img_hw: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Project 8 corners of a 3D OBB into a crisp convex-hull binary mask for AnyGrasp steering."""
    if extents_m is None:
        return None
    ext = np.asarray(extents_m, dtype=np.float64).reshape(3)
    if not np.isfinite(ext).all() or np.any(ext <= 0.0):
        return None
    h, w = int(img_hw[0]), int(img_hw[1])
    hx, hy, hz = 0.52 * ext
    corners_local = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    corners_cam = (T_obj2cam[:3, :3] @ corners_local.T).T + T_obj2cam[:3, 3]
    if np.any(corners_cam[:, 2] <= 0.06):
        return None
    uv = (K @ corners_cam.T).T
    pts_2d = np.rint(uv[:, :2] / uv[:, 2:3]).astype(np.int32)
    pts_2d[:, 0] = np.clip(pts_2d[:, 0], 0, w - 1)
    pts_2d[:, 1] = np.clip(pts_2d[:, 1], 0, h - 1)
    hull = cv2.convexHull(pts_2d)
    if hull is None or hull.shape[0] < 3:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask if int(np.count_nonzero(mask)) >= 50 else None


class FoundationPoseClientTracker(PoseTracker6D):
    """Pluggable client for an external FoundationPose server (separate CUDA env).

    Protocol (HTTP/1.1 Keep-Alive JSON over POST, or injectable transport_fn for tests):
      - First call (not registered): POST {endpoint_url}/register  (with YOLOE auto-mask if enabled)
      - Subsequent calls:            POST {endpoint_url}/track_one (~15-25 ms @ 30 Hz on RTX 4090 D)
      - On reset():                  POST {endpoint_url}/reset
    Request payload:
      {
        "mesh_name": str,
        "K": 3x3 list,
        "rgb_jpeg_b64": str,
        "depth_png_b64": str,      # uint16 depth in mm
        "mask_png_b64": str | null,
        "T_prior_obj2cam": 4x4 list | null
      }
    Response payload:
      {"ok": bool, "T_obj2cam": 4x4 list, "confidence": float, "extents": [dx, dy, dz]}
    """

    def __init__(
        self,
        K: np.ndarray,
        endpoint_url: str = "http://127.0.0.1:5055",
        mesh_name: str = "target_box",
        timeout_s: float = 0.25,
        register_timeout_s: float = 6.0,
        max_send_width: int = 640,
        table_z_m: Optional[float] = None,
        workspace_min_m: Optional[np.ndarray] = None,
        workspace_max_m: Optional[np.ndarray] = None,
        min_track_cam_dist_m: float = 0.195,
        yoloe_verify_interval: int = 8,
        yoloe_recheck_dist_m: float = 0.09,
        fallback_tracker: Optional[PoseTracker6D] = None,
        mask_detector: Optional[YoloEICPTracker] = None,
        transport_fn: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.endpoint_url = endpoint_url.rstrip("/")
        parsed = urllib.parse.urlparse(self.endpoint_url)
        self._http_host = parsed.hostname or "127.0.0.1"
        self._http_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._http_base_path = parsed.path.rstrip("/")
        self._conn: Optional[http.client.HTTPConnection] = None

        self.mesh_name = str(mesh_name)
        self.timeout_s = float(timeout_s)
        self.register_timeout_s = float(max(register_timeout_s, timeout_s))
        self.max_send_width = int(max_send_width)
        self.table_z_m = None if table_z_m is None else float(table_z_m)
        self.workspace_min_m = (
            None
            if workspace_min_m is None
            else np.asarray(workspace_min_m, dtype=np.float64).reshape(3)
        )
        self.workspace_max_m = (
            None
            if workspace_max_m is None
            else np.asarray(workspace_max_m, dtype=np.float64).reshape(3)
        )
        self.min_track_cam_dist_m = float(min_track_cam_dist_m)
        self.yoloe_verify_interval = max(1, int(yoloe_verify_interval))
        self.yoloe_recheck_dist_m = float(yoloe_recheck_dist_m)
        self.fallback_tracker = fallback_tracker
        self.mask_detector = mask_detector
        self._transport_fn = transport_fn
        self._registered = False
        self._consec_track_fails = 0
        self._last_extents_m: Optional[np.ndarray] = None
        self._last_T_obj2base: Optional[np.ndarray] = None
        self._last_label: str = ""
        self._last_mask_u8: Optional[np.ndarray] = None
        self._last_mask_cam_pos: Optional[np.ndarray] = None
        self._container_seen: bool = False
        self._track_calls_since_verify: int = 0
        self._yoloe_miss_streak: int = 0

    def _close_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        self._close_conn()

    def __del__(self) -> None:
        self._close_conn()

    def reset(self) -> None:
        self._registered = False
        self._consec_track_fails = 0
        self._last_T_obj2base = None
        self._last_mask_u8 = None
        self._last_mask_cam_pos = None
        self._container_seen = False
        self._track_calls_since_verify = 0
        self._yoloe_miss_streak = 0
        if self._transport_fn is None:
            try:
                self._post_json("reset", {}, timeout_s=0.35)
            except Exception:
                self._close_conn()
        if self.mask_detector is not None:
            self.mask_detector.reset()
        if self.fallback_tracker is not None and self.fallback_tracker is not self.mask_detector:
            self.fallback_tracker.reset()

    @staticmethod
    def _encode_image(img: np.ndarray, ext: str) -> str:
        if ext == ".jpg":
            params = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        elif ext == ".png":
            params = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
        else:
            params = []
        ok, buf = cv2.imencode(ext, img, params)
        if not ok:
            raise ValueError(f"cv2.imencode failed for {ext}")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _post_json(
        self, route: str, payload: Dict[str, Any], timeout_s: Optional[float] = None
    ) -> Dict[str, Any]:
        if self._transport_fn is not None:
            return self._transport_fn(route, payload)
        t_out = float(self.timeout_s if timeout_s is None else timeout_s)
        path = f"{self._http_base_path}/{route.lstrip('/')}"
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        for attempt in range(2):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(
                        self._http_host, self._http_port, timeout=t_out
                    )
                else:
                    self._conn.timeout = t_out
                    if self._conn.sock is not None:
                        self._conn.sock.settimeout(t_out)
                self._conn.request("POST", path, body=data, headers=headers)
                resp = self._conn.getresponse()
                body = resp.read()
                if resp.status >= 400:
                    raise OSError(f"HTTP {resp.status} from {path}")
                return json.loads(body.decode("utf-8"))
            except Exception:
                self._close_conn()
                if attempt == 1:
                    raise
        raise OSError(f"Failed POST {path}")

    def track(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        T_cam2base: np.ndarray,
        T_prior_obj2base: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> TrackResult:
        t0 = time.perf_counter()
        det_res: Optional[TrackResult] = None
        eff_mask = mask

        # On registration (or until visual container is detected once), automatically obtain
        # target & container masks from our YOLOE-26l-seg front-end when configured.
        need_container = bool(
            self.mask_detector is not None
            and getattr(self.mask_detector, "container_classes", None)
            and not self._container_seen
        )
        if self.mask_detector is not None and ((not self._registered and eff_mask is None) or need_container):
            det_res = self.mask_detector.track(
                color_bgr, depth_mm, T_cam2base, T_prior_obj2base=T_prior_obj2base
            )
            if det_res.container_mask_u8 is not None or det_res.container_bbox is not None:
                self._container_seen = True
            if not self._registered and eff_mask is None:
                eff_mask = det_res.mask_u8 if det_res.success else None
                if det_res.label:
                    self._last_label = det_res.label
                if eff_mask is None:
                    # Target not yet visible for initial /register — return cleanly without error!
                    return TrackResult(
                        success=False,
                        latency_ms=(time.perf_counter() - t0) * 1e3,
                        source="foundationpose",
                        all_detections=det_res.all_detections,
                        container_label=det_res.container_label,
                        container_conf=det_res.container_conf,
                        container_bbox=det_res.container_bbox,
                        container_mask_u8=det_res.container_mask_u8,
                    )

        # Near depth blind-zone guard for Eye-in-Hand cameras (Gemini 2 min depth = 0.16 m):
        # When camera approaches < 17.5 cm from the target during final insertion/grasp-close,
        # stereo depth turns black and FoundationPose /track_one sinks Z below the tabletop!
        # Freeze cleanly (return success=False WITHOUT losing registration) so the EKF holds
        # the locked overhead AnyGrasp pose through final close.
        T_ref_obj2base = T_prior_obj2base if T_prior_obj2base is not None else self._last_T_obj2base
        T_ref_cam: Optional[np.ndarray] = None
        cam_dist_m = float("inf")
        if self._registered and T_ref_obj2base is not None:
            T_ref_cam = se3_inv(T_cam2base) @ T_ref_obj2base
            cam_dist_m = float(np.linalg.norm(T_ref_cam[:3, 3]))
            if self.min_track_cam_dist_m > 0.0 and cam_dist_m < self.min_track_cam_dist_m:
                return TrackResult(
                    success=False,
                    latency_ms=(time.perf_counter() - t0) * 1e3,
                    source="foundationpose_near_blind_zone",
                )
            if (
                cam_dist_m < max(self.min_track_cam_dist_m + 0.035, 0.21)
                and depth_mm is not None
                and self._last_extents_m is not None
            ):
                obb_m = _project_obb_mask(T_ref_cam, self._last_extents_m, self.K, depth_mm.shape[:2])
                if obb_m is not None:
                    d_roi = depth_mm[obb_m > 0]
                    if d_roi.size >= 50 and float(np.mean(d_roi >= 100)) < 0.18:
                        return TrackResult(
                            success=False,
                            latency_ms=(time.perf_counter() - t0) * 1e3,
                            source="foundationpose_near_blind_zone",
                        )

        # Periodic overhead YOLOE semantic cross-check:
        # FoundationPose /track_one is a local refiner without a confidence score — if a hand
        # drags it off the toy or it registers on empty desk, YOLOE (~7 ms every 8 frames)
        # immediately detects >9 cm XY divergence and forces clean /register re-lock!
        if (
            self._registered
            and eff_mask is None
            and self.mask_detector is not None
            and cam_dist_m >= 0.21
        ):
            self._track_calls_since_verify += 1
            if self._track_calls_since_verify >= self.yoloe_verify_interval:
                self._track_calls_since_verify = 0
                det_verify = self.mask_detector.track(
                    color_bgr, depth_mm, T_cam2base, T_prior_obj2base=None
                )
                if det_verify.container_mask_u8 is not None or det_verify.container_bbox is not None:
                    self._container_seen = True
                if (
                    det_verify.success
                    and det_verify.mask_u8 is not None
                    and det_verify.T_obj2base is not None
                ):
                    self._yoloe_miss_streak = 0
                    det_res = det_verify
                    if det_verify.label:
                        self._last_label = det_verify.label
                    self._last_mask_u8 = det_verify.mask_u8.copy()
                    self._last_mask_cam_pos = T_cam2base[:3, 3].copy()
                    if T_ref_obj2base is not None:
                        d_xy_ver = float(
                            np.linalg.norm(
                                det_verify.T_obj2base[:2, 3] - T_ref_obj2base[:2, 3]
                            )
                        )
                        if d_xy_ver > self.yoloe_recheck_dist_m:
                            # Semantic mismatch (drifted onto hand or empty desk): force /register!
                            self._registered = False
                            self._consec_track_fails = 0
                            eff_mask = det_verify.mask_u8
                elif float(T_cam2base[2, 3]) >= 0.20 and cam_dist_m >= 0.22:
                    self._yoloe_miss_streak += 1
                    if self._yoloe_miss_streak >= 3:
                        self._registered = False
                        self._yoloe_miss_streak = 0
                        self._last_T_obj2base = None
                        self._last_mask_u8 = None
                        if self._transport_fn is None:
                            try:
                                self._post_json("reset", {}, timeout_s=0.25)
                            except Exception:
                                self._close_conn()
                        return TrackResult(
                            success=False,
                            latency_ms=(time.perf_counter() - t0) * 1e3,
                            source="foundationpose_yoloe_absent",
                        )

        route = "track_one" if self._registered else "register"
        req_timeout = self.timeout_s if self._registered else self.register_timeout_s
        T_prior_cam = (
            (se3_inv(T_cam2base) @ T_prior_obj2base).tolist()
            if T_prior_obj2base is not None
            else None
        )

        # Downscale 1280x720 -> 640x360 (scaling K identically) for ~3.5x faster IPC + GPU depth prep
        K_send = self.K.copy()
        rgb_send = color_bgr
        depth_send = depth_mm
        mask_send = eff_mask
        if (
            self.max_send_width > 0
            and rgb_send is not None
            and rgb_send.shape[1] > self.max_send_width
        ):
            src_h, src_w = int(rgb_send.shape[0]), int(rgb_send.shape[1])
            scale = float(self.max_send_width) / float(src_w)
            dst_w = int(round(src_w * scale))
            dst_h = max(1, int(round(src_h * scale)))
            sx = float(dst_w) / float(src_w)
            sy = float(dst_h) / float(src_h)
            K_send[0, :] *= sx
            K_send[1, :] *= sy
            rgb_send = cv2.resize(rgb_send, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
            if depth_send is not None:
                depth_send = cv2.resize(depth_send, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)
            if mask_send is not None:
                mask_send = cv2.resize(
                    (mask_send > 0).astype(np.uint8), (dst_w, dst_h), interpolation=cv2.INTER_NEAREST
                )

        payload: Dict[str, Any] = {
            "mesh_name": self.mesh_name,
            "K": K_send.tolist(),
            "rgb_jpeg_b64": self._encode_image(rgb_send, ".jpg") if rgb_send is not None else "",
            "depth_png_b64": self._encode_image(depth_send.astype(np.uint16), ".png")
            if depth_send is not None
            else "",
            "mask_png_b64": self._encode_image((mask_send > 0).astype(np.uint8) * 255, ".png")
            if mask_send is not None
            else None,
            "T_prior_obj2cam": T_prior_cam,
        }

        try:
            resp = self._post_json(route, payload, timeout_s=req_timeout)
            if resp.get("ok", False) and "T_obj2cam" in resp:
                T_obj2cam = np.asarray(resp["T_obj2cam"], dtype=np.float64).reshape(4, 4)
                T_obj2cam[:3, :3] = project_to_so3(T_obj2cam[:3, :3])
                T_obj2base = T_cam2base @ T_obj2cam

                # Physical anti-drift sanity guard (catches close-range / post-occlusion runaway
                # where FoundationPose track_one drifts below the tabletop or out of workspace!)
                drifted = False
                if route == "track_one":
                    p_b = T_obj2base[:3, 3]
                    if self.table_z_m is not None and float(p_b[2]) < float(self.table_z_m) - 0.012:
                        drifted = True
                    if self.workspace_min_m is not None and np.any(p_b < self.workspace_min_m - 0.06):
                        drifted = True
                    if self.workspace_max_m is not None and np.any(p_b > self.workspace_max_m + 0.06):
                        drifted = True
                    if T_prior_obj2base is not None:
                        jump = float(np.linalg.norm(p_b - T_prior_obj2base[:3, 3]))
                        if jump > 0.14:
                            drifted = True

                if drifted:
                    self._consec_track_fails += 1
                    if self._consec_track_fails >= 3:
                        self._registered = False
                        self._consec_track_fails = 0
                        self._last_T_obj2base = None
                        self._last_mask_u8 = None
                        if self._transport_fn is None:
                            try:
                                self._post_json("reset", {}, timeout_s=0.25)
                            except Exception:
                                self._close_conn()
                    return TrackResult(
                        success=False,
                        latency_ms=(time.perf_counter() - t0) * 1e3,
                        source="foundationpose_drift_rejected",
                    )

                self._registered = True
                self._consec_track_fails = 0
                self._last_T_obj2base = T_obj2base.copy()
                if route == "register":
                    self._track_calls_since_verify = 0
                    self._yoloe_miss_streak = 0
                ext_raw = resp.get("extents")
                if ext_raw is not None:
                    self._last_extents_m = np.asarray(ext_raw, dtype=np.float64).reshape(3)
                if eff_mask is not None:
                    self._last_mask_u8 = eff_mask.copy()
                    self._last_mask_cam_pos = T_cam2base[:3, 3].copy()

                # Provide a crisp target mask on EVERY frame so AnyGraspWorker uses (mask)
                # steering (zero box-edge contamination!) instead of falling back to target_roi.
                out_mask = eff_mask
                if out_mask is None:
                    if (
                        self._last_mask_u8 is not None
                        and self._last_mask_cam_pos is not None
                        and float(np.linalg.norm(T_cam2base[:3, 3] - self._last_mask_cam_pos)) < 0.020
                    ):
                        out_mask = self._last_mask_u8
                    elif color_bgr is not None and self._last_extents_m is not None:
                        out_mask = _project_obb_mask(
                            T_obj2cam, self._last_extents_m, self.K, color_bgr.shape[:2]
                        )

                r_obb, top_z_obb = _obb_extent_radius_and_top_z(T_obj2base, self._last_extents_m)
                out = TrackResult(
                    success=True,
                    T_obj2cam=T_obj2cam,
                    T_obj2base=T_obj2base,
                    confidence=float(resp.get("confidence", 0.90)),
                    inlier_ratio=float(resp.get("inlier_ratio", 1.0)),
                    num_points=int(resp.get("num_points", 0)),
                    latency_ms=(time.perf_counter() - t0) * 1e3,
                    source="foundationpose",
                    label=self._last_label or self.mesh_name,
                    object_radius_m=r_obb,
                    object_top_z_m=top_z_obb,
                    mask_u8=out_mask,
                    obb_extents_m=(
                        self._last_extents_m.copy() if self._last_extents_m is not None else None
                    ),
                )
                if det_res is not None:
                    out.all_detections = det_res.all_detections
                    out.container_label = det_res.container_label
                    out.container_conf = det_res.container_conf
                    out.container_bbox = det_res.container_bbox
                    out.container_mask_u8 = det_res.container_mask_u8
                return out

            # Handle server-side not_registered / divergence cleanly
            if route == "track_one":
                self._consec_track_fails += 1
                if resp.get("reason") == "not_registered" or self._consec_track_fails >= 5:
                    self._registered = False
                    self._consec_track_fails = 0
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, http.client.HTTPException):
            if route == "track_one":
                self._consec_track_fails += 1
                if self._consec_track_fails >= 5:
                    self._registered = False
                    self._consec_track_fails = 0

        if det_res is not None and det_res.success and self.fallback_tracker is not None:
            det_res.source = f"foundationpose_fallback:{det_res.source}"
            return det_res

        if self.fallback_tracker is not None:
            res = self.fallback_tracker.track(
                color_bgr, depth_mm, T_cam2base, T_prior_obj2base=T_prior_obj2base, mask=eff_mask
            )
            res.source = f"foundationpose_fallback:{res.source}"
            return res

        out_fail = TrackResult(
            success=False,
            latency_ms=(time.perf_counter() - t0) * 1e3,
            source="foundationpose",
        )
        if det_res is not None:
            out_fail.all_detections = det_res.all_detections
            out_fail.container_label = det_res.container_label
            out_fail.container_conf = det_res.container_conf
            out_fail.container_bbox = det_res.container_bbox
            out_fail.container_mask_u8 = det_res.container_mask_u8
        return out_fail


def create_tracker(
    tracker_type: str,
    tracker_cfg: Dict[str, Any],
    K: np.ndarray,
    D: np.ndarray,
    table_z_m: float = 0.0,
    workspace_min_m: Optional[np.ndarray] = None,
    workspace_max_m: Optional[np.ndarray] = None,
    depth_min_m: float = 0.16,
    depth_max_m: float = 1.50,
    target_classes: Optional[List[str]] = None,
    container_classes: Optional[List[str]] = None,
) -> PoseTracker6D:
    """Factory creating a configured PoseTracker6D instance."""
    kind = tracker_type.lower().strip()
    if kind == "aruco":
        ac = tracker_cfg.get("aruco", {})
        return ArUcoDepthTracker(
            K=K,
            D=D,
            marker_length_m=float(ac.get("marker_length_m", 0.10)),
            marker_id=int(ac.get("marker_id", 0)),
            dict_name=str(ac.get("dict_name", "DICT_4X4_50")),
            depth_refine_weight=float(ac.get("depth_refine_weight", 0.90)),
            min_depth_pixels=int(ac.get("min_depth_pixels", 25)),
        )
    if kind == "icp":
        ic = tracker_cfg.get("icp", {})
        return Open3DPointCloudICPTracker(
            K=K,
            voxel_size_m=float(ic.get("voxel_size_m", 0.005)),
            max_correspondence_dist_m=float(ic.get("max_correspondence_dist_m", 0.03)),
            max_iterations=int(ic.get("max_iterations", 35)),
            min_fitness=float(ic.get("min_fitness", 0.35)),
            table_z_m=table_z_m,
            table_z_margin_m=float(ic.get("table_z_margin_m", 0.015)),
            cad_mesh_path=ic.get("cad_mesh_path"),
            workspace_min_m=workspace_min_m,
            workspace_max_m=workspace_max_m,
            depth_min_m=depth_min_m,
            depth_max_m=depth_max_m,
        )
    if kind in ("yoloe_icp", "yoloe"):
        yc = tracker_cfg.get("yoloe_icp", {})
        ic = tracker_cfg.get("icp", {})
        classes = (
            list(target_classes)
            if target_classes
            else list(yc.get("target_classes", ["box", "block", "cup", "bottle"]))
        )
        icp_backend = Open3DPointCloudICPTracker(
            K=K,
            voxel_size_m=float(yc.get("voxel_size_m", ic.get("voxel_size_m", 0.005))),
            max_correspondence_dist_m=float(
                yc.get("max_correspondence_dist_m", ic.get("max_correspondence_dist_m", 0.035))
            ),
            max_iterations=int(ic.get("max_iterations", 35)),
            min_fitness=float(yc.get("min_fitness", 0.25)),
            table_z_m=table_z_m,
            table_z_margin_m=float(ic.get("table_z_margin_m", 0.015)),
            cad_mesh_path=ic.get("cad_mesh_path"),
            workspace_min_m=workspace_min_m,
            workspace_max_m=workspace_max_m,
            depth_min_m=depth_min_m,
            depth_max_m=depth_max_m,
            allow_centroid_pca_fallback=True,
        )
        return YoloEICPTracker(
            K=K,
            target_classes=classes,
            icp_tracker=icp_backend,
            model_path=str(
                yc.get(
                    "model_path",
                    "/home/tony/wey/rebot_developer/rebot_grasp/models/yoloe-26l-seg.pt",
                )
            ),
            text_encoder_dir=str(
                yc.get("text_encoder_dir", "/home/tony/wey/rebot_developer/wrc/models")
            ),
            device=str(yc.get("device", "cuda:0")),
            conf=float(yc.get("conf_threshold", 0.20)),
            iou=float(yc.get("iou_threshold", 0.45)),
            container_classes=container_classes,
        )
    if kind == "foundationpose":
        fc = tracker_cfg.get("foundationpose", {})
        use_yoloe_mask = bool(fc.get("use_yoloe_mask", True)) and bool(
            target_classes or container_classes
        )
        mask_det: Optional[YoloEICPTracker] = None
        if use_yoloe_mask:
            mask_det = create_tracker(
                "yoloe_icp",
                tracker_cfg,
                K,
                D,
                table_z_m=table_z_m,
                workspace_min_m=workspace_min_m,
                workspace_max_m=workspace_max_m,
                depth_min_m=depth_min_m,
                depth_max_m=depth_max_m,
                target_classes=target_classes,
                container_classes=container_classes,
            )  # type: ignore[assignment]

        fallback: Optional[PoseTracker6D] = None
        if bool(fc.get("fallback_to_icp", True)):
            fallback = (
                mask_det
                if mask_det is not None
                else create_tracker(
                    "icp",
                    tracker_cfg,
                    K,
                    D,
                    table_z_m=table_z_m,
                    workspace_min_m=workspace_min_m,
                    workspace_max_m=workspace_max_m,
                    depth_min_m=depth_min_m,
                    depth_max_m=depth_max_m,
                )
            )
        return FoundationPoseClientTracker(
            K=K,
            endpoint_url=str(fc.get("endpoint_url", "http://127.0.0.1:5055")),
            mesh_name=str(fc.get("mesh_name", "target_box")),
            timeout_s=float(fc.get("track_timeout_s", fc.get("timeout_s", 0.25))),
            register_timeout_s=float(fc.get("register_timeout_s", 6.0)),
            table_z_m=table_z_m,
            workspace_min_m=workspace_min_m,
            workspace_max_m=workspace_max_m,
            fallback_tracker=fallback,
            mask_detector=mask_det,
        )
    raise ValueError(
        f"Unknown tracker type {tracker_type!r}; expected aruco|icp|yoloe_icp|foundationpose"
    )

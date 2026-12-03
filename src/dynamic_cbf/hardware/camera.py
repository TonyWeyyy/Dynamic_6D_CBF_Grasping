"""Camera drivers and non-blocking frame grabber (Orbbec Gemini 2 & mock)."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from ..config import ProjectConfig
from ..perception.se3_ekf import se3_from_rp, se3_inv, so3_exp
from ..perception.trackers import CameraCalibration


class MockGemini2Camera:
    """Synthetic Eye-in-Hand Orbbec Gemini 2 rendering a moving ArUco marker + depth map."""

    def __init__(
        self,
        calib: CameraCalibration,
        marker_length_m: float = 0.05,
        marker_id: int = 0,
        dict_name: str = "DICT_4X4_50",
        inject_hand: bool = True,
    ) -> None:
        self.calib = calib
        self.marker_length_m = float(marker_length_m)
        self.marker_id = int(marker_id)
        self.inject_hand = bool(inject_hand)
        self._opened = False
        self._t0 = 0.0

        dict_code = getattr(cv2.aruco, dict_name, cv2.aruco.DICT_4X4_50)
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_code)
        if hasattr(cv2.aruco, "generateImageMarker"):
            self._marker_img = cv2.aruco.generateImageMarker(aruco_dict, self.marker_id, 200)
        else:
            self._marker_img = cv2.aruco.drawMarker(aruco_dict, self.marker_id, 200)
        self._marker_bordered = cv2.copyMakeBorder(
            self._marker_img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255
        )
        self._border_ratio = 24.0 / 200.0

    def open(self) -> None:
        self._opened = True
        self._t0 = time.monotonic()

    def close(self) -> None:
        self._opened = False

    def target_pose_at(self, t_s: float) -> np.ndarray:
        p = np.array([0.365, -0.08 + 0.022 * t_s, 0.088], dtype=np.float64)
        R = so3_exp(np.array([0.0, 0.0, -0.12 + 0.05 * t_s]))
        return se3_from_rp(R, p)

    def render_frame(
        self, T_cam2base: np.ndarray, t_s: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render aligned synthetic (color_bgr, depth_mm, T_obj2base_true)."""
        w, h = self.calib.resolution
        K = self.calib.K
        color = np.full((h, w, 3), 210, dtype=np.uint8)
        depth_mm = np.zeros((h, w), dtype=np.uint16)

        T_obj2base = self.target_pose_at(t_s)
        T_obj2cam = se3_inv(T_cam2base) @ T_obj2base

        half_outer = 0.5 * self.marker_length_m * (1.0 + 2.0 * self._border_ratio)
        pts_obj = np.array(
            [
                [-half_outer, half_outer, 0.0],
                [half_outer, half_outer, 0.0],
                [half_outer, -half_outer, 0.0],
                [-half_outer, -half_outer, 0.0],
            ],
            dtype=np.float64,
        )
        pts_cam = (T_obj2cam[:3, :3] @ pts_obj.T).T + T_obj2cam[:3, 3]
        if np.all(pts_cam[:, 2] > 0.08):
            uv = (K @ pts_cam.T).T
            uv = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
            s_px = float(self._marker_bordered.shape[0])
            src = np.array(
                [[0, 0], [s_px - 1, 0], [s_px - 1, s_px - 1], [0, s_px - 1]], dtype=np.float32
            )
            H_mat = cv2.getPerspectiveTransform(src, uv)
            warped = cv2.warpPerspective(
                self._marker_bordered, H_mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=210
            )
            mask_poly = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask_poly, np.rint(uv).astype(np.int32), 255)
            color[mask_poly > 0] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[mask_poly > 0]
            z_mm_val = int(np.clip(round(float(T_obj2cam[2, 3]) * 1000.0), 120, 1500))
            depth_mm[mask_poly > 0] = z_mm_val

        if self.inject_hand and 0.8 <= t_s <= 2.6:
            s = (t_s - 0.8) / 1.8
            hand_base = np.array([0.32, 0.14 - 0.24 * s, 0.165], dtype=np.float64)
            hand_cam = (se3_inv(T_cam2base)[:3, :3] @ hand_base) + se3_inv(T_cam2base)[:3, 3]
            if hand_cam[2] > 0.12:
                u_h = int(round(K[0, 0] * hand_cam[0] / hand_cam[2] + K[0, 2]))
                v_h = int(round(K[1, 1] * hand_cam[1] / hand_cam[2] + K[1, 2]))
                rad_px = int(max(12, round(K[0, 0] * 0.042 / hand_cam[2])))
                cv2.circle(
                    depth_mm,
                    (u_h, v_h),
                    rad_px,
                    int(np.clip(round(hand_cam[2] * 1000.0), 120, 1500)),
                    thickness=-1,
                )

        return color, depth_mm, T_obj2base


class CameraGrabber:
    """Background frame grabber decoupling camera wait_for_frames from 100 Hz control."""

    def __init__(self, camera: Any) -> None:
        self._camera = camera
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._seq = 0
        self._color: Optional[np.ndarray] = None
        self._depth: Optional[np.ndarray] = None
        self._thread = threading.Thread(
            target=self._worker, name="gemini2-grabber", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                color, depth = self._camera.get_frame()
            except Exception:
                time.sleep(0.01)
                continue
            if color is not None and depth is not None:
                with self._lock:
                    self._seq += 1
                    self._color = color
                    self._depth = depth

    def get_latest(
        self, last_seq: int
    ) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]:
        with self._lock:
            if self._seq > last_seq:
                return self._seq, self._color, self._depth
            return last_seq, None, None

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)


def open_camera(cfg: ProjectConfig, calib: CameraCalibration, mode: str = "real") -> Any:
    """Factory opening either the real Orbbec Gemini 2 or MockGemini2Camera."""
    if mode.lower().strip() == "real":
        drv_root = str(Path(cfg.camera.driver_root))
        if drv_root not in sys.path:
            sys.path.insert(0, drv_root)
        from drivers.camera.orbbec_gemini2 import OrbbecGemini2

        calib_dir = str(Path(cfg.camera.intrinsics_path).parent)
        cam = OrbbecGemini2(
            width=cfg.camera.width,
            height=cfg.camera.height,
            fps=cfg.camera.fps,
            calib_dir=calib_dir,
            serial=cfg.camera.serial,
        )
        cam.open()
        return cam

    ac = cfg.tracker.get("aruco", {})
    cam = MockGemini2Camera(
        calib,
        marker_length_m=float(ac.get("marker_length_m", 0.05)),
        marker_id=int(ac.get("marker_id", 0)),
        dict_name=str(ac.get("dict_name", "DICT_4X4_50")),
        inject_hand=True,
    )
    cam.open()
    return cam


_CameraGrabber = CameraGrabber

__all__ = ["MockGemini2Camera", "CameraGrabber", "_CameraGrabber", "open_camera"]

"""Plug-and-play 6D Perception & SE(3) EKF Prediction Module.

Unifies synchronous (ArUco / Open3D ICP / YOLOE-ICP) and asynchronous GPU/HTTP
(FoundationPose) 6D trackers with the 12-DoF SE(3) Error-State Kalman Filter,
hand-occlusion spike suppression, and dynamic object extent estimation.

Standalone usage:
    perception = PerceptionModule.from_config(cfg, calib, tracker_type="foundationpose",
                                              target_classes=["toy"], container_classes=["box"])
    perception.start()
    perception.predict_ekf(t_now)
    t_res = perception.update_frame(color_bgr, depth_mm, T_cam2base, ee_z_m, t_now, corridor_clear=True)
    ekf_state = perception.ekf.get_state()
    perception.stop()
"""

from __future__ import annotations

import threading
from typing import List, Optional, Tuple

import numpy as np

from ..config import ProjectConfig
from .se3_ekf import SE3EKF
from .trackers import CameraCalibration, PoseTracker6D, TrackResult, create_tracker


class AsyncTrackerWorker:
    """Non-blocking background worker for heavy network/GPU trackers (e.g. FoundationPose).

    Keeps the 100 Hz CBF-QP safety control loop, 30 Hz depth obstacle field, and Qt5
    preview 100% stall-free even during ~1.1 s global /register or ~60 ms /track_one.
    """

    def __init__(self, tracker: PoseTracker6D) -> None:
        self._tracker = tracker
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._busy = False
        self._reset_pending = False
        self._generation = 0
        self._job: Optional[
            Tuple[int, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], float, float, bool]
        ] = None
        self._result: Optional[Tuple[TrackResult, float]] = None
        self._result_meta: Tuple[float, bool] = (0.0, False)
        self._thread = threading.Thread(
            target=self._worker, name="fp-async-tracker", daemon=True
        )

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def submit(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        T_cam2base: np.ndarray,
        T_prior_obj2base: Optional[np.ndarray],
        timestamp_s: float,
        *,
        arm_dq_max: float = 0.0,
        detour_active: bool = False,
    ) -> bool:
        with self._lock:
            if self._busy or self._job is not None:
                return False
            self._job = (
                self._generation,
                color_bgr.copy(),
                depth_mm.copy(),
                T_cam2base.copy(),
                (T_prior_obj2base.copy() if T_prior_obj2base is not None else None),
                float(timestamp_s),
                float(arm_dq_max),
                bool(detour_active),
            )
            self._event.set()
            return True

    def poll(self) -> Optional[Tuple[TrackResult, float]]:
        with self._lock:
            res = self._result
            self._result = None
            return res

    def poll_with_meta(self) -> Optional[Tuple[TrackResult, float, float, bool]]:
        with self._lock:
            res = self._result
            meta = self._result_meta
            self._result = None
            if res is None:
                return None
            return (res[0], res[1], meta[0], meta[1])

    def request_reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._job = None
            self._result = None
            self._result_meta = (0.0, False)
            self._reset_pending = True
            self._event.set()

    def _worker(self) -> None:
        while not self._stop.is_set():
            self._event.wait(timeout=0.05)
            self._event.clear()
            while not self._stop.is_set():
                with self._lock:
                    do_reset = self._reset_pending
                    self._reset_pending = False
                    job = None if do_reset else self._job
                    if job is not None:
                        self._job = None
                        self._busy = True
                if do_reset:
                    try:
                        self._tracker.reset()
                    except Exception:
                        pass
                    continue
                if job is None:
                    break
                gen, c_bgr, d_mm, T_c2b, T_prior, ts, sub_dq, sub_det = job
                try:
                    t_res = self._tracker.track(
                        c_bgr, d_mm, T_c2b, T_prior_obj2base=T_prior
                    )
                except Exception:
                    t_res = TrackResult(success=False, source="foundationpose")
                with self._lock:
                    self._busy = False
                    if gen == self._generation and not self._reset_pending:
                        self._result = (t_res, ts)
                        self._result_meta = (float(sub_dq), bool(sub_det))

    def stop(self, timeout_s: float = 1.5) -> None:
        self._stop.set()
        self._event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        close_fn = getattr(self._tracker, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


_AsyncTrackerWorker = AsyncTrackerWorker


class PerceptionModule:
    """Self-contained 6D pose tracking + SE(3) EKF prediction plugin."""

    def __init__(
        self,
        tracker: PoseTracker6D,
        ekf: SE3EKF,
        tracker_type: str = "aruco",
        *,
        use_async_worker: bool = False,
        table_z_m: float = 0.0,
    ) -> None:
        self.tracker = tracker
        self.ekf = ekf
        self.tracker_type = tracker_type.lower().strip()
        self.use_async_worker = bool(use_async_worker)
        self.table_z_m = float(table_z_m)
        self._async_worker: Optional[AsyncTrackerWorker] = None

        self.tracker_hits: int = 0
        self.dyn_target_radius_m: Optional[float] = None
        self.dyn_target_top_z_m: Optional[float] = None
        self.last_det_label: str = ""
        self.last_det_conf: float = 0.0
        self.last_obb_extents_m: Optional[np.ndarray] = None
        self.last_result: Optional[TrackResult] = None

    @classmethod
    def from_config(
        cls,
        cfg: ProjectConfig,
        calib: CameraCalibration,
        tracker_type: str = "aruco",
        *,
        target_classes: Optional[List[str]] = None,
        container_classes: Optional[List[str]] = None,
        use_async_worker: Optional[bool] = None,
    ) -> "PerceptionModule":
        kind = tracker_type.lower().strip()
        ws_pad_min = cfg.intercept.target_workspace_min_m - np.array([0.02, 0.04, 0.01])
        ws_pad_max = cfg.intercept.target_workspace_max_m + np.array([0.04, 0.04, 0.02])
        tracker = create_tracker(
            kind,
            cfg.tracker,
            calib.K,
            calib.D,
            table_z_m=cfg.obstacle_field.table_z_m,
            workspace_min_m=ws_pad_min,
            workspace_max_m=ws_pad_max,
            depth_min_m=cfg.camera.depth_min_m,
            depth_max_m=cfg.camera.depth_max_m,
            target_classes=target_classes,
            container_classes=container_classes,
        )
        ekf = SE3EKF(cfg.ekf)
        async_flag = (kind == "foundationpose") if use_async_worker is None else bool(use_async_worker)
        return cls(
            tracker=tracker,
            ekf=ekf,
            tracker_type=kind,
            use_async_worker=async_flag,
            table_z_m=float(cfg.obstacle_field.table_z_m),
        )

    def start(self) -> None:
        if self.use_async_worker and self._async_worker is None:
            self._async_worker = AsyncTrackerWorker(self.tracker)
            self._async_worker.start()

    def stop(self, timeout_s: float = 1.5) -> None:
        if self._async_worker is not None:
            self._async_worker.stop(timeout_s=timeout_s)
            self._async_worker = None

    def predict_ekf(
        self,
        timestamp_s: float,
        *,
        stale_decay_after_s: float = 0.25,
        stale_vel_decay_rate: float = 3.0,
    ) -> None:
        if self.ekf.initialized:
            z_floor = (
                self.table_z_m - 0.005
                if self.tracker_type in ("foundationpose", "yoloe_icp", "yoloe", "icp")
                else None
            )
            self.ekf.predict_to(
                timestamp_s,
                stale_decay_after_s=stale_decay_after_s,
                stale_vel_decay_rate=stale_vel_decay_rate,
                min_z_m=z_floor,
            )

    def update_frame(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        T_cam2base: np.ndarray,
        ee_z_m: float,
        timestamp_s: float,
        *,
        corridor_clear: bool = True,
        skip_tracking: bool = False,
        arm_dq_max: float = 0.0,
        detour_active: bool = False,
    ) -> TrackResult:
        """Process one RGB-D frame through the 6D tracker and update SE(3) EKF safely."""
        if skip_tracking:
            t_res = TrackResult(success=False, source=self.tracker_type)
            self.last_result = t_res
            return t_res

        T_prior = self.ekf.get_state().T if self.ekf.initialized else None
        dq_eff = float(abs(arm_dq_max))
        detour_eff = bool(detour_active)
        if self._async_worker is not None:
            self._async_worker.submit(
                color_bgr,
                depth_mm,
                T_cam2base,
                T_prior,
                timestamp_s,
                arm_dq_max=dq_eff,
                detour_active=detour_eff,
            )
            polled_tr = self._async_worker.poll_with_meta()
            if polled_tr is not None:
                t_res, _, sub_dq, sub_det = polled_tr
                dq_eff = max(dq_eff, float(abs(sub_dq)))
                detour_eff = detour_eff or bool(sub_det)
                self.last_result = t_res
            else:
                t_res = TrackResult(success=False, source=self.tracker_type)
        else:
            t_res = self.tracker.track(
                color_bgr, depth_mm, T_cam2base, T_prior_obj2base=T_prior
            )
            self.last_result = t_res

        if t_res.success and t_res.T_obj2base is not None:
            if t_res.obb_extents_m is not None:
                self.last_obb_extents_m = t_res.obb_extents_m.copy()
            ekf_p_now = self.ekf.get_state().p if self.ekf.initialized else None
            ekf_cnt_now = self.ekf.get_state().update_count if self.ekf.initialized else 0
            cand_p = np.asarray(t_res.T_obj2base[:3, 3], dtype=np.float64).reshape(3)
            z_spike_blocked = (
                ekf_p_now is not None
                and not corridor_clear
                and self.tracker_type in ("yoloe_icp", "yoloe", "icp", "foundationpose")
                and (
                    float(cand_p[2]) > float(ekf_p_now[2]) + 0.025
                    or (
                        self.tracker_type == "foundationpose"
                        and float(np.linalg.norm(cand_p[:2] - ekf_p_now[:2])) > 0.06
                    )
                )
            )
            # Physical tabletop & oblique/close-range FoundationPose anti-drift guard:
            # 1. At ANY altitude once locked, reject impossible underground tunneling (< table_z - 10mm)
            #    or sudden >2.5cm downward drop during approach.
            # 2. During active obstacle detour (`detour_eff`) or close-range descent (`ee_z < 0.155m`),
            #    reject partial-occlusion / camera-joint phase-lag teleports (>4.2cm XY or >2.5cm Z).
            dp_xy_cand = (
                float(np.linalg.norm(cand_p[:2] - ekf_p_now[:2]))
                if ekf_p_now is not None
                else 0.0
            )
            fp_underground_blocked = (
                self.tracker_type in ("foundationpose", "yoloe_icp", "yoloe", "icp")
                and ekf_p_now is not None
                and ekf_cnt_now >= 4
                and (
                    float(cand_p[2]) < (self.table_z_m - 0.010)
                    or (
                        ekf_cnt_now >= 6
                        and float(ee_z_m) < 0.22
                        and float(cand_p[2]) < float(ekf_p_now[2]) - 0.025
                    )
                )
            )
            fp_close_drift_blocked = (
                self.tracker_type == "foundationpose"
                and ekf_p_now is not None
                and ekf_cnt_now >= 6
                and (detour_eff or float(ee_z_m) < 0.155)
                and (
                    dp_xy_cand > 0.042
                    or abs(float(cand_p[2]) - float(ekf_p_now[2])) > 0.025
                )
            )
            if not (z_spike_blocked or fp_underground_blocked or fp_close_drift_blocked):
                # Ego-motion phase-lag covariance inflation: during fast arm slews (dq > 0.18 rad/s)
                # or detours, ~40-60 ms RGB-D/joint phase lag biases base-frame pose by ~2-4 cm;
                # scaling R_meas keeps EKF freshness alive while preventing fake velocity injection!
                pos_std_eff: Optional[float] = None
                rot_std_eff: Optional[float] = None
                if (
                    self.tracker_type in ("foundationpose", "yoloe_icp", "yoloe", "icp")
                    and ekf_cnt_now >= 4
                    and (dq_eff > 0.18 or detour_eff)
                ):
                    p_scale = 1.0 + 3.5 * max(0.0, dq_eff - 0.18) + (1.5 if detour_eff else 0.0)
                    r_scale = 1.0 + 2.0 * max(0.0, dq_eff - 0.18) + (1.0 if detour_eff else 0.0)
                    pos_std_eff = float(self.ekf.cfg.sigma_meas_pos) * p_scale
                    rot_std_eff = float(self.ekf.cfg.sigma_meas_rot) * r_scale
                self.tracker_hits += 1
                self.ekf.update(
                    t_res.T_obj2base,
                    timestamp=timestamp_s,
                    pos_std=pos_std_eff,
                    rot_std=rot_std_eff,
                )
                if t_res.label:
                    self.last_det_label = t_res.label
                    self.last_det_conf = float(t_res.confidence)
                if corridor_clear or self.dyn_target_radius_m is None:
                    if t_res.object_radius_m is not None:
                        pad_r = 0.024 if self.tracker_type == "foundationpose" else 0.015
                        r_est = float(np.clip(t_res.object_radius_m + pad_r, 0.045, 0.095))
                        self.dyn_target_radius_m = (
                            r_est
                            if self.dyn_target_radius_m is None
                            else (0.75 * self.dyn_target_radius_m + 0.25 * r_est)
                        )
                    if t_res.object_top_z_m is not None:
                        z_est = float(t_res.object_top_z_m)
                        if self.dyn_target_top_z_m is None:
                            self.dyn_target_top_z_m = z_est
                        elif float(ee_z_m) < 0.18:
                            self.dyn_target_top_z_m = max(self.dyn_target_top_z_m, z_est)
                        else:
                            self.dyn_target_top_z_m = 0.75 * self.dyn_target_top_z_m + 0.25 * z_est
        return t_res

    def get_best_mask(self, current_res: Optional[TrackResult] = None) -> Optional[np.ndarray]:
        """Return latest crisp target segmentation mask (handles async odd frames cleanly)."""
        if current_res is not None and current_res.success and current_res.mask_u8 is not None:
            return current_res.mask_u8
        if self.last_result is not None and self.last_result.success and self.last_result.mask_u8 is not None:
            return self.last_result.mask_u8
        return None

    def reset(self) -> None:
        self.ekf.reset()
        if self._async_worker is not None:
            self._async_worker.request_reset()
        elif self.tracker_type in ("icp", "yoloe_icp", "yoloe", "foundationpose"):
            self.tracker.reset()
        self.dyn_target_radius_m = None
        self.dyn_target_top_z_m = None
        self.last_det_label = ""
        self.last_det_conf = 0.0


__all__ = ["AsyncTrackerWorker", "_AsyncTrackerWorker", "PerceptionModule"]

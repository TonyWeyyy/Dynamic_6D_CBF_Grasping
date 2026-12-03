#!/usr/bin/env python3
"""Standalone FoundationPose 6D Tracking HTTP Microservice for Project 04.

Designed to run inside the isolated `foundationpose` conda environment
(`/home/tony/miniforge3/envs/foundationpose/bin/python`) so `nvdiffrast`,
`pytorch3d`, and `mycpp` never conflict with `rebotarm`'s 500 Hz CAN / Pinocchio
real-robot runtime.

Protocol (HTTP/1.1 Keep-Alive JSON on 127.0.0.1:5055):
  - GET  /health    -> service readiness, loaded meshes, GPU info, average latency
  - POST /register  -> global 6D pose registration from RGB + depth(mm) + ob_mask + K
  - POST /track_one -> real-time ~30 Hz 6D SE(3) refinement tracking from RGB + depth(mm) + K
  - POST /reset     -> clear last pose so next frame re-registers cleanly

All returned poses `T_obj2cam` are expressed in the object's OBB-centered metric
frame (`center_pose = pose @ inv(to_origin)`), together with metric OBB `extents`
`[dx, dy, dz]` so downstream SE(3) EKF, CBF-QP obstacle masking, AnyGrasp SE(3)
attachment, and 3D OBB HUD visualization work uniformly for any CAD/scanned mesh!

Usage:
    /home/tony/miniforge3/envs/foundationpose/bin/python scripts/foundationpose_server.py \
        --mesh assets/meshes/target_box.obj --port 5055
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FP_ROOT = PROJECT_ROOT / "third_party" / "FoundationPose"
DEFAULT_MESH_DIR = PROJECT_ROOT / "assets" / "meshes"


def _decode_b64_image(b64_str: Optional[str], flags: int) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, flags)


class FoundationPoseEngine:
    """Thread-safe wrapper around NVlabs FoundationPose with multi-mesh caching."""

    def __init__(
        self,
        fp_root: Path,
        mesh_paths: Dict[str, Path],
        *,
        mesh_scale: float = 1.0,
        est_refine_iter: int = 5,
        track_refine_iter: int = 2,
        mock_mode: bool = False,
    ) -> None:
        self.fp_root = Path(fp_root).resolve()
        self.mesh_paths = dict(mesh_paths)
        self.mesh_scale = float(mesh_scale)
        self.est_refine_iter = int(est_refine_iter)
        self.track_refine_iter = int(track_refine_iter)
        self.mock_mode = bool(mock_mode)

        self._lock = threading.Lock()
        self._active_mesh_name: Optional[str] = None
        self._estimator: Any = None
        self._scorer: Any = None
        self._refiner: Any = None
        self._glctx: Any = None
        self._mesh_cache: Dict[str, Tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._track_ms_hist: Deque[float] = deque(maxlen=60)
        self._device_name = "mock-cpu"

        if not self.mock_mode:
            self._init_foundationpose()
        else:
            for name in self.mesh_paths:
                self._mesh_cache[name] = (
                    None,
                    np.eye(4, dtype=np.float64),
                    np.eye(4, dtype=np.float64),
                    np.array([0.06, 0.06, 0.08], dtype=np.float64),
                )
            if self.mesh_paths:
                self._active_mesh_name = next(iter(self.mesh_paths))

    def _init_foundationpose(self) -> None:
        if not self.fp_root.is_dir():
            raise FileNotFoundError(f"FoundationPose repo not found: {self.fp_root}")
        mycpp_build = self.fp_root / "mycpp" / "build"
        for p in (str(self.fp_root), str(mycpp_build)):
            if p not in sys.path:
                sys.path.insert(0, p)

        # FoundationPose's ScorePredictor/PoseRefinePredictor resolve weights relative to repo root
        old_cwd = os.getcwd()
        os.chdir(str(self.fp_root))
        try:
            import torch
            import trimesh
            import nvdiffrast.torch as dr
            from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

            self._trimesh = trimesh
            self._FP_cls = FoundationPose
            self._device_name = (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            )
            self._scorer = ScorePredictor()
            self._refiner = PoseRefinePredictor()
            self._glctx = dr.RasterizeCudaContext()

            for name, mpath in self.mesh_paths.items():
                self._load_mesh_entry(name, mpath)

            if self.mesh_paths:
                first_name = next(iter(self.mesh_paths))
                self._activate_mesh_locked(first_name)
            # Suppress FoundationPose's noisy per-frame root INFO spam for maximum 30 Hz throughput
            logging.getLogger().setLevel(logging.WARNING)
        finally:
            os.chdir(old_cwd)

    def _load_mesh_entry(self, name: str, mpath: Path) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
        mesh = self._trimesh.load(str(mpath), force="mesh")
        if self.mesh_scale != 1.0:
            mesh.apply_scale(self.mesh_scale)
        # Ensure vertex normals exist & mesh has colors/texture for nvdiffrast
        if not hasattr(mesh, "vertex_normals") or len(mesh.vertex_normals) == 0:
            _ = mesh.vertex_normals
        to_origin, extents = self._trimesh.bounds.oriented_bounds(mesh)
        to_origin = np.asarray(to_origin, dtype=np.float64).reshape(4, 4)
        inv_to_origin = np.linalg.inv(to_origin)
        extents = np.asarray(extents, dtype=np.float64).reshape(3)
        entry = (mesh, to_origin, inv_to_origin, extents)
        self._mesh_cache[name] = entry
        logging.info(
            "[FPServer] Loaded mesh '%s' (%s): verts=%d faces=%d extents=%s cm",
            name,
            mpath.name,
            len(mesh.vertices),
            len(mesh.faces),
            np.round(extents * 100.0, 2).tolist(),
        )
        return entry

    def _resolve_mesh_locked(self, mesh_name: str) -> str:
        if mesh_name in self._mesh_cache:
            return mesh_name
        # Try lazy-loading from mesh_paths or default mesh dir
        if mesh_name in self.mesh_paths and not self.mock_mode:
            self._load_mesh_entry(mesh_name, self.mesh_paths[mesh_name])
            return mesh_name
        candidate_exts = (".obj", ".ply", ".stl", ".glb")
        for ext in candidate_exts:
            cand = DEFAULT_MESH_DIR / f"{mesh_name}{ext}"
            if cand.is_file():
                self.mesh_paths[mesh_name] = cand
                if not self.mock_mode:
                    self._load_mesh_entry(mesh_name, cand)
                else:
                    self._mesh_cache[mesh_name] = (
                        None,
                        np.eye(4),
                        np.eye(4),
                        np.array([0.06, 0.06, 0.08]),
                    )
                return mesh_name
        if self._active_mesh_name is not None:
            return self._active_mesh_name
        raise KeyError(f"Unknown mesh_name {mesh_name!r}; loaded={list(self._mesh_cache.keys())}")

    def _activate_mesh_locked(self, mesh_name: str) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
        resolved = self._resolve_mesh_locked(mesh_name)
        entry = self._mesh_cache[resolved]
        if self.mock_mode:
            self._active_mesh_name = resolved
            return entry
        mesh = entry[0]
        if self._estimator is None:
            self._estimator = self._FP_cls(
                model_pts=mesh.vertices,
                model_normals=mesh.vertex_normals,
                mesh=mesh,
                scorer=self._scorer,
                refiner=self._refiner,
                glctx=self._glctx,
                debug=0,
                debug_dir="/tmp/foundationpose_server_debug",
            )
            self._active_mesh_name = resolved
        elif self._active_mesh_name != resolved:
            self._estimator.reset_object(
                model_pts=mesh.vertices,
                model_normals=mesh.vertex_normals,
                mesh=mesh,
            )
            self._estimator.pose_last = None
            self._active_mesh_name = resolved
        return entry

    def health(self) -> Dict[str, Any]:
        with self._lock:
            avg_ms = float(np.mean(self._track_ms_hist)) if self._track_ms_hist else 0.0
            registered = bool(
                self._estimator is not None and getattr(self._estimator, "pose_last", None) is not None
            )
            return {
                "ok": True,
                "mock": self.mock_mode,
                "device": self._device_name,
                "meshes": sorted(self._mesh_cache.keys()),
                "active_mesh": self._active_mesh_name,
                "registered": registered,
                "avg_track_ms": round(avg_ms, 2),
            }

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            if self._estimator is not None:
                self._estimator.pose_last = None
            return {"ok": True}

    def _prepare_inputs(
        self, payload: Dict[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        # Match NVlabs run_demo.py (reader.K is float64; Utils.compute_crop_window_tf_batch
        # builds float64 offsets from numpy mesh_diameter under NumPy 2 + PyTorch 2.4).
        K = np.asarray(payload["K"], dtype=np.float64).reshape(3, 3)
        bgr = _decode_b64_image(payload.get("rgb_jpeg_b64"), cv2.IMREAD_COLOR)
        depth_u16 = _decode_b64_image(payload.get("depth_png_b64"), cv2.IMREAD_UNCHANGED)
        if bgr is None or depth_u16 is None:
            raise ValueError("Missing rgb_jpeg_b64 or depth_png_b64")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth_m = depth_u16.astype(np.float32) * 1e-3
        depth_m[(depth_m < 0.05) | (depth_m > 3.0) | (~np.isfinite(depth_m))] = 0.0
        mask_u8 = _decode_b64_image(payload.get("mask_png_b64"), cv2.IMREAD_GRAYSCALE)
        mask_bool = (mask_u8 > 0) if mask_u8 is not None else None
        return K, rgb, depth_m, mask_bool

    def register(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        mesh_name = str(payload.get("mesh_name", self._active_mesh_name or "target_box"))
        K, rgb, depth_m, mask_bool = self._prepare_inputs(payload)
        if mask_bool is None or int(np.count_nonzero(mask_bool)) < 25:
            return {"ok": False, "reason": "missing_or_tiny_mask"}

        with self._lock:
            _, to_origin, inv_to_origin, extents = self._activate_mesh_locked(mesh_name)
            if self.mock_mode:
                vs, us = np.nonzero(mask_bool & (depth_m > 0.05))
                if vs.size < 10:
                    return {"ok": False, "reason": "no_depth_in_mask"}
                z_med = float(np.median(depth_m[vs, us]))
                u_c, v_c = float(np.mean(us)), float(np.mean(vs))
                T_center = np.eye(4, dtype=np.float64)
                T_center[:3, 3] = [
                    (u_c - K[0, 2]) * z_med / K[0, 0],
                    (v_c - K[1, 2]) * z_med / K[1, 1],
                    z_med,
                ]
                dt_ms = (time.perf_counter() - t0) * 1e3
                return {
                    "ok": True,
                    "T_obj2cam": T_center.tolist(),
                    "confidence": 0.95,
                    "extents": extents.tolist(),
                    "latency_ms": round(dt_ms, 2),
                }

            old_cwd = os.getcwd()
            os.chdir(str(self.fp_root))
            try:
                pose_raw = self._estimator.register(
                    K=K,
                    rgb=rgb,
                    depth=depth_m,
                    ob_mask=mask_bool,
                    iteration=int(payload.get("iteration", self.est_refine_iter)),
                )
            finally:
                os.chdir(old_cwd)

            pose_raw = np.asarray(pose_raw, dtype=np.float64).reshape(4, 4)
            if not np.isfinite(pose_raw).all() or pose_raw[2, 3] <= 0.05 or pose_raw[2, 3] > 2.5:
                self._estimator.pose_last = None
                return {"ok": False, "reason": "invalid_registered_pose"}

            T_center = pose_raw @ inv_to_origin
            scores = getattr(self._estimator, "scores", None)
            conf = 0.92
            if scores is not None and len(scores) > 0:
                s0 = float(scores[0].item()) if hasattr(scores[0], "item") else float(scores[0])
                # Map scorer logit into intuitive (0, 1) confidence via sigmoid
                conf = float(1.0 / (1.0 + np.exp(-np.clip(s0, -10.0, 10.0))))
            dt_ms = (time.perf_counter() - t0) * 1e3
            logging.info(
                "[FPServer] /register '%s' ok in %.1f ms: p_cam=%s conf=%.2f",
                mesh_name,
                dt_ms,
                np.round(T_center[:3, 3], 3).tolist(),
                conf,
            )
            return {
                "ok": True,
                "T_obj2cam": T_center.tolist(),
                "confidence": round(conf, 4),
                "extents": extents.tolist(),
                "latency_ms": round(dt_ms, 2),
            }

    def track_one(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        mesh_name = str(payload.get("mesh_name", self._active_mesh_name or "target_box"))
        K, rgb, depth_m, _ = self._prepare_inputs(payload)

        with self._lock:
            _, to_origin, inv_to_origin, extents = self._activate_mesh_locked(mesh_name)
            if self.mock_mode:
                T_prior = payload.get("T_prior_obj2cam")
                T_out = (
                    np.asarray(T_prior, dtype=np.float64).reshape(4, 4)
                    if T_prior is not None
                    else np.array(
                        [[1, 0, 0, 0.0], [0, 1, 0, 0.0], [0, 0, 1, 0.35], [0, 0, 0, 1.0]],
                        dtype=np.float64,
                    )
                )
                dt_ms = (time.perf_counter() - t0) * 1e3
                self._track_ms_hist.append(dt_ms)
                return {
                    "ok": True,
                    "T_obj2cam": T_out.tolist(),
                    "confidence": 0.95,
                    "extents": extents.tolist(),
                    "latency_ms": round(dt_ms, 2),
                }

            if self._estimator is None or self._estimator.pose_last is None:
                return {"ok": False, "reason": "not_registered"}

            prev_pose_last = self._estimator.pose_last.clone()
            old_cwd = os.getcwd()
            os.chdir(str(self.fp_root))
            try:
                pose_raw = self._estimator.track_one(
                    rgb=rgb,
                    depth=depth_m,
                    K=K,
                    iteration=int(payload.get("iteration", self.track_refine_iter)),
                )
            finally:
                os.chdir(old_cwd)

            pose_raw = np.asarray(pose_raw, dtype=np.float64).reshape(4, 4)
            if not np.isfinite(pose_raw).all() or pose_raw[2, 3] <= 0.05 or pose_raw[2, 3] > 2.5:
                self._estimator.pose_last = prev_pose_last
                return {"ok": False, "reason": "tracking_diverged"}

            T_center = pose_raw @ inv_to_origin
            dt_ms = (time.perf_counter() - t0) * 1e3
            self._track_ms_hist.append(dt_ms)
            return {
                "ok": True,
                "T_obj2cam": T_center.tolist(),
                "confidence": 0.95,
                "extents": extents.tolist(),
                "latency_ms": round(dt_ms, 2),
            }


def make_handler(engine: FoundationPoseEngine):
    class FPRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal clean at 30 Hz (errors still log via logging module)
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, engine.health())
            else:
                self._send_json(404, {"ok": False, "reason": "not_found"})

        def do_POST(self) -> None:
            route = self.path.rstrip("/")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if route == "/register":
                    self._send_json(200, engine.register(payload))
                elif route == "/track_one":
                    self._send_json(200, engine.track_one(payload))
                elif route == "/reset":
                    self._send_json(200, engine.reset())
                else:
                    self._send_json(404, {"ok": False, "reason": f"unknown route {route}"})
            except Exception as exc:
                logging.exception("[FPServer] Error handling %s: %s", route, exc)
                self._send_json(500, {"ok": False, "reason": f"{type(exc).__name__}: {exc}"})

    return FPRequestHandler


def _collect_meshes(mesh_arg: Optional[str], mesh_dir: Optional[str]) -> Dict[str, Path]:
    meshes: Dict[str, Path] = {}
    if mesh_dir:
        d = Path(mesh_dir)
        if d.is_dir():
            for ext in ("*.obj", "*.ply", "*.stl", "*.glb"):
                for p in sorted(d.glob(ext)):
                    meshes[p.stem] = p
    if mesh_arg:
        p = Path(mesh_arg)
        if not p.is_file():
            raise FileNotFoundError(f"--mesh file not found: {p}")
        # Put explicitly named mesh first so it becomes the default active mesh
        meshes = {p.stem: p, **meshes}
    return meshes


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="FoundationPose 6D Tracking HTTP Microservice (runs in foundationpose conda env)."
    )
    parser.add_argument(
        "--mesh",
        type=str,
        default=None,
        help="Primary metric .obj/.ply/.stl mesh file path (loaded first as default active mesh).",
    )
    parser.add_argument(
        "--mesh-dir",
        type=str,
        default=str(DEFAULT_MESH_DIR),
        help="Directory of metric object meshes (auto-loaded by stem name).",
    )
    parser.add_argument(
        "--mesh-scale",
        type=float,
        default=1.0,
        help="Optional scale multiplier applied to mesh vertices (use 0.001 for millimeter CAD files).",
    )
    parser.add_argument(
        "--fp-root",
        type=str,
        default=str(DEFAULT_FP_ROOT),
        help="Path to NVlabs/FoundationPose repository root.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--est-refine-iter", type=int, default=5)
    parser.add_argument("--track-refine-iter", type=int, default=2)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run lightweight mock backend without loading GPU weights (for protocol/CI testing).",
    )
    args = parser.parse_args()

    meshes = _collect_meshes(args.mesh, args.mesh_dir)
    if not meshes and not args.mock:
        parser.error(
            f"No .obj/.ply/.stl meshes found in --mesh or --mesh-dir ({args.mesh_dir}). "
            "Run `python scripts/build_object_mesh.py primitive --name target_box ...` first!"
        )

    engine = FoundationPoseEngine(
        fp_root=Path(args.fp_root),
        mesh_paths=meshes,
        mesh_scale=args.mesh_scale,
        est_refine_iter=args.est_refine_iter,
        track_refine_iter=args.track_refine_iter,
        mock_mode=args.mock,
    )
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(engine))
    h = engine.health()
    print(
        f"[FPServer] Ready at http://{args.host}:{args.port} | device={h['device']} "
        f"| meshes={h['meshes']} | active={h['active_mesh']}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("[FPServer] Shutting down cleanly.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Lightweight zero-PyTorch Vulkan depth-mesh backend using Spirula Studio CLI.

Supports local ONNX models directly on GPU via Vulkan:
  - moge2-vitb-normal.onnx
  - metric3d-vit-large-fp16.onnx

Reuses ``moge_backend.build_moge_result_from_arrays`` to produce the exact same
``MoGeResult`` structure (Blender-space triangle mesh + UVs + depth stats).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from . import moge_backend

SPIRULA_MODEL_ITEMS = [
    (
        "moge3-vitl.pt",
        "MoGe-3 ViT-L (.pt, Refine 3)",
        "Latest MoGe-3 ViT-Large with 3-step depth refinement via Vulkan",
    ),
    (
        "moge2-vitb-normal.onnx",
        "MoGe-2 ViT-B (ONNX)",
        "Fast Vulkan MoGe-2 ViT-B depth + normal model (~208 MB)",
    ),
    (
        "metric3d-vit-large-fp16.onnx",
        "Metric3D ViT-L FP16 (ONNX)",
        "Metric3D ViT-Large FP16 depth model via Vulkan",
    ),
]


def find_default_spirula_exe() -> str:
    """Return a detected local spirula.exe path, or empty string."""
    candidates = [
        r"d:\@lx\green_soft\ai\spirulaStudio\spirula.exe",
        shutil.which("spirula.exe") or "",
        shutil.which("spirula") or "",
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return ""


def find_default_spirula_models_dir() -> str:
    """Return Spirula Studio's default local models directory."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        p = os.path.join(local_app, "spirula-studio", "models")
        if os.path.isdir(p):
            return p
    return ""


def resolve_spirula_model_path(model_name_or_path: str, models_dir: str = "") -> str:
    """Resolve a model preset filename to an absolute path on disk."""
    raw = str(model_name_or_path or "").strip()
    if raw and os.path.isfile(raw):
        return raw
    base = models_dir or find_default_spirula_models_dir()
    if base and raw:
        cand = os.path.join(base, raw)
        if os.path.isfile(cand):
            return cand
    return raw


def depth_map_to_points_cv(
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Backproject an OpenCV top-left-origin depth map (H, W) into (H, W, 3) points."""
    z = np.asarray(depth_m, dtype=np.float32)
    h, w = z.shape
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(xs, ys)
    x = (uu - float(cx)) * (z / max(1e-6, float(fx)))
    y = (vv - float(cy)) * (z / max(1e-6, float(fy)))
    return np.stack([x, y, z], axis=-1)


def _load_png_grayscale_top_left(filepath: str) -> np.ndarray:
    """Load a depth PNG via bpy.data.images (or fallback) and return (H, W) float32 top-left origin."""
    import bpy

    img = bpy.data.images.load(filepath, check_existing=False)
    try:
        # Ensure raw linear/non-color read so 16-bit depth values are not gamma-warped
        img.colorspace_settings.name = "Non-Color"
        w, h = int(img.size[0]), int(img.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))[:, :, 0]
        # bpy images have bottom-left origin; flip vertically for OpenCV top-left origin
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img)


def run_spirula_geometry(
    image_path: str,
    image_width: int,
    image_height: int,
    focal_px: float,
    spirula_exe: str = "",
    model_name_or_path: str = "moge2-vitb-normal.onnx",
    models_dir: str = "",
    sensor_width_mm: float = 36.0,
    mesh_stride: int = 4,
    edge_jump_ratio: float = 0.08,
    depth_units: str = "relative",
    target_median_depth_m: float = 10.0,
    timeout_sec: int = 120,
) -> moge_backend.MoGeResult:
    """Run ``spirula.exe geometry`` on a single photo and return a ``MoGeResult``."""
    exe = spirula_exe.strip() if spirula_exe else ""
    if not exe or not os.path.isfile(exe):
        exe = find_default_spirula_exe()
    if not exe or not os.path.isfile(exe):
        raise FileNotFoundError(
            "spirula.exe not found. Configure its path in Addon Preferences or install Spirula Studio."
        )

    model_path = resolve_spirula_model_path(model_name_or_path, models_dir)
    if not model_path or not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Spirula ONNX model not found: '{model_name_or_path}' (resolved to '{model_path}')."
        )

    src_img = os.path.abspath(image_path)
    if not os.path.isfile(src_img):
        raise FileNotFoundError(f"Input image not found: {src_img}")

    w = int(image_width)
    h = int(image_height)
    f = float(max(10.0, focal_px))
    cx = 0.5 * w
    cy = 0.5 * h

    ext = os.path.splitext(src_img)[1].lower() or ".png"
    stem = "input"

    tmp_dir = tempfile.mkdtemp(prefix="photomatch_spirula_")
    try:
        images_dir = os.path.join(tmp_dir, "images")
        os.makedirs(images_dir, exist_ok=True)
        dst_img = os.path.join(images_dir, f"{stem}{ext}")
        shutil.copy2(src_img, dst_img)

        transforms = {
            "fl_x": f,
            "fl_y": f,
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h,
            "camera_model": "OPENCV",
            "frames": [
                {
                    "file_path": f"images/{stem}{ext}",
                    "transform_matrix": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                }
            ],
        }
        with open(os.path.join(tmp_dir, "transforms.json"), "w", encoding="utf-8") as fh:
            json.dump(transforms, fh)

        cmd = [
            exe,
            "geometry",
            tmp_dir,
            "--model",
            model_path,
            "--depth",
            "--depth-units",
            depth_units,
            "--overwrite",
        ]
        if "moge3" in os.path.basename(model_path).lower():
            cmd.extend(["--refine-steps", "3"])
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"spirula.exe geometry failed (code {proc.returncode}):\n{proc.stdout[-800:]}"
            )

        depth_png = os.path.join(tmp_dir, "depths", f"{stem}.png")
        if not os.path.isfile(depth_png):
            # Fallback if spirula preserved source extension
            alt = os.path.join(tmp_dir, "depths", f"{stem}{ext}")
            if os.path.isfile(alt):
                depth_png = alt
            else:
                raise RuntimeError(
                    f"Spirula finished but depth PNG was not found in {os.path.join(tmp_dir, 'depths')}"
                )

        raw_d = _load_png_grayscale_top_left(depth_png)
        valid = np.isfinite(raw_d) & (raw_d > 1e-5)
        if depth_units == "mm":
            depth_m = raw_d * 65.535
        else:
            # Relative [0, 1] depth: scale nicely so median depth sits at target_median_depth_m
            if np.any(valid):
                med = float(np.median(raw_d[valid]))
                scale = float(target_median_depth_m) / max(med, 1e-5)
            else:
                scale = 10.0
            depth_m = raw_d * scale

        dh, dw = depth_m.shape
        fx_d = f * (float(dw) / float(w))
        fy_d = f * (float(dh) / float(h))
        cx_d = 0.5 * dw
        cy_d = 0.5 * dh

        points_cv = depth_map_to_points_cv(depth_m, fx_d, fy_d, cx_d, cy_d)
        # Provide intrinsics matching the input focal length
        K = np.array(
            [
                [f / float(w), 0.0, 0.5],
                [0.0, f / float(h), 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        res = moge_backend.build_moge_result_from_arrays(
            points=points_cv,
            depth=depth_m,
            mask=valid,
            intrinsics=K,
            image_width=w,
            image_height=h,
            sensor_width_mm=sensor_width_mm,
            mesh_stride=mesh_stride,
            edge_jump_ratio=edge_jump_ratio,
            model_used=f"spirula:{os.path.basename(model_path)}",
        )
        res.fov_source = "camera_intrinsics"
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

"""MoGe monocular geometry backend & point-cloud-to-mesh / FOV inference.

Runs MoGe either in-process (when ``moge`` + ``torch`` are installed inside
Blender's Python) or via an external Python executable (configured in Addon
Preferences) calling ``moge_runner.py``.

All point-cloud math (FOV estimation from 3D points, discontinuity-aware mesh
triangulation, and OpenCV -> Blender frame conversion) is pure NumPy so it can
be unit tested without PyTorch or Blender.
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class MoGeResult:
    """Inferred camera parameters & Blender-space mesh derived from MoGe."""

    focal_px: float
    lens_mm: float
    sensor_width_mm: float
    hfov_deg: float
    vfov_deg: float
    depth_min: float
    depth_median: float
    depth_max: float
    image_width: int
    image_height: int
    vertices_blender: np.ndarray  # (N, 3) float32 in Blender camera local coords (+X right, +Y up, -Z fwd)
    faces: np.ndarray             # (M, 3) int32 triangle indices
    uvs: np.ndarray               # (N, 2) float32 UV coordinates (Blender origin bottom-left)
    fov_source: str               # "intrinsics" or "pointcloud_fit"
    model_used: str
    warnings: List[str] = field(default_factory=list)


def infer_focal_from_points(
    points: np.ndarray,
    mask: Optional[np.ndarray],
    image_width: int,
    image_height: int,
    max_samples: int = 20000,
) -> Tuple[float, float, float]:
    """Infer ``(fx_px, fy_px, hfov_deg)`` directly from a pinhole point cloud.

    For each valid pixel ``(u, v)`` with 3D point ``(X, Y, Z)`` in OpenCV cam space:
        ``u - cx = fx * (X / Z)``
        ``v - cy = fy * (Y / Z)``

    Uses a robust median over well-conditioned samples to ignore near-axis noise.
    """
    pts = np.asarray(points, dtype=np.float64)
    h, w = pts.shape[0], pts.shape[1]
    if mask is None:
        valid = np.isfinite(pts).all(axis=-1) & (pts[..., 2] > 1e-4)
    else:
        valid = np.asarray(mask, dtype=bool) & np.isfinite(pts).all(axis=-1) & (pts[..., 2] > 1e-4)

    ys, xs = np.nonzero(valid)
    if ys.size < 20:
        raise ValueError("Not enough valid MoGe 3D points to infer focal length.")

    if ys.size > max_samples:
        step = max(1, ys.size // max_samples)
        ys = ys[::step]
        xs = xs[::step]

    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)

    du = xs.astype(np.float64) - cx
    dv = ys.astype(np.float64) - cy
    X = pts[ys, xs, 0]
    Y = pts[ys, xs, 1]
    Z = pts[ys, xs, 2]
    xn = X / Z
    yn = Y / Z

    # Filter out pixels close to principal point where division is noisy
    good_x = (np.abs(xn) > 0.05) & (np.abs(du) > 0.05 * w) & (xn * du > 0)
    good_y = (np.abs(yn) > 0.05) & (np.abs(dv) > 0.05 * h) & (yn * dv > 0)

    if np.sum(good_x) >= 10:
        fx = float(np.median(du[good_x] / xn[good_x]))
    else:
        fx = float(0.85 * w)

    if np.sum(good_y) >= 10:
        fy = float(np.median(dv[good_y] / yn[good_y]))
    else:
        fy = fx

    # Scale to original image dimensions if MoGe returned a different resolution
    sx = float(image_width) / float(w)
    sy = float(image_height) / float(h)
    fx_img = fx * sx
    fy_img = fy * sy
    focal = 0.5 * (fx_img + fy_img)
    hfov_deg = math.degrees(2.0 * math.atan(0.5 * image_width / max(1e-6, fx_img)))
    return float(focal), float(fy_img), float(hfov_deg)


def extract_focal_from_intrinsics(
    intrinsics: np.ndarray,
    image_width: int,
    image_height: int,
) -> float:
    """Extract focal length in pixels from MoGe's normalized or pixel intrinsics matrix."""
    K = np.asarray(intrinsics, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsics matrix, got {K.shape}")
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    # MoGe returns normalized intrinsics where fx, fy are roughly in [0.2, 5.0]
    if fx < 10.0 and fy < 10.0:
        fx_px = fx * float(image_width)
        fy_px = fy * float(image_height)
    else:
        fx_px = fx
        fy_px = fy
    return 0.5 * (fx_px + fy_px)


def pointcloud_to_mesh_blender(
    points_cv: np.ndarray,
    mask: Optional[np.ndarray] = None,
    stride: int = 4,
    edge_jump_ratio: float = 0.08,
    max_depth_scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an organized OpenCV point cloud ``(H, W, 3)`` into a Blender-space triangle mesh.

    Returns ``(vertices_blender, faces, uvs)``.
    Drops triangles crossing large relative depth jumps so silhouettes stay clean.
    """
    pts = np.asarray(points_cv, dtype=np.float32)
    h, w, _ = pts.shape
    s = max(1, int(stride))

    pts_s = pts[::s, ::s, :]
    sh, sw, _ = pts_s.shape

    if mask is None:
        valid = np.isfinite(pts_s).all(axis=-1) & (pts_s[..., 2] > 1e-4)
    else:
        mask_s = np.asarray(mask, dtype=bool)[::s, ::s]
        valid = mask_s & np.isfinite(pts_s).all(axis=-1) & (pts_s[..., 2] > 1e-4)

    if max_depth_scale is not None and np.any(valid):
        z_med = float(np.median(pts_s[..., 2][valid]))
        valid = valid & (pts_s[..., 2] <= z_med * float(max_depth_scale))

    # OpenCV (+X right, +Y down, +Z forward) -> Blender camera (+X right, +Y up, -Z forward)
    verts = pts_s.copy()
    verts[..., 1] = -verts[..., 1]
    verts[..., 2] = -verts[..., 2]

    # UV grid matching Blender's bottom-left image origin
    u_lin = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    v_lin = np.linspace(1.0, 0.0, sh, dtype=np.float32)
    uu, vv = np.meshgrid(u_lin, v_lin)

    # Compact vertex indexing
    vert_map = np.full((sh, sw), -1, dtype=np.int32)
    ys, xs = np.nonzero(valid)
    vert_map[ys, xs] = np.arange(ys.size, dtype=np.int32)

    out_verts = verts[ys, xs]
    out_uvs = np.stack([uu[ys, xs], vv[ys, xs]], axis=-1)

    z = pts_s[..., 2]
    # Quad corners
    i00 = vert_map[:-1, :-1]
    i10 = vert_map[:-1, 1:]
    i01 = vert_map[1:, :-1]
    i11 = vert_map[1:, 1:]

    z00 = z[:-1, :-1]
    z10 = z[:-1, 1:]
    z01 = z[1:, :-1]
    z11 = z[1:, 1:]

    def _tri_valid(ia, ib, ic, za, zb, zc) -> np.ndarray:
        ok = (ia >= 0) & (ib >= 0) & (ic >= 0)
        ok = ok & np.isfinite(za) & np.isfinite(zb) & np.isfinite(zc)
        za_s = np.where(ok, za, 1.0)
        zb_s = np.where(ok, zb, 1.0)
        zc_s = np.where(ok, zc, 1.0)
        zmin = np.minimum(np.minimum(za_s, zb_s), zc_s)
        zmax = np.maximum(np.maximum(za_s, zb_s), zc_s)
        jump_ok = (zmax - zmin) <= (edge_jump_ratio * np.maximum(zmin, 1e-4))
        return ok & jump_ok

    t1_ok = _tri_valid(i00, i01, i10, z00, z01, z10)
    t2_ok = _tri_valid(i10, i01, i11, z10, z01, z11)

    # Winding order faces camera (-Z -> +Z in Blender camera space)
    t1 = np.stack([i00[t1_ok], i01[t1_ok], i10[t1_ok]], axis=-1)
    t2 = np.stack([i10[t2_ok], i01[t2_ok], i11[t2_ok]], axis=-1)
    if t1.size == 0 and t2.size == 0:
        faces = np.empty((0, 3), dtype=np.int32)
    else:
        faces = np.concatenate([t1, t2], axis=0).astype(np.int32)

    return out_verts.astype(np.float32), faces, out_uvs.astype(np.float32)


def build_moge_result_from_arrays(
    points: np.ndarray,
    depth: np.ndarray,
    mask: Optional[np.ndarray],
    intrinsics: Optional[np.ndarray],
    image_width: int,
    image_height: int,
    sensor_width_mm: float = 36.0,
    mesh_stride: int = 4,
    edge_jump_ratio: float = 0.08,
    model_used: str = "moge",
) -> MoGeResult:
    """Build a complete ``MoGeResult`` from raw MoGe output arrays."""
    warnings: List[str] = []
    valid_d = np.isfinite(depth) & (depth > 1e-4)
    if mask is not None:
        valid_d = valid_d & np.asarray(mask, dtype=bool)
    if np.any(valid_d):
        d_vals = depth[valid_d]
        d_min = float(np.percentile(d_vals, 2))
        d_med = float(np.median(d_vals))
        d_max = float(np.percentile(d_vals, 98))
    else:
        d_min = d_med = d_max = 0.0
        warnings.append("MoGe returned no valid depth samples.")

    max_dim = float(max(image_width, image_height))
    f_min = 0.10 * max_dim
    f_max = 10.0 * max_dim

    fov_source = "pointcloud_fit"
    focal_px = 0.0
    if intrinsics is not None and np.all(np.isfinite(intrinsics)):
        try:
            cand_f = extract_focal_from_intrinsics(intrinsics, image_width, image_height)
            if f_min <= cand_f <= f_max:
                focal_px = cand_f
                fov_source = "intrinsics"
            else:
                warnings.append(
                    f"MoGe intrinsics gave implausible focal_px={cand_f:.2f}; falling back to point-cloud fit."
                )
        except Exception as exc:
            warnings.append(f"Failed to read MoGe intrinsics ({exc}); falling back to point-cloud fit.")

    if fov_source != "intrinsics":
        focal_px, _, _ = infer_focal_from_points(points, mask, image_width, image_height)
        if not (math.isfinite(focal_px) and f_min <= focal_px <= f_max):
            focal_px = 35.0 * float(image_width) / float(sensor_width_mm)
            fov_source = "fallback_35mm"
            warnings.append(
                "Could not infer a valid positive focal length from MoGe output; fell back to 35 mm."
            )

    lens_mm = focal_px * sensor_width_mm / float(image_width)
    hfov_deg = math.degrees(2.0 * math.atan(0.5 * image_width / max(1e-6, focal_px)))
    vfov_deg = math.degrees(2.0 * math.atan(0.5 * image_height / max(1e-6, focal_px)))

    verts, faces, uvs = pointcloud_to_mesh_blender(
        points,
        mask=mask,
        stride=mesh_stride,
        edge_jump_ratio=edge_jump_ratio,
        max_depth_scale=25.0,
    )
    if verts.shape[0] == 0:
        warnings.append("Generated MoGe mesh is empty after masking.")

    return MoGeResult(
        focal_px=focal_px,
        lens_mm=lens_mm,
        sensor_width_mm=sensor_width_mm,
        hfov_deg=hfov_deg,
        vfov_deg=vfov_deg,
        depth_min=d_min,
        depth_median=d_med,
        depth_max=d_max,
        image_width=image_width,
        image_height=image_height,
        vertices_blender=verts,
        faces=faces,
        uvs=uvs,
        fov_source=fov_source,
        model_used=model_used,
        warnings=warnings,
    )


def _in_process_moge_available() -> bool:
    try:
        import moge  # type: ignore  # noqa: F401
        import torch  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _default_venv_python() -> str:
    """Auto-detect an embedded `.venv` inside the addon or parent folder."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / ".venv" / "Scripts" / "python.exe",
        here / ".venv" / "bin" / "python",
        here.parent / ".venv" / "Scripts" / "python.exe",
        here.parent / ".venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return ""


def run_moge_inference(
    image_path: str,
    image_width: int,
    image_height: int,
    model_name: str = "Ruicheng/moge-vitl",
    device: str = "auto",
    python_executable: str = "",
    resolution_level: int = 9,
    sensor_width_mm: float = 36.0,
    mesh_stride: int = 4,
    edge_jump_ratio: float = 0.08,
) -> MoGeResult:
    """Execute MoGe inference either in-process or via an external Python executable."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    with tempfile.TemporaryDirectory(prefix="blender_moge_") as tmpdir:
        out_npz = str(Path(tmpdir) / "moge_out.npz")

        resolved_py = python_executable.strip() if python_executable else ""
        if not resolved_py:
            resolved_py = _default_venv_python()

        if resolved_py and os.path.isfile(resolved_py):
            runner_path = str(Path(__file__).with_name("moge_runner.py"))
            cmd = [
                resolved_py,
                runner_path,
                "--image",
                image_path,
                "--output",
                out_npz,
                "--model",
                model_name,
                "--device",
                device,
                "--resolution-level",
                str(int(resolution_level)),
            ]
            env = os.environ.copy()
            # Keep HuggingFace model weights in `<addon>/models` next to `.venv`
            py_path = Path(resolved_py).resolve()
            if len(py_path.parents) >= 3 and py_path.parents[1].name == ".venv":
                models_dir = py_path.parents[2] / "models"
            else:
                models_dir = Path(__file__).resolve().parent / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            env.setdefault("HF_HUB_CACHE", str(models_dir))
            env.setdefault("HUGGINGFACE_HUB_CACHE", str(models_dir))
            env.setdefault("HF_HOME", str(models_dir))

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip()[-800:]
                raise RuntimeError(
                    f"External MoGe runner failed (exit {proc.returncode}):\n{tail}"
                )
        elif _in_process_moge_available():
            from . import moge_runner

            moge_runner.main(
                [
                    "--image",
                    image_path,
                    "--output",
                    out_npz,
                    "--model",
                    model_name,
                    "--device",
                    device,
                    "--resolution-level",
                    str(int(resolution_level)),
                ]
            )
        else:
            raise RuntimeError(
                "MoGe is not installed in Blender's Python, and no external Python executable "
                "was configured.\n"
                "Please install `moge` + `torch` in a Python env and set its path in:\n"
                "Edit -> Preferences -> Add-ons -> Auto PhotoMatch -> MoGe Python Executable."
            )

        with np.load(out_npz) as data:
            points = data["points"]
            depth = data["depth"]
            mask = data["mask"] if "mask" in data.files else None
            intrinsics = data["intrinsics"] if "intrinsics" in data.files else None

    return build_moge_result_from_arrays(
        points=points,
        depth=depth,
        mask=mask,
        intrinsics=intrinsics,
        image_width=image_width,
        image_height=image_height,
        sensor_width_mm=sensor_width_mm,
        mesh_stride=mesh_stride,
        edge_jump_ratio=edge_jump_ratio,
        model_used=model_name,
    )

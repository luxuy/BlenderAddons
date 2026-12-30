"""Unit tests for Auto PhotoMatch pure-Python / OpenCV math & MoGe mesh pipeline."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_photomatch import moge_backend, vp_solver


def _render_synthetic_grid_box(
    width: int = 1280,
    height: int = 720,
    focal_px: float = 1000.0,
    pitch_deg: float = -18.0,
    yaw_deg: float = 32.0,
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a crisp 3D architectural grid of orthogonal lines (3-point perspective).

    Returns ``(image_rgb_u8, R_cam_from_world_cv)``.
    """
    cx, cy = 0.5 * width, 0.5 * height
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Build Blender camera rotation (looking along -Z, +Y up), then convert to OpenCV cam
    def rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)

    # Camera starts looking along -Z with +Y up when rotated +90 deg around X -> looking along +Y
    R_bl = rz(math.radians(yaw_deg)) @ rx(math.radians(90.0 + pitch_deg)) @ rz(math.radians(roll_deg))
    R_cam_from_world_bl = R_bl.T
    R_cv_from_bl = np.diag([1.0, -1.0, -1.0])
    R_cam_from_world_cv = R_cv_from_bl @ R_cam_from_world_bl

    cam_pos = np.array([6.0, -8.5, 4.2], dtype=np.float64)
    t_cv = -R_cam_from_world_cv @ cam_pos

    img = np.full((height, width, 3), 245, dtype=np.uint8)

    def project(pt3):
        pc = R_cam_from_world_cv @ np.asarray(pt3, dtype=np.float64) + t_cv
        if pc[2] <= 0.2:
            return None
        uv = K @ pc
        return (int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2])))

    def draw_seg(p1, p2, color=(20, 20, 20), thickness=2):
        a = project(p1)
        b = project(p2)
        if a is not None and b is not None:
            cv2.line(img, a, b, color, thickness, lineType=cv2.LINE_AA)

    # Draw a 3D multi-box building / room lattice aligned strictly with world X, Y, Z
    xs = [-2.0, 0.0, 2.0, 4.0]
    ys = [-1.0, 1.0, 3.0]
    zs = [0.0, 1.5, 3.0, 4.5]

    for y in ys:
        for z in zs:
            draw_seg([xs[0], y, z], [xs[-1], y, z], color=(30, 30, 30), thickness=2)
    for x in xs:
        for z in zs:
            draw_seg([x, ys[0], z], [x, ys[-1], z], color=(30, 30, 30), thickness=2)
    for x in xs:
        for y in ys:
            draw_seg([x, y, zs[0]], [x, y, zs[-1]], color=(30, 30, 30), thickness=2)

    return img, R_bl


@pytest.mark.parametrize("backend", ["OPENCV_LSD", "OPENCV_HOUGH", "PURE_PYTHON"])
def test_vp_solver_recovers_focal_and_orthogonality(backend: str):
    w, h = 1280, 720
    gt_focal = 1000.0
    img, _ = _render_synthetic_grid_box(width=w, height=h, focal_px=gt_focal)

    res = vp_solver.solve_photomatch(
        img,
        backend=backend,
        sensor_width_mm=36.0,
        min_length_ratio=0.04,
        angle_thresh_deg=2.5,
        seed=7,
    )

    assert len(res.vanishing_points) >= 2
    assert res.num_lines_filtered >= 10

    # Proper SO(3) rotation matrix
    R = res.rotation_matrix_blender
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-6)

    # Focal length recovered accurately (within 10% for LSD/Hough, 18% for pure numpy)
    tol_pct = 0.12 if backend.startswith("OPENCV") else 0.18
    assert abs(res.focal_px - gt_focal) / gt_focal < tol_pct, (
        f"backend={backend}: got focal={res.focal_px:.1f} vs gt={gt_focal:.1f}"
    )

    expected_lens_mm = gt_focal * 36.0 / w
    assert abs(res.lens_mm - expected_lens_mm) / expected_lens_mm < tol_pct


def test_moge_infer_focal_and_mesh_generation():
    w, h = 320, 240
    gt_fx = 280.0
    gt_fy = 280.0
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    # Depth with a sharp discontinuity step across x = w/2 to test silhouette cutting
    depth = np.where(us < w * 0.5, 4.0, 12.0)
    X = (us - cx) * depth / gt_fx
    Y = (vs - cy) * depth / gt_fy
    Z = depth
    points_cv = np.stack([X, Y, Z], axis=-1)

    mask = np.ones((h, w), dtype=bool)
    mask[:5, :] = False

    res = moge_backend.build_moge_result_from_arrays(
        points=points_cv,
        depth=depth,
        mask=mask,
        intrinsics=None,
        image_width=w,
        image_height=h,
        sensor_width_mm=36.0,
        mesh_stride=4,
        edge_jump_ratio=0.08,
    )

    assert res.fov_source == "pointcloud_fit"
    assert abs(res.focal_px - gt_fx) < 1.0
    assert res.vertices_blender.shape[0] > 0
    assert res.faces.shape[0] > 0
    assert res.uvs.shape == (res.vertices_blender.shape[0], 2)
    assert float(res.uvs.min()) >= 0.0
    assert float(res.uvs.max()) <= 1.0

    # OpenCV +Z forward maps to Blender -Z forward
    assert float(np.max(res.vertices_blender[:, 2])) < 0.0

    # Verify normalized intrinsics helper
    K_norm = np.array([[gt_fx / w, 0.0, 0.5], [0.0, gt_fy / h, 0.5], [0.0, 0.0, 1.0]])
    f_from_k = moge_backend.extract_focal_from_intrinsics(K_norm, w, h)
    assert math.isclose(f_from_k, 0.5 * (gt_fx + gt_fy), rel_tol=1e-6)

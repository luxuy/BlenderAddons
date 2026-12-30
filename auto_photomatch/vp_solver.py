"""Pure-Python / NumPy + optional OpenCV vanishing-point PhotoMatch solver.

This module intentionally has zero ``bpy`` dependencies so it can be unit
tested outside Blender and run inside Blender's bundled Python environment
even when OpenCV is not installed.

Coordinate conventions
----------------------
Image coordinates:
    Origin at top-left, +u right, +v down, principal point at ``(cx, cy)``.
OpenCV camera coordinates:
    +X right, +Y down, +Z forward (optical axis).
Blender camera coordinates:
    +X right, +Y up, -Z forward (optical axis).
    Mapping: ``R_cv_to_bl = diag(1, -1, -1)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LineSegment:
    """2D line segment in image pixel coordinates (top-left origin)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @property
    def midpoint(self) -> Tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    @property
    def direction(self) -> np.ndarray:
        dx = self.x2 - self.x1
        dy = self.y2 - self.y1
        n = math.hypot(dx, dy)
        if n < 1e-12:
            return np.array([1.0, 0.0], dtype=np.float64)
        return np.array([dx / n, dy / n], dtype=np.float64)

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class VanishingPoint:
    """Homogeneous vanishing point in centered pixel coordinates."""

    # [vx, vy, vz] where centered pixel coords are (u - cx, v - cy, 1).
    # For points at infinity, vz ~= 0.
    homogeneous: np.ndarray
    inlier_indices: List[int] = field(default_factory=list)
    score: float = 0.0

    @property
    def is_finite(self) -> bool:
        return abs(float(self.homogeneous[2])) > 1e-6

    def to_centered_xy(self) -> Optional[np.ndarray]:
        if not self.is_finite:
            return None
        return self.homogeneous[:2] / self.homogeneous[2]


@dataclass
class PhotoMatchResult:
    """Solved camera intrinsics & extrinsics for Blender."""

    focal_px: float
    lens_mm: float
    sensor_width_mm: float
    hfov_deg: float
    vfov_deg: float
    principal_point: Tuple[float, float]
    rotation_matrix_blender: np.ndarray  # 3x3 world-from-camera (Blender frame)
    euler_xyz_rad: Tuple[float, float, float]
    image_width: int
    image_height: int
    backend_used: str
    num_lines_raw: int
    num_lines_filtered: int
    vanishing_points: List[VanishingPoint]
    orthogonal_residuals_deg: List[float]
    confidence: float
    warnings: List[str] = field(default_factory=list)
    filtered_segments: List[LineSegment] = field(default_factory=list)
    vp_axis_labels: List[str] = field(default_factory=list)


def _try_import_cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception:
        return None


def to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an RGB/RGBA/Gray image (uint8 or float [0,1]) to uint8 grayscale."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3:
        rgb = arr[..., :3].astype(np.float32)
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    else:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    if arr.dtype != np.uint8 and float(np.max(gray)) <= 1.0001:
        gray = gray * 255.0
    return np.clip(gray, 0, 255).astype(np.uint8)


def _detect_lines_opencv(
    gray: np.ndarray,
    method: str = "LSD",
    min_length: float = 24.0,
) -> List[LineSegment]:
    cv2 = _try_import_cv2()
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is not available in this Python environment.")

    segments: List[LineSegment] = []
    method_upper = method.upper()

    if method_upper == "LSD" and hasattr(cv2, "createLineSegmentDetector"):
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines = lsd.detect(gray)[0]
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = [float(v) for v in line[0]]
                seg = LineSegment(x1, y1, x2, y2)
                if seg.length >= min_length:
                    segments.append(seg)
        return segments

    # Fallback / explicit HoughP
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    median = float(np.median(blurred))
    low = int(max(10, 0.66 * median))
    high = int(min(255, max(40, 1.33 * median)))
    edges = cv2.Canny(blurred, low, high, apertureSize=3)
    hough_lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=40,
        minLineLength=float(min_length),
        maxLineGap=max(6.0, float(min_length) * 0.25),
    )
    if hough_lines is not None:
        for line in hough_lines:
            x1, y1, x2, y2 = [float(v) for v in line[0]]
            seg = LineSegment(x1, y1, x2, y2)
            if seg.length >= min_length:
                segments.append(seg)
    return segments


def _sobel_gradients(gray_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel gx, gy, magnitude purely with NumPy."""
    p = np.pad(gray_f, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -p[:-2, :-2]
        + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2]
        + 2.0 * p[1:-1, 2:]
        - p[2:, :-2]
        + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2]
        - 2.0 * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + 2.0 * p[2:, 1:-1]
        + p[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    return gx, gy, mag


def _detect_lines_numpy(
    gray: np.ndarray,
    min_length: float = 24.0,
    angle_bins: int = 72,
    mag_percentile: float = 55.0,
    max_lines: int = 500,
) -> List[LineSegment]:
    """Pure-NumPy line segment extractor using gradient orientation binning + Hough peaks.

    Avoids any OpenCV dependency while staying fast on full-resolution photos
    by downsampling large images internally for detection and rescaling back.
    """
    h0, w0 = gray.shape
    max_dim = max(h0, w0)
    scale = 1.0
    if max_dim > 960:
        scale = 960.0 / float(max_dim)
        new_w = max(64, int(round(w0 * scale)))
        new_h = max(64, int(round(h0 * scale)))
        ys = np.linspace(0, h0 - 1, new_h).astype(np.int32)
        xs = np.linspace(0, w0 - 1, new_w).astype(np.int32)
        work = gray[np.ix_(ys, xs)].astype(np.float32)
    else:
        work = gray.astype(np.float32)

    h, w = work.shape
    min_len_work = max(12.0, min_length * scale)
    gx, gy, mag = _sobel_gradients(work)

    # Suppress border noise
    mag[:2, :] = 0.0
    mag[-2:, :] = 0.0
    mag[:, :2] = 0.0
    mag[:, -2:] = 0.0

    nz = mag[mag > 0]
    if nz.size == 0:
        return []
    thresh = max(22.0, float(np.percentile(nz, mag_percentile)))
    edge_mask = mag >= thresh
    ys, xs = np.nonzero(edge_mask)
    if ys.size < 20:
        return []

    gxe = gx[ys, xs]
    gye = gy[ys, xs]
    mage = mag[ys, xs]

    # Tangent angle in [0, pi)
    tang_angle = np.mod(np.arctan2(gye, gxe) + 0.5 * np.pi, np.pi)
    bin_idx = np.clip((tang_angle / np.pi * angle_bins).astype(np.int32), 0, angle_bins - 1)

    segments: List[LineSegment] = []
    rho_step = 3.0
    gap_tol = max(8.0, min_len_work * 0.30)

    for b in range(angle_bins):
        sel = bin_idx == b
        if int(np.sum(sel)) < max(8, int(min_len_work * 0.4)):
            continue
        bx = xs[sel].astype(np.float64)
        by = ys[sel].astype(np.float64)
        bm = mage[sel].astype(np.float64)

        theta = (b + 0.5) * (np.pi / angle_bins)
        # Tangent unit vector (tx, ty) and normal unit vector (nx, ny)
        tx, ty = math.cos(theta), math.sin(theta)
        nx, ny = -ty, tx

        rho = bx * nx + by * ny
        rho_bin = np.round(rho / rho_step).astype(np.int32)
        # Group points with identical quantized rho
        order = np.argsort(rho_bin)
        rho_sorted = rho_bin[order]
        unique_rhos, start_idxs = np.unique(rho_sorted, return_index=True)

        for ui, r_val in enumerate(unique_rhos):
            s_idx = start_idxs[ui]
            e_idx = start_idxs[ui + 1] if ui + 1 < len(start_idxs) else len(order)
            if e_idx - s_idx < max(8, int(min_len_work * 0.35)):
                continue

            pts_idx = order[s_idx:e_idx]
            px = bx[pts_idx]
            py = by[pts_idx]
            pw = bm[pts_idx]

            # Project along tangent and split on large gaps
            proj = px * tx + py * ty
            p_order = np.argsort(proj)
            proj_s = proj[p_order]
            gaps = np.diff(proj_s)
            splits = np.nonzero(gaps > gap_tol)[0] + 1
            groups = np.split(p_order, splits)

            for g in groups:
                if g.size < max(8, int(min_len_work * 0.35)):
                    continue
                gx_pts = px[g]
                gy_pts = py[g]
                gw_pts = pw[g]

                # Weighted PCA line fit for sub-pixel accuracy
                wsum = float(np.sum(gw_pts))
                if wsum <= 1e-6:
                    continue
                mx = float(np.sum(gx_pts * gw_pts) / wsum)
                my = float(np.sum(gy_pts * gw_pts) / wsum)
                dx = gx_pts - mx
                dy = gy_pts - my
                cov = np.array(
                    [
                        [np.sum(gw_pts * dx * dx), np.sum(gw_pts * dx * dy)],
                        [np.sum(gw_pts * dx * dy), np.sum(gw_pts * dy * dy)],
                    ],
                    dtype=np.float64,
                )
                eigvals, eigvecs = np.linalg.eigh(cov)
                direction = eigvecs[:, 1]
                # Reject noisy blobs
                if eigvals[1] <= 1e-6 or eigvals[0] / eigvals[1] > 0.08:
                    continue

                t = dx * direction[0] + dy * direction[1]
                t_min = float(np.min(t))
                t_max = float(np.max(t))
                length_work = t_max - t_min
                if length_work < min_len_work:
                    continue

                inv_s = 1.0 / scale
                x1 = (mx + t_min * direction[0]) * inv_s
                y1 = (my + t_min * direction[1]) * inv_s
                x2 = (mx + t_max * direction[0]) * inv_s
                y2 = (my + t_max * direction[1]) * inv_s
                segments.append(LineSegment(x1, y1, x2, y2))

    # Deduplicate / keep longest lines
    segments.sort(key=lambda s: s.length, reverse=True)
    return segments[:max_lines]


def filter_segments(
    segments: Sequence[LineSegment],
    image_width: int,
    image_height: int,
    min_length_ratio: float = 0.04,
    max_lines: int = 400,
    ignore_border_px: float = 4.0,
) -> List[LineSegment]:
    """Filter out overly short noisy lines and exact image-border artifacts."""
    min_len = max(12.0, min(image_width, image_height) * float(min_length_ratio))
    kept: List[LineSegment] = []
    for seg in segments:
        if seg.length < min_len:
            continue
        # Drop segments lying flat on the image border
        if ignore_border_px > 0:
            near_left = seg.x1 <= ignore_border_px and seg.x2 <= ignore_border_px
            near_right = (
                seg.x1 >= image_width - 1 - ignore_border_px
                and seg.x2 >= image_width - 1 - ignore_border_px
            )
            near_top = seg.y1 <= ignore_border_px and seg.y2 <= ignore_border_px
            near_bottom = (
                seg.y1 >= image_height - 1 - ignore_border_px
                and seg.y2 >= image_height - 1 - ignore_border_px
            )
            if near_left or near_right or near_top or near_bottom:
                continue
        kept.append(seg)

    kept.sort(key=lambda s: s.length, reverse=True)
    return kept[:max_lines]


def detect_lines(
    image: np.ndarray,
    backend: str = "AUTO",
    min_length_ratio: float = 0.04,
    max_lines: int = 400,
) -> Tuple[List[LineSegment], List[LineSegment], str]:
    """Detect and filter line segments using OpenCV (LSD/Hough) or Pure NumPy.

    Returns ``(raw_segments, filtered_segments, backend_used)``.
    """
    gray = to_grayscale_uint8(image)
    h, w = gray.shape
    min_len = max(12.0, min(w, h) * float(min_length_ratio))
    backend_upper = backend.upper()

    if backend_upper == "AUTO":
        if _try_import_cv2() is not None:
            raw = _detect_lines_opencv(gray, method="LSD", min_length=min_len * 0.5)
            used = "opencv_lsd"
        else:
            raw = _detect_lines_numpy(gray, min_length=min_len * 0.6, max_lines=max_lines * 2)
            used = "numpy_gradient_hough"
    elif backend_upper == "OPENCV_LSD":
        raw = _detect_lines_opencv(gray, method="LSD", min_length=min_len * 0.5)
        used = "opencv_lsd"
    elif backend_upper == "OPENCV_HOUGH":
        raw = _detect_lines_opencv(gray, method="HOUGH", min_length=min_len * 0.5)
        used = "opencv_hough"
    elif backend_upper == "PURE_PYTHON":
        raw = _detect_lines_numpy(gray, min_length=min_len * 0.6, max_lines=max_lines * 2)
        used = "numpy_gradient_hough"
    else:
        raise ValueError(f"Unknown line detection backend: {backend}")

    filtered = filter_segments(
        raw,
        image_width=w,
        image_height=h,
        min_length_ratio=min_length_ratio,
        max_lines=max_lines,
    )
    return raw, filtered, used


def _segments_to_centered_arrays(
    segments: Sequence[LineSegment],
    cx: float,
    cy: float,
    scale: float,
):
    """Build normalized homogeneous line equations & midpoint/direction arrays."""
    n = len(segments)
    lines = np.empty((n, 3), dtype=np.float64)
    mids = np.empty((n, 2), dtype=np.float64)
    dirs = np.empty((n, 2), dtype=np.float64)
    lengths = np.empty(n, dtype=np.float64)

    for i, s in enumerate(segments):
        p1 = np.array([(s.x1 - cx) / scale, (s.y1 - cy) / scale, 1.0], dtype=np.float64)
        p2 = np.array([(s.x2 - cx) / scale, (s.y2 - cy) / scale, 1.0], dtype=np.float64)
        line = np.cross(p1, p2)
        ln = math.hypot(float(line[0]), float(line[1]))
        if ln > 1e-12:
            line /= ln
        lines[i] = line
        mids[i, 0] = 0.5 * (p1[0] + p2[0])
        mids[i, 1] = 0.5 * (p1[1] + p2[1])
        d = p2[:2] - p1[:2]
        dn = math.hypot(float(d[0]), float(d[1]))
        if dn > 1e-12:
            dirs[i] = d / dn
        else:
            dirs[i] = [1.0, 0.0]
        lengths[i] = s.length

    return lines, mids, dirs, lengths


def _angular_errors_deg(
    vp_h: np.ndarray,
    mids: np.ndarray,
    dirs: np.ndarray,
) -> np.ndarray:
    """Compute angle (deg) between each segment direction and ray midpoint -> VP.

    Handles both finite and infinite vanishing points smoothly without division
    by zero!
    """
    vx, vy, vz = float(vp_h[0]), float(vp_h[1]), float(vp_h[2])
    # Homogeneous vector from midpoint (mx, my, 1) to VP (vx, vy, vz) is:
    #   (vx - vz * mx, vy - vz * my)
    rx = vx - vz * mids[:, 0]
    ry = vy - vz * mids[:, 1]
    rn = np.hypot(rx, ry)
    valid = rn > 1e-12
    cos_ang = np.zeros(len(mids), dtype=np.float64)
    if np.any(valid):
        cos_ang[valid] = np.abs(
            (rx[valid] * dirs[valid, 0] + ry[valid] * dirs[valid, 1]) / rn[valid]
        )
    cos_ang = np.clip(cos_ang, 0.0, 1.0)
    return np.degrees(np.arccos(cos_ang))


def _refine_vp_svd(
    lines: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Weighted least-squares vanishing point via SVD of ``W * A @ v = 0``."""
    w = np.sqrt(np.maximum(weights, 1e-9))[:, None]
    A = lines * w
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    vp = vt[-1]
    norm = float(np.linalg.norm(vp))
    if norm > 1e-12:
        vp = vp / norm
    return vp


def find_vanishing_points_ransac(
    segments: Sequence[LineSegment],
    image_width: int,
    image_height: int,
    principal_point: Optional[Tuple[float, float]] = None,
    max_vps: int = 3,
    angle_thresh_deg: float = 2.5,
    max_iterations: int = 600,
    min_inliers: int = 3,
    seed: int = 42,
) -> List[VanishingPoint]:
    """Extract the strongest 2-3 vanishing points using sequential RANSAC."""
    if len(segments) < 2:
        return []

    cx, cy = principal_point if principal_point is not None else (0.5 * image_width, 0.5 * image_height)
    scale = 0.5 * max(image_width, image_height)

    lines, mids, dirs, lengths = _segments_to_centered_arrays(segments, cx, cy, scale)
    rng = np.random.default_rng(seed)

    remaining = np.arange(len(segments), dtype=np.int32)
    found: List[VanishingPoint] = []

    for _ in range(max_vps):
        if remaining.size < max(2, min_inliers):
            break

        rem_lines = lines[remaining]
        rem_mids = mids[remaining]
        rem_dirs = dirs[remaining]
        rem_len = lengths[remaining]
        probs = rem_len / np.sum(rem_len)

        best_score = -1.0
        best_inliers_local: Optional[np.ndarray] = None
        best_vp: Optional[np.ndarray] = None

        n_rem = remaining.size
        n_iters = min(max_iterations, max(60, n_rem * (n_rem - 1) // 2))

        for _it in range(n_iters):
            idx_pair = rng.choice(n_rem, size=2, replace=False, p=probs)
            i1, i2 = int(idx_pair[0]), int(idx_pair[1])
            # Skip nearly identical orientations
            if abs(float(np.dot(rem_dirs[i1], rem_dirs[i2]))) > 0.99985:
                continue
            cand = np.cross(rem_lines[i1], rem_lines[i2])
            cn = float(np.linalg.norm(cand))
            if cn < 1e-12:
                continue
            cand /= cn

            errs = _angular_errors_deg(cand, rem_mids, rem_dirs)
            inlier_mask = errs <= angle_thresh_deg
            count = int(np.sum(inlier_mask))
            if count < min_inliers:
                continue

            # Soft Gaussian-like score weighted by segment length
            sigma = max(0.5, angle_thresh_deg * 0.5)
            score = float(np.sum(rem_len[inlier_mask] * np.exp(-0.5 * (errs[inlier_mask] / sigma) ** 2)))
            if score > best_score:
                best_score = score
                best_inliers_local = np.nonzero(inlier_mask)[0]
                best_vp = cand

        if best_vp is None or best_inliers_local is None:
            break

        # Iteratively refine VP on its inliers via weighted SVD
        cur_vp = best_vp
        cur_inliers = best_inliers_local
        for _ref in range(3):
            cur_vp = _refine_vp_svd(rem_lines[cur_inliers], rem_len[cur_inliers])
            errs = _angular_errors_deg(cur_vp, rem_mids, rem_dirs)
            new_inliers = np.nonzero(errs <= angle_thresh_deg)[0]
            if new_inliers.size >= min_inliers:
                cur_inliers = new_inliers

        global_inliers = [int(remaining[i]) for i in cur_inliers]

        # Convert VP from normalized centered coords back to centered pixel coords
        vp_centered_px = np.array(
            [cur_vp[0] * scale, cur_vp[1] * scale, cur_vp[2]],
            dtype=np.float64,
        )
        vp_centered_px /= max(1e-12, float(np.linalg.norm(vp_centered_px)))

        found.append(
            VanishingPoint(
                homogeneous=vp_centered_px,
                inlier_indices=global_inliers,
                score=best_score,
            )
        )

        # Remove inliers before searching for next VP
        keep_mask = np.ones(n_rem, dtype=bool)
        keep_mask[cur_inliers] = False
        remaining = remaining[keep_mask]

    return found


def _vp_to_ray_cv(vp: VanishingPoint, focal_px: float) -> np.ndarray:
    """Convert a centered homogeneous VP to a unit direction vector in OpenCV cam frame."""
    vx, vy, vz = float(vp.homogeneous[0]), float(vp.homogeneous[1]), float(vp.homogeneous[2])
    ray = np.array([vx, vy, vz * focal_px], dtype=np.float64)
    n = float(np.linalg.norm(ray))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return ray / n


def _estimate_focal_from_orthogonal_vps(
    vps: Sequence[VanishingPoint],
    image_width: int,
    image_height: int,
    default_lens_mm: float = 35.0,
    sensor_width_mm: float = 36.0,
) -> Tuple[float, List[str]]:
    """Compute focal length (px) from orthogonal finite vanishing points.

    For centered orthogonal vanishing points ``v1 = (x1, y1)`` and ``v2 = (x2, y2)``:
        ``v1 · v2 + f^2 = 0  =>  f = sqrt(-(v1 · v2))``
    """
    warnings: List[str] = []
    max_dim = float(max(image_width, image_height))
    f_min = 0.22 * max_dim   # ~8mm on 36mm full frame
    f_max = 6.5 * max_dim    # ~234mm on 36mm full frame
    f_default = default_lens_mm * image_width / sensor_width_mm

    f_candidates: List[float] = []
    for i in range(len(vps)):
        p1 = vps[i].to_centered_xy()
        if p1 is None:
            continue
        for j in range(i + 1, len(vps)):
            p2 = vps[j].to_centered_xy()
            if p2 is None:
                continue
            dot_val = float(np.dot(p1, p2))
            if dot_val < 0.0:
                f_val = math.sqrt(-dot_val)
                if f_min <= f_val <= f_max:
                    f_candidates.append(f_val)

    if f_candidates:
        focal_px = float(np.median(f_candidates))
        return focal_px, warnings

    warnings.append(
        "Could not compute a physically plausible focal length from orthogonal finite VPs "
        "(e.g. parallel lines / 1- or 2-point perspective with VP at infinity); "
        f"falling back to {default_lens_mm:.1f} mm equivalent."
    )
    return float(f_default), warnings


def _orthonormalize_rotation_from_vps(
    vps: Sequence[VanishingPoint],
    focal_px: float,
) -> Tuple[np.ndarray, List[float]]:
    """Build a right-handed Blender world-from-camera 3x3 rotation matrix.

    Returns ``(R_world_from_cam_blender, pairwise_orthogonal_residuals_deg)``.
    """
    # OpenCV camera coords (+X right, +Y down, +Z forward) -> Blender (+X right, +Y up, -Z forward)
    R_cv_to_bl = np.diag([1.0, -1.0, -1.0])

    rays_bl = [R_cv_to_bl @ _vp_to_ray_cv(vp, focal_px) for vp in vps]
    rays_bl = [r / max(1e-12, float(np.linalg.norm(r))) for r in rays_bl]

    residuals_deg: List[float] = []
    for i in range(len(rays_bl)):
        for j in range(i + 1, len(rays_bl)):
            ang = math.degrees(math.acos(float(np.clip(abs(np.dot(rays_bl[i], rays_bl[j])), 0.0, 1.0))))
            residuals_deg.append(abs(90.0 - ang))

    # Identify vertical (world +Z) axis: ray most aligned with Blender camera +Y (up)
    if len(rays_bl) >= 3:
        y_scores = [abs(float(r[1])) for r in rays_bl[:3]]
        z_idx = int(np.argmax(y_scores))
        other_idxs = [i for i in range(3) if i != z_idx]
        d_z_raw = rays_bl[z_idx].copy()
        d_a = rays_bl[other_idxs[0]].copy()
        d_b = rays_bl[other_idxs[1]].copy()
        # For architectural photos, the two horizontal VPs (d_a, d_b) define the
        # true ground/horizon plane far more stably than a near-infinite vertical VP.
        d_z_horiz = np.cross(d_a, d_b)
        if np.linalg.norm(d_z_horiz) > 0.25:
            d_z_cand = d_z_horiz / float(np.linalg.norm(d_z_horiz))
            if d_z_cand[1] < 0:
                d_z_cand = -d_z_cand
        else:
            d_z_cand = d_z_raw

        # Guard for landscape/lake photos where ALL detected VPs lie near the horizon
        # (no strong vertical architectural lines): keep world +Z close to camera up
        # so the ground plane stays horizontal (XY / red-green) instead of flipping vertical.
        if abs(float(d_z_cand[1])) < 0.55:
            if abs(float(d_z_raw[1])) >= 0.55:
                d_z = d_z_raw
            else:
                d_z = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            d_z = d_z_cand
    elif len(rays_bl) == 2:
        # Check whether either ray is close to vertical (|y| > 0.65)
        y_scores = [abs(float(r[1])) for r in rays_bl]
        if max(y_scores) > 0.65:
            z_idx = int(np.argmax(y_scores))
            other_idx = 1 - z_idx
            d_z = rays_bl[z_idx].copy()
            d_a = rays_bl[other_idx].copy()
            d_b = np.cross(d_z, d_a)
        else:
            # Two horizontal VPs: infer vertical via cross product
            d_a = rays_bl[0].copy()
            d_b = rays_bl[1].copy()
            d_z_horiz = np.cross(d_a, d_b)
            if np.linalg.norm(d_z_horiz) > 0.25:
                d_z = d_z_horiz / float(np.linalg.norm(d_z_horiz))
            else:
                d_z = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if abs(float(d_z[1])) < 0.55:
                d_z = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    elif len(rays_bl) == 1:
        # Single VP fallback: assume level horizon with optical axis pointing along the VP
        d_a = rays_bl[0].copy()
        up_guess = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        d_b = np.cross(up_guess, d_a)
        if np.linalg.norm(d_b) < 1e-6:
            d_b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        d_z = np.cross(d_a, d_b)
    else:
        return np.eye(3, dtype=np.float64), []

    # Ensure world +Z points roughly UP in Blender camera view (+Y component >= 0)
    if d_z[1] < 0:
        d_z = -d_z
    d_z /= max(1e-12, float(np.linalg.norm(d_z)))

    # Project horizontal rays orthogonal to d_z (Gram-Schmidt)
    d_a = d_a - float(np.dot(d_a, d_z)) * d_z
    if np.linalg.norm(d_a) < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        d_a = fallback - float(np.dot(fallback, d_z)) * d_z
    d_a /= max(1e-12, float(np.linalg.norm(d_a)))

    d_b = np.cross(d_z, d_a)
    d_b /= max(1e-12, float(np.linalg.norm(d_b)))

    # Columns of R_cam_from_world are the world axes expressed in Blender camera coords
    # Choose horizontal ordering so world +X points roughly right (largest +X component)
    if abs(d_a[0]) >= abs(d_b[0]):
        d_x, d_y = d_a, d_b
    else:
        d_x, d_y = d_b, d_a
    if d_x[0] < 0:
        d_x = -d_x
    # Enforce right-handed frame: X x Y = Z  =>  Y = Z x X
    d_y = np.cross(d_z, d_x)
    d_y /= max(1e-12, float(np.linalg.norm(d_y)))

    R_cam_from_world = np.column_stack([d_x, d_y, d_z])
    R_world_from_cam = R_cam_from_world.T

    # Polar decomposition guarantee for strict SO(3)
    U, _, Vt = np.linalg.svd(R_world_from_cam)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R, residuals_deg


def rotation_matrix_to_euler_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    """Convert a 3x3 proper rotation matrix to intrinsic XYZ Euler angles (radians)."""
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(float(R[2, 1]), float(R[2, 2]))
        y = math.atan2(float(-R[2, 0]), sy)
        z = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        x = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        y = math.atan2(float(-R[2, 0]), sy)
        z = 0.0
    return (x, y, z)


def solve_photomatch(
    image: np.ndarray,
    backend: str = "AUTO",
    sensor_width_mm: float = 36.0,
    default_lens_mm: float = 35.0,
    min_length_ratio: float = 0.04,
    max_lines: int = 400,
    angle_thresh_deg: float = 2.5,
    max_iterations: int = 600,
    min_inliers: int = 3,
    seed: int = 42,
) -> PhotoMatchResult:
    """End-to-end VP PhotoMatch: detect lines -> RANSAC VPs -> focal length + rotation."""
    arr = np.asarray(image)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    cx, cy = 0.5 * w, 0.5 * h

    raw_segs, filt_segs, backend_used = detect_lines(
        arr,
        backend=backend,
        min_length_ratio=min_length_ratio,
        max_lines=max_lines,
    )

    warnings: List[str] = []
    if len(filt_segs) < 4:
        raise ValueError(
            f"Only {len(filt_segs)} line segments remained after filtering (raw: {len(raw_segs)}). "
            "Try lowering 'Min Line Length Ratio' or using a photo with clearer architectural lines."
        )

    vps = find_vanishing_points_ransac(
        filt_segs,
        image_width=w,
        image_height=h,
        principal_point=(cx, cy),
        max_vps=3,
        angle_thresh_deg=angle_thresh_deg,
        max_iterations=max_iterations,
        min_inliers=min_inliers,
        seed=seed,
    )
    if len(vps) < 2:
        warnings.append(
            f"Only {len(vps)} strong vanishing point(s) found; rotation estimate may be under-constrained."
        )

    focal_px, f_warns = _estimate_focal_from_orthogonal_vps(
        vps,
        image_width=w,
        image_height=h,
        default_lens_mm=default_lens_mm,
        sensor_width_mm=sensor_width_mm,
    )
    warnings.extend(f_warns)

    R_world_from_cam, residuals_deg = _orthonormalize_rotation_from_vps(vps, focal_px)
    euler_xyz = rotation_matrix_to_euler_xyz(R_world_from_cam)

    # Label each detected VP with its closest Blender world axis (X, Y, or Z)
    R_cam_from_world = R_world_from_cam.T
    R_cv_to_bl = np.diag([1.0, -1.0, -1.0])
    axis_names = ("X", "Y", "Z")
    vp_axis_labels: List[str] = []
    for vp in vps:
        ray_bl = R_cv_to_bl @ _vp_to_ray_cv(vp, focal_px)
        # Express ray in world coords and pick dominant axis
        ray_w = R_world_from_cam @ ray_bl
        dom = int(np.argmax(np.abs(ray_w)))
        vp_axis_labels.append(axis_names[dom])
    _ = R_cam_from_world

    lens_mm = focal_px * sensor_width_mm / float(w)
    hfov_deg = math.degrees(2.0 * math.atan(0.5 * w / focal_px))
    vfov_deg = math.degrees(2.0 * math.atan(0.5 * h / focal_px))

    # Confidence heuristic based on VP count, inlier ratio, and orthogonality residual
    total_inliers = sum(len(vp.inlier_indices) for vp in vps)
    inlier_ratio = min(1.0, total_inliers / max(1.0, float(len(filt_segs))))
    vp_factor = min(1.0, len(vps) / 3.0)
    ortho_err = float(np.mean(residuals_deg)) if residuals_deg else 15.0
    ortho_factor = math.exp(-ortho_err / 10.0)
    confidence = float(np.clip(0.35 * vp_factor + 0.35 * inlier_ratio + 0.30 * ortho_factor, 0.0, 1.0))

    return PhotoMatchResult(
        focal_px=focal_px,
        lens_mm=lens_mm,
        sensor_width_mm=sensor_width_mm,
        hfov_deg=hfov_deg,
        vfov_deg=vfov_deg,
        principal_point=(cx, cy),
        rotation_matrix_blender=R_world_from_cam,
        euler_xyz_rad=euler_xyz,
        image_width=w,
        image_height=h,
        backend_used=backend_used,
        num_lines_raw=len(raw_segs),
        num_lines_filtered=len(filt_segs),
        vanishing_points=vps,
        orthogonal_residuals_deg=residuals_deg,
        confidence=confidence,
        warnings=warnings,
        filtered_segments=filt_segs,
        vp_axis_labels=vp_axis_labels,
    )

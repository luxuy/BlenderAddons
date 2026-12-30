"""Live 3D Viewport GPU overlay for vanishing points, inlier lines, and horizon.

Draws in ``POST_PIXEL`` mode strictly inside the camera frame rectangle so
markers stay aligned even when the user zooms or pans the camera view.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

try:
    import blf  # type: ignore
    import bpy  # type: ignore
    import gpu  # type: ignore
    from bpy_extras.view3d_utils import location_3d_to_region_2d  # type: ignore
    from gpu_extras.batch import batch_for_shader  # type: ignore

    _HAS_BLENDER_GPU = True
except ImportError:  # pragma: no cover
    _HAS_BLENDER_GPU = False

# Module-level state for the active overlay
_draw_handle = None
_overlay_data: Optional[dict] = None

AXIS_COLORS = {
    "X": (1.0, 0.25, 0.25, 0.95),  # Red
    "Y": (0.25, 0.95, 0.35, 0.95),  # Green
    "Z": (0.28, 0.60, 1.0, 0.95),  # Blue
}
DEFAULT_VP_COLOR = (1.0, 0.65, 0.15, 0.95)
HORIZON_COLOR = (1.0, 0.90, 0.20, 0.90)
OUTLIER_COLOR = (0.75, 0.75, 0.75, 0.25)


def _get_uniform_color_shader():
    try:
        return gpu.shader.from_builtin("UNIFORM_COLOR")
    except Exception:
        return gpu.shader.from_builtin("2D_UNIFORM_COLOR")


def _draw_lines_2d(shader, coords: List[Tuple[float, float]], color, line_width: float = 1.5):
    if not coords:
        return
    gpu.state.line_width_set(line_width)
    batch = batch_for_shader(shader, "LINES", {"pos": coords})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_crosshair(shader, x: float, y: float, size: float, color, line_width: float = 2.5):
    coords = [
        (x - size, y),
        (x + size, y),
        (x, y - size),
        (x, y + size),
    ]
    _draw_lines_2d(shader, coords, color, line_width=line_width)

    # Small diamond around center
    d = size * 0.55
    diamond = [
        (x, y + d), (x + d, y),
        (x + d, y), (x, y - d),
        (x, y - d), (x - d, y),
        (x - d, y), (x, y + d),
    ]
    _draw_lines_2d(shader, diamond, color, line_width=max(1.2, line_width * 0.7))


def _camera_frame_screen_rect(context, cam_obj) -> Optional[Tuple[float, float, float, float]]:
    """Return ``(left, bottom, right, top)`` of the camera frame in region pixels."""
    region = context.region
    rv3d = context.region_data
    if region is None or rv3d is None or rv3d.view_perspective != "CAMERA":
        return None
    scene = context.scene
    if cam_obj is None or cam_obj.type != "CAMERA":
        return None

    # view_frame returns 4 local-space corners: TR, BR, BL, TL
    corners_local = cam_obj.data.view_frame(scene=scene)
    mw = cam_obj.matrix_world
    pts_2d = []
    for c in corners_local:
        p = location_3d_to_region_2d(region, rv3d, mw @ c)
        if p is None:
            return None
        pts_2d.append(p)

    xs = [float(p.x) for p in pts_2d]
    ys = [float(p.y) for p in pts_2d]
    left, right = min(xs), max(xs)
    bottom, top = min(ys), max(ys)
    if right - left < 4.0 or top - bottom < 4.0:
        return None
    return (left, bottom, right, top)


def _img_px_to_screen(u: float, v: float, w: float, h: float, rect: Tuple[float, float, float, float]):
    """Map image pixel ``(u, v)`` (top-left origin) to viewport region pixels."""
    left, bottom, right, top = rect
    sx = left + (u / w) * (right - left)
    sy = top - (v / h) * (top - bottom)
    return (sx, sy)


def _draw_callback():
    if _overlay_data is None:
        return
    context = bpy.context
    if context.scene is None or not context.scene.photomatch_settings.show_vp_overlay:
        return

    cam_name = _overlay_data.get("camera_name")
    cam_obj = bpy.data.objects.get(cam_name) if cam_name else context.scene.camera
    if cam_obj is None:
        return

    rect = _camera_frame_screen_rect(context, cam_obj)
    if rect is None:
        return

    left, bottom, right, top = rect
    w = float(_overlay_data["image_width"])
    h = float(_overlay_data["image_height"])
    cx, cy = 0.5 * w, 0.5 * h
    focal_px = float(_overlay_data["focal_px"])

    segments = _overlay_data["segments"]
    vps = _overlay_data["vps"]

    inlier_set = set()
    for vp in vps:
        inlier_set.update(vp["inliers"])

    gpu.state.blend_set("ALPHA")
    shader = _get_uniform_color_shader()

    # 1. Draw outlier line segments dimly for context
    outlier_coords: List[Tuple[float, float]] = []
    for i, (x1, y1, x2, y2) in enumerate(segments):
        if i not in inlier_set:
            outlier_coords.append(_img_px_to_screen(x1, y1, w, h, rect))
            outlier_coords.append(_img_px_to_screen(x2, y2, w, h, rect))
    _draw_lines_2d(shader, outlier_coords, OUTLIER_COLOR, line_width=1.0)

    # 2. Draw horizon line implied by the camera's world Z=0 plane
    # In Blender camera space, world +Z is column 2 of R_cam_from_world = R_world_from_cam.T
    try:
        R_world = np.array(cam_obj.matrix_world.to_3x3(), dtype=np.float64)
        z_world_in_cam = R_world.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        # Ray in Blender camera space: [u-cx, -(v-cy), -focal_px]
        # Horizon satisfies dot(ray, z_world_in_cam) = 0:
        #   zx * (u - cx) - zy * (v - cy) - zz * focal_px = 0
        zx, zy, zz = float(z_world_in_cam[0]), float(z_world_in_cam[1]), float(z_world_in_cam[2])
        if abs(zy) > 1e-4:
            u_l, u_r = 0.0, w
            v_l = cy + (zx * (u_l - cx) - zz * focal_px) / zy
            v_r = cy + (zx * (u_r - cx) - zz * focal_px) / zy
            p1 = _img_px_to_screen(u_l, v_l, w, h, rect)
            p2 = _img_px_to_screen(u_r, v_r, w, h, rect)
            _draw_lines_2d(shader, [p1, p2], HORIZON_COLOR, line_width=1.8)
            font_id = 0
            blf.size(font_id, 13)
            blf.color(font_id, *HORIZON_COLOR)
            hx = left + 10.0
            hy = min(max(bottom + 8.0, p1[1] + 5.0), top - 18.0)
            blf.position(font_id, hx, hy, 0)
            blf.draw(font_id, "Horizon")
    except Exception as exc:
        print(f"[Auto PhotoMatch] Horizon overlay error: {exc}")

    # 3. Draw color-coded VP inliers, convergence rays, and VP markers
    font_id = 0
    for vp in vps:
        label = vp["label"]
        color = AXIS_COLORS.get(label, DEFAULT_VP_COLOR)
        ray_color = (color[0], color[1], color[2], 0.22)

        seg_coords: List[Tuple[float, float]] = []
        ray_coords: List[Tuple[float, float]] = []
        vx, vy, vz = vp["homogeneous"]
        is_finite = abs(vz) > 1e-5
        vp_img_xy = (cx + vx / vz, cy + vy / vz) if is_finite else None
        vp_screen = (
            _img_px_to_screen(vp_img_xy[0], vp_img_xy[1], w, h, rect)
            if vp_img_xy is not None
            else None
        )

        # Sample up to 6 longest inliers for convergence rays to keep viewport clean
        inlier_indices = vp["inliers"]
        for k, idx in enumerate(inlier_indices):
            x1, y1, x2, y2 = segments[idx]
            p1 = _img_px_to_screen(x1, y1, w, h, rect)
            p2 = _img_px_to_screen(x2, y2, w, h, rect)
            seg_coords.extend([p1, p2])
            if vp_screen is not None and k < 6:
                mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
                dx = vp_screen[0] - mx
                dy = vp_screen[1] - my
                dist = math.hypot(dx, dy)
                if dist > 4.0:
                    ray_coords.extend([(mx, my), vp_screen])

        _draw_lines_2d(shader, ray_coords, ray_color, line_width=1.0)
        _draw_lines_2d(shader, seg_coords, color, line_width=2.4)

        # Draw VP marker inside frame or clamped to frame border if off-screen
        if vp_screen is not None:
            mx, my = vp_screen
            pad = 14.0
            off_screen = mx < left or mx > right or my < bottom or my > top
            dx_pos = min(max(mx, left + pad), right - pad)
            dy_pos = min(max(my, bottom + pad), top - pad)
            _draw_crosshair(shader, dx_pos, dy_pos, 10.0, color, line_width=2.2)

            blf.size(font_id, 14)
            blf.color(font_id, *color)
            txt = f"VP {label} ({len(inlier_indices)})" + (" ->" if off_screen else "")
            tx = min(max(dx_pos + 12.0, left + 6.0), right - 110.0)
            ty = min(max(dy_pos + 6.0, bottom + 6.0), top - 20.0)
            blf.position(font_id, tx, ty, 0)
            blf.draw(font_id, txt)

    gpu.state.line_width_set(1.0)
    gpu.state.blend_set("NONE")

    # 4. Small HUD summary at bottom-left of camera frame
    blf.size(font_id, 13)
    blf.color(font_id, 1.0, 1.0, 1.0, 0.90)
    blf.position(font_id, left + 8.0, bottom + 8.0, 0)
    blf.draw(font_id, f"PhotoMatch Overlay: {len(segments)} lines | {len(vps)} VPs")


def set_overlay_data(result, camera_name: str):
    """Store solved VP data and enable the viewport draw handler."""
    global _overlay_data
    _overlay_data = {
        "camera_name": camera_name,
        "image_width": int(result.image_width),
        "image_height": int(result.image_height),
        "focal_px": float(result.focal_px),
        "segments": [s.as_tuple() for s in result.filtered_segments],
        "vps": [
            {
                "label": result.vp_axis_labels[i] if i < len(result.vp_axis_labels) else f"#{i+1}",
                "homogeneous": [float(x) for x in vp.homogeneous],
                "inliers": list(vp.inlier_indices),
            }
            for i, vp in enumerate(result.vanishing_points)
        ],
    }
    ensure_handler_registered()
    tag_redraw_all_view3d()
    print(
        f"[Auto PhotoMatch] Overlay updated: {len(result.filtered_segments)} lines, "
        f"{len(result.vanishing_points)} VPs for camera '{camera_name}'"
    )


def clear_overlay_data():
    """Clear stored overlay markers and redraw viewports."""
    global _overlay_data
    _overlay_data = None
    tag_redraw_all_view3d()


def ensure_handler_registered():
    global _draw_handle
    if not _HAS_BLENDER_GPU:
        return
    if _draw_handle is None:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            _draw_callback, (), "WINDOW", "POST_PIXEL"
        )


def remove_handler():
    global _draw_handle, _overlay_data
    _overlay_data = None
    if not _HAS_BLENDER_GPU:
        return
    if _draw_handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        except Exception:
            pass
        _draw_handle = None


def tag_redraw_all_view3d():
    if not _HAS_BLENDER_GPU:
        return
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()

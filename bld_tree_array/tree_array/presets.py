import json
import os
import re
import shutil
import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty
from bpy.types import Operator

from . import brush_paint, card_library

PRESET_VERSION = 1

_enum_items_cache = []
_presets_cache = None
_presets_cache_mtime = None

# ---------------------------------------------------------------------------
# Built-in default presets (written to presets.json on first run)
# ---------------------------------------------------------------------------

def _default_presets_data():
    return {
        "version": PRESET_VERSION,
        "presets": {
            "树林": {
                "description": "自然疏密树林（高大乔木，随机旋转，泊松间距）",
                "mesh": {
                    "keep_mesh": True,
                    "uv_map_name": "",
                    "brush_value": 1.0,
                    "color_brush_rgb": [0.18, 0.42, 0.16],
                    "brush_feather": 0.5,
                    "brush_falloff": "SMOOTH",
                    "brush_opacity": 0.8,
                    "brush_radius": 2.5,
                    "preview_mask": False,
                    "items_index": 0,
                    "items": [
                        {
                            "enabled": True,
                            "source_type": "ELLIPSOID",
                            "mask_color": [0.22, 0.58, 0.24],
                            "trunk_ratio": 0.35,
                            "trunk_diameter_ratio": 0.2,
                            "canopy_tiers": 1,
                            "canopy_overlap": 0.35,
                            "shade_smooth": True,
                            "use_profile_curve": True,
                            "card_tint_strength": 0.0,
                            "card_tint_blend": "COLOR",
                            "mask_resolution": 1024,
                            "distribute_method": "POISSON",
                            "simple_count_x": 5,
                            "simple_count_y": 5,
                            "array_spacing_x": 3.0,
                            "array_spacing_y": 3.0,
                            "uv_count_u": 10,
                            "uv_count_v": 10,
                            "array_use_density_prob": False,
                            "density": 0.18,
                            "distance_min": 2.5,
                            "density_threshold": 0.02,
                            "scale_min": 2.0,
                            "scale_max": 5.5,
                            "scale_mode": "UNIFORM",
                            "width_scale": 1.5,
                            "rot_axis": "Z",
                            "rot_min": 0.0,
                            "rot_max": 360.0,
                            "random_rot_jitter": 25.0,
                            "card_lock_z": True,
                            "seed": 7,
                            "scale_curve": [[0.0, 0.25, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "rot_curve": [[0.0, 0.0, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "profile_curve": [
                                [0.0, 0.8, "AUTO"],
                                [0.3, 0.65, "AUTO"],
                                [0.7, 1.3, "AUTO"],
                                [1.0, 0.75, "AUTO"],
                            ],
                        },
                        {
                            "enabled": True,
                            "source_type": "CONE",
                            "mask_color": [0.14, 0.44, 0.22],
                            "trunk_ratio": 0.25,
                            "trunk_diameter_ratio": 0.18,
                            "canopy_tiers": 3,
                            "canopy_overlap": 0.4,
                            "shade_smooth": False,
                            "use_profile_curve": True,
                            "card_tint_strength": 0.0,
                            "card_tint_blend": "COLOR",
                            "mask_resolution": 1024,
                            "distribute_method": "POISSON",
                            "simple_count_x": 5,
                            "simple_count_y": 5,
                            "array_spacing_x": 3.0,
                            "array_spacing_y": 3.0,
                            "uv_count_u": 10,
                            "uv_count_v": 10,
                            "array_use_density_prob": False,
                            "density": 0.12,
                            "distance_min": 2.8,
                            "density_threshold": 0.02,
                            "scale_min": 2.5,
                            "scale_max": 6.0,
                            "scale_mode": "UNIFORM",
                            "width_scale": 1.5,
                            "rot_axis": "Z",
                            "rot_min": 0.0,
                            "rot_max": 360.0,
                            "random_rot_jitter": 20.0,
                            "card_lock_z": True,
                            "seed": 21,
                            "scale_curve": [[0.0, 0.3, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "rot_curve": [[0.0, 0.0, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "profile_curve": [[0.0, 1.15, "AUTO"], [1.0, 0.5, "AUTO"]],
                        },
                    ],
                },
                "curve": {
                    "distribution_mode": "LENGTH",
                    "count": 16,
                    "spacing": 3.5,
                    "height_min": 2.5,
                    "height_max": 6.0,
                    "scale_mode": "UNIFORM",
                    "width_scale": 2.5,
                    "random_rot_x": 0.0,
                    "random_rot_y": 0.0,
                    "random_rot_z": 360.0,
                    "card_lock_z": True,
                    "card_random_rot": 0.0,
                    "seed": 7,
                    "keep_curve": True,
                    "use_ellipsoid": True,
                    "ellipsoid_weight": 60.0,
                    "use_cone": True,
                    "cone_weight": 40.0,
                    "trunk_ratio": 0.32,
                    "trunk_diameter_ratio": 0.2,
                    "canopy_tiers": 2,
                    "canopy_overlap": 0.4,
                    "shade_smooth": True,
                    "height_curve": [[0.0, 0.35, "AUTO"], [0.5, 1.0, "AUTO"], [1.0, 0.35, "AUTO"]],
                    "tree_objects": [],
                },
            },
            "草地": {
                "description": "密集草地覆盖（低矮随机分布，起伏波浪高度）",
                "mesh": {
                    "keep_mesh": True,
                    "uv_map_name": "",
                    "brush_value": 1.0,
                    "color_brush_rgb": [0.24, 0.58, 0.16],
                    "brush_feather": 0.6,
                    "brush_falloff": "SMOOTH",
                    "brush_opacity": 0.85,
                    "brush_radius": 2.0,
                    "preview_mask": False,
                    "items_index": 0,
                    "items": [
                        {
                            "enabled": True,
                            "source_type": "ELLIPSOID",
                            "mask_color": [0.26, 0.68, 0.2],
                            "trunk_ratio": 0.0,
                            "trunk_diameter_ratio": 0.2,
                            "canopy_tiers": 1,
                            "canopy_overlap": 0.35,
                            "shade_smooth": False,
                            "use_profile_curve": False,
                            "card_tint_strength": 0.0,
                            "card_tint_blend": "COLOR",
                            "mask_resolution": 1024,
                            "distribute_method": "RANDOM",
                            "simple_count_x": 10,
                            "simple_count_y": 10,
                            "array_spacing_x": 0.5,
                            "array_spacing_y": 0.5,
                            "uv_count_u": 20,
                            "uv_count_v": 20,
                            "array_use_density_prob": True,
                            "density": 4.0,
                            "distance_min": 0.3,
                            "density_threshold": 0.02,
                            "scale_min": 0.25,
                            "scale_max": 0.7,
                            "scale_mode": "HEIGHT_ONLY",
                            "width_scale": 0.35,
                            "rot_axis": "Z",
                            "rot_min": 0.0,
                            "rot_max": 360.0,
                            "random_rot_jitter": 45.0,
                            "card_lock_z": True,
                            "seed": 11,
                            "scale_curve": [
                                [0.0, 0.25, "AUTO"],
                                [0.25, 0.95, "AUTO"],
                                [0.5, 0.3, "AUTO"],
                                [0.75, 0.95, "AUTO"],
                                [1.0, 0.3, "AUTO"],
                            ],
                            "rot_curve": [[0.0, 0.0, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "profile_curve": [[0.0, 1.1, "AUTO"], [1.0, 0.5, "AUTO"]],
                        },
                    ],
                },
                "curve": {
                    "distribution_mode": "LENGTH",
                    "count": 40,
                    "spacing": 0.6,
                    "height_min": 0.25,
                    "height_max": 0.75,
                    "scale_mode": "HEIGHT_ONLY",
                    "width_scale": 0.4,
                    "random_rot_x": 0.0,
                    "random_rot_y": 0.0,
                    "random_rot_z": 360.0,
                    "card_lock_z": True,
                    "card_random_rot": 0.0,
                    "seed": 11,
                    "keep_curve": True,
                    "use_ellipsoid": True,
                    "ellipsoid_weight": 100.0,
                    "use_cone": False,
                    "cone_weight": 0.0,
                    "trunk_ratio": 0.0,
                    "trunk_diameter_ratio": 0.2,
                    "canopy_tiers": 1,
                    "canopy_overlap": 0.35,
                    "shade_smooth": False,
                    "height_curve": [
                        [0.0, 0.35, "AUTO"],
                        [0.25, 0.95, "AUTO"],
                        [0.5, 0.35, "AUTO"],
                        [0.75, 0.95, "AUTO"],
                        [1.0, 0.35, "AUTO"],
                    ],
                    "tree_objects": [],
                },
            },
            "鲜花": {
                "description": "彩色鲜花花丛（双色小巧花簇，随机散落）",
                "mesh": {
                    "keep_mesh": True,
                    "uv_map_name": "",
                    "brush_value": 1.0,
                    "color_brush_rgb": [0.95, 0.38, 0.55],
                    "brush_feather": 0.55,
                    "brush_falloff": "GAUSS",
                    "brush_opacity": 0.8,
                    "brush_radius": 1.2,
                    "preview_mask": False,
                    "items_index": 0,
                    "items": [
                        {
                            "enabled": True,
                            "source_type": "ELLIPSOID",
                            "mask_color": [0.95, 0.38, 0.55],
                            "trunk_ratio": 0.45,
                            "trunk_diameter_ratio": 0.12,
                            "canopy_tiers": 1,
                            "canopy_overlap": 0.35,
                            "shade_smooth": True,
                            "use_profile_curve": False,
                            "card_tint_strength": 0.0,
                            "card_tint_blend": "COLOR",
                            "mask_resolution": 1024,
                            "distribute_method": "RANDOM",
                            "simple_count_x": 8,
                            "simple_count_y": 8,
                            "array_spacing_x": 0.6,
                            "array_spacing_y": 0.6,
                            "uv_count_u": 12,
                            "uv_count_v": 12,
                            "array_use_density_prob": True,
                            "density": 2.5,
                            "distance_min": 0.35,
                            "density_threshold": 0.05,
                            "scale_min": 0.25,
                            "scale_max": 0.55,
                            "scale_mode": "UNIFORM",
                            "width_scale": 1.0,
                            "rot_axis": "Z",
                            "rot_min": 0.0,
                            "rot_max": 360.0,
                            "random_rot_jitter": 30.0,
                            "card_lock_z": True,
                            "seed": 31,
                            "scale_curve": [[0.0, 0.35, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "rot_curve": [[0.0, 0.0, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "profile_curve": [[0.0, 1.0, "AUTO"], [1.0, 1.0, "AUTO"]],
                        },
                        {
                            "enabled": True,
                            "source_type": "ELLIPSOID",
                            "mask_color": [0.98, 0.82, 0.18],
                            "trunk_ratio": 0.5,
                            "trunk_diameter_ratio": 0.1,
                            "canopy_tiers": 1,
                            "canopy_overlap": 0.35,
                            "shade_smooth": True,
                            "use_profile_curve": False,
                            "card_tint_strength": 0.0,
                            "card_tint_blend": "COLOR",
                            "mask_resolution": 1024,
                            "distribute_method": "RANDOM",
                            "simple_count_x": 8,
                            "simple_count_y": 8,
                            "array_spacing_x": 0.6,
                            "array_spacing_y": 0.6,
                            "uv_count_u": 12,
                            "uv_count_v": 12,
                            "array_use_density_prob": True,
                            "density": 2.0,
                            "distance_min": 0.35,
                            "density_threshold": 0.05,
                            "scale_min": 0.2,
                            "scale_max": 0.45,
                            "scale_mode": "UNIFORM",
                            "width_scale": 1.0,
                            "rot_axis": "Z",
                            "rot_min": 0.0,
                            "rot_max": 360.0,
                            "random_rot_jitter": 40.0,
                            "card_lock_z": True,
                            "seed": 47,
                            "scale_curve": [[0.0, 0.4, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "rot_curve": [[0.0, 0.0, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "profile_curve": [[0.0, 1.0, "AUTO"], [1.0, 1.0, "AUTO"]],
                        },
                    ],
                },
                "curve": {
                    "distribution_mode": "LENGTH",
                    "count": 30,
                    "spacing": 0.8,
                    "height_min": 0.25,
                    "height_max": 0.55,
                    "scale_mode": "UNIFORM",
                    "width_scale": 1.0,
                    "random_rot_x": 0.0,
                    "random_rot_y": 0.0,
                    "random_rot_z": 360.0,
                    "card_lock_z": True,
                    "card_random_rot": 15.0,
                    "seed": 31,
                    "keep_curve": True,
                    "use_ellipsoid": True,
                    "ellipsoid_weight": 100.0,
                    "use_cone": False,
                    "cone_weight": 0.0,
                    "trunk_ratio": 0.45,
                    "trunk_diameter_ratio": 0.12,
                    "canopy_tiers": 1,
                    "canopy_overlap": 0.35,
                    "shade_smooth": True,
                    "height_curve": [[0.0, 0.45, "AUTO"], [0.5, 0.95, "AUTO"], [1.0, 0.45, "AUTO"]],
                    "tree_objects": [],
                },
            },
            "灌木": {
                "description": "低矮圆润灌木丛（泊松盘间距，平滑着色）",
                "mesh": {
                    "keep_mesh": True,
                    "uv_map_name": "",
                    "brush_value": 1.0,
                    "color_brush_rgb": [0.22, 0.46, 0.18],
                    "brush_feather": 0.5,
                    "brush_falloff": "SMOOTH",
                    "brush_opacity": 0.8,
                    "brush_radius": 1.5,
                    "preview_mask": False,
                    "items_index": 0,
                    "items": [
                        {
                            "enabled": True,
                            "source_type": "ELLIPSOID",
                            "mask_color": [0.22, 0.46, 0.18],
                            "trunk_ratio": 0.05,
                            "trunk_diameter_ratio": 0.25,
                            "canopy_tiers": 1,
                            "canopy_overlap": 0.35,
                            "shade_smooth": True,
                            "use_profile_curve": False,
                            "card_tint_strength": 0.0,
                            "card_tint_blend": "COLOR",
                            "mask_resolution": 1024,
                            "distribute_method": "POISSON",
                            "simple_count_x": 6,
                            "simple_count_y": 6,
                            "array_spacing_x": 1.5,
                            "array_spacing_y": 1.5,
                            "uv_count_u": 10,
                            "uv_count_v": 10,
                            "array_use_density_prob": False,
                            "density": 0.8,
                            "distance_min": 1.1,
                            "density_threshold": 0.02,
                            "scale_min": 0.6,
                            "scale_max": 1.4,
                            "scale_mode": "UNIFORM",
                            "width_scale": 1.5,
                            "rot_axis": "Z",
                            "rot_min": 0.0,
                            "rot_max": 360.0,
                            "random_rot_jitter": 20.0,
                            "card_lock_z": True,
                            "seed": 19,
                            "scale_curve": [[0.0, 0.3, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "rot_curve": [[0.0, 0.0, "AUTO"], [1.0, 1.0, "AUTO"]],
                            "profile_curve": [[0.0, 1.1, "AUTO"], [1.0, 0.65, "AUTO"]],
                        },
                    ],
                },
                "curve": {
                    "distribution_mode": "LENGTH",
                    "count": 18,
                    "spacing": 1.5,
                    "height_min": 0.6,
                    "height_max": 1.3,
                    "scale_mode": "UNIFORM",
                    "width_scale": 1.5,
                    "random_rot_x": 0.0,
                    "random_rot_y": 0.0,
                    "random_rot_z": 360.0,
                    "card_lock_z": True,
                    "card_random_rot": 0.0,
                    "seed": 19,
                    "keep_curve": True,
                    "use_ellipsoid": True,
                    "ellipsoid_weight": 100.0,
                    "use_cone": False,
                    "cone_weight": 0.0,
                    "trunk_ratio": 0.05,
                    "trunk_diameter_ratio": 0.25,
                    "canopy_tiers": 1,
                    "canopy_overlap": 0.35,
                    "shade_smooth": True,
                    "height_curve": [[0.0, 0.4, "AUTO"], [0.5, 1.0, "AUTO"], [1.0, 0.4, "AUTO"]],
                    "tree_objects": [],
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def get_presets_file_path():
    """Return the path to presets.json (addon folder first, user config fallback if not writable)."""
    addon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets.json")
    if os.path.isfile(addon_path):
        return addon_path
    try:
        os.makedirs(os.path.dirname(addon_path), exist_ok=True)
        with open(addon_path, "a", encoding="utf-8"):
            pass
        return addon_path
    except OSError:
        cfg_dir = bpy.utils.user_resource('CONFIG', path="tree_array", create=True)
        return os.path.join(cfg_dir, "presets.json")


def load_presets_data(force=False):
    global _presets_cache, _presets_cache_mtime
    path = get_presets_file_path()

    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        data = _default_presets_data()
        save_presets_data(data)
        return data

    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None

    if not force and _presets_cache is not None and _presets_cache_mtime == mtime:
        return _presets_cache

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("presets"), dict) or not data["presets"]:
            data = _default_presets_data()
            save_presets_data(data)
    except Exception:
        data = _default_presets_data()
        save_presets_data(data)

    _presets_cache = data
    _presets_cache_mtime = mtime
    return data


def save_presets_data(data):
    global _presets_cache, _presets_cache_mtime
    path = get_presets_file_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    _presets_cache = data
    try:
        _presets_cache_mtime = os.path.getmtime(path)
    except OSError:
        _presets_cache_mtime = None


def _get_preset_enum_items(self, context):
    global _enum_items_cache
    data = load_presets_data()
    presets = data.get("presets", {})
    items = []
    for name, payload in presets.items():
        desc = ""
        if isinstance(payload, dict):
            desc = str(payload.get("description", "") or "")
        items.append((name, name, desc or f"Preset: {name}"))
    if not items:
        items.append(("__NONE__", "(无预设)", ""))
    _enum_items_cache = items
    return _enum_items_cache


# ---------------------------------------------------------------------------
# Curve Serialization Helpers
# ---------------------------------------------------------------------------

def _serialize_float_curve(node):
    """Serialize a ShaderNodeFloatCurve including points, handles, clip bounds, and extend mode."""
    if node is None:
        return None
    mapping = node.mapping
    curve = mapping.curves[0]
    pts = [
        [round(float(p.location[0]), 5), round(float(p.location[1]), 5), str(p.handle_type)]
        for p in curve.points
    ]
    return {
        "points": pts,
        "use_clip": bool(mapping.use_clip),
        "clip_min_x": float(mapping.clip_min_x),
        "clip_max_x": float(mapping.clip_max_x),
        "clip_min_y": float(mapping.clip_min_y),
        "clip_max_y": float(mapping.clip_max_y),
        "extend": str(getattr(curve, "extend", "HORIZONTAL")),
    }


def _apply_float_curve(node, data):
    """Restore a ShaderNodeFloatCurve from either full dict format or legacy point-list format."""
    if node is None or not data:
        return
    mapping = node.mapping
    curve = mapping.curves[0]

    if isinstance(data, dict):
        pts = data.get("points") or []
        if "use_clip" in data:
            mapping.use_clip = bool(data["use_clip"])
        if "clip_min_x" in data:
            mapping.clip_min_x = float(data["clip_min_x"])
        if "clip_max_x" in data:
            mapping.clip_max_x = float(data["clip_max_x"])
        if "clip_min_y" in data:
            mapping.clip_min_y = float(data["clip_min_y"])
        if "clip_max_y" in data:
            mapping.clip_max_y = float(data["clip_max_y"])
        if "extend" in data and hasattr(curve, "extend"):
            try:
                curve.extend = str(data["extend"])
            except Exception:
                pass
    else:
        pts = data

    if len(pts) < 2:
        mapping.update()
        return

    points = curve.points
    while len(points) > 2:
        points.remove(points[-1])

    def _safe_handle(ht):
        return ht if ht in {'AUTO', 'AUTO_CLAMPED', 'VECTOR'} else 'AUTO'

    # Sort by X to guarantee deterministic order after restoring endpoints
    sorted_pts = sorted(pts, key=lambda p: float(p[0]))
    points[0].location = (float(sorted_pts[0][0]), float(sorted_pts[0][1]))
    points[0].handle_type = _safe_handle(sorted_pts[0][2] if len(sorted_pts[0]) > 2 else 'AUTO')
    points[1].location = (float(sorted_pts[-1][0]), float(sorted_pts[-1][1]))
    points[1].handle_type = _safe_handle(sorted_pts[-1][2] if len(sorted_pts[-1]) > 2 else 'AUTO')
    for pt in sorted_pts[1:-1]:
        p = points.new(float(pt[0]), float(pt[1]))
        p.handle_type = _safe_handle(pt[2] if len(pt) > 2 else 'AUTO')
    mapping.update()


def _image_to_ref(img):
    if img is None:
        return "", ""
    path = bpy.path.abspath(img.filepath) if img.filepath else ""
    return path, img.name


def _resolve_image(path, name):
    if path and os.path.isfile(path):
        img = card_library.load_library_image(path)
        if img is not None:
            return img
    if name:
        return bpy.data.images.get(name)
    return None


def _sanitize_preset_dirname(name):
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name or "")).strip(" .")
    return safe or "preset"


def _get_preset_maps_root():
    return os.path.join(os.path.dirname(get_presets_file_path()), "preset_maps")


def _get_preset_maps_dir(preset_name):
    return os.path.join(_get_preset_maps_root(), _sanitize_preset_dirname(preset_name))


def _export_image_to_preset_png(img, out_path, is_mask=False):
    """Save a Blender image's raw pixels to a PNG without view-transform distortion."""
    if img is None:
        return ""
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return ""

    tmp = None
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)

        tmp = bpy.data.images.new(
            name="_ta_tmp_preset_export",
            width=w,
            height=h,
            alpha=False,
            float_buffer=False,
        )
        tmp.colorspace_settings.name = 'Non-Color' if is_mask else 'sRGB'
        tmp.pixels.foreach_set(buf)
        tmp.filepath_raw = out_path
        tmp.file_format = 'PNG'
        tmp.save()

        base_dir = os.path.dirname(get_presets_file_path())
        return os.path.relpath(out_path, base_dir).replace("\\", "/")
    except Exception:
        return ""
    finally:
        if tmp is not None:
            try:
                bpy.data.images.remove(tmp)
            except Exception:
                pass


def _load_preset_png_as_copy(rel_path, target_name, is_mask=False):
    """Load a saved preset PNG into a fresh editable in-memory image copy."""
    if not rel_path:
        return None
    base_dir = os.path.dirname(get_presets_file_path())
    abs_path = os.path.normpath(os.path.join(base_dir, rel_path))
    if not os.path.isfile(abs_path):
        return None

    src = None
    try:
        src = bpy.data.images.load(abs_path, check_existing=False)
        src.colorspace_settings.name = 'Non-Color' if is_mask else 'sRGB'
        w, h = int(src.size[0]), int(src.size[1])
        if w <= 0 or h <= 0:
            return None
        buf = np.empty(w * h * 4, dtype=np.float32)
        src.pixels.foreach_get(buf)

        dst = bpy.data.images.new(
            name=target_name,
            width=w,
            height=h,
            alpha=False,
            float_buffer=False,
        )
        dst.colorspace_settings.name = 'Non-Color' if is_mask else 'sRGB'
        dst.pixels.foreach_set(buf)
        dst.pack()
        dst.update()
        return dst
    except Exception:
        return None
    finally:
        if src is not None:
            try:
                bpy.data.images.remove(src)
            except Exception:
                pass


def _remove_preset_maps_dir(preset_name):
    maps_dir = _get_preset_maps_dir(preset_name)
    if os.path.isdir(maps_dir):
        try:
            shutil.rmtree(maps_dir)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Serialize / Apply Curve Mode Settings
# ---------------------------------------------------------------------------

def serialize_curve_settings(obj):
    from . import get_height_curve_node
    s = obj.tree_array
    objs_data = []
    for it in s.tree_objects:
        img_path, img_name = _image_to_ref(it.image)
        objs_data.append({
            "source_type": it.source_type,
            "weight": float(it.weight),
            "obj_name": it.obj.name if it.obj else "",
            "image_path": img_path,
            "image_name": img_name,
        })
    return {
        "distribution_mode": s.distribution_mode,
        "count": int(s.count),
        "spacing": float(s.spacing),
        "height_min": float(s.height_min),
        "height_max": float(s.height_max),
        "scale_mode": s.scale_mode,
        "width_scale": float(s.width_scale),
        "random_rot_x": float(s.random_rot_x),
        "random_rot_y": float(s.random_rot_y),
        "random_rot_z": float(s.random_rot_z),
        "card_lock_z": bool(s.card_lock_z),
        "card_random_rot": float(s.card_random_rot),
        "seed": int(s.seed),
        "keep_curve": bool(s.keep_curve),
        "use_ellipsoid": bool(s.use_ellipsoid),
        "ellipsoid_weight": float(s.ellipsoid_weight),
        "use_cone": bool(s.use_cone),
        "cone_weight": float(s.cone_weight),
        "trunk_ratio": float(s.trunk_ratio),
        "trunk_diameter_ratio": float(s.trunk_diameter_ratio),
        "canopy_tiers": int(s.canopy_tiers),
        "canopy_overlap": float(s.canopy_overlap),
        "shade_smooth": bool(s.shade_smooth),
        "height_curve": _serialize_float_curve(get_height_curve_node(obj)),
        "tree_objects": objs_data,
    }


def apply_curve_settings(obj, data):
    from . import get_height_curve_node, get_tree_array_modifier, sync_node_tree
    if get_tree_array_modifier(obj) is None:
        bpy.ops.tree_array.add_modifier()
    s = obj.tree_array
    scalar_keys = (
        "distribution_mode", "count", "spacing", "height_min", "height_max",
        "scale_mode", "width_scale", "random_rot_x", "random_rot_y", "random_rot_z",
        "card_lock_z", "card_random_rot", "seed", "keep_curve", "use_ellipsoid",
        "ellipsoid_weight", "use_cone", "cone_weight", "trunk_ratio",
        "trunk_diameter_ratio", "canopy_tiers", "canopy_overlap", "shade_smooth",
    )
    for key in scalar_keys:
        if key in data:
            try:
                setattr(s, key, data[key])
            except Exception:
                pass

    if "tree_objects" in data and isinstance(data["tree_objects"], list):
        s.tree_objects.clear()
        for entry in data["tree_objects"]:
            it = s.tree_objects.add()
            it.source_type = entry.get("source_type", "OBJECT")
            it.weight = float(entry.get("weight", 100.0))
            obj_name = entry.get("obj_name", "")
            if obj_name:
                it.obj = bpy.data.objects.get(obj_name)
            it.image = _resolve_image(entry.get("image_path", ""), entry.get("image_name", ""))
        s.tree_objects_index = max(0, len(s.tree_objects) - 1) if s.tree_objects else 0

    sync_node_tree(obj)
    if data.get("height_curve"):
        _apply_float_curve(get_height_curve_node(obj), data["height_curve"])
        node = get_height_curve_node(obj)
        if node is not None:
            node.id_data.update_tag()
    obj.update_tag()


# ---------------------------------------------------------------------------
# Serialize / Apply Mesh Mode Settings
# ---------------------------------------------------------------------------

_MESH_ITEM_SCALAR_KEYS = (
    "enabled", "source_type", "trunk_ratio", "trunk_diameter_ratio",
    "canopy_tiers", "canopy_overlap", "shade_smooth", "use_profile_curve",
    "card_tint_strength", "card_tint_blend", "mask_resolution",
    "distribute_method", "simple_count_x", "simple_count_y",
    "array_spacing_x", "array_spacing_y", "uv_count_u", "uv_count_v",
    "array_use_density_prob", "density", "distance_min", "density_threshold",
    "scale_min", "scale_max", "scale_mode", "width_scale", "rot_axis",
    "rot_min", "rot_max", "random_rot_jitter", "card_lock_z", "seed",
)


def serialize_mesh_settings(obj, preset_name=None):
    from . import mesh_scatter
    s = obj.tree_array_mesh
    items_data = []
    maps_dir = _get_preset_maps_dir(preset_name) if preset_name else None
    written_files = set()

    for idx, it in enumerate(s.items):
        d = {}
        for key in _MESH_ITEM_SCALAR_KEYS:
            d[key] = getattr(it, key)
        d["mask_color"] = [round(float(c), 4) for c in it.mask_color]
        d["obj_name"] = it.obj.name if it.obj else ""
        img_path, img_name = _image_to_ref(it.image)
        d["image_path"] = img_path
        d["image_name"] = img_name
        cimg_path, cimg_name = _image_to_ref(it.color_image)
        d["color_image_path"] = cimg_path
        d["color_image_name"] = cimg_name
        mimg_path, mimg_name = _image_to_ref(it.mask_image)
        d["mask_image_path"] = mimg_path
        d["mask_image_name"] = mimg_name

        # Export grayscale mask & color map as PNG files alongside presets.json
        if maps_dir is not None:
            if it.mask_image is not None:
                m_fname = f"item_{idx}_mask.png"
                m_rel = _export_image_to_preset_png(
                    it.mask_image, os.path.join(maps_dir, m_fname), is_mask=True
                )
                if m_rel:
                    d["mask_image_preset_file"] = m_rel
                    written_files.add(m_fname)
            if it.color_image is not None:
                c_fname = f"item_{idx}_color.png"
                c_rel = _export_image_to_preset_png(
                    it.color_image, os.path.join(maps_dir, c_fname), is_mask=False
                )
                if c_rel:
                    d["color_image_preset_file"] = c_rel
                    written_files.add(c_fname)
            if it.image is not None and (not img_path or not os.path.isfile(img_path)):
                card_fname = f"item_{idx}_card.png"
                card_rel = _export_image_to_preset_png(
                    it.image, os.path.join(maps_dir, card_fname), is_mask=False
                )
                if card_rel:
                    d["image_preset_file"] = card_rel
                    written_files.add(card_fname)

        d["scale_curve"] = _serialize_float_curve(mesh_scatter.get_item_curve_node(obj, it, 'SCALE'))
        d["rot_curve"] = _serialize_float_curve(mesh_scatter.get_item_curve_node(obj, it, 'ROT'))
        d["profile_curve"] = _serialize_float_curve(mesh_scatter.get_item_curve_node(obj, it, 'PROFILE'))
        items_data.append(d)

    # Clean up stale PNGs left behind when overwriting a preset with fewer items
    if maps_dir is not None and os.path.isdir(maps_dir):
        for fname in os.listdir(maps_dir):
            if fname.lower().endswith(".png") and fname not in written_files:
                try:
                    os.remove(os.path.join(maps_dir, fname))
                except Exception:
                    pass

    return {
        "keep_mesh": bool(s.keep_mesh),
        "uv_map_name": s.uv_map_name,
        "brush_value": float(s.brush_value),
        "color_brush_rgb": [round(float(c), 4) for c in s.color_brush_rgb],
        "brush_feather": float(s.brush_feather),
        "brush_falloff": s.brush_falloff,
        "brush_opacity": float(s.brush_opacity),
        "brush_radius": float(s.brush_radius),
        "preview_mask": bool(s.preview_mask),
        "items_index": int(s.items_index),
        "items": items_data,
    }


def apply_mesh_settings(obj, data):
    from . import mesh_scatter
    if mesh_scatter.get_mesh_scatter_modifier(obj) is None:
        bpy.ops.tree_array.add_mesh_modifier()

    s = obj.tree_array_mesh
    for key in (
        "keep_mesh", "uv_map_name", "brush_value", "brush_feather",
        "brush_falloff", "brush_opacity", "brush_radius", "preview_mask",
    ):
        if key in data:
            try:
                setattr(s, key, data[key])
            except Exception:
                pass
    if "color_brush_rgb" in data and len(data["color_brush_rgb"]) == 3:
        s.color_brush_rgb = tuple(float(c) for c in data["color_brush_rgb"])

    brush_paint.ensure_mesh_uv_map(obj, s.uv_map_name)

    items_data = data.get("items")
    if isinstance(items_data, list):
        # Preserve existing mask image if user only wants to swap parameters?
        # Here we rebuild items to match the preset faithfully while reusing valid images.
        s.items.clear()
        saved_curves = []
        for entry in items_data:
            it = s.items.add()
            item_id = f"m{s.next_item_id}"
            s.next_item_id += 1
            it.item_id = item_id
            for key in _MESH_ITEM_SCALAR_KEYS:
                if key in entry:
                    try:
                        setattr(it, key, entry[key])
                    except Exception:
                        pass
            if "mask_color" in entry and len(entry["mask_color"]) == 3:
                it.mask_color = tuple(float(c) for c in entry["mask_color"])
            obj_name = entry.get("obj_name", "")
            if obj_name:
                it.obj = bpy.data.objects.get(obj_name)
            card_img = _resolve_image(entry.get("image_path", ""), entry.get("image_name", ""))
            if card_img is None and entry.get("image_preset_file"):
                card_img = _load_preset_png_as_copy(
                    entry.get("image_preset_file", ""),
                    entry.get("image_name") or f"TA_Card_{obj.name}_{item_id}",
                    is_mask=False,
                )
            it.image = card_img

            color_img = _load_preset_png_as_copy(
                entry.get("color_image_preset_file", ""),
                f"TA_Color_{obj.name}_{item_id}",
                is_mask=False,
            )
            if color_img is None:
                color_img = _resolve_image(entry.get("color_image_path", ""), entry.get("color_image_name", ""))
            it.color_image = color_img

            mask_img = _load_preset_png_as_copy(
                entry.get("mask_image_preset_file", ""),
                f"TA_Mask_{obj.name}_{item_id}",
                is_mask=True,
            )
            if mask_img is None:
                mask_img = _resolve_image(entry.get("mask_image_path", ""), entry.get("mask_image_name", ""))
            if mask_img is None:
                mask_name = f"TA_Mask_{obj.name}_{item_id}"
                mask_img = brush_paint.create_grayscale_mask_image(
                    mask_name,
                    size=it.mask_resolution,
                    fill_value=0.65,
                )
            it.mask_image = mask_img
            saved_curves.append((
                it,
                entry.get("scale_curve"),
                entry.get("rot_curve"),
                entry.get("profile_curve"),
            ))

        idx = int(data.get("items_index", 0))
        s.items_index = max(0, min(idx, len(s.items) - 1)) if s.items else 0

        mesh_scatter.sync_mesh_node_tree(obj)
        has_profile_curve = False
        for it, sc, rc, pc in saved_curves:
            if sc:
                _apply_float_curve(mesh_scatter.get_item_curve_node(obj, it, 'SCALE'), sc)
            if rc:
                _apply_float_curve(mesh_scatter.get_item_curve_node(obj, it, 'ROT'), rc)
            if pc:
                _apply_float_curve(mesh_scatter.get_item_curve_node(obj, it, 'PROFILE'), pc)
                has_profile_curve = True
        # Re-sync after restoring ProfileCurve so cloned taper nodes in card_library
        # pick up the exact restored curve shape instead of default points.
        if has_profile_curve:
            mesh_scatter.sync_mesh_node_tree(obj)
        ng = mesh_scatter.get_mesh_node_tree(obj)
        if ng is not None:
            ng.update_tag()
        if s.preview_mask and 0 <= s.items_index < len(s.items):
            active_it = s.items[s.items_index]
            brush_paint.set_mask_preview_material(obj, active_it.mask_image, True, tint_color=active_it.mask_color)
        elif not s.preview_mask:
            brush_paint.set_mask_preview_material(obj, None, False)
    else:
        mesh_scatter.sync_mesh_node_tree(obj)

    obj.update_tag()


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class TREEARRAY_OT_preset_apply(Operator):
    bl_idname = "tree_array.preset_apply"
    bl_label = "应用预设"
    bl_description = "Load and apply the selected JSON preset to the active object"
    bl_options = {'REGISTER', 'UNDO'}

    preset_name: StringProperty(default="")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type in {'CURVE', 'MESH'}

    def execute(self, context):
        obj = context.active_object
        name = self.preset_name or getattr(context.scene, "tree_array_preset", "")
        if not name or name == "__NONE__":
            self.report({'WARNING'}, "请选择有效的预设")
            return {'CANCELLED'}
        data = load_presets_data()
        preset = data.get("presets", {}).get(name)
        if not isinstance(preset, dict):
            self.report({'WARNING'}, f"未找到预设: {name}")
            return {'CANCELLED'}

        if obj.type == 'CURVE':
            curve_data = preset.get("curve")
            if not isinstance(curve_data, dict):
                self.report({'WARNING'}, f"预设 '{name}' 不包含曲线模式配置")
                return {'CANCELLED'}
            apply_curve_settings(obj, curve_data)
        else:
            mesh_data = preset.get("mesh")
            if not isinstance(mesh_data, dict):
                self.report({'WARNING'}, f"预设 '{name}' 不包含网格模式配置")
                return {'CANCELLED'}
            apply_mesh_settings(obj, mesh_data)

        self.report({'INFO'}, f"已应用预设: {name}")
        return {'FINISHED'}


class TREEARRAY_OT_preset_save(Operator):
    bl_idname = "tree_array.preset_save"
    bl_label = "覆盖保存预设"
    bl_description = "Overwrite the selected preset with all current settings (saves to presets.json)"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type in {'CURVE', 'MESH'}

    def execute(self, context):
        obj = context.active_object
        name = getattr(context.scene, "tree_array_preset", "")
        if not name or name == "__NONE__":
            self.report({'WARNING'}, "请先选择一个预设或点击 + 新建")
            return {'CANCELLED'}

        data = load_presets_data()
        presets = data.setdefault("presets", {})
        entry = presets.setdefault(name, {"description": ""})
        if obj.type == 'CURVE':
            entry["curve"] = serialize_curve_settings(obj)
        else:
            entry["mesh"] = serialize_mesh_settings(obj, preset_name=name)
        save_presets_data(data)
        self.report({'INFO'}, f"已更新预设: {name}")
        return {'FINISHED'}


class TREEARRAY_OT_preset_add(Operator):
    bl_idname = "tree_array.preset_add"
    bl_label = "新建预设"
    bl_description = "Save current settings as a new named preset in presets.json"

    name: StringProperty(name="预设名称", default="新预设")
    description: StringProperty(name="说明", default="")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type in {'CURVE', 'MESH'}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=300)

    def execute(self, context):
        name = (self.name or "").strip()
        if not name:
            self.report({'WARNING'}, "预设名称不能为空")
            return {'CANCELLED'}

        obj = context.active_object
        data = load_presets_data()
        presets = data.setdefault("presets", {})
        entry = presets.get(name, {})
        if not isinstance(entry, dict):
            entry = {}
        if self.description:
            entry["description"] = self.description
        elif "description" not in entry:
            entry["description"] = ""

        if obj.type == 'CURVE':
            entry["curve"] = serialize_curve_settings(obj)
        else:
            entry["mesh"] = serialize_mesh_settings(obj, preset_name=name)

        presets[name] = entry
        save_presets_data(data)
        # Refresh enum cache before assigning scene property
        _get_preset_enum_items(None, context)
        context.scene.tree_array_preset = name
        self.report({'INFO'}, f"已新增预设: {name}")
        return {'FINISHED'}


class TREEARRAY_OT_preset_delete(Operator):
    bl_idname = "tree_array.preset_delete"
    bl_label = "删除预设"
    bl_description = "Delete the currently selected preset from presets.json"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        name = getattr(context.scene, "tree_array_preset", "")
        if not name or name == "__NONE__":
            return {'CANCELLED'}
        data = load_presets_data()
        presets = data.get("presets", {})
        if name not in presets:
            return {'CANCELLED'}
        del presets[name]
        _remove_preset_maps_dir(name)
        save_presets_data(data)
        items = _get_preset_enum_items(None, context)
        context.scene.tree_array_preset = items[0][0]
        self.report({'INFO'}, f"已删除预设: {name}")
        return {'FINISHED'}


class TREEARRAY_OT_preset_open_file(Operator):
    bl_idname = "tree_array.preset_open_file"
    bl_label = "打开预设 JSON 文件"
    bl_description = "Open presets.json in the default editor / file explorer"

    def execute(self, context):
        path = get_presets_file_path()
        if not os.path.isfile(path):
            save_presets_data(load_presets_data(force=True))
        try:
            if os.name == "nt":
                os.startfile(path)
            else:
                import subprocess
                subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            self.report({'WARNING'}, f"无法打开配置文件: {exc}")
            return {'CANCELLED'}
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# UI Helper
# ---------------------------------------------------------------------------

def draw_preset_bar(layout, context):
    """Draw the preset dropdown + one-click apply/save/add/delete/open row at the top of the panel."""
    scene = context.scene
    row = layout.row(align=True)
    row.prop(scene, "tree_array_preset", text="预设")
    row.operator("tree_array.preset_apply", text="", icon='CHECKMARK')
    row.operator("tree_array.preset_save", text="", icon='FILE_TICK')
    row.operator("tree_array.preset_add", text="", icon='ADD')
    row.operator("tree_array.preset_delete", text="", icon='TRASH')
    row.operator("tree_array.preset_open_file", text="", icon='TEXT')


CLASSES = (
    TREEARRAY_OT_preset_apply,
    TREEARRAY_OT_preset_save,
    TREEARRAY_OT_preset_add,
    TREEARRAY_OT_preset_delete,
    TREEARRAY_OT_preset_open_file,
)


def register():
    load_presets_data()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.tree_array_preset = EnumProperty(
        name="预设配置",
        description="Select a saved JSON preset (鲜花, 草地, 树林, 灌木, etc.)",
        items=_get_preset_enum_items,
    )


def unregister():
    if hasattr(bpy.types.Scene, "tree_array_preset"):
        del bpy.types.Scene.tree_array_preset
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

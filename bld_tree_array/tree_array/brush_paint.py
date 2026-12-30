import math
import numpy as np
import bpy
import gpu
from bpy.props import FloatProperty, IntProperty, StringProperty
from bpy.types import Operator
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

MASK_PREVIEW_PREFIX = "TA_MaskPreview_"


# ---------------------------------------------------------------------------
# Pure NumPy Brush Math (testable headlessly)
# ---------------------------------------------------------------------------

def compute_brush_dab_alpha(
    width,
    height,
    u,
    v,
    radius_uv_x,
    radius_uv_y=None,
    feather=0.5,
    opacity=1.0,
    falloff_type='SMOOTH',
):
    """Compute (x0, x1, y0, y1, alpha_2d) for a single feathered brush dab."""
    if radius_uv_y is None:
        radius_uv_y = radius_uv_x
    rx = max(float(radius_uv_x) * width, 0.5)
    ry = max(float(radius_uv_y) * height, 0.5)

    cx = float(u) * width
    cy = float(v) * height

    x0 = max(0, int(math.floor(cx - rx)))
    x1 = min(width, int(math.ceil(cx + rx)) + 1)
    y0 = max(0, int(math.floor(cy - ry)))
    y1 = min(height, int(math.ceil(cy + ry)) + 1)
    if x0 >= x1 or y0 >= y1:
        return None

    xs = (np.arange(x0, x1, dtype=np.float32) + 0.5 - cx) / rx
    ys = (np.arange(y0, y1, dtype=np.float32) + 0.5 - cy) / ry
    dx, dy = np.meshgrid(xs, ys)
    dist = np.sqrt(dx * dx + dy * dy)

    feather_clamped = max(0.0, min(1.0, float(feather)))
    opacity_clamped = max(0.0, min(1.0, float(opacity)))

    if feather_clamped <= 1e-5:
        falloff = (dist <= 1.0).astype(np.float32)
    else:
        inner = 1.0 - feather_clamped
        t = np.clip((dist - inner) / max(feather_clamped, 1e-5), 0.0, 1.0)
        if falloff_type == 'LINEAR':
            falloff = 1.0 - t
        elif falloff_type == 'SHARP':
            falloff = np.power(1.0 - t, 2.5)
        elif falloff_type == 'GAUSS':
            g_edge = math.exp(-4.5)
            falloff = (np.exp(-4.5 * t * t) - g_edge) / (1.0 - g_edge)
        else:
            falloff = 1.0 - (t * t * (3.0 - 2.0 * t))
        falloff = np.where(dist <= 1.0, np.clip(falloff, 0.0, 1.0), 0.0).astype(np.float32)

    return x0, x1, y0, y1, falloff * opacity_clamped


def apply_brush_stroke_to_pixels(
    pixels_rgba,
    width,
    height,
    u,
    v,
    radius_uv_x,
    radius_uv_y=None,
    brush_value=1.0,
    feather=0.5,
    opacity=1.0,
    falloff_type='SMOOTH',
):
    """Paint a single feathered grayscale dab onto an RGBA float32 array in-place."""
    dab = compute_brush_dab_alpha(
        width, height, u, v, radius_uv_x, radius_uv_y, feather, opacity, falloff_type
    )
    if dab is None:
        return pixels_rgba
    x0, x1, y0, y1, alpha = dab
    val = max(0.0, min(1.0, float(brush_value)))
    img = pixels_rgba.reshape((height, width, 4))
    region = img[y0:y1, x0:x1, :]
    old_g = region[:, :, 0]
    new_g = np.clip(old_g * (1.0 - alpha) + val * alpha, 0.0, 1.0)
    region[:, :, 0] = new_g
    region[:, :, 1] = new_g
    region[:, :, 2] = new_g
    region[:, :, 3] = 1.0
    return pixels_rgba


def apply_stroke_dab_noncompounding(
    pixels_rgba,
    base_gray,
    stroke_mask,
    width,
    height,
    u,
    v,
    radius_uv_x,
    radius_uv_y=None,
    brush_value=1.0,
    feather=0.5,
    opacity=1.0,
    falloff_type='SMOOTH',
    erase=False,
):
    """Stamp a dab into stroke_mask using MAX blending so dragging never over-accumulates
    and feathered edges stay silky-smooth along the entire stroke.

    When erase=True, subtracts gently from base_gray using the brush strength
    (opacity * brush_value, falling back to opacity if brush_value is 0) instead of
    wiping straight to 0.
    """
    dab = compute_brush_dab_alpha(
        width, height, u, v, radius_uv_x, radius_uv_y, feather, opacity, falloff_type
    )
    if dab is None:
        return pixels_rgba
    x0, x1, y0, y1, alpha = dab
    val = max(0.0, min(1.0, float(brush_value)))

    sub_mask = np.maximum(stroke_mask[y0:y1, x0:x1], alpha)
    stroke_mask[y0:y1, x0:x1] = sub_mask

    if erase:
        strength = val if val > 1e-3 else 1.0
        new_g = np.clip(base_gray[y0:y1, x0:x1] - sub_mask * strength, 0.0, 1.0)
    else:
        new_g = np.clip(base_gray[y0:y1, x0:x1] * (1.0 - sub_mask) + val * sub_mask, 0.0, 1.0)
    img = pixels_rgba.reshape((height, width, 4))
    region = img[y0:y1, x0:x1, :]
    region[:, :, 0] = new_g
    region[:, :, 1] = new_g
    region[:, :, 2] = new_g
    region[:, :, 3] = 1.0
    return pixels_rgba


def apply_color_stroke_dab_noncompounding(
    pixels_rgba,
    base_rgb,
    stroke_mask,
    width,
    height,
    u,
    v,
    radius_uv_x,
    radius_uv_y=None,
    brush_rgb=(0.2, 0.7, 0.2),
    feather=0.5,
    opacity=1.0,
    falloff_type='SMOOTH',
):
    """Stamp an RGB color dab into stroke_mask using MAX blending so dragging
    never over-accumulates and feathered color transitions stay silky-smooth."""
    dab = compute_brush_dab_alpha(
        width, height, u, v, radius_uv_x, radius_uv_y, feather, opacity, falloff_type
    )
    if dab is None:
        return pixels_rgba
    x0, x1, y0, y1, alpha = dab
    sub_mask = np.maximum(stroke_mask[y0:y1, x0:x1], alpha)
    stroke_mask[y0:y1, x0:x1] = sub_mask

    img = pixels_rgba.reshape((height, width, 4))
    region = img[y0:y1, x0:x1, :]
    m3 = sub_mask[:, :, np.newaxis]
    target = np.array([
        max(0.0, min(1.0, float(brush_rgb[0]))),
        max(0.0, min(1.0, float(brush_rgb[1]))),
        max(0.0, min(1.0, float(brush_rgb[2]))),
    ], dtype=np.float32)
    region[:, :, :3] = np.clip(base_rgb[y0:y1, x0:x1, :] * (1.0 - m3) + target * m3, 0.0, 1.0)
    region[:, :, 3] = 1.0
    return pixels_rgba


def create_color_map_image(name, size=1024, fill_rgb=(0.28, 0.58, 0.25)):
    """Create a fresh sRGB RGBA color map bpy.types.Image filled with fill_rgb."""
    size = max(64, min(4096, int(size)))
    img = bpy.data.images.new(name=name, width=size, height=size, alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'sRGB'
    arr = np.empty((size * size, 4), dtype=np.float32)
    arr[:, 0] = max(0.0, min(1.0, float(fill_rgb[0])))
    arr[:, 1] = max(0.0, min(1.0, float(fill_rgb[1])))
    arr[:, 2] = max(0.0, min(1.0, float(fill_rgb[2])))
    arr[:, 3] = 1.0
    img.pixels.foreach_set(arr.ravel())
    img.update()
    try:
        img.pack()
    except Exception:
        pass
    return img


def interpolate_stroke_uvs(prev_uv, curr_uv, radius_uv, spacing_frac=0.25):
    """Return a list of (u, v) points along the segment from prev_uv to curr_uv."""
    if prev_uv is None:
        return [curr_uv]
    du = curr_uv[0] - prev_uv[0]
    dv = curr_uv[1] - prev_uv[1]
    dist = math.hypot(du, dv)
    step = max(float(radius_uv) * spacing_frac, 1e-4)
    if dist <= step:
        return [curr_uv]
    n_steps = min(64, max(1, int(math.ceil(dist / step))))
    return [
        (prev_uv[0] + du * (i / n_steps), prev_uv[1] + dv * (i / n_steps))
        for i in range(1, n_steps + 1)
    ]


# ---------------------------------------------------------------------------
# UV & Grayscale Image Helpers
# ---------------------------------------------------------------------------

def ensure_mesh_uv_map(obj, preferred_name=""):
    """Ensure obj.data has a UV layer and return its name.

    If no UV layer exists yet, creates 'UVMap' via normalized local-XY planar projection.
    """
    if obj is None or obj.type != 'MESH':
        return ""
    mesh = obj.data
    if preferred_name and preferred_name in mesh.uv_layers:
        return preferred_name
    if len(mesh.uv_layers) > 0:
        return mesh.uv_layers.active.name if mesh.uv_layers.active else mesh.uv_layers[0].name

    # Auto-create planar XY UV map in [0.02, 0.98] margin
    uv_layer = mesh.uv_layers.new(name="UVMap")
    if len(mesh.vertices) > 0:
        xs = [v.co.x for v in mesh.vertices]
        ys = [v.co.y for v in mesh.vertices]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(max_x - min_x, 1e-5)
        span_y = max(max_y - min_y, 1e-5)
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vco = mesh.vertices[mesh.loops[li].vertex_index].co
                u = 0.02 + 0.96 * ((vco.x - min_x) / span_x)
                v = 0.02 + 0.96 * ((vco.y - min_y) / span_y)
                uv_layer.data[li].uv = (u, v)
    mesh.uv_layers.active = uv_layer
    return uv_layer.name


def create_grayscale_mask_image(name, size=1024, fill_value=0.5):
    """Create a fresh RGBA grayscale bpy.types.Image filled with fill_value."""
    size = max(64, min(4096, int(size)))
    val = max(0.0, min(1.0, float(fill_value)))
    img = bpy.data.images.new(name=name, width=size, height=size, alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'Non-Color'
    arr = np.empty((size * size, 4), dtype=np.float32)
    arr[:, 0] = val
    arr[:, 1] = val
    arr[:, 2] = val
    arr[:, 3] = 1.0
    img.pixels.foreach_set(arr.ravel())
    img.update()
    try:
        img.pack()
    except Exception:
        pass
    return img


def fill_image_grayscale(image, fill_value):
    if image is None or image.size[0] <= 0 or image.size[1] <= 0:
        return
    w, h = image.size[0], image.size[1]
    val = max(0.0, min(1.0, float(fill_value)))
    arr = np.empty((w * h, 4), dtype=np.float32)
    arr[:, 0] = val
    arr[:, 1] = val
    arr[:, 2] = val
    arr[:, 3] = 1.0
    image.pixels.foreach_set(arr.ravel())
    image.update()


def invert_image_grayscale(image):
    if image is None or image.size[0] <= 0 or image.size[1] <= 0:
        return
    w, h = image.size[0], image.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(buf)
    arr = buf.reshape((h, w, 4))
    inv = np.clip(1.0 - arr[:, :, 0], 0.0, 1.0)
    arr[:, :, 0] = inv
    arr[:, :, 1] = inv
    arr[:, :, 2] = inv
    arr[:, :, 3] = 1.0
    image.pixels.foreach_set(arr.ravel())
    image.update()


def _barycentric_weights(p, a, b, c):
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return (1.0, 0.0, 0.0)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return (u, v, w)


def sample_uv_from_hit(obj, face_index, hit_local, uv_layer_name=""):
    """Interpolate the UV coordinate at hit_local on obj.data.polygons[face_index]."""
    mesh = obj.data
    if face_index < 0 or face_index >= len(mesh.polygons):
        return None
    uv_name = ensure_mesh_uv_map(obj, uv_layer_name)
    uv_layer = mesh.uv_layers.get(uv_name)
    if uv_layer is None:
        return None

    poly = mesh.polygons[face_index]
    loops = list(poly.loop_indices)
    if len(loops) < 3:
        return None

    # Fan-triangulate the polygon and pick the triangle closest to hit_local
    v0 = mesh.vertices[mesh.loops[loops[0]].vertex_index].co
    uv0 = Vector((uv_layer.data[loops[0]].uv[0], uv_layer.data[loops[0]].uv[1]))

    best_uv = None
    best_err = float("inf")
    for i in range(1, len(loops) - 1):
        v1 = mesh.vertices[mesh.loops[loops[i]].vertex_index].co
        v2 = mesh.vertices[mesh.loops[loops[i + 1]].vertex_index].co
        w0, w1, w2 = _barycentric_weights(hit_local, v0, v1, v2)
        err = max(0.0, -w0) + max(0.0, -w1) + max(0.0, -w2)
        if err < best_err:
            best_err = err
            uv1 = Vector((uv_layer.data[loops[i]].uv[0], uv_layer.data[loops[i]].uv[1]))
            uv2 = Vector((uv_layer.data[loops[i + 1]].uv[0], uv_layer.data[loops[i + 1]].uv[1]))
            uv = uv0 * w0 + uv1 * w1 + uv2 * w2
            best_uv = (max(0.0, min(1.0, uv.x)), max(0.0, min(1.0, uv.y)))
            if err < 1e-4:
                break
    return best_uv


def estimate_uv_radius(obj, face_index, world_radius, uv_layer_name=""):
    """Convert a world-space brush radius into an approximate UV-space radius."""
    mesh = obj.data
    if face_index < 0 or face_index >= len(mesh.polygons):
        return 0.05
    uv_name = ensure_mesh_uv_map(obj, uv_layer_name)
    uv_layer = mesh.uv_layers.get(uv_name)
    if uv_layer is None:
        return 0.05

    poly = mesh.polygons[face_index]
    loops = list(poly.loop_indices)
    if len(loops) < 3:
        return 0.05

    mw = obj.matrix_world
    world_len = 0.0
    uv_len = 0.0
    n = len(loops)
    for i in range(n):
        l0 = loops[i]
        l1 = loops[(i + 1) % n]
        p0 = mw @ mesh.vertices[mesh.loops[l0].vertex_index].co
        p1 = mw @ mesh.vertices[mesh.loops[l1].vertex_index].co
        u0 = uv_layer.data[l0].uv
        u1 = uv_layer.data[l1].uv
        world_len += (p1 - p0).length
        uv_len += math.hypot(u1[0] - u0[0], u1[1] - u0[1])

    if world_len < 1e-6 or uv_len < 1e-6:
        return 0.05
    uv_per_meter = uv_len / world_len
    return max(0.002, min(0.5, float(world_radius) * uv_per_meter))


# ---------------------------------------------------------------------------
# Live 3D Mask Preview Material (non-destructive save/restore)
# ---------------------------------------------------------------------------

def _get_or_create_preview_material(obj, image, tint_color=(1.0, 1.0, 1.0), is_color_mode=False):
    mat_name = f"{MASK_PREVIEW_PREFIX}{obj.name}"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (560, 0)

    emis = nodes.new("ShaderNodeEmission")
    emis.location = (320, 0)
    emis.inputs["Strength"].default_value = 1.0

    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-280, 0)
    tex.extension = 'CLIP'
    if image is not None:
        tex.image = image

    uv_name = ensure_mesh_uv_map(obj, getattr(obj.tree_array_mesh, "uv_map_name", ""))
    uv = nodes.new("ShaderNodeUVMap")
    uv.location = (-520, 0)
    uv.uv_map = uv_name

    links.new(uv.outputs["UV"], tex.inputs["Vector"])
    if is_color_mode:
        links.new(tex.outputs["Color"], emis.inputs["Color"])
    else:
        # Saturation-based display: gray 0.0 -> neutral light gray (0.92), gray 1.0 -> full vibrant tint_color
        # Visual gamma shaping (1.6) compensates sRGB/AgX midtone lift so feathered gradients look silky smooth
        gamma = nodes.new("ShaderNodeMath")
        gamma.operation = 'POWER'
        gamma.location = (-40, 0)
        gamma.inputs[1].default_value = 1.6

        mix = nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.clamp_factor = True
        mix.location = (140, 0)
        mix.inputs["A"].default_value = (0.92, 0.92, 0.92, 1.0)
        mix.inputs["B"].default_value = (
            float(tint_color[0]),
            float(tint_color[1]),
            float(tint_color[2]),
            1.0,
        )
        links.new(tex.outputs["Color"], gamma.inputs[0])
        links.new(gamma.outputs["Value"], mix.inputs["Factor"])
        links.new(mix.outputs["Result"], emis.inputs["Color"])
    links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return mat


def set_mask_preview_material(obj, image, enable, tint_color=(1.0, 1.0, 1.0), is_color_mode=False):
    """Temporarily display the active grayscale mask (or RGB color map) on obj,
    restoring the original material on disable."""
    if obj is None or obj.type != 'MESH':
        return
    prev_key = "ta_saved_mat_name"
    prev_had_slot = "ta_saved_had_slot"

    if enable:
        if prev_key not in obj:
            obj[prev_had_slot] = len(obj.data.materials) > 0
            if len(obj.data.materials) > 0 and obj.data.materials[0] is not None:
                obj[prev_key] = obj.data.materials[0].name
            else:
                obj[prev_key] = ""
        preview_mat = _get_or_create_preview_material(
            obj, image, tint_color=tint_color, is_color_mode=is_color_mode
        )
        if len(obj.data.materials) == 0:
            obj.data.materials.append(preview_mat)
        else:
            obj.data.materials[0] = preview_mat
    else:
        if prev_key in obj:
            saved_name = obj[prev_key]
            had_slot = bool(obj.get(prev_had_slot, False))
            if had_slot:
                saved_mat = bpy.data.materials.get(saved_name) if saved_name else None
                if len(obj.data.materials) > 0:
                    obj.data.materials[0] = saved_mat
            else:
                obj.data.materials.clear()
            del obj[prev_key]
            if prev_had_slot in obj:
                del obj[prev_had_slot]


# ---------------------------------------------------------------------------
# GPU Brush Cursor Drawing
# ---------------------------------------------------------------------------

def _make_circle_2d(cx, cy, r_px, segments=48):
    return [
        (cx + math.cos(2.0 * math.pi * i / segments) * r_px,
         cy + math.sin(2.0 * math.pi * i / segments) * r_px)
        for i in range(segments + 1)
    ]


def _draw_brush_cursor(op, context):
    if op._cursor_2d is None:
        return
    cx, cy = op._cursor_2d
    outer_px = max(4.0, op._cursor_radius_px)
    s = op._target_obj.tree_array_mesh if op._target_obj else None
    feather = s.brush_feather if s else 0.5
    val = s.brush_value if s else 1.0
    opacity = s.brush_opacity if s else 1.0
    inner_px = max(0.0, outer_px * (1.0 - feather))

    # Active item's visual display color (underlying mask stays pure grayscale)
    tint = (1.0, 1.0, 1.0)
    if op._target_item is not None and hasattr(op._target_item, "mask_color"):
        tc = op._target_item.mask_color
        tint = (float(tc[0]), float(tc[1]), float(tc[2]))

    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')

    # Center filled preview matches exact hard core radius (inner_px = outer_px * (1 - feather));
    # at feather=1.0 it shrinks cleanly to a small center dot (2.5 px).
    fill_r = max(2.5, inner_px)
    fan_pts = [(cx, cy)] + _make_circle_2d(cx, cy, fill_r, segments=24)
    batch_fill = batch_for_shader(shader, 'TRI_FAN', {"pos": fan_pts})
    shader.bind()
    if op.mode == 'COLOR' and s is not None:
        cr, cg, cb = float(s.color_brush_rgb[0]), float(s.color_brush_rgb[1]), float(s.color_brush_rgb[2])
        shader.uniform_float("color", (cr, cg, cb, max(0.28, opacity * 0.8)))
        batch_fill.draw(shader)
        outer_pts = _make_circle_2d(cx, cy, outer_px)
        batch_outer = batch_for_shader(shader, 'LINE_STRIP', {"pos": outer_pts})
        shader.uniform_float("color", (cr, cg, cb, 0.95))
    else:
        g_raw = max(0.0, min(1.0, val))
        fr = 0.92 * (1.0 - g_raw) + tint[0] * g_raw
        fg = 0.92 * (1.0 - g_raw) + tint[1] * g_raw
        fb = 0.92 * (1.0 - g_raw) + tint[2] * g_raw
        shader.uniform_float("color", (fr, fg, fb, max(0.22, opacity * 0.7)))
        batch_fill.draw(shader)
        outer_pts = _make_circle_2d(cx, cy, outer_px)
        batch_outer = batch_for_shader(shader, 'LINE_STRIP', {"pos": outer_pts})
        shader.uniform_float("color", (tint[0], tint[1], tint[2], 0.95))
    gpu.state.line_width_set(2.0)
    batch_outer.draw(shader)

    # Inner feather core ring
    if inner_px > 2.0 and feather > 0.02:
        inner_pts = _make_circle_2d(cx, cy, inner_px)
        batch_inner = batch_for_shader(shader, 'LINE_STRIP', {"pos": inner_pts})
        shader.uniform_float("color", (tint[0], tint[1], tint[2], 0.8))
        gpu.state.line_width_set(1.2)
        batch_inner.draw(shader)

    gpu.state.line_width_set(1.0)
    gpu.state.blend_set('NONE')


# ---------------------------------------------------------------------------
# Modal 3D Brush Paint Operator & Mask Operators
# ---------------------------------------------------------------------------

class TREEARRAY_OT_paint_mask(Operator):
    bl_idname = "tree_array.paint_mask"
    bl_label = "3D 笔刷绘制"
    bl_description = "Paint the active item's grayscale mask or RGB color map directly on the mesh surface in 3D"

    mode: StringProperty(name="Mode", default='MASK')  # 'MASK' or 'COLOR'

    _draw_handler = None
    _target_obj = None
    _target_item = None
    _image = None
    _pixels = None
    _stroke_base = None
    _stroke_mask = None
    _erasing = False
    _painting = False
    _prev_uv = None
    _cursor_2d = None
    _cursor_radius_px = 32.0
    _last_hit_local = None
    _auto_preview_enabled = False
    _saved_show_outline = None
    _saved_overlay = None

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            return False
        s = obj.tree_array_mesh
        return 0 <= s.items_index < len(s.items)

    def _is_mouse_in_viewport_window(self, context, event):
        """Return True only when the mouse is inside the 3D Viewport WINDOW region
        and NOT over UI/sidebar/header/toolbar regions."""
        area = context.area
        if area is None or area.type != 'VIEW_3D':
            return False
        mx, my = event.mouse_x, event.mouse_y
        # Check non-WINDOW regions first (they sit inside/over the area)
        for reg in area.regions:
            if reg.type == 'WINDOW':
                continue
            if reg.width <= 0 or reg.height <= 0:
                continue
            if reg.x <= mx < reg.x + reg.width and reg.y <= my < reg.y + reg.height:
                return False
        for reg in area.regions:
            if reg.type == 'WINDOW':
                return reg.x <= mx < reg.x + reg.width and reg.y <= my < reg.y + reg.height
        return False

    def _redraw_all(self, context):
        area = context.area
        if area is None:
            return
        for reg in area.regions:
            reg.tag_redraw()
        area.tag_redraw()

    def _apply_radius_change(self, context, s, factor):
        new_r = max(0.05, min(50.0, s.brush_radius * factor))
        actual_factor = new_r / max(s.brush_radius, 1e-6)
        s.brush_radius = new_r
        if self._last_hit_local is not None:
            self._update_cursor_radius_px(context, self._last_hit_local, new_r)
        else:
            self._cursor_radius_px = max(4.0, self._cursor_radius_px * actual_factor)
        self._update_header(context, s)
        self._redraw_all(context)

    def _update_header(self, context, s):
        if context.area:
            if self.mode == 'COLOR':
                c = s.color_brush_rgb
                context.area.header_text_set(
                    f"UV 颜色笔刷 | 左键上色 | [/]或Alt+滚轮 半径({s.brush_radius:.2f}m) | Q/E 透明度({s.brush_opacity:.2f}) | Shift+滚轮 羽化({s.brush_feather:.3f}) | RGB=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f}) | Esc/右键结束"
                )
            else:
                context.area.header_text_set(
                    f"灰度图笔刷 | 左键绘制 Shift+左键擦除 | [/]或Alt+滚轮 半径({s.brush_radius:.2f}m) | Q/E 透明度({s.brush_opacity:.2f}) | Shift+滚轮 羽化({s.brush_feather:.3f}) | -/=或Ctrl+滚轮 灰度({s.brush_value:.2f}) | Esc/右键结束"
                )

    def _finish(self, context):
        if self._draw_handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw_handler, 'WINDOW')
            self._draw_handler = None
        if self._image is not None:
            if self._pixels is not None:
                self._image.pixels.foreach_set(self._pixels)
                self._image.update()
            try:
                self._image.pack()
            except Exception:
                pass
        if self._target_obj is not None:
            if self._auto_preview_enabled and not self._target_obj.tree_array_mesh.preview_mask:
                set_mask_preview_material(self._target_obj, self._image, False)
            self._target_obj.update_tag()
        if self._saved_overlay is not None:
            try:
                self._saved_overlay.show_outline_selected = True
            except Exception:
                pass
            self._saved_overlay = None
            self._saved_show_outline = None
        if context.area:
            context.area.header_text_set(None)
            self._redraw_all(context)

    def _get_viewport_region_and_rv3d(self, context):
        """Always resolve the 3D Viewport WINDOW region and its RegionView3D,
        even when the operator was invoked from the N-panel UI or header."""
        area = context.area
        if area is None or area.type != 'VIEW_3D':
            return None, None
        rv3d = area.spaces.active.region_3d if (area.spaces and area.spaces.active) else context.region_data
        win_region = None
        for reg in area.regions:
            if reg.type == 'WINDOW':
                win_region = reg
                break
        return win_region, rv3d

    def _event_window_coord(self, region, event):
        return (event.mouse_x - region.x, event.mouse_y - region.y)

    def _raycast_mesh(self, context, event):
        region, rv3d = self._get_viewport_region_and_rv3d(context)
        if region is None or rv3d is None or self._target_obj is None:
            return None
        coord = self._event_window_coord(region, event)
        ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)

        mw_inv = self._target_obj.matrix_world.inverted_safe()
        origin_local = mw_inv @ ray_origin
        dir_local = (mw_inv.to_3x3() @ ray_dir).normalized()
        hit, loc_local, norm_local, face_idx = self._target_obj.ray_cast(origin_local, dir_local)
        if not hit:
            return None
        return loc_local, norm_local, face_idx

    def _update_cursor_radius_px(self, context, hit_local, world_radius):
        region, rv3d = self._get_viewport_region_and_rv3d(context)
        if region is None or rv3d is None or self._target_obj is None:
            return
        hit_world = self._target_obj.matrix_world @ hit_local
        right = rv3d.view_rotation @ Vector((1.0, 0.0, 0.0))
        p0 = view3d_utils.location_3d_to_region_2d(region, rv3d, hit_world)
        p1 = view3d_utils.location_3d_to_region_2d(region, rv3d, hit_world + right * world_radius)
        if p0 is not None and p1 is not None:
            self._cursor_radius_px = max(4.0, (p1 - p0).length)

    def _stamp_at_event(self, context, event, erase=False):
        hit = self._raycast_mesh(context, event)
        if hit is None or self._image is None or self._pixels is None:
            return
        loc_local, _, face_idx = hit
        s = self._target_obj.tree_array_mesh
        self._update_cursor_radius_px(context, loc_local, s.brush_radius)

        uv = sample_uv_from_hit(self._target_obj, face_idx, loc_local, s.uv_map_name)
        if uv is None:
            return

        r_uv = estimate_uv_radius(self._target_obj, face_idx, s.brush_radius, s.uv_map_name)
        w, h = self._image.size[0], self._image.size[1]
        val = s.brush_value

        pts = interpolate_stroke_uvs(self._prev_uv, uv, r_uv)
        if self.mode == 'COLOR' and self._stroke_base is not None and self._stroke_mask is not None:
            for pu, pv in pts:
                apply_color_stroke_dab_noncompounding(
                    self._pixels,
                    self._stroke_base,
                    self._stroke_mask,
                    w,
                    h,
                    pu,
                    pv,
                    radius_uv_x=r_uv,
                    radius_uv_y=r_uv,
                    brush_rgb=s.color_brush_rgb,
                    feather=s.brush_feather,
                    opacity=s.brush_opacity,
                    falloff_type=s.brush_falloff,
                )
        elif self._stroke_base is not None and self._stroke_mask is not None:
            for pu, pv in pts:
                apply_stroke_dab_noncompounding(
                    self._pixels,
                    self._stroke_base,
                    self._stroke_mask,
                    w,
                    h,
                    pu,
                    pv,
                    radius_uv_x=r_uv,
                    radius_uv_y=r_uv,
                    brush_value=val,
                    feather=s.brush_feather,
                    opacity=s.brush_opacity,
                    falloff_type=s.brush_falloff,
                    erase=erase,
                )
        else:
            for pu, pv in pts:
                apply_brush_stroke_to_pixels(
                    self._pixels,
                    w,
                    h,
                    pu,
                    pv,
                    radius_uv_x=r_uv,
                    radius_uv_y=r_uv,
                    brush_value=(0.0 if erase else val),
                    feather=s.brush_feather,
                    opacity=s.brush_opacity,
                    falloff_type=s.brush_falloff,
                )
        self._prev_uv = uv
        self._image.pixels.foreach_set(self._pixels)
        self._image.update()
        self._target_obj.update_tag()
        if context.area:
            context.area.tag_redraw()

    def invoke(self, context, event):
        if context.area.type != 'VIEW_3D':
            self.report({'WARNING'}, "请在 3D 视口中运行笔刷绘制")
            return {'CANCELLED'}

        obj = context.active_object
        s = obj.tree_array_mesh
        item = s.items[s.items_index]

        ensure_mesh_uv_map(obj, s.uv_map_name)

        if self.mode == 'COLOR':
            if item.color_image is None:
                from . import mesh_scatter
                item.color_image = create_color_map_image(
                    f"TA_Color_{obj.name}_{item.item_id}",
                    size=item.mask_resolution,
                    fill_rgb=item.mask_color,
                )
                mesh_scatter.sync_mesh_node_tree(obj)
            self._image = item.color_image
        else:
            if item.mask_image is None:
                from . import mesh_scatter
                item.mask_image = create_grayscale_mask_image(
                    f"TA_Mask_{obj.name}_{item.item_id}",
                    size=item.mask_resolution,
                    fill_value=0.0,
                )
                mesh_scatter.sync_mesh_node_tree(obj)
            self._image = item.mask_image

        self._target_obj = obj
        self._target_item = item
        w, h = self._image.size[0], self._image.size[1]
        self._pixels = np.empty(w * h * 4, dtype=np.float32)
        self._image.pixels.foreach_get(self._pixels)
        self._painting = False
        self._prev_uv = None
        self._last_hit_local = None
        self._cursor_2d = (event.mouse_region_x, event.mouse_region_y)

        # Temporarily hide orange selection outline while painting (store overlay ref directly)
        self._saved_overlay = None
        self._saved_show_outline = None
        if context.area and context.area.spaces and context.area.spaces.active:
            ov = getattr(context.area.spaces.active, "overlay", None)
            if ov is not None:
                self._saved_overlay = ov
                self._saved_show_outline = bool(ov.show_outline_selected)
                ov.show_outline_selected = False

        # Auto-enable preview while painting so strokes are clearly visible
        self._auto_preview_enabled = True
        set_mask_preview_material(
            obj, self._image, True,
            tint_color=item.mask_color,
            is_color_mode=(self.mode == 'COLOR'),
        )

        self._draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            _draw_brush_cursor, (self, context), 'WINDOW', 'POST_PIXEL'
        )
        self._update_header(context, s)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        s = self._target_obj.tree_array_mesh if self._target_obj else None
        if s is None or context.active_object != self._target_obj:
            self._finish(context)
            return {'CANCELLED'}

        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            self._finish(context)
            return {'FINISHED'}

        # Always pass mouse events through when over N-panel / toolbar / header
        # so brush sliders can be dragged live while staying in paint mode!
        if not self._is_mouse_in_viewport_window(context, event):
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                self._painting = False
                self._prev_uv = None
            if not self._painting:
                self._cursor_2d = None
                if context.area:
                    context.area.tag_redraw()
            self._update_header(context, s)
            return {'PASS_THROUGH'}

        # Dynamic brush parameter hotkeys (work without leaving the canvas)
        if event.type == 'LEFT_BRACKET' and event.value == 'PRESS':
            self._apply_radius_change(context, s, 0.85)
            return {'RUNNING_MODAL'}
        elif event.type == 'RIGHT_BRACKET' and event.value == 'PRESS':
            self._apply_radius_change(context, s, 1.15)
            return {'RUNNING_MODAL'}
        elif event.type == 'Q' and event.value == 'PRESS':
            s.brush_opacity = max(0.01, s.brush_opacity - 0.1)
            self._update_header(context, s)
            self._redraw_all(context)
            return {'RUNNING_MODAL'}
        elif event.type == 'E' and event.value == 'PRESS':
            s.brush_opacity = min(1.0, s.brush_opacity + 0.1)
            self._update_header(context, s)
            self._redraw_all(context)
            return {'RUNNING_MODAL'}
        elif event.type in {'MINUS', 'NUMPAD_MINUS'} and event.value == 'PRESS':
            s.brush_value = max(0.0, s.brush_value - 0.1)
            self._update_header(context, s)
            self._redraw_all(context)
            return {'RUNNING_MODAL'}
        elif event.type in {'EQUAL', 'NUMPAD_PLUS'} and event.value == 'PRESS':
            s.brush_value = min(1.0, s.brush_value + 0.1)
            self._update_header(context, s)
            self._redraw_all(context)
            return {'RUNNING_MODAL'}
        elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            direction = 1.0 if event.type == 'WHEELUPMOUSE' else -1.0
            if event.alt:
                self._apply_radius_change(context, s, 1.12 if direction > 0 else 0.88)
                return {'RUNNING_MODAL'}
            elif event.shift:
                s.brush_feather = max(0.0, min(1.0, s.brush_feather + 0.025 * direction))
                self._update_header(context, s)
                self._redraw_all(context)
                return {'RUNNING_MODAL'}
            elif event.ctrl:
                s.brush_value = max(0.0, min(1.0, s.brush_value + 0.08 * direction))
                self._update_header(context, s)
                self._redraw_all(context)
                return {'RUNNING_MODAL'}

        if event.type in {'MOUSEMOVE', 'LEFTMOUSE'}:
            win_reg, _ = self._get_viewport_region_and_rv3d(context)
            if win_reg is not None:
                self._cursor_2d = self._event_window_coord(win_reg, event)
            hit = self._raycast_mesh(context, event)
            if hit is not None:
                self._last_hit_local = hit[0]
                self._update_cursor_radius_px(context, hit[0], s.brush_radius)

        if event.type == 'LEFTMOUSE':
            if event.value == 'PRESS':
                self._painting = True
                self._erasing = bool(event.shift)
                self._prev_uv = None
                w, h = self._image.size[0], self._image.size[1]
                if self.mode == 'COLOR':
                    self._stroke_base = self._pixels.reshape((h, w, 4))[:, :, :3].copy()
                else:
                    self._stroke_base = self._pixels.reshape((h, w, 4))[:, :, 0].copy()
                self._stroke_mask = np.zeros((h, w), dtype=np.float32)
                self._stamp_at_event(context, event, erase=self._erasing)
                return {'RUNNING_MODAL'}
            elif event.value == 'RELEASE':
                self._painting = False
                self._erasing = False
                self._prev_uv = None
                self._stroke_base = None
                self._stroke_mask = None
                return {'RUNNING_MODAL'}

        if event.type == 'MOUSEMOVE':
            if self._painting:
                self._stamp_at_event(context, event, erase=self._erasing)
            self._update_header(context, s)
            if context.area:
                context.area.tag_redraw()
            return {'RUNNING_MODAL'} if self._painting else {'PASS_THROUGH'}

        # Pass through viewport navigation (MMB orbit, wheel zoom, etc.)
        return {'PASS_THROUGH'}


class TREEARRAY_OT_mask_create(Operator):
    bl_idname = "tree_array.mask_create"
    bl_label = "新建灰度图"
    bl_description = "Create a fresh grayscale mask image for the active mesh scatter item"
    bl_options = {'REGISTER', 'UNDO'}

    size: IntProperty(name="Size", default=1024, min=64, max=4096)
    fill_value: FloatProperty(name="Fill", default=0.5, min=0.0, max=1.0)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and 0 <= obj.tree_array_mesh.items_index < len(obj.tree_array_mesh.items)

    def execute(self, context):
        from . import mesh_scatter
        obj = context.active_object
        s = obj.tree_array_mesh
        item = s.items[s.items_index]
        ensure_mesh_uv_map(obj, s.uv_map_name)
        item.mask_image = create_grayscale_mask_image(
            f"TA_Mask_{obj.name}_{item.item_id}",
            size=self.size or item.mask_resolution,
            fill_value=self.fill_value,
        )
        if s.preview_mask:
            set_mask_preview_material(obj, item.mask_image, True, tint_color=item.mask_color)
        mesh_scatter.sync_mesh_node_tree(obj)
        return {'FINISHED'}


class TREEARRAY_OT_mask_fill(Operator):
    bl_idname = "tree_array.mask_fill"
    bl_label = "填充灰度图"
    bl_description = "Fill the active item's grayscale mask with a uniform value"
    bl_options = {'REGISTER', 'UNDO'}

    value: FloatProperty(name="Value", default=1.0, min=0.0, max=1.0)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            return False
        s = obj.tree_array_mesh
        return 0 <= s.items_index < len(s.items) and s.items[s.items_index].mask_image is not None

    def execute(self, context):
        obj = context.active_object
        item = obj.tree_array_mesh.items[obj.tree_array_mesh.items_index]
        fill_image_grayscale(item.mask_image, self.value)
        obj.update_tag()
        return {'FINISHED'}


class TREEARRAY_OT_mask_invert(Operator):
    bl_idname = "tree_array.mask_invert"
    bl_label = "反转灰度图"
    bl_description = "Invert the active item's grayscale mask (1 - value)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            return False
        s = obj.tree_array_mesh
        return 0 <= s.items_index < len(s.items) and s.items[s.items_index].mask_image is not None

    def execute(self, context):
        obj = context.active_object
        item = obj.tree_array_mesh.items[obj.tree_array_mesh.items_index]
        invert_image_grayscale(item.mask_image)
        obj.update_tag()
        return {'FINISHED'}


class TREEARRAY_OT_mask_pack(Operator):
    bl_idname = "tree_array.mask_pack"
    bl_label = "打包灰度图"
    bl_description = "Pack the active grayscale mask image into the .blend file"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            return False
        s = obj.tree_array_mesh
        return 0 <= s.items_index < len(s.items) and s.items[s.items_index].mask_image is not None

    def execute(self, context):
        item = context.active_object.tree_array_mesh.items[context.active_object.tree_array_mesh.items_index]
        try:
            item.mask_image.pack()
            self.report({'INFO'}, f"已打包: {item.mask_image.name}")
        except Exception as exc:
            self.report({'WARNING'}, f"打包失败: {exc}")
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES = (
    TREEARRAY_OT_paint_mask,
    TREEARRAY_OT_mask_create,
    TREEARRAY_OT_mask_fill,
    TREEARRAY_OT_mask_invert,
    TREEARRAY_OT_mask_pack,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

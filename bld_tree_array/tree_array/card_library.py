import hashlib
import math
import os
import shutil
import bpy
import bpy.utils.previews
from bpy.props import BoolProperty, CollectionProperty, IntProperty, StringProperty
from bpy.types import AddonPreferences, Operator, PropertyGroup

IMAGE_EXTS = (".png", ".tga", ".webp", ".jpg", ".jpeg")

_preview_collection = None
_cached_entries = []  # list of dicts: {"name": str, "rel_path": str, "abs_path": str, "root_dir": str}
_cached_dirs = None


def get_default_card_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "cards")


def get_addon_preferences(context=None):
    if context is None:
        context = bpy.context
    prefs = getattr(context, "preferences", None)
    if prefs is None:
        return None
    pkg = __package__ or "tree_array"
    addon = prefs.addons.get(pkg)
    return addon.preferences if addon is not None else None


def _invalidate_cache():
    global _cached_dirs
    _cached_dirs = None


def _on_card_dir_changed(self, context):
    _invalidate_cache()


def get_card_library_dirs(context=None):
    """Return deduplicated list of active card library root directories."""
    if context is None:
        context = bpy.context

    raw_dirs = []
    prefs = get_addon_preferences(context)
    if prefs is not None:
        for item in prefs.card_dirs:
            if not item.enabled:
                continue
            p = (item.path or "").strip()
            if p:
                raw_dirs.append(bpy.path.abspath(p))
        include_default = bool(prefs.include_default_card_dir)
    else:
        include_default = True

    # Legacy compatibility: keep honoring scene.tree_array_card_dir if set in old .blend files
    if context is not None and getattr(context, "scene", None) is not None:
        legacy = (getattr(context.scene, "tree_array_card_dir", "") or "").strip()
        if legacy:
            raw_dirs.append(bpy.path.abspath(legacy))

    if include_default:
        default_dir = get_default_card_dir()
        os.makedirs(default_dir, exist_ok=True)
        raw_dirs.append(default_dir)

    result = []
    seen = set()
    for d in raw_dirs:
        norm = os.path.normpath(os.path.abspath(d))
        key = os.path.normcase(norm)
        if key in seen:
            continue
        if os.path.isdir(norm):
            seen.add(key)
            result.append(norm)

    if not result:
        default_dir = get_default_card_dir()
        os.makedirs(default_dir, exist_ok=True)
        result.append(os.path.normpath(os.path.abspath(default_dir)))

    return result


def get_card_library_dir(context=None):
    """Return the primary card library directory (used as default import/open target)."""
    dirs = get_card_library_dirs(context)
    return dirs[0]


def _ensure_preview_collection():
    global _preview_collection
    if _preview_collection is None:
        _preview_collection = bpy.utils.previews.new()
    return _preview_collection


def clear_previews():
    global _preview_collection, _cached_entries, _cached_dirs
    if _preview_collection is not None:
        bpy.utils.previews.remove(_preview_collection)
        _preview_collection = None
    _cached_entries = []
    _cached_dirs = None


def scan_card_library(context=None, force=False):
    """Scan all configured card resource folders recursively (including all subfolders)."""
    global _cached_entries, _cached_dirs
    card_dirs = tuple(get_card_library_dirs(context))
    if not force and _cached_dirs == card_dirs and _cached_entries is not None:
        return _cached_entries

    entries = []
    seen_files = set()
    for card_dir in card_dirs:
        if not os.path.isdir(card_dir):
            continue
        for root, dirs, files in os.walk(card_dir):
            dirs.sort()
            files.sort()
            for fname in files:
                if fname.lower().endswith(IMAGE_EXTS):
                    abs_path = os.path.normpath(os.path.abspath(os.path.join(root, fname)))
                    file_key = os.path.normcase(abs_path)
                    if file_key in seen_files:
                        continue
                    seen_files.add(file_key)
                    rel_path = os.path.relpath(abs_path, card_dir).replace("\\", "/")
                    stem = os.path.splitext(fname)[0]
                    parent_dir = os.path.dirname(abs_path)
                    folder_name = os.path.basename(parent_dir) or parent_dir
                    entries.append({
                        "name": stem,
                        "rel_path": rel_path,
                        "abs_path": abs_path,
                        "root_dir": card_dir,
                        "folder": folder_name,
                    })

    _cached_dirs = card_dirs
    _cached_entries = entries

    # Refresh preview icons (safe even in background mode)
    pcoll = _ensure_preview_collection()
    pcoll.clear()
    if not bpy.app.background:
        for e in entries:
            key = e["abs_path"]
            if key not in pcoll:
                try:
                    pcoll.load(key, key, 'IMAGE')
                except Exception:
                    pass

    return entries


def get_preview_icon_id(abs_path):
    if bpy.app.background or _preview_collection is None:
        return 0
    icon = _preview_collection.get(abs_path)
    return icon.icon_id if icon is not None else 0


def load_library_image(abs_path):
    """Load an image file from the card library with check_existing=True."""
    if not abs_path or not os.path.isfile(abs_path):
        return None
    img = bpy.data.images.load(abs_path, check_existing=True)
    return img


# ---------------------------------------------------------------------------
# Shared Geometry Nodes source builders (used by both Curve & Mesh modes)
# ---------------------------------------------------------------------------

def get_or_create_card_material(image, tint_blend='COLOR', tint_strength=0.0):
    """Create or update a transparent cutout material for a PNG card image.
    Supports optional per-instance UV tinting via the 'ta_color' attribute."""
    has_tint = float(tint_strength) > 1e-4
    mat_name = f"TreeCard_{image.name}" if image else "TreeCard_Default"
    if has_tint:
        mat_name = f"{mat_name}_Tint"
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

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (280, 0)
    bsdf.inputs["Roughness"].default_value = 0.85

    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-250, 0)
    tex.extension = 'CLIP'
    if image is not None:
        tex.image = image

    uv = nodes.new("ShaderNodeUVMap")
    uv.location = (-480, 0)
    uv.uv_map = "UVMap"

    links.new(uv.outputs["UV"], tex.inputs["Vector"])
    links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])

    if has_tint:
        attr = nodes.new("ShaderNodeAttribute")
        attr.location = (-250, -240)
        attr.attribute_type = 'INSTANCER'
        attr.attribute_name = "ta_color"

        mix = nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.blend_type = tint_blend
        mix.clamp_factor = True
        mix.location = (40, 0)
        mix.inputs["Factor"].default_value = max(0.0, min(1.0, float(tint_strength)))
        links.new(tex.outputs["Color"], mix.inputs["A"])
        links.new(attr.outputs["Color"], mix.inputs["B"])
        links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = 'DITHERED'

    return mat


def get_or_create_trunk_material():
    """Create or return a shared woody brown material for default tree trunks."""
    mat_name = "TreeTrunk_Brown"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.28, 0.16, 0.08, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.9
    return mat


def get_or_create_uv_color_material(mat_name="TA_UVSampledColor", default_color=(0.22, 0.58, 0.24, 1.0)):
    """Create or update a material that reads per-instance color attribute 'ta_color'
    sampled from the mesh UV texture."""
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (140, 0)
    bsdf.inputs["Roughness"].default_value = 0.8

    attr = nodes.new("ShaderNodeAttribute")
    attr.location = (-220, 0)
    attr.attribute_type = 'INSTANCER'
    attr.attribute_name = "ta_color"

    # Fallback color in case ta_color is not present
    attr_valid_mix = nodes.new("ShaderNodeMix")
    attr_valid_mix.data_type = 'RGBA'
    attr_valid_mix.location = (-40, 0)
    attr_valid_mix.inputs["A"].default_value = default_color

    links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _apply_profile_curve_taper(nodes, links, tag_fn, geom_sock, profile_curve_node, z_min=0.0, z_max=1.0, y=0):
    """Scale geometry radially (X, Y) along Z using a FloatCurve node (X=height 0..1, Y=radius factor)."""
    if profile_curve_node is None:
        return geom_sock
    pos = tag_fn(nodes.new("GeometryNodeInputPosition"))
    pos.location = (-200, y - 260)

    sep = tag_fn(nodes.new("ShaderNodeSeparateXYZ"))
    sep.location = (-40, y - 260)
    links.new(pos.outputs["Position"], sep.inputs["Vector"])

    z_map = tag_fn(nodes.new("ShaderNodeMapRange"))
    z_map.clamp = True
    z_map.location = (120, y - 260)
    z_map.inputs["From Min"].default_value = float(z_min)
    z_map.inputs["From Max"].default_value = max(float(z_min) + 1e-4, float(z_max))
    z_map.inputs["To Min"].default_value = 0.0
    z_map.inputs["To Max"].default_value = 1.0
    links.new(sep.outputs["Z"], z_map.inputs["Value"])

    # Disconnect previous input to profile_curve_node if linking a fresh branch
    # Note: we create a lightweight curve evaluation clone? No, a single node in GN
    # can be reused by multiple branches ONLY if it takes the same field input.
    # For independent trunk + canopy evaluation we sample a shared curve by reading
    # its mapping points into a local FloatCurve helper node tagged as dynamic!
    eval_curve = tag_fn(nodes.new("ShaderNodeFloatCurve"))
    eval_curve.location = (280, y - 260)
    src_pts = profile_curve_node.mapping.curves[0].points
    dst_curve = eval_curve.mapping.curves[0]
    while len(dst_curve.points) > 2:
        dst_curve.points.remove(dst_curve.points[-1])
    dst_curve.points[0].location = src_pts[0].location
    dst_curve.points[0].handle_type = src_pts[0].handle_type
    dst_curve.points[1].location = src_pts[-1].location
    dst_curve.points[1].handle_type = src_pts[-1].handle_type
    for sp in src_pts[1:-1]:
        dp = dst_curve.points.new(sp.location[0], sp.location[1])
        dp.handle_type = sp.handle_type
    eval_curve.mapping.use_clip = True
    eval_curve.mapping.clip_min_x = 0.0
    eval_curve.mapping.clip_max_x = 1.0
    eval_curve.mapping.clip_min_y = 0.0
    eval_curve.mapping.clip_max_y = 2.0
    eval_curve.mapping.update()
    links.new(z_map.outputs["Result"], eval_curve.inputs["Value"])

    # Multiply (x, y, 0) by profile factor, keep z unchanged
    xy_vec = tag_fn(nodes.new("ShaderNodeCombineXYZ"))
    xy_vec.location = (280, y - 420)
    links.new(sep.outputs["X"], xy_vec.inputs["X"])
    links.new(sep.outputs["Y"], xy_vec.inputs["Y"])

    xy_scaled = tag_fn(nodes.new("ShaderNodeVectorMath"))
    xy_scaled.operation = 'SCALE'
    xy_scaled.location = (440, y - 340)
    links.new(xy_vec.outputs["Vector"], xy_scaled.inputs[0])
    links.new(eval_curve.outputs["Value"], xy_scaled.inputs["Scale"])

    sep_s = tag_fn(nodes.new("ShaderNodeSeparateXYZ"))
    sep_s.location = (600, y - 340)
    links.new(xy_scaled.outputs["Vector"], sep_s.inputs["Vector"])

    comb_pos = tag_fn(nodes.new("ShaderNodeCombineXYZ"))
    comb_pos.location = (760, y - 300)
    links.new(sep_s.outputs["X"], comb_pos.inputs["X"])
    links.new(sep_s.outputs["Y"], comb_pos.inputs["Y"])
    links.new(sep.outputs["Z"], comb_pos.inputs["Z"])

    set_pos = tag_fn(nodes.new("GeometryNodeSetPosition"))
    set_pos.location = (920, y - 160)
    links.new(geom_sock, set_pos.inputs["Geometry"])
    links.new(comb_pos.outputs["Vector"], set_pos.inputs["Position"])
    return set_pos.outputs["Geometry"]


def _build_trunk_geometry(
    nodes, links, tag_fn, trunk_ratio, canopy_diameter,
    trunk_diameter_ratio=0.22, trunk_top_extra=0.2, profile_curve_node=None, y=0,
):
    """Build a cylinder trunk spanning Z in [0, trunk_ratio + trunk_top_extra]
    so it firmly inserts into the canopy above, with radius proportional to canopy diameter."""
    tr = max(0.0, min(0.85, float(trunk_ratio)))
    if tr <= 1e-4:
        return None
    trunk_depth = tr + max(0.02, float(trunk_top_extra))
    d_ratio = max(0.04, min(0.9, float(trunk_diameter_ratio)))
    trunk_radius = max(0.005, (float(canopy_diameter) * d_ratio) * 0.5)

    cyl = tag_fn(nodes.new("GeometryNodeMeshCylinder"))
    cyl.location = (-600, y - 140)
    cyl.inputs["Vertices"].default_value = 10
    cyl.inputs["Side Segments"].default_value = 6 if profile_curve_node is not None else 1
    cyl.inputs["Radius"].default_value = trunk_radius
    cyl.inputs["Depth"].default_value = trunk_depth

    t_xform = tag_fn(nodes.new("GeometryNodeTransform"))
    t_xform.location = (-380, y - 140)
    t_xform.inputs["Translation"].default_value = (0.0, 0.0, trunk_depth * 0.5)

    t_mat = tag_fn(nodes.new("GeometryNodeSetMaterial"))
    t_mat.location = (-220, y - 140)
    t_mat.inputs["Material"].default_value = get_or_create_trunk_material()

    links.new(cyl.outputs["Mesh"], t_xform.inputs["Geometry"])
    links.new(t_xform.outputs["Geometry"], t_mat.inputs["Geometry"])
    out_sock = t_mat.outputs["Geometry"]
    if profile_curve_node is not None:
        out_sock = _apply_profile_curve_taper(
            nodes, links, tag_fn, out_sock, profile_curve_node, z_min=0.0, z_max=1.0, y=y - 160
        )
    return out_sock


def _tier_layout(trunk_ratio, canopy_tiers, canopy_overlap):
    """Return (tr, tiers, tier_h, step_z) keeping total tree height exactly 1.0."""
    tr = max(0.0, min(0.85, float(trunk_ratio)))
    canopy_total_h = max(0.15, 1.0 - tr)
    tiers = max(1, min(8, int(canopy_tiers)))
    ov = max(0.0, min(0.85, float(canopy_overlap)))
    denom = 1.0 + (tiers - 1) * (1.0 - ov)
    tier_h = canopy_total_h / max(denom, 1e-5)
    step_z = tier_h * (1.0 - ov)
    return tr, tiers, tier_h, step_z


def build_ellipsoid_instance(
    nodes, links, tag_fn, y=0, trunk_ratio=0.3, trunk_diameter_ratio=0.22,
    canopy_tiers=1, canopy_overlap=0.35, canopy_material=None,
    shade_smooth=False, profile_curve_node=None,
):
    tr, tiers, tier_h, step_z = _tier_layout(trunk_ratio, canopy_tiers, canopy_overlap)
    canopy_r = 0.32

    tier_outs = []
    for i in range(tiers):
        taper = 1.0 - 0.38 * (i / (tiers - 1)) if tiers > 1 else 1.0
        ty = y + i * 160
        tier_base_z = tr + i * step_z

        sph = tag_fn(nodes.new("GeometryNodeMeshUVSphere"))
        sph.location = (-600, ty)
        sph.inputs["Segments"].default_value = 16
        sph.inputs["Rings"].default_value = 12
        sph.inputs["Radius"].default_value = 1.0

        xform = tag_fn(nodes.new("GeometryNodeTransform"))
        xform.location = (-380, ty)
        # UVSphere is centered at Z=0, so shift up by tier_base_z + tier_h * 0.5
        xform.inputs["Translation"].default_value = (0.0, 0.0, tier_base_z + tier_h * 0.5)
        xform.inputs["Scale"].default_value = (canopy_r * taper, canopy_r * taper, tier_h * 0.5)

        canopy_out = xform.outputs["Geometry"]
        links.new(sph.outputs["Mesh"], xform.inputs["Geometry"])

        if canopy_material is not None:
            c_mat = tag_fn(nodes.new("GeometryNodeSetMaterial"))
            c_mat.location = (-220, ty)
            c_mat.inputs["Material"].default_value = canopy_material
            links.new(canopy_out, c_mat.inputs["Geometry"])
            canopy_out = c_mat.outputs["Geometry"]
        tier_outs.append(canopy_out)

    trunk_out = _build_trunk_geometry(
        nodes, links, tag_fn, tr, canopy_diameter=canopy_r * 2.0,
        trunk_diameter_ratio=trunk_diameter_ratio,
        trunk_top_extra=tier_h * 0.45,
        profile_curve_node=profile_curve_node,
        y=y,
    )
    if len(tier_outs) > 1 or trunk_out is not None:
        join = tag_fn(nodes.new("GeometryNodeJoinGeometry"))
        join.location = (-80, y - 60)
        for tout in tier_outs:
            links.new(tout, join.inputs["Geometry"])
        canopy_joined = join.outputs["Geometry"]
        if profile_curve_node is not None:
            canopy_joined = _apply_profile_curve_taper(
                nodes, links, tag_fn, canopy_joined, profile_curve_node, z_min=0.0, z_max=1.0, y=y
            )
        if trunk_out is not None:
            join_all = tag_fn(nodes.new("GeometryNodeJoinGeometry"))
            join_all.location = (20, y - 60)
            links.new(trunk_out, join_all.inputs["Geometry"])
            links.new(canopy_joined, join_all.inputs["Geometry"])
            geom_out = join_all.outputs["Geometry"]
        else:
            geom_out = canopy_joined
    else:
        geom_out = tier_outs[0]
        if profile_curve_node is not None:
            geom_out = _apply_profile_curve_taper(
                nodes, links, tag_fn, geom_out, profile_curve_node, z_min=0.0, z_max=1.0, y=y
            )

    smooth = tag_fn(nodes.new("GeometryNodeSetShadeSmooth"))
    smooth.location = (120, y)
    smooth.inputs["Shade Smooth"].default_value = bool(shade_smooth)
    links.new(geom_out, smooth.inputs["Geometry"])

    to_inst = tag_fn(nodes.new("GeometryNodeGeometryToInstance"))
    to_inst.location = (260, y)
    links.new(smooth.outputs["Geometry"], to_inst.inputs["Geometry"])
    return to_inst.outputs["Instances"]


def build_cone_instance(
    nodes, links, tag_fn, y=0, trunk_ratio=0.3, trunk_diameter_ratio=0.22,
    canopy_tiers=1, canopy_overlap=0.35, canopy_material=None,
    shade_smooth=False, profile_curve_node=None,
):
    tr, tiers, tier_h, step_z = _tier_layout(trunk_ratio, canopy_tiers, canopy_overlap)
    canopy_r = 0.38

    tier_outs = []
    for i in range(tiers):
        taper = 1.0 - 0.38 * (i / (tiers - 1)) if tiers > 1 else 1.0
        ty = y + i * 160
        tier_base_z = tr + i * step_z

        cone = tag_fn(nodes.new("GeometryNodeMeshCone"))
        cone.location = (-600, ty)
        cone.inputs["Vertices"].default_value = 16
        cone.inputs["Side Segments"].default_value = 4 if profile_curve_node is not None else 1
        cone.inputs["Radius Top"].default_value = 0.0
        cone.inputs["Radius Bottom"].default_value = canopy_r * taper
        cone.inputs["Depth"].default_value = tier_h

        xform = tag_fn(nodes.new("GeometryNodeTransform"))
        xform.location = (-380, ty)
        # GeometryNodeMeshCone has its base at Z=0 and tip at Z=Depth (not centered at 0)
        xform.inputs["Translation"].default_value = (0.0, 0.0, tier_base_z)

        canopy_out = xform.outputs["Geometry"]
        links.new(cone.outputs["Mesh"], xform.inputs["Geometry"])

        if canopy_material is not None:
            c_mat = tag_fn(nodes.new("GeometryNodeSetMaterial"))
            c_mat.location = (-220, ty)
            c_mat.inputs["Material"].default_value = canopy_material
            links.new(canopy_out, c_mat.inputs["Geometry"])
            canopy_out = c_mat.outputs["Geometry"]
        tier_outs.append(canopy_out)

    trunk_out = _build_trunk_geometry(
        nodes, links, tag_fn, tr, canopy_diameter=canopy_r * 2.0,
        trunk_diameter_ratio=trunk_diameter_ratio,
        trunk_top_extra=tier_h * 0.45,
        profile_curve_node=profile_curve_node,
        y=y,
    )
    if len(tier_outs) > 1 or trunk_out is not None:
        join = tag_fn(nodes.new("GeometryNodeJoinGeometry"))
        join.location = (-80, y - 60)
        for tout in tier_outs:
            links.new(tout, join.inputs["Geometry"])
        canopy_joined = join.outputs["Geometry"]
        if profile_curve_node is not None:
            canopy_joined = _apply_profile_curve_taper(
                nodes, links, tag_fn, canopy_joined, profile_curve_node, z_min=0.0, z_max=1.0, y=y
            )
        if trunk_out is not None:
            join_all = tag_fn(nodes.new("GeometryNodeJoinGeometry"))
            join_all.location = (20, y - 60)
            links.new(trunk_out, join_all.inputs["Geometry"])
            links.new(canopy_joined, join_all.inputs["Geometry"])
            geom_out = join_all.outputs["Geometry"]
        else:
            geom_out = canopy_joined
    else:
        geom_out = tier_outs[0]
        if profile_curve_node is not None:
            geom_out = _apply_profile_curve_taper(
                nodes, links, tag_fn, geom_out, profile_curve_node, z_min=0.0, z_max=1.0, y=y
            )

    smooth = tag_fn(nodes.new("GeometryNodeSetShadeSmooth"))
    smooth.location = (120, y)
    smooth.inputs["Shade Smooth"].default_value = bool(shade_smooth)
    links.new(geom_out, smooth.inputs["Geometry"])

    to_inst = tag_fn(nodes.new("GeometryNodeGeometryToInstance"))
    to_inst.location = (260, y)
    links.new(smooth.outputs["Geometry"], to_inst.inputs["Geometry"])
    return to_inst.outputs["Instances"]


def build_card_instance(nodes, links, tag_fn, image, y=0, tint_blend='COLOR', tint_strength=0.0):
    aspect = 1.0
    if image is not None and image.size[0] > 0 and image.size[1] > 0:
        aspect = float(image.size[0]) / float(image.size[1])

    grid = tag_fn(nodes.new("GeometryNodeMeshGrid"))
    grid.location = (-780, y)
    grid.inputs["Size X"].default_value = aspect
    grid.inputs["Size Y"].default_value = 1.0
    grid.inputs["Vertices X"].default_value = 2
    grid.inputs["Vertices Y"].default_value = 2

    store_uv = tag_fn(nodes.new("GeometryNodeStoreNamedAttribute"))
    store_uv.data_type = 'FLOAT_VECTOR'
    store_uv.domain = 'CORNER'
    store_uv.location = (-580, y)
    store_uv.inputs["Name"].default_value = "UVMap"

    xform = tag_fn(nodes.new("GeometryNodeTransform"))
    xform.location = (-380, y)
    # Stand upright in XZ plane (front face normal = -Y), bottom at Z=0, height=1.0
    xform.inputs["Rotation"].default_value = (math.radians(90.0), 0.0, 0.0)
    xform.inputs["Translation"].default_value = (0.0, 0.0, 0.5)

    set_mat = tag_fn(nodes.new("GeometryNodeSetMaterial"))
    set_mat.location = (-180, y)
    set_mat.inputs["Material"].default_value = get_or_create_card_material(
        image, tint_blend=tint_blend, tint_strength=tint_strength
    )

    to_inst = tag_fn(nodes.new("GeometryNodeGeometryToInstance"))
    to_inst.location = (20, y)

    links.new(grid.outputs["Mesh"], store_uv.inputs["Geometry"])
    links.new(grid.outputs["UV Map"], store_uv.inputs["Value"])
    links.new(store_uv.outputs["Geometry"], xform.inputs["Geometry"])
    links.new(xform.outputs["Geometry"], set_mat.inputs["Geometry"])
    links.new(set_mat.outputs["Geometry"], to_inst.inputs["Geometry"])
    return to_inst.outputs["Instances"]


def build_object_instance(nodes, links, tag_fn, obj, y=0):
    obj_info = tag_fn(nodes.new("GeometryNodeObjectInfo"))
    obj_info.location = (-460, y)
    obj_info.transform_space = 'ORIGINAL'
    obj_info.inputs["Object"].default_value = obj
    obj_info.inputs["As Instance"].default_value = False

    to_inst = tag_fn(nodes.new("GeometryNodeGeometryToInstance"))
    to_inst.location = (-180, y)

    links.new(obj_info.outputs["Geometry"], to_inst.inputs["Geometry"])
    return to_inst.outputs["Instances"]


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def _open_folder_in_os(folder):
    if os.name == "nt":
        os.startfile(folder)
    else:
        import subprocess
        subprocess.Popen(["xdg-open", folder])


class TreeArrayCardDirItem(PropertyGroup):
    path: StringProperty(
        name="目录路径",
        description="Folder containing PNG/image cards (scanned recursively including all subfolders)",
        default="",
        subtype='DIR_PATH',
        update=_on_card_dir_changed,
    )
    enabled: BoolProperty(
        name="启用",
        description="Include this directory when scanning the card library",
        default=True,
        update=_on_card_dir_changed,
    )


class TreeArrayPreferences(AddonPreferences):
    bl_idname = __package__ or "tree_array"

    card_dirs: CollectionProperty(type=TreeArrayCardDirItem)
    card_dirs_index: IntProperty(default=0)
    include_default_card_dir: BoolProperty(
        name="包含内置资源目录 (assets/cards)",
        description="Also scan the built-in assets/cards folder alongside custom directories",
        default=True,
        update=_on_card_dir_changed,
    )

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        header = box.row(align=True)
        header.label(text="PNG 卡片资源库目录 (支持多个目录，递归扫描全部子文件夹)", icon='IMAGE_PLANE')
        header.operator("tree_array.refresh_card_library", text="刷新", icon='FILE_REFRESH')

        box.prop(self, "include_default_card_dir")
        if self.include_default_card_dir:
            sub = box.row(align=True)
            sub.label(text=f"内置目录: {get_default_card_dir()}", icon='LOCKED')
            op_open = sub.operator("tree_array.open_card_dir_item", text="", icon='FILE_FOLDER')
            op_open.directory = get_default_card_dir()

        box.separator(factor=0.5)
        for i, item in enumerate(self.card_dirs):
            row = box.row(align=True)
            row.prop(item, "enabled", text="")
            row.prop(item, "path", text="")
            op_open = row.operator("tree_array.open_card_dir_item", text="", icon='FILE_FOLDER')
            op_open.directory = item.path
            op_rm = row.operator("tree_array.remove_card_dir", text="", icon='X')
            op_rm.index = i

        btn_row = box.row(align=True)
        btn_row.operator("tree_array.add_card_dir", text="添加目录", icon='ADD')

        active_dirs = get_card_library_dirs(context)
        entries = scan_card_library(context)
        box.label(
            text=f"当前生效目录: {len(active_dirs)} 个 · 已扫描图片: {len(entries)} 张 (含全部子文件夹)",
            icon='INFO',
        )


class TREEARRAY_OT_add_card_dir(Operator):
    bl_idname = "tree_array.add_card_dir"
    bl_label = "添加卡片资源目录"
    bl_description = "Add a custom folder to scan recursively (including all subfolders) for PNG cards"

    directory: StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        prefs = get_addon_preferences(context)
        if prefs is None:
            self.report({'WARNING'}, "无法读取插件设置")
            return {'CANCELLED'}
        path = (self.directory or "").strip()
        if not path:
            item = prefs.card_dirs.add()
            item.enabled = True
            prefs.card_dirs_index = len(prefs.card_dirs) - 1
            return {'FINISHED'}

        norm_new = os.path.normcase(os.path.normpath(os.path.abspath(bpy.path.abspath(path))))
        for existing in prefs.card_dirs:
            ep = (existing.path or "").strip()
            if ep:
                norm_old = os.path.normcase(os.path.normpath(os.path.abspath(bpy.path.abspath(ep))))
                if norm_old == norm_new:
                    existing.enabled = True
                    _invalidate_cache()
                    scan_card_library(context, force=True)
                    self.report({'INFO'}, "该目录已存在，已确保启用")
                    return {'FINISHED'}

        item = prefs.card_dirs.add()
        item.path = path
        item.enabled = True
        prefs.card_dirs_index = len(prefs.card_dirs) - 1
        _invalidate_cache()
        entries = scan_card_library(context, force=True)
        self.report({'INFO'}, f"已添加目录，当前共扫描 {len(entries)} 张图片")
        return {'FINISHED'}


class TREEARRAY_OT_remove_card_dir(Operator):
    bl_idname = "tree_array.remove_card_dir"
    bl_label = "移除卡片资源目录"
    bl_description = "Remove this directory from Tree Array card library preferences"

    index: IntProperty(default=-1)

    def execute(self, context):
        prefs = get_addon_preferences(context)
        if prefs is None:
            return {'CANCELLED'}
        if 0 <= self.index < len(prefs.card_dirs):
            prefs.card_dirs.remove(self.index)
            prefs.card_dirs_index = max(0, min(prefs.card_dirs_index, len(prefs.card_dirs) - 1))
            _invalidate_cache()
            scan_card_library(context, force=True)
        return {'FINISHED'}


class TREEARRAY_OT_open_card_dir_item(Operator):
    bl_idname = "tree_array.open_card_dir_item"
    bl_label = "打开目录"
    bl_description = "Open this card library directory in the file explorer"

    directory: StringProperty(subtype='DIR_PATH')

    def execute(self, context):
        raw = (self.directory or "").strip()
        if not raw:
            self.report({'WARNING'}, "目录路径为空")
            return {'CANCELLED'}
        folder = os.path.normpath(bpy.path.abspath(raw))
        if not os.path.isdir(folder):
            self.report({'WARNING'}, f"目录不存在: {folder}")
            return {'CANCELLED'}
        try:
            _open_folder_in_os(folder)
        except Exception as exc:
            self.report({'WARNING'}, f"无法打开文件夹: {exc}")
            return {'CANCELLED'}
        return {'FINISHED'}


class TREEARRAY_OT_open_preferences(Operator):
    bl_idname = "tree_array.open_preferences"
    bl_label = "管理资源目录 (插件设置)"
    bl_description = "Open Tree Array add-on preferences to manage multiple card library directories"

    def execute(self, context):
        bpy.ops.screen.userpref_show('INVOKE_DEFAULT')
        context.preferences.active_section = 'ADDONS'
        pkg = __package__ or "tree_array"
        addon = context.preferences.addons.get(pkg)
        if addon is not None:
            try:
                bpy.ops.preferences.addon_show(module=pkg)
            except Exception:
                pass
        return {'FINISHED'}


class TREEARRAY_OT_refresh_card_library(Operator):
    bl_idname = "tree_array.refresh_card_library"
    bl_label = "刷新资源库"
    bl_description = "Rescan all configured PNG card resource folders (including subfolders)"

    def execute(self, context):
        entries = scan_card_library(context, force=True)
        self.report({'INFO'}, f"已扫描 {len(entries)} 张卡片贴图")
        return {'FINISHED'}


class TREEARRAY_OT_open_card_folder(Operator):
    bl_idname = "tree_array.open_card_folder"
    bl_label = "打开资源文件夹"
    bl_description = "Open the primary shared PNG card resource folder in the file explorer"

    def execute(self, context):
        folder = get_card_library_dir(context)
        os.makedirs(folder, exist_ok=True)
        try:
            _open_folder_in_os(folder)
        except Exception as exc:
            self.report({'WARNING'}, f"无法打开文件夹: {exc}")
            return {'CANCELLED'}
        return {'FINISHED'}


class TREEARRAY_OT_import_card_to_library(Operator):
    bl_idname = "tree_array.import_card_to_library"
    bl_label = "导入 PNG 到资源库"
    bl_description = "Copy a PNG image into the shared card resource folder"

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.png;*.tga;*.webp;*.jpg;*.jpeg", options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({'WARNING'}, "请选择有效的图片文件")
            return {'CANCELLED'}
        folder = get_card_library_dir(context)
        os.makedirs(folder, exist_ok=True)
        dst = os.path.join(folder, os.path.basename(self.filepath))
        if os.path.abspath(self.filepath) != os.path.abspath(dst):
            shutil.copy2(self.filepath, dst)
        scan_card_library(context, force=True)
        self.report({'INFO'}, f"已导入: {os.path.basename(dst)}")
        return {'FINISHED'}


class TREEARRAY_OT_add_card_from_library(Operator):
    bl_idname = "tree_array.add_card_from_library"
    bl_label = "添加卡片到当前列表"
    bl_description = "Add this PNG card from the shared library to the active Curve or Mesh scatter list"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(subtype='FILE_PATH')

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type in {'CURVE', 'MESH'}

    def execute(self, context):
        obj = context.active_object
        img = load_library_image(self.filepath)
        if img is None:
            self.report({'ERROR'}, f"无法加载图片: {self.filepath}")
            return {'CANCELLED'}

        if obj.type == 'CURVE':
            from . import get_tree_array_modifier, sync_node_tree
            if get_tree_array_modifier(obj) is None:
                bpy.ops.tree_array.add_modifier()
            s = obj.tree_array
            item = s.tree_objects.add()
            item.source_type = 'CARD'
            item.image = img
            item.weight = 100.0
            s.tree_objects_index = len(s.tree_objects) - 1
            sync_node_tree(obj)
            self.report({'INFO'}, f"已添加卡片 '{img.name}' 到曲线")
        elif obj.type == 'MESH':
            from . import mesh_scatter
            if mesh_scatter.get_mesh_scatter_modifier(obj) is None:
                bpy.ops.tree_array.add_mesh_modifier()
            item = mesh_scatter.add_mesh_item(obj, source_type='CARD', image=img)
            self.report({'INFO'}, f"已添加卡片 '{img.name}' 到网格 ({item.item_id})")
        return {'FINISHED'}


def draw_card_library_section(layout, context):
    """Draw the shared expandable PNG card library panel contents."""
    active_dirs = get_card_library_dirs(context)
    entries = scan_card_library(context)

    col = layout.column(align=True)
    row = col.row(align=True)
    row.label(text=f"目录: {len(active_dirs)} 个 · {len(entries)} 张", icon='IMAGE_PLANE')
    row.operator("tree_array.open_preferences", text="", icon='PREFERENCES')
    row.operator("tree_array.refresh_card_library", text="", icon='FILE_REFRESH')
    row.operator("tree_array.open_card_folder", text="", icon='FILE_FOLDER')

    col.operator("tree_array.import_card_to_library", icon='IMPORT')

    if not entries:
        box = layout.box()
        box.label(text="资源文件夹暂无 PNG 图片", icon='INFO')
        box.label(text="点击齿轮图标添加目录（含子文件夹）")
        return

    # Group cards by their innermost subfolder name and render each as a collapsible section
    groups = {}
    for e in entries:
        folder_name = e.get("folder") or os.path.basename(os.path.dirname(e["abs_path"])) or "未分类"
        groups.setdefault(folder_name, []).append(e)

    def _draw_group_grid(target_layout, group_entries):
        grid = target_layout.grid_flow(
            row_major=True, columns=3, even_columns=True, even_rows=False, align=True
        )
        for e in group_entries:
            cell = grid.box()
            cell_col = cell.column(align=True)
            icon_id = get_preview_icon_id(e["abs_path"])
            if icon_id:
                cell_col.template_icon(icon_value=icon_id, scale=4.0)
            else:
                cell_col.label(text="", icon='IMAGE_PLANE')
            label = e["name"]
            if len(label) > 10:
                label = label[:9] + "…"
            op = cell_col.operator(
                "tree_array.add_card_from_library",
                text=label,
                icon='ADD',
            )
            op.filepath = e["abs_path"]

    for folder_name in sorted(groups.keys(), key=lambda s: s.lower()):
        group_entries = groups[folder_name]
        if hasattr(layout, "panel"):
            panel_key = hashlib.md5(folder_name.encode("utf-8")).hexdigest()[:10]
            header, body = layout.panel(f"ta_card_grp_{panel_key}", default_closed=True)
            header.label(text=f"{folder_name} ({len(group_entries)})", icon='FILE_FOLDER')
            if body is not None:
                _draw_group_grid(body, group_entries)
        else:
            box = layout.box()
            box.label(text=f"{folder_name} ({len(group_entries)})", icon='FILE_FOLDER')
            _draw_group_grid(box, group_entries)


CLASSES = (
    TreeArrayCardDirItem,
    TreeArrayPreferences,
    TREEARRAY_OT_add_card_dir,
    TREEARRAY_OT_remove_card_dir,
    TREEARRAY_OT_open_card_dir_item,
    TREEARRAY_OT_open_preferences,
    TREEARRAY_OT_refresh_card_library,
    TREEARRAY_OT_open_card_folder,
    TREEARRAY_OT_import_card_to_library,
    TREEARRAY_OT_add_card_from_library,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.tree_array_card_dir = StringProperty(
        name="PNG Card 资源文件夹",
        description="Optional custom folder for shared tree/plant PNG cards (empty = built-in assets/cards)",
        default="",
        subtype='DIR_PATH',
    )


def unregister():
    clear_previews()
    if hasattr(bpy.types.Scene, "tree_array_card_dir"):
        del bpy.types.Scene.tree_array_card_dir
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

import colorsys
import math
import random
import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, PropertyGroup, UIList

from . import brush_paint, card_library

MESH_MODIFIER_NAME = "Tree Array Mesh"
MESH_NODE_GROUP_PREFIX = "TreeArray_MeshGN"

NODE_M_GROUP_IN = "TA_M_GroupInput"
NODE_M_GROUP_OUT = "TA_M_GroupOutput"
NODE_M_KEEP_SWITCH = "TA_M_KeepMeshSwitch"
NODE_M_JOIN_FINAL = "TA_M_JoinFinal"
NODE_M_ACTIVE_CAM = "TA_M_ActiveCam"
NODE_M_CAM_INFO = "TA_M_CamInfo"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_mesh_scatter_modifier(obj):
    if obj is None or obj.type != 'MESH':
        return None
    mod = obj.modifiers.get(MESH_MODIFIER_NAME)
    if mod and mod.type == 'NODES' and mod.node_group:
        return mod
    for m in obj.modifiers:
        if m.type == 'NODES' and m.node_group and m.node_group.get("is_tree_array_mesh"):
            return m
    return None


def get_mesh_node_tree(obj):
    mod = get_mesh_scatter_modifier(obj)
    return mod.node_group if mod else None


def get_item_curve_node(obj, item, target='SCALE'):
    ng = get_mesh_node_tree(obj)
    if ng is None or item is None or not item.item_id:
        return None
    suffix_map = {
        'SCALE': "ScaleCurve",
        'ROT': "RotCurve",
        'PROFILE': "ProfileCurve",
    }
    suffix = suffix_map.get(target, "ScaleCurve")
    return ng.nodes.get(f"TA_M_{item.item_id}_{suffix}")


def _ensure_item_curve_node(ng, item, target='SCALE', y_offset=0):
    suffix_map = {
        'SCALE': "ScaleCurve",
        'ROT': "RotCurve",
        'PROFILE': "ProfileCurve",
    }
    suffix = suffix_map.get(target, "ScaleCurve")
    name = f"TA_M_{item.item_id}_{suffix}"
    node = ng.nodes.get(name)
    if node is None:
        node = ng.nodes.new("ShaderNodeFloatCurve")
        node.name = name
        node.label = f"{item.item_id} {target.title()} Curve"
        node.location = (200, y_offset)
        curve_data = node.mapping.curves[0]
        if target == 'SCALE':
            curve_data.points[0].location = (0.0, 0.25)
            curve_data.points[1].location = (1.0, 1.0)
        elif target == 'PROFILE':
            # Default subtle taper: wider base (1.1) -> narrower top (0.65)
            curve_data.points[0].location = (0.0, 1.1)
            curve_data.points[1].location = (1.0, 0.65)
        else:
            curve_data.points[0].location = (0.0, 0.0)
            curve_data.points[1].location = (1.0, 1.0)
        node.mapping.use_clip = True
        node.mapping.clip_min_x = 0.0
        node.mapping.clip_max_x = 1.0
        node.mapping.clip_min_y = 0.0
        node.mapping.clip_max_y = 2.0 if target == 'PROFILE' else 1.0
        node.mapping.update()
    node["ta_mesh_curve_owner"] = item.item_id
    return node


def _build_base_mesh_node_group(obj):
    ng = bpy.data.node_groups.new(f"{MESH_NODE_GROUP_PREFIX}_{obj.name}", "GeometryNodeTree")
    ng["is_tree_array_mesh"] = True

    ng.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    nodes = ng.nodes
    links = ng.links

    g_in = nodes.new("NodeGroupInput")
    g_in.name = NODE_M_GROUP_IN
    g_in.location = (-1200, 0)

    g_out = nodes.new("NodeGroupOutput")
    g_out.name = NODE_M_GROUP_OUT
    g_out.location = (1600, 0)

    keep_switch = nodes.new("GeometryNodeSwitch")
    keep_switch.name = NODE_M_KEEP_SWITCH
    keep_switch.input_type = 'GEOMETRY'
    keep_switch.location = (1200, -320)

    join_final = nodes.new("GeometryNodeJoinGeometry")
    join_final.name = NODE_M_JOIN_FINAL
    join_final.location = (1400, 0)

    active_cam = nodes.new("GeometryNodeInputActiveCamera")
    active_cam.name = NODE_M_ACTIVE_CAM
    active_cam.location = (-200, -520)

    cam_info = nodes.new("GeometryNodeObjectInfo")
    cam_info.name = NODE_M_CAM_INFO
    cam_info.transform_space = 'RELATIVE'
    cam_info.location = (20, -520)

    links.new(active_cam.outputs["Active Camera"], cam_info.inputs["Object"])
    links.new(g_in.outputs["Geometry"], keep_switch.inputs["True"])
    links.new(keep_switch.outputs["Output"], join_final.inputs["Geometry"])
    links.new(join_final.outputs["Geometry"], g_out.inputs["Geometry"])

    return ng


def sync_mesh_node_tree(obj):
    """Rebuild dynamic per-item scatter branches while preserving each item's Scale/Rot curves."""
    if obj is None or obj.type != 'MESH':
        return
    ng = get_mesh_node_tree(obj)
    if ng is None:
        return

    s = obj.tree_array_mesh
    nodes = ng.nodes
    links = ng.links

    g_in = nodes.get(NODE_M_GROUP_IN)
    join_final = nodes.get(NODE_M_JOIN_FINAL)
    keep_switch = nodes.get(NODE_M_KEEP_SWITCH)
    cam_info = nodes.get(NODE_M_CAM_INFO)
    if not (g_in and join_final and keep_switch and cam_info):
        return

    keep_switch.inputs["Switch"].default_value = s.keep_mesh

    # Ensure UV map exists
    uv_name = brush_paint.ensure_mesh_uv_map(obj, s.uv_map_name)

    # Remove old dynamic nodes (but keep persistent FloatCurve nodes for active items)
    active_ids = {it.item_id for it in s.items if it.item_id}
    for n in [n for n in nodes if n.get("ta_mesh_dynamic")]:
        nodes.remove(n)
    for n in [n for n in nodes if n.get("ta_mesh_curve_owner") and n["ta_mesh_curve_owner"] not in active_ids]:
        nodes.remove(n)

    # Clear dynamic links into join_final, keep only keep_switch
    for lnk in list(join_final.inputs["Geometry"].links):
        if lnk.from_node != keep_switch:
            links.remove(lnk)

    y_base = 400
    for idx, item in enumerate(s.items):
        if not item.enabled:
            continue
        if item.source_type == 'OBJECT' and item.obj is None:
            continue

        y = y_base - idx * 900
        # Always ensure persistent curve nodes exist even if source/mask changes
        scale_curve = _ensure_item_curve_node(ng, item, 'SCALE', y - 120)
        rot_curve = _ensure_item_curve_node(ng, item, 'ROT', y - 420)
        profile_curve = _ensure_item_curve_node(ng, item, 'PROFILE', y - 720)
        active_profile = profile_curve if (item.use_profile_curve and item.source_type in {'ELLIPSOID', 'CONE'}) else None

        def tag(node, _y=y):
            node["ta_mesh_dynamic"] = True
            return node

        # Source geometry -> instance socket (shared builders from card_library!)
        canopy_mat = None
        if item.source_type in {'ELLIPSOID', 'CONE'}:
            mat_name = f"TA_UVSampledColor_{item.item_id}" if item.color_image is not None else f"TA_ItemColor_{item.item_id}"
            canopy_mat = card_library.get_or_create_uv_color_material(
                mat_name,
                default_color=(0.22, 0.58, 0.24, 1.0),
            )
            attr_node = next((n for n in canopy_mat.node_tree.nodes if n.type == 'ATTRIBUTE'), None)
            bsdf = next((n for n in canopy_mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if attr_node and bsdf:
                canopy_mat.node_tree.links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])

        if item.source_type == 'ELLIPSOID':
            src_sock = card_library.build_ellipsoid_instance(
                nodes, links, tag, y=y + 180,
                trunk_ratio=item.trunk_ratio,
                trunk_diameter_ratio=item.trunk_diameter_ratio,
                canopy_tiers=item.canopy_tiers,
                canopy_overlap=item.canopy_overlap,
                canopy_material=canopy_mat,
                shade_smooth=item.shade_smooth,
                profile_curve_node=active_profile,
            )
        elif item.source_type == 'CONE':
            src_sock = card_library.build_cone_instance(
                nodes, links, tag, y=y + 180,
                trunk_ratio=item.trunk_ratio,
                trunk_diameter_ratio=item.trunk_diameter_ratio,
                canopy_tiers=item.canopy_tiers,
                canopy_overlap=item.canopy_overlap,
                canopy_material=canopy_mat,
                shade_smooth=item.shade_smooth,
                profile_curve_node=active_profile,
            )
        elif item.source_type == 'CARD':
            use_tint = item.color_image is not None and item.card_tint_strength > 1e-4
            src_sock = card_library.build_card_instance(
                nodes, links, tag, item.image, y=y + 180,
                tint_blend=item.card_tint_blend,
                tint_strength=(item.card_tint_strength if use_tint else 0.0),
            )
        else:
            src_sock = card_library.build_object_instance(nodes, links, tag, item.obj, y=y + 180)

        # UV Attribute node
        uv_attr = tag(nodes.new("GeometryNodeInputNamedAttribute"))
        uv_attr.data_type = 'FLOAT_VECTOR'
        uv_attr.location = (-1040, y - 60)
        uv_attr.inputs["Name"].default_value = uv_name

        # Build candidate points branch based on distribute_method
        valid_sock = None
        uv_sample_sock = uv_attr.outputs["Attribute"]
        points_sock = None

        if item.distribute_method == 'SIMPLE_XY':
            # Simple regular grid array directly along the object's local XY plane
            nx = max(1, int(item.simple_count_x))
            ny = max(1, int(item.simple_count_y))
            sx = max(0.05, float(item.array_spacing_x))
            sy = max(0.05, float(item.array_spacing_y))

            simple_grid = tag(nodes.new("GeometryNodeMeshGrid"))
            simple_grid.location = (-560, y - 40)
            simple_grid.inputs["Size X"].default_value = max(0.0, (nx - 1) * sx)
            simple_grid.inputs["Size Y"].default_value = max(0.0, (ny - 1) * sy)
            simple_grid.inputs["Vertices X"].default_value = max(2, nx)
            simple_grid.inputs["Vertices Y"].default_value = max(2, ny)

            simple_pts = tag(nodes.new("GeometryNodeMeshToPoints"))
            simple_pts.location = (-360, y - 40)
            links.new(simple_grid.outputs["Mesh"], simple_pts.inputs["Mesh"])

            cap_uv = tag(nodes.new("GeometryNodeCaptureAttribute"))
            cap_uv.domain = 'POINT'
            cap_uv.capture_items.new('VECTOR', name="SimpleUV")
            cap_uv.location = (-160, y - 40)
            links.new(simple_pts.outputs["Points"], cap_uv.inputs["Geometry"])
            links.new(simple_grid.outputs["UV Map"], cap_uv.inputs["SimpleUV"])

            points_sock = cap_uv.outputs["Geometry"]
            uv_sample_sock = cap_uv.outputs["SimpleUV"]

        elif item.distribute_method == 'XY_GRID':
            # Bounding box -> regular XY grid -> raycast down onto mesh surface
            bbox = tag(nodes.new("GeometryNodeBoundBox"))
            bbox.location = (-1040, y + 180)
            links.new(g_in.outputs["Geometry"], bbox.inputs["Geometry"])

            bb_sub = tag(nodes.new("ShaderNodeVectorMath"))
            bb_sub.operation = 'SUBTRACT'
            bb_sub.location = (-860, y + 220)
            links.new(bbox.outputs["Max"], bb_sub.inputs[0])
            links.new(bbox.outputs["Min"], bb_sub.inputs[1])

            bb_sep = tag(nodes.new("ShaderNodeSeparateXYZ"))
            bb_sep.location = (-700, y + 220)
            links.new(bb_sub.outputs["Vector"], bb_sep.inputs["Vector"])

            bb_add = tag(nodes.new("ShaderNodeVectorMath"))
            bb_add.operation = 'ADD'
            bb_add.location = (-860, y + 60)
            links.new(bbox.outputs["Max"], bb_add.inputs[0])
            links.new(bbox.outputs["Min"], bb_add.inputs[1])

            bb_mid = tag(nodes.new("ShaderNodeVectorMath"))
            bb_mid.operation = 'SCALE'
            bb_mid.location = (-700, y + 60)
            bb_mid.inputs["Scale"].default_value = 0.5
            links.new(bb_add.outputs["Vector"], bb_mid.inputs[0])

            mid_sep = tag(nodes.new("ShaderNodeSeparateXYZ"))
            mid_sep.location = (-540, y + 60)
            links.new(bb_mid.outputs["Vector"], mid_sep.inputs["Vector"])

            max_sep = tag(nodes.new("ShaderNodeSeparateXYZ"))
            max_sep.location = (-700, y - 80)
            links.new(bbox.outputs["Max"], max_sep.inputs["Vector"])

            z_top = tag(nodes.new("ShaderNodeMath"))
            z_top.operation = 'ADD'
            z_top.location = (-540, y - 80)
            z_top.inputs[1].default_value = 10.0
            links.new(max_sep.outputs["Z"], z_top.inputs[0])

            grid_center = tag(nodes.new("ShaderNodeCombineXYZ"))
            grid_center.location = (-380, y + 20)
            links.new(mid_sep.outputs["X"], grid_center.inputs["X"])
            links.new(mid_sep.outputs["Y"], grid_center.inputs["Y"])
            links.new(z_top.outputs["Value"], grid_center.inputs["Z"])

            def _make_count(size_sock, spacing, loc_y):
                div = tag(nodes.new("ShaderNodeMath"))
                div.operation = 'DIVIDE'
                div.location = (-540, loc_y)
                div.inputs[1].default_value = max(0.05, float(spacing))
                links.new(size_sock, div.inputs[0])
                flr = tag(nodes.new("ShaderNodeMath"))
                flr.operation = 'FLOOR'
                flr.location = (-380, loc_y)
                links.new(div.outputs["Value"], flr.inputs[0])
                add1 = tag(nodes.new("ShaderNodeMath"))
                add1.operation = 'ADD'
                add1.location = (-220, loc_y)
                add1.inputs[1].default_value = 1.0
                links.new(flr.outputs["Value"], add1.inputs[0])
                mx = tag(nodes.new("ShaderNodeMath"))
                mx.operation = 'MAXIMUM'
                mx.location = (-60, loc_y)
                mx.inputs[1].default_value = 2.0
                links.new(add1.outputs["Value"], mx.inputs[0])
                return mx.outputs["Value"]

            cnt_x = _make_count(bb_sep.outputs["X"], item.array_spacing_x, y + 280)
            cnt_y = _make_count(bb_sep.outputs["Y"], item.array_spacing_y, y + 140)

            xy_grid = tag(nodes.new("GeometryNodeMeshGrid"))
            xy_grid.location = (-240, y - 40)
            links.new(bb_sep.outputs["X"], xy_grid.inputs["Size X"])
            links.new(bb_sep.outputs["Y"], xy_grid.inputs["Size Y"])
            links.new(cnt_x, xy_grid.inputs["Vertices X"])
            links.new(cnt_y, xy_grid.inputs["Vertices Y"])

            grid_to_pts = tag(nodes.new("GeometryNodeMeshToPoints"))
            grid_to_pts.location = (-80, y - 40)
            links.new(xy_grid.outputs["Mesh"], grid_to_pts.inputs["Mesh"])

            grid_move = tag(nodes.new("GeometryNodeTransform"))
            grid_move.location = (80, y - 40)
            links.new(grid_to_pts.outputs["Points"], grid_move.inputs["Geometry"])
            links.new(grid_center.outputs["Vector"], grid_move.inputs["Translation"])

            ray = tag(nodes.new("GeometryNodeRaycast"))
            ray.data_type = 'FLOAT_VECTOR'
            ray.location = (260, y - 100)
            ray.inputs["Ray Direction"].default_value = (0.0, 0.0, -1.0)
            ray.inputs["Ray Length"].default_value = 10000.0
            links.new(g_in.outputs["Geometry"], ray.inputs["Target Geometry"])
            links.new(uv_attr.outputs["Attribute"], ray.inputs["Attribute"])

            set_pos = tag(nodes.new("GeometryNodeSetPosition"))
            set_pos.location = (440, y - 40)
            links.new(grid_move.outputs["Geometry"], set_pos.inputs["Geometry"])
            links.new(ray.outputs["Hit Position"], set_pos.inputs["Position"])

            # Capture Hit UV onto the projected points so ImageTexture reads exact surface UV
            cap_uv = tag(nodes.new("GeometryNodeCaptureAttribute"))
            cap_uv.domain = 'POINT'
            cap_uv.capture_items.new('VECTOR', name="HitUV")
            cap_uv.location = (600, y - 40)
            links.new(set_pos.outputs["Geometry"], cap_uv.inputs["Geometry"])
            links.new(ray.outputs["Attribute"], cap_uv.inputs["HitUV"])

            cap_hit = tag(nodes.new("GeometryNodeCaptureAttribute"))
            cap_hit.domain = 'POINT'
            cap_hit.capture_items.new('BOOLEAN', name="IsHit")
            cap_hit.location = (760, y - 40)
            links.new(cap_uv.outputs["Geometry"], cap_hit.inputs["Geometry"])
            links.new(ray.outputs["Is Hit"], cap_hit.inputs["IsHit"])

            points_sock = cap_hit.outputs["Geometry"]
            uv_sample_sock = cap_uv.outputs["HitUV"]
            valid_sock = cap_hit.outputs["IsHit"]

        elif item.distribute_method == 'UV_GRID':
            # Regular grid in UV [0,1]x[0,1] mapped onto 3D surface via Sample UV Surface
            uv_grid = tag(nodes.new("GeometryNodeMeshGrid"))
            uv_grid.location = (-560, y - 40)
            uv_grid.inputs["Size X"].default_value = 1.0
            uv_grid.inputs["Size Y"].default_value = 1.0
            uv_grid.inputs["Vertices X"].default_value = max(2, int(item.uv_count_u))
            uv_grid.inputs["Vertices Y"].default_value = max(2, int(item.uv_count_v))

            uv_pts = tag(nodes.new("GeometryNodeMeshToPoints"))
            uv_pts.location = (-380, y - 40)
            links.new(uv_grid.outputs["Mesh"], uv_pts.inputs["Mesh"])

            uv_shift = tag(nodes.new("GeometryNodeTransform"))
            uv_shift.location = (-200, y - 40)
            uv_shift.inputs["Translation"].default_value = (0.5, 0.5, 0.0)
            links.new(uv_pts.outputs["Points"], uv_shift.inputs["Geometry"])

            uv_pos = tag(nodes.new("GeometryNodeInputPosition"))
            uv_pos.location = (-200, y - 220)

            cap_uv = tag(nodes.new("GeometryNodeCaptureAttribute"))
            cap_uv.domain = 'POINT'
            cap_uv.capture_items.new('VECTOR', name="GridUV")
            cap_uv.location = (-20, y - 40)
            links.new(uv_shift.outputs["Geometry"], cap_uv.inputs["Geometry"])
            links.new(uv_pos.outputs["Position"], cap_uv.inputs["GridUV"])

            sample_uv = tag(nodes.new("GeometryNodeSampleUVSurface"))
            sample_uv.data_type = 'FLOAT_VECTOR'
            sample_uv.location = (180, y - 160)
            pos_src = tag(nodes.new("GeometryNodeInputPosition"))
            pos_src.location = (0, y - 260)
            links.new(g_in.outputs["Geometry"], sample_uv.inputs["Mesh"])
            links.new(pos_src.outputs["Position"], sample_uv.inputs["Value"])
            links.new(uv_attr.outputs["Attribute"], sample_uv.inputs["UV Map"])
            links.new(cap_uv.outputs["GridUV"], sample_uv.inputs["Sample UV"])

            set_pos = tag(nodes.new("GeometryNodeSetPosition"))
            set_pos.location = (400, y - 40)
            links.new(cap_uv.outputs["Geometry"], set_pos.inputs["Geometry"])
            links.new(sample_uv.outputs["Value"], set_pos.inputs["Position"])

            points_sock = set_pos.outputs["Geometry"]
            uv_sample_sock = cap_uv.outputs["GridUV"]
            valid_sock = sample_uv.outputs["Is Valid"]

        else:
            # RANDOM or POISSON Distribute Points on Faces
            dist = tag(nodes.new("GeometryNodeDistributePointsOnFaces"))
            dist.distribute_method = item.distribute_method
            dist.location = (-240, y - 40)
            dist.inputs["Seed"].default_value = item.seed
            if item.distribute_method == 'POISSON':
                dist.inputs["Distance Min"].default_value = max(0.05, item.distance_min)
                dist.inputs["Density Max"].default_value = max(0.0, item.density)
                dist.inputs["Density Factor"].default_value = 1.0
            else:
                dist.inputs["Density"].default_value = max(0.0, item.density)

            links.new(g_in.outputs["Geometry"], dist.inputs["Mesh"])
            points_sock = dist.outputs["Points"]

        # Grayscale mask texture node (controls density, range, scale curve, rot curve)
        mask_tex = tag(nodes.new("GeometryNodeImageTexture"))
        mask_tex.extension = 'CLIP'
        mask_tex.interpolation = 'Linear'
        mask_tex.location = (-660, y - 260)
        if item.mask_image is not None:
            mask_tex.inputs["Image"].default_value = item.mask_image
        links.new(uv_sample_sock, mask_tex.inputs["Vector"])

        is_array_mode = item.distribute_method in {'XY_GRID', 'UV_GRID', 'SIMPLE_XY'}
        use_density_prob = (not is_array_mode) or item.array_use_density_prob

        # Per-point selection using grayscale mask (+ optional validity for array modes)
        if item.mask_image is not None:
            sel_thresh = tag(nodes.new("FunctionNodeCompare"))
            sel_thresh.data_type = 'FLOAT'
            sel_thresh.operation = 'GREATER_THAN'
            sel_thresh.location = (-40, y + 60)
            sel_thresh.inputs["B"].default_value = max(0.0, item.density_threshold)
            links.new(mask_tex.outputs["Color"], sel_thresh.inputs["A"])
            sel_sock = sel_thresh.outputs["Result"]

            if use_density_prob:
                rand_prob = tag(nodes.new("FunctionNodeRandomValue"))
                rand_prob.data_type = 'FLOAT'
                rand_prob.location = (-240, y + 180)
                rand_prob.inputs["Min"].default_value = 0.0
                rand_prob.inputs["Max"].default_value = 1.0
                rand_prob.inputs["Seed"].default_value = item.seed + 991

                sel_prob = tag(nodes.new("FunctionNodeCompare"))
                sel_prob.data_type = 'FLOAT'
                sel_prob.operation = 'LESS_EQUAL'
                sel_prob.location = (-40, y + 180)
                links.new(rand_prob.outputs["Value"], sel_prob.inputs["A"])
                links.new(mask_tex.outputs["Color"], sel_prob.inputs["B"])

                sel_and = tag(nodes.new("FunctionNodeBooleanMath"))
                sel_and.operation = 'AND'
                sel_and.location = (160, y + 120)
                links.new(sel_sock, sel_and.inputs[0])
                links.new(sel_prob.outputs["Result"], sel_and.inputs[1])
                sel_sock = sel_and.outputs["Boolean"]

            gray_sock = mask_tex.outputs["Color"]
        else:
            gray_val = tag(nodes.new("ShaderNodeValue"))
            gray_val.location = (-40, y + 60)
            gray_val.outputs[0].default_value = 1.0
            gray_sock = gray_val.outputs[0]
            sel_sock = None

        if valid_sock is not None:
            if sel_sock is not None:
                v_and = tag(nodes.new("FunctionNodeBooleanMath"))
                v_and.operation = 'AND'
                v_and.location = (320, y + 120)
                links.new(sel_sock, v_and.inputs[0])
                links.new(valid_sock, v_and.inputs[1])
                sel_sock = v_and.outputs["Boolean"]
            else:
                sel_sock = valid_sock

        # Disconnect stale links on persistent curve nodes before relinking
        for cnode in (scale_curve, rot_curve):
            for lnk in list(cnode.inputs["Value"].links):
                links.remove(lnk)

        # Evaluate grayscale mask on distributed points via interpolated UV
        links.new(gray_sock, scale_curve.inputs["Value"])
        links.new(gray_sock, rot_curve.inputs["Value"])

        # Scale mapping: ScaleCurve(gray) [0,1] -> [scale_min, scale_max]
        scale_map = tag(nodes.new("ShaderNodeMapRange"))
        scale_map.clamp = True
        scale_map.location = (480, y - 120)
        scale_map.inputs["From Min"].default_value = 0.0
        scale_map.inputs["From Max"].default_value = 1.0
        scale_map.inputs["To Min"].default_value = item.scale_min
        scale_map.inputs["To Max"].default_value = item.scale_max
        links.new(scale_curve.outputs["Value"], scale_map.inputs["Value"])

        if item.scale_mode == 'UNIFORM':
            scale_vec = tag(nodes.new("ShaderNodeCombineXYZ"))
            scale_vec.location = (700, y - 120)
            links.new(scale_map.outputs["Result"], scale_vec.inputs["X"])
            links.new(scale_map.outputs["Result"], scale_vec.inputs["Y"])
            links.new(scale_map.outputs["Result"], scale_vec.inputs["Z"])
        else:
            scale_vec = tag(nodes.new("ShaderNodeCombineXYZ"))
            scale_vec.location = (700, y - 120)
            scale_vec.inputs["X"].default_value = item.width_scale
            scale_vec.inputs["Y"].default_value = item.width_scale
            links.new(scale_map.outputs["Result"], scale_vec.inputs["Z"])

        # Rotation mapping: RotCurve(gray) [0,1] -> [radians(rot_min), radians(rot_max)] (+ optional jitter)
        rot_map = tag(nodes.new("ShaderNodeMapRange"))
        rot_map.clamp = True
        rot_map.location = (480, y - 420)
        rot_map.inputs["From Min"].default_value = 0.0
        rot_map.inputs["From Max"].default_value = 1.0
        rot_map.inputs["To Min"].default_value = math.radians(item.rot_min)
        rot_map.inputs["To Max"].default_value = math.radians(item.rot_max)
        links.new(rot_curve.outputs["Value"], rot_map.inputs["Value"])

        rot_val_sock = rot_map.outputs["Result"]
        if item.random_rot_jitter > 0.0:
            jitter = tag(nodes.new("FunctionNodeRandomValue"))
            jitter.data_type = 'FLOAT'
            jitter.location = (480, y - 620)
            half = math.radians(item.random_rot_jitter) * 0.5
            jitter.inputs["Min"].default_value = -half
            jitter.inputs["Max"].default_value = half
            jitter.inputs["Seed"].default_value = item.seed + 505

            rot_add = tag(nodes.new("ShaderNodeMath"))
            rot_add.operation = 'ADD'
            rot_add.location = (660, y - 460)
            links.new(rot_map.outputs["Result"], rot_add.inputs[0])
            links.new(jitter.outputs["Value"], rot_add.inputs[1])
            rot_val_sock = rot_add.outputs["Value"]

        if item.source_type == 'CARD':
            pt_pos = tag(nodes.new("GeometryNodeInputPosition"))
            pt_pos.location = (480, y - 760)
            cam_sub = tag(nodes.new("ShaderNodeVectorMath"))
            cam_sub.operation = 'SUBTRACT'
            cam_sub.location = (660, y - 720)
            links.new(pt_pos.outputs["Position"], cam_sub.inputs[0])
            links.new(cam_info.outputs["Location"], cam_sub.inputs[1])

            align = tag(nodes.new("FunctionNodeAlignRotationToVector"))
            align.axis = 'Y'
            align.pivot_axis = 'Z' if item.card_lock_z else 'AUTO'
            align.location = (820, y - 640)
            links.new(cam_sub.outputs["Vector"], align.inputs["Vector"])

            card_comb = tag(nodes.new("ShaderNodeCombineXYZ"))
            card_comb.location = (820, y - 460)
            links.new(rot_val_sock, card_comb.inputs["Y"])

            card_rot = tag(nodes.new("FunctionNodeRotateRotation"))
            card_rot.rotation_space = 'LOCAL'
            card_rot.location = (980, y - 520)
            links.new(align.outputs["Rotation"], card_rot.inputs["Rotation"])
            links.new(card_comb.outputs["Vector"], card_rot.inputs["Rotate By"])
            rot_out_sock = card_rot.outputs["Rotation"]
        else:
            comb_rot = tag(nodes.new("ShaderNodeCombineXYZ"))
            comb_rot.location = (840, y - 420)
            links.new(rot_val_sock, comb_rot.inputs[item.rot_axis])
            rot_out_sock = comb_rot.outputs["Vector"]

        # Instance on Points
        inst = tag(nodes.new("GeometryNodeInstanceOnPoints"))
        inst.location = (1040, y - 80)
        inst.inputs["Pick Instance"].default_value = False
        links.new(points_sock, inst.inputs["Points"])
        if sel_sock is not None:
            links.new(sel_sock, inst.inputs["Selection"])
        links.new(src_sock, inst.inputs["Instance"])
        links.new(scale_vec.outputs["Vector"], inst.inputs["Scale"])
        links.new(rot_out_sock, inst.inputs["Rotation"])

        inst_out_sock = inst.outputs["Instances"]

        # Store per-instance color attribute 'ta_color' sampled from item.color_image at spawn UV
        # (for Cards, only needed when tinting is active)
        need_ta_color = (item.source_type != 'CARD') or (item.color_image is not None and item.card_tint_strength > 1e-4)
        if need_ta_color:
            store_col = tag(nodes.new("GeometryNodeStoreNamedAttribute"))
            store_col.data_type = 'FLOAT_COLOR'
            store_col.domain = 'INSTANCE'
            store_col.location = (1220, y - 80)
            store_col.inputs["Name"].default_value = "ta_color"
            links.new(inst_out_sock, store_col.inputs["Geometry"])
            if item.color_image is not None:
                col_tex = tag(nodes.new("GeometryNodeImageTexture"))
                col_tex.extension = 'CLIP'
                col_tex.interpolation = 'Linear'
                col_tex.location = (1040, y - 340)
                col_tex.inputs["Image"].default_value = item.color_image
                links.new(uv_sample_sock, col_tex.inputs["Vector"])
                links.new(col_tex.outputs["Color"], store_col.inputs["Value"])
            else:
                store_col.inputs["Value"].default_value = (
                    float(item.mask_color[0]),
                    float(item.mask_color[1]),
                    float(item.mask_color[2]),
                    1.0,
                )
            inst_out_sock = store_col.outputs["Geometry"]

        links.new(inst_out_sock, join_final.inputs["Geometry"])

    ng.interface_update(bpy.context)
    ng.update_tag()
    obj.update_tag()


def apply_mesh_curve_preset(obj, item, target, preset):
    node = get_item_curve_node(obj, item, target)
    if node is None:
        return
    curve = node.mapping.curves[0]
    points = curve.points
    while len(points) > 2:
        points.remove(points[-1])

    if target == 'PROFILE':
        if preset == 'FLAT':
            pts = [(0.0, 1.0), (1.0, 1.0)]
        elif preset == 'TAPER':
            pts = [(0.0, 1.15), (1.0, 0.5)]
        elif preset == 'SPINDLE':
            pts = [(0.0, 0.75), (0.45, 1.25), (1.0, 0.5)]
        elif preset == 'OAK':
            pts = [(0.0, 0.8), (0.3, 0.65), (0.7, 1.3), (1.0, 0.75)]
        else:
            pts = [(0.0, 1.1), (1.0, 0.65)]
    elif preset == 'FLAT':
        pts = [(0.0, 1.0), (1.0, 1.0)]
    elif preset == 'ASCEND':
        pts = [(0.0, 0.2), (1.0, 1.0)]
    elif preset == 'DESCEND':
        pts = [(0.0, 1.0), (1.0, 0.2)]
    elif preset == 'ARCH':
        pts = [(0.0, 0.2), (0.5, 1.0), (1.0, 0.2)]
    elif preset == 'WAVE':
        pts = [(0.0, 0.25), (0.25, 0.95), (0.5, 0.25), (0.75, 0.95), (1.0, 0.25)]
    else:
        pts = [(0.0, 0.25), (1.0, 1.0)]

    points[0].location = pts[0]
    points[1].location = pts[-1]
    for pt in pts[1:-1]:
        p = points.new(pt[0], pt[1])
        p.handle_type = 'AUTO'
    points[0].handle_type = 'AUTO'
    points[-1].handle_type = 'AUTO'
    node.mapping.update()
    node.id_data.update_tag()
    obj.update_tag()


def _random_mask_color():
    """Generate a vibrant, easily distinguishable random RGB color."""
    hue = random.random()
    return colorsys.hsv_to_rgb(hue, 0.75, 0.95)


def add_mesh_item(obj, source_type='ELLIPSOID', src_obj=None, image=None, fill_value=0.5):
    """Add a new scatter item with its own unique item_id, random display color, and fresh grayscale mask."""
    s = obj.tree_array_mesh
    item_id = f"m{s.next_item_id}"
    s.next_item_id += 1

    item = s.items.add()
    item.item_id = item_id
    item.source_type = source_type
    item.obj = src_obj
    item.image = image
    item.seed = s.next_item_id * 7
    item.mask_color = _random_mask_color()
    # Cards rotate in-plane around camera-facing Y; default to 0° so they stay upright!
    if source_type == 'CARD':
        item.rot_min = 0.0
        item.rot_max = 0.0

    brush_paint.ensure_mesh_uv_map(obj, s.uv_map_name)
    mask_name = f"TA_Mask_{obj.name}_{item_id}"
    item.mask_image = brush_paint.create_grayscale_mask_image(
        mask_name,
        size=item.mask_resolution,
        fill_value=fill_value,
    )
    s.items_index = len(s.items) - 1
    sync_mesh_node_tree(obj)
    if s.preview_mask:
        brush_paint.set_mask_preview_material(obj, item.mask_image, True, tint_color=item.mask_color)
    return item


def _on_source_type_update(self, context):
    # Prevent flipping a newly switched CARD upside-down when it had the 3D 0..360° default
    if self.source_type == 'CARD' and abs(self.rot_min) < 1e-4 and abs(self.rot_max - 360.0) < 1e-4:
        self.rot_min = 0.0
        self.rot_max = 0.0
    _on_mesh_setting_update(self, context)


def _on_mesh_setting_update(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.type == 'MESH':
        sync_mesh_node_tree(obj)


def _on_mask_color_update(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.type == 'MESH':
        s = obj.tree_array_mesh
        if 0 <= s.items_index < len(s.items) and s.items[s.items_index] == self:
            if s.preview_mask or "ta_saved_mat_name" in obj:
                brush_paint.set_mask_preview_material(obj, self.mask_image, True, tint_color=self.mask_color)
                obj.update_tag()


def _on_preview_mask_update(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.type == 'MESH':
        if self.preview_mask and 0 <= self.items_index < len(self.items):
            item = self.items[self.items_index]
            brush_paint.set_mask_preview_material(obj, item.mask_image, True, tint_color=item.mask_color)
        else:
            brush_paint.set_mask_preview_material(obj, None, False)


def _on_items_index_update(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.type == 'MESH' and self.preview_mask:
        if 0 <= self.items_index < len(self.items):
            item = self.items[self.items_index]
            brush_paint.set_mask_preview_material(obj, item.mask_image, True, tint_color=item.mask_color)


# ---------------------------------------------------------------------------
# Property Groups
# ---------------------------------------------------------------------------

class TreeArrayMeshItem(PropertyGroup):
    item_id: StringProperty(name="ID", default="")
    enabled: BoolProperty(
        name="启用",
        default=True,
        update=_on_mesh_setting_update,
    )
    source_type: EnumProperty(
        name="类型",
        items=[
            ('ELLIPSOID', "椭球", "Default ellipsoid tree (height=1, base Z=0)"),
            ('CONE', "圆锥", "Default cone tree (height=1, base Z=0)"),
            ('OBJECT', "物体", "Custom scene object"),
            ('CARD', "Card", "Camera-facing PNG billboard card"),
        ],
        default='ELLIPSOID',
        update=_on_source_type_update,
    )
    obj: PointerProperty(
        name="Object",
        type=bpy.types.Object,
        description="Custom object to scatter on the mesh surface",
        update=_on_mesh_setting_update,
    )
    image: PointerProperty(
        name="Image",
        type=bpy.types.Image,
        description="PNG image for camera-facing card",
        update=_on_mesh_setting_update,
    )
    mask_image: PointerProperty(
        name="灰度图",
        type=bpy.types.Image,
        description="Grayscale map controlling distribution range, density, scale curve, and rotation curve",
        update=_on_mesh_setting_update,
    )
    mask_color: FloatVectorProperty(
        name="笔刷/预览颜色",
        description="Visual tint color for the 3D brush and mask preview (underlying mask remains pure grayscale)",
        subtype='COLOR',
        size=3,
        min=0.0,
        max=1.0,
        default=(0.25, 0.85, 0.4),
        update=_on_mask_color_update,
    )
    trunk_ratio: FloatProperty(
        name="树干高度占比",
        description="Trunk cylinder height ratio of total tree height (0 = no trunk, 0.3 = 30% trunk + 70% canopy)",
        default=0.3,
        min=0.0,
        max=0.8,
        subtype='FACTOR',
        update=_on_mesh_setting_update,
    )
    trunk_diameter_ratio: FloatProperty(
        name="树干直径占比",
        description="Trunk cylinder diameter ratio relative to canopy diameter",
        default=0.22,
        min=0.04,
        max=0.9,
        subtype='FACTOR',
        update=_on_mesh_setting_update,
    )
    canopy_tiers: IntProperty(
        name="树冠数量",
        description="Number of stacked canopy tiers (1 = single canopy, 2-8 = multi-tier pine style)",
        default=1,
        min=1,
        max=8,
        update=_on_mesh_setting_update,
    )
    canopy_overlap: FloatProperty(
        name="重叠比例",
        description="Vertical overlap ratio between adjacent canopy tiers (0 = stacked end-to-end, 0.5 = half overlap)",
        default=0.35,
        min=0.0,
        max=0.85,
        subtype='FACTOR',
        update=_on_mesh_setting_update,
    )
    shade_smooth: BoolProperty(
        name="平滑着色",
        description="Toggle smooth shading on default ellipsoid and cone trees",
        default=False,
        update=_on_mesh_setting_update,
    )
    use_profile_curve: BoolProperty(
        name="启用轮廓曲线",
        description="Sculpt trunk taper and canopy radial profile using the Height Profile Curve (X=height 0..1, Y=radius factor)",
        default=False,
        update=_on_mesh_setting_update,
    )
    card_tint_strength: FloatProperty(
        name="Card 染色强度",
        description="Blend strength of per-item UV color map onto the PNG card texture (0 = original PNG)",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        update=_on_mesh_setting_update,
    )
    card_tint_blend: EnumProperty(
        name="染色模式",
        items=[
            ('COLOR', "颜色 (保留明暗)", "Shift hue/saturation while preserving original PNG brightness & trunk"),
            ('MULTIPLY', "正片叠底", "Multiply PNG texture by UV sampled color"),
            ('OVERLAY', "叠加", "Overlay UV sampled color onto PNG texture"),
        ],
        default='COLOR',
        update=_on_mesh_setting_update,
    )
    color_image: PointerProperty(
        name="颜色贴图 (UV)",
        type=bpy.types.Image,
        description="Per-item UV color texture sampled onto this item's material (attribute 'ta_color')",
        update=_on_mesh_setting_update,
    )
    mask_resolution: IntProperty(
        name="灰度图分辨率",
        default=1024,
        min=64,
        max=4096,
    )
    distribute_method: EnumProperty(
        name="分布方式",
        items=[
            ('RANDOM', "随机 (Random)", "Random distribution strictly proportional to grayscale density"),
            ('POISSON', "泊松盘 (Poisson)", "Minimum spacing distribution with grayscale density modulation"),
            ('XY_GRID', "XY 投影阵列", "Regular XY grid array projected vertically onto the mesh surface"),
            ('UV_GRID', "UV 阵列", "Regular UV grid array mapped onto the mesh surface"),
            ('SIMPLE_XY', "物体 XY 阵列", "Simple flat grid array along the object's local X/Y axes (count × spacing)"),
        ],
        default='RANDOM',
        update=_on_mesh_setting_update,
    )
    simple_count_x: IntProperty(
        name="X 数量",
        description="Number of columns along local X axis",
        default=5,
        min=2,
        max=200,
        update=_on_mesh_setting_update,
    )
    simple_count_y: IntProperty(
        name="Y 数量",
        description="Number of rows along local Y axis",
        default=5,
        min=2,
        max=200,
        update=_on_mesh_setting_update,
    )
    array_spacing_x: FloatProperty(
        name="X 间距",
        description="Grid spacing along X axis for XY Array mode",
        default=2.0,
        min=0.05,
        soft_max=50.0,
        subtype='DISTANCE',
        update=_on_mesh_setting_update,
    )
    array_spacing_y: FloatProperty(
        name="Y 间距",
        description="Grid spacing along Y axis for XY Array mode",
        default=2.0,
        min=0.05,
        soft_max=50.0,
        subtype='DISTANCE',
        update=_on_mesh_setting_update,
    )
    uv_count_u: IntProperty(
        name="U 数量",
        description="Number of samples along U direction for UV Array mode",
        default=10,
        min=2,
        max=200,
        update=_on_mesh_setting_update,
    )
    uv_count_v: IntProperty(
        name="V 数量",
        description="Number of samples along V direction for UV Array mode",
        default=10,
        min=2,
        max=200,
        update=_on_mesh_setting_update,
    )
    array_use_density_prob: BoolProperty(
        name="灰度随机疏密",
        description="In XY/UV array modes, probabilistically skip points based on grayscale value",
        default=False,
        update=_on_mesh_setting_update,
    )
    density: FloatProperty(
        name="密度 (Density)",
        description="Maximum points per square meter where grayscale = 1.0",
        default=0.5,
        min=0.0,
        soft_max=20.0,
        update=_on_mesh_setting_update,
    )
    distance_min: FloatProperty(
        name="最小间距",
        description="Minimum distance between instances in Poisson Disk mode",
        default=1.0,
        min=0.05,
        soft_max=20.0,
        subtype='DISTANCE',
        update=_on_mesh_setting_update,
    )
    density_threshold: FloatProperty(
        name="范围阈值",
        description="Grayscale values below this threshold spawn zero instances",
        default=0.02,
        min=0.0,
        max=0.99,
        update=_on_mesh_setting_update,
    )
    scale_min: FloatProperty(
        name="最小缩放",
        description="Instance scale when Scale Curve outputs 0.0",
        default=0.5,
        min=0.01,
        soft_max=20.0,
        update=_on_mesh_setting_update,
    )
    scale_max: FloatProperty(
        name="最大缩放",
        description="Instance scale when Scale Curve outputs 1.0",
        default=3.0,
        min=0.01,
        soft_max=30.0,
        update=_on_mesh_setting_update,
    )
    scale_mode: EnumProperty(
        name="缩放模式",
        items=[
            ('UNIFORM', "等比缩放 (Uniform)", "Scale X, Y and Z uniformly"),
            ('HEIGHT_ONLY', "仅高度 (Z Only)", "Scale only Z by the scale curve"),
        ],
        default='UNIFORM',
        update=_on_mesh_setting_update,
    )
    width_scale: FloatProperty(
        name="宽度缩放",
        default=1.5,
        min=0.01,
        soft_max=20.0,
        update=_on_mesh_setting_update,
    )
    rot_axis: EnumProperty(
        name="旋转轴",
        items=[
            ('Z', "Z 轴", "Rotate around Z axis (standard upright spin)"),
            ('X', "X 轴", "Rotate around X axis"),
            ('Y', "Y 轴", "Rotate around Y axis"),
        ],
        default='Z',
        update=_on_mesh_setting_update,
    )
    rot_min: FloatProperty(
        name="最小旋转 (°)",
        description="Rotation in degrees when Rotation Curve outputs 0.0",
        default=0.0,
        min=-360.0,
        max=360.0,
        update=_on_mesh_setting_update,
    )
    rot_max: FloatProperty(
        name="最大旋转 (°)",
        description="Rotation in degrees when Rotation Curve outputs 1.0",
        default=360.0,
        min=-360.0,
        max=360.0,
        update=_on_mesh_setting_update,
    )
    random_rot_jitter: FloatProperty(
        name="额外随机抖动 (°)",
        description="Additional random rotation jitter added on top of the curve-mapped rotation",
        default=0.0,
        min=0.0,
        max=360.0,
        update=_on_mesh_setting_update,
    )
    card_lock_z: BoolProperty(
        name="Card 保持直立",
        default=True,
        update=_on_mesh_setting_update,
    )
    seed: IntProperty(
        name="Seed",
        default=0,
        min=0,
        update=_on_mesh_setting_update,
    )


class TreeArrayMeshSettings(PropertyGroup):
    keep_mesh: BoolProperty(
        name="保留源网格",
        description="Keep the source mesh visible alongside the scattered instances",
        default=True,
        update=_on_mesh_setting_update,
    )
    uv_map_name: StringProperty(
        name="UV Map",
        description="UV map name used to sample grayscale masks (empty = active UV map)",
        default="",
        update=_on_mesh_setting_update,
    )
    brush_value: FloatProperty(
        name="笔刷颜色 (灰度)",
        description="Grayscale color painted by the 3D brush (0=黑/无分布, 1=白/最密)",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    color_brush_rgb: FloatVectorProperty(
        name="颜色笔刷 RGB",
        description="RGB color painted onto the active item's UV color map in 3D",
        subtype='COLOR',
        size=3,
        min=0.0,
        max=1.0,
        default=(0.85, 0.28, 0.15),
    )
    brush_feather: FloatProperty(
        name="羽化值 (Feather)",
        description="Brush edge softness (0=硬边, 1=最柔和羽化)",
        default=0.5,
        min=0.0,
        max=1.0,
        precision=3,
        step=0.1,
        subtype='FACTOR',
    )
    brush_falloff: EnumProperty(
        name="衰减曲线",
        description="Falloff curve shape for feathered brush edges",
        items=[
            ('SMOOTH', "平滑", "Smoothstep balanced transition"),
            ('GAUSS', "高斯", "Gaussian bell-curve soft brush"),
            ('SHARP', "尖锐", "Concentrated center with long soft outer tail"),
            ('LINEAR', "线性", "Uniform linear ramp"),
        ],
        default='SMOOTH',
    )
    brush_opacity: FloatProperty(
        name="透明度 (Opacity)",
        description="Brush stroke blend opacity per dab",
        default=0.8,
        min=0.01,
        max=1.0,
        subtype='FACTOR',
    )
    brush_radius: FloatProperty(
        name="笔刷半径 (m)",
        description="World-space brush radius on the mesh surface",
        default=1.5,
        min=0.05,
        soft_max=20.0,
        subtype='DISTANCE',
    )
    preview_mask: BoolProperty(
        name="在网格上预览灰度图",
        description="Temporarily display the active item's grayscale mask directly on the mesh surface",
        default=False,
        update=_on_preview_mask_update,
    )
    items: CollectionProperty(type=TreeArrayMeshItem)
    items_index: IntProperty(default=0, update=_on_items_index_update)
    next_item_id: IntProperty(default=1)


# ---------------------------------------------------------------------------
# UIList
# ---------------------------------------------------------------------------

class TREEARRAY_UL_mesh_items(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.prop(item, "enabled", text="")
            ico_map = {
                'ELLIPSOID': 'MESH_UVSPHERE',
                'CONE': 'MESH_CONE',
                'CARD': 'IMAGE_PLANE',
                'OBJECT': 'OBJECT_DATA',
            }
            ico = ico_map.get(item.source_type, 'OBJECT_DATA')
            if item.source_type == 'CARD':
                label = item.image.name if item.image else "未选 Card 图片"
            elif item.source_type == 'OBJECT':
                label = item.obj.name if item.obj else "未选物体"
            elif item.source_type == 'ELLIPSOID':
                label = f"椭球 ({item.item_id})"
            else:
                label = f"圆锥 ({item.item_id})"
            row.label(text=label, icon=ico)
            color_sub = row.row(align=True)
            color_sub.ui_units_x = 1.6
            color_sub.prop(item, "mask_color", text="")
            mask_ico = 'IMAGE_DATA' if item.mask_image else 'ERROR'
            row.label(text="", icon=mask_ico)
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text=item.item_id, icon='OBJECT_DATA')


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class TREEARRAY_OT_add_mesh_modifier(Operator):
    bl_idname = "tree_array.add_mesh_modifier"
    bl_label = "添加沿网格表面分布 (Add Mesh Scatter)"
    bl_description = "Add a Tree Array Mesh Surface Scatter Geometry Nodes modifier to the active mesh"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        mod = get_mesh_scatter_modifier(obj)
        if mod is None:
            mod = obj.modifiers.new(name=MESH_MODIFIER_NAME, type='NODES')
            ng = _build_base_mesh_node_group(obj)
            mod.node_group = ng
        brush_paint.ensure_mesh_uv_map(obj, obj.tree_array_mesh.uv_map_name)
        if len(obj.tree_array_mesh.items) == 0:
            add_mesh_item(obj, source_type='ELLIPSOID', fill_value=0.6)
        else:
            sync_mesh_node_tree(obj)
        self.report({'INFO'}, f"Mesh Surface Scatter added to '{obj.name}'")
        return {'FINISHED'}


class TREEARRAY_OT_add_mesh_item(Operator):
    bl_idname = "tree_array.add_mesh_item"
    bl_label = "添加分布物体"
    bl_description = "Add a new scatter item (with its own grayscale map, scale curve, and rotation curve)"
    bl_options = {'REGISTER', 'UNDO'}

    source_type: StringProperty(default='ELLIPSOID')

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        active = context.active_object
        if get_mesh_scatter_modifier(active) is None:
            bpy.ops.tree_array.add_mesh_modifier()

        if self.source_type == 'OBJECT':
            added = 0
            for sel in context.selected_objects:
                if sel == active or sel.type not in {'MESH', 'CURVE', 'FONT', 'SURFACE'}:
                    continue
                add_mesh_item(active, source_type='OBJECT', src_obj=sel, fill_value=0.5)
                added += 1
            if added == 0:
                add_mesh_item(active, source_type='OBJECT', src_obj=None, fill_value=0.5)
        else:
            add_mesh_item(active, source_type=self.source_type, fill_value=0.5)
        return {'FINISHED'}


class TREEARRAY_OT_add_mesh_card(Operator):
    bl_idname = "tree_array.add_mesh_card"
    bl_label = "添加 PNG Card"
    bl_description = "Add a camera-facing PNG card to the mesh surface scatter list"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.png;*.tga;*.webp;*.jpg;*.jpeg", options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        active = context.active_object
        if get_mesh_scatter_modifier(active) is None:
            bpy.ops.tree_array.add_mesh_modifier()
        img = None
        if self.filepath:
            img = card_library.load_library_image(self.filepath)
        add_mesh_item(active, source_type='CARD', image=img, fill_value=0.5)
        return {'FINISHED'}


class TREEARRAY_OT_remove_mesh_item(Operator):
    bl_idname = "tree_array.remove_mesh_item"
    bl_label = "移除分布物体"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and len(obj.tree_array_mesh.items) > 0

    def execute(self, context):
        active = context.active_object
        s = active.tree_array_mesh
        idx = s.items_index
        if 0 <= idx < len(s.items):
            s.items.remove(idx)
            s.items_index = max(0, min(idx, len(s.items) - 1))
            sync_mesh_node_tree(active)
        return {'FINISHED'}


class TREEARRAY_OT_mesh_curve_preset(Operator):
    bl_idname = "tree_array.mesh_curve_preset"
    bl_label = "Curve Preset"
    bl_description = "Apply a preset shape to the Scale or Rotation curve"
    bl_options = {'REGISTER', 'UNDO'}

    target: StringProperty(default='SCALE')
    preset: StringProperty(default='ASCEND')

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            return False
        s = obj.tree_array_mesh
        return 0 <= s.items_index < len(s.items)

    def execute(self, context):
        obj = context.active_object
        s = obj.tree_array_mesh
        item = s.items[s.items_index]
        apply_mesh_curve_preset(obj, item, self.target, self.preset)
        return {'FINISHED'}


class TREEARRAY_OT_add_uv_layer(Operator):
    bl_idname = "tree_array.add_uv_layer"
    bl_label = "新增 UV 层"
    bl_description = "Add a new UV layer to the active mesh and select it for Tree Array"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        base = "ScatterUV"
        existing = {uv.name for uv in mesh.uv_layers}
        name = base
        idx = 1
        while name in existing:
            name = f"{base}.{idx:03d}"
            idx += 1

        src_uv = mesh.uv_layers.active
        new_uv = mesh.uv_layers.new(name=name)
        if src_uv is not None and len(src_uv.data) == len(new_uv.data):
            for i in range(len(src_uv.data)):
                new_uv.data[i].uv = src_uv.data[i].uv
        else:
            brush_paint.ensure_mesh_uv_map(obj, new_uv.name)
        mesh.uv_layers.active = new_uv
        obj.tree_array_mesh.uv_map_name = new_uv.name
        sync_mesh_node_tree(obj)
        self.report({'INFO'}, f"已新增 UV 层: {new_uv.name}")
        return {'FINISHED'}


class TREEARRAY_OT_remove_uv_layer(Operator):
    bl_idname = "tree_array.remove_uv_layer"
    bl_label = "删除当前 UV 层"
    bl_description = "Remove the selected UV layer from the active mesh"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and len(obj.data.uv_layers) > 1

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        target_name = obj.tree_array_mesh.uv_map_name or (mesh.uv_layers.active.name if mesh.uv_layers.active else "")
        uv = mesh.uv_layers.get(target_name)
        if uv is None:
            return {'CANCELLED'}
        mesh.uv_layers.remove(uv)
        obj.tree_array_mesh.uv_map_name = mesh.uv_layers.active.name if mesh.uv_layers.active else ""
        sync_mesh_node_tree(obj)
        self.report({'INFO'}, f"已删除 UV 层: {target_name}")
        return {'FINISHED'}


CLASSES = (
    TreeArrayMeshItem,
    TreeArrayMeshSettings,
    TREEARRAY_UL_mesh_items,
    TREEARRAY_OT_add_mesh_modifier,
    TREEARRAY_OT_add_mesh_item,
    TREEARRAY_OT_add_mesh_card,
    TREEARRAY_OT_remove_mesh_item,
    TREEARRAY_OT_mesh_curve_preset,
    TREEARRAY_OT_add_uv_layer,
    TREEARRAY_OT_remove_uv_layer,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.tree_array_mesh = PointerProperty(type=TreeArrayMeshSettings)


def unregister():
    if hasattr(bpy.types.Object, "tree_array_mesh"):
        del bpy.types.Object.tree_array_mesh
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

bl_info = {
    "name": "Tree Array (曲线种树 & 网格表面分布)",
    "author": "Antigravity",
    "version": (2, 11, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar (N) > Tree Array",
    "description": "Scatter trees/plants along curves or mesh surfaces using Geometry Nodes, shared expandable PNG camera-facing card library, per-object grayscale masks with 3D brush painting, and curve-mapped scale & rotation.",
    "category": "Object",
}

import math
import os
import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup, UIList

if "mesh_scatter" in locals():
    import importlib
    importlib.reload(card_library)
    importlib.reload(brush_paint)
    importlib.reload(mesh_scatter)
    importlib.reload(export_bake)
    importlib.reload(presets)
else:
    from . import brush_paint, card_library, export_bake, mesh_scatter, presets

MODIFIER_NAME = "Tree Array"
NODE_GROUP_PREFIX = "TreeArray_GN"

# Internal node names used for reliable updates
NODE_GROUP_IN = "TA_GroupInput"
NODE_GROUP_OUT = "TA_GroupOutput"
NODE_SPLINE_PARAM = "TA_SplineParam"
NODE_CAPTURE = "TA_CaptureFactor"
NODE_CURVE_TO_POINTS = "TA_CurveToPoints"
NODE_HEIGHT_CURVE = "TA_HeightCurve"
NODE_HEIGHT_MAP = "TA_HeightMap"
NODE_HEIGHT_COMBINE = "TA_HeightCombine"
NODE_SCALE_SWITCH = "TA_ScaleSwitch"
NODE_HEIGHT_UNIFORM = "TA_HeightUniform"
NODE_RANDOM_ROT_X = "TA_RandomRotX"
NODE_RANDOM_ROT_Y = "TA_RandomRotY"
NODE_RANDOM_ROT_Z = "TA_RandomRotZ"
NODE_COMBINE_ROT = "TA_CombineRot"
NODE_INSTANCE_OBJ = "TA_InstanceOnPoints"
NODE_INSTANCE_CARD = "TA_InstanceCards"
NODE_JOIN_FINAL = "TA_JoinFinal"
NODE_KEEP_SWITCH = "TA_KeepCurveSwitch"
NODE_SOURCES_FRAME = "TA_SourcesFrame"
NODE_WEIGHT_FRAME = "TA_WeightFrame"
NODE_ACTIVE_CAM = "TA_ActiveCam"
NODE_CAM_INFO = "TA_CamInfo"
NODE_POS = "TA_PointPos"
NODE_CAM_SUB = "TA_CamSub"
NODE_ALIGN_CARD = "TA_AlignCard"
NODE_CARD_RAND_ROT = "TA_CardRandRot"
NODE_CARD_COMB_ROT = "TA_CardCombRot"
NODE_CARD_ROTATE = "TA_CardRotate"


# ---------------------------------------------------------------------------
# Helpers (Curve Mode)
# ---------------------------------------------------------------------------

def get_tree_array_modifier(obj):
    if obj is None or obj.type != 'CURVE':
        return None
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod and mod.type == 'NODES' and mod.node_group:
        return mod
    for m in obj.modifiers:
        if m.type == 'NODES' and m.node_group and m.node_group.get("is_tree_array"):
            return m
    return None


def get_node_tree(obj):
    mod = get_tree_array_modifier(obj)
    return mod.node_group if mod else None


def get_height_curve_node(obj):
    ng = get_node_tree(obj)
    if not ng:
        return None
    return ng.nodes.get(NODE_HEIGHT_CURVE)


def _get_or_create_card_material(image):
    return card_library.get_or_create_card_material(image)


def _build_weighted_index_nodes(nodes, links, frame, weights, seed):
    """Build exact cumulative float-weight random index selector.

    Returns the output socket carrying the chosen INT index in [0, len(weights)-1].
    """
    n = len(weights)
    if n == 0:
        return None

    def tag(node):
        node["ta_source_node"] = True
        node.parent = frame
        return node

    if n == 1:
        const_idx = tag(nodes.new("FunctionNodeInputInt"))
        const_idx.integer = 0
        const_idx.location = (-200, -900)
        return const_idx.outputs["Integer"]

    total_w = float(sum(weights))
    rand_w = tag(nodes.new("FunctionNodeRandomValue"))
    rand_w.data_type = 'FLOAT'
    rand_w.location = (-600, -900)
    rand_w.inputs["Min"].default_value = 0.0
    rand_w.inputs["Max"].default_value = total_w
    rand_w.inputs["Seed"].default_value = seed + 17

    cum = 0.0
    acc_sock = None
    for i in range(n - 1):
        cum += float(weights[i])
        cmp_node = tag(nodes.new("FunctionNodeCompare"))
        cmp_node.data_type = 'FLOAT'
        cmp_node.operation = 'GREATER_EQUAL'
        cmp_node.location = (-380 + i * 20, -900 - i * 160)
        cmp_node.inputs["B"].default_value = cum
        links.new(rand_w.outputs["Value"], cmp_node.inputs["A"])

        if acc_sock is None:
            acc_sock = cmp_node.outputs["Result"]
        else:
            add_node = tag(nodes.new("ShaderNodeMath"))
            add_node.operation = 'ADD'
            add_node.location = (-160 + i * 20, -900 - i * 160)
            links.new(acc_sock, add_node.inputs[0])
            links.new(cmp_node.outputs["Result"], add_node.inputs[1])
            acc_sock = add_node.outputs["Value"]

    return acc_sock


def _clear_and_rebuild_sources(ng, settings):
    """Rebuild tree sources (defaults, objects, cards) and weighted selection."""
    nodes = ng.nodes
    links = ng.links

    inst_obj_node = nodes.get(NODE_INSTANCE_OBJ)
    inst_card_node = nodes.get(NODE_INSTANCE_CARD)
    if inst_obj_node is None or inst_card_node is None:
        return

    for n in [n for n in nodes if n.get("ta_source_node")]:
        nodes.remove(n)

    frame = nodes.get(NODE_SOURCES_FRAME)
    if frame is None:
        frame = nodes.new("NodeFrame")
        frame.name = NODE_SOURCES_FRAME
        frame.label = "Tree Sources"

    w_frame = nodes.get(NODE_WEIGHT_FRAME)
    if w_frame is None:
        w_frame = nodes.new("NodeFrame")
        w_frame.name = NODE_WEIGHT_FRAME
        w_frame.label = "Weighted Selection"

    def tag(n, parent=frame):
        n["ta_source_node"] = True
        n.parent = parent
        return n

    obj_entries = []
    card_entries = []
    y = 260

    # 1. Default Ellipsoid (shared builder)
    if settings.use_ellipsoid and settings.ellipsoid_weight > 0.0:
        sock = card_library.build_ellipsoid_instance(
            nodes, links, tag, y=y,
            trunk_ratio=settings.trunk_ratio,
            trunk_diameter_ratio=settings.trunk_diameter_ratio,
            canopy_tiers=settings.canopy_tiers,
            canopy_overlap=settings.canopy_overlap,
            shade_smooth=settings.shade_smooth,
        )
        obj_entries.append((sock, float(settings.ellipsoid_weight)))
        y -= 260

    # 2. Default Cone (shared builder)
    if settings.use_cone and settings.cone_weight > 0.0:
        sock = card_library.build_cone_instance(
            nodes, links, tag, y=y,
            trunk_ratio=settings.trunk_ratio,
            trunk_diameter_ratio=settings.trunk_diameter_ratio,
            canopy_tiers=settings.canopy_tiers,
            canopy_overlap=settings.canopy_overlap,
            shade_smooth=settings.shade_smooth,
        )
        obj_entries.append((sock, float(settings.cone_weight)))
        y -= 260

    # 3. Custom objects & PNG cards (shared builders)
    for item in settings.tree_objects:
        if item.weight <= 0.0:
            continue

        if item.source_type == 'CARD':
            sock = card_library.build_card_instance(nodes, links, tag, item.image, y=y)
            card_entries.append((sock, float(item.weight)))
            y -= 280
        else:
            if item.obj is None:
                continue
            sock = card_library.build_object_instance(nodes, links, tag, item.obj, y=y)
            obj_entries.append((sock, float(item.weight)))
            y -= 220

    # Disconnect previous links into both instance nodes
    for node in (inst_obj_node, inst_card_node):
        for sock_name in ("Instance", "Selection", "Instance Index"):
            for link in list(node.inputs[sock_name].links):
                links.remove(link)

    n_obj = len(obj_entries)
    n_card = len(card_entries)
    all_weights = [w for _, w in obj_entries] + [w for _, w in card_entries]

    # Connect non-card instances (link reversed because Join Geometry prepends multi-input links)
    if n_obj == 1:
        links.new(obj_entries[0][0], inst_obj_node.inputs["Instance"])
    elif n_obj > 1:
        join_obj = tag(nodes.new("GeometryNodeJoinGeometry"))
        join_obj.location = (180, 140)
        for sock, _ in reversed(obj_entries):
            links.new(sock, join_obj.inputs["Geometry"])
        links.new(join_obj.outputs["Geometry"], inst_obj_node.inputs["Instance"])

    # Connect card instances (link reversed to preserve index order matching weights)
    if n_card == 1:
        links.new(card_entries[0][0], inst_card_node.inputs["Instance"])
    elif n_card > 1:
        join_card = tag(nodes.new("GeometryNodeJoinGeometry"))
        join_card.location = (180, -40)
        for sock, _ in reversed(card_entries):
            links.new(sock, join_card.inputs["Geometry"])
        links.new(join_card.outputs["Geometry"], inst_card_node.inputs["Instance"])

    # Weighted selection routing
    global_idx = _build_weighted_index_nodes(nodes, links, w_frame, all_weights, settings.seed)
    if global_idx is None:
        inst_obj_node.inputs["Selection"].default_value = False
        inst_card_node.inputs["Selection"].default_value = False
        return

    if n_obj > 0 and n_card > 0:
        sel_obj = tag(nodes.new("FunctionNodeCompare"), w_frame)
        sel_obj.data_type = 'INT'
        sel_obj.operation = 'LESS_THAN'
        sel_obj.location = (220, -900)
        sel_obj.inputs["B"].default_value = n_obj
        links.new(global_idx, sel_obj.inputs["A"])
        links.new(sel_obj.outputs["Result"], inst_obj_node.inputs["Selection"])
        links.new(global_idx, inst_obj_node.inputs["Instance Index"])

        sel_card = tag(nodes.new("FunctionNodeCompare"), w_frame)
        sel_card.data_type = 'INT'
        sel_card.operation = 'GREATER_EQUAL'
        sel_card.location = (220, -1080)
        sel_card.inputs["B"].default_value = n_obj
        links.new(global_idx, sel_card.inputs["A"])
        links.new(sel_card.outputs["Result"], inst_card_node.inputs["Selection"])

        sub_idx = tag(nodes.new("ShaderNodeMath"), w_frame)
        sub_idx.operation = 'SUBTRACT'
        sub_idx.location = (220, -1240)
        sub_idx.inputs[1].default_value = float(n_obj)
        links.new(global_idx, sub_idx.inputs[0])
        links.new(sub_idx.outputs["Value"], inst_card_node.inputs["Instance Index"])
    elif n_obj > 0:
        inst_obj_node.inputs["Selection"].default_value = True
        inst_card_node.inputs["Selection"].default_value = False
        links.new(global_idx, inst_obj_node.inputs["Instance Index"])
    else:
        inst_obj_node.inputs["Selection"].default_value = False
        inst_card_node.inputs["Selection"].default_value = True
        links.new(global_idx, inst_card_node.inputs["Instance Index"])


def sync_node_tree(obj):
    """Sync all TreeArray settings from obj.tree_array to its Geometry Nodes tree."""
    if obj is None or obj.type != 'CURVE':
        return
    ng = get_node_tree(obj)
    if ng is None:
        return

    s = obj.tree_array
    nodes = ng.nodes

    c2p = nodes.get(NODE_CURVE_TO_POINTS)
    if c2p is not None:
        c2p.mode = s.distribution_mode
        if "Count" in c2p.inputs:
            c2p.inputs["Count"].default_value = max(1, s.count)
        if "Length" in c2p.inputs:
            c2p.inputs["Length"].default_value = max(0.05, s.spacing)

    hmap = nodes.get(NODE_HEIGHT_MAP)
    if hmap is not None:
        hmap.inputs["From Min"].default_value = 0.0
        hmap.inputs["From Max"].default_value = 1.0
        hmap.inputs["To Min"].default_value = s.height_min
        hmap.inputs["To Max"].default_value = s.height_max

    hcomb = nodes.get(NODE_HEIGHT_COMBINE)
    if hcomb is not None:
        hcomb.inputs["X"].default_value = s.width_scale
        hcomb.inputs["Y"].default_value = s.width_scale

    scale_switch = nodes.get(NODE_SCALE_SWITCH)
    if scale_switch is not None:
        scale_switch.inputs["Switch"].default_value = (s.scale_mode == 'UNIFORM')

    for name, deg, seed_off in (
        (NODE_RANDOM_ROT_X, s.random_rot_x, 101),
        (NODE_RANDOM_ROT_Y, s.random_rot_y, 202),
        (NODE_RANDOM_ROT_Z, s.random_rot_z, 0),
    ):
        rn = nodes.get(name)
        if rn is not None:
            half = math.radians(deg) * 0.5
            rn.inputs["Min"].default_value = -half
            rn.inputs["Max"].default_value = half
            rn.inputs["Seed"].default_value = s.seed + seed_off

    align = nodes.get(NODE_ALIGN_CARD)
    if align is not None:
        align.axis = 'Y'
        align.pivot_axis = 'Z' if s.card_lock_z else 'AUTO'

    card_rn = nodes.get(NODE_CARD_RAND_ROT)
    if card_rn is not None:
        half = math.radians(s.card_random_rot) * 0.5
        card_rn.inputs["Min"].default_value = -half
        card_rn.inputs["Max"].default_value = half
        card_rn.inputs["Seed"].default_value = s.seed + 303

    keep_switch = nodes.get(NODE_KEEP_SWITCH)
    if keep_switch is not None:
        keep_switch.inputs["Switch"].default_value = s.keep_curve

    for inst_name in (NODE_INSTANCE_OBJ, NODE_INSTANCE_CARD):
        inst = nodes.get(inst_name)
        if inst is not None:
            inst.inputs["Pick Instance"].default_value = True

    _clear_and_rebuild_sources(ng, s)
    ng.interface_update(bpy.context)
    ng.update_tag()
    obj.update_tag()


def _on_setting_update(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.type == 'CURVE':
        sync_node_tree(obj)


def _on_source_update(self, context):
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.type == 'CURVE':
        ng = get_node_tree(obj)
        if ng is not None:
            _clear_and_rebuild_sources(ng, obj.tree_array)
            ng.update_tag()
            obj.update_tag()


def build_node_group(obj):
    """Create a fresh Geometry Nodes tree for curve obj and return it."""
    ng = bpy.data.node_groups.new(f"{NODE_GROUP_PREFIX}_{obj.name}", "GeometryNodeTree")
    ng["is_tree_array"] = True

    ng.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    nodes = ng.nodes
    links = ng.links

    g_in = nodes.new("NodeGroupInput")
    g_in.name = NODE_GROUP_IN
    g_in.location = (-1050, -300)

    g_out = nodes.new("NodeGroupOutput")
    g_out.name = NODE_GROUP_OUT
    g_out.location = (1150, -250)

    spline_param = nodes.new("GeometryNodeSplineParameter")
    spline_param.name = NODE_SPLINE_PARAM
    spline_param.location = (-1050, -520)

    capture = nodes.new("GeometryNodeCaptureAttribute")
    capture.name = NODE_CAPTURE
    capture.domain = 'POINT'
    capture.capture_items.new('FLOAT', name="Factor")
    capture.location = (-820, -340)

    c2p = nodes.new("GeometryNodeCurveToPoints")
    c2p.name = NODE_CURVE_TO_POINTS
    c2p.location = (-560, -340)

    h_curve = nodes.new("ShaderNodeFloatCurve")
    h_curve.name = NODE_HEIGHT_CURVE
    h_curve.label = "Tree Height Curve"
    h_curve.location = (-280, -560)
    curve_data = h_curve.mapping.curves[0]
    curve_data.points[0].location = (0.0, 0.35)
    curve_data.points[1].location = (1.0, 1.0)
    h_curve.mapping.use_clip = True
    h_curve.mapping.clip_min_x = 0.0
    h_curve.mapping.clip_max_x = 1.0
    h_curve.mapping.clip_min_y = 0.0
    h_curve.mapping.clip_max_y = 1.0
    h_curve.mapping.update()

    h_map = nodes.new("ShaderNodeMapRange")
    h_map.name = NODE_HEIGHT_MAP
    h_map.clamp = True
    h_map.location = (20, -560)

    h_uniform = nodes.new("ShaderNodeCombineXYZ")
    h_uniform.name = NODE_HEIGHT_UNIFORM
    h_uniform.location = (220, -480)

    h_comb = nodes.new("ShaderNodeCombineXYZ")
    h_comb.name = NODE_HEIGHT_COMBINE
    h_comb.location = (220, -680)

    scale_switch = nodes.new("GeometryNodeSwitch")
    scale_switch.name = NODE_SCALE_SWITCH
    scale_switch.input_type = 'VECTOR'
    scale_switch.location = (420, -560)

    rand_rot_x = nodes.new("FunctionNodeRandomValue")
    rand_rot_x.name = NODE_RANDOM_ROT_X
    rand_rot_x.data_type = 'FLOAT'
    rand_rot_x.location = (-80, -140)

    rand_rot_y = nodes.new("FunctionNodeRandomValue")
    rand_rot_y.name = NODE_RANDOM_ROT_Y
    rand_rot_y.data_type = 'FLOAT'
    rand_rot_y.location = (-80, -280)

    rand_rot_z = nodes.new("FunctionNodeRandomValue")
    rand_rot_z.name = NODE_RANDOM_ROT_Z
    rand_rot_z.data_type = 'FLOAT'
    rand_rot_z.location = (-80, -420)

    comb_rot = nodes.new("ShaderNodeCombineXYZ")
    comb_rot.name = NODE_COMBINE_ROT
    comb_rot.location = (180, -280)

    active_cam = nodes.new("GeometryNodeInputActiveCamera")
    active_cam.name = NODE_ACTIVE_CAM
    active_cam.location = (-80, -760)

    cam_info = nodes.new("GeometryNodeObjectInfo")
    cam_info.name = NODE_CAM_INFO
    cam_info.transform_space = 'RELATIVE'
    cam_info.location = (120, -760)

    pt_pos = nodes.new("GeometryNodeInputPosition")
    pt_pos.name = NODE_POS
    pt_pos.location = (120, -940)

    cam_sub = nodes.new("ShaderNodeVectorMath")
    cam_sub.name = NODE_CAM_SUB
    cam_sub.operation = 'SUBTRACT'
    cam_sub.location = (320, -820)

    align_card = nodes.new("FunctionNodeAlignRotationToVector")
    align_card.name = NODE_ALIGN_CARD
    align_card.axis = 'Y'
    align_card.pivot_axis = 'Z'
    align_card.location = (500, -760)

    card_rand_rot = nodes.new("FunctionNodeRandomValue")
    card_rand_rot.name = NODE_CARD_RAND_ROT
    card_rand_rot.data_type = 'FLOAT'
    card_rand_rot.location = (320, -1000)

    card_comb_rot = nodes.new("ShaderNodeCombineXYZ")
    card_comb_rot.name = NODE_CARD_COMB_ROT
    card_comb_rot.location = (500, -1000)

    card_rotate = nodes.new("FunctionNodeRotateRotation")
    card_rotate.name = NODE_CARD_ROTATE
    card_rotate.rotation_space = 'LOCAL'
    card_rotate.location = (680, -820)

    inst_obj = nodes.new("GeometryNodeInstanceOnPoints")
    inst_obj.name = NODE_INSTANCE_OBJ
    inst_obj.location = (560, -120)
    inst_obj.inputs["Pick Instance"].default_value = True

    inst_card = nodes.new("GeometryNodeInstanceOnPoints")
    inst_card.name = NODE_INSTANCE_CARD
    inst_card.location = (560, -380)
    inst_card.inputs["Pick Instance"].default_value = True

    keep_switch = nodes.new("GeometryNodeSwitch")
    keep_switch.name = NODE_KEEP_SWITCH
    keep_switch.input_type = 'GEOMETRY'
    keep_switch.location = (740, -520)

    join_final = nodes.new("GeometryNodeJoinGeometry")
    join_final.name = NODE_JOIN_FINAL
    join_final.location = (940, -250)

    links.new(g_in.outputs["Geometry"], capture.inputs["Geometry"])
    links.new(spline_param.outputs["Factor"], capture.inputs["Factor"])
    links.new(capture.outputs["Geometry"], c2p.inputs["Curve"])
    links.new(c2p.outputs["Points"], inst_obj.inputs["Points"])
    links.new(c2p.outputs["Points"], inst_card.inputs["Points"])

    links.new(capture.outputs["Factor"], h_curve.inputs["Value"])
    links.new(h_curve.outputs["Value"], h_map.inputs["Value"])
    links.new(h_map.outputs["Result"], h_uniform.inputs["X"])
    links.new(h_map.outputs["Result"], h_uniform.inputs["Y"])
    links.new(h_map.outputs["Result"], h_uniform.inputs["Z"])
    links.new(h_map.outputs["Result"], h_comb.inputs["Z"])
    links.new(h_comb.outputs["Vector"], scale_switch.inputs["False"])
    links.new(h_uniform.outputs["Vector"], scale_switch.inputs["True"])
    links.new(scale_switch.outputs["Output"], inst_obj.inputs["Scale"])
    links.new(scale_switch.outputs["Output"], inst_card.inputs["Scale"])

    links.new(rand_rot_x.outputs["Value"], comb_rot.inputs["X"])
    links.new(rand_rot_y.outputs["Value"], comb_rot.inputs["Y"])
    links.new(rand_rot_z.outputs["Value"], comb_rot.inputs["Z"])
    links.new(comb_rot.outputs["Vector"], inst_obj.inputs["Rotation"])

    links.new(active_cam.outputs["Active Camera"], cam_info.inputs["Object"])
    links.new(pt_pos.outputs["Position"], cam_sub.inputs[0])
    links.new(cam_info.outputs["Location"], cam_sub.inputs[1])
    links.new(cam_sub.outputs["Vector"], align_card.inputs["Vector"])
    links.new(card_rand_rot.outputs["Value"], card_comb_rot.inputs["Y"])
    links.new(align_card.outputs["Rotation"], card_rotate.inputs["Rotation"])
    links.new(card_comb_rot.outputs["Vector"], card_rotate.inputs["Rotate By"])
    links.new(card_rotate.outputs["Rotation"], inst_card.inputs["Rotation"])

    links.new(g_in.outputs["Geometry"], keep_switch.inputs["True"])
    links.new(inst_obj.outputs["Instances"], join_final.inputs["Geometry"])
    links.new(inst_card.outputs["Instances"], join_final.inputs["Geometry"])
    links.new(keep_switch.outputs["Output"], join_final.inputs["Geometry"])
    links.new(join_final.outputs["Geometry"], g_out.inputs["Geometry"])

    return ng


def apply_height_curve_preset(obj, preset):
    node = get_height_curve_node(obj)
    if node is None:
        return
    curve = node.mapping.curves[0]
    points = curve.points

    while len(points) > 2:
        points.remove(points[-1])

    if preset == 'FLAT':
        pts = [(0.0, 1.0), (1.0, 1.0)]
    elif preset == 'ASCEND':
        pts = [(0.0, 0.25), (1.0, 1.0)]
    elif preset == 'DESCEND':
        pts = [(0.0, 1.0), (1.0, 0.25)]
    elif preset == 'ARCH':
        pts = [(0.0, 0.25), (0.5, 1.0), (1.0, 0.25)]
    elif preset == 'WAVE':
        pts = [(0.0, 0.35), (0.25, 0.95), (0.5, 0.35), (0.75, 0.95), (1.0, 0.35)]
    else:
        pts = [(0.0, 0.35), (1.0, 1.0)]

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


# ---------------------------------------------------------------------------
# Property Groups (Curve Mode)
# ---------------------------------------------------------------------------

class TreeArrayObjectItem(PropertyGroup):
    source_type: EnumProperty(
        name="Type",
        items=[
            ('OBJECT', "物体", "Use a scene object as a tree prototype"),
            ('CARD', "Card", "Camera-facing billboard plane textured with a PNG image"),
        ],
        default='OBJECT',
        update=_on_source_update,
    )
    obj: PointerProperty(
        name="Object",
        type=bpy.types.Object,
        description="Custom tree object to instance along the curve",
        update=_on_source_update,
    )
    image: PointerProperty(
        name="Image",
        type=bpy.types.Image,
        description="PNG image with alpha channel for the camera-facing card",
        update=_on_source_update,
    )
    weight: FloatProperty(
        name="Ratio",
        description="Relative spawn ratio / weight of this tree (0.1% - 100%)",
        default=100.0,
        min=0.1,
        max=100.0,
        precision=1,
        subtype='PERCENTAGE',
        update=_on_source_update,
    )


class TreeArraySettings(PropertyGroup):
    distribution_mode: EnumProperty(
        name="Distribution",
        items=[
            ('COUNT', "数量 (Count)", "Place a fixed number of trees along the curve"),
            ('LENGTH', "间距 (Spacing)", "Place trees at a fixed spacing along the curve"),
        ],
        default='COUNT',
        update=_on_setting_update,
    )
    count: IntProperty(
        name="Count",
        description="Number of trees along the curve",
        default=12,
        min=1,
        max=10000,
        update=_on_setting_update,
    )
    spacing: FloatProperty(
        name="Spacing",
        description="Distance between adjacent trees",
        default=2.0,
        min=0.05,
        soft_max=50.0,
        subtype='DISTANCE',
        update=_on_setting_update,
    )
    height_min: FloatProperty(
        name="Min Height",
        description="Tree height multiplier when the Height Curve is 0.0",
        default=1.5,
        min=0.01,
        soft_max=20.0,
        update=_on_setting_update,
    )
    height_max: FloatProperty(
        name="Max Height",
        description="Tree height multiplier when the Height Curve is 1.0",
        default=5.0,
        min=0.01,
        soft_max=30.0,
        update=_on_setting_update,
    )
    scale_mode: EnumProperty(
        name="Scale Mode",
        items=[
            ('UNIFORM', "等比缩放 (Uniform)", "Scale X, Y and Z uniformly by the height curve"),
            ('HEIGHT_ONLY', "仅高度 (Z Only)", "Scale only Z by the height curve"),
        ],
        default='UNIFORM',
        update=_on_setting_update,
    )
    width_scale: FloatProperty(
        name="Width Scale",
        description="XY scale when using Height Only mode",
        default=2.5,
        min=0.01,
        soft_max=20.0,
        update=_on_setting_update,
    )
    random_rot_x: FloatProperty(
        name="Random X Rot",
        description="Random rotation range around X axis in degrees (non-card trees)",
        default=0.0,
        min=0.0,
        max=360.0,
        update=_on_setting_update,
    )
    random_rot_y: FloatProperty(
        name="Random Y Rot",
        description="Random rotation range around Y axis in degrees (non-card trees)",
        default=0.0,
        min=0.0,
        max=360.0,
        update=_on_setting_update,
    )
    random_rot_z: FloatProperty(
        name="Random Z Rot",
        description="Random rotation range around Z axis in degrees (non-card trees)",
        default=360.0,
        min=0.0,
        max=360.0,
        update=_on_setting_update,
    )
    card_lock_z: BoolProperty(
        name="Card 保持直立",
        description="Lock card rotation to Z axis so PNG trees always stand upright while facing the camera",
        default=True,
        update=_on_setting_update,
    )
    card_random_rot: FloatProperty(
        name="Card 随机旋转",
        description="Random in-plane rotation range (degrees) for PNG cards while keeping them facing the camera",
        default=0.0,
        min=0.0,
        max=360.0,
        update=_on_setting_update,
    )
    seed: IntProperty(
        name="Seed",
        description="Random seed for rotation and weighted tree selection",
        default=0,
        min=0,
        update=_on_setting_update,
    )
    keep_curve: BoolProperty(
        name="Keep Curve",
        description="Keep the source curve visible alongside the instanced trees",
        default=True,
        update=_on_setting_update,
    )
    use_ellipsoid: BoolProperty(
        name="默认椭球",
        description="Include the default ellipsoid tree (height = 1.0, base at Z = 0)",
        default=True,
        update=_on_source_update,
    )
    ellipsoid_weight: FloatProperty(
        name="Ratio",
        description="Relative spawn ratio / weight of the default ellipsoid tree (0.1% - 100%)",
        default=100.0,
        min=0.1,
        max=100.0,
        precision=1,
        subtype='PERCENTAGE',
        update=_on_source_update,
    )
    use_cone: BoolProperty(
        name="默认圆锥",
        description="Include the default cone tree (height = 1.0, base at Z = 0)",
        default=True,
        update=_on_source_update,
    )
    cone_weight: FloatProperty(
        name="Ratio",
        description="Relative spawn ratio / weight of the default cone tree (0.1% - 100%)",
        default=100.0,
        min=0.1,
        max=100.0,
        precision=1,
        subtype='PERCENTAGE',
        update=_on_source_update,
    )
    trunk_ratio: FloatProperty(
        name="树干高度占比",
        description="Trunk cylinder height ratio of total tree height for default ellipsoid/cone trees",
        default=0.3,
        min=0.0,
        max=0.8,
        subtype='FACTOR',
        update=_on_source_update,
    )
    trunk_diameter_ratio: FloatProperty(
        name="树干直径占比",
        description="Trunk cylinder diameter ratio relative to canopy diameter",
        default=0.22,
        min=0.04,
        max=0.9,
        subtype='FACTOR',
        update=_on_source_update,
    )
    canopy_tiers: IntProperty(
        name="树冠数量",
        description="Number of stacked canopy tiers (1 = single canopy, 2-8 = multi-tier pine style)",
        default=1,
        min=1,
        max=8,
        update=_on_source_update,
    )
    canopy_overlap: FloatProperty(
        name="重叠比例",
        description="Vertical overlap ratio between adjacent canopy tiers",
        default=0.35,
        min=0.0,
        max=0.85,
        subtype='FACTOR',
        update=_on_source_update,
    )
    shade_smooth: BoolProperty(
        name="平滑着色",
        description="Toggle smooth shading on default ellipsoid and cone trees",
        default=False,
        update=_on_source_update,
    )
    tree_objects: CollectionProperty(type=TreeArrayObjectItem)
    tree_objects_index: IntProperty(default=0)


# ---------------------------------------------------------------------------
# UIList & Operators (Curve Mode)
# ---------------------------------------------------------------------------

class TREEARRAY_UL_objects(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            if item.source_type == 'CARD':
                row.prop(item, "source_type", text="", icon='IMAGE_PLANE', icon_only=True)
                row.prop(item, "image", text="", icon='IMAGE_DATA')
            else:
                row.prop(item, "source_type", text="", icon='OBJECT_DATA', icon_only=True)
                row.prop(item, "obj", text="", icon='OBJECT_DATA')
            sub = row.row(align=True)
            sub.ui_units_x = 5.0
            sub.prop(item, "weight", text="")
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            ico = 'IMAGE_PLANE' if item.source_type == 'CARD' else 'OBJECT_DATA'
            layout.label(text="", icon=ico)


class TREEARRAY_OT_add_modifier(Operator):
    bl_idname = "tree_array.add_modifier"
    bl_label = "添加沿曲线种树 (Add Tree Array)"
    bl_description = "Add a Tree Array Geometry Nodes modifier to the active curve"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE'

    def execute(self, context):
        obj = context.active_object
        mod = get_tree_array_modifier(obj)
        if mod is None:
            mod = obj.modifiers.new(name=MODIFIER_NAME, type='NODES')
            ng = build_node_group(obj)
            mod.node_group = ng
        sync_node_tree(obj)
        self.report({'INFO'}, f"Tree Array added to '{obj.name}'")
        return {'FINISHED'}


class TREEARRAY_OT_add_object_slot(Operator):
    bl_idname = "tree_array.add_object"
    bl_label = "Add Tree Object"
    bl_description = "Add selected objects (or an empty slot) to the tree list"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE'

    def execute(self, context):
        active = context.active_object
        s = active.tree_array
        existing = {it.obj for it in s.tree_objects if it.source_type == 'OBJECT' and it.obj is not None}

        added = 0
        for sel in context.selected_objects:
            if sel == active or sel.type not in {'MESH', 'CURVE', 'FONT', 'SURFACE'}:
                continue
            if sel in existing:
                continue
            item = s.tree_objects.add()
            item.source_type = 'OBJECT'
            item.obj = sel
            item.weight = 100.0
            existing.add(sel)
            added += 1

        if added == 0:
            item = s.tree_objects.add()
            item.source_type = 'OBJECT'
            item.weight = 100.0

        s.tree_objects_index = len(s.tree_objects) - 1
        sync_node_tree(active)
        return {'FINISHED'}


class TREEARRAY_OT_add_card(Operator):
    bl_idname = "tree_array.add_card"
    bl_label = "Add PNG Card"
    bl_description = "Add a camera-facing PNG card tree to the list"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.png;*.tga;*.webp;*.jpg;*.jpeg", options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE'

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        active = context.active_object
        s = active.tree_array
        item = s.tree_objects.add()
        item.source_type = 'CARD'
        item.weight = 100.0
        if self.filepath and os.path.isfile(self.filepath):
            img = card_library.load_library_image(self.filepath)
            item.image = img
        s.tree_objects_index = len(s.tree_objects) - 1
        sync_node_tree(active)
        return {'FINISHED'}


class TREEARRAY_OT_remove_object_slot(Operator):
    bl_idname = "tree_array.remove_object"
    bl_label = "Remove Tree Object"
    bl_description = "Remove the selected entry from the tree list"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and len(obj.tree_array.tree_objects) > 0

    def execute(self, context):
        active = context.active_object
        s = active.tree_array
        idx = s.tree_objects_index
        if 0 <= idx < len(s.tree_objects):
            s.tree_objects.remove(idx)
            s.tree_objects_index = max(0, min(idx, len(s.tree_objects) - 1))
            sync_node_tree(active)
        return {'FINISHED'}


class TREEARRAY_OT_clear_objects(Operator):
    bl_idname = "tree_array.clear_objects"
    bl_label = "Clear Tree Objects"
    bl_description = "Remove all custom tree objects and cards"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and len(obj.tree_array.tree_objects) > 0

    def execute(self, context):
        active = context.active_object
        active.tree_array.tree_objects.clear()
        active.tree_array.tree_objects_index = 0
        sync_node_tree(active)
        return {'FINISHED'}


class TREEARRAY_OT_curve_preset(Operator):
    bl_idname = "tree_array.curve_preset"
    bl_label = "Height Curve Preset"
    bl_description = "Apply a preset shape to the Tree Height Curve"
    bl_options = {'REGISTER', 'UNDO'}

    preset: StringProperty(default='ASCEND')

    @classmethod
    def poll(cls, context):
        return get_height_curve_node(context.active_object) is not None

    def execute(self, context):
        apply_height_curve_preset(context.active_object, self.preset)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

class TREEARRAY_PT_main(Panel):
    bl_label = "Tree Array v2.11 (曲线 / 网格分布)"
    bl_idname = "TREEARRAY_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"

    def draw(self, context):
        layout = self.layout
        obj = context.active_object

        if obj is None or obj.type not in {'CURVE', 'MESH'}:
            layout.label(text="请先选中一条曲线或一个网格物体", icon='INFO')
            return

        presets.draw_preset_bar(layout, context)
        layout.separator(factor=0.5)

        if obj.type == 'CURVE':
            mod = get_tree_array_modifier(obj)
            if mod is None:
                layout.operator("tree_array.add_modifier", icon='MOD_ARRAY')
                return

            s = obj.tree_array
            col = layout.column(align=True)
            col.label(text="模式: 沿曲线分布 (Curve)", icon='CURVE_DATA')
            col.prop(s, "distribution_mode", expand=True)
            if s.distribution_mode == 'COUNT':
                col.prop(s, "count")
            else:
                col.prop(s, "spacing")

            layout.separator()
            col = layout.column(align=True)
            col.prop(s, "height_min")
            col.prop(s, "height_max")
            col.prop(s, "scale_mode")
            if s.scale_mode == 'HEIGHT_ONLY':
                col.prop(s, "width_scale")

            layout.separator()
            col = layout.column(align=True)
            col.label(text="随机旋转 (Random Rotate):", icon='DRIVER_ROTATIONAL_DIFFERENCE')
            col.prop(s, "random_rot_x")
            col.prop(s, "random_rot_y")
            col.prop(s, "random_rot_z")
            col.prop(s, "card_lock_z")
            col.prop(s, "card_random_rot")
            col.prop(s, "seed")
            col.prop(s, "keep_curve")
            layout.separator(factor=0.5)
            layout.operator("tree_array.bake_for_export", icon='EXPORT')
        else:
            mod = mesh_scatter.get_mesh_scatter_modifier(obj)
            if mod is None:
                layout.operator("tree_array.add_mesh_modifier", icon='OUTLINER_OB_POINTCLOUD')
                return

            s = obj.tree_array_mesh
            col = layout.column(align=True)
            col.label(text="模式: 沿网格表面分布 (Mesh)", icon='MESH_DATA')
            col.prop(s, "keep_mesh")
            uv_row = col.row(align=True)
            uv_row.prop_search(s, "uv_map_name", obj.data, "uv_layers", text="UV 层")
            uv_row.operator("tree_array.add_uv_layer", text="", icon='ADD')
            uv_row.operator("tree_array.remove_uv_layer", text="", icon='REMOVE')
            if not s.uv_map_name:
                active_uv = obj.data.uv_layers.active.name if obj.data.uv_layers.active else "自动生成"
                col.label(text=f"留空默认使用: {active_uv}", icon='INFO')
            layout.separator(factor=0.5)
            layout.operator("tree_array.bake_for_export", icon='EXPORT')


# --- Curve Sub-Panels ---

class TREEARRAY_PT_height_curve(Panel):
    bl_label = "树高度曲线 (Height Curve)"
    bl_idname = "TREEARRAY_PT_height_curve"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"
    bl_parent_id = "TREEARRAY_PT_main"

    @classmethod
    def poll(cls, context):
        return get_height_curve_node(context.active_object) is not None

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        node = get_height_curve_node(obj)

        layout.label(text="横轴: 曲线位置 (0→1) | 纵轴: 高度权重", icon='FCURVE')
        layout.template_curve_mapping(node, "mapping")

        row = layout.row(align=True)
        for label, preset in [
            ("平", 'FLAT'),
            ("渐高", 'ASCEND'),
            ("渐低", 'DESCEND'),
            ("拱形", 'ARCH'),
            ("波浪", 'WAVE'),
        ]:
            op = row.operator("tree_array.curve_preset", text=label)
            op.preset = preset


class TREEARRAY_PT_sources(Panel):
    bl_label = "树种来源 (Curve Objects)"
    bl_idname = "TREEARRAY_PT_sources"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"
    bl_parent_id = "TREEARRAY_PT_main"

    @classmethod
    def poll(cls, context):
        return get_tree_array_modifier(context.active_object) is not None

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        s = obj.tree_array

        row = layout.row(align=True)
        row.prop(s, "use_ellipsoid", toggle=True, icon='MESH_UVSPHERE')
        sub = row.row(align=True)
        sub.enabled = s.use_ellipsoid
        sub.prop(s, "ellipsoid_weight", text="比例")

        row = layout.row(align=True)
        row.prop(s, "use_cone", toggle=True, icon='MESH_CONE')
        sub = row.row(align=True)
        sub.enabled = s.use_cone
        sub.prop(s, "cone_weight", text="比例")

        if s.use_ellipsoid or s.use_cone:
            t_col = layout.column(align=True)
            t_col.prop(s, "trunk_ratio", slider=True)
            t_col.prop(s, "trunk_diameter_ratio", slider=True)
            t_col.prop(s, "canopy_tiers")
            if s.canopy_tiers > 1:
                t_col.prop(s, "canopy_overlap", slider=True)
            t_col.prop(s, "shade_smooth")

        layout.separator()
        layout.label(text="自定义物体 / Card (右列为比例):")
        row = layout.row()
        row.template_list(
            "TREEARRAY_UL_objects",
            "",
            s,
            "tree_objects",
            s,
            "tree_objects_index",
            rows=4,
        )
        col = row.column(align=True)
        col.operator("tree_array.add_object", icon='ADD', text="")
        col.operator("tree_array.add_card", icon='IMAGE_PLANE', text="")
        col.operator("tree_array.remove_object", icon='REMOVE', text="")
        col.separator()
        col.operator("tree_array.clear_objects", icon='TRASH', text="")

        if 0 <= s.tree_objects_index < len(s.tree_objects):
            item = s.tree_objects[s.tree_objects_index]
            box = layout.box()
            box.prop(item, "source_type", expand=True)
            if item.source_type == 'CARD':
                box.template_ID(item, "image", open="image.open")
            else:
                box.prop(item, "obj", text="物体")
            box.prop(item, "weight", text="比例 (Ratio)")

        has_any = (
            (s.use_ellipsoid and s.ellipsoid_weight > 0.0)
            or (s.use_cone and s.cone_weight > 0.0)
            or any(
                it.weight > 0.0 and (it.source_type == 'CARD' or it.obj is not None)
                for it in s.tree_objects
            )
        )
        if not has_any:
            layout.label(text="未选择有效树模型（或比例全为 0）", icon='ERROR')


# --- Mesh Sub-Panels ---

class TREEARRAY_PT_mesh_items(Panel):
    bl_label = "分布物体列表 (Mesh Objects)"
    bl_idname = "TREEARRAY_PT_mesh_items"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"
    bl_parent_id = "TREEARRAY_PT_main"

    @classmethod
    def poll(cls, context):
        return mesh_scatter.get_mesh_scatter_modifier(context.active_object) is not None

    def draw_header(self, context):
        layout = self.layout
        obj = context.active_object
        if obj is not None and obj.type == 'MESH':
            layout.prop(obj.tree_array_mesh, "preview_mask", text="", icon='SHADING_TEXTURE')
        op = layout.operator("tree_array.paint_mask", text="", icon='BRUSH_DATA')
        op.mode = 'MASK'

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        s = obj.tree_array_mesh

        row = layout.row()
        row.template_list(
            "TREEARRAY_UL_mesh_items",
            "",
            s,
            "items",
            s,
            "items_index",
            rows=4,
        )
        col = row.column(align=True)
        op_ell = col.operator("tree_array.add_mesh_item", icon='MESH_UVSPHERE', text="")
        op_ell.source_type = 'ELLIPSOID'
        op_cone = col.operator("tree_array.add_mesh_item", icon='MESH_CONE', text="")
        op_cone.source_type = 'CONE'
        op_obj = col.operator("tree_array.add_mesh_item", icon='OBJECT_DATA', text="")
        op_obj.source_type = 'OBJECT'
        col.operator("tree_array.add_mesh_card", icon='IMAGE_PLANE', text="")
        col.separator()
        col.operator("tree_array.remove_mesh_item", icon='REMOVE', text="")

        if 0 <= s.items_index < len(s.items):
            item = s.items[s.items_index]
            box = layout.box()
            box.prop(item, "source_type", expand=True)
            if item.source_type in {'ELLIPSOID', 'CONE'}:
                t_col = box.column(align=True)
                t_col.prop(item, "trunk_ratio", slider=True)
                t_col.prop(item, "trunk_diameter_ratio", slider=True)
                t_col.prop(item, "canopy_tiers")
                if item.canopy_tiers > 1:
                    t_col.prop(item, "canopy_overlap", slider=True)
                t_col.prop(item, "shade_smooth")
            elif item.source_type == 'CARD':
                box.template_ID(item, "image", open="image.open")
                box.prop(item, "card_lock_z")
            elif item.source_type == 'OBJECT':
                box.prop(item, "obj", text="物体")
            col_row = box.row(align=True)
            col_row.label(text="该物体颜色贴图 (按 UV 取色):", icon='IMAGE_DATA')
            op_cp = col_row.operator("tree_array.paint_mask", text="颜色笔刷", icon='BRUSH_DATA')
            op_cp.mode = 'COLOR'
            box.template_ID(item, "color_image", open="image.open")
            color_b_row = box.row(align=True)
            color_b_row.prop(s, "color_brush_rgb", text="笔刷颜色")
            if item.source_type == 'CARD' and item.color_image is not None:
                c_col = box.column(align=True)
                c_col.prop(item, "card_tint_blend")
                c_col.prop(item, "card_tint_strength", slider=True)
            dist_col = box.column(align=True)
            dist_col.label(text="分布方式:")
            dist_col.prop(item, "distribute_method", expand=True)
            if item.distribute_method == 'RANDOM':
                box.prop(item, "density")
            elif item.distribute_method == 'POISSON':
                box.prop(item, "density")
                box.prop(item, "distance_min")
            elif item.distribute_method == 'XY_GRID':
                row = box.row(align=True)
                row.prop(item, "array_spacing_x")
                row.prop(item, "array_spacing_y")
                box.prop(item, "array_use_density_prob")
            elif item.distribute_method == 'UV_GRID':
                row = box.row(align=True)
                row.prop(item, "uv_count_u")
                row.prop(item, "uv_count_v")
                box.prop(item, "array_use_density_prob")
            elif item.distribute_method == 'SIMPLE_XY':
                row = box.row(align=True)
                row.prop(item, "simple_count_x")
                row.prop(item, "simple_count_y")
                row = box.row(align=True)
                row.prop(item, "array_spacing_x")
                row.prop(item, "array_spacing_y")
                box.prop(item, "array_use_density_prob")
            box.prop(item, "density_threshold")
            box.prop(item, "seed")


class TREEARRAY_PT_mesh_mask_brush(Panel):
    bl_label = "灰度图 & 3D 笔刷 (Grayscale Mask)"
    bl_idname = "TREEARRAY_PT_mesh_mask_brush"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"
    bl_parent_id = "TREEARRAY_PT_main"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if mesh_scatter.get_mesh_scatter_modifier(obj) is None:
            return False
        s = obj.tree_array_mesh
        return 0 <= s.items_index < len(s.items)

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        s = obj.tree_array_mesh
        item = s.items[s.items_index]

        layout.template_ID(item, "mask_image", open="image.open")
        row = layout.row(align=True)
        row.operator("tree_array.mask_create", text="新建", icon='FILE_NEW')
        op_f1 = row.operator("tree_array.mask_fill", text="全白")
        op_f1.value = 1.0
        op_f0 = row.operator("tree_array.mask_fill", text="全黑")
        op_f0.value = 0.0
        row.operator("tree_array.mask_invert", text="反转")
        row.operator("tree_array.mask_pack", text="", icon='PACKAGE')

        layout.prop(s, "preview_mask", toggle=True, icon='SHADING_TEXTURE')

        layout.separator()
        box = layout.box()
        box.label(text="笔刷参数 (Brush Settings):", icon='BRUSH_DATA')
        col = box.column(align=True)
        col.prop(s, "brush_value", slider=True)
        col.prop(s, "brush_feather", slider=True)
        col.row(align=True).prop(s, "brush_falloff", expand=True)
        col.prop(s, "brush_opacity", slider=True)
        col.prop(s, "brush_radius")
        op_mp = box.operator("tree_array.paint_mask", icon='BRUSH_DATA', text="开始 3D 笔刷绘制")
        op_mp.mode = 'MASK'
        box.label(text="绘制时可直接拖动上方滑块实时生效", icon='INFO')
        box.label(text="[/]或Alt+滚轮=半径  Q/E=透明度")
        box.label(text="Shift+滚轮=羽化  -/=或Ctrl+滚轮=灰度")
        box.label(text="Shift+左键=擦除  Esc/右键=结束")


class TREEARRAY_PT_mesh_scale_curve(Panel):
    bl_label = "灰度图 → 缩放曲线 (Scale Curve)"
    bl_idname = "TREEARRAY_PT_mesh_scale_curve"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"
    bl_parent_id = "TREEARRAY_PT_main"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if mesh_scatter.get_mesh_scatter_modifier(obj) is None:
            return False
        s = obj.tree_array_mesh
        return 0 <= s.items_index < len(s.items) and mesh_scatter.get_item_curve_node(obj, s.items[s.items_index], 'SCALE') is not None

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        s = obj.tree_array_mesh
        item = s.items[s.items_index]
        node = mesh_scatter.get_item_curve_node(obj, item, 'SCALE')

        col = layout.column(align=True)
        col.prop(item, "scale_min")
        col.prop(item, "scale_max")
        col.prop(item, "scale_mode")
        if item.scale_mode == 'HEIGHT_ONLY':
            col.prop(item, "width_scale")

        layout.label(text="横轴: 灰度值 (0→1) | 纵轴: 缩放权重", icon='FCURVE')
        layout.template_curve_mapping(node, "mapping")

        row = layout.row(align=True)
        for label, preset in [
            ("平", 'FLAT'),
            ("渐大", 'ASCEND'),
            ("渐小", 'DESCEND'),
            ("拱形", 'ARCH'),
            ("波浪", 'WAVE'),
        ]:
            op = row.operator("tree_array.mesh_curve_preset", text=label)
            op.target = 'SCALE'
            op.preset = preset


class TREEARRAY_PT_mesh_rot_curve(Panel):
    bl_label = "灰度图 → 旋转曲线 (Rotation Curve)"
    bl_idname = "TREEARRAY_PT_mesh_rot_curve"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"
    bl_parent_id = "TREEARRAY_PT_main"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if mesh_scatter.get_mesh_scatter_modifier(obj) is None:
            return False
        s = obj.tree_array_mesh
        return 0 <= s.items_index < len(s.items) and mesh_scatter.get_item_curve_node(obj, s.items[s.items_index], 'ROT') is not None

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        s = obj.tree_array_mesh
        item = s.items[s.items_index]
        node = mesh_scatter.get_item_curve_node(obj, item, 'ROT')

        col = layout.column(align=True)
        if item.source_type != 'CARD':
            col.prop(item, "rot_axis", expand=True)
            col.prop(item, "rot_min")
            col.prop(item, "rot_max")
        else:
            col.label(text="Card 模式: 始终朝向相机 (0° 表示直立)", icon='IMAGE_PLANE')
            col.prop(item, "rot_min", text="最小倾角 (°)")
            col.prop(item, "rot_max", text="最大倾角 (°)")
        col.prop(item, "random_rot_jitter")

        layout.label(text="横轴: 灰度值 (0→1) | 纵轴: 旋转权重", icon='FCURVE')
        layout.template_curve_mapping(node, "mapping")

        row = layout.row(align=True)
        for label, preset in [
            ("平", 'FLAT'),
            ("渐大", 'ASCEND'),
            ("渐小", 'DESCEND'),
            ("拱形", 'ARCH'),
            ("波浪", 'WAVE'),
        ]:
            op = row.operator("tree_array.mesh_curve_preset", text=label)
            op.target = 'ROT'
            op.preset = preset


class TREEARRAY_PT_mesh_profile_curve(Panel):
    bl_label = "树形轮廓曲线 (Profile Curve)"
    bl_idname = "TREEARRAY_PT_mesh_profile_curve"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"
    bl_parent_id = "TREEARRAY_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if mesh_scatter.get_mesh_scatter_modifier(obj) is None:
            return False
        s = obj.tree_array_mesh
        if not (0 <= s.items_index < len(s.items)):
            return False
        item = s.items[s.items_index]
        return item.source_type in {'ELLIPSOID', 'CONE'} and mesh_scatter.get_item_curve_node(obj, item, 'PROFILE') is not None

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        s = obj.tree_array_mesh
        item = s.items[s.items_index]
        node = mesh_scatter.get_item_curve_node(obj, item, 'PROFILE')

        layout.prop(item, "use_profile_curve")
        col = layout.column(align=True)
        col.enabled = item.use_profile_curve
        col.label(text="横轴: 树高 (0=底 → 1=顶) | 纵轴: 粗细", icon='FCURVE')
        col.label(text="(Blender 曲线控件暂不支持旋转为竖向)")
        col.template_curve_mapping(node, "mapping")

        row = col.row(align=True)
        for label, preset in [
            ("圆柱", 'FLAT'),
            ("圆锥", 'TAPER'),
            ("纺锤", 'SPINDLE'),
            ("阔叶", 'OAK'),
        ]:
            op = row.operator("tree_array.mesh_curve_preset", text=label)
            op.target = 'PROFILE'
            op.preset = preset


# --- Shared PNG Card Library Panel (Curve & Mesh) ---

class TREEARRAY_PT_card_library(Panel):
    bl_label = "PNG 卡片资源库 (共享)"
    bl_idname = "TREEARRAY_PT_card_library"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tree Array"
    bl_parent_id = "TREEARRAY_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type in {'CURVE', 'MESH'}

    def draw(self, context):
        card_library.draw_card_library_section(self.layout, context)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

CLASSES = (
    TreeArrayObjectItem,
    TreeArraySettings,
    TREEARRAY_UL_objects,
    TREEARRAY_OT_add_modifier,
    TREEARRAY_OT_add_object_slot,
    TREEARRAY_OT_add_card,
    TREEARRAY_OT_remove_object_slot,
    TREEARRAY_OT_clear_objects,
    TREEARRAY_OT_curve_preset,
    TREEARRAY_PT_main,
    TREEARRAY_PT_height_curve,
    TREEARRAY_PT_sources,
    TREEARRAY_PT_mesh_items,
    TREEARRAY_PT_mesh_mask_brush,
    TREEARRAY_PT_mesh_scale_curve,
    TREEARRAY_PT_mesh_rot_curve,
    TREEARRAY_PT_mesh_profile_curve,
    TREEARRAY_PT_card_library,
)


def register():
    card_library.register()
    brush_paint.register()
    mesh_scatter.register()
    export_bake.register()
    presets.register()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.tree_array = PointerProperty(type=TreeArraySettings)


def unregister():
    if hasattr(bpy.types.Object, "tree_array"):
        del bpy.types.Object.tree_array
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    presets.unregister()
    export_bake.unregister()
    mesh_scatter.unregister()
    brush_paint.unregister()
    card_library.unregister()


if __name__ == "__main__":
    register()

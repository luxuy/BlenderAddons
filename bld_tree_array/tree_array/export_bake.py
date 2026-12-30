"""One-click bake of live Tree Array Geometry Nodes instances into a Three.js / glTF-ready mesh.

Leaves the original object and its editable Geometry Nodes modifier completely untouched.
Realizes all instances, preserves per-instance 'ta_color' as a mesh COLOR attribute
(exported as glTF COLOR_0), and switches exported materials from INSTANCER to GEOMETRY domain.
"""

import bpy
from bpy.types import Operator


def _ensure_gltf_vertex_color_material(mat):
    """Return a copy of mat that reads 'ta_color' from GEOMETRY domain (for glTF COLOR_0 export)."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return mat
    nt = mat.node_tree
    has_instancer_ta = any(
        n.type == 'ATTRIBUTE'
        and n.attribute_name == 'ta_color'
        and n.attribute_type == 'INSTANCER'
        for n in nt.nodes
    )
    if not has_instancer_ta:
        return mat

    exp_name = f"{mat.name}_Export"
    exp_mat = bpy.data.materials.get(exp_name)
    if exp_mat is None:
        exp_mat = mat.copy()
        exp_mat.name = exp_name

    for n in exp_mat.node_tree.nodes:
        if n.type == 'ATTRIBUTE' and n.attribute_name == 'ta_color':
            n.attribute_type = 'GEOMETRY'
            # Prefer standard glTF-friendly color attribute name 'Color' if renamed on bake
            n.attribute_name = 'Color'
    return exp_mat


def bake_tree_array_to_mesh(context, src_obj, include_source_geom=False):
    """Bake src_obj's Tree Array modifier into a new realized mesh object.

    Returns the newly created bpy.types.Object.
    """
    from . import get_tree_array_modifier, mesh_scatter

    if src_obj.type == 'MESH':
        mod = mesh_scatter.get_mesh_scatter_modifier(src_obj)
    elif src_obj.type == 'CURVE':
        mod = get_tree_array_modifier(src_obj)
    else:
        raise ValueError("Selected object must be a Curve or Mesh with a Tree Array modifier.")

    if mod is None or mod.node_group is None:
        raise ValueError(f"Object '{src_obj.name}' does not have a Tree Array modifier.")

    # Create temporary duplicate object & node group so the original stays 100% untouched
    tmp_obj = src_obj.copy()
    tmp_obj.data = src_obj.data.copy()
    tmp_obj.name = f"__TA_BakeTmp_{src_obj.name}"
    context.collection.objects.link(tmp_obj)

    tmp_ng = mod.node_group.copy()
    tmp_ng.name = f"__TA_BakeNG_{src_obj.name}"

    try:
        tmp_mod = tmp_obj.modifiers.get(mod.name)
        if tmp_mod is None:
            for m in tmp_obj.modifiers:
                if m.type == 'NODES' and m.node_group is not None:
                    tmp_mod = m
                    break
        if tmp_mod is None:
            raise RuntimeError("Could not locate Nodes modifier on temporary clone.")
        tmp_mod.node_group = tmp_ng

        nodes = tmp_ng.nodes
        links = tmp_ng.links

        # Toggle Keep Mesh / Keep Curve switch on temporary node tree
        for sw_name in ("TA_KeepCurveSwitch", "TA_M_KeepMeshSwitch"):
            sw = nodes.get(sw_name)
            if sw is not None:
                sw.inputs["Switch"].default_value = bool(include_source_geom)

        # Insert RealizeInstances immediately before GroupOutput
        g_out = next((n for n in nodes if n.type == 'GROUP_OUTPUT'), None)
        if g_out is None or not g_out.inputs["Geometry"].links:
            raise RuntimeError("Tree Array node group has no connected Group Output geometry.")
        prev_sock = g_out.inputs["Geometry"].links[0].from_socket
        for lnk in list(g_out.inputs["Geometry"].links):
            links.remove(lnk)

        realize = nodes.new("GeometryNodeRealizeInstances")
        realize.location = (g_out.location.x - 180, g_out.location.y)
        # Ensure realized attributes work cleanly with legacy_behavior=False
        if "Realize All" in realize.inputs:
            realize.inputs["Realize All"].default_value = True
        links.new(prev_sock, realize.inputs["Geometry"])
        links.new(realize.outputs["Geometry"], g_out.inputs["Geometry"])

        context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        eval_obj = tmp_obj.evaluated_get(depsgraph)

        baked_mesh = bpy.data.meshes.new_from_object(
            eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph
        )
        baked_name = f"{src_obj.name}_ThreeJS_Baked"
        baked_mesh.name = baked_name

        # Rename 'ta_color' -> 'Color' (CORNER/POINT domain) so glTF exports it cleanly as COLOR_0
        ta_attr = baked_mesh.attributes.get("ta_color")
        if ta_attr is not None:
            if "Color" not in baked_mesh.attributes:
                ta_attr.name = "Color"
            baked_mesh.color_attributes.render_color_index = max(
                0, baked_mesh.color_attributes.find("Color")
            )
            baked_mesh.color_attributes.active_color_name = "Color"

        # Convert INSTANCER-domain ta_color materials to GEOMETRY-domain export copies
        for i, mat in enumerate(list(baked_mesh.materials)):
            if mat is not None:
                baked_mesh.materials[i] = _ensure_gltf_vertex_color_material(mat)

        baked_obj = bpy.data.objects.new(baked_name, baked_mesh)
        baked_obj.matrix_world = src_obj.matrix_world.copy()
        context.collection.objects.link(baked_obj)
        return baked_obj
    finally:
        if tmp_obj.name in bpy.data.objects:
            tmp_data = tmp_obj.data
            bpy.data.objects.remove(tmp_obj, do_unlink=True)
            if tmp_data is not None and tmp_data.users == 0:
                if src_obj.type == 'MESH':
                    bpy.data.meshes.remove(tmp_data)
                elif src_obj.type == 'CURVE':
                    bpy.data.curves.remove(tmp_data)
        if tmp_ng.name in bpy.data.node_groups:
            bpy.data.node_groups.remove(tmp_ng, do_unlink=True)


class TREEARRAY_OT_bake_for_export(Operator):
    bl_idname = "tree_array.bake_for_export"
    bl_label = "烘焙为 Three.js / glTF 网格"
    bl_description = (
        "Create a realized mesh copy ready for Three.js / glTF / GLB export "
        "(preserves per-tree colors as vertex color COLOR_0; keeps original editable)"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from . import get_tree_array_modifier, mesh_scatter
        obj = context.active_object
        if obj is None:
            return False
        if obj.type == 'MESH':
            return mesh_scatter.get_mesh_scatter_modifier(obj) is not None
        if obj.type == 'CURVE':
            return get_tree_array_modifier(obj) is not None
        return False

    def execute(self, context):
        src_obj = context.active_object
        try:
            baked_obj = bake_tree_array_to_mesh(context, src_obj, include_source_geom=False)
        except Exception as exc:
            self.report({"ERROR"}, f"烘焙失败: {exc}")
            return {"CANCELLED"}

        bpy.ops.object.select_all(action='DESELECT')
        baked_obj.select_set(True)
        context.view_layer.objects.active = baked_obj

        n_verts = len(baked_obj.data.vertices)
        n_faces = len(baked_obj.data.polygons)
        has_col = "Color" in baked_obj.data.attributes
        self.report(
            {"INFO"},
            f"已生成 '{baked_obj.name}' ({n_verts} 顶点, {n_faces} 面, 顶点色={'有' if has_col else '无'})",
        )
        return {"FINISHED"}


CLASSES = (TREEARRAY_OT_bake_for_export,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

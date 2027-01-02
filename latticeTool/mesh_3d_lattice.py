bl_info = {
    "name": "Mesh 3D Lattice",
    "author": "Gemini",
    "version": (1, 2, 1),
    "blender": (5, 0, 0),
    "location": "View3D (N-Panel: 3D Lattice & Right-Click)",
    "description": "完整 3D Lattice 工作流：创建 → 设定初始位置（支持原位重采样 U/V/W）→ 绑定并实时驱动 Mesh（含一键复原为规整 Box 与局部顶点组绑定）",
    "category": "Object",
}

import bpy
import bmesh
from mathutils import Vector, Matrix
from bpy.types import Operator, Panel, PropertyGroup
from bpy.props import (
    IntProperty,
    EnumProperty,
    StringProperty,
    PointerProperty,
)

_CAGE_NAME = "__MESH_3D_LATTICE_CAGE__"
_MOD_NAME = "__MESH_3D_LATTICE_MOD__"
_VG_NAME = "__MESH_3D_LATTICE_VG__"
_UPDATING = False
# 绑定前原始局部顶点坐标备份: { target_obj_name: [Vector, ...] }
_MESH_BACKUP_CACHE = {}


# ==========================================
# 三线性插值与重采样数学
# ==========================================
def _axis_cell(res, param):
    if res <= 1:
        return 0, 0, 0.0
    f = param * (res - 1)
    c0 = min(int(f), res - 2)
    return c0, c0 + 1, f - c0


def trilinear_eval(grid, u_res, v_res, w_res, u, v, w):
    ci0, ci1, s = _axis_cell(u_res, u)
    cj0, cj1, t = _axis_cell(v_res, v)
    ck0, ck1, r = _axis_cell(w_res, w)

    def idx(i, j, k):
        return k * (u_res * v_res) + j * u_res + i

    c000 = grid[idx(ci0, cj0, ck0)]
    c100 = grid[idx(ci1, cj0, ck0)]
    c010 = grid[idx(ci0, cj1, ck0)]
    c110 = grid[idx(ci1, cj1, ck0)]
    c001 = grid[idx(ci0, cj0, ck1)]
    c101 = grid[idx(ci1, cj0, ck1)]
    c011 = grid[idx(ci0, cj1, ck1)]
    c111 = grid[idx(ci1, cj1, ck1)]

    c00 = c000.lerp(c100, s)
    c10 = c010.lerp(c110, s)
    c01 = c001.lerp(c101, s)
    c11 = c011.lerp(c111, s)

    c0 = c00.lerp(c10, t)
    c1 = c01.lerp(c11, t)
    return c0.lerp(c1, r)


def _tag_redraw_3d_views(context):
    screen = getattr(context, "screen", None)
    if screen is not None:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _get_lattice_rest_bounds(lat_data):
    """从 Blender 原生只读静止坐标 p.co 获取真实局部包围盒 (min_c, max_c)"""
    pts = lat_data.points
    if not pts:
        return Vector((-0.5, -0.5, -0.5)), Vector((0.5, 0.5, 0.5))
    min_c = Vector((
        min(p.co.x for p in pts),
        min(p.co.y for p in pts),
        min(p.co.z for p in pts),
    ))
    max_c = Vector((
        max(p.co.x for p in pts),
        max(p.co.y for p in pts),
        max(p.co.z for p in pts),
    ))
    return min_c, max_c


def _is_lattice_at_rest(lat_data, tol=1e-5):
    """直接对比控制点当前位置 p.co_deform 与 Blender 原生只读静止坐标 p.co"""
    for p in lat_data.points:
        if (p.co_deform - p.co).length > tol:
            return False
    return True


def _eval_lattice_local(pts, u_res, v_res, w_res, q, min_c, max_c):
    """在 Lattice 局部静止坐标 q (min_c..max_c) 处求变形后坐标（与 KEY_LINEAR 一致）"""
    span_x = max_c.x - min_c.x
    span_y = max_c.y - min_c.y
    span_z = max_c.z - min_c.z
    u = 0.5 if (u_res <= 1 or span_x < 1e-6) else (q.x - min_c.x) / span_x
    v = 0.5 if (v_res <= 1 or span_y < 1e-6) else (q.y - min_c.y) / span_y
    w = 0.5 if (w_res <= 1 or span_z < 1e-6) else (q.z - min_c.z) / span_z
    base = trilinear_eval(pts, u_res, v_res, w_res, u, v, w)
    # 对分辨率为 1 的退化轴，Blender 原生修改器会保留局部轴偏移
    ox = q.x if u_res <= 1 else 0.0
    oy = q.y if v_res <= 1 else 0.0
    oz = q.z if w_res <= 1 else 0.0
    return base + Vector((ox, oy, oz))


def _inverse_lattice_local(pts, u_res, v_res, w_res, p_target, min_c, max_c, max_iter=18, tol=1e-6):
    """牛顿迭代求 F(q) = p_target，支持 3D 与单轴为 1 的平面 Lattice"""
    active_axes = []
    if u_res > 1:
        active_axes.append(0)
    if v_res > 1:
        active_axes.append(1)
    if w_res > 1:
        active_axes.append(2)

    if len(active_axes) == 0:
        return p_target.copy()

    center_c = (min_c + max_c) * 0.5
    q = p_target.copy()
    if len(active_axes) == 3:
        eps = 1e-4
        for _ in range(max_iter):
            cur = _eval_lattice_local(pts, u_res, v_res, w_res, q, min_c, max_c)
            err = cur - p_target
            if err.length < tol:
                break
            dx = (_eval_lattice_local(pts, u_res, v_res, w_res, q + Vector((eps, 0.0, 0.0)), min_c, max_c) - cur) / eps
            dy = (_eval_lattice_local(pts, u_res, v_res, w_res, q + Vector((0.0, eps, 0.0)), min_c, max_c) - cur) / eps
            dz = (_eval_lattice_local(pts, u_res, v_res, w_res, q + Vector((0.0, 0.0, eps)), min_c, max_c) - cur) / eps
            jac = Matrix((
                (dx.x, dy.x, dz.x),
                (dx.y, dy.y, dz.y),
                (dx.z, dy.z, dz.z),
            ))
            if abs(jac.determinant()) < 1e-12:
                break
            delta = jac.inverted() @ err
            q -= delta
            if delta.length < tol:
                break
        return q

    if len(active_axes) == 2:
        a0, a1 = active_axes[0], active_axes[1]
        eps = 1e-4
        q[a0] = center_c[a0]
        q[a1] = center_c[a1]
        free_ax = 3 - a0 - a1
        q[free_ax] = center_c[free_ax]
        for _ in range(max_iter):
            cur = _eval_lattice_local(pts, u_res, v_res, w_res, q, min_c, max_c)
            e0 = cur[a0] - p_target[a0]
            e1 = cur[a1] - p_target[a1]
            if (e0 * e0 + e1 * e1) < tol * tol:
                break
            q0 = q.copy()
            q0[a0] += eps
            c0 = _eval_lattice_local(pts, u_res, v_res, w_res, q0, min_c, max_c)
            q1 = q.copy()
            q1[a1] += eps
            c1 = _eval_lattice_local(pts, u_res, v_res, w_res, q1, min_c, max_c)

            j00 = (c0[a0] - cur[a0]) / eps
            j01 = (c1[a0] - cur[a0]) / eps
            j10 = (c0[a1] - cur[a1]) / eps
            j11 = (c1[a1] - cur[a1]) / eps
            det = j00 * j11 - j01 * j10
            if abs(det) < 1e-12:
                break
            q[a0] -= (e0 * j11 - e1 * j01) / det
            q[a1] -= (j00 * e1 - j10 * e0) / det
        # 精确补齐退化轴偏移，确保绑定瞬间 Mesh 纹丝不动
        cur_final = _eval_lattice_local(pts, u_res, v_res, w_res, q, min_c, max_c)
        q[free_ax] = p_target[free_ax] - cur_final[free_ax] + q[free_ax]
        return q

    # 仅 1 个有效轴
    a0 = active_axes[0]
    eps = 1e-4
    q[a0] = center_c[a0]
    other = [i for i in (0, 1, 2) if i != a0]
    q[other[0]] = center_c[other[0]]
    q[other[1]] = center_c[other[1]]
    for _ in range(max_iter):
        cur = _eval_lattice_local(pts, u_res, v_res, w_res, q, min_c, max_c)
        err = cur[a0] - p_target[a0]
        if abs(err) < tol:
            break
        q0 = q.copy()
        q0[a0] += eps
        c0 = _eval_lattice_local(pts, u_res, v_res, w_res, q0, min_c, max_c)
        d = (c0[a0] - cur[a0]) / eps
        if abs(d) < 1e-12:
            break
        q[a0] -= err / d
    cur_final = _eval_lattice_local(pts, u_res, v_res, w_res, q, min_c, max_c)
    for ax in other:
        q[ax] = p_target[ax] - cur_final[ax] + q[ax]
    return q


def read_lattice_points(lat_data):
    u_res, v_res, w_res = lat_data.points_u, lat_data.points_v, lat_data.points_w
    total = u_res * v_res * w_res
    if total == 0 or len(lat_data.points) != total:
        return None
    return [p.co_deform.copy() for p in lat_data.points]


def write_lattice_points(lat_data, pts):
    flat = []
    extend = flat.extend
    for p in pts:
        extend((p.x, p.y, p.z))
    lat_data.points.foreach_set("co_deform", flat)
    lat_data.update_tag()


def resample_lattice_points(old_pts, old_u, old_v, old_w, new_u, new_v, new_w):
    if not old_pts or old_u < 1 or old_v < 1 or old_w < 1:
        return None
    new_pts = []
    for k in range(new_w):
        w = 0.5 if new_w <= 1 else k / (new_w - 1)
        for j in range(new_v):
            v = 0.5 if new_v <= 1 else j / (new_v - 1)
            for i in range(new_u):
                u = 0.5 if new_u <= 1 else i / (new_u - 1)
                new_pts.append(trilinear_eval(old_pts, old_u, old_v, old_w, u, v, w))
    return new_pts


def reset_lattice_to_box_coords(lat_data, bounds_mode='FIT_BOUNDS'):
    u_res, v_res, w_res = lat_data.points_u, lat_data.points_v, lat_data.points_w
    total = u_res * v_res * w_res
    if total == 0 or len(lat_data.points) != total:
        return False

    if bounds_mode == 'UNIT_BOX':
        min_c, max_c = _get_lattice_rest_bounds(lat_data)
    else:
        pts = [p.co_deform for p in lat_data.points]
        min_c = Vector((
            min(p.x for p in pts),
            min(p.y for p in pts),
            min(p.z for p in pts),
        ))
        max_c = Vector((
            max(p.x for p in pts),
            max(p.y for p in pts),
            max(p.z for p in pts),
        ))

    u_coords = [min_c.x] if u_res <= 1 else [min_c.x + (i / (u_res - 1)) * (max_c.x - min_c.x) for i in range(u_res)]
    v_coords = [min_c.y] if v_res <= 1 else [min_c.y + (j / (v_res - 1)) * (max_c.y - min_c.y) for j in range(v_res)]
    w_coords = [min_c.z] if w_res <= 1 else [min_c.z + (k / (w_res - 1)) * (max_c.z - min_c.z) for k in range(w_res)]

    flat_coords = []
    extend = flat_coords.extend
    for z in w_coords:
        for y in v_coords:
            for x in u_coords:
                extend((x, y, z))

    lat_data.points.foreach_set("co_deform", flat_coords)
    lat_data.update_tag()
    return True


def _cleanup_modifier_and_vg(target_obj, remove_vg=True):
    if not target_obj or target_obj.type != 'MESH':
        return
    mod = target_obj.modifiers.get(_MOD_NAME)
    if mod:
        target_obj.modifiers.remove(mod)
    if remove_vg:
        vg = target_obj.vertex_groups.get(_VG_NAME)
        if vg:
            target_obj.vertex_groups.remove(vg)


def _enter_lattice_edit(context, cage_obj):
    if not cage_obj:
        return
    if context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    cage_obj.select_set(True)
    context.view_layer.objects.active = cage_obj
    bpy.ops.object.mode_set(mode='EDIT')


# ==========================================
# 数据结构与状态机
# ==========================================
def _on_res_changed(self, context):
    """在 SETUP（未绑定）状态下修改 U/V/W 细分时，原位三线性重采样 Lattice 控制点"""
    global _UPDATING
    if _UPDATING:
        return
    if self.state != 'SETUP':
        return
    cage_obj = bpy.data.objects.get(self.cage_obj_name)
    if not cage_obj or cage_obj.type != 'LATTICE':
        return
    if context is None or not getattr(context, "view_layer", None):
        return

    lat = cage_obj.data
    new_u, new_v, new_w = self.res_u, self.res_v, self.res_w
    old_u, old_v, old_w = lat.points_u, lat.points_v, lat.points_w
    if (old_u, old_v, old_w) == (new_u, new_v, new_w):
        return

    _UPDATING = True
    try:
        was_edit = (cage_obj.mode == 'EDIT')
        if was_edit:
            bpy.ops.object.mode_set(mode='OBJECT')

        old_pts = read_lattice_points(lat)
        resampled = resample_lattice_points(old_pts, old_u, old_v, old_w, new_u, new_v, new_w)

        lat.points_u = new_u
        lat.points_v = new_v
        lat.points_w = new_w

        if resampled is not None and len(resampled) == len(lat.points):
            write_lattice_points(lat, resampled)
        else:
            reset_lattice_to_box_coords(lat, bounds_mode='UNIT_BOX')

        if was_edit:
            _enter_lattice_edit(context, cage_obj)
    finally:
        _UPDATING = False


def _poll_mesh(self, obj):
    return obj is not None and obj.type == 'MESH'


def _poll_lattice(self, obj):
    return obj is not None and obj.type == 'LATTICE'


class Mesh3DLatticeSettings(PropertyGroup):
    res_u: IntProperty(
        name="U", default=3, min=1, max=32,
        description="X 方向控制点数量（支持 1，未绑定时修改会原位重采样）",
        update=_on_res_changed,
    )
    res_v: IntProperty(
        name="V", default=3, min=1, max=32,
        description="Y 方向控制点数量（支持 1，未绑定时修改会原位重采样）",
        update=_on_res_changed,
    )
    res_w: IntProperty(
        name="W", default=3, min=1, max=32,
        description="Z 方向控制点数量（支持 1，未绑定时修改会原位重采样）",
        update=_on_res_changed,
    )
    state: EnumProperty(
        name="当前状态",
        items=[
            ('NONE', "未创建", ""),
            ('SETUP', "设定初始位置", "自由调整控制笼贴合目标模型（暂不带动 Mesh）"),
            ('EDIT', "编辑并驱动 Mesh", "控制笼已绑定，拖动控制点将通过原生 Lattice 修改器实时驱动 Mesh"),
        ],
        default='NONE',
    )
    bounds_mode: EnumProperty(
        name="复原范围",
        items=[
            ('FIT_BOUNDS', "保持当前包围盒", "复原为当前控制点的局部外接长方体"),
            ('UNIT_BOX', "标准化 Box [-0.5, 0.5]", "复原到标准 [-0.5, 0.5] 单位立方体"),
        ],
        default='FIT_BOUNDS',
    )
    cage_obj_name: StringProperty(name="控制笼物体", default="")
    target_obj_name: StringProperty(name="目标物体", default="")
    use_vertex_group: StringProperty(name="局部顶点组", default="")
    pick_target: PointerProperty(
        name="目标 Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="选择要绑定的目标 Mesh（也可直接在 3D 视图同时选中 1 个 Mesh 和 1 个 Lattice）",
    )
    pick_cage: PointerProperty(
        name="已有 Lattice",
        type=bpy.types.Object,
        poll=_poll_lattice,
        description="选择场景中已有的 Lattice 控制笼",
    )


# ==========================================
# 动作 1：创建 3D Lattice（进入 SETUP 状态）
# ==========================================
class OBJECT_OT_create_3d_lattice(Operator):
    """根据选中物体（或编辑模式下选中的顶点）创建原生 3D Lattice 控制笼"""
    bl_idname = "object.create_3d_lattice"
    bl_label = "1. 创建 Lattice"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        settings = context.scene.mesh_3d_lattice_settings
        target_obj = context.active_object

        if target_obj.name == settings.cage_obj_name:
            self.report({'WARNING'}, "请先选中目标 Mesh，再创建 Lattice")
            return {'CANCELLED'}

        # 计算目标包围盒（若编辑模式下有选中顶点，仅围绕选中顶点并记录顶点组）
        is_edit = (target_obj.mode == 'EDIT')
        bm = bmesh.from_edit_mesh(target_obj.data) if is_edit else bmesh.new()
        if not is_edit:
            bm.from_mesh(target_obj.data)

        selected_indices = []
        if is_edit:
            local_coords = []
            for v in bm.verts:
                if v.select:
                    local_coords.append(v.co.copy())
                    selected_indices.append(v.index)
            if not local_coords:
                local_coords = [v.co.copy() for v in bm.verts]
                selected_indices = []
        else:
            local_coords = [v.co.copy() for v in bm.verts]
            bm.free()

        if not local_coords:
            self.report({'WARNING'}, "目标物体没有顶点")
            return {'CANCELLED'}

        # 在目标物体的局部坐标系中计算紧密贴合的包围盒（OBB），避免物体旋转后 Lattice 变大
        min_l = Vector((min(p.x for p in local_coords), min(p.y for p in local_coords), min(p.z for p in local_coords)))
        max_l = Vector((max(p.x for p in local_coords), max(p.y for p in local_coords), max(p.z for p in local_coords)))
        local_center = (min_l + max_l) * 0.5
        local_size = max_l - min_l

        _, rot_quat, obj_scale = target_obj.matrix_world.decompose()
        world_center = target_obj.matrix_world @ local_center
        world_size = Vector((
            max(local_size.x * abs(obj_scale.x), 1e-4),
            max(local_size.y * abs(obj_scale.y), 1e-4),
            max(local_size.z * abs(obj_scale.z), 1e-4),
        ))

        # 清理旧控制笼与修改器
        old_target = bpy.data.objects.get(settings.target_obj_name)
        if old_target:
            _cleanup_modifier_and_vg(old_target, remove_vg=True)
        old_cage = bpy.data.objects.get(settings.cage_obj_name)
        if old_cage:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            bpy.data.objects.remove(old_cage, do_unlink=True)

        # 若为局部选点模式，先退出编辑模式写入临时顶点组
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        vg_name = ""
        if selected_indices and len(selected_indices) < len(target_obj.data.vertices):
            vg = target_obj.vertex_groups.get(_VG_NAME)
            if vg:
                target_obj.vertex_groups.remove(vg)
            vg = target_obj.vertex_groups.new(name=_VG_NAME)
            vg.add(selected_indices, 1.0, 'REPLACE')
            vg_name = vg.name

        # 创建原生 Lattice
        u_res, v_res, w_res = settings.res_u, settings.res_v, settings.res_w
        lat_data = bpy.data.lattices.new(_CAGE_NAME)
        lat_data.points_u = u_res
        lat_data.points_v = v_res
        lat_data.points_w = w_res
        lat_data.interpolation_type_u = 'KEY_LINEAR'
        lat_data.interpolation_type_v = 'KEY_LINEAR'
        lat_data.interpolation_type_w = 'KEY_LINEAR'

        cage_obj = bpy.data.objects.new(_CAGE_NAME, lat_data)
        cage_obj.location = world_center
        cage_obj.rotation_euler = rot_quat.to_euler()
        # 按新建 Lattice 控制点的真实局部跨度换算 scale，确保严格贴合目标 bbox
        init_pts = [p.co_deform for p in lat_data.points]
        if init_pts:
            span_x = max(p.x for p in init_pts) - min(p.x for p in init_pts)
            span_y = max(p.y for p in init_pts) - min(p.y for p in init_pts)
            span_z = max(p.z for p in init_pts) - min(p.z for p in init_pts)
            cage_obj.scale = Vector((
                world_size.x / span_x if span_x > 1e-6 else world_size.x,
                world_size.y / span_y if span_y > 1e-6 else world_size.y,
                world_size.z / span_z if span_z > 1e-6 else world_size.z,
            ))
        else:
            cage_obj.scale = world_size
        cage_obj.show_in_front = True
        cage_obj.hide_render = True
        context.collection.objects.link(cage_obj)

        settings.cage_obj_name = cage_obj.name
        settings.target_obj_name = target_obj.name
        settings.use_vertex_group = vg_name
        settings.state = 'SETUP'

        _enter_lattice_edit(context, cage_obj)
        scope = f"（局部 {len(selected_indices)} 顶点）" if vg_name else "（整个物体）"
        self.report({'INFO'}, f"已创建 {u_res}×{v_res}×{w_res} 控制笼 {scope}，可自由调整形状贴合模型")
        return {'FINISHED'}


class OBJECT_OT_attach_existing_3d_lattice(Operator):
    """添加场景中已有的 Lattice 并关联目标 Mesh（进入设定初始位置状态，可继续调整或直接绑定）"""
    bl_idname = "object.attach_existing_3d_lattice"
    bl_label = "使用已有 Lattice"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global _UPDATING
        settings = context.scene.mesh_3d_lattice_settings

        # 若 3D 视图同时选中了 1 个 Mesh 和 1 个 Lattice，优先使用当前选中对象；
        # 否则使用面板吸管指定对象，缺失的一方再从选中对象中补全。
        sel_meshes = [o for o in context.selected_objects if o.type == 'MESH']
        sel_lats = [o for o in context.selected_objects if o.type == 'LATTICE']
        if len(sel_meshes) == 1 and len(sel_lats) == 1:
            target_obj = sel_meshes[0]
            cage_obj = sel_lats[0]
        else:
            target_obj = settings.pick_target or (sel_meshes[0] if sel_meshes else None)
            cage_obj = settings.pick_cage or (sel_lats[0] if sel_lats else None)

        if target_obj is None or target_obj.type != 'MESH':
            self.report({'WARNING'}, "请先在面板指定或选中目标 Mesh")
            return {'CANCELLED'}
        if cage_obj is None or cage_obj.type != 'LATTICE':
            self.report({'WARNING'}, "请先在面板指定或选中已有的 Lattice")
            return {'CANCELLED'}

        # 若切换了目标物体，清理之前目标上的临时修改器备份
        old_target = bpy.data.objects.get(settings.target_obj_name)
        if old_target and old_target != target_obj:
            _MESH_BACKUP_CACHE.pop(old_target.name, None)

        # 同步回选择器与内部状态
        settings.pick_target = target_obj
        settings.pick_cage = cage_obj
        settings.target_obj_name = target_obj.name
        settings.cage_obj_name = cage_obj.name
        settings.use_vertex_group = ""

        # 若目标物体上已存在同名临时修改器，先移除旧绑定（保留 Lattice）
        _cleanup_modifier_and_vg(target_obj, remove_vg=False)

        # 同步面板 U/V/W 为已有 Lattice 的当前细分（不触发重采样）
        _UPDATING = True
        try:
            settings.res_u = cage_obj.data.points_u
            settings.res_v = cage_obj.data.points_v
            settings.res_w = cage_obj.data.points_w
        finally:
            _UPDATING = False

        settings.state = 'SETUP'
        cage_obj.hide_viewport = False
        cage_obj.hide_set(False)
        _enter_lattice_edit(context, cage_obj)
        _tag_redraw_3d_views(context)
        self.report({'INFO'}, f"已关联 {target_obj.name} 与 {cage_obj.name}，可调整位置后点击【3. 编辑 Lattice (绑定并驱动)】")
        return {'FINISHED'}


# ==========================================
# 动作 2：回到“设定初始位置”状态（应用变形并解绑，保留控制笼）
# ==========================================
class OBJECT_OT_set_3d_lattice_rest(Operator):
    """应用当前 Lattice 变形到目标 Mesh 并解除绑定，同时保留控制笼供继续调整"""
    bl_idname = "object.set_3d_lattice_rest"
    bl_label = "2. 应用并解绑 (保留控制笼)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene.mesh_3d_lattice_settings.state == 'EDIT'

    def execute(self, context):
        settings = context.scene.mesh_3d_lattice_settings
        target_obj = bpy.data.objects.get(settings.target_obj_name)
        cage_obj = bpy.data.objects.get(settings.cage_obj_name)

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        applied = False
        if target_obj and target_obj.type == 'MESH':
            mod = target_obj.modifiers.get(_MOD_NAME)
            if mod:
                bpy.ops.object.select_all(action='DESELECT')
                target_obj.select_set(True)
                context.view_layer.objects.active = target_obj
                bpy.ops.object.modifier_apply(modifier=_MOD_NAME)
                applied = True
            target_obj.data.update_tag()
            target_obj.update_tag()

        settings.state = 'SETUP'
        _MESH_BACKUP_CACHE.pop(target_obj.name if target_obj else "", None)
        if cage_obj:
            cage_obj.hide_viewport = False
            cage_obj.hide_set(False)
            _enter_lattice_edit(context, cage_obj)
        _tag_redraw_3d_views(context)
        msg = "已应用变形并解绑，保留 Lattice 控制笼" if applied else "已解绑并保留 Lattice 控制笼"
        self.report({'INFO'}, msg)
        return {'FINISHED'}


# ==========================================
# 动作 3：开始“编辑 Lattice”（绑定原生 Lattice 修改器实时驱动 Mesh）
# ==========================================
class OBJECT_OT_bind_3d_lattice(Operator):
    """绑定原生 Lattice 修改器：此后拖动控制点将实时驱动目标 Mesh 变形"""
    bl_idname = "object.bind_3d_lattice"
    bl_label = "3. 编辑 Lattice (绑定并驱动)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.mesh_3d_lattice_settings
        return (
            settings.state == 'SETUP'
            and bpy.data.objects.get(settings.cage_obj_name) is not None
            and bpy.data.objects.get(settings.target_obj_name) is not None
        )

    def execute(self, context):
        settings = context.scene.mesh_3d_lattice_settings
        cage_obj = bpy.data.objects.get(settings.cage_obj_name)
        target_obj = bpy.data.objects.get(settings.target_obj_name)
        if not cage_obj or not target_obj:
            return {'CANCELLED'}

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        lat = cage_obj.data
        u_res, v_res, w_res = lat.points_u, lat.points_v, lat.points_w
        pts = read_lattice_points(lat)

        # 确保使用与逆映射一致的线性插值，并备份目标 Mesh 原始顶点以便取消时无损还原
        lat.interpolation_type_u = 'KEY_LINEAR'
        lat.interpolation_type_v = 'KEY_LINEAR'
        lat.interpolation_type_w = 'KEY_LINEAR'

        me = target_obj.data
        _MESH_BACKUP_CACHE[target_obj.name] = [v.co.copy() for v in me.vertices]

        # 若控制笼当前不是规整 Box，先对目标顶点做逆映射预处理，
        # 使原生 Lattice 修改器挂上瞬间目标 Mesh 纹丝不动，随后随控制点拖动/复原 Box 实时变形
        if pts and not _is_lattice_at_rest(lat):
            min_c, max_c = _get_lattice_rest_bounds(lat)
            target_mw = target_obj.matrix_world
            target_mw_inv = target_mw.inverted()
            cage_mw = cage_obj.matrix_world
            cage_mw_inv = cage_mw.inverted()

            vg = target_obj.vertex_groups.get(settings.use_vertex_group) if settings.use_vertex_group else None
            vg_idx = vg.index if vg else -1

            for v in me.vertices:
                weight = 1.0
                if vg_idx >= 0:
                    weight = 0.0
                    for g in v.groups:
                        if g.group == vg_idx:
                            weight = g.weight
                            break
                    if weight <= 0.0:
                        continue
                p_lat = cage_mw_inv @ (target_mw @ v.co)
                q_lat = _inverse_lattice_local(pts, u_res, v_res, w_res, p_lat, min_c, max_c)
                v_rest = target_mw_inv @ (cage_mw @ q_lat)
                if weight < 1.0:
                    v.co = v.co.lerp(v_rest, weight)
                else:
                    v.co = v_rest
            me.update()

        mod = target_obj.modifiers.get(_MOD_NAME)
        if not mod:
            mod = target_obj.modifiers.new(name=_MOD_NAME, type='LATTICE')
        mod.object = cage_obj
        if settings.use_vertex_group and settings.use_vertex_group in target_obj.vertex_groups:
            mod.vertex_group = settings.use_vertex_group

        settings.state = 'EDIT'
        _enter_lattice_edit(context, cage_obj)
        _tag_redraw_3d_views(context)
        self.report({'INFO'}, "已按当前控制笼静止位置绑定（Mesh 保持原样），拖动控制点或复原 Box 将实时变形")
        return {'FINISHED'}


# ==========================================
# 应用变形并移除 / 保留目标 Mesh
# ==========================================
class OBJECT_OT_apply_3d_lattice(Operator):
    """应用当前 Lattice 修改器的变形到目标 Mesh，并移除控制笼"""
    bl_idname = "object.apply_3d_lattice"
    bl_label = "应用变形并移除控制笼"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.mesh_3d_lattice_settings
        target_obj = bpy.data.objects.get(settings.target_obj_name)
        return (
            settings.state == 'EDIT'
            and target_obj is not None
            and target_obj.modifiers.get(_MOD_NAME) is not None
        )

    def execute(self, context):
        settings = context.scene.mesh_3d_lattice_settings
        target_obj = bpy.data.objects.get(settings.target_obj_name)
        cage_obj = bpy.data.objects.get(settings.cage_obj_name)

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bpy.ops.object.select_all(action='DESELECT')
        target_obj.select_set(True)
        context.view_layer.objects.active = target_obj
        bpy.ops.object.modifier_apply(modifier=_MOD_NAME)

        vg = target_obj.vertex_groups.get(_VG_NAME)
        if vg:
            target_obj.vertex_groups.remove(vg)

        if cage_obj:
            bpy.data.objects.remove(cage_obj, do_unlink=True)

        _MESH_BACKUP_CACHE.pop(target_obj.name, None)
        settings.state = 'NONE'
        settings.cage_obj_name = ""
        settings.target_obj_name = ""
        settings.use_vertex_group = ""
        self.report({'INFO'}, "已将 Lattice 变形应用到目标 Mesh 并清理控制笼")
        return {'FINISHED'}


# ==========================================
# 复原 Lattice 为规整 Box
# ==========================================
class OBJECT_OT_reset_3d_lattice_to_box(Operator):
    """将 Lattice 复原为规整长方体（在已绑定状态下目标 Mesh 会同步拉平/拉直）"""
    bl_idname = "object.reset_3d_lattice_to_box"
    bl_label = "复原为规整 Box"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.mesh_3d_lattice_settings
        if settings.state in {'SETUP', 'EDIT'} and bpy.data.objects.get(settings.cage_obj_name) is not None:
            return True
        if context.mode == 'EDIT_LATTICE':
            return context.active_object is not None and context.active_object.type == 'LATTICE'
        return any(obj.type == 'LATTICE' for obj in context.selected_objects)

    def execute(self, context):
        settings = context.scene.mesh_3d_lattice_settings
        bounds_mode = settings.bounds_mode
        reset_count = 0

        if context.mode == 'EDIT_LATTICE':
            obj = context.active_object
            if obj and obj.type == 'LATTICE':
                bpy.ops.object.mode_set(mode='OBJECT')
                if reset_lattice_to_box_coords(obj.data, bounds_mode=bounds_mode):
                    obj.data.update_tag()
                    obj.update_tag()
                    reset_count = 1
                bpy.ops.object.mode_set(mode='EDIT')
        else:
            targets = []
            cage_obj = bpy.data.objects.get(settings.cage_obj_name)
            if cage_obj and cage_obj.type == 'LATTICE':
                targets.append(cage_obj)
            else:
                targets = [obj for obj in context.selected_objects if obj.type == 'LATTICE']
            processed = set()
            for obj in targets:
                if obj.data not in processed:
                    if reset_lattice_to_box_coords(obj.data, bounds_mode=bounds_mode):
                        obj.data.update_tag()
                        obj.update_tag()
                        processed.add(obj.data)
                        reset_count += 1

        if reset_count > 0:
            target_obj = bpy.data.objects.get(settings.target_obj_name)
            if target_obj and target_obj.type == 'MESH':
                target_obj.data.update_tag()
                target_obj.update_tag()
            context.view_layer.update()
            _tag_redraw_3d_views(context)
            self.report({'INFO'}, f"已将 {reset_count} 个 Lattice 复原为规整 Box")
            return {'FINISHED'}
        return {'CANCELLED'}


class OBJECT_OT_remove_3d_lattice(Operator):
    """移除临时 3D Lattice 控制笼与修改器（还原目标 Mesh）"""
    bl_idname = "object.remove_3d_lattice"
    bl_label = "移除 Lattice"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = context.scene.mesh_3d_lattice_settings
        target_obj = bpy.data.objects.get(settings.target_obj_name)
        old_cage = bpy.data.objects.get(settings.cage_obj_name)

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        if target_obj:
            _cleanup_modifier_and_vg(target_obj, remove_vg=True)
            backup = _MESH_BACKUP_CACHE.pop(target_obj.name, None)
            if backup is not None and len(backup) == len(target_obj.data.vertices):
                for v, co in zip(target_obj.data.vertices, backup):
                    v.co = co
                target_obj.data.update()
        if old_cage:
            bpy.data.objects.remove(old_cage, do_unlink=True)
        if target_obj:
            bpy.ops.object.select_all(action='DESELECT')
            target_obj.select_set(True)
            context.view_layer.objects.active = target_obj

        settings.state = 'NONE'
        settings.cage_obj_name = ""
        settings.target_obj_name = ""
        settings.use_vertex_group = ""
        self.report({'INFO'}, "已移除 3D Lattice")
        return {'FINISHED'}


# ==========================================
# UI 面板 & 右键菜单
# ==========================================
class VIEW3D_PT_mesh_3d_lattice(Panel):
    bl_label = "Mesh 3D Lattice (v1.0.3)"
    bl_idname = "VIEW3D_PT_mesh_3d_lattice"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "3D Lattice"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.mesh_3d_lattice_settings

        # 动作 1：创建
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(settings, "res_u")
        row.prop(settings, "res_v")
        row.prop(settings, "res_w")
        layout.operator(OBJECT_OT_create_3d_lattice.bl_idname, icon='MOD_LATTICE')

        if settings.state != 'EDIT':
            exist_box = layout.box()
            exist_box.label(text="使用已有 Lattice", icon='LATTICE_DATA')
            exist_box.prop(settings, "pick_target")
            exist_box.prop(settings, "pick_cage")
            exist_box.operator(OBJECT_OT_attach_existing_3d_lattice.bl_idname, icon='LINKED')

        if settings.state != 'NONE':
            box = layout.box()
            status_icon = 'UNLOCKED' if settings.state == 'SETUP' else 'LOCKED'
            status_text = "设定初始位置 (未绑定)" if settings.state == 'SETUP' else "编辑中 (实时驱动 Mesh)"
            box.label(text=status_text, icon=status_icon)
            if settings.target_obj_name:
                box.label(text=f"目标: {settings.target_obj_name}", icon='MESH_DATA')
            if settings.cage_obj_name:
                box.label(text=f"控制笼: {settings.cage_obj_name}", icon='LATTICE_DATA')

            if settings.use_vertex_group:
                box.label(text=f"局部顶点组: {settings.use_vertex_group}", icon='GROUP_VERTEX')

            # 动作 2 & 3 切换
            if settings.state == 'SETUP':
                box.operator(OBJECT_OT_bind_3d_lattice.bl_idname, icon='LINKED')
            else:
                box.operator(OBJECT_OT_apply_3d_lattice.bl_idname, icon='CHECKMARK')
                box.operator(OBJECT_OT_set_3d_lattice_rest.bl_idname, icon='UNLINKED')

            layout.separator()
            layout.prop(settings, "bounds_mode", text="范围")
            layout.operator(OBJECT_OT_reset_3d_lattice_to_box.bl_idname, icon='MESH_CUBE')
            layout.operator(OBJECT_OT_remove_3d_lattice.bl_idname, icon='TRASH')


def draw_3d_context_menu(self, context):
    settings = context.scene.mesh_3d_lattice_settings
    layout = self.layout
    layout.separator()
    if settings.state == 'NONE':
        if context.active_object and context.active_object.type == 'MESH':
            layout.operator(OBJECT_OT_create_3d_lattice.bl_idname, icon='MOD_LATTICE')
    elif settings.state == 'SETUP':
        layout.operator(OBJECT_OT_bind_3d_lattice.bl_idname, icon='LINKED')
        layout.operator(OBJECT_OT_reset_3d_lattice_to_box.bl_idname, icon='MESH_CUBE')
    else:
        layout.operator(OBJECT_OT_apply_3d_lattice.bl_idname, icon='CHECKMARK')
        layout.operator(OBJECT_OT_reset_3d_lattice_to_box.bl_idname, icon='MESH_CUBE')
        layout.operator(OBJECT_OT_set_3d_lattice_rest.bl_idname, icon='UNLINKED')


classes = (
    Mesh3DLatticeSettings,
    OBJECT_OT_create_3d_lattice,
    OBJECT_OT_attach_existing_3d_lattice,
    OBJECT_OT_set_3d_lattice_rest,
    OBJECT_OT_bind_3d_lattice,
    OBJECT_OT_apply_3d_lattice,
    OBJECT_OT_reset_3d_lattice_to_box,
    OBJECT_OT_remove_3d_lattice,
    VIEW3D_PT_mesh_3d_lattice,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mesh_3d_lattice_settings = PointerProperty(type=Mesh3DLatticeSettings)
    bpy.types.VIEW3D_MT_object_context_menu.append(draw_3d_context_menu)
    if hasattr(bpy.types, "VIEW3D_MT_edit_lattice_context_menu"):
        bpy.types.VIEW3D_MT_edit_lattice_context_menu.append(draw_3d_context_menu)


def unregister():
    if hasattr(bpy.types, "VIEW3D_MT_edit_lattice_context_menu"):
        bpy.types.VIEW3D_MT_edit_lattice_context_menu.remove(draw_3d_context_menu)
    bpy.types.VIEW3D_MT_object_context_menu.remove(draw_3d_context_menu)
    del bpy.types.Scene.mesh_3d_lattice_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()

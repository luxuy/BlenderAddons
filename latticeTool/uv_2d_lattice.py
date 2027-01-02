bl_info = {
    "name": "Reset Lattice to Box & UV 2D Lattice",
    "author": "Gemini",
    "version": (3, 2, 1),
    "blender": (5, 0, 0),
    "location": "View3D / UV Editor (N-Panel: UV Lattice & Right-Click)",
    "description": "完整 2D UV Lattice 工作流：创建 → 设定初始位置 → 绑定并实时编辑驱动 UV（含一键复原为规整 Grid）",
    "category": "UV",
}

import bpy
import bmesh
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from bpy.types import Operator, Panel, PropertyGroup
from bpy.props import (
    IntProperty,
    EnumProperty,
    StringProperty,
    PointerProperty,
)

# 全局运行时缓存：避免写入 Scene 属性触发额外 undo/redo 或性能开销
# 结构: { target_obj_name: [ (loop_index, cell_i, cell_j, s, t), ... ] }
_BIND_CACHE = {}
_TARGET_UV_EDGES = []
_TARGET_UV_POINTS = []
_DRAW_HANDLE = None
_UPDATING = False


def _tag_redraw_uv_editors(context):
    screen = getattr(context, "screen", None)
    if screen is not None:
        for area in screen.areas:
            if area.type == 'IMAGE_EDITOR':
                area.tag_redraw()


def _clear_target_uv_overlay():
    _TARGET_UV_EDGES.clear()
    _TARGET_UV_POINTS.clear()


def _refresh_target_uv_overlay(target_obj, bindings=None):
    """提取目标 Mesh 的 UV 线框（和可选已绑定点）用于 UV 编辑器只读 GPU 参考绘制"""
    _TARGET_UV_EDGES.clear()
    _TARGET_UV_POINTS.clear()
    if not target_obj or target_obj.type != 'MESH' or not target_obj.data:
        return

    is_edit = target_obj.data.is_editmode
    bm = bmesh.from_edit_mesh(target_obj.data) if is_edit else bmesh.new()
    if not is_edit:
        bm.from_mesh(target_obj.data)

    try:
        uv_layer = bm.loops.layers.uv.active
        if not uv_layer:
            return

        seen_edges = set()
        loops_list = []
        for f in bm.faces:
            loops = list(f.loops)
            n = len(loops)
            if n < 2:
                continue
            for idx in range(n):
                l0 = loops[idx]
                l1 = loops[(idx + 1) % n]
                uv0 = l0[uv_layer].uv
                uv1 = l1[uv_layer].uv
                k0 = (round(uv0.x, 5), round(uv0.y, 5))
                k1 = (round(uv1.x, 5), round(uv1.y, 5))
                edge_key = (k0, k1) if k0 <= k1 else (k1, k0)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    _TARGET_UV_EDGES.append((uv0.x, uv0.y))
                    _TARGET_UV_EDGES.append((uv1.x, uv1.y))
            loops_list.extend(loops)

        if bindings:
            max_idx = len(loops_list)
            seen_pts = set()
            for b in bindings:
                l_idx = b[0]
                if 0 <= l_idx < max_idx:
                    uv = loops_list[l_idx][uv_layer].uv
                    pk = (round(uv.x, 5), round(uv.y, 5))
                    if pk not in seen_pts:
                        seen_pts.add(pk)
                        _TARGET_UV_POINTS.append((uv.x, uv.y))
    finally:
        if not is_edit:
            bm.free()


def _draw_target_uv_overlay():
    """在 UV 编辑器 POST_VIEW 空间绘制只读目标 Mesh UV 参考线框（可见但不可选）"""
    if not _TARGET_UV_EDGES:
        return
    context = bpy.context
    space = getattr(context, "space_data", None)
    if not space or space.type != 'IMAGE_EDITOR' or space.mode != 'UV':
        return
    settings = getattr(context.scene, "uv_lattice_settings", None)
    if not settings or settings.state == 'NONE':
        return

    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    gpu.state.line_width_set(1.0)
    try:
        # 柔和半透明青蓝色参考线框，与橙色/白色控制笼明显区分
        batch_lines = batch_for_shader(shader, 'LINES', {"pos": _TARGET_UV_EDGES})
        shader.bind()
        shader.uniform_float("color", (0.25, 0.85, 1.0, 0.55))
        batch_lines.draw(shader)

        if _TARGET_UV_POINTS:
            gpu.state.point_size_set(3.0)
            batch_pts = batch_for_shader(shader, 'POINTS', {"pos": _TARGET_UV_POINTS})
            shader.uniform_float("color", (0.35, 0.95, 1.0, 0.75))
            batch_pts.draw(shader)
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set('NONE')


# ==========================================
# 数据结构与状态机
# ==========================================
def _resample_cage_grid(old_grid, new_u, new_v):
    """通过分片双线性插值将任意形状的旧控制笼原位重采样到 new_u×new_v 网格"""
    old_v = len(old_grid)
    old_u = len(old_grid[0]) if old_v > 0 else 0
    if old_u < 2 or old_v < 2:
        return None

    new_grid = []
    for j in range(new_v):
        vf = j / (new_v - 1)
        fv = vf * (old_v - 1)
        cj = min(int(fv), old_v - 2)
        t = fv - cj
        row = []
        for i in range(new_u):
            uf = i / (new_u - 1)
            fu = uf * (old_u - 1)
            ci = min(int(fu), old_u - 2)
            s = fu - ci
            p00 = old_grid[cj][ci]
            p10 = old_grid[cj][ci + 1]
            p11 = old_grid[cj + 1][ci + 1]
            p01 = old_grid[cj + 1][ci]
            row.append(bilinear_eval(p00, p10, p11, p01, s, t))
        new_grid.append(row)
    return new_grid


def _on_res_changed(self, context):
    """在 SETUP（未绑定）状态下修改 U/V 细分时，沿原控制笼形状原位重采样并重建控制笼"""
    if _UPDATING:
        return
    if self.state != 'SETUP':
        return
    cage_obj = bpy.data.objects.get(self.cage_obj_name)
    target_obj = bpy.data.objects.get(self.target_obj_name)
    if not cage_obj or not target_obj:
        return
    if context is None or not getattr(context, "view_layer", None):
        return

    old_grid = read_cage_grid(cage_obj, self.cage_res_u, self.cage_res_v, allow_bmesh=True)
    resampled = _resample_cage_grid(old_grid, self.res_u, self.res_v) if old_grid else None
    if resampled is not None:
        _create_or_rebuild_cage(context, self, target_obj, 0.0, 1.0, 0.0, 1.0, custom_grid=resampled)
    else:
        min_u, max_u, min_v, max_v = 0.0, 1.0, 0.0, 1.0
        if old_grid:
            all_p = [p for row in old_grid for p in row]
            min_u = min(p.x for p in all_p)
            max_u = max(p.x for p in all_p)
            min_v = min(p.y for p in all_p)
            max_v = max(p.y for p in all_p)
        _create_or_rebuild_cage(context, self, target_obj, min_u, max_u, min_v, max_v)


class UVLatticeSettings(PropertyGroup):
    res_u: IntProperty(
        name="U 细分", default=3, min=2, max=32,
        description="水平方向控制点数量（未绑定时修改会实时重建控制笼）",
        update=_on_res_changed,
    )
    res_v: IntProperty(
        name="V 细分", default=5, min=2, max=32,
        description="垂直方向控制点数量（未绑定时修改会实时重建控制笼）",
        update=_on_res_changed,
    )
    state: EnumProperty(
        name="当前状态",
        items=[
            ('NONE', "未创建", ""),
            ('SETUP', "设定初始位置", "自由拖动控制笼贴合目标 UV（暂不带动 UV 网格）"),
            ('EDIT', "编辑并驱动 UV", "控制笼已绑定，拖动控制点或复原 Grid 将实时带动 UV 变形"),
        ],
        default='NONE',
    )
    bounds_mode: EnumProperty(
        name="复原范围",
        items=[
            ('FIT_BOUNDS', "保持当前包围盒", "复原为当前控制笼的外接矩形"),
            ('UNIT_SQUARE', "铺满 [0, 1]", "复原到标准 [0, 1] UV 象限"),
        ],
        default='FIT_BOUNDS',
    )
    cage_obj_name: StringProperty(name="控制笼物体", default="")
    target_obj_name: StringProperty(name="目标物体", default="")
    cage_res_u: IntProperty(name="控制笼 U 分辨率", default=3, min=2, max=32)
    cage_res_v: IntProperty(name="控制笼 V 分辨率", default=5, min=2, max=32)


# ==========================================
# 双线性插值核心数学
# ==========================================
def bilinear_eval(p00, p10, p11, p01, s, t):
    bottom = p00.lerp(p10, s)
    top = p01.lerp(p11, s)
    return bottom.lerp(top, t)


def inverse_bilinear(p, p00, p10, p11, p01, max_iter=12, tol=1e-6):
    s, t = 0.5, 0.5
    for _ in range(max_iter):
        cur = bilinear_eval(p00, p10, p11, p01, s, t)
        err = cur - p
        if err.length < tol:
            break
        ds = (p10 - p00).lerp(p11 - p01, t)
        dt = (p01 - p00).lerp(p11 - p10, s)
        det = ds.x * dt.y - ds.y * dt.x
        if abs(det) < 1e-10:
            break
        s -= (err.x * dt.y - err.y * dt.x) / det
        t -= (ds.x * err.y - ds.y * err.x) / det
    return s, t


def is_uv_selected(loop, uv_layer, use_sync=False):
    """兼容 Blender 5.0+ (BMLoop.uv_select_vert) 与 4.x (BMLoopUV.select)"""
    if use_sync:
        return loop.vert.select
    if hasattr(loop, "uv_select_vert"):
        return loop.uv_select_vert
    return loop[uv_layer].select


def set_uv_selected(loop, uv_layer, state):
    """兼容 Blender 5.0+ (BMLoop.uv_select_vert_set) 与 4.x (BMLoopUV.select)"""
    if hasattr(loop, "uv_select_vert_set"):
        loop.uv_select_vert_set(state)
    else:
        loop[uv_layer].select = state


def _read_cage_grid_from_mesh(me, u_res, v_res):
    """尝试从 Mesh RNA（uv_layers / attributes）读取控制笼 UV，优先使用固定属性 uv_lat_idx"""
    uv_layer = me.uv_layers.active
    if not uv_layer:
        return None
    loops = me.loops
    uv_data = uv_layer.data
    if len(loops) == 0 or len(uv_data) != len(loops):
        return None

    idx_attr = me.attributes.get("uv_lat_idx")
    use_attr = idx_attr is not None and len(idx_attr.data) == len(me.vertices)

    vert_to_uv = {}
    for l_idx, loop in enumerate(loops):
        v_i = loop.vertex_index
        grid_idx = idx_attr.data[v_i].value if use_attr else v_i
        vert_to_uv[grid_idx] = uv_data[l_idx].uv.copy()

    total = u_res * v_res
    if len(vert_to_uv) != total:
        return None
    for idx in range(total):
        if idx not in vert_to_uv:
            return None

    return [[vert_to_uv[j * u_res + i] for i in range(u_res)] for j in range(v_res)]


def read_cage_grid(cage_obj, u_res, v_res, allow_bmesh=True):
    """读取控制笼当前 UV 控制点二维数组 grid[j][i]。
    优先使用 update_from_editmode + Mesh RNA API；
    若 EditMode 下 Mesh RNA 未实时同步，在允许时回退到 bmesh（确保编辑模式实时驱动）。
    """
    if not cage_obj or cage_obj.type != 'MESH' or not cage_obj.data:
        return None
    me = cage_obj.data
    is_edit = me.is_editmode

    if is_edit:
        try:
            cage_obj.update_from_editmode()
        except Exception:
            pass

    grid = _read_cage_grid_from_mesh(me, u_res, v_res)
    if grid is not None:
        return grid

    if not allow_bmesh or not is_edit:
        return None

    bm = bmesh.from_edit_mesh(me)
    uv_layer = bm.loops.layers.uv.active
    if not uv_layer:
        return None

    idx_layer = bm.verts.layers.int.get("uv_lat_idx")
    vert_to_uv = {}
    need_index_update = False
    for f in bm.faces:
        for l in f.loops:
            idx = l.vert[idx_layer] if idx_layer is not None else l.vert.index
            if idx < 0:
                need_index_update = True
                break
            vert_to_uv[idx] = l[uv_layer].uv.copy()
        if need_index_update:
            break

    if need_index_update and idx_layer is None:
        bm.verts.index_update()
        vert_to_uv.clear()
        for f in bm.faces:
            for l in f.loops:
                vert_to_uv[l.vert.index] = l[uv_layer].uv.copy()

    total = u_res * v_res
    if len(vert_to_uv) != total:
        return None
    for idx in range(total):
        if idx not in vert_to_uv:
            return None

    return [[vert_to_uv[j * u_res + i] for i in range(u_res)] for j in range(v_res)]


def write_cage_grid(cage_obj, grid_pts, u_res, v_res):
    """将二维数组写回控制笼 UV"""
    if not cage_obj or cage_obj.type != 'MESH' or not cage_obj.data:
        return
    is_edit = cage_obj.data.is_editmode
    bm = bmesh.from_edit_mesh(cage_obj.data) if is_edit else bmesh.new()
    if not is_edit:
        bm.from_mesh(cage_obj.data)

    uv_layer = bm.loops.layers.uv.active
    if uv_layer:
        idx_layer = bm.verts.layers.int.get("uv_lat_idx")
        if idx_layer is None:
            bm.verts.index_update()
        for f in bm.faces:
            for l in f.loops:
                idx = l.vert[idx_layer] if idx_layer is not None else l.vert.index
                if 0 <= idx < u_res * v_res:
                    j, i = divmod(idx, u_res)
                    l[uv_layer].uv = grid_pts[j][i]
        if is_edit:
            bmesh.update_edit_mesh(cage_obj.data, loop_triangles=False, destructive=False)
        else:
            bm.to_mesh(cage_obj.data)

    if not is_edit:
        bm.free()


def apply_lattice_to_target(context, scene, force=True):
    """根据当前控制笼形态和绑定缓存，在安全 Operator 上下文中更新目标物体 UV"""
    global _UPDATING
    if _UPDATING:
        return False
    settings = getattr(scene, "uv_lattice_settings", None)
    if not settings or settings.state != 'EDIT':
        return False

    cage_obj = bpy.data.objects.get(settings.cage_obj_name)
    target_obj = bpy.data.objects.get(settings.target_obj_name)
    if not cage_obj or not target_obj or target_obj.name not in _BIND_CACHE:
        return False

    u_res, v_res = settings.cage_res_u, settings.cage_res_v
    _UPDATING = True
    try:
        grid_pts = read_cage_grid(cage_obj, u_res, v_res, allow_bmesh=True)
        if not grid_pts:
            return False

        bindings = _BIND_CACHE[target_obj.name]
        if not bindings:
            return False

        is_edit = target_obj.data.is_editmode
        bm = bmesh.from_edit_mesh(target_obj.data) if is_edit else bmesh.new()
        if not is_edit:
            bm.from_mesh(target_obj.data)

        uv_layer = bm.loops.layers.uv.active
        if uv_layer:
            loops_list = [l for f in bm.faces for l in f.loops]
            max_idx = len(loops_list)
            for l_idx, ci, cj, s, t in bindings:
                if 0 <= l_idx < max_idx:
                    p00 = grid_pts[cj][ci]
                    p10 = grid_pts[cj][ci + 1]
                    p11 = grid_pts[cj + 1][ci + 1]
                    p01 = grid_pts[cj + 1][ci]
                    loops_list[l_idx][uv_layer].uv = bilinear_eval(p00, p10, p11, p01, s, t)

            if is_edit:
                bmesh.update_edit_mesh(target_obj.data, loop_triangles=False, destructive=False)
            else:
                bm.to_mesh(target_obj.data)
            target_obj.data.update_tag()

        if not is_edit:
            bm.free()

        _refresh_target_uv_overlay(target_obj, bindings=bindings)
        _tag_redraw_uv_editors(context)
        return True
    finally:
        _UPDATING = False


def _create_or_rebuild_cage(context, settings, target_obj, min_u, max_u, min_v, max_v, custom_grid=None):
    """创建或按当前 res_u×res_v 重建控制笼；若传入 custom_grid 则按其原位顶点坐标构建"""
    global _UPDATING
    if _UPDATING:
        return None
    _UPDATING = True
    try:
        old_cage = bpy.data.objects.get(settings.cage_obj_name)
        if old_cage:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            bpy.data.objects.remove(old_cage, do_unlink=True)
        _BIND_CACHE.clear()

        u_res, v_res = settings.res_u, settings.res_v
        cage_name = "__UV_2D_LATTICE_CAGE__"
        cage_me = bpy.data.meshes.new(cage_name)
        cbm = bmesh.new()
        idx_layer = cbm.verts.layers.int.new("uv_lat_idx")

        grid = []
        for j in range(v_res):
            row = []
            vf = j / (v_res - 1)
            for i in range(u_res):
                if custom_grid is not None:
                    pt = custom_grid[j][i]
                    x, y = pt.x, pt.y
                else:
                    uf = i / (u_res - 1)
                    x = min_u + uf * (max_u - min_u)
                    y = min_v + vf * (max_v - min_v)
                v = cbm.verts.new((x, y, 0.0))
                v[idx_layer] = j * u_res + i
                row.append(v)
            grid.append(row)

        for j in range(v_res - 1):
            for i in range(u_res - 1):
                cbm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))

        c_uv = cbm.loops.layers.uv.new("UVMap")
        for f in cbm.faces:
            f.select = True
            for l in f.loops:
                l[c_uv].uv = (l.vert.co.x, l.vert.co.y)
                set_uv_selected(l, c_uv, True)

        cbm.to_mesh(cage_me)
        cbm.free()

        cage_obj = bpy.data.objects.new(cage_name, cage_me)
        cage_obj.display_type = 'WIRE'
        cage_obj.hide_render = True
        context.collection.objects.link(cage_obj)

        # 仅将控制笼放入编辑模式，目标物体留在 Object Mode（其 UV 由只读 GPU 参考层绘制，绝不会误选）
        _refresh_target_uv_overlay(target_obj, bindings=None)
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        cage_obj.select_set(True)
        context.view_layer.objects.active = cage_obj
        bpy.ops.object.mode_set(mode='EDIT')

        c_bm_edit = bmesh.from_edit_mesh(cage_obj.data)
        c_uv_edit = c_bm_edit.loops.layers.uv.active
        if c_uv_edit:
            for f in c_bm_edit.faces:
                f.select = True
                for e in f.edges:
                    e.select = True
                for v in f.verts:
                    v.select = True
                for l in f.loops:
                    set_uv_selected(l, c_uv_edit, True)
            c_bm_edit.select_flush(True)
            bmesh.update_edit_mesh(cage_obj.data)

        # 防止单点拖动时撕裂控制笼共享顶点的 UV 面角
        if hasattr(context.tool_settings, "uv_sticky_select_mode"):
            if context.tool_settings.uv_sticky_select_mode == 'DISABLED':
                context.tool_settings.uv_sticky_select_mode = 'SHARED_VERTEX'
        space = getattr(context, "space_data", None)
        if space and space.type == 'IMAGE_EDITOR' and hasattr(space, "uv_editor"):
            if getattr(space.uv_editor, "sticky_select_mode", None) == 'DISABLED':
                space.uv_editor.sticky_select_mode = 'SHARED_VERTEX'

        settings.cage_obj_name = cage_obj.name
        settings.target_obj_name = target_obj.name
        settings.cage_res_u = u_res
        settings.cage_res_v = v_res
        settings.state = 'SETUP'
        _tag_redraw_uv_editors(context)
        return cage_obj
    finally:
        _UPDATING = False


# ==========================================
# 动作 1：创建 2D Lattice（进入 SETUP 状态）
# ==========================================
class UV_OT_create_2d_lattice(Operator):
    """创建自定义 U×V 细分的 2D 控制笼，并进入【设定初始位置】状态"""
    bl_idname = "uv.create_2d_lattice"
    bl_label = "1. 创建 Lattice"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        settings = context.scene.uv_lattice_settings
        target_obj = context.active_object

        if target_obj.name == settings.cage_obj_name:
            self.report({'WARNING'}, "请先选中目标模型，再创建 Lattice")
            return {'CANCELLED'}

        # 计算目标 UV 包围盒
        is_edit = (target_obj.mode == 'EDIT')
        bm = bmesh.from_edit_mesh(target_obj.data) if is_edit else bmesh.new()
        if not is_edit:
            bm.from_mesh(target_obj.data)
        uv_layer = bm.loops.layers.uv.active
        if not uv_layer:
            if not is_edit:
                bm.free()
            self.report({'WARNING'}, "目标物体没有活动 UV 层")
            return {'CANCELLED'}

        use_sync = context.tool_settings.use_uv_select_sync if is_edit else False
        uvs = [l[uv_layer].uv for f in bm.faces for l in f.loops if (is_uv_selected(l, uv_layer, use_sync) if is_edit else True)]
        if not uvs:
            uvs = [l[uv_layer].uv for f in bm.faces for l in f.loops]
        if not is_edit:
            bm.free()

        if not uvs:
            self.report({'WARNING'}, "目标物体没有 UV 点")
            return {'CANCELLED'}

        min_u = min(u.x for u in uvs)
        max_u = max(u.x for u in uvs)
        min_v = min(u.y for u in uvs)
        max_v = max(u.y for u in uvs)
        if abs(max_u - min_u) < 1e-5:
            min_u, max_u = 0.0, 1.0
        if abs(max_v - min_v) < 1e-5:
            min_v, max_v = 0.0, 1.0

        cage_obj = _create_or_rebuild_cage(context, settings, target_obj, min_u, max_u, min_v, max_v)
        if not cage_obj:
            return {'CANCELLED'}
        u_res, v_res = settings.cage_res_u, settings.cage_res_v

        self.report({'INFO'}, f"已创建 {u_res}×{v_res} 控制笼并进入编辑模式，可直接在 UV 编辑器中拖动贴合或修改 U/V 细分")
        return {'FINISHED'}


# ==========================================
# 动作 2：回到“设定初始位置”状态（解绑，自由挪动笼子）
# ==========================================
class UV_OT_set_lattice_rest(Operator):
    """解除绑定，回到【设定初始位置】状态，可自由拖动控制笼贴合 UV 而不带动变形"""
    bl_idname = "uv.set_lattice_rest"
    bl_label = "2. 设定初始位置 (解绑)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene.uv_lattice_settings.state == 'EDIT'

    def execute(self, context):
        settings = context.scene.uv_lattice_settings
        _BIND_CACHE.clear()
        settings.state = 'SETUP'
        target_obj = bpy.data.objects.get(settings.target_obj_name)
        _refresh_target_uv_overlay(target_obj, bindings=None)
        _tag_redraw_uv_editors(context)
        self.report({'INFO'}, "已回到【设定初始位置】状态：现在拖动控制笼不会带动 UV")
        return {'FINISHED'}


# ==========================================
# 动作 3：开始“编辑 Lattice”（绑定当前状态并实时驱动 UV）
# ==========================================
class UV_OT_bind_and_edit_lattice(Operator):
    """将当前 UV 绑定到控制笼并进入【编辑】状态：此后拖动控制笼或复原 Grid 都会实时驱动 UV"""
    bl_idname = "uv.bind_and_edit_lattice"
    bl_label = "3. 编辑 Lattice (绑定并驱动)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.uv_lattice_settings
        return settings.state == 'SETUP' and bpy.data.objects.get(settings.cage_obj_name) is not None

    def execute(self, context):
        settings = context.scene.uv_lattice_settings
        cage_obj = bpy.data.objects.get(settings.cage_obj_name)
        target_obj = bpy.data.objects.get(settings.target_obj_name)
        if not cage_obj or not target_obj:
            return {'CANCELLED'}

        u_res, v_res = settings.cage_res_u, settings.cage_res_v
        grid_pts = read_cage_grid(cage_obj, u_res, v_res, allow_bmesh=True)
        if not grid_pts:
            actual_verts = len(cage_obj.data.vertices)
            self.report({'WARNING'}, f"控制笼顶点数异常（期望 {u_res}×{v_res}={u_res * v_res}，当前 Mesh 为 {actual_verts}），请勿增删控制笼顶点")
            return {'CANCELLED'}

        is_edit = (target_obj.mode == 'EDIT')
        bm = bmesh.from_edit_mesh(target_obj.data) if is_edit else bmesh.new()
        if not is_edit:
            bm.from_mesh(target_obj.data)

        uv_layer = bm.loops.layers.uv.active
        if not uv_layer:
            if not is_edit:
                bm.free()
            return {'CANCELLED'}

        use_sync = context.tool_settings.use_uv_select_sync if is_edit else False
        loops_list = [l for f in bm.faces for l in f.loops]
        target_loops = [
            (l_idx, l) for l_idx, l in enumerate(loops_list)
            if (is_uv_selected(l, uv_layer, use_sync) if is_edit else True)
        ]
        # 若编辑模式下未选中任何目标 UV，回退为绑定全部 UV，避免绑定 0 个点
        if not target_loops:
            target_loops = list(enumerate(loops_list))

        bindings = []
        for l_idx, l in target_loops:
            p = l[uv_layer].uv

            best_dist = float('inf')
            best_bind = None
            for j in range(v_res - 1):
                for i in range(u_res - 1):
                    p00 = grid_pts[j][i]
                    p10 = grid_pts[j][i + 1]
                    p11 = grid_pts[j + 1][i + 1]
                    p01 = grid_pts[j + 1][i]
                    s, t = inverse_bilinear(p, p00, p10, p11, p01)
                    if -0.02 <= s <= 1.02 and -0.02 <= t <= 1.02:
                        best_bind = (l_idx, i, j, s, t)
                        best_dist = 0.0
                        break
                    else:
                        cs = max(0.0, min(1.0, s))
                        ct = max(0.0, min(1.0, t))
                        d = (bilinear_eval(p00, p10, p11, p01, cs, ct) - p).length
                        if d < best_dist:
                            best_dist = d
                            best_bind = (l_idx, i, j, s, t)
                if best_dist == 0.0:
                    break

            if best_bind is not None:
                bindings.append(best_bind)

        if not is_edit:
            bm.free()

        _BIND_CACHE[target_obj.name] = bindings
        settings.state = 'EDIT'
        _refresh_target_uv_overlay(target_obj, bindings=bindings)
        _tag_redraw_uv_editors(context)
        self.report({'INFO'}, f"已绑定 {len(bindings)} 个 UV 点。拖动控制笼后点击【应用变形到 UV】或【复原为平整 Grid】")
        return {'FINISHED'}


# ==========================================
# 安全应用：在 Operator 上下文中将控制笼变形应用到目标 UV（避免 Blender 5.4 后台崩溃）
# ==========================================
class UV_OT_apply_2d_lattice(Operator):
    """将当前控制笼的形状应用到已绑定的目标 UV（安全模式，避免后台定时器崩溃）"""
    bl_idname = "uv.apply_2d_lattice"
    bl_label = "应用变形到 UV"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.uv_lattice_settings
        return settings.state == 'EDIT' and bpy.data.objects.get(settings.cage_obj_name) is not None

    def execute(self, context):
        ok = apply_lattice_to_target(context, context.scene, force=True)
        if not ok:
            self.report({'WARNING'}, "应用失败，请确认控制笼顶点数未被修改")
            return {'CANCELLED'}
        self.report({'INFO'}, "已将当前 Lattice 变形应用到目标 UV")
        return {'FINISHED'}


# ==========================================
# 编辑特例：将 2D Lattice 复原为平整 Grid（在 EDIT 状态下会顺便把 UV 拉平）
# ==========================================
class UV_OT_reset_2d_lattice_to_grid(Operator):
    """将 2D Lattice 控制笼复原为平整矩形 Grid（如果在【编辑】状态下，UV 会跟着同步拉平）"""
    bl_idname = "uv.reset_2d_lattice_to_grid"
    bl_label = "复原为平整 Grid"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.uv_lattice_settings
        return settings.state in {'SETUP', 'EDIT'} and bpy.data.objects.get(settings.cage_obj_name) is not None

    def execute(self, context):
        settings = context.scene.uv_lattice_settings
        cage_obj = bpy.data.objects.get(settings.cage_obj_name)
        u_res, v_res = settings.cage_res_u, settings.cage_res_v

        grid_pts = read_cage_grid(cage_obj, u_res, v_res, allow_bmesh=True)
        if not grid_pts:
            return {'CANCELLED'}

        if settings.bounds_mode == 'UNIT_SQUARE':
            out_min, out_max = Vector((0.0, 0.0)), Vector((1.0, 1.0))
        else:
            all_p = [p for row in grid_pts for p in row]
            out_min = Vector((min(p.x for p in all_p), min(p.y for p in all_p)))
            out_max = Vector((max(p.x for p in all_p), max(p.y for p in all_p)))

        flat_grid = []
        for j in range(v_res):
            row = []
            nv = j / (v_res - 1)
            for i in range(u_res):
                nu = i / (u_res - 1)
                row.append(Vector((
                    out_min.x + nu * (out_max.x - out_min.x),
                    out_min.y + nv * (out_max.y - out_min.y),
                )))
            flat_grid.append(row)

        write_cage_grid(cage_obj, flat_grid, u_res, v_res)

        if settings.state == 'EDIT':
            apply_lattice_to_target(context, context.scene, force=True)
            self.report({'INFO'}, "已将控制笼复原为平整 Grid，并同步驱动目标 UV 拉平")
        else:
            self.report({'INFO'}, "已将控制笼自身复原为平整 Grid（当前为设定初始位置状态，未改动 UV）")

        return {'FINISHED'}


class UV_OT_remove_2d_lattice(Operator):
    """删除临时 UV 2D Lattice 控制笼并清理绑定"""
    bl_idname = "uv.remove_2d_lattice"
    bl_label = "移除 Lattice"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = context.scene.uv_lattice_settings
        target_obj = bpy.data.objects.get(settings.target_obj_name)
        old_cage = bpy.data.objects.get(settings.cage_obj_name)
        if old_cage:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            bpy.data.objects.remove(old_cage, do_unlink=True)
        if target_obj:
            bpy.ops.object.select_all(action='DESELECT')
            target_obj.select_set(True)
            context.view_layer.objects.active = target_obj
        _BIND_CACHE.clear()
        _clear_target_uv_overlay()
        settings.state = 'NONE'
        settings.cage_obj_name = ""
        settings.target_obj_name = ""
        _tag_redraw_uv_editors(context)
        self.report({'INFO'}, "已移除 UV 2D Lattice")
        return {'FINISHED'}


# ==========================================
# 3D 视图：Lattice 复原为 Box（保留原有功能）
# ==========================================
def reset_single_lattice(lat_data):
    u_res, v_res, w_res = lat_data.points_u, lat_data.points_v, lat_data.points_w
    total_points = u_res * v_res * w_res
    if total_points == 0 or len(lat_data.points) != total_points:
        return False

    u_coords = [0.0] if u_res <= 1 else [-0.5 + (i / (u_res - 1)) for i in range(u_res)]
    v_coords = [0.0] if v_res <= 1 else [-0.5 + (i / (v_res - 1)) for i in range(v_res)]
    w_coords = [0.0] if w_res <= 1 else [-0.5 + (i / (w_res - 1)) for i in range(w_res)]

    flat_coords = []
    extend = flat_coords.extend
    for z in w_coords:
        for y in v_coords:
            for x in u_coords:
                extend((x, y, z))

    lat_data.points.foreach_set("co_deform", flat_coords)
    lat_data.update_tag()
    return True


class OBJECT_OT_reset_lattice_to_box(Operator):
    bl_idname = "object.reset_lattice_to_box"
    bl_label = "复原 Lattice 为 Box"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode == 'EDIT_LATTICE':
            return context.active_object is not None and context.active_object.type == 'LATTICE'
        return any(obj.type == 'LATTICE' for obj in context.selected_objects)

    def execute(self, context):
        reset_count = 0
        if context.mode == 'EDIT_LATTICE':
            obj = context.active_object
            if obj and obj.type == 'LATTICE':
                bpy.ops.object.mode_set(mode='OBJECT')
                if reset_single_lattice(obj.data):
                    reset_count = 1
                bpy.ops.object.mode_set(mode='EDIT')
        else:
            processed = set()
            for obj in context.selected_objects:
                if obj.type == 'LATTICE' and obj.data not in processed:
                    if reset_single_lattice(obj.data):
                        processed.add(obj.data)
                        reset_count += 1
        if reset_count > 0:
            context.view_layer.update()
            self.report({'INFO'}, f"已将 {reset_count} 个 Lattice 复原为规整 Box")
            return {'FINISHED'}
        return {'CANCELLED'}


# ==========================================
# UI 面板 & 右键菜单
# ==========================================
class IMAGE_PT_uv_2d_lattice(Panel):
    bl_label = "UV 2D Lattice (v1.0.3)"
    bl_idname = "IMAGE_PT_uv_2d_lattice"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "UV Lattice"

    @classmethod
    def poll(cls, context):
        return context.space_data and context.space_data.mode == 'UV'

    def draw(self, context):
        layout = self.layout
        settings = context.scene.uv_lattice_settings

        # 动作 1：创建
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(settings, "res_u")
        row.prop(settings, "res_v")
        layout.operator(UV_OT_create_2d_lattice.bl_idname, icon='MOD_LATTICE')

        if settings.state != 'NONE':
            box = layout.box()
            status_icon = 'UNLOCKED' if settings.state == 'SETUP' else 'LOCKED'
            status_text = "设定初始位置 (未绑定)" if settings.state == 'SETUP' else "已绑定 (安全模式)"
            box.label(text=status_text, icon=status_icon)

            # 动作 2 & 3 切换
            if settings.state == 'SETUP':
                box.operator(UV_OT_bind_and_edit_lattice.bl_idname, icon='LINKED')
            else:
                box.operator(UV_OT_apply_2d_lattice.bl_idname, icon='CHECKMARK')
                box.operator(UV_OT_set_lattice_rest.bl_idname, icon='UNLINKED')

            # 编辑特例：复原为平整 Grid
            layout.separator()
            layout.prop(settings, "bounds_mode", text="范围")
            layout.operator(UV_OT_reset_2d_lattice_to_grid.bl_idname, icon='MESH_GRID')
            layout.operator(UV_OT_remove_2d_lattice.bl_idname, icon='TRASH')


def draw_3d_context_menu(self, context):
    if context.mode == 'EDIT_LATTICE':
        show = context.active_object is not None and context.active_object.type == 'LATTICE'
    else:
        show = any(obj.type == 'LATTICE' for obj in context.selected_objects)
    if show:
        layout = self.layout
        layout.separator()
        layout.operator(OBJECT_OT_reset_lattice_to_box.bl_idname, icon='MESH_CUBE')


def draw_uv_context_menu(self, context):
    settings = context.scene.uv_lattice_settings
    layout = self.layout
    layout.separator()
    if settings.state == 'NONE':
        layout.operator(UV_OT_create_2d_lattice.bl_idname, icon='MOD_LATTICE')
    elif settings.state == 'SETUP':
        layout.operator(UV_OT_bind_and_edit_lattice.bl_idname, icon='LINKED')
        layout.operator(UV_OT_reset_2d_lattice_to_grid.bl_idname, icon='MESH_GRID')
    else:
        layout.operator(UV_OT_apply_2d_lattice.bl_idname, icon='CHECKMARK')
        layout.operator(UV_OT_reset_2d_lattice_to_grid.bl_idname, icon='MESH_GRID')
        layout.operator(UV_OT_set_lattice_rest.bl_idname, icon='UNLINKED')


classes = (
    UVLatticeSettings,
    UV_OT_create_2d_lattice,
    UV_OT_set_lattice_rest,
    UV_OT_bind_and_edit_lattice,
    UV_OT_apply_2d_lattice,
    UV_OT_reset_2d_lattice_to_grid,
    UV_OT_remove_2d_lattice,
    IMAGE_PT_uv_2d_lattice,
)


def register():
    global _DRAW_HANDLE
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.uv_lattice_settings = PointerProperty(type=UVLatticeSettings)
    if _DRAW_HANDLE is None:
        _DRAW_HANDLE = bpy.types.SpaceImageEditor.draw_handler_add(
            _draw_target_uv_overlay, (), 'WINDOW', 'POST_VIEW'
        )
    if hasattr(bpy.types, "IMAGE_MT_uvs_context_menu"):
        bpy.types.IMAGE_MT_uvs_context_menu.append(draw_uv_context_menu)


def unregister():
    global _DRAW_HANDLE
    if _DRAW_HANDLE is not None:
        bpy.types.SpaceImageEditor.draw_handler_remove(_DRAW_HANDLE, 'WINDOW')
        _DRAW_HANDLE = None
    _clear_target_uv_overlay()
    if hasattr(bpy.types, "IMAGE_MT_uvs_context_menu"):
        bpy.types.IMAGE_MT_uvs_context_menu.remove(draw_uv_context_menu)
    del bpy.types.Scene.uv_lattice_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()

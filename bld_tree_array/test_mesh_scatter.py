import math
import os
import sys
import numpy as np
import bpy
from mathutils import Vector

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tree_array
from tree_array import brush_paint, card_library, mesh_scatter


def get_instances(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    results = []
    for inst in depsgraph.object_instances:
        if inst.is_instance and inst.parent == eval_obj:
            mat = inst.matrix_world.copy()
            pos = mat.translation.copy()
            scale = mat.to_scale().copy()
            rot = mat.to_euler().copy()
            vert_count = len(inst.object.data.vertices) if inst.object.type == 'MESH' else -1
            results.append((pos, scale, rot, mat, vert_count))
    return results


def make_gradient_mask(name, size=64, mode="LEFT_RIGHT"):
    img = bpy.data.images.new(name, width=size, height=size, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    arr = np.zeros((size, size, 4), dtype=np.float32)
    xs = np.linspace(0.0, 1.0, size, dtype=np.float32)
    if mode == "LEFT_RIGHT":
        # Left half = 0.0, right half = smooth ramp 0..1
        grad = np.tile(xs, (size, 1))
    elif mode == "SPLIT_RIGHT":
        grad = np.where(np.tile(xs, (size, 1)) >= 0.5, 1.0, 0.0).astype(np.float32)
    else:
        grad = np.ones((size, size), dtype=np.float32)
    arr[:, :, 0] = grad
    arr[:, :, 1] = grad
    arr[:, :, 2] = grad
    arr[:, :, 3] = 1.0
    img.pixels.foreach_set(arr.ravel())
    img.update()
    return img


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tree_array.register()
    print("[OK] Add-on v2.0 registered")

    # 1. Test shared PNG card library scanning
    entries = card_library.scan_card_library(bpy.context, force=True)
    assert len(entries) >= 1, f"Expected sample card in library, got {entries}"
    print(f"[TEST 1] Shared card library scan OK: {[e['rel_path'] for e in entries]}")

    # 2. Test brush stroke math (color, feather, opacity)
    w, h = 64, 64
    buf = np.zeros((h, w, 4), dtype=np.float32)
    buf[:, :, 3] = 1.0
    brush_paint.apply_brush_stroke_to_pixels(
        buf, w, h, u=0.5, v=0.5, radius_uv_x=0.25, radius_uv_y=0.25,
        brush_value=0.8, feather=0.0, opacity=0.5,
    )
    center_val = float(buf[32, 32, 0])
    outside_val = float(buf[0, 0, 0])
    assert abs(center_val - 0.4) < 0.02, f"Expected opacity blend 0.4, got {center_val}"
    assert outside_val == 0.0, f"Expected outside 0.0, got {outside_val}"

    # Feather test: edge value should be strictly between 0 and center
    buf_soft = np.zeros((h, w, 4), dtype=np.float32)
    buf_soft[:, :, 3] = 1.0
    brush_paint.apply_brush_stroke_to_pixels(
        buf_soft, w, h, u=0.5, v=0.5, radius_uv_x=0.25, radius_uv_y=0.25,
        brush_value=1.0, feather=1.0, opacity=1.0,
    )
    c_soft = float(buf_soft[32, 32, 0])
    mid_soft = float(buf_soft[32, 32 + 8, 0])
    edge_soft = float(buf_soft[32, 32 + 15, 0])
    assert c_soft > mid_soft > edge_soft >= 0.0, f"Expected soft falloff, got {c_soft}, {mid_soft}, {edge_soft}"
    pts = brush_paint.interpolate_stroke_uvs((0.1, 0.1), (0.9, 0.1), 0.1)
    assert len(pts) >= 5, f"Expected smooth stroke interpolation, got {len(pts)}"
    print(f"[TEST 2] Brush math OK: hard_center={center_val:.3f}, soft=({c_soft:.2f}->{mid_soft:.2f}->{edge_soft:.2f}), interp={len(pts)}")

    # 3. Create camera + flat 10x10 mesh WITHOUT UV map to test auto UV creation
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -15.0, 4.0)
    bpy.context.scene.camera = cam_obj

    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.active_object
    plane.name = "GroundMesh"
    # Remove default UV map to verify auto-generation
    while len(plane.data.uv_layers) > 0:
        plane.data.uv_layers.remove(plane.data.uv_layers[0])
    assert len(plane.data.uv_layers) == 0

    bpy.ops.tree_array.add_mesh_modifier()
    mod = mesh_scatter.get_mesh_scatter_modifier(plane)
    assert mod is not None
    assert len(plane.data.uv_layers) == 1, "Auto UV map should be created"
    print(f"[TEST 3] Mesh modifier added & auto UV created: {plane.data.uv_layers[0].name}")

    # Test barycentric UV sampling
    uv_hit = brush_paint.sample_uv_from_hit(plane, 0, Vector((0.0, 0.0, 0.0)))
    assert uv_hit is not None and 0.45 <= uv_hit[0] <= 0.55 and 0.45 <= uv_hit[1] <= 0.55, f"Bad center UV: {uv_hit}"
    print(f"[TEST 3] Center UV sample OK: {uv_hit}")

    # 4. Test mask preview material save & restore
    orig_mat = bpy.data.materials.new("OrigGroundMat")
    plane.data.materials.append(orig_mat)
    item0 = plane.tree_array_mesh.items[0]
    brush_paint.set_mask_preview_material(plane, item0.mask_image, True)
    assert plane.data.materials[0].name.startswith(brush_paint.MASK_PREVIEW_PREFIX)
    brush_paint.set_mask_preview_material(plane, None, False)
    assert plane.data.materials[0] == orig_mat, "Original material must be restored"
    print("[TEST 4] Mask preview save/restore OK")

    # 5. Test grayscale range (split mask: left=0 -> no trees, right=1 -> trees)
    split_mask = make_gradient_mask("SplitRight", mode="SPLIT_RIGHT")
    item0.mask_image = split_mask
    item0.density = 1.5
    item0.density_threshold = 0.05
    bpy.context.view_layer.update()
    insts_split = get_instances(plane)
    assert len(insts_split) > 10, f"Expected instances on right half, got {len(insts_split)}"
    assert all(p.x > -0.2 for p, _, _, _, _ in insts_split), "Left half (gray=0) should have zero instances"
    print(f"[TEST 5] Grayscale range mask OK: {len(insts_split)} instances, all x>0 (min_x={min(p.x for p,_,_,_,_ in insts_split):.2f})")

    # 6. Test Scale Curve & Rotation Curve driven by left->right gradient grayscale mask
    grad_mask = make_gradient_mask("GradLR", mode="LEFT_RIGHT")
    item0.mask_image = grad_mask
    item0.density = 2.0
    item0.scale_min = 0.5
    item0.scale_max = 4.0
    item0.rot_axis = 'Z'
    item0.rot_min = 0.0
    item0.rot_max = 180.0
    item0.random_rot_jitter = 0.0
    bpy.ops.tree_array.mesh_curve_preset(target='SCALE', preset='ASCEND')
    bpy.ops.tree_array.mesh_curve_preset(target='ROT', preset='ASCEND')
    bpy.context.view_layer.update()
    insts_grad = get_instances(plane)
    left_scales = [sc.z for p, sc, _, _, _ in insts_grad if p.x < -1.0]
    right_scales = [sc.z for p, sc, _, _, _ in insts_grad if p.x > 1.0]
    assert len(left_scales) > 0 and len(right_scales) > 0
    assert (sum(right_scales) / len(right_scales)) > (sum(left_scales) / len(left_scales)) * 1.5, \
        f"Expected right scales > left scales: L={sum(left_scales)/len(left_scales):.2f}, R={sum(right_scales)/len(right_scales):.2f}"
    rot_zs = [r.z for _, _, r, _, _ in insts_grad]
    assert (max(rot_zs) - min(rot_zs)) > 1.0, f"Expected rotation curve span > 1.0 rad, got {max(rot_zs)-min(rot_zs):.3f}"
    print(f"[TEST 6] Scale & Rot curves OK: avg_scale L={sum(left_scales)/len(left_scales):.2f} R={sum(right_scales)/len(right_scales):.2f}, rot_z_span={max(rot_zs)-min(rot_zs):.2f} rad")

    # 7. Test multiple objects + curve persistence across adding another object + shared card library on Mesh
    scale_node_0 = mesh_scatter.get_item_curve_node(plane, item0, 'SCALE')
    scale_node_0.mapping.curves[0].points[0].location = (0.0, 0.42)
    scale_node_0.mapping.update()

    # Add a Card from the shared PNG library to Mesh
    bpy.ops.tree_array.add_card_from_library(filepath=entries[0]["abs_path"])
    assert len(plane.tree_array_mesh.items) == 2
    item1 = plane.tree_array_mesh.items[1]
    assert item1.source_type == 'CARD' and item1.image is not None
    # Verify item0's curve point was preserved!
    scale_node_0_after = mesh_scatter.get_item_curve_node(plane, item0, 'SCALE')
    assert abs(scale_node_0_after.mapping.curves[0].points[0].location[1] - 0.42) < 1e-3, \
        "Curve points must persist when adding other items"
    bpy.context.view_layer.update()
    insts_multi = get_instances(plane)
    vcounts = {}
    for _, _, _, _, vc in insts_multi:
        vcounts[vc] = vcounts.get(vc, 0) + 1
    assert 198 in vcounts and 4 in vcounts, f"Expected both ellipsoid+trunk (198) and card (4) instances, got {vcounts}"
    # Verify ALL Card instances stand UPRIGHT (local +Z points UP, never flipped under the surface!)
    card_ups = [(mat.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized().z for _, _, _, mat, vc in insts_multi if vc == 4]
    assert len(card_ups) > 0 and all(uz > 0.99 for uz in card_ups), f"Cards must stand upright! Got up.z={card_ups}"
    print(f"[TEST 7] Multi-object + card library + curve persistence + upright cards OK: {vcounts}, min_card_up_z={min(card_ups):.4f}")

    # 8. Test switching an existing 3D item (0..360) to CARD resets rotation to upright 0..0
    assert item0.rot_min == 0.0 and item0.rot_max == 180.0
    item0.rot_max = 360.0
    item0.source_type = 'CARD'
    assert item0.rot_min == 0.0 and item0.rot_max == 0.0, f"Expected CARD switch reset to 0..0, got {item0.rot_min}..{item0.rot_max}"
    print("[TEST 8] Switching 3D item (0..360) to CARD auto-resets tilt to 0..0 OK")

    # 9. Test XY_GRID array mode with split grayscale mask
    item0.source_type = 'ELLIPSOID'
    item0.mask_image = split_mask
    item0.distribute_method = 'XY_GRID'
    item0.array_spacing_x = 2.0
    item0.array_spacing_y = 2.0
    item0.array_use_density_prob = False
    item1.enabled = False
    bpy.context.view_layer.update()
    insts_xy = get_instances(plane)
    assert len(insts_xy) >= 12, f"Expected regular XY grid on right half, got {len(insts_xy)}"
    assert all(p.x > -0.2 for p, _, _, _, _ in insts_xy), "XY_GRID left half (gray=0) should be empty"
    print(f"[TEST 9] XY_GRID array mode OK: {len(insts_xy)} instances, all x>0")

    # 10. Test UV_GRID array mode with split grayscale mask
    item0.distribute_method = 'UV_GRID'
    item0.uv_count_u = 6
    item0.uv_count_v = 6
    item0.array_use_density_prob = False
    bpy.context.view_layer.update()
    insts_uv = get_instances(plane)
    assert len(insts_uv) == 8, f"Expected exact right half inside [0.02,0.98] UV margin (2x4=8), got {len(insts_uv)}"
    assert all(p.x > -0.2 for p, _, _, _, _ in insts_uv), "UV_GRID left half (gray=0) should be empty"
    print(f"[TEST 10] UV_GRID array mode OK: {len(insts_uv)} instances (exact right half inside auto-UV margin), all x>0")

    # 11. Test SIMPLE_XY array mode (local XY count x spacing)
    item0.distribute_method = 'SIMPLE_XY'
    item0.simple_count_x = 4
    item0.simple_count_y = 3
    item0.array_spacing_x = 2.0
    item0.array_spacing_y = 2.0
    item0.mask_image = make_gradient_mask("AllWhite", mode="FULL")
    bpy.context.view_layer.update()
    insts_sxy = get_instances(plane)
    assert len(insts_sxy) == 12, f"Expected exact 4x3=12 SIMPLE_XY instances, got {len(insts_sxy)}"
    print(f"[TEST 11] SIMPLE_XY array mode OK: {len(insts_sxy)} instances (exact 4x3 grid)")

    # 12. Test trunk_ratio = 0.0 removes trunk (198 -> 178 verts)
    item0.trunk_ratio = 0.0
    bpy.context.view_layer.update()
    insts_notrunk = get_instances(plane)
    assert all(vc == 178 for _, _, _, _, vc in insts_notrunk), f"Expected 178 verts with trunk_ratio=0, got {set(vc for _,_,_,_,vc in insts_notrunk)}"
    item0.trunk_ratio = 0.35
    print("[TEST 12] Trunk ratio toggle OK: 198 (with trunk) <-> 178 (no trunk)")

    # 13. Test multi-UV layer add/remove operators
    assert len(plane.data.uv_layers) == 1
    bpy.ops.tree_array.add_uv_layer()
    assert len(plane.data.uv_layers) == 2
    assert plane.tree_array_mesh.uv_map_name == "ScatterUV"
    bpy.ops.tree_array.remove_uv_layer()
    assert len(plane.data.uv_layers) == 1
    print("[TEST 13] Multi-UV layer add/remove OK")

    # 14. Test UV color_image sampling stores 'ta_color' attribute on instances
    col_img = bpy.data.images.new("ColorMap", width=32, height=32, alpha=True)
    col_arr = np.zeros((32, 32, 4), dtype=np.float32)
    col_arr[:, :, 0] = 0.9
    col_arr[:, :, 1] = 0.3
    col_arr[:, :, 2] = 0.1
    col_arr[:, :, 3] = 1.0
    col_img.pixels.foreach_set(col_arr.ravel())
    col_img.update()
    item0.color_image = col_img
    bpy.context.view_layer.update()
    ng = mesh_scatter.get_mesh_node_tree(plane)
    assert any(n.type == 'STORE_NAMED_ATTRIBUTE' and n.inputs["Name"].default_value == "ta_color" for n in ng.nodes)
    assert f"TA_UVSampledColor_{item0.item_id}" in bpy.data.materials
    print("[TEST 14] Per-item UV color map sampling ('ta_color' + TA_UVSampledColor_m1) OK")

    tree_array.unregister()
    print("ALL MESH SCATTER TESTS PASSED!")


if __name__ == "__main__":
    main()

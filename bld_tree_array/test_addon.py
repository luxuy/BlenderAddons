import os
import sys
import math
import bpy
from mathutils import Vector

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tree_array


def get_instances(curve_obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = curve_obj.evaluated_get(depsgraph)
    results = []
    for inst in depsgraph.object_instances:
        if inst.is_instance and inst.parent == eval_obj:
            mat = inst.matrix_world.copy()
            pos = mat.translation.copy()
            scale = mat.to_scale().copy()
            rot = mat.to_euler().copy()
            vert_count = len(inst.object.data.vertices) if inst.object.type == 'MESH' else -1
            results.append((pos, scale, rot, mat, vert_count))
    results.sort(key=lambda item: item[0].x)
    return results


def create_sample_png(filepath, width=64, height=128):
    img = bpy.data.images.new("SampleTreeCard", width=width, height=height, alpha=True)
    pixels = [0.0] * (width * height * 4)
    for y in range(height):
        v = y / float(height - 1)
        for x in range(width):
            u = (x / float(width - 1)) - 0.5
            idx = (y * width + x) * 4
            # Simple pine silhouette
            if v < 0.2 and abs(u) < 0.08:
                pixels[idx:idx + 4] = [0.35, 0.2, 0.1, 1.0]
            elif 0.15 <= v <= 0.95 and abs(u) < (0.45 * (1.0 - (v - 0.15) / 0.85)):
                pixels[idx:idx + 4] = [0.15, 0.55, 0.18, 1.0]
            else:
                pixels[idx:idx + 4] = [0.0, 0.0, 0.0, 0.0]
    img.pixels.foreach_set(pixels)
    img.filepath_raw = filepath
    img.file_format = 'PNG'
    img.save()
    return img


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tree_array.register()
    print("[OK] Add-on registered")

    # Create a camera
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (5.0, -12.0, 3.0)
    bpy.context.scene.camera = cam_obj

    # Create a 10m Bezier curve along +X
    bpy.ops.curve.primitive_bezier_curve_add(location=(0, 0, 0))
    curve = bpy.context.active_object
    curve.name = "RoadCurve"
    spl = curve.data.splines[0]
    p0, p1 = spl.bezier_points[0], spl.bezier_points[1]
    p0.co = (0.0, 0.0, 0.0)
    p0.handle_left = (-2.0, 0.0, 0.0)
    p0.handle_right = (3.5, 2.5, 0.0)
    p1.co = (10.0, 0.0, 0.0)
    p1.handle_left = (6.5, -2.5, 0.0)
    p1.handle_right = (12.0, 0.0, 0.0)

    bpy.ops.tree_array.add_modifier()
    mod = tree_array.get_tree_array_modifier(curve)
    assert mod is not None
    print(f"[OK] Modifier added: {mod.name}")

    # Test 1: Count & Length modes
    curve.tree_array.distribution_mode = 'COUNT'
    curve.tree_array.count = 10
    curve.tree_array.height_min = 1.0
    curve.tree_array.height_max = 4.0
    bpy.context.view_layer.update()
    insts = get_instances(curve)
    assert len(insts) == 10
    print(f"[TEST 1] COUNT mode OK: {len(insts)} instances")

    curve.tree_array.distribution_mode = 'LENGTH'
    curve.tree_array.spacing = 1.5
    bpy.context.view_layer.update()
    insts_len = get_instances(curve)
    assert 5 <= len(insts_len) <= 15
    print(f"[TEST 2] LENGTH mode OK: {len(insts_len)} instances")

    # Test 3: Height curve presets
    curve.tree_array.distribution_mode = 'COUNT'
    curve.tree_array.count = 11
    bpy.ops.tree_array.curve_preset(preset='ARCH')
    bpy.context.view_layer.update()
    zs = [round(it[1].z, 3) for it in get_instances(curve)]
    mid = len(zs) // 2
    assert zs[mid] > zs[0] and zs[mid] > zs[-1]
    print(f"[TEST 3] ARCH height curve OK: {zs}")

    # Test 4: Weighted ratio (cone=90%, ellipsoid=10% -> mostly cones)
    curve.tree_array.count = 100
    curve.tree_array.use_ellipsoid = True
    curve.tree_array.ellipsoid_weight = 10.0
    curve.tree_array.use_cone = True
    curve.tree_array.cone_weight = 90.0
    # Verify bounds [0.1, 100.0]
    curve.tree_array.ellipsoid_weight = 0.0
    assert abs(curve.tree_array.ellipsoid_weight - 0.1) < 1e-4
    curve.tree_array.cone_weight = 150.0
    assert abs(curve.tree_array.cone_weight - 100.0) < 1e-4
    curve.tree_array.ellipsoid_weight = 10.0
    curve.tree_array.cone_weight = 90.0
    bpy.context.view_layer.update()
    insts_w = get_instances(curve)
    vcounts = {}
    for _, _, _, _, vc in insts_w:
        vcounts[vc] = vcounts.get(vc, 0) + 1
    # Cone (17 + 20 trunk verts = 37) vs UV sphere (178 + 20 trunk verts = 198)
    print(f"[TEST 4] Weighted ratio vertex-count histogram (cone=9, ell=1): {vcounts}")
    assert vcounts.get(37, 0) > vcounts.get(198, 0) * 3, "Cone ratio should strongly dominate ellipsoid"

    # Test 5: Random Rotate X / Y / Z
    curve.tree_array.count = 20
    curve.tree_array.random_rot_x = 45.0
    curve.tree_array.random_rot_y = 60.0
    curve.tree_array.random_rot_z = 180.0
    bpy.context.view_layer.update()
    insts_r = get_instances(curve)
    rx_span = max(it[2].x for it in insts_r) - min(it[2].x for it in insts_r)
    ry_span = max(it[2].y for it in insts_r) - min(it[2].y for it in insts_r)
    rz_span = max(it[2].z for it in insts_r) - min(it[2].z for it in insts_r)
    print(f"[TEST 5] Random rot spans (rad): X={rx_span:.3f}, Y={ry_span:.3f}, Z={rz_span:.3f}")
    assert rx_span > 0.1 and ry_span > 0.1 and rz_span > 0.1

    # Test 6: Camera-facing PNG Card
    png_path = os.path.join(ROOT, "sample_tree_card.png")
    img = create_sample_png(png_path)
    curve.tree_array.use_ellipsoid = False
    curve.tree_array.use_cone = False
    curve.tree_array.count = 5
    item = curve.tree_array.tree_objects.add()
    item.source_type = 'CARD'
    item.image = img
    item.weight = 100.0
    bpy.context.view_layer.update()

    def check_cards_face_camera(cam_loc):
        cam_obj.location = cam_loc
        bpy.context.view_layer.update()
        cards = get_instances(curve)
        assert len(cards) == 5, f"Expected 5 cards, got {len(cards)}"
        dots = []
        for pos, _, _, mat, vc in cards:
            assert vc == 4, f"Expected card quad (4 verts), got {vc}"
            # Front normal is local -Y
            front = (mat.to_3x3() @ Vector((0.0, -1.0, 0.0))).normalized()
            to_cam = Vector(cam_loc) - pos
            to_cam_xy = Vector((to_cam.x, to_cam.y, 0.0)).normalized()
            front_xy = Vector((front.x, front.y, 0.0)).normalized()
            dots.append(round(front_xy.dot(to_cam_xy), 4))
        return dots

    dots1 = check_cards_face_camera((5.0, -12.0, 3.0))
    dots2 = check_cards_face_camera((14.0, 10.0, 4.0))
    print(f"[TEST 6] Card facing dots cam1={dots1}, cam2={dots2}")
    assert all(d > 0.99 for d in dots1), f"Cards didn't face cam1: {dots1}"
    assert all(d > 0.99 for d in dots2), f"Cards didn't face cam2: {dots2}"

    # Test 7: Card local random rotation keeps cards facing camera while tilting
    curve.tree_array.card_random_rot = 30.0
    dots3 = check_cards_face_camera((5.0, -12.0, 3.0))
    assert all(d > 0.99 for d in dots3), f"Tilted cards didn't face camera: {dots3}"
    cards_tilted = get_instances(curve)
    up_xs = [(mat.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized().x for _, _, _, mat, _ in cards_tilted]
    up_span = max(up_xs) - min(up_xs)
    print(f"[TEST 7] Card random tilt OK: dots={dots3}, up_x_span={up_span:.4f}")
    assert up_span > 0.05, f"Expected card tilt variance, got {up_xs}"
    curve.tree_array.card_random_rot = 0.0

    # Verify card material links Alpha
    mat_name = f"TreeCard_{img.name}"
    assert mat_name in bpy.data.materials
    mat = bpy.data.materials[mat_name]
    bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    assert bsdf.inputs["Alpha"].is_linked, "Card material Alpha must be linked"
    print(f"[TEST 6] Card material '{mat_name}' Alpha link OK")

    # Save clean demo scene (Ellipsoid + Cone + Sample PNG Card)
    cam_obj.location = (5.0, -14.0, 4.0)
    curve.tree_array.use_ellipsoid = True
    curve.tree_array.ellipsoid_weight = 100.0
    curve.tree_array.use_cone = True
    curve.tree_array.cone_weight = 100.0
    item.weight = 100.0
    curve.tree_array.random_rot_x = 0.0
    curve.tree_array.random_rot_y = 0.0
    curve.tree_array.random_rot_z = 360.0
    curve.tree_array.count = 15
    bpy.ops.tree_array.curve_preset(preset='ARCH')
    bpy.context.view_layer.update()

    demo_path = os.path.join(ROOT, "demo_tree_array.blend")
    bpy.ops.wm.save_as_mainfile(filepath=demo_path)
    print(f"[OK] Saved clean demo file: {demo_path}")

    tree_array.unregister()
    print("ALL TESTS PASSED!")


if __name__ == "__main__":
    main()

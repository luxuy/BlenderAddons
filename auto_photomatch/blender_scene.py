"""Blender scene setup utilities for Auto PhotoMatch.

Handles:
- Reusing the selected active camera (or creating one).
- Reading image pixels directly via ``bpy.data.images`` (no Pillow/OpenCV required).
- Applying focal length, sensor width, rotation matrix, render resolution,
  camera Background Images, and aligning the 3D Viewport to the camera.
- Creating textured MoGe meshes aligned with the camera frustum.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

try:
    import bpy  # type: ignore
    from mathutils import Matrix  # type: ignore
except ImportError:  # pragma: no cover - allows importing outside Blender
    bpy = None
    Matrix = None


def get_or_create_camera(context, name: str = "PhotoMatch_Camera"):
    """Return the selected active camera, or create a new camera and set it active."""
    obj = getattr(context, "active_object", None)
    if obj is not None and obj.type == "CAMERA":
        return obj

    for sel in getattr(context, "selected_objects", ()):
        if sel.type == "CAMERA":
            context.view_layer.objects.active = sel
            return sel

    scene = context.scene
    if scene.camera is not None and scene.camera.type == "CAMERA":
        return scene.camera

    cam_data = bpy.data.cameras.new(name=name)
    cam_obj = bpy.data.objects.new(name=name, object_data=cam_data)
    context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    context.view_layer.objects.active = cam_obj
    cam_obj.select_set(True)
    return cam_obj


def load_image_and_rgb(image_path: str) -> Tuple[object, int, int, np.ndarray]:
    """Load an image into Blender and return ``(bpy_image, width, height, rgb_uint8)``.

    Flips vertically so the returned NumPy array uses standard top-left origin
    (compatible with OpenCV and ``vp_solver``).
    """
    abs_path = bpy.path.abspath(image_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Image file not found: {abs_path}")

    img = bpy.data.images.load(abs_path, check_existing=True)
    img.reload()
    width = int(img.size[0])
    height = int(img.size[1])
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Failed to decode image dimensions: {abs_path}")

    buf = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgba = buf.reshape((height, width, 4))
    # Blender stores bottom-to-top; flip to top-to-bottom for CV geometry math
    rgb_u8 = np.clip(rgba[::-1, :, :3] * 255.0, 0.0, 255.0).astype(np.uint8)
    return img, width, height, rgb_u8


def attach_background_image(
    cam_data,
    img,
    alpha: float = 0.85,
    display_depth: str = "BACK",
    frame_method: str = "FIT",
):
    """Attach (or update) a camera background image cleanly."""
    cam_data.show_background_images = True

    bg = None
    for existing in cam_data.background_images:
        if existing.source == "IMAGE":
            bg = existing
            break
    if bg is None:
        bg = cam_data.background_images.new()

    bg.source = "IMAGE"
    bg.image = img
    bg.alpha = float(alpha)
    bg.display_depth = display_depth
    bg.frame_method = frame_method
    bg.show_background_image = True
    return bg


def align_viewport_to_camera(context) -> bool:
    """Switch active 3D viewport(s) to CAMERA view and force a redraw."""
    screen = getattr(context, "screen", None)
    if screen is None:
        return False
    found = False
    for area in screen.areas:
        if area.type != "VIEW_3D":
            continue
        for space in area.spaces:
            if space.type == "VIEW_3D" and space.region_3d is not None:
                space.region_3d.view_perspective = "CAMERA"
                area.tag_redraw()
                found = True
    return found


def apply_camera_match(
    context,
    cam_obj,
    img,
    width: int,
    height: int,
    lens_mm: float,
    sensor_width_mm: float = 36.0,
    rotation_matrix_3x3: Optional[np.ndarray] = None,
    location: Optional[Tuple[float, float, float]] = None,
    bg_alpha: float = 0.85,
    align_view: bool = True,
    match_resolution: bool = True,
    attach_bg: bool = True,
    clip_end: Optional[float] = None,
):
    """Update camera optics, rotation, render resolution, background image, and viewport."""
    scene = context.scene
    cam_data = cam_obj.data

    cam_data.type = "PERSP"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = float(sensor_width_mm)
    cam_data.lens_unit = "MILLIMETERS"
    cam_data.lens = float(lens_mm)
    cam_data.shift_x = 0.0
    cam_data.shift_y = 0.0

    if clip_end is not None and clip_end > cam_data.clip_end:
        cam_data.clip_end = float(clip_end)

    if rotation_matrix_3x3 is not None:
        mat = Matrix(
            (
                (float(rotation_matrix_3x3[0, 0]), float(rotation_matrix_3x3[0, 1]), float(rotation_matrix_3x3[0, 2])),
                (float(rotation_matrix_3x3[1, 0]), float(rotation_matrix_3x3[1, 1]), float(rotation_matrix_3x3[1, 2])),
                (float(rotation_matrix_3x3[2, 0]), float(rotation_matrix_3x3[2, 1]), float(rotation_matrix_3x3[2, 2])),
            )
        )
        cam_obj.rotation_mode = "XYZ"
        cam_obj.rotation_euler = mat.to_euler("XYZ")

    if location is not None:
        cam_obj.location = location

    scene.camera = cam_obj

    if match_resolution:
        scene.render.resolution_x = int(width)
        scene.render.resolution_y = int(height)
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = 1.0
        scene.render.pixel_aspect_y = 1.0

    if attach_bg and img is not None:
        attach_background_image(cam_data, img, alpha=bg_alpha)

    if align_view:
        align_viewport_to_camera(context)


def _create_photo_material(name: str, img):
    """Create a simple unlit/principled textured material for a MoGe mesh."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    bsdf.inputs["Roughness"].default_value = 0.85

    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-260, 0)
    tex.image = img
    tex.extension = "CLIP"

    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_moge_mesh_object(
    context,
    name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: Optional[np.ndarray] = None,
    image=None,
    camera_obj=None,
    parent_to_camera: bool = True,
):
    """Create a Blender mesh object from MoGe vertices/faces/UVs and align to camera."""
    mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
    n_verts = int(vertices.shape[0])
    n_faces = int(faces.shape[0])

    if n_verts > 0:
        mesh.vertices.add(n_verts)
        mesh.vertices.foreach_set("co", np.ascontiguousarray(vertices, dtype=np.float32).ravel())

    if n_faces > 0:
        n_loops = n_faces * 3
        mesh.loops.add(n_loops)
        mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(faces, dtype=np.int32).ravel())

        mesh.polygons.add(n_faces)
        loop_starts = np.arange(0, n_loops, 3, dtype=np.int32)
        loop_totals = np.full(n_faces, 3, dtype=np.int32)
        mesh.polygons.foreach_set("loop_start", loop_starts)
        mesh.polygons.foreach_set("loop_total", loop_totals)

        if uvs is not None and uvs.shape[0] == n_verts:
            uv_layer = mesh.uv_layers.new(name="UVMap")
            loop_uvs = uvs[faces.ravel()]
            uv_layer.data.foreach_set("uv", np.ascontiguousarray(loop_uvs, dtype=np.float32).ravel())

    mesh.update()

    obj = bpy.data.objects.new(name=name, object_data=mesh)
    context.collection.objects.link(obj)

    if camera_obj is not None:
        obj.matrix_world = camera_obj.matrix_world.copy()
        if parent_to_camera:
            # Make Mesh the parent so transforming/leveling the Mesh moves Camera with it
            cam_mw = camera_obj.matrix_world.copy()
            camera_obj.parent = obj
            camera_obj.matrix_parent_inverse = obj.matrix_world.inverted()
            camera_obj.matrix_world = cam_mw

    if image is not None:
        mat = _create_photo_material(f"{name}_Mat", image)
        obj.data.materials.append(mat)

    return obj


def _create_ground_material(name: str):
    """Create a subtle semi-transparent cyan-blue grid material for the reference ground."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (320, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Base Color"].default_value = (0.15, 0.72, 0.95, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.65
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = 0.22
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_or_update_ground_plane(
    context,
    cam_obj,
    name: str = "PhotoMatch_Ground_Plane",
    size: float = 40.0,
    subdivisions: int = 16,
    camera_height: float = 1.6,
    ensure_above_ground: bool = True,
):
    """Create or update a subdivided Z=0 reference ground plane centered in front of the camera.

    Also lifts ``cam_obj.location.z`` to ``camera_height`` if it is sitting right on Z<=0.1
    so the ground plane is actually visible in perspective!
    """
    if ensure_above_ground and cam_obj is not None and cam_obj.location.z <= 0.1:
        cam_obj.location.z = float(camera_height)

    # Place plane center along the camera's horizontal forward direction
    cx, cy = 0.0, 0.0
    if cam_obj is not None:
        fwd = cam_obj.matrix_world.to_3x3() @ Matrix.Identity(3).col[2]
        # Blender camera looks along -Z
        fx, fy = -float(fwd.x), -float(fwd.y)
        horiz_len = (fx * fx + fy * fy) ** 0.5
        if horiz_len > 1e-4:
            fx /= horiz_len
            fy /= horiz_len
            offset = size * 0.45
            cx = float(cam_obj.location.x) + fx * offset
            cy = float(cam_obj.location.y) + fy * offset

    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "MESH":
        mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
        obj = bpy.data.objects.new(name=name, object_data=mesh)
        context.collection.objects.link(obj)
    else:
        mesh = obj.data

    # Build a crisp subdivided grid in local XY plane (Z=0)
    n = max(2, int(subdivisions))
    half = 0.5 * float(size)
    xs = np.linspace(-half, half, n + 1, dtype=np.float32)
    ys = np.linspace(-half, half, n + 1, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.zeros_like(xx)
    verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    faces = []
    stride = n + 1
    for j in range(n):
        for i in range(n):
            v00 = j * stride + i
            v10 = v00 + 1
            v01 = v00 + stride
            v11 = v01 + 1
            faces.append((v00, v10, v11, v01))

    mesh.clear_geometry()
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.update()

    obj.location = (cx, cy, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    obj.show_wire = True
    obj.show_all_edges = True
    obj.color = (0.15, 0.72, 0.95, 0.30)

    if len(obj.data.materials) == 0:
        mat = _create_ground_material(f"{name}_Mat")
        obj.data.materials.append(mat)

    print(
        f"[Auto PhotoMatch] Ground plane '{obj.name}' updated at "
        f"({cx:.2f}, {cy:.2f}, 0.00), size={size:.1f}m"
    )
    return obj


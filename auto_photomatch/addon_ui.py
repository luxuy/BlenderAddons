"""Blender UI, preferences, properties, and operators for Auto PhotoMatch."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import bpy  # type: ignore
from bpy.props import (  # type: ignore
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)

if "spirula_backend" in locals():
    import importlib
    importlib.reload(blender_scene)
    importlib.reload(debug_overlay)
    importlib.reload(moge_backend)
    importlib.reload(spirula_backend)
    importlib.reload(vp_solver)
else:
    from . import blender_scene, debug_overlay, moge_backend, spirula_backend, vp_solver

ADDON_ID = __package__ or "auto_photomatch"
_CONFIG_FILE = Path.home() / ".auto_photomatch_config.json"

MOGE_MODEL_ITEMS = [
    ("Ruicheng/moge-vitl", "MoGe-1 ViT-Large (Fast)", "Ruicheng/moge-vitl - Fast and reliable"),
    ("microsoft/moge-2-vitl", "MoGe-2 ViT-Large (Metric)", "microsoft/moge-2-vitl - Metric scale geometry (Windows OK)"),
    ("microsoft/moge-2-vitl-normal", "MoGe-2 ViT-Large + Normals (Recommended)", "microsoft/moge-2-vitl-normal - Best Windows model: metric scale + normals"),
    ("microsoft/moge-3-vitl", "MoGe-3 ViT-Large (Triton/Linux)", "microsoft/moge-3-vitl - Requires working Triton flex_gemm kernels"),
    ("microsoft/moge-3-vitg", "MoGe-3 ViT-Giant (Triton/Linux)", "microsoft/moge-3-vitg - Requires working Triton flex_gemm kernels"),
    ("CUSTOM", "Custom Model ID / Local Path", "Enter a custom HuggingFace repo ID or local checkpoint path"),
]

# Keep dynamic EnumProperty strings alive to prevent Blender GC crashes/garbled labels.
_DYNAMIC_MODEL_ITEMS_CACHE = []


def _get_models_search_dirs(python_executable: str = "") -> list[Path]:
    dirs: list[Path] = []
    py_str = (python_executable or "").strip() or moge_backend._default_venv_python()
    if py_str:
        py_path = Path(py_str).resolve()
        if len(py_path.parents) >= 3 and py_path.parents[1].name == ".venv":
            dirs.append(py_path.parents[2] / "models")
    dirs.append(Path(__file__).resolve().parent / "models")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    return dirs


def _is_model_downloaded(repo_id: str, search_dirs: list[Path]) -> bool:
    if repo_id == "CUSTOM":
        return False
    folder_name = "models--" + repo_id.replace("/", "--")
    for base in search_dirs:
        repo_dir = base / folder_name
        if not repo_dir.is_dir():
            continue
        snaps = repo_dir / "snapshots"
        if snaps.is_dir() and any(snaps.rglob("model.pt")):
            return True
    return False


def _get_moge_model_items(_self, context):
    global _DYNAMIC_MODEL_ITEMS_CACHE
    py_path = ""
    try:
        addon = context.preferences.addons.get(ADDON_ID) if context else None
        if addon is not None:
            py_path = addon.preferences.moge_python_path
    except Exception:
        pass
    search_dirs = _get_models_search_dirs(py_path)
    items = []
    for repo_id, label, desc in MOGE_MODEL_ITEMS:
        tags = []
        if os.name == "nt" and ("moge-3" in repo_id.lower() or "moge3" in repo_id.lower()):
            tags.append("目前不可用")
        if _is_model_downloaded(repo_id, search_dirs):
            tags.append("已下载")
        if tags:
            display = f"[{' / '.join(tags)}] {label}"
        else:
            display = label
        items.append((repo_id, display, desc))
    _DYNAMIC_MODEL_ITEMS_CACHE = items
    return _DYNAMIC_MODEL_ITEMS_CACHE


def _load_saved_config() -> dict:
    try:
        if _CONFIG_FILE.is_file():
            return json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_config(prefs) -> None:
    try:
        data = {
            "spirula_exe": prefs.spirula_exe,
            "spirula_models_dir": prefs.spirula_models_dir,
            "moge_python_path": prefs.moge_python_path,
            "moge_model_preset": prefs.moge_model_preset,
            "moge_model_custom": prefs.moge_model_custom,
            "moge_device": prefs.moge_device,
        }
        _CONFIG_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        print(f"[Auto PhotoMatch] Failed to save config: {exc}")


def _on_pref_changed(self, _context):
    _save_config(self)


def _resolve_model_name(prefs) -> str:
    if prefs.moge_model_preset == "CUSTOM":
        custom = prefs.moge_model_custom.strip()
        return custom if custom else "Ruicheng/moge-vitl"
    return prefs.moge_model_preset


class PHOTOMATCH_OT_save_prefs(bpy.types.Operator):
    bl_idname = "photomatch.save_prefs"
    bl_label = "Save MoGe Settings"
    bl_description = "Save MoGe Python path and model choice persistently (survives restarts and zip reinstalls)."

    def execute(self, context):
        prefs = context.preferences.addons[ADDON_ID].preferences
        _save_config(prefs)
        try:
            bpy.ops.wm.save_userpref()
        except Exception:
            pass
        self.report({"INFO"}, f"Saved MoGe config to {_CONFIG_FILE}")
        return {"FINISHED"}


class PHOTOMATCH_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    spirula_exe: StringProperty(
        name="Spirula Executable",
        description="Path to spirula.exe (leave empty to auto-detect). Saved across restarts.",
        subtype="FILE_PATH",
        default="",
        update=_on_pref_changed,
    )
    spirula_models_dir: StringProperty(
        name="Spirula Models Dir",
        description="Folder containing moge3-vitl.pt / moge2-vitb-normal.onnx / metric3d-vit-large-fp16.onnx.",
        subtype="DIR_PATH",
        default="",
        update=_on_pref_changed,
    )
    moge_python_path: StringProperty(
        name="MoGe Python Executable",
        description=(
            "Optional path to a Python interpreter (conda/venv) with `torch` and `moge` installed. "
            "Saved automatically across restarts and addon reinstalls."
        ),
        subtype="FILE_PATH",
        default="",
        update=_on_pref_changed,
    )
    moge_model_preset: EnumProperty(
        name="MoGe Model",
        description="Choose a pretrained MoGe model (v1 / v2 / v3) or Custom.",
        items=_get_moge_model_items,
        default=0,
        update=_on_pref_changed,
    )
    moge_model_custom: StringProperty(
        name="Custom Model ID / Path",
        description="Custom HuggingFace model ID or local checkpoint file path.",
        default="",
        update=_on_pref_changed,
    )
    moge_device: EnumProperty(
        name="Compute Device",
        items=[
            ("auto", "Auto", "Use CUDA/MPS if available, otherwise CPU"),
            ("cuda", "CUDA", "Force NVIDIA GPU"),
            ("mps", "MPS", "Force Apple Silicon GPU"),
            ("cpu", "CPU", "Force CPU"),
        ],
        default="auto",
        update=_on_pref_changed,
    )

    def draw(self, context):
        layout = self.layout
        sp_box = layout.box()
        sp_box.label(text="Spirula Vulkan Backend (Recommended, Zero PyTorch):", icon="MOD_MULTIRES")
        sp_box.prop(self, "spirula_exe")
        sp_box.prop(self, "spirula_models_dir")
        if not self.spirula_exe:
            det_exe = spirula_backend.find_default_spirula_exe()
            if det_exe:
                sp_box.label(text=f"Auto-detected Exe: {det_exe}", icon="CHECKMARK")
        if not self.spirula_models_dir:
            det_dir = spirula_backend.find_default_spirula_models_dir()
            if det_dir:
                sp_box.label(text=f"Auto-detected Models: {det_dir}", icon="CHECKMARK")

        box = layout.box()
        box.label(text="MoGe External Environment (Optional PyTorch):", icon="MESH_DATA")
        box.prop(self, "moge_python_path")
        box.prop(self, "moge_model_preset")
        if self.moge_model_preset == "CUSTOM":
            box.prop(self, "moge_model_custom")
        box.prop(self, "moge_device")
        row = box.row(align=True)
        row.operator("photomatch.save_prefs", icon="FILE_TICK", text="Save Settings")
        if not self.moge_python_path:
            detected = moge_backend._default_venv_python()
            if detected:
                box.label(text=f"Auto-detected: {detected}", icon="CHECKMARK")


class PHOTOMATCH_Settings(bpy.types.PropertyGroup):
    image_path: StringProperty(
        name="Photo",
        description="Input photograph to match camera intrinsics, orientation, or depth.",
        subtype="FILE_PATH",
        default="",
    )
    sensor_width_mm: FloatProperty(
        name="Sensor Width (mm)",
        description="Camera sensor width in millimeters (36 mm = Full Frame).",
        default=36.0,
        min=1.0,
        max=200.0,
    )
    default_lens_mm: FloatProperty(
        name="Fallback Lens (mm)",
        description="Used only if vanishing points cannot produce a finite focal length.",
        default=35.0,
        min=8.0,
        max=300.0,
    )
    match_resolution: BoolProperty(
        name="Match Render Resolution",
        description="Set scene render resolution_x/y to match the photo dimensions.",
        default=True,
    )
    attach_bg_image: BoolProperty(
        name="Attach Background Image",
        description="Place the photo as the selected camera's Background Image.",
        default=True,
    )
    bg_alpha: FloatProperty(
        name="Background Alpha",
        description="Opacity of the camera background image.",
        default=0.85,
        min=0.0,
        max=1.0,
    )
    align_viewport: BoolProperty(
        name="Align Viewport to Camera",
        description="Switch active 3D Viewport(s) to Camera view after matching.",
        default=True,
    )
    show_vp_overlay: BoolProperty(
        name="Show VP Overlay",
        description="Draw color-coded inlier lines, vanishing point markers, and horizon line in Camera View.",
        default=True,
        update=lambda self, ctx: debug_overlay.tag_redraw_all_view3d(),
    )
    create_ground_plane: BoolProperty(
        name="Create Reference Ground Plane",
        description="Add/update a subdivided Z=0 reference plane in front of the camera to verify perspective.",
        default=True,
    )
    camera_height_m: FloatProperty(
        name="Camera Height (m)",
        description="Height above the Z=0 ground plane when camera Z is at or below 0.1m.",
        default=1.6,
        min=0.2,
        max=200.0,
    )
    ground_plane_size: FloatProperty(
        name="Ground Plane Size (m)",
        description="Width/length of the reference ground plane grid.",
        default=40.0,
        min=2.0,
        max=500.0,
    )
    ground_flip_z: BoolProperty(
        name="翻转 Z 轴 (Flip Z)",
        description="Flip the computed ground plane normal (+Z / -Z) when setting ground from 3 vertices.",
        default=False,
    )
    expand_method1: BoolProperty(
        name="Method 1: Vanishing Points",
        description="Expand or collapse Vanishing Points controls",
        default=True,
    )
    expand_spirula: BoolProperty(
        name="Method 2: Spirula Vulkan (ONNX)",
        description="Expand or collapse Spirula Vulkan ONNX depth mesh controls",
        default=True,
    )
    expand_method2: BoolProperty(
        name="Method 3: MoGe (PyTorch)",
        description="Expand or collapse legacy PyTorch MoGe controls",
        default=False,
    )
    spirula_model: EnumProperty(
        name="Spirula Model",
        description="Local model executed by spirula.exe on Vulkan GPU",
        items=spirula_backend.SPIRULA_MODEL_ITEMS,
        default="moge3-vitl.pt",
    )

    # Vanishing Point solver options
    line_backend: EnumProperty(
        name="Line Detector",
        items=[
            ("AUTO", "Auto (LSD / Pure Python)", "Prefer OpenCV LSD if installed, else pure NumPy"),
            ("OPENCV_LSD", "OpenCV LSD", "Use cv2.createLineSegmentDetector"),
            ("OPENCV_HOUGH", "OpenCV HoughP", "Use cv2 Canny + HoughLinesP"),
            ("PURE_PYTHON", "Pure Python (NumPy)", "Zero-dependency Sobel + orientation Hough"),
        ],
        default="AUTO",
    )
    min_line_length_ratio: FloatProperty(
        name="Min Line Ratio",
        description="Filter out lines shorter than this fraction of min(width, height).",
        default=0.04,
        min=0.01,
        max=0.25,
        precision=3,
    )
    max_lines: IntProperty(
        name="Max Lines",
        description="Maximum number of longest filtered lines passed to RANSAC.",
        default=400,
        min=20,
        max=2000,
    )
    angle_thresh_deg: FloatProperty(
        name="RANSAC Angle (deg)",
        description="Angular inlier tolerance between a segment and candidate vanishing point.",
        default=2.5,
        min=0.3,
        max=12.0,
    )
    ransac_iterations: IntProperty(
        name="RANSAC Iterations",
        description="Maximum RANSAC iterations per vanishing point.",
        default=600,
        min=50,
        max=5000,
    )

    # MoGe options
    moge_mesh_stride: IntProperty(
        name="Mesh Stride",
        description="Subsampling stride for MoGe mesh generation (higher = faster, fewer triangles).",
        default=4,
        min=1,
        max=16,
    )
    moge_resolution_level: IntProperty(
        name="Resolution Level",
        description="MoGe internal inference resolution level (1-9).",
        default=9,
        min=1,
        max=9,
    )
    moge_edge_jump_ratio: FloatProperty(
        name="Silhouette Cut Ratio",
        description="Drop triangles spanning relative depth jumps larger than this ratio.",
        default=0.08,
        min=0.01,
        max=0.5,
    )
    moge_parent_to_camera: BoolProperty(
        name="Parent Camera to Mesh (Mesh为父级)",
        description="Make the generated mesh the parent of the camera so moving/leveling the mesh carries the camera along.",
        default=True,
    )

    # Last run readout
    last_status: StringProperty(name="Last Status", default="Ready")
    last_lens_mm: FloatProperty(name="Lens (mm)", default=0.0)
    last_hfov_deg: FloatProperty(name="HFOV (deg)", default=0.0)
    last_depth_info: StringProperty(name="Depth", default="")


def _get_camera_bg_image_path(context) -> tuple[str, str]:
    """Return (abs_filepath, image_name) from the target camera's background image, or ('', '')."""
    cam = (
        context.active_object
        if (context.active_object and context.active_object.type == "CAMERA")
        else context.scene.camera
    )
    if cam is None or cam.type != "CAMERA" or cam.data is None:
        return "", ""
    for bg in cam.data.background_images:
        if bg.source == "IMAGE" and bg.image is not None:
            raw = bg.image.filepath or bg.image.filepath_raw or ""
            abs_p = bpy.path.abspath(raw) if raw else ""
            if abs_p and os.path.isfile(abs_p):
                return abs_p, bg.image.name
    return "", ""


def _resolve_photo_path(context, settings) -> str:
    """Use manual Photo path if provided, otherwise fall back to target camera's background image."""
    if settings.image_path:
        abs_p = bpy.path.abspath(settings.image_path)
        if abs_p:
            return abs_p
    bg_path, _ = _get_camera_bg_image_path(context)
    return bg_path


class PHOTOMATCH_OT_solve_vp(bpy.types.Operator):
    bl_idname = "photomatch.solve_vp"
    bl_label = "Match Camera (Vanishing Points)"
    bl_description = (
        "Detect lines (OpenCV LSD/Hough or Pure Python), run RANSAC for 2-3 orthogonal "
        "vanishing points, compute focal length and camera rotation, and align the scene."
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.photomatch_settings
        photo_path = _resolve_photo_path(context, settings)
        if not photo_path:
            self.report({"ERROR"}, "Please select a photo (or attach a camera background image) first.")
            return {"CANCELLED"}

        try:
            img, w, h, rgb_u8 = blender_scene.load_image_and_rgb(photo_path)
            result = vp_solver.solve_photomatch(
                rgb_u8,
                backend=settings.line_backend,
                sensor_width_mm=settings.sensor_width_mm,
                default_lens_mm=settings.default_lens_mm,
                min_length_ratio=settings.min_line_length_ratio,
                max_lines=settings.max_lines,
                angle_thresh_deg=settings.angle_thresh_deg,
                max_iterations=settings.ransac_iterations,
            )
            cam_obj = blender_scene.get_or_create_camera(context)
            blender_scene.apply_camera_match(
                context=context,
                cam_obj=cam_obj,
                img=img,
                width=w,
                height=h,
                lens_mm=result.lens_mm,
                sensor_width_mm=settings.sensor_width_mm,
                rotation_matrix_3x3=result.rotation_matrix_blender,
                bg_alpha=settings.bg_alpha,
                align_view=settings.align_viewport,
                match_resolution=settings.match_resolution,
                attach_bg=settings.attach_bg_image,
            )
            if settings.create_ground_plane:
                blender_scene.create_or_update_ground_plane(
                    context=context,
                    cam_obj=cam_obj,
                    size=settings.ground_plane_size,
                    camera_height=settings.camera_height_m,
                )
            if settings.show_vp_overlay:
                debug_overlay.set_overlay_data(result, cam_obj.name)
            else:
                debug_overlay.clear_overlay_data()
        except Exception as exc:
            self.report({"ERROR"}, f"VP PhotoMatch failed: {exc}")
            settings.last_status = f"Error: {exc}"
            return {"CANCELLED"}

        settings.last_lens_mm = result.lens_mm
        settings.last_hfov_deg = result.hfov_deg
        settings.last_depth_info = ""
        settings.last_status = (
            f"VP OK ({result.backend_used}): {len(result.vanishing_points)} VPs, "
            f"{result.num_lines_filtered}/{result.num_lines_raw} lines, "
            f"conf {result.confidence:.2f}"
        )

        for warn in result.warnings:
            self.report({"WARNING"}, warn)

        rx, ry, rz = [math.degrees(a) for a in result.euler_xyz_rad]
        self.report(
            {"INFO"},
            f"Matched {cam_obj.name}: lens={result.lens_mm:.2f}mm (HFOV={result.hfov_deg:.1f}°), "
            f"rot=({rx:.1f}°, {ry:.1f}°, {rz:.1f}°)",
        )
        return {"FINISHED"}


class PHOTOMATCH_OT_solve_moge(bpy.types.Operator):
    bl_idname = "photomatch.solve_moge"
    bl_label = "Match Camera + Mesh (MoGe)"
    bl_description = (
        "Run MoGe monocular geometry estimation to generate a textured 3D mesh, "
        "infer camera FOV/lens directly from the point cloud/intrinsics, and align the scene."
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.photomatch_settings
        photo_path = _resolve_photo_path(context, settings)
        if not photo_path:
            self.report({"ERROR"}, "Please select a photo (or attach a camera background image) first.")
            return {"CANCELLED"}

        prefs = context.preferences.addons[ADDON_ID].preferences
        abs_path = photo_path

        try:
            img, w, h, _ = blender_scene.load_image_and_rgb(photo_path)
            model_name = _resolve_model_name(prefs)
            result = moge_backend.run_moge_inference(
                image_path=abs_path,
                image_width=w,
                image_height=h,
                model_name=model_name,
                device=prefs.moge_device,
                python_executable=prefs.moge_python_path,
                resolution_level=settings.moge_resolution_level,
                sensor_width_mm=settings.sensor_width_mm,
                mesh_stride=settings.moge_mesh_stride,
                edge_jump_ratio=settings.moge_edge_jump_ratio,
            )
            cam_obj = blender_scene.get_or_create_camera(context)
            blender_scene.apply_camera_match(
                context=context,
                cam_obj=cam_obj,
                img=img,
                width=w,
                height=h,
                lens_mm=result.lens_mm,
                sensor_width_mm=settings.sensor_width_mm,
                rotation_matrix_3x3=None,
                bg_alpha=settings.bg_alpha,
                align_view=settings.align_viewport,
                match_resolution=settings.match_resolution,
                attach_bg=settings.attach_bg_image,
                clip_end=max(100.0, result.depth_max * 2.5),
            )
            mesh_obj = blender_scene.create_moge_mesh_object(
                context=context,
                name="PhotoMatch_MoGe_Mesh",
                vertices=result.vertices_blender,
                faces=result.faces,
                uvs=result.uvs,
                image=img,
                camera_obj=cam_obj,
                parent_to_camera=settings.moge_parent_to_camera,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"MoGe PhotoMatch failed: {exc}")
            settings.last_status = f"Error: {exc}"
            return {"CANCELLED"}

        settings.last_lens_mm = result.lens_mm
        settings.last_hfov_deg = result.hfov_deg
        settings.last_depth_info = (
            f"Depth min={result.depth_min:.2f}, med={result.depth_median:.2f}, max={result.depth_max:.2f}"
        )
        settings.last_status = (
            f"MoGe OK ({result.fov_source}): {result.vertices_blender.shape[0]} verts, "
            f"{result.faces.shape[0]} tris"
        )
        for warn in result.warnings:
            self.report({"WARNING"}, warn)

        self.report(
            {"INFO"},
            f"MoGe matched {cam_obj.name}: lens={result.lens_mm:.2f}mm "
            f"(HFOV={result.hfov_deg:.1f}°), created {mesh_obj.name}",
        )
        return {"FINISHED"}


class PHOTOMATCH_OT_solve_spirula(bpy.types.Operator):
    bl_idname = "photomatch.solve_spirula"
    bl_label = "Create Depth Mesh (Spirula ONNX)"
    bl_description = "Run spirula.exe geometry on Vulkan GPU using local MoGe-2 or Metric3D ONNX model (zero PyTorch)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.photomatch_settings
        img_path = _resolve_photo_path(context, settings)
        if not img_path or not os.path.isfile(img_path):
            self.report({"ERROR"}, "Please select a valid photo (or attach a camera background image) first.")
            return {"CANCELLED"}

        try:
            img, w, h, _ = blender_scene.load_image_and_rgb(img_path)
            cam_obj = blender_scene.get_or_create_camera(context)
            # Reuse matched lens from active camera if available, else fallback lens
            lens_mm = float(cam_obj.data.lens) if cam_obj.data.lens > 1.0 else float(settings.default_lens_mm)
            sensor_w = float(settings.sensor_width_mm)
            focal_px = lens_mm * float(w) / max(1e-6, sensor_w)

            prefs = context.preferences.addons[ADDON_ID].preferences
            result = spirula_backend.run_spirula_geometry(
                image_path=img_path,
                image_width=w,
                image_height=h,
                focal_px=focal_px,
                spirula_exe=prefs.spirula_exe,
                model_name_or_path=settings.spirula_model,
                models_dir=prefs.spirula_models_dir,
                sensor_width_mm=sensor_w,
                mesh_stride=settings.moge_mesh_stride,
                edge_jump_ratio=settings.moge_edge_jump_ratio,
                depth_units="relative",
            )
            blender_scene.apply_camera_match(
                context=context,
                cam_obj=cam_obj,
                img=img,
                width=w,
                height=h,
                lens_mm=lens_mm,
                sensor_width_mm=sensor_w,
                bg_alpha=settings.bg_alpha,
                align_view=settings.align_viewport,
                match_resolution=settings.match_resolution,
                attach_bg=settings.attach_bg_image,
                clip_end=max(100.0, result.depth_max * 2.5),
            )
            mesh_obj = blender_scene.create_moge_mesh_object(
                context=context,
                name="PhotoMatch_Spirula_Mesh",
                vertices=result.vertices_blender,
                faces=result.faces,
                uvs=result.uvs,
                image=img,
                camera_obj=cam_obj,
                parent_to_camera=settings.moge_parent_to_camera,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Spirula failed: {exc}")
            settings.last_status = f"Error: {exc}"
            return {"CANCELLED"}

        settings.last_lens_mm = result.lens_mm
        settings.last_hfov_deg = result.hfov_deg
        settings.last_depth_info = (
            f"Depth min={result.depth_min:.2f}, med={result.depth_median:.2f}, max={result.depth_max:.2f}"
        )
        settings.last_status = (
            f"Spirula OK ({settings.spirula_model}): {result.vertices_blender.shape[0]} verts, "
            f"{result.faces.shape[0]} tris"
        )
        self.report(
            {"INFO"},
            f"Spirula ({settings.spirula_model}) created {mesh_obj.name} ({result.faces.shape[0]} tris)",
        )
        return {"FINISHED"}


class PHOTOMATCH_OT_set_ground_from_3verts(bpy.types.Operator):
    bl_idname = "photomatch.set_ground_from_3verts"
    bl_label = "设为地面 (3顶点)"
    bl_description = (
        "In Edit Mode, select exactly 3 vertices on the mesh. Moves both the mesh and active camera "
        "rigidly so the 3 vertices lie on Z=0 and the active vertex sits at the world origin (0,0,0)."
    )
    bl_options = {"REGISTER", "UNDO"}

    flip_z: BoolProperty(
        name="翻转 Z 轴",
        description="Flip the ground plane Z direction",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and obj.mode == "EDIT"

    def execute(self, context):
        import bmesh
        from mathutils import Matrix, Vector

        mesh_obj = context.active_object
        settings = context.scene.photomatch_settings
        use_flip = bool(self.flip_z or settings.ground_flip_z)

        bm = bmesh.from_edit_mesh(mesh_obj.data)
        bm.verts.ensure_lookup_table()
        sel_verts = [v for v in bm.verts if v.select]
        if len(sel_verts) != 3:
            self.report({"ERROR"}, f"请恰好选中 3 个顶点（当前选中 {len(sel_verts)} 个）")
            return {"CANCELLED"}

        active_elem = bm.select_history.active
        if isinstance(active_elem, bmesh.types.BMVert) and active_elem in sel_verts:
            origin_v = active_elem
        else:
            origin_v = sel_verts[0]
            self.report({"WARNING"}, "未检测到激活顶点，已使用第一个选中顶点作为原点")

        others = [v for v in sel_verts if v != origin_v]
        mw = mesh_obj.matrix_world.copy()
        p0 = mw @ origin_v.co
        p1 = mw @ others[0].co
        p2 = mw @ others[1].co

        v1 = p1 - p0
        v2 = p2 - p0
        normal = v1.cross(v2)
        if normal.length < 1e-6:
            self.report({"ERROR"}, "所选 3 个顶点共线，无法确定地面")
            return {"CANCELLED"}
        normal.normalize()

        cam_obj = context.scene.camera
        # Default +Z toward the camera side of the plane
        if cam_obj is not None:
            cam_pos = cam_obj.matrix_world.translation
            if (cam_pos - p0).dot(normal) < 0.0:
                normal = -normal
        elif normal.z < 0.0:
            normal = -normal

        if use_flip:
            normal = -normal

        # Build right-handed orthonormal basis at p0
        x_axis = v1 - v1.dot(normal) * normal
        if x_axis.length < 1e-6:
            x_axis = v2 - v2.dot(normal) * normal
        x_axis.normalize()
        y_axis = normal.cross(x_axis).normalized()

        rot_mat = Matrix((
            (x_axis.x, x_axis.y, x_axis.z, 0.0),
            (y_axis.x, y_axis.y, y_axis.z, 0.0),
            (normal.x, normal.y, normal.z, 0.0),
            (0.0,      0.0,      0.0,      1.0),
        ))
        xform = rot_mat @ Matrix.Translation(-p0)

        # Switch to Object Mode to apply rigid world transforms cleanly
        bpy.ops.object.mode_set(mode="OBJECT")

        # Transform ONLY mesh_obj; any children parented under mesh_obj (such as the camera)
        # automatically follow rigidly. Unrelated meshes can also use this tool safely.
        mesh_obj.matrix_world = xform @ mesh_obj.matrix_world

        context.view_layer.update()
        self.report({"INFO"}, f"已将 '{mesh_obj.name}' 设为地面 (原点=激活顶点, Z翻转={use_flip})")
        return {"FINISHED"}


class PHOTOMATCH_OT_create_ground_plane(bpy.types.Operator):
    bl_idname = "photomatch.create_ground_plane"
    bl_label = "Create / Update Ground Plane"
    bl_description = "Add or reposition a Z=0 subdivided reference ground plane in front of the camera."
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.photomatch_settings
        cam_obj = blender_scene.get_or_create_camera(context)
        plane = blender_scene.create_or_update_ground_plane(
            context=context,
            cam_obj=cam_obj,
            size=settings.ground_plane_size,
            camera_height=settings.camera_height_m,
        )
        self.report({"INFO"}, f"Updated reference ground plane: {plane.name}")
        return {"FINISHED"}


class PHOTOMATCH_OT_clear_overlay(bpy.types.Operator):
    bl_idname = "photomatch.clear_overlay"
    bl_label = "Clear VP Overlay"
    bl_description = "Remove vanishing point and line overlay markers from the 3D Viewport."
    bl_options = {"REGISTER"}

    def execute(self, context):
        debug_overlay.clear_overlay_data()
        return {"FINISHED"}


class PHOTOMATCH_PT_panel(bpy.types.Panel):
    bl_label = "Auto PhotoMatch"
    bl_idname = "PHOTOMATCH_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PhotoMatch"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.photomatch_settings

        cam = (
            context.active_object
            if (context.active_object and context.active_object.type == "CAMERA")
            else context.scene.camera
        )
        cam_box = layout.box()
        if cam is not None:
            cam_box.label(text=f"Target Camera: {cam.name}", icon="CAMERA_DATA")
        else:
            cam_box.label(text="Target Camera: (Will create new)", icon="ADD")

        layout.prop(settings, "image_path")
        if not settings.image_path:
            bg_path, bg_name = _get_camera_bg_image_path(context)
            if bg_path:
                layout.label(text=f"自动使用相机背景: {bg_name}", icon="IMAGE_DATA")

        scene_box = layout.box()
        scene_box.label(text="Camera & Scene Setup", icon="SCENE_DATA")
        scene_box.prop(settings, "sensor_width_mm")
        scene_box.prop(settings, "match_resolution")
        scene_box.prop(settings, "attach_bg_image")
        if settings.attach_bg_image:
            scene_box.prop(settings, "bg_alpha", slider=True)
        scene_box.prop(settings, "align_viewport")
        scene_box.prop(settings, "create_ground_plane")
        if settings.create_ground_plane:
            row = scene_box.row(align=True)
            row.prop(settings, "camera_height_m")
            row.prop(settings, "ground_plane_size")
        scene_box.prop(settings, "show_vp_overlay")

        util_row = scene_box.row(align=True)
        util_row.operator("photomatch.create_ground_plane", icon="MESH_PLANE", text="Update Plane")
        util_row.operator("photomatch.clear_overlay", icon="X", text="Clear Overlay")

        g3_row = scene_box.row(align=True)
        g3_row.prop(settings, "ground_flip_z", toggle=True, icon="ORIENTATION_NORMAL")
        op_g3 = g3_row.operator("photomatch.set_ground_from_3verts", icon="GRID", text="3顶点设为地面")
        op_g3.flip_z = settings.ground_flip_z

        vp_box = layout.box()
        hdr1 = vp_box.row(align=True)
        hdr1.prop(
            settings, "expand_method1",
            text="Method 1: Vanishing Points",
            icon="TRIA_DOWN" if settings.expand_method1 else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.expand_method1:
            vp_box.prop(settings, "line_backend")
            row = vp_box.row(align=True)
            row.prop(settings, "min_line_length_ratio")
            row.prop(settings, "max_lines")
            row = vp_box.row(align=True)
            row.prop(settings, "angle_thresh_deg")
            row.prop(settings, "ransac_iterations")
            vp_box.prop(settings, "default_lens_mm")
            vp_box.operator("photomatch.solve_vp", icon="CON_CAMERASOLVER")

        sp_box = layout.box()
        hdr_sp = sp_box.row(align=True)
        hdr_sp.prop(
            settings, "expand_spirula",
            text="Method 2: Spirula Vulkan (ONNX)",
            icon="TRIA_DOWN" if settings.expand_spirula else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.expand_spirula:
            sp_box.prop(settings, "spirula_model", text="Model")
            row = sp_box.row(align=True)
            row.prop(settings, "moge_mesh_stride")
            row.prop(settings, "moge_edge_jump_ratio")
            sp_box.prop(settings, "moge_parent_to_camera")
            sp_box.operator("photomatch.solve_spirula", icon="OUTLINER_OB_MESH")

        moge_box = layout.box()
        hdr2 = moge_box.row(align=True)
        hdr2.prop(
            settings, "expand_method2",
            text="Method 3: MoGe (PyTorch)",
            icon="TRIA_DOWN" if settings.expand_method2 else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.expand_method2:
            row = moge_box.row(align=True)
            row.prop(settings, "moge_mesh_stride")
            row.prop(settings, "moge_resolution_level")
            moge_box.prop(settings, "moge_edge_jump_ratio")
            moge_box.prop(settings, "moge_parent_to_camera")
            moge_box.operator("photomatch.solve_moge", icon="OUTLINER_OB_MESH")

        status_box = layout.box()
        status_box.label(text=settings.last_status, icon="INFO")
        if settings.last_lens_mm > 0.0:
            status_box.label(
                text=f"Lens: {settings.last_lens_mm:.2f} mm  |  HFOV: {settings.last_hfov_deg:.1f}°"
            )
        if settings.last_depth_info:
            status_box.label(text=settings.last_depth_info)


CLASSES = (
    PHOTOMATCH_OT_save_prefs,
    PHOTOMATCH_AddonPreferences,
    PHOTOMATCH_Settings,
    PHOTOMATCH_OT_solve_vp,
    PHOTOMATCH_OT_solve_spirula,
    PHOTOMATCH_OT_solve_moge,
    PHOTOMATCH_OT_set_ground_from_3verts,
    PHOTOMATCH_OT_create_ground_plane,
    PHOTOMATCH_OT_clear_overlay,
    PHOTOMATCH_PT_panel,
)


def _restore_saved_config():
    try:
        addon = bpy.context.preferences.addons.get(ADDON_ID)
        if addon is None:
            return
        prefs = addon.preferences
        cfg = _load_saved_config()
        if cfg:
            if cfg.get("spirula_exe") and not prefs.spirula_exe:
                prefs.spirula_exe = str(cfg["spirula_exe"])
            if cfg.get("spirula_models_dir") and not prefs.spirula_models_dir:
                prefs.spirula_models_dir = str(cfg["spirula_models_dir"])
            if cfg.get("moge_python_path") and not prefs.moge_python_path:
                prefs.moge_python_path = str(cfg["moge_python_path"])
            if cfg.get("moge_model_preset"):
                preset = str(cfg["moge_model_preset"])
                if preset.startswith("Ruicheng/moge-2-"):
                    preset = preset.replace("Ruicheng/", "microsoft/", 1)
                valid_ids = {item[0] for item in MOGE_MODEL_ITEMS}
                if preset in valid_ids:
                    prefs.moge_model_preset = preset
            if cfg.get("moge_model_custom"):
                prefs.moge_model_custom = str(cfg["moge_model_custom"])
            if cfg.get("moge_device") in ("auto", "cuda", "mps", "cpu"):
                prefs.moge_device = cfg["moge_device"]
        elif not prefs.moge_python_path:
            detected = moge_backend._default_venv_python()
            if detected:
                prefs.moge_python_path = detected
    except Exception as exc:
        print(f"[Auto PhotoMatch] Could not restore config: {exc}")


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.photomatch_settings = bpy.props.PointerProperty(type=PHOTOMATCH_Settings)
    if hasattr(bpy.app, "timers"):
        bpy.app.timers.register(lambda: (_restore_saved_config(), None)[1], first_interval=0.1)
    else:
        _restore_saved_config()


def unregister():
    debug_overlay.remove_handler()
    if hasattr(bpy.types.Scene, "photomatch_settings"):
        del bpy.types.Scene.photomatch_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Auto PhotoMatch Blender Add-on (Vanishing Points + MoGe)."""

from __future__ import annotations

bl_info = {
    "name": "Auto PhotoMatch (VP + MoGe)",
    "author": "Auto PhotoMatch",
    "version": (1, 8, 1),
    "blender": (3, 6, 0),
    "location": "3D Viewport > Sidebar (N) > PhotoMatch",
    "description": (
        "Automatic camera PhotoMatch using Vanishing Points (OpenCV LSD/Hough or Pure Python) "
        "and MoGe monocular 3D geometry mesh + FOV inference."
    ),
    "category": "Camera",
}


def register():
    import importlib
    from . import addon_ui, blender_scene, debug_overlay, moge_backend, vp_solver

    for mod in (vp_solver, moge_backend, blender_scene, debug_overlay, addon_ui):
        importlib.reload(mod)
    addon_ui.register()


def unregister():
    from . import addon_ui

    addon_ui.unregister()


if __name__ == "__main__":
    register()

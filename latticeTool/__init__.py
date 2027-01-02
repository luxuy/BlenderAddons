bl_info = {
    "name": "latticeTool",
    "author": "Gemini",
    "version": (1, 0, 3),
    "blender": (5, 0, 0),
    "location": "UV Editor (N-Panel: UV Lattice) & View3D (N-Panel: 3D Lattice)",
    "description": "统一 2D UV Lattice 与 3D Mesh Lattice 工具集（含 GPU 只读参考线框、原位重采样、Rest Pose 无跳变逆映射绑定、使用已有 Lattice）",
    "category": "Object",
}

if "bpy" in locals():
    import importlib
    importlib.reload(uv_2d_lattice)
    importlib.reload(mesh_3d_lattice)
else:
    from . import uv_2d_lattice
    from . import mesh_3d_lattice

import bpy


def register():
    uv_2d_lattice.register()
    mesh_3d_lattice.register()


def unregister():
    mesh_3d_lattice.unregister()
    uv_2d_lattice.unregister()


if __name__ == "__main__":
    register()

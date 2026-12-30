# bld_tree_array (v2.0)

Blender 4.5+ / 5.x 插件：支持 **沿曲线种树** 与 **沿网格表面分布**，共用可扩展的 **PNG 卡片资源库**，每个网格分布物体拥有独立的 **灰度图（支持 3D 笔刷直接绘制）**、**缩放曲线** 与 **旋转曲线**。

## 主要功能

### 1. 沿曲线分布 (Curve)
- 选中曲线一键添加独立的 `Tree Array` Geometry Nodes 修改器
- 分布模式：按 **数量 (Count)** 或 **间距 (Spacing)**
- **树高度曲线面板**：独立 `Float Curve` 映射到曲线参数（`0 → 1`），内置平/渐高/渐低/拱形/波浪预设
- **多树种来源**：默认椭球/圆锥、自定义场景物体、朝向相机的 PNG Card
- 每个树种支持独立比例权重（`0.1% ~ 100%`）与随机旋转

### 2. 沿网格表面分布 (Mesh Surface) — v2.0 新增
- 选中网格物体一键添加 `Tree Array Mesh` Geometry Nodes 修改器（若网格无 UV，会自动创建 XY 平面投影 UV）
- 可同时添加 **多个分布物体**：默认椭球、圆锥、自定义场景物体、朝向相机的 PNG Card
- **独立灰度图 (Grayscale Mask)**：每个物体拥有自己的灰度图，通过 **逐点采样** 精确控制分布范围（`> 范围阈值`）与密度（灰度越高越密），即使在单个面片上也能按像素精度生效
- **灰度图 → 缩放曲线 (Scale Curve)**：每个物体独立的 `Float Curve` 将灰度值（`0 → 1`）映射到缩放范围
- **灰度图 → 旋转曲线 (Rotation Curve)**：每个物体独立的 `Float Curve` 将灰度值（`0 → 1`）映射到旋转角度（3D 物体可选 Z/X/Y 轴，Card 保持朝向相机并沿屏幕内倾角旋转）
- **3D 笔刷直接绘制灰度图**：
  - 点击 **开始 3D 笔刷绘制** 即可在 3D 视口网格表面直接绘制（自动开启临时灰度图预览，退出时自动恢复原材质）
  - 笔刷参数：**笔刷颜色（灰度值）**、**羽化值 (Feather)**、**透明度 (Opacity)**、**笔刷半径 (m)**
  - 快捷键：左键绘制、`Shift + 左键` 擦除、`[` / `]` 或 `Alt + 滚轮` 调整半径、`Esc` / 右键结束
  - 快捷操作：新建灰度图、全白、全黑、反转、打包进 `.blend`

### 3. 共享 PNG 卡片资源库 (Shared Card Library) — v2.0 新增
- 默认目录：`tree_array/assets/cards/`（可在面板中指定自定义文件夹）
- 支持递归扫描 `.png` / `.tga` / `.webp` / `.jpg` / `.jpeg`，可自行按子文件夹分类扩充树和植物
- 一键 **打开资源文件夹**、**刷新资源库**、**导入 PNG 到资源库**
- **曲线分布** 与 **网格表面分布** 共用同一套卡片资源库与材质/实例构建器

## 测试与打开
```powershell
# 运行自动化测试
blender --background --python-exit-code 1 --python "bld_tree_array/test_addon.py"
blender --background --python-exit-code 1 --python "bld_tree_array/test_mesh_scatter.py"

# 打开示例场景并加载插件
blender "bld_tree_array/demo_tree_array.blend" --python "bld_tree_array/run_in_blender.py"
```

## 安装
将 `tree_array.zip`（由 `bld_tree_array/tree_array/` 打包）在 Blender **偏好设置 → 插件** 中安装并启用，在 3D 视口按 `N` 打开 `Tree Array` 标签页即可使用。

# Isaac Sim 场景预览渲染规范

2026-10-19 用户确认采用，负责记录：Codex 场景研究会话。后续本项目的独立场景预览、布局检查和相机展示，默认使用 **重建木块材质网络并关闭 AO**，配置名 `rebuilt_wood_ao_off_preview_v1`。这是已批准的预览方法，不是待定提案。

用户确认：“很满意这个渲染方式……记录下来，之后我们就这么做……让其他的 agents 也能读到。”沿用前一条明确范围：“先不改冻结评测环境”。本规范不授权替换冻结评测或策略观测管线，也不自动修改训练数据生成管线。

## 方法与效果

这套方法保持木块原有木纹和材质输入参数，重新建立完整的 USD 材质节点网络，再将木块显式绑定到新材质；同时关闭环境光遮蔽 AO。图像直接由 Isaac Sim 渲染，不使用生成式修图、后期补光或调色。

- 关闭 AO 减轻贴桌边缘与块间缝隙的宽暗带。
- 重建材质网络后，原来同一侧面明显的分区明暗消失或显著减弱，木纹仍保留。
- 纯灰材质对照，以及原法线、几何面法线、轴向法线对照，不支持“原网格法线算错”作为主要解释。
- 原材质网络、绑定、渲染翻译或缓存的具体触发点尚未定位。不要将“效果改善”写成“已确认某张贴图错误”，也不要声称与官方渲染完全一致。

## 固定实现

权威实现是 [rebuild_preview_materials.py](../scene_inspection_20261019/rebuild_preview_materials.py) 的 `rebuild(env)`。机器可读配置和代码哈希见 [render_profile_rebuilt_v1.json](../scene_inspection_20261019/render_profile_rebuilt_v1.json)。不要用之前失败的实验脚本替代此入口。

1. 按冻结场景初始化环境。只处理 `/World/envs/env_<e>/Blocks` 内的木块，不改变桌面和机器人的材质。
2. 在 session layer 下创建匿名临时子层，新的材质位于 `/World/RebuiltWoodPreview/env_<e>/M<i>`。当前 v007 每场景 8 个木块、48 个 `UsdPreviewSurface` 材质网络；四场景共 192 个。
3. 复制每个源材质下面的完整节点网络，包括 UV 读取、颜色、粗糙度、法线纹理节点和着色器。保留节点类型、属性类型、原有输入值及纹理的色彩空间、scale/bias 等属性。
4. 对 `Sdf.AssetPath` 使用已解析的 `resolvedPath` 写入新节点，确保 USDZ 内部贴图仍能定位。将所有网络连接的源路径前缀重映射到新材质路径，使每个网络自包含。
5. 将新材质的 surface 输出连接到复制后的 `UsdPreviewSurface`。按原有效绑定映射，对 Mesh/GeomSubset 显式绑定对应新材质，使用 `strongerThanDescendants`，并用 `ComputeBoundMaterial()` 核对结果。
6. 设置 `/rtx/ambientOcclusion/enabled = false`。其他渲染、灯光、相机、场景和物理沿用冻结 v007。继续使用 RaytracedLighting/DLAA；不切换历史 PathTracing 配置。
7. 调用 `env.images(updates=64)`，让材质编译和渲染稳定。静态预览不调用 policy 或 `env.step()`；捕获前后的关节与木块状态必须逐位一致。
8. 只保留匿名层到进程结束，不保存到原资产或冻结 stage，不在仍使用物理 tensor view 时卸载该层。

保留项：木块顶点、网格法线、UV、布局和目标、相机内外参、机器人初态、灯光、控制器、接触、摩擦、物理频率及成功阈值。`rebuild()` 校验木块 Mesh 属性前后相同。本规范不采用纯灰材质作为最终预览，也不将诊断用轴向法线用于最终图像。

## 新预览的调用方式

在独立脚本中复用模块，输出到新的具名目录；不要覆盖已有证据。关键调用顺序如下，需在已启动 Isaac Sim 并初始化 `env` 后执行：

```python
import carb
import numpy as np
from rebuild_preview_materials import rebuild

env.reset(frozen_scenes)
q0, b0 = env.qpos().copy(), env.blocks().copy()
carb.settings.get_settings().set('/rtx/ambientOcclusion/enabled', False)
material_report = rebuild(env)
images = env.images(updates=64)
assert np.array_equal(q0, env.qpos())
assert np.array_equal(b0, env.blocks())
```

模块需在 Python 导入路径中，且当前实现面向 v007 的材质层级；遇到数量或路径断言失败，先检查版本和资产，不删除断言来强行运行。新场景仍须来自获准的清单/划分。

四场景既有入口是 [capture_rebuilt.py](../scene_inspection_20261019/capture_rebuilt.py)，复用 [capture_initial.py](../scene_inspection_20261019/capture_initial.py) 的冻结哈希和初态检查。其输出目录固定且使用 `exist_ok=False`，已有结果不能直接重跑覆盖。新批次应另建薄包装脚本与输出目录，复用 `rebuild(env)`，保持本次脚本与证据不变。

远端工作根目录为 `/root/autodl-tmp/tower_sim`。启动前重读共享记录并核对现场资源，使用已有 `precision_20261019/devset/isaac_run.sh` 与 `precision_20261019/isaac.lock` 串行运行。此规范不代表持续占用 GPU 或接管其他任务的授权。

## 输出与验收

- 每场景保存四路相机的原始 PNG、显示版 PNG 和场景 JSON；总览相机只作展示。
- 显示版仅将 `low`、`high` 旋转 180°，腕部图像不旋转；原始朝向保留。不得把显示版方向改变注入策略观测。
- 报告包含 `visual_profile`、`evaluation_approved=false`、AO 覆盖值、材质复制/绑定记录、脚本哈希、冻结配置/场景哈希、`physics_steps=0`、`policy_called=false` 和状态一致检查。
- 下载后核验全部文件 SHA256，检查每个场景的四路图像。进程退出 0 不能单独代表完成，必须核对 `CAPTURE_COMPLETE` 和完整报告；Isaac Kit 可能在 Python 异常后仍退出 0。
- [assemble_rebuilt_views.py](../scene_inspection_20261019/assemble_rebuilt_views.py) 是本批次的拼图入口。对照矩阵行=场景、列=相机，拼图仅排列/加标签，不改变图像色彩。
- 方法改变时新建 profile 版本与证据，不悄悄改变 `rebuilt_wood_ao_off_preview_v1` 的含义。

## 已验证的参考结果

2026-10-19，Isaac Sim 5.1/v007，标称 000046 及其 Shifted、Irregular、Combined 姿态扰动完成静态预览。Combined 仅包含冻结的姿态部分，不含质量、摩擦或灯光扰动。

- [渲染报告](../scene_inspection_20261019/results_000046_rebuilt_v1/capture_report.json)：48 个捕获文件哈希验证通过；状态逐位不变；六个冻结 v007 文件及四个场景文件哈希不变。
- 报告 SHA256：`bf4d43ae715081d307fdf9f789b0bb766cf7eb2076d2db21946420fa376c22a6`。
- [四场景四相机矩阵](../scene_inspection_20261019/results_000046_rebuilt_v1/four_scenes_four_cameras.jpg)；[显示产物哈希](../scene_inspection_20261019/results_000046_rebuilt_v1/display_manifest.json)；[查看页](../scene_inspection_20261019/viewer.html)。
- [材质方法原始对照](../scene_inspection_20261019/alignment/material_components_train000001_v2/summary.png)。原材质分量实验的完整网络重建本身已改变明暗，不能用单分量变体断言唯一根因。

已知实现陷阱：跨材质引用未复制的纹理网络曾导致木纹丢失；卸载匿名层曾使 PhysX tensor view 失效；`Sdf.AssetPath` 写入后可能自动补充 resolvedPath，应比较 authored `.path` 而非直接比较整个对象。权威脚本已采用相应处理。

## 其他 agent 接手

先读本规范、机器可读配置、`docs/COLLABORATION.md`、场景任务记录和 `PROJECT_LOG.md` 最新条目。后续获准的独立场景预览默认复用本方法，无需再次询问是否采用该外观。若任务涉及训练或正式评测，继续遵守其既有冻结与数据约束；本次预览偏好不解除这些约束。

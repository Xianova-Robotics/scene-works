# scene-works

从第一人称 EP21 托盘视频或第三人称固定机位推椅视频重建人体与交互场景，并导出 MuJoCo 回放。两条路线的入口都是 `scripts/run_reconstruction.py`。

| 样例 | 人体与场景流程 |
| --- | --- |
| EP21 托盘搬运 | 时序 HaMeR → MANO，EgoMo3R → SMPL-X，MAtCha 背景配准，人体和托盘轨迹拟合 |
| 固定机位推办公椅 | 优化版 FlowHMR → 30 Hz SMPL-H，MAtCha 大厅重建，人体与椅子资产配准 |

## 运行

在项目根目录运行。完整推理需要下表中的本地依赖。每次指定新的输出目录。

```bash
bash integrations/restore.sh
python3 scripts/run_reconstruction.py --view ego --output outputs/ep21-run-01
python3 scripts/run_reconstruction.py --view third --video "/path/to/office-chair-push-mocap-walk.mp4" --asset "/path/to/asset.zip" --output outputs/push-run-01
```

`integrations/restore.sh` 按固定提交获取 FlowHMR、EgoMo3R、MAtCha 的上游源码，并应用本项目的三个补丁。已有对应版本且补丁已应用时可以重复执行。各上游项目的依赖、模型和 GPU 环境需单独安装。原工作站从已有工作区运行时可直接使用其配好的环境。

| 本地输入或依赖 | 流程读取的位置 |
| --- | --- |
| EP21 原片与已配准的两段 MASt3R 结果 | `raw-data/Open-HumanWAM-50K/clips/02-ep21-tray-to-another-table.mp4`，`.runtime/ep21/{sfm,startsfm}/` 内的 `cameras.json`、`images/` 和 `pointmaps/`。已提交 `registration.json` 对应这组点图，迁移时需配套使用 |
| EP21 桌椅和托盘 MJCF | 仓库内的 `outputs/ep21-tray-transfer/ep21_tray_scene_mjcf.zip` |
| 推椅原片、椅子资产及相邻 mesh-creat 项目 | 默认在 `../mesh_reconstruction/mesh-creat/outputs/office-chair/`。大厅重建和回放还使用该项目的 SAM、CUDA 和 MuJoCo 环境，见 `.runtime/matcha-env.sh` |
| HaMeR、MANO 和手部检测 | `.runtime/ep10/hamer-main/`、`.runtime/ep10/hamer.ckpt`、`.runtime/WiLoR-mini/weights/`、`.runtime/handstudy/`。检测器环境由 `HAND_DETECTOR_ROOT` 指定 |
| 人体和深度模型、优化依赖 | FlowHMR、EgoMo3R、MAtCha 按各自说明安装模型。原工作区还使用 `.runtime/motion_diffusion`（c854b1d）、`.runtime/MoGe2`（0744441）、`.runtime/utils3d_moge`（3fab839）和 Isaac 的 `walk.skelanim.usd`。环境入口见 `.runtime/egoenv.sh`、`scripts/rgb_to_smplh.sh` |
| 可选的同片缓存 | 使用 `--reuse-sample` 前需提供原工作区的样例缓存，详见总入口。默认模式可重新运行 HaMeR 或 FlowHMR |

[两条流程的命令、标定假设和输出](scripts/RECONSTRUCTION.md) · [EP21 拟合说明](scripts/EP21_SMPLX.md) · [大厅重建说明](scripts/lobby/README.md)

## 推椅手部接触对比

[原始对比视频](outputs/office-chair-push-mocap-walk-flowhmr/hand_refinement_comparison.mp4) 展示 24 fps、192 帧的 SMPL-X。上下两行分别是左右手，三列依次是原始 RGB、优化前、优化后。[第 133 帧截图](outputs/office-chair-push-mocap-walk-flowhmr/hand_comparison_5_54s.jpg) 可直接在网页上查看。

- [动作与渲染结果](outputs/office-chair-push-mocap-walk-flowhmr/) 包含 24 fps SMPL-X 相机系优化前后动作、全身叠加视频，以及同片后续导出的两份 30 Hz SMPL-H 动作。
- [历史手部拟合与渲染数据](.runtime/chair-hand-fit/) 包含拟合和渲染代码、优化前后逐帧顶点、椅子网格及其 192 帧变换、接触锚点、手部观测和误差指标。`vertices_before.npy` 来自原 FlowHMR 输出的 `smplx_camera_vertices.npy`。`metrics.json` 中有效手椅锚点距离中位数从 85.16 mm 降到 0.65 mm，该指标衡量指定锚点的贴合程度。
- [打包的同片接触观测](inputs/office-chair-lobby/push-hand-contact.npz) 带有源视频摘要和帧率。
- 第三人称总入口生成 30 Hz SMPL-H 的 MuJoCo 回放。上述 24 fps 对比使用源场景中的椅子和手部接触约束，作为独立的历史结果保留。总入口的资产配准之后仍可能出现局部手椅穿模。

要重渲染对比视频，使用带 CUDA、PyTorch3D、OpenCV、NumPy 1.x 和 FFmpeg 的环境，另行准备 SMPL-X 模型文件 `.runtime/motion_diffusion/data/smpl_data/smplx/SMPLX_NEUTRAL.npz`。下列命令会写入样例目录中的对比视频、优化后全身叠加视频和第 133 帧截图。请在副本中运行以保留归档。

```bash
CHAIR_PUSH_VIDEO="/path/to/office-chair-push-mocap-walk.mp4" python .runtime/chair-hand-fit/review.py
```

对比视频原文件的 SHA-256 为 `31acad6b383c0da6d09cf5bb1c6e9b000f753873ec9e1baffaf76f8da77a8418`。[本次提交的逐文件清单](FILES.txt)

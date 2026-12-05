# RGB 交互重建与 MuJoCo 回放

在项目根目录调用总入口，两个样例的默认视频和资产已配置。输出路径应为新的目录。

```bash
python3 scripts/run_reconstruction.py --view ego --output outputs/ep21-run-01
python3 scripts/run_reconstruction.py --view third --output outputs/push-run-01
```

`--video PATH --asset ZIP` 可以显式传入原片和资产。第一人称适配 EP21 和已配准的餐厅、托盘 MJCF 包，第三人称适配现有固定大厅机位和办公椅 MJCF 包。两条命令使用各模型已有的本机环境。`MATCHA_GPU` 控制 MAtCha 的计算卡。`CUDA_VISIBLE_DEVICES` 可控制 FlowHMR 的计算卡。

### 第一人称

1. 从原片检测双手，运行时序 HaMeR。相机内参、左右手、原始帧号和有效标记随 MANO 一起保存。
2. 复用该片已登记的 MASt3R 相机和点图，对 12 个工作区关键视角运行 MAtCha 图表对齐。在餐厅米制坐标中融合多个视角均支持的静态背景面片，避开手、前景交互区和地面。已有餐厅资产提供桌子、托盘、餐架和碰撞几何。
3. 读取 EP21 的三个 EgoMo3R 第四阶段窗口。若缺少窗口结果，或传入 `--refit-ego-prior`，总入口会从原片重新准备三个窗口，在本次输出目录内完成每窗四阶段的优化。在头戴相机和房间坐标中，把本次 HaMeR 手部观测用于身体、抓握目标和托盘轨迹的拟合，再优化手腕与手指。检测中断时对位置或观测射线做线性插值，对旋转做球面插值。最终动作的 `hand_observed` 保留原始观测标记。
4. 保存 `replay/smplx_room.pth`、米制网格及托盘动作 `replay/motion.npz`，用 MuJoCo 渲染全身和手部近景。EP21 的桌面对应点、桌高和抓放时段仍属于样例标定。

### 第三人称

1. 大厅重建入口接收原片和椅子资产，利用背景、深度辅助视角、MASt3R、MAtCha 和网格提取生成静态场景。大厅包使用原资产的关节、碰撞体、纹理和质量。
2. 优化后的 FlowHMR 从保留人物的同一原片恢复 30 Hz SMPL-H、手部接触观测和椅子表面。总入口按时间覆盖检查 24 fps 原片和 30 Hz 动作。
3. 按原视频的投影把人体刚性配准到大厅相机，利用足底支撑估计全段尺度。将原椅子资产在地面内平移和旋转，拟合多帧观测轮廓及有效的手部接触锚点。保存 `replay/smplh_room.npz` 和 `replay/motion.npz`。重算人体时使用 `body_scale * SMPLMesh(poses, trans, betas)`，输出坐标为米，Z 轴向上。
4. MuJoCo 更新人体网格、椅子自由关节和万向轮。椅子轨迹由视觉拟合驱动，轮轴与滚动角根据底座运动和无滑动假设计算。手部施力与接触动力学需要独立实验。

### 查看结果

直接打开 `replay/` 中的 MP4。在有显示器的环境可以运行交互式回放，整个 `replay/` 目录可以一起复制。

```bash
/home/wuzihan/mesh_reconstruction/mesh-creat/.venv-mujoco-preview/bin/python outputs/push-run-01/replay/replay.py
/home/wuzihan/mesh_reconstruction/mesh-creat/.venv-mujoco-preview/bin/python outputs/ep21-run-01/replay/replay.py
```

`manifest.json` 记录输入摘要、路径和阶段状态，`logs/` 是本次运行日志。`replay/verification.json` 记录 MuJoCo 加载、动作采样、完整视频解码和时长检查。推椅子的 `replay/registration.json` 给出人体投影、椅子轮廓和接触拟合残差，EP21 的腕部误差在 `logs/smplx_and_replay.log`。

两个原始样例也支持 `--reuse-sample`。第一人称可以复用已整理的 HaMeR 结果，第三人称可以复用同一原片的 MAtCha 大厅和 FlowHMR 结果。总入口会校验输入文件摘要，重新做后续拟合、装配和回放验证。

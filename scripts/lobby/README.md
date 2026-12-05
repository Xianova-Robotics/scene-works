# 固定机位大厅重建

本目录对应 Newman Lobby 推椅视频。标定、可见地板轮廓、垃圾袋架的分割提示和建筑碰撞体取自这套机位。输入需为同一构图的 16:9 视频，人物从左向右移动，前后段分别露出右、左半幅背景。其他场景需要重新标定和标注。

从工作区根目录执行以下命令。最后一个参数为本次运行创建的目录。

```bash
chair_dir=/home/wuzihan/mesh_reconstruction/mesh-creat/outputs/office-chair
MATCHA_GPU=6 bash scripts/lobby/run.sh \
    "$chair_dir/office-chair-push-real-lobby.mp4" \
    "$chair_dir/asset.zip" \
    "outputs/lobby-real-run-02"
```

- `prepare.py` 检查背景特征漂移，合成无移动前景的图像，把单目逆深度拟合到地面，并生成中心视图及八个辅助视角。辅助视角使用同一份深度估计。
- `run.sh` 依次调用 MASt3R、MAtCha 图表对齐、高斯优化和四面体网格提取。各阶段日志在输出目录的 `logs/`。
- `bin_asset.py` 分割并重建垃圾袋架。`assemble.py` 调用 `bin_fit.py` 和 `surface.py`，将物体、静态表面及碰撞体配准到同一坐标系，然后从输入 ZIP 引入椅子并导出 `lobby_mjcf.zip`。解压后可用 MuJoCo 打开 `scene.xml`。
- `render.py` 从 ZIP 重新加载场景，检查脚轮与地面接触，录制漫游和施力推椅测试，生成 `test_walkthrough.mp4`。也可在 MuJoCo 环境中用 `render.py SCENE.zip OUTPUT.mp4 --mode tour` 或 `--mode push` 单独录制。

几何回归测试可用 MAtCha 环境运行。

```bash
source .runtime/matcha-env.sh
python scripts/lobby/test_geometry.py
```

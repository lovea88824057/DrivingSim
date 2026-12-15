# 场景编辑、孪生数据和质量检查

## 直接查看本机样例

用浏览器打开 `D:\Git\DrivingSim\runs\scene_lab\index.html`。页面按相同的帧号和相机 ID 并排显示左右两组无损 PNG。保留旁边的数据文件夹。选择“原始重建”对照“复制并制动”，观察左侧原车和前方复制车同时存在。切换到“日志相机”对照“原始重建”，可以单独观察重建损失。

白车边缘的单独诊断在 `runs/scene_lab/quality/index.html`。这两份结果在本机运行目录中，Git 仅保存工具和配置。

## 独立运行

在 WSL 进入 `/mnt/d/Git/DrivingSim`。以下命令使用配置中的 `sg_python`，只需要 Street Gaussians 环境、已有场景和本仓库。视频预览还需 `imageio-ffmpeg`，可将配置中的 `video` 改为 false。示例使用本机已训练的 Waymo 002 第 30000 次迭代模型，无需规划器。

```bash
cd /mnt/d/Git/DrivingSim
# 交互式编辑，等待出现本地地址后打开 http://127.0.0.1:18786/
bash scripts/studio.sh
# 结束编辑用 Ctrl+C。批量运行可以独立启动
bash scripts/generate.sh examples/twins.json
```

编辑器支持复制、移动、移除、匀速、制动和换道，滑动时间条后渲染该帧。选 4 号车、复制、前方 18 m、左侧 0 m，设置第 1 秒开始以 −3 m/s² 制动 1.5 秒。点击导出会生成原始重建和编辑场景两组各 31 帧的三路数据。前台服务独占一个渲染子进程，导出期间请求顺序执行。仅监听本机，关闭标签页不会终止进程。

### 在 Python 中控制

使用已安装的 `drivingsim`，或者从本仓库运行下列代码。

```python
from tempfile import TemporaryDirectory
from drivingsim import SceneEditor, settings

with TemporaryDirectory() as tmp, SceneEditor(settings("waymo002.json"), tmp) as scene:
    car = scene.clone_agent(4, forward=18, left=0, track_id=1004)
    car.brake(start=1, acceleration=-3, duration=1.5)
    print(scene.view_report(20))
    scene.export("runs/my_clip", frames=31, cameras=[0, 1, 2], video=True)
    scene.clear()
    scene.move_agent(4, forward=18, left=3.5).change_lane(start=0.25, left=0, duration=2.5)
    packet = scene.render(35)
```

`scene.remove_agent(4)` 隐藏该实例。`scene.clear()` 恢复原场景。多个已有车辆可在同一回合编辑，复制车与原车共享只读高斯张量并使用独立的场景图节点和运动状态。轨迹必须在源资产有效帧内。以上操作不会保存回原始模型。默认不修改颜色，高斯资产原有的视角和时间相关外观仍起作用。

默认使用自车日志轨迹。`scene.render(index, ego_pose=...)` 可提供自定义的 4×4 自车到世界变换。`scene.export(..., ego_poses=...)` 可传与帧数相同的序列。目标车初始纵向距离以原始日志的起点为基准，正前方为正，横向左正右负。沿日志道路弧长前进。车速单位 m/s，时间单位秒。自车位置和前视相机光心有偏移，18 m 初始纵距对应的光心到车辆中心距离约 16.49 m。

### 批量生成

[twins.json](../examples/twins.json) 适合先跑一个小批次。通过 `variants` 指定多种编辑，或使用以下可独立保存的网格配置。相机 0 必须排第一，1 和 2 分别为左前和右前。

```json
{
  "frames": 21,
  "cameras": [0],
  "grids": [{
    "name": "brake",
    "edit": {"op":"clone","source_id":4},
    "values": {"forward":[15,18], "speed":[14,16], "braking":[-2,-4]},
    "start_s": 1,
    "duration_s": 1
  }]
}
```

生成器包含无编辑对照组。它检查实际采样帧中自车或编辑车与其他已建模车辆的二维有向框重叠，并拒绝超出道路参考线、超出重建时间的样本。可在顶层添加 `max_view_gap_deg`，按每个采样时刻的前视三维视线角差筛选。被拒绝的候选和原因在 `batch.json`。检查只覆盖采样时刻与已建模车辆，无法排除道路边界、静态障碍、遮挡或帧间碰撞问题。

## 输出数据含义

| 文件 | 说明 |
|---|---|
| `recipe.json`、`batch.json` | 输入参数、通过与拒绝的候选、各帧视角检查 |
| `base/log/` | 日志相机图缩放到训练画幅，便于与重建对照 |
| `base/`、各变体目录 | 无损 PNG，文件名为采样序号和相机 ID，800 × 533 |
| `manifest.json` | 日志与源帧号、时间戳、相机及车体标定、场景图实例 ID、车辆世界位姿、源资产尺寸和编辑参数 |
| `front.mp4` | 前视预览，H.264，4:2:0，底部补一行至 534 像素。训练读取 PNG |
| `index.html` | 浏览器本地回放。左右分别选择对照组、查看组，支持相机切换、局部放大和逐帧回放 |

`world_from_actor` 与 `actor_ids` 顺序对应，采用前视时刻。各相机按各自时间渲染，`camera_times`、`camera_from_world`、`intrinsics` 和 `projection_mat` 按 `cameras` 顺序排列。后者将虚拟 LiDAR 齐次点投到像面。资产列表包含源车，复制车通过 `edits[].source_id` 关联其几何尺寸。场景图中存在的车可能被遮挡。当前输出不包含像素分割、可见框或规划真值，自车沿日志的动作也不能直接视为对新车作出的正确反应。

## 002 白车画质实验

```bash
cd /mnt/d/Git/DrivingSim
export PYTHONPATH="$PWD" LD_LIBRARY_PATH=/usr/lib/wsl/lib
~/miniconda3/envs/sg/bin/python examples/edge_check.py --out runs/edge-new \
  --reference ~/sg_run/output/waymo_full_exp/waymo_train_002_12gb/train/ours_30000
```

`--previous` 可传历史 672 × 384 脚本 PNG 检查复现。实验使用相同的前视镜头、时间戳和第 4 号车辆。在首帧把源车原位姿写回，像素最大差为 0。用原脚本把车移到 18 m 后也精确复现了历史 PNG。对照训练视角的 7 帧未编辑图，当前桥接与已保存的 Street Gaussians 评估图单通道最大差为 2/255。

只横向移动已能看见轮廓异常，移近后更加明显。第 20 帧前视相机相对车尾的水平观测角约从 −9.60° 变到 −0.20°。日志期间该车前视几何角度约为 −10.70° 到 −2.22°，最近距离约 22.48 m。编辑后相机距车约 16.49 m。固定车中心，仅转动车身以接近原观测方向，边缘有改善。此项是诊断对照，导出的正式样本不会自动转向来隐藏伪影。

这支持视角变化和过近观察是重要因素。角度统计未计遮挡、其他相机可见度和每个高斯的训练贡献。没有对应编辑后场景的实拍真值，无法归因到某个具体高斯或断定为渲染库缺陷。优先使用相近观测方向、距离和有清晰轮廓的源资产，暴露区域不足时考虑补充多视角观测和重新优化车辆资产。

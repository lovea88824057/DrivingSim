# StreetForward 接入指南

[返回整体架构](../README.md#整体架构) · [论文](https://arxiv.org/abs/2603.19552) · [官方代码](https://github.com/yuzhongruicn/streetforward/tree/08902c6dc0c84abd4a7e5e72913719b8ccbb1395) · [权重申请](https://huggingface.co/yzrcnnnn/streetforward)

**想精确控制哪一辆车刹车、换道或响应自车，继续用 Street Gaussians。想从一段前视视频得到可重复查询的场景，使用 StreetForward 分支。** 两者可以串联。先用 SceneEditor 设计事件，Data Generator 输出带时间戳的片段，再将原版和编辑版分别交给 StreetForward。编辑器和批量生成器都可独立运行。

## 两条输入路径

论文中的单目模型使用 DINOv2 图像特征和时序注意力估计相机、深度与双向运动，并解码静态和动态高斯。DrivingSim 将一次重建与多次渲染分开，支持换相机位置、插值和前视规划。模型接收 RGB 和相对秒数。日志外参用于把仿真位姿的米制变化映射到重建坐标，未作为真实相机位姿注入网络。

| 命令 | 场景几何来源 | 可验证的能力 |
| --- | --- | --- |
| `prepare` | 不构建几何 | 官方读图、前视筛选、缩放、时间戳和标定 |
| `render-check` | 本地 Waymo LiDAR 深度反投影，缓存标记 `lidar_renderer_check` | 官方 GaussianRenderer、gsplat CUDA、时间插值、位姿变化、缓存重载和 SimWAM 接口 |
| `infer` | 官方模型从前视 RGB 序列预测，缓存标记 `streetforward` | 正式前馈重建。需有权下载的 checkpoint，本机尚未验证 |
| `render` / `simwam` | 读取上述任一缓存 | 保留来源标签，前者导出视角，后者执行单前视自车回放 |

诊断场景把首帧 45 m 以外的点作为静态背景，近处点按帧进入时序分支，给定零速度。45 m 是测试用分界，不能用于识别运动目标。黑色缺口通常来自稀疏深度没有覆盖的区域。该输出只验证软件链路，无法衡量网络的运动估计、画质或规划性能。

## WSL 实测记录

本机结果在 `runs/check_1217_222035/`，该目录被 Git 忽略。测试硬件与复现命令见下文。

| 操作 | 验证结果 | 相对路径 |
| --- | --- | --- |
| Scene Editor | HTTP 预览返回 200，复制 track 4 到 1000，输出 800×533 | `studio.log` |
| Data Generator | 基线、同车道、移车、复制制动、切入共 5 组，每组 31 帧，三路相机 | `twins/index.html` |
| DrivingEnv | 前车制动，SparseDrive 与 SimWAM 各 9 帧，初始 RGB 平均绝对差为 0 | `pair/index.html` |
| StreetForward 预处理 | 原始 Waymo、生成器日志与复制制动片段分别读入 4 帧 | `forward_base/inputs.json`、`forward_edit/inputs.json` |
| 渲染诊断 | 4 帧插值至 7 帧，首帧重载最大 RGB 差为 0 | `sf_check/index.html` |
| 相机位移 | 逐帧验证相机局部横移 +0.5 m，7 帧的图像均变化 | `sf_shift/index.html` |
| SimWAM 诊断回放 | 使用真实规划权重，3 步约 1.5 s。两次执行的位姿记录一致 | `sf_replay/index.html` |

最后三项共用同一类 LiDAR 诊断几何。两种位姿下的首帧图像完全相同，第 1、2、3 步的 RGB 平均绝对差分别为 6.73、10.75、15.07（0–255）。这能确认重新取图，不代表规划更好。详细核对值见 `sf_audit.json`。正式模型的推理、画质和显存仍待权重授权后验证。

## 本机运行

WSL Ubuntu 24.04，RTX 4070 Ti 12 GB。以下命令都从仓库根目录执行。每次运行请指定新输出目录，省略 `--out` 则创建带时间戳的目录。

```bash
cd /mnt/d/Git/DrivingSim
# 读取原始 Waymo 002 的帧 118、123、128、133。相邻帧约 0.5 s。
bash scripts/streetforward.sh prepare --start 118 --count 4 --stride 5
# 或用生成器已有的片段，start 是片段内从 0 开始的索引
bash scripts/streetforward.sh prepare --source runs/scene_lab/base --log
bash scripts/streetforward.sh prepare --source runs/scene_lab/clone_brake

# 只在已知可信的本地预处理文件上使用，lidar_depth/*.npy 内含 pickle
bash scripts/streetforward.sh render-check --trust-local-depth --stride 5 --between 1 --out runs/sf_check
bash scripts/streetforward.sh render --cache runs/sf_check/cache --right-m 0.5 --between 1 --out runs/sf_shift
bash scripts/streetforward.sh simwam --cache runs/sf_check/cache --out runs/sf_policy
```

在 Windows 打开输出目录中的 `index.html`。渲染页面可切换 RGB 和透明度，插值时左侧保留上一输入帧。SimWAM 回放页两侧在同一时刻使用同一场景缓存，左边为日志位姿，右边为模型执行位姿。下方显示相对于当帧日志车体坐标系的纵向和横向位移。

- 默认原始源为 `~/sg_run/data/waymo/training/002`，需要 images、ego_pose、intrinsics、extrinsics 与 timestamps.json。仅诊断还需要 lidar_depth。默认从帧 118 开始，取 4 帧，步长 1。
- 生成器目录需要 manifest.json 和前视 PNG。默认读取渲染图，加 `--log` 读取 base/log 原始图。用 `--source` 指定 base、clone_brake 等单个目录。诊断命令仅支持原始 Waymo。
- `--resize H W` 默认 336 504，两个维度均须为 14 的倍数。`--between 1` 每两帧加一帧，只影响导出视频帧序列，规划仍在原始采样时刻执行。`--right-m` 为沿相机局部右轴平移的米数，负数表示左移。
- `cache/scene.safetensors` 保存渲染所需的高斯、相机和时间戳，`cache/scene.json` 保存来源、坐标和尺度。`verification.json` 记录首帧重载误差。渲染目录还含 PNG、透明度图、深度 NPY 和 `views.json`。深度为场景单位。`rollout.json` 记录每步自车位姿、速度、相对日志偏移及规划点。

## 获得授权后正式重建

在 [模型页](https://huggingface.co/yzrcnnnn/streetforward) 申请访问。把官方的 `config.json` 和 `model.safetensors` 放在同一个目录，保持文件名。默认目录为 `D:\Git\streetforward\ckpts\streetforward`。也可以用 `--checkpoint` 或 `SF_CHECKPOINT` 指向其他本地目录。不要把登录令牌写进仓库。

```bash
cd /mnt/d/Git/DrivingSim
export SF_CHECKPOINT=/mnt/d/Git/streetforward/ckpts/streetforward
bash scripts/streetforward.sh infer --count 4 --stride 5 --between 1 --out runs/sf_model
bash scripts/streetforward.sh render --cache runs/sf_model/cache --right-m 0.5 --out runs/sf_model_right
bash scripts/streetforward.sh simwam --cache runs/sf_model/cache --out runs/sf_model_policy
```

加载使用 `strict=True`，动态阈值默认 0.01，与该版本官方 infer.py 一致。缺权重会明确退出。首次验证建议从 4 帧开始，记录耗时、显存、动态分支输出和重载误差后再扩展长度。本机尚未实测预训练模型的显存上限。正式推理无需 LiDAR、Street Gaussians 的 pt 或额外训练。

## 缓存与回放

```mermaid
sequenceDiagram
    participant I as Waymo 或生成器片段
    participant M as StreetForward
    participant C as 场景缓存
    participant E as StreetForwardReplay
    participant P as SimWAM
    participant R as 官方渲染器
    I->>M: 前视 RGB 序列和相对时间
    M->>C: 预测相机和静态、动态高斯
    Note over M,C: 正式重建需授权。诊断命令从 LiDAR 独立构建缓存
    C->>E: 读入缓存，初始化自车
    E->>R: 初始相机与时间
    R-->>E: 首帧
    loop 到最后一个采样时刻
        E->>P: 前视图与自车状态
        P-->>E: 前向、左向为正的轨迹点
        E->>E: 运动学控制器推进到下一帧
        E->>R: 对应时刻的相机位姿叠加自车变化
        R-->>E: 新视角图像
    end
```

- [inputs.py](../drivingsim/forward/inputs.py) 用相邻帧相机平移长度比的中位数估计每米场景单位。按相机外参计算自车姿态变化，保留相机安装位置带来的转弯偏移。全程静止或缺少可靠尺度时拒绝米制位移。单一尺度无法校正单目漂移。
- [backend.py](../drivingsim/forward/backend.py) 调用官方 infer、相机插值与 render，单帧查询限制在片段时间范围内。缓存回放只加载渲染数据，不重新加载 Transformer。
- [replay.py](../drivingsim/forward/replay.py) 与 DrivingEnv 复用 Observation 和 advance_ego。每次用轨迹前 6 点作跟踪参考，点间隔 0.5 秒，控制时长取相邻源帧时间差。初始速度由首段日志位移估计，初始加速度置零，沿用直行指令。前视图整幅缩放至 672×384 后送入 SimWAM。
- 这是一段已知时间窗内的离线场景回放，建图可看到后续源帧。自车会改变下一帧视角，其他车辆仍沿重建运动演化。没有跟踪 ID、反应式车辆、碰撞真值或多相机输入，因此双模型训练、风险评价仍走原有 DrivingEnv。

## 环境与复现

[启动脚本](../scripts/streetforward.sh) 默认使用相邻的 `../streetforward` 和 [waymo002.json](../waymo002.json) 中的 sg_python，simwam 子命令改用 simwam_python。可设置 SF_ROOT、SF_PYTHON、SF_DEPS、CUDA_HOME 和 DRIVINGSIM_CONFIG。首次编译 gsplat 可能耗时数分钟，两个环境的编译缓存按 Python 配置项分开。

本机沿用 PyTorch 2.7.1+cu126、CUDA 12.6，gsplat 1.5.3 单独装在 `~/drivingsim_sf/deps`。在已有同等依赖的 sg 环境重装这一项可使用以下命令。新机器建议按官方 requirements.txt 建立独立环境，包含完整 DINOv2 源码、safetensors、SciPy 和 CUDA 编译工具。上游测试版本为 PyTorch 2.9.1+cu128。

```bash
~/miniconda3/envs/sg/bin/python -m pip install --no-deps --target ~/drivingsim_sf/deps gsplat==1.5.3
~/miniconda3/envs/sg/bin/python -m unittest discover -s tests
```

仅操作旧模块时不需要 StreetForward 依赖。外部代码、模型和数据集各受其原有许可约束。

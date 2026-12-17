# DrivingSim

DrivingSim 提供三个独立入口和两种场景后端。Waymo 002 的车辆编辑、孪生数据生产和双模型闭环默认使用 **Street Gaussians**。新增 **[StreetForward](docs/streetforward.md)** 分支，用于从单目前视序列重建、缓存场景和查询新时刻或新位姿。默认保留车辆原色。旧实验回放中的红色 SUV 属于历史配置。

| 独立模块 | 用途 | WSL 仓库根目录运行 |
| --- | --- | --- |
| [SceneEditor](drivingsim/editor.py) | 选择车辆，复制、移动、移除、制动或换道 | `bash scripts/studio.sh` |
| [Data Generator](drivingsim/generator.py) | 从 JSON 批量生产配对图像、相机标定、车辆位姿和对比回放 | `bash scripts/generate.sh examples/twins.json` |
| [DrivingEnv](drivingsim/env.py) | 规划模型闭环评估和训练采样 | `bash scripts/compare.sh` 或 `bash scripts/train.sh sparsedrive --smoke` |

前两个模块只加载已有 3DGS 场景，默认回放日志自车轨迹。使用方法、输出格式、质量筛选和画质诊断见 [场景实验室指南](docs/scene_lab.md)。本机五组样例打开 `runs/scene_lab/index.html`，白车边缘对照打开 `runs/scene_lab/quality/index.html`。

## 整体架构

第一张图按使用目的选入口。原有三个入口共享 [SceneSession](drivingsim/session.py) 的日志、道路参考线和常驻渲染器。StreetForward 接在数据生成与自车回放两处，单独运行时不需要启动编辑器，也不需要加载 Street Gaussians 的场景权重。

```mermaid
flowchart TB
    subgraph Entrances["三个独立入口"]
        UI["Scene Editor · 交互预览"]
        D["Data Generator · 批量生成"]
        L["Closed-loop Simulator · 规划与执行"]
    end
    UI --> E["SceneEditor · 车辆编辑"]
    D --> E
    E --> S["SceneSession · 日志与道路"]
    L --> ENV["DrivingEnv · 自车与其他车辆"]
    ENV --> S
    S <--> G["Street Gaussians · 逐场景优化与多相机渲染"]
    E --> F["配对片段 · PNG 与标定"]
    F --> C["前视序列与时间戳"]
    W["原始 Waymo 日志"] --> C
    C --> M["StreetForward · 前馈重建，需授权权重"]
    M --> K["静态与动态高斯缓存"]
    K --> R["StreetForward 官方渲染器"]
    R --> O["时空插值 · RGB / 深度 / 透明度"]
    L --> Q["StreetForwardReplay · 单前视自车"]
    Q <-->|相机位姿与图像| R
    H["仅诊断 · 本机 LiDAR 几何"] -.-> K
```

| 任务 | Street Gaussians | StreetForward |
| --- | --- | --- |
| 场景来源 | 已训练的 Waymo 002 场景与车辆轨迹 | 原始前视序列或生成器导出的片段。官方前馈推理需授权权重 |
| 车辆复制、换道与响应 | 按 track ID 操作，默认保留原色 | 可读取上游编辑后的图像。没有可直接操控的车辆 ID |
| 数据生成 | 三路相机、日志和编辑版本配对 | 单前视渲染、时间插值与相机横移。支持缓存重载 |
| 规划与训练 | SparseDrive、SimWAM 双模型对比及训练采样 | SimWAM 单前视回放接口。暂不提供碰撞奖励、训练或 SparseDrive 多相机输入 |

**验证范围**　WSL 已通过三个原有模块的实测。StreetForward 已用 Waymo 002 的真实 RGB 和 LiDAR 几何验证官方渲染器及缓存。真实 SimWAM 已用该诊断缓存完成 3 步自车回放。预训练重建仍待 [Hugging Face 授权](https://huggingface.co/yzrcnnnn/streetforward)。[复现命令和结果说明](docs/streetforward.md) 区分两种缓存来源。

**共享仿真环境 + 独立模型适配器 + 模型侧训练器**。下图按代码归属展示各模块的分工。两条模型分支每次只启用一条，做对比时依次运行。要看一个回合里各模块的调用顺序，见[闭环数据流](#闭环数据流)。

```mermaid
flowchart TB
    subgraph Models["模型与强化学习"]
        RL1["GRPO + LoRA"] -->|更新规划头| SD["SparseDrive"]
        RL2["GRPO + Action Head"] -->|更新纵向偏置| SW["SimWAM"]
    end

    subgraph DS["DrivingSim · 独立仿真平台"]
        A["模型适配器<br/>policies/"]
        E["DrivingEnv<br/>reset / step / rollout"]
        B["自车运动学模型"]
        C["脚本前车或规则后车"]
        R["回合指标与回报"]
        V["配对检查与可视化"]
        A -->|自车系轨迹| E
        E -->|Observation| A
        E --> B
        E --> C
        E -->|回合记录| R
        R -->|评估指标| V
    end

    subgraph GS["Street Gaussians"]
        G["Waymo 002 动态场景"] --> I["新位姿多相机渲染"]
    end

    subgraph SF["StreetForward · 单前视分支"]
        F["前馈重建或诊断缓存"] --> H["时空渲染"]
        H <-->|前视图与新位姿| Q["StreetForwardReplay"]
    end

    SW <-->|前视适配器| Q
    Q <-->|计划与位姿| B
    SD <--> A
    SW <--> A
    B -->|自车位姿| G
    C -->|目标车位姿| G
    I -->|图像与标定| E
    R -.->|分组采样| RL1
    R -.->|分组采样| RL2
```

第二张图中，虚线表示训练时回传给当前训练器的回合指标。Street Gaussians 使用独立渲染子进程。StreetForward 先离线保存缓存，再在 SimWAM 进程中加载渲染器。两条路径共用自车控制和观测类型，只有 DrivingEnv 路径接入车辆响应和训练回报。

| 想改什么 | 从哪里入手 |
| --- | --- |
| 模型输入、输出和坐标转换 | [SparseDrive 适配器](drivingsim/policies/sparsedrive.py) 或 [SimWAM 适配器](drivingsim/policies/simwam.py) |
| 自车如何执行轨迹、其他车如何响应 | [自车控制](drivingsim/geometry.py)、[脚本车辆](drivingsim/actors.py)、[响应规则](drivingsim/traffic.py) |
| 奖励、采样和权重更新 | [公共回报](drivingsim/rewards.py)、[分组采样](drivingsim/training.py)、[模型侧训练入口](#模型侧训练入口) |

## 快速体验 StreetForward

```bash
cd /mnt/d/Git/DrivingSim
bash scripts/streetforward.sh prepare
# 仅在本机可信的 Waymo 预处理数据上运行，输出目录须为新目录
bash scripts/streetforward.sh render-check --trust-local-depth --stride 5 --between 1 --out runs/sf_demo
bash scripts/streetforward.sh render --cache runs/sf_demo/cache --right-m 0.5 --out runs/sf_right
bash scripts/streetforward.sh simwam --cache runs/sf_demo/cache --out runs/sf_simwam
```

打开 `runs/sf_demo/index.html` 对照输入和渲染帧。上面使用的是渲染器诊断数据，不能据此评价重建画质或模型驾驶能力。正式重建使用 [infer 命令](docs/streetforward.md)。

## 先看本机结果

Windows 下用 Edge 或 Chrome 打开 `D:\Git\DrivingSim\runs\waymo002\comparison.html`。这是离线文件，帧和图表已经内嵌。运行结果不进 Git。预览和实测统计见 [Waymo 002 实验记录](docs/waymo002.md)。

- 右上选择两模型基线、两模型训练后，或任一模型训练前后。青色和橙色始终对应左、右实验。
- 选“前车制动”，拖到 0 秒核对相同初始画面，再到 3 秒观察右偏与跟车风险。滑动叠图可比较路沿和 SUV 在视野中的位置。
- “已执行”用日志路径为参考，“当前预测”以各自当前车头为前方，两图坐标系不同。选“后车跟随”和“双车位置”观察后车响应，前视相机看不到后方。
- 空格播放，方向键逐帧，数字键切场景。点状态曲线可以跳转。“评估结果”查看整回合统计，右上导出当前组合的逐帧 CSV。

## 在这台机器重跑

WSL Ubuntu 24.04，两套模型环境已经可编辑安装。脚本会进入仓库根目录，设置 WSL 的 CUDA 动态库路径。请使用新的输出目录以保护已有实验。

```bash
cd /mnt/d/Git/DrivingSim
# 只做同场景对比，去掉 --cases 参数则运行全部 5 组
bash scripts/compare.sh --cases lead_brake cutin

# 一键执行基线、两种短训练、重新加载参数、复评、合并报告
bash scripts/experiment.sh --smoke --cases lead_brake

# 单独启动任一模型的训练入口
bash scripts/train.sh sparsedrive --smoke
bash scripts/train.sh simwam --smoke
```

每条命令的输出都在 `runs/` 下的独立时间戳目录，末尾会打印位置。可用 `RUN_DIR=runs/try01` 指定目录。`experiment.sh` 的合并回放在该目录的 `base/comparison.html`。`--cases` 只选评估场景。`--smoke` 需要放在最前，每模型用 21 m 前车制动采样两回合，更新一组参数。去掉它将运行 [config.py](drivingsim/config.py) 的 4 组训练条件，每组 6 回合，当前验证范围为短训练。

已有训练文件可直接复评。用最后一条命令重建当前合并报告只读原有回合记录和图片，无需启动模型。

```bash
cd /mnt/d/Git/DrivingSim
RUN_DIR=runs/retest bash scripts/compare.sh \
  --sparsedrive-patch runs/train_sparse/adapter.pt \
  --simwam-patch runs/train_simwam/longitudinal.pt

~/sparsedrive_bridge/venv/bin/python -m drivingsim report \
  --out runs/waymo002 --after runs/patch_pair
```

`--out` 是第一组结果目录，`--after` 是第二组。两组须包含相同的评估场景。每组都有各模型的 `metrics.json`、各场景的 `episode.json` 和前视 PNG，以及公共的 `audit.json`、`timeline.csv` 和 `index.html`。合并报告写入第一组目录。重建报告会刷新 HTML、审计和 CSV。

## 训练项目如何引用

两个模型共享同一份源码。移动仓库或新建环境时重新可编辑安装，两边无需同步复制文件。

```bash
cd /mnt/d/Git/DrivingSim
bash scripts/install.sh
# 若只装一个环境，在所需环境中执行
python -m pip install -e /mnt/d/Git/DrivingSim --no-build-isolation --no-deps
```

以下代码在 SparseDrive 的 Python 中可直接运行。换成 SimWAM 时切换到它的 Python，将适配器导入改为 `from drivingsim.policies.simwam import SimWAM as Adapter`。命令行示例见 [examples/sample.py](examples/sample.py)。

```python
from tempfile import TemporaryDirectory
from drivingsim import DrivingEnv, settings, scenario
from drivingsim.policies.sparsedrive import SparseDrive as Adapter

cfg = settings("/mnt/d/Git/DrivingSim/waymo002.json")
with TemporaryDirectory() as work, DrivingEnv(cfg, work) as env:
    policy = Adapter.load(cfg)
    case = scenario("lead_brake", distance=25)
    case["events"][0]["acceleration_mps2"] = -3.5
    episode = env.rollout(policy, case)
    print(episode.metrics)
```

已加载模型时，用 `SparseDrive(model)` 或 `SimWAM(model, predict, context)` 绑定已有网络，可保持优化器、参数引用和训练钩子。SparseDrive 需传入已解包装并配置三路相机推理的模型。SimWAM 的 `predict(model, rgb, state, context)` 返回自车系轨迹。一个训练进程保持一个 `DrivingEnv` 上下文，不要在每个采样回合重新加载权重或 3DGS。每个并发环境必须用独立工作目录。

```python
# 训练器示意。policy 的 forward hook 负责探索并保存样本，trainer 由训练项目实现。
from drivingsim.training import groups

with DrivingEnv(cfg, work_dir) as env:
    for case, stats in groups(env, policy, size=6):
        trainer.update(stats)
```

- `groups` 逐组采样，返回场景和每条回合的指标。更新完成后再取下一组。可传 `before_episode(j)` 重置采样器、`transform(obs, plan)` 修改动作、`reward(rows)` 替换回报函数。确定性策略需要训练侧注入探索才能产生有效的组内差异。
- `rollout` 自动重置模型缓存和交通状态。默认只保留内存轨迹与渲染通信所需的临时文件，不保存回放图，不在终止帧推理。传入 `output=新目录` 时保存回放并额外预测终止帧，仅用于展示。
- 自定义模型实现 `reset()`、`__call__(obs)`、`rig` 和 `warmup`。单前视用 `front, 0`，三路用 `sparse, 4`。返回二维数组，每行是前向、左向位移，单位米，时间间隔 0.5 s，至少 6 点。
- 自定义采样循环可调用 `policy.reset()`、`obs = env.reset(case, policy.rig, warmup=policy if policy.warmup else None)`，再循环 `obs, done = env.step(policy(obs))`。终止后用 `drivingsim.score(env.rows)` 计分。状态含 `obs.packet`、`obs.proprio`、`obs.frame`、`obs.t`、`obs.active`。四帧预热和终止帧的 active 为假。

### 排查重复运行的差异

新评估在 `episode.json` 的 `initial_inputs` 记录模型预处理前相机图像、投影矩阵、位姿、时间戳、相机编号和自车状态的 SHA-256。三路策略同时记录四帧预热输入。合并两次运行时，若同一模型的初始输入哈希均可用且不一致，报告会拒绝配对。跨模型仅比较公共显示图与场景状态，因为两种输入相机配置不同。

合并后的 `comparison_audit.json` 给出每个场景、每种模型的首帧显示图误差、是否验证初始输入哈希、首条规划的最大坐标差和横向 MAE 变化。早期记录没有哈希时，`input_hashes_verified` 为假，仍执行显示图和状态校验。这些检查无法保证 GPU 算子或模型内部计算完全一致。

### 模型侧训练入口

| 项目 | 相对路径 | 更新内容 |
| --- | --- | --- |
| SparseDrive | `tools/closed_loop/train_drivingsim.py` | 复用本项目 `grpo_lora.LateralLoRA`，在最后一个规划回归层横向输出行上学习 rank 2 增量，保存 `adapter.pt` |
| SimWAM | `wsl/train_drivingsim.py` | 对动作专家前向输出偏置做高斯探索，只更新 `action_expert.head.bias[0]`，保存 `longitudinal.pt` |

两者采用组内相对优势和裁剪目标，冻结其余模型参数。策略采样和更新由各自项目负责，环境不对渲染和车辆动力学反传。SimWAM 训练增加了跟车风险惩罚，复评统一使用 [rewards.py](drivingsim/rewards.py)。[patches.py](drivingsim/policies/patches.py) 在新加载的基线上应用一次小参数文件，原始权重不变。

## 闭环数据流

下面只展开 Street Gaussians 路径。StreetForward 的缓存与逐帧回放见[时序图](docs/streetforward.md#缓存与回放)。把[整体架构](#整体架构)中的一条模型分支展开，就能看到一次 [`DrivingEnv.rollout()`](drivingsim/env.py) 如何运行。这里将当前模型和它的适配器合为一列。SparseDrive 使用三路图像，输出 6 点。SimWAM 使用单前视和自车状态，输出 8 点。两者都用前 6 点跟踪，每次只执行约 0.5 秒。

```mermaid
sequenceDiagram
    participant T as 训练器或评估入口
    participant E as DrivingEnv
    participant P as 适配器与当前模型
    participant G as Street Gaussians
    T->>E: rollout(policy, case)
    E->>P: reset() 清空模型缓存
    E->>E: reset() 初始化自车和目标车
    opt SparseDrive 预热
        E->>G: 依次请求 4 帧历史视角
        G-->>E: 历史图像与标定
        E->>P: 逐帧更新缓存，不执行轨迹
    end
    E->>G: 请求初始视角
    G-->>E: 初始图像与标定
    loop 默认 8 个控制步
        E->>P: policy(obs) 输入当前观测
        P-->>E: 自车系轨迹，前向和左向为正
        E->>E: step(plan) 推进自车和目标车
        E->>G: 发送新位姿和下一帧编号
        G-->>E: 新图像与标定，组成下一次观测
    end
    opt 评估回放
        E->>P: 额外预测终止帧，仅供展示
    end
    E->>E: 根据完整回合记录计算回报
    E-->>T: Episode 包含轨迹和指标
```

**闭环的关键在 `step(plan)`。** 例如第 1 步向右偏了 0.2 m，第 2 步就用这个新位姿渲染的图像重新规划。训练时，`groups()` 收齐同一场景的一组回合后，训练器才更新参数。评估时，[report.py](drivingsim/report.py) 读取两次独立运行的结果，按场景和时间戳配对回放。

单次运行只启用一个模型。两模型对比在 12 GB 显卡上顺序启动两个 Python，各自复用一个 3DGS 渲染子进程。控制消息用 JSON 行，图像和矩阵用临时 NPZ 传递。两模型共用 [env.py](drivingsim/env.py)、[geometry.py](drivingsim/geometry.py)、[traffic.py](drivingsim/traffic.py) 和 [renderer.py](drivingsim/renderer.py)。[sg_worker.py](drivingsim/sg_worker.py) 在 3DGS 环境中加载场景，核验实际渲染的目标车位姿。

## 调整场景

[scenarios](drivingsim/scenarios) 提供模板。默认 `scenario(name)` 的距离由 [CASES](drivingsim/config.py) 覆盖。用 `scenario("cutin", 26)` 设前车初始纵向距离，`spawn.left_m` 为左正，`spawn.speed_mps` 可设数值或 `"ego"`。目标为 002 场景 track 6 重新放置，默认保留原色，排除 track 4。切换数据时应重新核对资产编号和可渲染时间段。

脚本事件支持 `brake`、`accelerate` 和 `lane_change`，分别设置起始秒、持续秒、加速度或目标横向距离。同轴事件不能重叠。响应后车 `follower` 从后方 15 m 出发，初速比自车快 2 m/s，使用 [simple_rule_step](drivingsim/traffic.py) 根据车距、时距和 TTC 巡航、跟随或制动。其余四种前车按脚本运行。背景交通沿用日志。

## 依赖与复现边界

- Python ≥ 3.10，NumPy、Pillow，安装时需要 setuptools ≥ 64 和 wheel。安装脚本保留现有 PyTorch、CUDA 及模型依赖。训练入口和模型权重分别保留在外部项目中。此仓库不含数据、模型权重或原项目的完整环境。
- 本机 [waymo002.json](waymo002.json) 已设置三个 Python。换机器时复制为 `local.json`，运行 `DRIVINGSIM_CONFIG=local.json bash scripts/compare.sh`。仓库、Python 与资产路径可用绝对路径、用户家目录或相对配置文件的路径。`sg_config` 相对 `sg_root`，迭代数用于校验渲染器加载的检查点。
- Street Gaussians 需要本机 `~/sg_run` 的已处理 Waymo 002 数据、配置和第 30000 次迭代的模型。SparseDrive 需要现有 Stage 2 checkpoint、OpenMMLab 环境和本机兼容性修改。SimWAM 需要本机 `wsl/waymo_policy.py`、NAVSIM 配置、仓库下的 Wan2.2 VAE、`assets/simwam_int8` 和 `assets/umt5/context.pt`。本机预测代码固定种子 42。两个模型不需要互相导入。
- 在仓库根目录用任一模型的 Python 执行 `python -m unittest discover -s tests`。单测用模拟渲染器检查接口。实际 GPU 验证见实验记录。
- 几何、交通参与者、渲染桥接及 SparseDrive 推理逻辑复用了本机 SparseDrive 项目的部分实现。原协议见 [LICENSE.sparsedrive](LICENSE.sparsedrive)。使用外部模型、场景数据和渲染结果时还需遵循相应项目及数据集的许可。

### 运行耗时

SimWAM 启动时读取 61 个分片。若在 `/mnt/d` 上冷启动较慢，可观察 `loading shard` 日志。长训练复用环境和模型以摊薄启动耗时。需要多次启动时，可将分片与文本缓存放在 WSL 的原生文件系统中，再把本机配置的 `assets` 指向包含 `simwam_int8/` 和 `umt5/` 的目录。对比脚本控制两模型依次运行，训练入口也应按顺序执行，避免同时占满显存。

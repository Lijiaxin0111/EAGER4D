<h1 align="center">
  <img src="docs/assets/eager4d.svg" alt="EAGER4D" width="340">
</h1>

<p align="center">
  <strong>From Glimpses to Worlds: Online Evolving Agentic 4D Visual Intelligence<br>
  for Complex Object Interaction</strong>
</p>

<p align="center">
  <a href="#offline"><img src="docs/assets/python.svg" alt="Python 3.11+"></a>
  <a href="docs/EVALUATION.md#reported-split"><img src="docs/assets/train.svg" alt="22 Train scenes"></a>
  <a href="docs/EVALUATION.md#reported-split"><img src="docs/assets/test.svg" alt="40 Test scenes"></a>
  <a href="docs/EVALUATION.md"><img src="docs/assets/checkpoints.svg" alt="4 Checkpoints"></a>
  <a href="LICENSE"><img src="docs/assets/mit.svg" alt="原创代码采用 MIT 许可证"></a>
</p>

<p align="center">
  <a href="https://lijiaxin0111.github.io/Omni4D-ProjectWeb/">项目主页</a> ·
  <a href="https://github.com/heyuting395-design/Omni4D">Omni4D-Evolve</a> ·
  arXiv: Coming Soon ·
  <a href="README.md">English</a>
</p>

**EAGER4D** 让智能体从一段段单目视频中学习 4D 重建。每轮训练后，智能体记录哪些做法有效、哪些失败，以及这些经验适用于什么条件。遇到外观不同、运动机制相似的新物体时，它可以调用已有经验。

**Omni4D-Evolve** 包含 22 个按顺序学习的训练场景和 40 个独立测试场景。我们用同一批测试视频评测 A0、A7、A15、A22 四个冻结版本，测试结果不回写经验图。

<a name="motion"></a>

## 🎬 动态重建对比

**耦合摆 · 3/8**<br>
观察弹簧两端的摆球。哪个先到达摆动端点？另一个在什么时候改变方向？

![两颗摆球由弹簧相连。从左到右同步播放参考视频、Astra A0、Dream-RSI A22 和 EAGER4D A22。](docs/assets/motion/pendulums.webp)

按完整视频计算，EAGER4D A22 的 Dynamic IoU 为 **0.6514**，Dream-RSI A22 为 0.5148，Astra A0 为 0.4562。

<details>
<summary><strong>展开论文图 6 的动态对比</strong> · 水滴回弹与多米诺骨牌</summary>

**水滴回弹 · 2/30**<br>
先看冠状水花回落，再看水柱升起、水滴分离。两种演化方法都使用 A7。这个场景仅作定性展示，未纳入表 3 的 40 个测试场景。

![参考视频、Astra A0、Dream-RSI A7 和 EAGER4D A7 中水柱升起和水滴分离的过程。](docs/assets/motion/splash.webp)

**多米诺骨牌 · 2/34**<br>
沿两排彩色台阶观察骨牌依次倒下的过程，比较骨牌倾倒时的角度和最后一次碰撞的时刻。这个场景中，Dream-RSI A22 的整段视频 Dynamic IoU 更高。

![两排骨牌沿彩色台阶依次倒下。从左到右为参考视频、Astra A0、Dream-RSI A22 和 EAGER4D A22。](docs/assets/motion/dominoes.webp)

</details>

[查看同一场景从 A0 到 A22 的变化](#checkpoints) · [查看方法图](#method) · [查看实验结果](#results)

<a name="offline"></a>

## 🚀 从这里开始

| 目标 | 需要准备 | 能得到什么 |
| --- | --- | --- |
| 了解方法、复算表 3 | Git 和 Python 3.11+ | 合成示例和归档统计量复算出的 60 个数值 |
| [用自己的视频训练](#videos) | MP4、Linux GPU 工作机和 Agent API | 学到的经验、可编辑的场景及冻结推理结果 |
| [从头训练和测评 EAGER4D](docs/REPRODUCE.md) | Omni4D-Evolve、获授权的数据、GPU 环境、评分权重和两类模型服务 | 新的检查点、重建结果和分数 |

**数据说明**　这里仅展示精选片段。暂不公开 62 个场景的完整视频、标注或训练快照。可通过本仓库的 GitHub Issues 咨询数据获取事宜。离线演示和表 3 复算不需要这些文件。

### 获取论文版本

克隆 EAGER4D 后，请在仓库根目录运行后续命令。

```bash
git clone https://github.com/Lijiaxin0111/EAGER4D.git
cd EAGER4D
git rev-parse HEAD
```

### 🐳 Docker

用以下命令运行离线演示，无需在宿主机安装 Python 或配置 API 密钥。

```bash
docker build -t eager4d:offline .
docker run --rm --network none eager4d:offline
```

GPU 训练可通过 `bash docker/build-gpu.sh` 构建实验版工作镜像，详见[环境自检、数据挂载与训练步骤](docs/DOCKER.md#gpu-worker)。

<a name="videos"></a>

### 🎥 用自己的视频训练

自备视频与论文数据共用[同一套训练和测试代码](eager4d/evolution/formal.py)。
训练时，Dream-RSI 默认每段视频最多搜索 3 个候选，以 DINOv3 反馈选出重建结果。
每轮结束后，系统更新经验图、经验提取规则和自评器，再通过历史轨迹回放选择策略并冻结快照。
整个过程保持基础模型权重不变。

先按[环境配置与跨平台说明](docs/VIDEOS.md)准备 Linux GPU 工作机，安装 CUDA、两个固定版本的子模块、
评分权重和 Blender，配置 Agent API。Windows 和 macOS 用户可以在本地检查视频，通过 SSH 操作同一台工作机。
**带 `--execute` 的命令会向配置的服务发送视频帧和提示词，可能产生 API 费用。**

运行 `prepare` 前，在工作机的 `configs/local.toml` 中设置[训练预算](docs/VIDEOS.md#training-budget)。调整预算后请使用新的运行名称。

以两段训练视频为例，在工作机的 `data/mine/train` 中按训练顺序放入 `01.mp4` 和 `02.mp4`，使用新的运行名称。

```text
python -m eager4d prepare mine --videos data/mine/train
python -m eager4d check-data mine
python -m eager4d check mine
python -m eager4d train mine --execute
python -m eager4d status mine
```

完成两轮后，将独立拍摄的测试视频放在 `data/mine/test`，用冻结的 A2 测试。
每段测试视频只生成 1 个候选，测试结果不回写经验或策略。若要对比初始版本，换一个测试运行名称，再用 `--version A0` 运行。

```text
python -m eager4d prepare-test held --source runs/mine/run --version A2 --videos data/mine/test
python -m eager4d check-data held
python -m eager4d check held
python -m eager4d evaluate held --execute
python -m eager4d report held
```

**可用反馈取决于标注。** 只有 MP4 时，原评分器可计算 DINOv3、Flow、Track 等指标，
其中 Track 使用无掩码采样。Video QA、Agent QA 和依赖掩码的指标保留为缺失。
要使用完整反馈，请将两个准备命令中的 `--videos` 换成 `--exports`，提供[人工审核的标注目录](docs/VIDEOS.md#supplying-reviewed-feedback)。
复算论文数值还需要[原始数据划分和标注](#training)。早期简化入口的检查点无法在此流程中续跑。

### 离线演示与复算

以下命令只使用 Python 标准库，无需 API 密钥、GPU 或子模块。

```bash
python -m eager4d demo
python -m eager4d variants
python -m eager4d.paper
python -m eager4d.paper --table3
```

[演示](examples/class_updates.json)用两份合成观测创建暂定类并合并第二个任务的证据，输出 `MOCK_ONLY`。后续命令列出五组配置、22 个训练场景和 40 个测试场景。最后一条从归档统计量复算表 3，输出 15 行、每行 4 个指标，不会重新生成视频。归档未覆盖表 2 中额外的 A-Evolve 和 Evo-Harness 基线。

<a name="method"></a>

## 🧩 论文方法与代码

[![EAGER4D 用冻结的类级经验重建鸡蛋破裂场景，仅在训练时更新经验图和策略。](docs/assets/method.zh-CN.png)](docs/assets/method.zh-CN.png)

*第 11 个训练任务（2/24）。* 左右两侧分别截自参考视频和 A10 选中的重建视频。小窗为 0.50 秒，主画面为 1.00 秒，均从各自首帧计时。下方展示三个实际候选，勾号标出最终选择。图中的指导语和自评问题用于说明方法。只有训练时才会对照自评与实测结果，更新经验图和策略并冻结为 A11。测试时只执行上半部分。[查看方法细节](docs/METHOD.md)

| 组件 | 作用 | 代码入口 |
| --- | --- | --- |
| **HEG** 层级经验图 | 连接经验类、条件操作、任务记录和候选证据。每项操作按不同任务投票。 | [图结构](eager4d/heg/hierarchy.py) · [证据汇总](eager4d/heg/class_statistics.py) |
| **AEE** 自适应经验提取 | 根据已完成的任务更新比较方式、归类依据和提取问题，供后续任务使用。 | [提取规则](eager4d/aee/layer.py) · [提案提示](eager4d/aee/class_prompts.py) |
| **CCSE** 类条件自我评估 | 把匹配的经验转成可观察的检查项，根据自评与训练测量之间的差异改进后续检查。 | [反馈校准](eager4d/ccse/class_evaluation.py) · [交付校验](eager4d/ccse/evaluator_delivery.py) |

沿着论文图 4 阅读时，可以从[训练循环](eager4d/evolution/formal.py)进入[视频匹配](eager4d/reconstruction/routing.py)，再看[经验图更新与策略改进](eager4d/class_meta.py)。当前视频的第一条候选就能收到匹配指导。训练时，当前任务的新证据也能进入当轮策略改进器。

<a name="results"></a>

## 📊 Omni4D-Evolve 实验结果

完整方法在表 3 的三项末端优势分别为 FVD 效用 **+0.0393**、Dynamic IoU **+0.0657**、GeoPhys DINOv3 **+0.0045**。FVD 使用整批视频的分布距离，另外两项逐场景计算变化。五种方法使用相同的 [40 个测试场景](docs/EVALUATION.md#reported-split)。

<a name="checkpoints"></a>

### 一枚旋转的硬币，四个冻结检查点

![旋转硬币（1/10）的参考视频和 EAGER4D 在 A0、A7、A15、A22 的同步重建。](docs/assets/motion/coin.webp)

观察硬币旋转时在桌面上划出的轨迹，以及边缘倾斜角度的变化。这个测试场景（1/10）的 Dynamic IoU 依次为 **0.2799 → 0.4169 → 0.4904 → 0.5769**。四个检查点分别重建同一段视频，测试期间不更新经验。

以上片段展示不同类型的运动。每组对比的各列采用相同的时间窗口和取景范围。完整测试集的结果见[表 3 汇总](#results)。

<a name="training"></a>

## ⚙️ 在 Omni4D-Evolve 上复现论文实验

### 1. 安装并验证主控环境

完整流程使用 Linux 和 Python 3.12。先安装 Git、FFmpeg 和 FFprobe。在提供 Python 3.12 软件包的 Ubuntu 上可执行 `sudo apt-get install git ffmpeg python3.12-venv`。后续步骤请在同一 Bash 会话内完成。

```bash
git submodule update --init
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
command -v ffmpeg
command -v ffprobe
python -m eager4d verify
python -m unittest discover -s tests -v
```

预期看到 `VERIFIED` 和测试结果 `OK`，注意检查是否有跳过项。此时还没有验证 GPU 和模型服务。

### 2. 校验数据并配置运行环境

取得[完整数据](docs/REPRODUCE.md#data)后，按清单中的 `id` 放在 `data/<id>/`，例如 `data/batch2_c1_1/annotation.json`。标注仅供可信主机读取。先校验数据，再配置付费服务。

首次运行时克隆[指定版本的基准仓库](docs/EVALUATION.md#companion)。已有该版本时，将 `OMNI4D_ROOT` 设为其根目录，直接运行校验。

```bash
git clone --no-checkout https://github.com/heyuting395-design/Omni4D.git ../Omni4D-Bench &&
git -C ../Omni4D-Bench checkout --detach 0b55633dac50b42895d98983985404bc98ba16f8 &&
export OMNI4D_ROOT="$(cd ../Omni4D-Bench && pwd)"

python -m eager4d.paper --check-benchmark &&
python -m eager4d.paper --data data &&
cp -n configs/example.toml configs/local.toml
```

确认分别输出 `Verified 22 exports` 和 `Verified 40 exports`。任一步报错都请先排查。

1. 按[运行环境说明](docs/REPRODUCE.md#runtime)准备 GPU、Blender、Codex CLI，并[下载评分权重和 I3D](docs/REPRODUCE.md#weights)。智能体会执行生成的代码，请使用独立、可销毁的环境和非特权账号。
2. 只编辑[模板](configs/example.toml)的本地副本 `configs/local.toml`，填写工具路径、GPU 编号和[两类模型服务](docs/REPRODUCE.md#services)。原实验使用 GPT-6 Astra 进行重建和经验学习，使用 DeepSeek 进行 Video QA 评分。
3. 通过环境变量 `OMNI4D_AGENT_API_KEY` 和 `OMNI4D_JUDGE_API_KEY` 分别提供智能体和视频问答评分服务的密钥。请勿把密钥写进配置文件、提交记录或 Issue。

<a name="prepare"></a>

### 3. 准备训练，暂不调用模型

回到已激活 `.venv` 的主控终端，为这次训练指定方法和未使用过的运行名。后续命令沿用这两个变量。

```bash
variant=eager4d
run=train22
python -m eager4d prepare "$run" --variant "$variant" &&
python -m eager4d check-data "$run" &&
python -m eager4d check "$run" &&
python -m eager4d status "$run"
```

检查 `PREPARED`、`INPUTS_CHECKED`（22 条）和 `CHECKED_NO_MODEL_CALLS`。训练前确认两项密钥状态和 `checkpoint_directory_present` 均为 true。检查不会验证接口连通性或实际 GPU 重建。

### 4. 训练并准备冻结评测

**以下命令会调用付费服务。** 运行前请先确认[候选预算](docs/VIDEOS.md#training-budget)和[环境隔离要求](docs/REPRODUCE.md#runtime)。

```bash
python -m eager4d train "$run" --execute
python -m eager4d status "$run"
```

确认状态为 `COMPLETE` 且 `versions_ready` 已包含 A22，再准备四个独立的评测目录。准备阶段不会调用模型。

```bash
(
    set -e
    for version in A0 A7 A15 A22; do
        name="${run}-eval-${version}"
        python -m eager4d prepare-test "$name" --source "runs/$run/run" --version "$version"
        python -m eager4d check-data "$name"
        python -m eager4d check "$name"
    done
)
```

### 5. 测评并重新计算指标

**测评也会调用付费服务。** 四个检查点都通过准备和检查后才能继续。每个检查点只读冻结状态，独立评测相同的 40 个场景，测试结果不回写经验图。

```bash
(
    set -e
    for version in A0 A7 A15 A22; do
        name="${run}-eval-${version}"
        python -m eager4d evaluate "$name" --execute
        python -m eager4d status "$name"
    done
)
```

每次都应返回 `COMPLETE` 且 `test_results` 为 40。在装有 PyTorch、NumPy、OpenCV 的 [FVD 环境](docs/REPRODUCE.md#weights)中运行汇总。可按需修改可见显卡编号，或使用 `--device cpu`。若更换终端，请回到仓库根目录并重新设置 `OMNI4D_ROOT` 和运行名，默认方法为 `run=train22`。

```bash
python -m eager4d.paper \
    --runs "runs/${run}-eval-A0/run" "runs/${run}-eval-A7/run" \
           "runs/${run}-eval-A15/run" "runs/${run}-eval-A22/run" \
    --weights checkpoints/i3d_torchscript.pt --device cuda:0 --csv "runs/${run}-results.csv"
```

新 CSV 包含一个方法的三行指标。复现完整表 3 时，按[消融配置表](docs/REPRODUCE.md#ablations)更换 `variant` 和 `run`，分别重复第 3–5 步。参阅[指标定义](docs/EVALUATION.md)和[常见问题](docs/REPRODUCE.md#troubleshooting)。

## 📄 许可证

本仓库中贡献者有权授权的 EAGER4D 原创代码采用 [MIT 许可证](LICENSE)。第三方代码（含改编文件中的上游部分）、数据集和模型权重各自适用原有条款。详见[第三方说明](THIRD_PARTY.md)和[代码来源](docs/RELEASE.md)。

## 🙏 致谢

感谢 [Dream-RSI](https://github.com/google-research/dream-rsi) 团队提供搜索与策略改进引擎，感谢 [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench) 团队提供重建环境、检查器和评分工具。

## 📬 联系我们

欢迎通过 GitHub Issues 讨论方法或反馈复现问题。报告错误时，请附上提交版本、运行命令和报错信息，并在发布前移除 API 密钥和私有数据。

<p>
  <a href="https://github.com/LuChuhan"><img src="docs/assets/profile.svg" alt="LuChuhan 的 GitHub 主页"></a>
</p>

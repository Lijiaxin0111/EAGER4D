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
  <a href="LICENSE"><img src="docs/assets/mit.svg" alt="MIT License for original code"></a>
</p>

<p align="center">
  <a href="https://lijiaxin0111.github.io/Omni4D-ProjectWeb/"><img src="https://img.shields.io/badge/-Project%20Page-64748B?logo=googlechrome&amp;logoColor=white&amp;labelColor=555" alt="Project Page"></a>
  <a href="https://github.com/heyuting395-design/Omni4D"><img src="https://img.shields.io/badge/-Omni4D--Evolve-2463A6?logo=github&amp;logoColor=white&amp;labelColor=555" alt="Omni4D-Evolve"></a>
  <img src="https://img.shields.io/badge/arXiv-Coming%20Soon-B31B1B?logo=arxiv&amp;logoColor=white&amp;labelColor=555" alt="arXiv: Coming Soon">
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/-%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-16846C?logo=readthedocs&amp;logoColor=white&amp;labelColor=555" alt="中文文档"></a>
</p>

**EAGER4D** learns from one monocular video at a time. After each
reconstruction, the agent records what worked, what failed and when a
lesson might apply again. A new scene can then draw on experience from
earlier ones, even when the objects look different.

**Omni4D-Evolve** uses 22 scenes for online learning. We evaluate four
frozen checkpoints on the same 40 held-out scenes. Test results never
update the experience graph.

<a name="motion"></a>

## 🎬 Reconstructions in motion

**Coupled pendulums · 3/8**<br>
Watch the two bobs change direction. Which one reaches the end of its swing first?

![Two pendulums linked by a spring. From left to right, the reference, Astra A0, Dream-RSI A22 and EAGER4D A22 play in sync.](docs/assets/motion/pendulums.webp)

The full-video Dynamic IoU is **0.6514** for EAGER4D A22, compared with
0.5148 for Dream-RSI A22 and 0.4562 for Astra A0.

<details>
<summary><strong>Figure 6 in motion</strong> · Droplet rebound and falling dominoes</summary>

**Droplet rebound · 2/30**<br>
Follow the crown as it collapses, then watch the jet rise and a droplet
break away. Both evolving methods use A7 here. This qualitative example
falls outside the 40 scenes in Table 3.

![Water rises into a thin jet and separates into droplets in the reference, Astra A0, Dream-RSI A7 and EAGER4D A7.](docs/assets/motion/splash.webp)

**Falling dominoes · 2/34**<br>
Watch the two rows tip down the steps. Compare the angle of each falling
tile and the timing of the last impact. Dream-RSI A22 scores higher on
full-video Dynamic IoU for this scene.

![Dominoes fall along two colored staircases in the reference, Astra A0, Dream-RSI A22 and EAGER4D A22.](docs/assets/motion/dominoes.webp)

</details>

[See one scene evolve from A0 to A22](#checkpoints) · [Explore the method](#method) · [View results](#results)

<a name="offline"></a>

## 🚀 Start here

Choose a goal before installing anything.

| Goal | What you need | Output |
| --- | --- | --- |
| Explore the method or replay Table 3 | Git and Python 3.11+ | A synthetic graph update and 60 values from archived summaries |
| [Train on your own videos](#videos) | MP4s, a Linux GPU worker and an agent API | Learned experience, editable scenes and frozen inference |
| [Train and evaluate EAGER4D](docs/REPRODUCE.md) | Omni4D-Evolve, authorized data, a GPU runtime, scorer weights and two model services | Fresh checkpoints, reconstructions and scores |

**Data availability.** We show selected excerpts here. The full set of 62 videos,
annotations and learned checkpoints remains private.
Ask about access in this repository's GitHub Issues.
The offline path below works without them.

### Get the release

Clone EAGER4D, then run the remaining commands from the repository root.

```bash
git clone https://github.com/Lijiaxin0111/EAGER4D.git
cd EAGER4D
git rev-parse HEAD
```

### 🐳 Docker

Run the offline demo without installing Python or configuring API keys.

```bash
docker build -t eager4d:offline .
docker run --rm --network none eager4d:offline
```

For GPU training, see the [Docker guide](docs/DOCKER.md#gpu-worker) for
the experimental worker image, hardware checks and private data mounts.

<a name="videos"></a>

### 🎥 Train on your own videos

The paper and personal datasets now share [one training and test loop](eager4d/evolution/formal.py).
By default, Dream-RSI searches up to three candidates per training video using DINOv3
feedback. After each video, EAGER4D updates its experience graph, extraction
recipe and self-evaluator, then uses replay to select a policy for the next
snapshot. The model weights stay fixed.

Follow the [worker setup and cross-platform instructions](docs/VIDEOS.md)
first. The worker requires Linux, CUDA, the pinned submodules, scorer weights,
Blender and the agent API. Windows and macOS clients can check videos locally
and operate the same worker via SSH. **Commands with `--execute` can incur
API charges and send frames to your provider.**

Set the [training budget](docs/VIDEOS.md#training-budget) in the worker's
`configs/local.toml` before `prepare`. Use a fresh run name after changing it.

On the worker, start with two independent MP4s in `data/mine/train`, named
`01.mp4` and `02.mp4` for training order. Use a fresh run name.

```text
python -m eager4d prepare mine --videos data/mine/train
python -m eager4d check-data mine
python -m eager4d check mine
python -m eager4d train mine --execute
python -m eager4d status mine
```

After two completed rounds, test frozen A2 on a new recording in
`data/mine/test`. Each test video gets one candidate. Test results never
update the policy or experience. To compare against A0, repeat with a
different test run name and `--version A0`.

```text
python -m eager4d prepare-test held --source runs/mine/run --version A2 --videos data/mine/test
python -m eager4d check-data held
python -m eager4d check held
python -m eager4d evaluate held --execute
python -m eager4d report held
```

**Feedback depends on labels.** Raw MP4s support reference-based scores such
as DINOv3, Flow and Track when computable. Track uses unmasked sampling.
Video QA, Agent QA and mask metrics remain missing. For the full feedback
path use [reviewed exports](docs/VIDEOS.md#supplying-reviewed-feedback)
with `--exports` in place of `--videos`. Published scores require the
[original splits and labels](#training). Earlier simplified video checkpoints
cannot be resumed with this implementation.

### Offline walkthrough

Run from the checkout root. No API key, GPU, submodule or third-party Python package is needed.

```bash
python -m eager4d demo
python -m eager4d variants
python -m eager4d.paper
python -m eager4d.paper --table3
```

The [demo](examples/class_updates.json) creates a provisional class and adds evidence
from a second task. Expect `MOCK_ONLY`, five variants, 22 train and 40 test scenes.
The [Table 3 command](docs/EVALUATION.md) reads archived summaries and prints
15 rows with four values each. It does not run reconstruction. The archive does
not include the extra A-Evolve and Evo-Harness baselines from Table 2.

<a name="method"></a>

## 🧩 How EAGER4D works

[![EAGER4D uses frozen class guidance to reconstruct an egg impact. Only training updates the experience graph and policy.](docs/assets/method.png)](docs/assets/method.png)

*Training task 11 (2/24).* The input and the selected A10 reconstruction show the same
two moments, 0.50 s (inset) and 1.00 s, measured from each clip’s first frame.
The check mark identifies the selected candidate among three renders.
The guidance and self-check text illustrate how EAGER4D uses experience.
Only training compares self-checks with measured outcomes and updates the graph
and policy for A11. Test scenes use the top row only.

| Component | Role | Code |
| --- | --- | --- |
| **HEG** · Hierarchical Experience Graph | Links classes, conditional actions, task records and reconstruction attempts. Each task gets one vote per direction. | [Hierarchy](eager4d/heg/hierarchy.py) · [Evidence aggregation](eager4d/heg/class_statistics.py) |
| **AEE** · Adaptive Experience Extraction | Revises which observations to compare and how to group them on later tasks. | [Recipe](eager4d/aee/layer.py) · [Update prompts](eager4d/aee/class_prompts.py) |
| **CCSE** · Class-Conditioned Self-Evaluation | Turns matched experience into observable checks and learns from differences between self-assessments and measured training outcomes. | [Calibration](eager4d/ccse/class_evaluation.py) · [Delivery](eager4d/ccse/evaluator_delivery.py) |

Follow one round through [routing](eager4d/reconstruction/routing.py),
[graph evolution](eager4d/class_meta.py) and the [training loop](eager4d/evolution/formal.py).
The [method guide](docs/METHOD.md) maps Figure 4 and the checkpoint notation to files.

<a name="results"></a>

## 📊 Results on Omni4D-Evolve

Terminal advantage from A0 to A22, computed from the [Table 3 summaries](eager4d/paper/metadata/table3.json).
Higher is better. The first column uses bounded FVD utility. The other two
columns report changes in mean scores.

| Method | FVD utility ↑ | Dynamic IoU ↑ | GeoPhys DINOv3 ↑ |
| --- | ---: | ---: | ---: |
| Dream-RSI | +0.0102 | +0.0536 | −0.0144 |
| HEG only | +0.0069 | +0.0002 | −0.0052 |
| w/o CCSE | +0.0188 | +0.0331 | −0.0013 |
| w/o AEE | +0.0266 | +0.0274 | −0.0119 |
| **EAGER4D** | **+0.0393** | **+0.0657** | **+0.0045** |

All five variants use the same [40 test scenes](docs/EVALUATION.md#reported-split).

<a name="checkpoints"></a>

### One spinning coin, four frozen checkpoints

![Reference video of a spinning coin (1/10) alongside EAGER4D reconstructions at A0, A7, A15 and A22.](docs/assets/motion/coin.webp)

Follow the spinning coin across the table and watch how its rim tilts. On this
test scene (1/10), the four Dynamic IoU scores are **0.2799 → 0.4169 → 0.4904 → 0.5769**.
Each frozen checkpoint reconstructs the same video independently. Experience
stays fixed during evaluation.

The clips highlight different types of motion. Within each comparison,
all columns use the same time window and framing. See [Table 3](#results)
for results across the full test set.

<a name="training"></a>

## ⚙️ Run the paper experiment on Omni4D-Evolve

### 1. Install and test the controller

Use Python 3.12 on Linux. Install Git, FFmpeg and FFprobe first.
For example, on Ubuntu use `sudo apt-get install git ffmpeg python3.12-venv`
when Python 3.12 packages are available. Keep this shell in the repository root.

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

Expect `VERIFIED` and a test summary ending in `OK`. Check for skipped tests.
This verifies the checkout and host dependencies only.

### 2. Validate data and configure the runtime

Obtain the [registered exports](docs/REPRODUCE.md#data) before proceeding.
Place them under `data/<id>/`, for example `data/batch2_c1_1/annotation.json`.
Only the trusted host may read the annotations. Run the checks before provisioning paid services.

Clone the [pinned benchmark](docs/EVALUATION.md#companion) once. If you already have it, set `OMNI4D_ROOT` to its root and start with the checks.

```bash
git clone --no-checkout https://github.com/heyuting395-design/Omni4D.git ../Omni4D-Bench &&
git -C ../Omni4D-Bench checkout --detach 0b55633dac50b42895d98983985404bc98ba16f8 &&
export OMNI4D_ROOT="$(cd ../Omni4D-Bench && pwd)"

python -m eager4d.paper --check-benchmark &&
python -m eager4d.paper --data data &&
cp -n configs/example.toml configs/local.toml
```

Expect `Verified 22 exports` and `Verified 40 exports`. Stop on any failure.

1. Follow the [GPU setup](docs/REPRODUCE.md#runtime) and [scorer and I3D downloads](docs/REPRODUCE.md#weights). Use a disposable, isolated machine and an unprivileged account. The agent executes generated code.
2. Edit [the template](configs/example.toml) **in your local copy** `configs/local.toml`. Set tool paths, GPU indices and the two [service configurations](docs/REPRODUCE.md#services). The original run used GPT-6 Astra for reconstruction and learning, and DeepSeek for Video QA.
3. Supply `OMNI4D_AGENT_API_KEY` and `OMNI4D_JUDGE_API_KEY` in the environment. Keep secrets out of files, commits and issue reports.

<a name="prepare"></a>

### 3. Prepare one method without model calls

Return to the controller shell with `.venv` active. Set the method and a fresh run name. Keep both variables for the following steps.

```bash
variant=eager4d
run=train22
python -m eager4d prepare "$run" --variant "$variant" &&
python -m eager4d check-data "$run" &&
python -m eager4d check "$run" &&
python -m eager4d status "$run"
```

Look for `PREPARED`, `INPUTS_CHECKED` with 22 cases, and `CHECKED_NO_MODEL_CALLS`.
Both credential flags and `checkpoint_directory_present` must be true before training.
The check does not test connectivity or GPU execution.

### 4. Train and prepare frozen evaluations

**Paid step.** Review the [budget](docs/VIDEOS.md#training-budget) and [isolation requirements](docs/REPRODUCE.md#runtime) first.

```bash
python -m eager4d train "$run" --execute
python -m eager4d status "$run"
```

Wait for `COMPLETE` and A22 in `versions_ready`. Prepare four separate test directories without calling the models.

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

### 5. Evaluate and compute fresh metrics

**Paid step.** Check all four preparations first. Each evaluation reads a frozen
checkpoint and processes the same 40 scenes. Test results never update the graph.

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

Each run must report `COMPLETE` with `test_results` equal to 40. Use the [FVD environment](docs/REPRODUCE.md#weights)
with PyTorch, NumPy and OpenCV. Choose a visible CUDA device or use `--device cpu`. In a new shell, return to the checkout root and restore `OMNI4D_ROOT` and the run name (default `run=train22`).

```bash
python -m eager4d.paper \
    --runs "runs/${run}-eval-A0/run" "runs/${run}-eval-A7/run" \
           "runs/${run}-eval-A15/run" "runs/${run}-eval-A22/run" \
    --weights checkpoints/i3d_torchscript.pt --device cuda:0 --csv "runs/${run}-results.csv"
```

The new CSV contains three metric rows for one method. To reproduce all five
Table 3 rows, repeat steps 3–5 with each [variant and run name](docs/REPRODUCE.md#ablations).
See [metric definitions](docs/EVALUATION.md) and [troubleshooting](docs/REPRODUCE.md#troubleshooting).

## 📄 License

The [MIT License](LICENSE) covers original code in this EAGER4D repository
that the contributors are authorized to license. Third-party code, including
upstream portions of adapted files, datasets and model weights have separate
terms. See [third-party notices](THIRD_PARTY.md) and [source provenance](docs/RELEASE.md).

## 🙏 Acknowledgments

We thank the [Dream-RSI](https://github.com/google-research/dream-rsi) team
for the search and policy improvement engine, and the
[4DCodeBench](https://github.com/4DCodeBench/4DCodeBench) team for the
reconstruction environment, checker and scoring tools.

## 📬 Contact

For questions about the method or help reproducing results, open a GitHub issue.
For a bug report, include the commit, command and error message. Remove API keys
and private data before posting.

<p>
  <a href="https://github.com/LuChuhan"><img src="docs/assets/profile.svg" alt="LuChuhan on GitHub"></a>
</p>

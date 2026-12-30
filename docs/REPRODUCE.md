# Reproducing EAGER4D

See [personal video training](VIDEOS.md) for your own MP4s or reviewed exports.
Windows, macOS and Linux clients use the same Linux GPU worker.

[English walkthrough](../README.md) · [中文步骤](../README.zh-CN.md) · [Data](#data) · [GPU setup](#runtime) · [Weights](#weights) · [APIs](#services) · [Training](#budget) · [FAQ](#troubleshooting)

Use Bash on Linux, starting in the root of a Git checkout of this repository.
Keep a record of `git rev-parse HEAD`. Run each block separately and resolve
errors before moving on. To inspect the split and replay the archived Table 3
summaries, only Python 3.11+ is needed.

```bash
python -m eager4d.paper
python -m eager4d.paper --table3
```

Fresh experiments require the resources below. No learned policy or class
graph is distributed. Training starts at A0, with no learned classes.

## 1. Prepare the controller

Use Python 3.12 with venv support. Install Git, FFmpeg and FFprobe on the host.
An archive of the repository cannot restore Git submodules. From a Git checkout,
install dependencies **before** running the tests. If you followed the README,
reuse the same virtual environment.

```bash
git submodule update --init
git submodule status
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
command -v ffmpeg
command -v ffprobe
python -m eager4d verify
python -m unittest discover -s tests -v
```

Expect `VERIFIED` and a passing suite with no skipped tests. Check both pins
against [the revision table](../THIRD_PARTY.md). Verification checks source,
the split and the scorer inventory. It does not run GPU reconstruction.

<a name="data"></a>

## 2. Obtain and validate the data

[Install the pinned Omni4D-Evolve checkout](EVALUATION.md#companion)
once on the trusted host. For the default layout, run the following in
each shell used to prepare runs or aggregate measurements.

```bash
export OMNI4D_ROOT="$(cd ../Omni4D-Bench && pwd)"
python -m eager4d.paper --check-benchmark
```

Use the original exports to reproduce the paper. The 22 training and 40 held-out exports are **not publicly distributed**.
Use this repository's GitHub Issues to ask about
availability. Mention Omni4D-Evolve, the split and the commit. Do not upload
private videos, annotations, credentials or logs. An inquiry does not guarantee
access. Without authorized exports, [train on your own videos](VIDEOS.md) or use the offline commands above.

The trusted host needs one folder per `id` in [splits.json](../eager4d/paper/metadata/splits.json).
For example, video `1/1` maps to `batch2_c1_1`. The Python snippet below lists
all mappings before the export check opens any files.

```text
data/
  batch2_c1_1/
    reference.mp4
    annotation.json
    masks/
    export/
      provenance.json
      dynamic_mask.npz
      qa.json
```

The two JSON annotation documents must agree. Preparation reads the video
beside them and relocates its path in a fresh run. The manifest binds the
video, QA, dynamic mask, object-mask tree, timestamps, geometry, entity
records, frame review and event identity. It excludes machine-dependent
delivery notes from the annotation digest. The loader verifies video
dimensions, QA timestamps and mask dimensions and values.

Each task uses the prior frozen version. The ordered Train IDs are

```text
1/1  1/3  1/7  1/13  1/27  1/32  1/35
2/16  2/18  2/23  2/24  2/25  2/29  2/32  2/35
3/7  3/16  3/17  3/18  3/22  3/23  3/30
```

Train and held-out IDs, source groups and video hashes are checked for
overlap. There is no Probe split or formal promotion in this protocol.

```bash
python - <<'PY'
from eager4d.paper.inputs import tasks
for split in ("train", "test"):
    for task in tasks(split):
        print(split, task["video_id"], "data/" + task["id"])
PY
python -m eager4d.paper --data data
```

Expect `Verified 22 exports` and `Verified 40 exports`. For another root,
replace `data` in the command and set the same path in `configs/local.toml`.
For unannotated MP4s, use the [personal video workflow](VIDEOS.md). Do not fabricate a missing
mask, QA file or review flag.

<a name="runtime"></a>

## 3. Provision GPU tools

For the experimental container build, see the [GPU worker guide](DOCKER.md#gpu-worker).
The following steps describe a native installation.

Use an isolated disposable VM or container, an unprivileged account and trusted
inputs. The workflow executes generated code, loads Python policies and runs
unattended Codex commands. Keep unrelated credentials, datasets and mounts out
of the environment. Mount only the current reference video for reconstruction.
Store hidden annotations and scorer weights outside the agent workspace and
tool prefixes. Set service budgets and network limits before execution.

| Role | Where to configure it | Required components |
| --- | --- | --- |
| Controller | Activated `.venv` | Step 1 plus Codex CLI, Bubblewrap, kernel Landlock support and an NVIDIA driver |
| Reconstruction | `python`, `blender`, `gpu` | GPU PyTorch, NumPy, Blender and the simulation libraries used by the agent. Both FFmpeg executables must be beside this Python and on PATH. |
| Scorer | `scorer_python`, `evaluation_gpu`, `checkpoints` | The pinned scorer environment plus scikit-image, imageio and the scorer weights |
| FVD aggregation | Python used for `eager4d.paper` | NumPy, OpenCV, PyTorch and the exact I3D detector. CPU extraction is supported. |

### Reconstruction and scoring environments

The archived training preflight recorded Python 3.12.15, PyTorch 2.11.0+cu128,
NumPy 2.3.1 and Blender 4.5.13 LTS. The scorer also recorded scikit-image
0.25.2 and imageio 2.38.1. These are reference versions from that run.
For a new deployment, inspect the pinned [simulation image](https://github.com/4DCodeBench/4DCodeBench/blob/6c466be34107d7f388f30f97bf059b68ba1a21b0/harness/base/Dockerfile)
and [agent image](https://github.com/4DCodeBench/4DCodeBench/blob/6c466be34107d7f388f30f97bf059b68ba1a21b0/harness/agent/Dockerfile)
for the simulation stack. This runner uses executable paths inside the current
machine. It does not build or start those images automatically.

The pinned upstream scorer recipe targets CUDA 13.0 and compiles native extensions.
It provides a starting point for a compatible driver and GPU. Verify numerical
compatibility on your own hardware. Use a separate Bash shell with Conda installed
and no controller venv active. From the checkout root, run the following once.

```bash
conda env create -f third_party/4DCodeBench/environment.yml
conda activate 4dcodebench
bash third_party/4DCodeBench/scripts/setup_env.sh
uv pip install --python "$CONDA_PREFIX/bin/python" scikit-image==0.25.2 imageio==2.38.1
python -c 'import sys, torch, numpy, skimage, imageio, cv2; print(sys.executable, torch.__version__, torch.cuda.is_available())'
command -v scorer-vdb
```

Record the printed executable as `scorer_python`. For GPU scoring, investigate
a `False` result before continuing. Make the native tools available to the
controller. Return to the controller shell to check the remaining tools.

```bash
nvidia-smi
codex --version
bwrap --version
ffmpeg -version | head -1
ffprobe -version | head -1
```

For example, on Ubuntu install Bubblewrap with `sudo apt-get install bubblewrap`.
If using npm, install the CLI in a dedicated user prefix with
`npm install -g @openai/codex`. Check kernel and container permissions
if user namespaces or Landlock are unavailable. Retain the isolation checks.

<a name="weights"></a>

## 4. Download weights and verify the detector

### Scorer weights

Start with an empty `checkpoints/` directory to avoid overwriting an existing installation. The upstream downloader requires curl,
sha256sum, the Hugging Face CLI and an account with access to
[DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
Use a provisioning shell with the CLI installed. The script fetches the
pinned scoring models and validates their checksums. Keep download credentials
out of the reconstruction environment.

```bash
hf auth login
bash third_party/4DCodeBench/scripts/download_checkpoints.sh "$PWD/checkpoints"
```

### I3D for FVD

The upstream scoring script does not include the
[StyleGAN-V detector](https://github.com/universome/stylegan-v/blob/master/src/metrics/frechet_video_distance.py).
The following [pinned mirror](https://huggingface.co/flateon/FVD-I3D-torchscript/blob/1c2d61711c52571ad617a1063e6fa691b212e184/i3d_torchscript.pt)
matches the [paper detector hash](../eager4d/paper/results.py).
Download only if authorized. The temporary file is installed only after verification.

```bash
mkdir -p checkpoints
(
    set -e
    cd checkpoints
    file=$(mktemp ./i3d.XXXXXXXX)
    trap 'rm -f "$file"' EXIT
    curl -fL --retry 3 'https://huggingface.co/flateon/FVD-I3D-torchscript/resolve/1c2d61711c52571ad617a1063e6fa691b212e184/i3d_torchscript.pt' -o "$file"
    echo "bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2  $file" | sha256sum -c -
    mv -n "$file" i3d_torchscript.pt
    echo 'bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2  i3d_torchscript.pt' | sha256sum -c -
)
```

Expect `i3d_torchscript.pt: OK`. If a file already exists, this checks it
without replacing it. The controller requirements alone omit PyTorch. In the scorer environment,
check that the verified detector loads before paying for training.
This check does not decode videos or compute FVD.

```bash
python - <<'PYTHON'
from pathlib import Path
import torch
from eager4d.backbone.tool.common import sha
from eager4d.paper.results import WEIGHTS_SHA256
weights = Path("checkpoints/i3d_torchscript.pt")
if sha(weights) != WEIGHTS_SHA256:
    raise ValueError("Wrong I3D detector")
torch.jit.load(str(weights), map_location="cpu").eval()
print("I3D ready")
PYTHON
```

<a name="services"></a>

## 5. Configure the two model services

In the controller shell, copy the [template](../configs/example.toml) once.
Only edit the ignored local copy.

```bash
cp -n configs/example.toml configs/local.toml
```

| Fields | What to set |
| --- | --- |
| `data`, `checkpoints` | The authorized export root and the scorer directory. Relative paths resolve from the checkout root. |
| `python`, `scorer_python`, `blender` | Executable files for reconstruction, scoring and Blender. Use absolute paths without shell variables. |
| `gpu`, `evaluation_gpu` | GPU indices for reconstruction and scoring on this machine |
| `agent_url`, `agent_model` | GPT-6 Astra with medium reasoning effort in the recorded run. The agent, experience extraction and policy improvement share this service. |
| `judge_url`, `judge_model` | The November 2026 training records identify a DeepSeek deployment for Video QA. Supply the model ID from your own service. |
| `judge_template_disable_thinking` | Leave false unless the judge requires the extra `chat_template_kwargs.enable_thinking=false` field. |

Use HTTPS base URLs such as `https://agent.example.invalid/v1`, replacing
the host with your own provider. Do not include the request path, credentials
or query parameters. The [agent client](../eager4d/api.py) appends `/responses`
and uses streaming, images and reasoning effort. The
[Video QA client](../eager4d/backbone/evaluation/interaction_vqa.py) uses
`/chat/completions`, frame images, JSON output and a disabled-thinking field.
Verify that each deployment supports those request fields. The original private
endpoints and deployment aliases are not distributed. Report substitutions
and provider versions when comparing results.

Before preparing a run, check your local settings in the controller shell.
This reads the configuration without sending any requests. For personal
`--videos` runs, set `roles = ("agent",)` below and skip the judge key prompt.
The two-service example applies to reviewed inputs.

```bash
python - <<'PY'
import os, tomllib
from pathlib import Path
from eager4d.runtime import endpoint
cfg = tomllib.loads(Path("configs/local.toml").read_text())
for field in ("python", "scorer_python", "blender"):
    exe = Path(cfg[field])
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise SystemExit(f"Check executable: {field}")
for name in ("ffmpeg", "ffprobe"):
    if not os.access(Path(cfg["python"]).parent / name, os.X_OK):
        raise SystemExit(f"Missing {name} next to reconstruction Python")
roles = ("agent", "judge")
for role in roles:
    url = endpoint(cfg[role + "_url"])
    if ".invalid" in url or cfg[role + "_model"].startswith("YOUR_"):
        raise SystemExit(f"Replace {role} service placeholders")
print("Tool paths and service fields set")
PY
```

Inject both keys via a secret manager or use the following Bash prompts in
a private terminal with shell tracing disabled. The commands do not put
literal keys in shell history.

```bash
set +x
read -rsp 'Agent API key: ' OMNI4D_AGENT_API_KEY
echo
read -rsp 'Video QA API key: ' OMNI4D_JUDGE_API_KEY
echo
export OMNI4D_AGENT_API_KEY OMNI4D_JUDGE_API_KEY
```

Keep secrets out of TOML, commits and issue reports. The services may receive
reference frames, candidate renders and evaluation questions. Confirm the
applicable permissions before executing. Preparation records the configuration
in each run. After changing paths or model identifiers, prepare a fresh run.

<a name="budget"></a>

## 6. Train and evaluate

Follow [steps 3–5 in the README](../README.md#prepare)
in the same controller shell. Only `train --execute` and `evaluate --execute`
launch paid work. The run name is a directory identifier, such as `train22`.
Use the same value of `run` throughout a method. If you change shells, restore
the project directory, the environment and that variable first.

| Stage | Expected result |
| --- | --- |
| `prepare` | `PREPARED`, 22 train cases, no API calls |
| `check-data` | `INPUTS_CHECKED` with 22 training or 40 test exports |
| `check` | `CHECKED_NO_MODEL_CALLS`. Check `credential_environment_set`, `judge_credential_environment_set` and `checkpoint_directory_present` individually. |
| `train` | `COMPLETE` with A0 through A22 under `runs/<run>/run/snapshots/` |
| `prepare-test` | One verified, frozen copy of the requested training checkpoint per evaluation directory |
| `evaluate` | `COMPLETE` and 40 test results for each of A0, A7, A15 and A22 |
| `eager4d.paper` | One new CSV with three metric rows and four evolution measures per row |

The preflight checks tool imports, paths and key presence. It does not make a
model request, test GPU execution or validate the contents of the checkpoint
directory. Keep the original training directory unchanged during evaluation.
Each held-out case receives one candidate. Evaluation never updates training.

### Run outputs

See [training budget](VIDEOS.md#training-budget) for the shared settings and cost considerations.

Inspect `protocol.json`, `progress.json`, `snapshots/`, `abstraction/` and
`scores/` under each `runs/<name>/run/`. Flow, Track and Video QA supply
training feedback. Agent QA measures retained reference understanding.
Use `python -m eager4d report "${run}-eval-A22"` for diagnostics on one
completed checkpoint. Its `scores/stability.json` describes dispersion and
coverage. Paper stability uses changes across four checkpoints. See the
[metric definitions](EVALUATION.md).

<a name="ablations"></a>

### Ablations

Repeat README steps 3–5 for each row. **Replace** the two variable assignments
at the start of step 3. The distinct names keep the 20 evaluation directories
and five result files separate. Use identical data order, models and budgets.

| Table 3 method | Bash assignments | Output |
| --- | --- | --- |
| EAGER4D | `variant=eager4d run=train22` | `runs/train22-results.csv` |
| Dream-RSI | `variant=dream-rsi run=baseline` | `runs/baseline-results.csv` |
| HEG only | `variant=heg-only run=graph` | `runs/graph-results.csv` |
| w/o CCSE | `variant=without-ccse run=no-ccse` | `runs/no-ccse-results.csv` |
| w/o AEE | `variant=without-aee run=no-aee` | `runs/no-aee-results.csv` |

The final [aggregation](EVALUATION.md) reads only completed runs
from a single training protocol. Preserve missing measurements. The archived
summaries cover these five configurations only.

<a name="troubleshooting"></a>

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| Missing `PIL`, NumPy or OpenCV | Activate `.venv`, install `requirements.txt` with that Python and rerun tests. |
| Missing or mismatched Gitlinks | Confirm the `release` checkout and run `git submodule update --init`. Keep the pinned revisions. |
| Missing `annotation.json` or changed asset | Confirm the root, `id` and exact export. Rerun the data check. A video alone is insufficient. |
| Missing executable or Python import failure | Run each configured Python with `-c 'import sys; print(sys.executable)'`. Recreate environments that still reference a previous installation path. |
| `check` returned successfully but a credential flag is false | Export the corresponding secret in this shell. Repeat `check` before execution. |
| `Use a fresh run name` | Inspect the existing run with `status`. Pick a new name for a new configuration. Do not edit frozen files. |
| Interrupted training | Inspect `progress.json` and the last attempt. Repeating the same execution can reuse verified steps but can also incur charges. |
| FVD detector mismatch or missing PyTorch | Verify the SHA-256 above and use the scorer Python with OpenCV, NumPy and PyTorch. |
| Incomplete comparison or existing CSV | Check all four statuses and 40 results per checkpoint. Use a new filename. Never fill missing values with zeros. |

After the last paid command, remove the keys from the shell.

```bash
unset OMNI4D_AGENT_API_KEY OMNI4D_JUDGE_API_KEY
```

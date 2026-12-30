# Run the paper method on your own videos

[English quick start](../README.md#videos) · [中文快速开始](../README.zh-CN.md#videos) · [Runtime](REPRODUCE.md#runtime) · [Method](METHOD.md)

Both personal input modes work without a separate Omni4D-Evolve checkout.
The dataset switches on `python -m eager4d prepare` and `prepare-test`
change input handling only. Every mode calls the same
[experiment](../eager4d/evolution/experiment.py),
[training and frozen evaluation loop](../eager4d/evolution/formal.py) and
[pinned Dream-RSI engine](../third_party/dream-rsi).
There is no CPU search approximation, generated quiz or substitute metric.
The learned artifacts update the harness, with the model weights fixed.

| Input option | Expected files | Available feedback |
| --- | --- | --- |
| `--videos folder` | Your MP4s, sorted by filename ignoring case | Native reference-based measurements including semantic DINOv3, Flow and Track when computable |
| `--exports folder` | Your reviewed exports with questions and masks | Same measurement path as the paper, including reviewed QA and dynamic masks |
| Neither | The authorized exports matching the paper manifests | Original 22/40 protocol and four-checkpoint aggregation |

A raw MP4 provides no reviewed QA or object masks. Video QA, Agent QA,
Dynamic IoU and dynamic recall remain missing. The pinned tracker uses its
unmasked query grid without a mask. Its sampling can therefore differ from
an annotated run on the same video. Missing measurements never count as
zero. Use `--exports` if you want all feedback channels. A personal dataset
cannot reproduce the published scores or enter the paper aggregation.

## 1. Choose your machine

For the experimental GPU container, follow the [Docker worker guide](DOCKER.md#gpu-worker).
The instructions below use a native installation.

The [worker](REPRODUCE.md#runtime) requires Linux, NVIDIA CUDA, the original
Blender/Codex environment, isolation tools and both pinned Git submodules.
Use a dedicated unprivileged environment for agent-generated code. On Windows
or macOS use the same worker via SSH. Local inspection only needs Python 3.12
and the packages in `requirements.txt`. No CUDA, model keys or submodules
are needed on the client.

Create `data/mine/train/` and `data/mine/test/`. Start with two different
short videos named `01.mp4` and `02.mp4` in train and an independent video
in test. Use ordinary decodable MP4 clips with multiple frames. Check the
local order and SHA-256 identities with the following commands.

```text
python -m pip install -r requirements.txt
python -X utf8 -m eager4d.videos inspect data/mine/train
python -X utf8 -m eager4d.videos inspect data/mine/test
```

Keep all cuts of a recording in one split. The loader detects byte-identical
duplicates. For re-encodings and multiple cuts also supply `sources.json`
in each split directory, mapping every filename to a stable recording ID.
For example, a training directory with two cuts of one event can use
`{"01.mp4":"recording_a","02.mp4":"recording_a"}`. The same recording ID in
Test will block preparation. Without this information, different edits of
one source cannot be recognized reliably.

## 2. Set up the worker

Use the [controller setup](REPRODUCE.md), [runtime](REPRODUCE.md#runtime),
[scorer weights](REPRODUCE.md#weights) and [service configuration](REPRODUCE.md#services).
Skip the private data download and paper split checks. I3D is only needed
for cohort FVD. Copy `configs/example.toml` to the ignored `configs/local.toml`.
Use absolute tool paths. Supply `OMNI4D_AGENT_API_KEY` on the worker.
For MP4-only runs leave the two judge placeholders in the template unchanged.
Reviewed data also requires the judge settings and `OMNI4D_JUDGE_API_KEY`.

On a remote setup, copy only the authorized inputs to a fresh directory on
your worker. For example, if the worker SSH alias is `gpu` and its checkout
is `/work/Omni4D`, run these commands from the client. Confirm the destination
and replace both example names first.

```text
ssh gpu "mkdir -p /work/Omni4D/data"
scp -r data/mine gpu:/work/Omni4D/data/
python -m eager4d.videos remote --host gpu --repo /work/Omni4D verify
python -m eager4d.videos remote --host gpu --repo /work/Omni4D prepare mine --videos data/mine/train
```

The client runs `.venv/bin/python -m eager4d` on the worker. It forwards
arguments only. It never transfers local keys or creates a second training
loop. In the following commands replace `python -m eager4d` with
`python -m eager4d.videos remote --host gpu --repo /work/Omni4D` if using
this client. Paths are on the worker. Non-interactive SSH must have the
required tools on PATH and credentials supplied by the worker environment.
Alternatively sign in via SSH and run the following steps there. Use a
persistent worker terminal for long jobs. Do not prepare a run twice.

### Training budget

Set the top-level `train_candidates` field in the worker's `configs/local.toml`
before preparing a run. Replace the existing line to try five candidates.

```toml
train_candidates = 5
```

Use a positive integer. Omitting the field preserves the paper default of
three. This is a ceiling per training video. A policy may stop early.
One candidate allows no comparison or refinement within the video.

| Training candidates | Search width | Maximum completed reconstructions per training video |
| --- | --- | --- |
| 1 | 2 | 3 |
| 3 (paper) | 2 | 9 |
| 4 | 2 | 12 |
| 5 | 3 | 15 |

Dream-RSI keeps one refinement level. Each branch can contain a root and one
refinement. Starting at five candidates, the worker increases the width to
the smallest value that fits the budget. Each candidate can complete up to
three reconstructions. Larger budgets can increase API charges and GPU time.

`prepare` displays the effective settings and freezes them in
`runs/<name>/run/protocol.json`. Use a new run name for a different budget.
`prepare-test` records the source training budget in `train_candidates`
and fixes its own `candidate_budget` at one, regardless of later edits to
the local configuration.

## 3. Prepare, check and train

Run from the worker checkout root with the controller environment activated.
Preparation copies the videos without transcoding and freezes input hashes.
Check that the displayed order matches `runs/mine/run/source_contract.json`.
The input check decodes the prepared references using FFprobe.

```text
python -m eager4d prepare mine --videos data/mine/train
python -m eager4d check-data mine
python -m eager4d check mine
python -m eager4d status mine
```

Expect `PREPARED`, `INPUTS_CHECKED` and `CHECKED_NO_MODEL_CALLS`. Confirm
the checkpoint directory and the required credentials are present. The
checks do not verify API connectivity or successful GPU rendering.

**Execution can incur charges and send video frames and prompts to your
configured services.** Keep the host isolated and the run private.

```text
python -m eager4d train mine --execute
python -m eager4d status mine
```

For two videos expect A0, A1 and A2. For N videos the final checkpoint is AN.
Use a fresh run name for new inputs, settings or code. Re-running a partially
completed experiment may reuse verified work but can incur additional charges.
Never edit frozen files.

## 4. Test a frozen checkpoint

For the two-video example, select A2. Repeat with a new evaluation name
and A0 to compare against the initial harness. The execution command may
incur charges. Do not reuse training clips.

```text
python -m eager4d prepare-test held --source runs/mine/run --version A2 --videos data/mine/test
python -m eager4d check-data held
python -m eager4d check held
python -m eager4d evaluate held --execute
python -m eager4d status held
python -m eager4d report held
```

The test run copies a verified snapshot and evaluates each video with one
candidate. It never writes training proposals or updates the source. Inspect
`runs/held/run/scores/rsi_scores.csv` and `scores/stability.json`. Missing
metrics have incomplete coverage.

## 5. Inspect the method

| Stage | Behavior to verify |
| --- | --- |
| [Search](../eager4d/evolution/entry.py) | By default the frozen policy runs through Dream-RSI with width two, one refinement level and up to three Train candidates. Each candidate has a limit of three completed reconstructions. Only a same-video refinement can inherit the parent solution. |
| [Scoring](../eager4d/evolution/native_worker.py) | The same Codex and Blender worker produces the world. Scores come from the frozen external scorer view. Only `semantic_dinov3` goes to the search evaluator. Check `selected.json`, `feedback.json` and `outer_metrics.json` separately. |
| [Learning](../eager4d/class_meta.py) | Attempt evidence, semantic summary, HEG update, AEE recipe and CCSE calibration precede the policy improver. Inspect `abstraction/A1/`, `learning/A1/` and the next task's `method_exposure.json`. |
| [Replay](../eager4d/evolution/hooks.py) | Native discovery compares the incumbent and proposed policy using accumulated traces. Inspect `replay/` and `snapshots/A1/policy.py` alongside the frozen graph, evaluator and recipe. |

### Supplying reviewed feedback

Replace `--videos` with `--exports` and point it at a directory containing
one subdirectory per case in filename order. Each must follow the
[export layout](REPRODUCE.md#data) with `reference.mp4`,
`annotation.json`, `export/provenance.json`, `export/qa.json`,
`export/dynamic_mask.npz` and `masks/`. Use your own unique case, event and
video IDs. For this adapter use simple alphanumeric IDs with underscores
or hyphens. Use directory names as keys in `sources.json`.
The annotation and provenance must agree. Personal exports require every
frame reviewed, matching frame dimensions and timestamps, a binary uint8
dynamic union mask of shape (frames, height, width) and real reviewed
Yes/No questions with unique IDs and valid inclusive frame windows.
Never fill missing labels with placeholder values. Use the MP4 path when
labels are unavailable. Benchmark-only partial review exceptions stay
restricted to the original manifests.

The earlier simplified video backend has been removed. Its JSON policies
and checkpoints are incompatible with the native method. Start a new run
and keep any previous artifacts separate.

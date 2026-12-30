# EAGER4D with Docker

Run commands from the root of a `release` checkout. Use Docker with BuildKit.
The [root Dockerfile](../Dockerfile) has two paths. Both fetch the two public
submodules at their pinned commits during the build. No private Git credentials
or model keys are needed by the builder. Keep locally built images private
pending review of [third-party redistribution rights](../THIRD_PARTY.md).

| Image | Use | Runtime requirements |
| --- | --- | --- |
| `eager4d:offline` (default) | Demo, split inspection, Table 3 replay, input validation and tests | CPU, no network or keys |
| `eager4d:gpu` (experimental) | Reconstruction, training, frozen evaluation and scoring | Linux x86-64, NVIDIA GPU and container runtime, compatible host isolation, local weights and a model service for real runs |

## Offline checks

```bash
docker build -t eager4d:offline .
docker run --rm --network none eager4d:offline
docker run --rm --network none eager4d:offline python -m eager4d verify
docker run --rm --network none eager4d:offline python -m eager4d.paper --table3
docker run --rm --network none eager4d:offline python -m unittest discover -s tests -v
```

The default demo is `MOCK_ONLY`. Table 3 reads archived statistics. Neither
command trains a model or generates new reconstructions. To inspect your clips
without copying them into the image, mount just the input folder.

```bash
docker run --rm --network none --mount "type=bind,src=$PWD/data/mine/train,dst=/clips,readonly" \
  eager4d:offline python -m eager4d.videos inspect /clips
```

## GPU worker

Use a dedicated worker with the NVIDIA Container Toolkit, a CUDA 13.0-capable
driver and enough build storage for two upstream images and compiled CUDA
extensions. Use the local Docker engine builder so it can see locally tagged
base images. The [build script](../docker/build-gpu.sh) uses Git archives of
the pinned 4DCodeBench revision for the simulation and scorer builds, then
selects the `gpu` target. Run the checks before supplying keys or private inputs.

```bash
bash docker/build-gpu.sh
docker run --rm --gpus all eager4d:gpu
```

The default GPU command runs the upstream Cycles render and CUDA checks,
checks the scorer's CUDA access and exercises the same Bubblewrap and Landlock
wrapper used by the agent. It makes no API calls. This check does not validate
model connectivity, checkpoint contents or a training iteration.

Many container policies restrict nested user and mount namespaces. If the
sandbox check fails, use a worker whose host policy permits these operations,
or follow the [native worker setup](REPRODUCE.md#runtime) in an isolated VM.
Keep the isolation checks enabled. Do not grant privileged mode or mount the
Docker socket. The GitHub offline job does not build or test the GPU target.

### Train with two videos and test with one

1. Prepare `data/mine/train/01.mp4`, `data/mine/train/02.mp4` and an independent
   `data/mine/test/03.mp4` as described in the [video guide](VIDEOS.md).
2. Download the [scoring checkpoints](REPRODUCE.md#weights) on the host into
   `checkpoints/`. Skip I3D for personal videos. Keep download credentials on
   the host.
3. Copy the template to a new, ignored file. Edit `agent_url` and `agent_model`
   for a compatible [Responses API](REPRODUCE.md#services). Keep the template's
   three executable paths and relative data paths. These refer to locations
   inside the image. Plain MP4 inputs can keep both judge placeholders.

```bash
cp -n configs/example.toml configs/local.docker.toml
```

Mount only the intended inputs. The image runs as UID 10001, which needs read
access to those files. Use a private Docker volume to keep snapshots between
sessions. Reuse the same volume and paths to resume an experiment.

```bash
docker volume create eager4d-runs
docker run --rm -it --gpus all --shm-size=8g \
  --mount "type=bind,src=$PWD/configs/local.docker.toml,dst=/opt/eager4d/configs/local.toml,readonly" \
  --mount "type=bind,src=$PWD/data/mine,dst=/opt/eager4d/data/mine,readonly" \
  --mount "type=bind,src=$PWD/checkpoints,dst=/opt/eager4d/checkpoints,readonly" \
  --mount type=volume,src=eager4d-runs,dst=/opt/eager4d/runs \
  eager4d:gpu bash
```

Inside the container, start with a fresh run name. Run each step separately
and check its output. The controller uses Python 3.12. Simulation and scoring
use the separate interpreters from the pinned upstream images.

```bash
python -m eager4d prepare mine --videos data/mine/train
python -m eager4d check-data mine
python -m eager4d check mine
```

**Paid execution sends frames and prompts to your provider.** Enter the
agent key only inside a private interactive session. For reviewed exports,
also configure the judge and supply `OMNI4D_JUDGE_API_KEY`. Never put keys in
the Dockerfile, build arguments, TOML file or shell history.

```bash
set +x
read -rsp 'Agent API key: ' OMNI4D_AGENT_API_KEY
echo
export OMNI4D_AGENT_API_KEY
python -m eager4d train mine --execute
python -m eager4d status mine
```

Wait for `COMPLETE` and confirm A2 is available. Then evaluate the frozen A2
on the independent clip. Reopen the same volume with a new test name and
`--version A0` for the initial policy comparison.

```bash
python -m eager4d prepare-test held --source runs/mine/run --version A2 --videos data/mine/test
python -m eager4d check-data held
python -m eager4d check held
python -m eager4d evaluate held --execute
python -m eager4d report held
unset OMNI4D_AGENT_API_KEY
```

Results live in the volume under `/opt/eager4d/runs/held/run/scores/`.
For personal videos, missing QA and mask metrics remain unavailable.
For the separate 22/40 paper protocol use the [original exports](REPRODUCE.md#data)
and [paper procedure](../README.md#training). Mount the full authorized data
root at `/opt/eager4d/data`. Set the host variable `OMNI4D_ROOT` to a trusted
[benchmark checkout](EVALUATION.md#companion) containing only
public benchmark files. Add these options before the image name.

```bash
  --mount "type=bind,src=$OMNI4D_ROOT,dst=/benchmark,readonly" \
  -e OMNI4D_ROOT=/benchmark \
```

Inside the container, run `python -m eager4d.paper --check-benchmark` before
preparing the paper inputs. Run fresh I3D aggregation with
`/opt/scorer/bin/python -m eager4d.paper` to use the image's GPU PyTorch.

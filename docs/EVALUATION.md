# EAGER4D paper results

## Recompute Table 3 from archived statistics

From the repository root, run

```bash
python -m eager4d.paper --table3
python -m eager4d.paper --table3 --csv table3-results.csv
```

This recomputes Table 3 for all five variants from [archived summaries](../eager4d/paper/metadata/table3.json).
It requires no videos, model access or GPU.

<a name="companion"></a>

## Connect Omni4D-Evolve

From the EAGER4D root, clone [Omni4D-Evolve at `beb69af`](https://github.com/heyuting395-design/Omni4D/tree/beb69afa6acb6ee48ba6784813e0cc0b3a928ee6)
once. EAGER4D uses the benchmark modules directly. The separate baseline
setup is only needed to run the benchmark's own baselines.

```bash
git clone --no-checkout https://github.com/heyuting395-design/Omni4D.git ../Omni4D-Bench &&
git -C ../Omni4D-Bench checkout --detach beb69afa6acb6ee48ba6784813e0cc0b3a928ee6 &&
export OMNI4D_ROOT="$(cd ../Omni4D-Bench && pwd)"
python -m eager4d.paper --check-benchmark
```

For an existing checkout, set `OMNI4D_ROOT` to its root in each shell.
In PowerShell, use `$env:OMNI4D_ROOT = "C:\path\to\Omni4D-Bench"`.
The check verifies the [pinned files](../eager4d/paper/metadata/companion.json)
and maps `train/<n>` and `test/<n>` to the paper IDs by dynamic-mask hash.
It checks scene order and checkpoints, not the video or QA files. Paper runs
require the [original exports](REPRODUCE.md#data), not `omni4d_dataset`.
Keep the benchmark code path separate from the data directory.

From the EAGER4D root, use `python -m eager4d.paper` to list the scene order.
Use `python -m eager4d.paper --data data` to validate the original exports.
Omni4D-Evolve provides the data loader, FVD worker and statistics for new runs.
The [EAGER4D adapter](../eager4d/paper/results.py) reads the four frozen runs
and passes only the selected renders and matching references to the FVD worker.

## Score four new runs

Use the four frozen checkpoints from the [same training run](../README.md#training).
Install NumPy, OpenCV and PyTorch, then [download and verify the I3D detector](REPRODUCE.md#weights).

```bash
run=train22
python -m eager4d.paper \
    --runs "runs/${run}-eval-A0/run" "runs/${run}-eval-A7/run" \
           "runs/${run}-eval-A15/run" "runs/${run}-eval-A22/run" \
    --weights checkpoints/i3d_torchscript.pt --device cuda:0 --csv "runs/${run}-results.csv"
```

Replace `train22` with your run name. Use a new CSV path for each report.
The evaluator requires complete results for the same 40 scenes at all four
checkpoints. Use the same detector and runtime for all four.

## Definitions

- **FVD** uses 16 uniformly sampled RGB frames per clip, with rounded
  indices including the endpoints. The detector performs rescaling and
  resizing. The distance uses population covariance and a low-rank SVD over
  40 feature vectors per distribution. Utility is $F_0/(F_0+\mathrm{FVD})$
  with $F_0=2155.459732578327$, the fixed historical normalization scale.
- **Dynamic IoU** measures dynamic-region alignment. **GeoPhys DINOv3**
  measures physical plausibility. Both retain their measured unit interval.
- **Equations 4–7** use the sequence A0, A7, A15, A22. Terminal
  advantage is the final score minus the seed. Average advantage is the
  mean difference from the seed across the three subsequent checkpoints.
  Plasticity averages the positive part of each successive change.
  Stability averages the negative part, including its sign. Zeros enter
  both averages. For the two scene metrics, take these parts per scene
  before averaging. FVD has one utility per cohort and checkpoint.

For complete data, terminal advantage equals three times the sum of
plasticity and stability, up to floating-point error.

## Reported split

[The manifest](../eager4d/paper/metadata/splits.json) contains the 22 evolution tasks in arrival order
and the 40 evaluation scenes in the order of the archived Table 3 cohort.
The loader checks task IDs, video IDs, source groups and video hashes across
the split. Each entry binds an export using content hashes. No annotations
or media are included.

| Key | Purpose |
| --- | --- |
| `id` | Directory name under the local data root |
| `video_id` | Stable scene identifier. Read it as a string. |
| `source_group` | Source identity for split validation |
| `assets`, `video_sha256` | Expected QA export, dynamic mask and video hashes |
| `annotation_digest`, `mask_tree_digest` | Annotation and object-mask integrity |
| `full_frame_review` | Whether the export records review of every frame |

See [data preparation](REPRODUCE.md) for the required layout.

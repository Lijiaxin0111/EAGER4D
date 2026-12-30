# EAGER4D implementation guide

See [personal video training](VIDEOS.md) for your own MP4s or reviewed exports.
Windows, macOS and Linux clients use the same Linux GPU worker.

EAGER4D stands for **Evolving Agents via Graph-structured Experience for 4D Reconstruction**.
Start with [train](../eager4d/evolution/formal.py) to follow one round of Figure 4.

## 5.1 · Hierarchical Experience Graph

The HEG is stored across several linked files. [Hierarchy operations](../eager4d/heg/hierarchy.py)
validate stable class identities and the forest of parent links. Classes
describe observable mechanisms or shared reconstruction challenges.
Conditional directions specify an action, applicability and contraindications.
A case records its judgments and cites attempts. A task can match several
paths. [Class reuse](../eager4d/heg/class_reuse.py) checks whether an
existing parent or operation applies before creating a new one.

| Checkpoint state | Files in `snapshots/Ak/` |
| --- | --- |
| Search policy $\pi_k$ | `policy.py` |
| Semantic history $\mathcal{M}_k$ | `directions/` after summarization |
| HEG $\mathcal{G}_k$ | `mechanism_hierarchy.json`, `class_membership.json`, `class_experience.json`, `class_statistics.json` |
| CCSE instructions $J_k$ | `class_evaluation_guidance.json`, `self_evaluation_rubric.md` |
| AEE recipe $R_k$ | `extractor.json` |

A0 starts with an empty graph. Each checkpoint has a file manifest in
`snapshot.json`. Attempt evidence stays in the run and is linked by ID.

## 5.2 · Graph-conditioned reconstruction

1. [route](../eager4d/reconstruction/routing.py) samples the current public
   video and selects applicable paths, a broad parent or no match.
2. [expose](../eager4d/class_meta.py) expands ancestors and inserts
   conditions, actions, uncertainty and [inherited checks](../eager4d/ccse/class_evaluation.py)
   into the reconstruction prompt. It excludes numerical training outcomes
   and evidence IDs. This applies before the first candidate.
3. [explore](../eager4d/evolution/entry.py) runs the search policy. A
   refinement may additionally inherit a solution from the same video.
   Public-video DINOv3 feedback guides search. The host separately measures
   the final reconstruction. CCSE supplies observable self-checks.

## 5.3 · Evidence-grounded experience evolution

[Training evidence](../eager4d/evolution/evidence.py) includes unsuccessful
attempts. After semantic summarization, [update](../eager4d/class_meta.py)
applies the previous [recipe](../eager4d/aee/layer.py) to the evidence.
The proposed graph update can create, attach, revise, reparent, merge,
split or retire classes. A validated new recipe affects later tasks.
Invalid proposals receive at most three requests in total on the same
evidence. An unresolved rejection blocks improvement and publication.
A valid abstention can retain an existing nonempty graph.

[Equation 10](../eager4d/heg/class_statistics.py) assigns at most one
decisive vote per distinct task and direction. Support contributes +1 and
opposition contributes −1. Conflicting or uncertain votes are tracked
separately. With no decisive votes the mean remains unknown. Membership
counts, votes and measured outcomes have different denominators.

[CCSE calibration](../eager4d/ccse/class_evaluation.py) pools prediction
errors within a task, then across tasks with the same evaluation rule.
The [improver](../eager4d/class_meta.py) receives the new class evidence
in the same round. [Dream-RSI replay](../eager4d/evolution/hooks.py)
selects the policy. The host validates [evaluator delivery](../eager4d/ccse/evaluator_delivery.py)
and freezes the policy and graph together. The procedure updates the
harness without training backbone model weights.

## Table 3 variants

[The registry](../configs/variants.json) drives [module selection](../eager4d/ablation.py).

| CLI variant | HEG | AEE | CCSE |
| --- | :---: | :---: | :---: |
| `dream-rsi` | — | — | — |
| `heg-only` | ✓ | — | — |
| `without-ccse` | ✓ | ✓ | — |
| `without-aee` | ✓ | — | ✓ |
| `eager4d` | ✓ | ✓ | ✓ |

Disabling AEE locks the initial extraction recipe while allowing the graph
and case records to grow. Disabling CCSE retains the backbone's ordinary
visual self-evaluator. The baseline uses the original replay pathway.

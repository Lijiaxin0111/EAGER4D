# Source provenance

See [personal video training](VIDEOS.md) for your own MP4s or reviewed exports.
Windows, macOS and Linux clients use the same Linux GPU worker.

The training and evaluation protocols recorded a common set of 14 method
files and 38 runtime adapter files. The public layout groups those sources
by paper component. Imports, package paths, CLI, error messages, prompt
heading and configuration were adapted for this distribution. The controls
for the five variants follow the experimental ablation implementation.
The method's policy improvement instructions retain their content apart
from the removal of an internal label in the heading.

[provenance.json](../configs/provenance.json) records the original method
and adapter hashes separately from the distributed method and runtime
hashes. Run `python -m eager4d verify` from a Git checkout to check the
distribution and [pinned dependencies](../eager4d/backbone/reconstruction/upstream.py).
The method files have moved and their byte hashes differ from the archive.

Evaluation accepts the complete original full-method manifest or a
compatible training run prepared by this distribution. For new runs the
variant and module configuration must agree with the frozen checkpoint.
Only use trusted inputs and policies. Checksums alone cannot establish
their origin or guarantee numerical equivalence across environments.

The project uses separate run directories, environment-based credentials,
a verified export loader and an external, hash-checked scorer view.
The two upstream repositories remain unmodified Git submodules.
The Git index excludes private runtime data, weights, video, labels,
sessions, trained policies and the review manuscript.

See the [MIT License](../LICENSE) for the project's original code and
[third-party notices](../THIRD_PARTY.md) for its scope and upstream provenance.
Before public distribution, confirm collaborator permissions, terms for
the adapted code and aggregate results, data access arrangements and author
citation. Verify real model and GPU integration in the
intended environment. Distribute the reviewed Git tree with its Gitlinks.

The personal input adapters use the paper search engine, policy replay,
class learning and frozen evaluation. They keep separate input manifests
and exclude personal results from the paper tables. Raw videos lack reviewed
questions and masks. The SSH client delegates to the same Linux worker.
Keep the original checkout for in-progress runs because the adapter hashes
are frozen. Earlier simplified video runs require a fresh start.

## Evaluation provenance

The [paper protocol](EVALUATION.md) retains the original ordered split,
detector and archived Table 3 summaries. The [EAGER4D adapter](../eager4d/paper/)
uses the [reviewed Omni4D-Evolve sources](../eager4d/paper/metadata/companion.json)
for registered inputs and new measurements. Files are hashed after normalizing
CRLF to LF. No benchmark sources, video exports or weights are bundled.

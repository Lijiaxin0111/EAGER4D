# Third-party notices

The [MIT License](LICENSE) applies only to original code in this EAGER4D release
that the contributors are authorized to license. Third-party material
retains its own terms, including upstream code embedded in adapted files.

| Dependency | Fixed revision | Distribution |
| --- | --- | --- |
| [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench) | `6c466be34107d7f388f30f97bf059b68ba1a21b0` | Git submodule. No explicit top-level license file was identified at this revision. Confirm rights before redistributing any upstream material. |
| [Dream-RSI](https://github.com/google-research/dream-rsi) | `8ec35bd2538220517ce1bfca4282db21b8c518db` | Git submodule under the [upstream Apache 2.0 license](https://github.com/google-research/dream-rsi/blob/8ec35bd2538220517ce1bfca4282db21b8c518db/LICENSE). |

Initialize both with `git submodule update --init`. Preserve the Gitlinks
and original source attribution. The registered scorer extensions in
[eager4d/evolution/SCORING_SOURCES.json](eager4d/evolution/SCORING_SOURCES.json)
include matching source fragments and additions. Review their provenance
and redistribution permission together with the adapted benchmark code
before making this candidate public. The runtime creates a separate,
hash-checked scoring view. Upstream Scorer and Checker files remain intact.

The [Omni4D-Evolve benchmark](https://github.com/heyuting395-design/Omni4D) is a separate
dependency for registered paper runs and new benchmark measurements.
Its source is loaded from a user-provided checkout under its own terms.
See the [pinned revision](https://github.com/heyuting395-design/Omni4D/tree/0b55633dac50b42895d98983985404bc98ba16f8) and [setup instructions](docs/EVALUATION.md#companion).

Video data, reviewed exports, model weights, CLI software and provider
access have separate terms. No access or redistribution rights for those
assets are conveyed by this directory.

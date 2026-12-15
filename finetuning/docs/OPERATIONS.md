# Operations and maintenance

## Tests

Run from `grc-bench/finetuning/` with Python 3.11+. The default controller stays
Torch-free. Linux and Windows lightweight CI use the same commands:

```bash
python -m pip install . uv==0.9.17
python -m unittest discover -s finetune/tests -v
python tools/check_handoff.py
```

Optional Torch/native-tokenizer tests explicitly skip when their dependencies or
local fixtures are absent. A passing lightweight suite is not a GPU test. To
exercise the optional CPU model lifecycle, use a separate environment:

```bash
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements/test-cpu.txt
python -m unittest discover -s finetune/tests -v
```

On Windows use `.venv/Scripts/python.exe`. Activate that environment for the
second command. Native serializer checks additionally require pinned tokenizer
fixtures via `QOHERENT_FT_TOKENIZERS`; provide `QOHERENT_FT_TOKENIZERS` as a JSON object mapping profile names to
pinned local tokenizer folders, such as `{"qwen3-4b":"/data/tokenizers/qwen3-4b"}`.
No workspace-specific fixture paths are assumed. The optional 100,000-record ingestion check runs
with `QOHERENT_FT_SCALE_TEST=1` (set it in your shell before the test command).
It is CPU-only and intentionally excluded from routine quick checks.

CI validates source installation, lightweight tests, manifests, notebook syntax
and default GPU gates. It never provisions a VM, trains a model, downloads private
data or starts the independent benchmark. Follow the explicit quickstart GPU
steps for a teammate pilot, retain `check.json`, `result.json`, export checksums
and `probe.json`, then report the exact commit and environment.
The quality-gate tests additionally exercise raw evaluator-file collection,
repetition/limit/task-regression rejection, incomplete grading, artifact changes
and failure exit codes. They use synthetic CPU fixtures, not new model-quality
runs. The qualified `finetune/` runtime bytes remain unchanged; the new CPU
tools live under `tools/` and ship in the repository/source archive, not the
v0.1.0 wheel. No new published release is created by this change.

## Benchmark integration boundary

From `grc-bench/`, run `./gb test tests/test_finetuning_handoff.py` in the original
pinned evaluation environment. These checks verify separate package ownership,
unchanged qualified runtime bytes, native-template/server pins, existing final
configuration IDs and documentation links. The fine-tuning CI also runs these
CPU-only boundary checks in its own lightweight environment. That CI does not
replace GNU Radio/sandbox regression tests or the existing full benchmark.

## Adding models and support

The five explicit profiles and measured support scope are listed in the
[setup guide](../README.md#supported-profiles). New architectures need a separate
change: immutable model revision, compatible runtime, loader/backend, native
chat/tool serialization and masks, LoRA targets, dtype, export and parser settings.
Add CPU/native-tokenizer checks before real full-context GPU preflight, short
training, interrupted recovery, export/reload and native probe qualification.
Record hardware, code/model/runtime fingerprints and limits. Model quality is
measured with held-out data and the existing benchmark, never inferred from a smoke run.

## Release process

Versioned delivery: [finetuning-v0.1.0](https://github.com/DaWanAnOnli/grc-bench/releases/tag/finetuning-v0.1.0),
package `qoherent-ft` 0.1.0. The benchmark's `v1.0` tag is separate.
Future releases follow this order: review changes and CI, approve and merge,
identify the exact merged SHA, tag that commit, build and verify, then publish.
Do not change benchmark tags or publish a moving branch tip as a release.

From `grc-bench/finetuning/` with `uv==0.9.17`:

```bash
# Review build: committed Git source only; output must be outside the checkout.
python tools/build_release.py --ref HEAD --out /absolute/path/review-builds
# Published assets: use the exact scoped tag, after maintainer approval.
python tools/build_release.py --ref finetuning-v0.1.0 --release --out /absolute/path/release-builds
```

The builder emits a wheel, training source archive, `RELEASE.json` and
`SHA256SUMS`. It verifies the wheel's qualified runtime fingerprint and excludes
dirty local edits, benchmark items, private datasets, weights and generated outputs.
It never pushes a tag, merges or publishes. CI uploads review artifacts separately.
A merge/squash changes the source commit: rebuild final assets from the merged/tagged
SHA, even if source files are identical to a review build.

New source archives contain `finetuning/`, including the training guide, examples
and expected-output requirements. Work from that directory. Historical release
refs retain their original additional guide for compatibility. It excludes the benchmark engine/items; full evaluation
uses the complete repository. The wheel alone excludes notebook/examples.

Before publication, install the wheel in a clean lightweight controller, check
`doctor`/`models`, verify checksums and source-archive contents, run its handoff
checks/tests and CPU synthetic preparation, then check CI. Publish assets with
release notes stating supported scope, known limits and private-data/model access.
No credentials, full run snapshots or raw benchmark answers belong in the release.

Keep package version and `finetune/assets/project.toml` aligned. Runtime changes
require version/fingerprint review and appropriate requalification. Original
qualification JSON remains historical evidence; rebuilt wheel checksums are distinct.

## Reporting problems

Provide the exact commit/version, profile, OS/GPU/driver, command, error and relevant
status files. Prefer synthetic reproductions. Keep private data, keys and raw
benchmark answers out of public issues. Investigate checksum/identity failures
rather than bypassing them. Existing evaluation setup failures are recorded in
[results](RESULTS.md#evaluation-regression).

## Documentation-only changes and the published release

The current repository presents evaluation and fine-tuning as two workflows.
`finetuning-v0.1.0` retains its original tag, assets, guide paths and checksums.
Use its own instructions when running that exact release. New review archives
use the consolidated training guide and link to the evaluation workflow in the
full repository. Do not republish v0.1.0 assets to change documentation layout.

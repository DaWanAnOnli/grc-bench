# Fine-tuning and final-model handoff

Everything needed for the reusable training pilot is now in GRC-Bench under
`finetuning/`. Evaluation still starts at the root `./gb` launcher. Keep the
training controller, model runtimes and GRC-Agent evaluation environment separate.

Review candidate: [PR #1](https://github.com/DaWanAnOnli/grc-bench/pull/1), on
[handoff/finetuning](https://github.com/DaWanAnOnli/grc-bench/tree/handoff/finetuning).
After approval, distribute the exact tagged release commit. The proposed tag is
`finetuning-v0.1.0`; it is not published yet. Record `git rev-parse HEAD` before
each pilot/evaluation. See the [release checklist](../../finetuning/docs/release.md).

## Send to the pipeline-pilot teammate

1. The branch link above and the [quickstart](../../finetuning/docs/quickstart.md).
2. The [qualification matrix](../../finetuning/reports/pipeline-validation/README.md).

No separate ZIP, private dataset or trained weights are required for the
synthetic pilot. The repository contains Q&A + trace examples, a two-update
recipe helper and a notebook. Setup downloads pinned public model weights and
runtimes. Start with Qwen3-4B; Nanbeige is the second engineering-qualified option.

Use Linux x86_64, Python 3.11+, internet access, an approved NVIDIA GPU/driver and
local SSD. GPU qualification used an A100 80 GB. Allow approximately 100 GB free
scratch space; Qwen HF export requires 20 GiB available host RAM. CPU preparation
also works on Windows; actual GPU training requires Linux. Optional private
backups require the teammate's own credentials; do not share tokens or SSH keys.

Return the Git commit, OS/GPU/driver, commands/errors, `prepared/report.json`,
`check.json`, `result.json`, `export-hf/checksums.json` and `export-hf/probe.json`.
The expected probe has `valid_native_tool_call: true`. Stop/hibernate rented
compute when done or when further compute is not needed. This pilot verifies
software operation, not model quality. Teammate success has been reported; the
[verification record](../../finetuning/reports/pipeline-validation/teammate-verification.json)
awaits the exact model, commit, hardware and stages. No specific fresh-OS/Colab
coverage is inferred from that report.

## Send to the final-model evaluator

1. The same branch and the [evaluation handoff](../../finetuning/docs/evaluation-handoff.md).
2. Viewer access to the [final Nanbeige folder](https://drive.google.com/drive/folders/1rzlRsBJUPHpE8hT54pe0__cS1CxhUd2c).
   Start with **`Nanbeige-Q8_0.gguf`**.
3. The [artifact manifest](../../finetuning/models/final-nanbeige/manifest.json)
   with filenames, sizes, SHA-256 checksums and provenance.

Use the existing pinned benchmark/agent/sandbox and declared protocol. The
benchmark configuration is `nb-q8-final` (or `nb-q4-final` for Q4); the artifact
candidate is `nanbeige-final-core-v1`, and the server alias is `nanbeige42`.
These names serve different purposes. No adapter, private training dataset or
original base weights are needed to evaluate a merged GGUF. Do not pass a
synthetic smoke-test model off as the final candidate.

Return aggregate F/A outcomes, graded knowledge results, failures and the exact
protocol/hardware/model hash/revisions. Keep raw answers and episodes in approved
private storage. Independent full-benchmark evaluation and formal knowledge
grading remain pending. The [development report](../../finetuning/reports/model-development/README.md)
contains small DEV results only.

## Later training on actual Qoherent data

Separately arrange authorized access to the approved private release and paired
split metadata. Follow the [data policy](../../finetuning/docs/data.md); benchmark
items are not training inputs, held-out splits remain held out and optional
recovery data stays separate. Historical experiment scripts remain in the original
model-development repository, not the evaluation runtime.

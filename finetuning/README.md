# Fine-tuning with Q&A and tool traces

This repository contains an installable package, guided notebook and small
**synthetic** Q&A/tool-trace examples. It contains no model weights, private
training release, credentials, or benchmark answers. Internet access is needed
for the pinned Python runtimes, dependencies and public model weights.

Start with Linux x86_64, Python 3.11+, an NVIDIA driver visible in `nvidia-smi`,
and local SSD space. Our GPU checks use an A100 80 GB. Allow roughly 100 GB free
scratch space for runtimes, caches, exports and backup staging. Other GPUs must
pass the full-context check; minimum profile VRAM is only a screening estimate.
The VM used NVIDIA driver 570.195.03. The locked Qwen runtime uses CUDA 12.8;
Nanbeige uses CUDA 12.1, so the driver must support the selected runtime.
HF merge/export also needs available host RAM: the current profile checks require
20 GiB for Qwen3-4B or 16 GiB for Nanbeige, in addition to disk/VRAM.
See the [qualification matrix](docs/RESULTS.md#software-qualification) for measured results and remaining limitations.

## Supported profiles

| Profile | Measured engineering coverage |
| --- | --- |
| `nanbeige-3b` | A100 16K preflight, short training, verified recovery, HF/Q8 native probes |
| `qwen3-4b` | Same coverage; recommended default for the synthetic pilot |
| `north-mini-code`, `qwen3-8b`, `llama31-8b` | Experimental profiles; not GPU-qualified in this reusable engine |

Single NVIDIA GPU on Linux x86_64; CPU preparation also supports Windows.
No multi-GPU training or arbitrary architecture support is claimed. Read each
model's access/license requirements; Llama requires gated access.

A two-update synthetic run verifies software operation, not model quality.
The December 14 full-comparison summary identifies **final Nanbeige checkpoint
308 at Q4_K_M** and reports worse results than base in K/F/A. Retain the base;
the final export remains available for reproduction. This is separate from the
earlier December 11 unqualified teammate feedback. See
[results and qualification](docs/RESULTS.md) and the new
[quality acceptance step](#quality-acceptance-before-full-evaluation).

## Navigation

- [Technical API, data schema, masking and recovery](finetune/README.md)
- [Evaluation workflow](https://github.com/DaWanAnOnli/grc-bench/blob/main/docs/EVALUATION.md)
- [Results and qualification](docs/RESULTS.md)
- [Tests, extending support and release maintenance](docs/OPERATIONS.md)

## Keep evaluation and training environments separate

Run these commands from `grc-bench/finetuning/`. Do not install Torch, the training
package or its dependencies into GRC-Agent's `.venv`. For benchmark commands,
return to `grc-bench/` and use the existing `./gb` launcher with its pinned agent.
No benchmark items are ingested automatically as training data.

## Documentation version

This guide is the current repository workflow. The published `finetuning-v0.1.0`
release is immutable and retains its original document layout. Use the scripts
and maintenance instructions from the version you check out. This documentation
simplification does not replace its assets or claim new GPU qualification.
The quality-gate tools below are a **subsequent source change**, not included in
that published release or its wheel. Use the reviewed repository commit for
those tools. Their CPU tests do not add GPU qualification.

## Install in a clean controller environment

Use the reviewed repository checkout and record its exact source commit. The
commands below use current `main` after the corresponding PR has been approved
and merged; PR reviewers should check out that PR's exact commit instead:

```bash
git clone https://github.com/DaWanAnOnli/grc-bench.git
cd grc-bench/finetuning
git rev-parse HEAD
```

The [release](https://github.com/DaWanAnOnli/grc-bench/releases/tag/finetuning-v0.1.0)
also provides the installable wheel, training source archive and checksums.
Repository checkout is the recommended delivery for the complete workflow.
To reproduce the older published engineering pilot, check out
`finetuning-v0.1.0` and use its own guide; it predates the quality gate.

Then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install . uv==0.9.17
export HF_HOME="$PWD/cache/hf"
export QOHERENT_FT_CACHE="$PWD/cache/runtimes"
export CUDA_VISIBLE_DEVICES=0
qoherent-ft doctor
qoherent-ft models
```

The controller does not require Torch. `setup` installs the separate pinned
tokenizer and GPU environments. Keep caches and active runs on the local SSD.
The experimental model labels are intentional; use the profile-specific
validation record to see which paths have actually been exercised.
Read the model's license and obtain any required access before downloading.

## CPU preparation first

```bash
qoherent-ft init --model qwen3-4b --qna examples/finetune/qna.csv --traces examples/finetune/traces.jsonl --out runs/smoke
python examples/finetune/configure_smoke.py runs/smoke
qoherent-ft plan runs/smoke
qoherent-ft setup --model qwen3-4b
qoherent-ft prepare runs/smoke
```

For Nanbeige, replace `qwen3-4b` with `nanbeige-3b` in **every** model-specific
command below (CPU setup, GPU setup and any recovery setup), and choose a new
run directory for the second model.
Review `config.yaml`, `prepared/report.json` and `prepared/review.jsonl`.
Expected for these examples: six serialized conversations, four train and two
validation, with zero quarantined, excluded, duplicate or over-context records.
User/tool turns are context; the positive assistant turns carry loss.

```bash
qoherent-ft accept runs/smoke --reviewed
```

Never edit data/model/template/context after preparation. Create a new project
when those change. The helper sets **two optimizer updates**, not a quality run.

## Explicit GPU check, short training, HF handoff

```bash
qoherent-ft setup --model qwen3-4b --gpu
qoherent-ft check runs/smoke
qoherent-ft train runs/smoke
qoherent-ft status runs/smoke
qoherent-ft export runs/smoke --format hf
qoherent-ft verify-export runs/smoke/export-hf
```

The check performs a real 16K-token backward pass, optimizer update and adapter
save/reload. Training still starts fresh. Strict deterministic execution is
enforced; unsupported operations fail instead of silently changing the policy.

A successful run has `check.json`, `result.json`, complete checkpoint markers,
and `export-hf/checksums.json`. Successful verification writes
`export-hf/probe.json` with `valid_native_tool_call: true` and an echo call with
`text: READY`. It executes no generated tool and reports no accuracy score.
The probe uses greedy decoding. A base model's sampling defaults can produce
informational warnings that those settings are ignored during this check.
The HF export includes model, tokenizer, template, inference settings and
provenance. A recipient needs only that complete export directory, this package,
and its GPU runtime to run `verify-export`; the private training project is not
required. `probe <project>` runs the same synthetic check from a training project.

The smoke recipe's one-hour process allowance starts at the first GPU action
and includes downtime. The VM remains billable after a process stops; hibernate
or terminate it manually when finished. Do not leave an idle rental running.

## Your real data

Use a new directory and omit `configure_smoke.py` for actual training. Supply
your own reviewed Q&A CSV/JSONL and structured trace JSONL, or use
`--dataset /path/to/approved-release --preset qoherent`. Review exclusions and
all configuration before preparation. Core data and optional recovery data stay
separate. Supplied validation/test splits remain held out. See
[pipeline reference](finetune/README.md) for schema, masks, grouping and recipe details.

## Quality acceptance before full evaluation

**Exported does not mean quality-approved.** Training still selects its candidate
by validation loss; `result.json`, an echo probe and export checksums establish
engineering stages only. Before promoting that candidate to full evaluation,
run this CPU gate against real, scored DEV generations from the existing
[evaluation workflow](../docs/EVALUATION.md). It executes no model or tool.
It does not modify the training loop, automatically test every checkpoint, or
amend the registered TEST protocol. Reject a bad candidate; do not keep training
or select another checkpoint by looking at TEST results.

1. Copy [spec.example.json](examples/quality/spec.example.json) outside Git to a
   private working folder. Replace all placeholders with actual versions/settings
   and reviewed **DEV** item IDs. Each `items` entry is
   `{"tier":"A","item_id":"your-dev-id","attempts":2}`. Include K/F/A.
   Defaults require at least **10 distinct items per tier and two attempts per
   item**. Choose coverage, repeat count and thresholds before generation; these
   defaults are a screening policy, not a power calculation or proof of improvement.
2. Verify the baseline's actual served artifact. For a GGUF, its identity is the
   file SHA-256; for an HF export, use SHA-256 of its verified `checksums.json`.
   Candidate identity is the SHA-256 of the pipeline export's verified
   `checksums.json` (both HF and GGUF). Pin these separately; never use a model alias.
   Freeze the plan **before candidate generation**, after export:

```bash
python tools/quality_gate.py plan --export runs/real/export-hf \
  --spec /private/dev/spec.json --out /private/dev/plan.json
```

3. Evaluate base and candidate with that exact DEV protocol, item set and attempts.
   Keep all failed/capped runs. Complete real K grading; placeholder rubrics,
   missing judges and no-reference answers do not establish quality. An existing
   baseline can be reused only when its artifact, complete protocol and cases
   match. Candidate generation must start after plan creation.
4. Under each private evidence directory, copy
   [run-record.example.json](examples/quality/run-record.example.json) to
   `run-record.json`. Fill `protocol` with the complete **actual** protocol object,
   not an assumed copy of planned settings; `started_epoch` is actual run start
   time in Unix seconds. Set `artifact_sha256` using the rules above, `tier_k` to
   the relative K directory, and `episodes` to every F/A `result.json` path.
   Each episode needs its original sibling `messages.json`. Retain K
   `manifest.json`, `answers.jsonl`, `scores.jsonl` and `judge_scores.jsonl` when
   applicable. Keep all inputs under that record's directory. Then collect:

```bash
python tools/quality_gate.py collect --plan /private/dev/plan.json \
  --record /private/dev/base/run-record.json --out /private/dev/base/normalized.json
python tools/quality_gate.py collect --plan /private/dev/plan.json \
  --record /private/dev/candidate/run-record.json --out /private/dev/candidate/normalized.json
python tools/quality_gate.py check --export runs/real/export-hf \
  --plan /private/dev/plan.json --baseline /private/dev/base/normalized.json \
  --candidate /private/dev/candidate/normalized.json --out /private/dev/assessment-01
```

Exit **0** and `assessment-01/approval.json` mean eligible for independent full
evaluation. Exit **2** means invalid or rejected; inspect `assessment.json`.
Incomplete collection fails before writing normalized output. Rejected/invalid
assessments never create approval. Plans and assessment destinations cannot be
overwritten. Approval pins the exact export, plan and gate implementation; changing weights,
quantization, template or protocol requires a new assessment/plan as appropriate.
Never carry approval from HF or Q8 to Q4. Keep the approval beside the shared
candidate evidence; it is not production approval or statistical significance.

The default gate requires no decrease in **any tier's mean score** and at least
one tier improving. Per tier, limit hits must be ≤10%, repetition ≤5%, invalid
tool-call and error rates zero; none of those rates may increase over base.
Mean episode/answer latency must stay within 2× base. Policy overrides must be
explicit in the frozen spec and justified before generation, never after a failure.
Seeds, sampling, thinking/stop flags (including native EOS IDs and ignore_eos),
precision, context, caps, hardware, grader
and evaluator/agent versions must match. Missing/extra/duplicate attempts,
pending grades or artifact/raw-file hash mismatches fail closed.

Repetition is a diagnostic heuristic: three adjacent copies of an 8–64 word block
of at least 80 total characters, or three consecutive identical tool-call groups
with parsed names/arguments and call IDs removed. Inspect flagged episodes;
legitimate repeated polling and loops with changing arguments need human review.
The gate measures what these checks detect, not all possible looping behavior.
It scans the full retained assistant history, including reasoning where recorded.

The collector reads the current evaluator's JSON shapes without importing its
agent or running grading. It checks the saved K split, evaluator commit and
sampling. Full deployment metadata (especially F/A settings, server stops,
model hash and hardware) still needs the operator's run record checked against
raw manifests/server logs. Hashes preserve evidence; they do not authenticate
that declaration. Missing elapsed timing remains invalid, never silently filled.
Normalized files contain private answers; **do not commit them**. Only aggregate
assessments belong in shared results after review. The notebook's synthetic
pilot intentionally does not earn quality approval.

To reproduce the historical structural data audit, use the matching private
prepared corpus and core record file; no weights or GPU are needed:

```bash
python tools/audit_training_data.py --encoded /private/frozen/encoded.jsonl \
  --records /private/release/train.jsonl --end-token 166101 --out /private/audit.json
```

`166101` is this Nanbeige tokenizer's end token; use the actual pinned tokenizer
ID for another model. This aggregate-only check is not a semantic data-quality
test. See [the negative result and remaining cause investigation](docs/RESULTS.md#cause-investigation-and-acceptance-failure).

## Backups and recovery

Install rclone from its official distribution and configure your own private
remote. Never put its tokens, HF tokens or SSH keys in this repository or a notebook.
For interruptible training, add `--remote remote:private/run-name --interruptible`
when initializing the run. Confirm backups work before relying on recovery.

```bash
qoherent-ft restore --remote 'remote:private/run-name/snapshots/EXACT_SNAPSHOT' --out runs/restored
python -m pip install --force-reinstall runs/restored/pipeline-code
qoherent-ft setup --model qwen3-4b --gpu
qoherent-ft check runs/restored
qoherent-ft train runs/restored --resume
```

Install the restored run's exact pipeline code in its own controller environment
if you also work with a newer release. Verified backups preserve optimizer,
scheduler, scaler, RNG and data cursor. Original time limits carry forward.
Only restore trusted backups. Model quality still needs the existing full
benchmark; neither a low training loss nor this smoke test establishes accuracy.

## GGUF and notebook paths

For GGUF, install the separate converter with
`qoherent-ft setup --model qwen3-4b --converter`, then follow
[pipeline reference](finetune/README.md) using llama.cpp commit
`0ec4027a2a0183de87c007069adddc06e665f7de` / build b12020 and its matching
quantizer. Use the team's pinned llama-server environment for native tool-call
reload checks. Do not use an arbitrary current converter with the locked runtime.

If the team has not already supplied these tools, the optional
`bash tools/build_gguf_tools.sh` helper builds the pinned CPU quantizer/server using
Git, CMake and a C++ compiler. Set `QOHERENT_LLAMA_CUDA=ON` before running it to
build a GPU server; that also requires a compatible CUDA toolkit. Then:

```bash
qoherent-ft export runs/smoke --format gguf --quant Q8_0 --llama-source tools/llama.cpp --quantizer tools/llama.cpp/build/bin/llama-quantize
```

The guided notebook is [colab/finetune_models.ipynb](colab/finetune_models.ipynb).
On Colab, clone the complete approved repository under `/content/grc-bench`
before opening it. Its `REPO` must point to `/content/grc-bench/finetuning`,
not the benchmark root. Set another path if needed. Its defaults use the
synthetic examples and two updates. GPU check, training and export switches are
off. A fresh Colab walkthrough is still pending.

## Reproduce and record a fine-tuning run

Pin the source commit or exact release wheel hash. Keep the chosen immutable model
revision and pinned runtime locks, plus OS/GPU/driver and tool versions. Before
preparation, review `config.yaml`: input paths/hashes, masks, reserved IDs and splits,
context, validation selection, seed, optimizer/LoRA settings, epochs or update count,
checkpoint cadence, execution allowance and backup policy. Create a new project
for changed inputs/model/template/context; never edit fingerprints to reuse a run.

| Stage | Retain and inspect |
| --- | --- |
| Prepare/review | `config.yaml`, `prepared/manifest.json`, `prepared/report.json`, `prepared/review.jsonl` and explicit acceptance where required |
| Full-context check | `check.json` for the actual input/recipe/hardware/software identity |
| Train/recover | `run.json`, complete checkpoint markers, metrics/status and `result.json`; exact verified snapshot path for restore |
| Export/verify | The entire export directory, `checksums.json`, inference/provenance settings and native `probe.json` |

The synthetic example should serialize six conversations (four train/two validation)
with zero exclusions. Its two updates and echo probe establish functionality, not
quality. Record failures as well as successes. GPU determinism is enforced within
the supported runtime; the measured short-run exact-resume result does not promise
bitwise portability across hardware. Restore trusted snapshot code and state,
carry forward the original execution allowance, and run a fresh hardware check.

For another Qoherent user to run the pipeline, provide this repository/release and
this guide. No separate notebook or old ZIP is required. The synthetic pilot needs
no private dataset; actual training needs authorized access to the approved release
and paired metadata. Keep held-out data and optional recovery training separate.

A model recipient receives the **complete verified export**, its checksum/provenance
and intended inference settings, not private training data or optimizer snapshots.
Use the [evaluation workflow](https://github.com/DaWanAnOnli/grc-bench/blob/main/docs/EVALUATION.md)
for task success, caps and formal grading. The current final Nanbeige artifact is
identified by the [manifest](models/final-nanbeige/manifest.json); do not replace it
with synthetic-pilot weights. Stop/hibernate rented compute when no longer needed.

## If something fails

Keep the error, `status.json`, `heartbeat.json` and report files. Do not label a
stale status file as a running job. A native tool probe failure can mean the
model generated malformed output even when export/reload worked; retain that
failure and evaluate quality separately. A checksum/identity mismatch requires
investigation, not deleting the marker or bypassing validation. Stop the VM if
you do not need it while investigating.

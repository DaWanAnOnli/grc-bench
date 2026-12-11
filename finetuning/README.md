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
Teammate feedback reported worse-than-baseline performance; exact model, recipe
and scores were not supplied. Run size is an unverified explanation. See
[results and qualification](docs/RESULTS.md) and the [teammate record](reports/pipeline-validation/teammate-verification.json).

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

## Install in a clean controller environment

Use the versioned release and record the exact source commit:

```bash
git clone --branch finetuning-v0.1.0 https://github.com/DaWanAnOnli/grc-bench.git
cd grc-bench/finetuning
git rev-parse HEAD
```

The [release](https://github.com/DaWanAnOnli/grc-bench/releases/tag/finetuning-v0.1.0)
also provides the installable wheel, training source archive and checksums.
Repository checkout is the recommended delivery for the complete workflow.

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

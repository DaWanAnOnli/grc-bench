# Support scope and extending the pipeline

The delivery is `qoherent-ft` 0.1.0, an experimental single-GPU QLoRA pipeline.
The notebook and CLI share one engine. Scope is Q&A and structured tool traces,
reviewed data preparation, preflight, training/resume, verified snapshots and
merged HF/GGUF export. It does not provision GPUs or replace GRC-Bench evaluation.

| Profile | Engineering coverage | Delivery status |
| --- | --- | --- |
| `nanbeige-3b` | A100 16K check, short training, exact recovery comparison, HF/Q8 native probe | Recommended initial profile within measured scope |
| `qwen3-4b` | A100 16K check, short training, exact recovery comparison, HF/Q8 native probe; synthetic quickstart | Recommended default pilot profile within measured scope |
| `north-mini-code` | Profile/backend present; historical model experiments are separate | Experimental, not GPU-qualified in this reusable engine |
| `qwen3-8b` | Profile and pinned-tokenizer checks present | Experimental, not GPU-qualified |
| `llama31-8b` | Profile present; gated model access required | Experimental, not GPU-qualified |

The [qualification matrix](../reports/pipeline-validation/README.md) defines exact
measured versions and limits. CLI labels remain conservative to preserve frozen
runtime identities. Teammate feedback is recorded separately; it does not upgrade
all profiles automatically. No profile has a universal model-quality guarantee.

CPU preparation supports Windows/Linux; GPU workers and converter locks target
Linux x86_64. One NVIDIA GPU is supported. Multi-GPU/distributed training,
arbitrary architectures and automatic hyperparameter search are outside v0.1.0.
A full-context preflight is required on the actual host; listed VRAM thresholds
are screening estimates. Export additionally needs host RAM and free disk.

## Engineering success and model quality

The two-update synthetic recipe checks software operation. It is not intended to
improve a model and its exported weights are not a production candidate. Teammate
feedback reports worse performance than baseline after a small fine-tune; the
model, recipe and scores were not supplied. Keep that observation in the
[verification record](../reports/pipeline-validation/teammate-verification.json).
The cause is unverified. Do not attribute the regression to run size alone or
replace the final Nanbeige artifact with pilot weights. Evaluate meaningful
training recipes with held-out data and the existing benchmark protocol.

## Adding a model

Use a separate change: select an immutable model revision and compatible runtime,
check access/license requirements, then supply its loader/backend, native chat and
tool serialization, loss masking, LoRA targets, dtype and export/parser settings.
Add native serialization checks and run the existing CPU acceptance suite.
Before describing a profile as GPU-qualified, exercise actual full-context
optimization, checkpoint recovery, export/reload and native probes on the intended
hardware. Record code/model/runtime fingerprints and limitations. Keep quality
selection in the benchmark; do not copy benchmark items into training inputs.

## Reporting problems

Provide the exact Git commit/package version, model profile, OS/GPU/driver,
command, error and relevant status/report files. Use synthetic examples where
possible. Keep private data, credentials, raw benchmark answers and complete
training snapshots out of public issues. Identity/checksum failures require
investigation rather than bypassing checks. Existing benchmark setup failures
are tracked in the [integration report](../reports/pipeline-validation/grc-bench-integration.md).

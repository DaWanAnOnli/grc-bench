# Fine-tuning and model-development handoff

This subproject adds the reusable Q&A + tool-trace QLoRA engine to GRC-Bench.
It has its own `pyproject.toml`, controller environment and pinned model runtimes.
Install it from **this directory**, never in GRC-Agent's evaluation environment.
The existing root `./gb` evaluation workflow remains authoritative.

| Task | Start here |
| --- | --- |
| Review and release this delivery | [Release checklist](docs/release.md) |
| Support scope and new models | [Support policy](docs/support.md) |
| What to send a teammate | [Handoff checklist](../handoff/finetuning/README.md) |
| Run the synthetic two-update pilot | [Quickstart](docs/quickstart.md) |
| Use the guided notebook | [finetune_models.ipynb](colab/finetune_models.ipynb) |
| Train with approved private data | [Data policy](docs/data.md) and [engine reference](finetune/README.md) |
| Evaluate the final Nanbeige model | [Evaluation handoff](docs/evaluation-handoff.md) |
| Review final-model identities | [Nanbeige manifest](models/final-nanbeige/manifest.json) |
| Review model-selection results | [Development report](reports/model-development/README.md) |
| Check measured software coverage | [Qualification matrix](reports/pipeline-validation/README.md) |
| Contribute / run CPU checks | [Testing](docs/testing.md) |

Nanbeige and Qwen3-4B have scoped short-run A100 engineering checks. Other
profiles remain GPU-unqualified. Teammate success was reported on December 11;
its exact model, environment and completed stages still need to be recorded.
See the [verification record](reports/pipeline-validation/teammate-verification.json). Software smoke checks are separate from model-quality results.
Final Nanbeige's small DEV screen is recorded; independent full-benchmark
execution and formal knowledge grading remain pending.

Only code, synthetic examples, metadata and aggregate results are included.
Private training releases, weights, credentials, raw answers and snapshots stay
in authorized storage. Historical campaigns remain in the
[original model-development repository](https://github.com/No1Joycia/grc-model-eval/tree/handoff/qoherent-v1);
they are not copied into this subproject. See [reproduction](docs/reproduction.md).

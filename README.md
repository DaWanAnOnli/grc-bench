# GRC-Bench

Execution-grounded GNU Radio evaluation and a separate Q&A + tool-trace
fine-tuning workflow (Team JJJP × Qoherent, UofT MScAC).

| Workflow | Start here | Main input → output |
| --- | --- | --- |
| **Evaluation** | [Evaluation guide](docs/EVALUATION.md) | Model endpoint + benchmark configuration → graded results and run records |
| **Fine-tuning** | [Fine-tuning guide](finetuning/README.md) | Reviewed Q&A + traces → adapter/checkpoints and verified model export |

These are the two user-facing workflows. Their setup, required access, expected
outputs and reproducibility records are in the corresponding guide. Supporting
protocols, package templates and history are indexed in the
[documentation map](docs/README.md).

**Model result:** final Nanbeige's reported Q4_K_M comparison underperformed the
base. Retain the base; see [results and investigation](finetuning/docs/RESULTS.md#model-development).
New candidates need [DEV quality acceptance](finetuning/README.md#quality-acceptance-before-full-evaluation)
as well as working training/export software.

## Evaluation entry point

Evaluation runs on Linux/WSL through `./gb`, using GRC-Agent's pinned environment.
It requires GNU Radio **3.10.12.0** and GRC-Agent **6c98128**. Follow the setup
guide before running these commands:

```bash
./gb help
./gb env
./gb test
```

`./gb test` is the full suite: it includes historical-data, sandbox and slow
checks. A clone alone does not supply every prerequisite. See the
[check levels and known limits](docs/EVALUATION.md#checks-and-known-limits).
Keep the training controller separate from GRC-Agent's environment.

## Repository map

- `src/grcbench/`, `gb`, `setup.sh`: evaluation implementation and launch/setup checks.
- `items/`, `splits/`, `reviews/`: benchmark items, split decisions and review evidence.
- `docs/preregistration/`: authoritative frozen protocol and declared test configurations.
- `docs/guidelines/`, `docs/checklists/`: maintained annotation/review instructions.
- `tests/`, `tests/fixtures/`: regression coverage and synthetic fixture tasks.
- `handoff/`: supporting agent/Colab package templates and training-exclusion references; not a third workflow.
- `reports/`: generated reports and dated execution/review evidence; not setup instructions.
- `runs/`: append-only registered test-run log; ordinary run outputs are ignored.
- `finetuning/`: independent training package, examples and its results/operations guides.
- `docs/archive/`: superseded planning, request drafts and historical status.
- `docker/`: reference Dockerfile; see [Docker scope](docs/EVALUATION.md#docker).

## Protocol and releases

The benchmark's `v1.0` freeze plus the amendments in the
[preregistration](docs/preregistration/preregistration.md) remain authoritative.
Test runs use IDs and sample counts from the
[declared run list](docs/preregistration/run_list.yaml); changing documentation
does not amend that protocol. Dataset reservations and raw-data access rules
remain in force.

The independent training release is
[finetuning-v0.1.0](https://github.com/DaWanAnOnli/grc-bench/releases/tag/finetuning-v0.1.0).
It stays immutable. This documentation cleanup does not modify its tag or assets.

# Documentation map

Use one entry point for your task. Historical dates in reports do not describe
the current machine, current approval status or a fresh successful run.

## Two workflows

| Workflow | Primary guide | Supporting material |
| --- | --- | --- |
| **Evaluation** | [Evaluation guide](EVALUATION.md) | Protocols below; [headless runner](../handoff/agent_runner.md) and [Colab DEV check](../handoff/colab/README.md) where needed |
| **Fine-tuning** | [Fine-tuning guide](../finetuning/README.md) | [API/data reference](../finetuning/finetune/README.md), [results](../finetuning/docs/RESULTS.md), [maintenance](../finetuning/docs/OPERATIONS.md), [exclusion contract](../handoff/training_team/START_HERE.md) |

There is no separate handoff workflow. Sharing, model selection, expected outputs
and reproducibility records are included in the relevant guide. The remaining
`handoff/` folders are package templates or reference inputs used by existing
benchmark tools; moving those implementation paths would break their consumers.

## Authoritative references

- [Preregistration and dated amendments](preregistration/preregistration.md),
  [declared run list](preregistration/run_list.yaml): metric/protocol authority.
- [Review protocol](guidelines/review_protocol.md), [rubric writing](guidelines/rubric_writing.md),
  [judge calibration](guidelines/judge_calibration.md), [error analysis](guidelines/error_analysis.md):
  current reference instructions, with dated provenance retained.
- [Tier-F](checklists/tier_f_task_review.md), [Tier-A](checklists/tier_a_task_review.md),
  [expert review](checklists/expert_review.md): operational checklists.
- [Review-sheet templates](../handoff/review_sheets/templates/README.md) and
  `handoff/review_sheets/*instructions.md`: companion guides to their named sheets.
- [Agent-package tutorial](../handoff/agent_package/TUTORIAL.md): the guide packaged
  for standalone runner recipients. Its README/setup templates are build inputs,
  not duplicate installations of the full benchmark.

## Evidence and history

`reports/`, `reviews/` and `splits/` retain generated results, decisions and
provenance at their canonical paths. Generators and regression tests use these
paths, so they are not moved or pruned as cosmetic cleanup. Do not infer a fresh
pass from an old report. See [check limits](EVALUATION.md#checks-and-known-limits).

[Archived planning and requests](archive/README.md) are separated from current
instructions. The two `handoff/eval_plan_*_text.md` files remain reference excerpts
cited by historical compliance reports; they are not onboarding guides or a new
protocol. A content-hash check found no exact duplicate Markdown files for safe deletion.
The repeated root command/status tables were replaced by this map, `./gb help`
and the archived status snapshot.

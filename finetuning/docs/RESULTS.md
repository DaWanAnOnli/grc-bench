# Results and qualification

Software operation and model quality are separate claims. Raw benchmark answers, private training data and model weights are not bundled.

## Model development

**Retain base Nanbeige.** The December 14 report of the final candidate's Q4_K_M
TEST comparison shows worse results across all three tiers. The candidate is
retained for reproducibility, not recommended as an improvement. Keep base NMC
as its reference too; none of the tested NMC recipes met the expansion gate.

### Reported full Nanbeige comparison, December 14

Source: user-supplied `GRC-Bench_FineTuned_Nanbeige_Summary_14Dec.docx`.
The [aggregate record](../reports/model-development/nanbeige-full-eval-2026-12-14.json)
pins its SHA-256, denominators, evidence limits and outstanding checks. Both
models were Q4_K_M. The report states matched sampling (temperature 0.6,
top-k 20, top-p 0.95) and byte-identical embedded templates. These are
report-derived results, not independently recomputed from the raw run records.

| Metric | Base | Fine-tuned checkpoint 308 |
| --- | --- | --- |
| K mean score, 580 fixed-rule-scored answers | 0.62 | 0.34 |
| F passed attempts, 148 tasks × 5 | 219/740 (29.6%) | 131/740 (17.7%) |
| F tasks with at least one pass | 68/148 | 45/148 |
| A passed attempts, 30 tasks × 4 | 71/120 (59.2%) | 34/120 (28.3%) |
| A tasks with at least one pass | 28/30 | 16/30 |

K judge-dependent grading and registered statistical tests were still pending.
The K mean is a partial rule-scored result, not complete knowledge accuracy.
Repeated attempts are nested within tasks; no significance claim is inferred.

The dominant reported failure was nontermination/repetition. K length-capped
responses increased from 84 to 312 of 1,385, and repeated endings from 10 to 194.
A limit-hit runs increased from 5/120 to 66/120; F exhausted request allowances
increased from 305/740 to 445/740. A agent errors fell from 15 to 2, so malformed
agent execution is not the dominant reported explanation. On 98 rule-scored
questions where both models completed at least one response, the reported mean
was still lower (0.60 vs 0.71). That conditional subset does not isolate a cause.

### Cause investigation and acceptance failure

**Confirmed process gap:** checkpoint selection used validation loss, plus short
probes and a small DEV comparison. Those did not establish sustained generation
quality. The final DEV candidate already had **6/10 F and 3/6 A cap failures**.
Relative improvement over a weak small DEV baseline was insufficient evidence
to promote it. Improving held-out loss (1.0629 → 0.7069) did not predict success.

This was the planned final run: **2,461 core conversations** (1,324 Q&A and 1,137
traces), one epoch, 308 updates, learning rate 5e-5, LoRA rank 16/alpha 32/dropout
0.05, context 16,384. It was not the reusable engine's two-update synthetic pilot.
Optional recovery training was excluded; held-out data remained held out.

The [reproducible aggregate data audit](../reports/model-development/nanbeige-training-audit.json)
examined the frozen prepared corpus and core train records:

- Every encoded training conversation had a supervised end token. There were
  7,834 supervised end tokens, matching the aggregate positive target-span count.
  This argues against a blanket omission; it does not prove every boundary or
  the inference server's stop settings are correct.
- Training contained 1,069,749 Q&A and 711,922 trace supervised tokens. Record
  count alone does not describe the supervision mix or establish data scarcity.
- After matching the raw records to all 2,461 encoded training IDs, removing
  ephemeral call IDs and parsing arguments, 436/1,137 conversations with calls
  revisited a call group (503 duplicate groups total).
  None had consecutive identical call groups. Rechecking state can be legitimate;
  this does not establish direct imitation of the observed loops, nor exclude
  alternating loops, semantic errors, or repetitive text.
- The historical serializer disables thinking and removes supplied reasoning
  fields. Its alignment with the intended evaluation mode still needs review;
  a matched template file alone does not establish matched thinking/stop flags.

**Underlying model-behavior cause remains unresolved.** No coding bug, insufficient
data explanation, quantization cause or fully fault-free serving path is proven.
Local evidence and a December 15 search of the connected project Drive found no
new raw full-comparison run records. The missing evaluated artifact checksums,
manifests, server/thinking/stop settings and complete looping episodes prevent
closing that part of the audit. The expected Q4 hash is in the artifact manifest;
the new summary alone cannot establish the exact file served.

Next investigation: obtain those private records, inspect paired normal/looping
episodes, verify native prefixes/stopping and semantic trace progression. If a
separate GPU session is approved, compare base, adapter/HF merge, Q8 and Q4 on
the same DEV prompts to distinguish adaptation from export/precision behavior.
Do not reuse TEST for checkpoint, data-policy or hyperparameter selection.

The [DEV quality gate](../README.md#quality-acceptance-before-full-evaluation)
now requires prospective matched evidence, absolute ceilings on pathological
behavior and task-score retention. It does not retroactively confer approval on
this candidate. The historical artifacts, scores and release remain unchanged.

### Historical small DEV selection

The following are earlier Q8_0 DEV results, not the Q4 TEST comparison above.
Do not pool them or infer a full Q8 benchmark result.

F means targeted flowgraph-edit tasks passed / attempted. A means complete
agent-workflow tasks passed / attempted. Each task used one attempt.

| Model / recipe | F (10 tasks) | A (6 tasks) |
| --- | --- | --- |
| Nanbeige base | 0/10 | 0/6 |
| Nanbeige final core, 308 updates | 3/10 | 3/6 |
| NMC base | 4/10 | 5/6 |
| NMC original mixed, 307 updates | 2/10 | 3/6 |
| NMC gentle mixed, 50 updates | 1/10 | 3/6 |
| NMC Q&A only, 50 updates | 2/10 | 5/6 |
| NMC efficient mixed, 50 updates | 0/10 | 3/6 |

Nanbeige's saved base/final selection and serving metadata match: Q8_0, 65,536
context, thinking disabled and temperature 0.6. The final candidate still has
six F cap failures and three A cap failures, with zero invalid tool calls.
All 20 knowledge responses completed without length truncation; 18 need judge
review and two use rules. Formal human grading is pending; no knowledge accuracy
score is claimed.

Final Nanbeige trained on 2,461 eligible core Q&A + trace conversations, excluding
optional recovery training. Held-out Q&A loss decreased 1.5199 → 1.1131 and trace
loss 0.6060 → 0.3008. These losses measure likelihood, not task success.
Training context was 16,384; serving context was 65,536. Those are separate settings.

The NMC pilots were actual fine-tuning runs. Q&A-only retained the A pass count
but lost two F passes. No tested candidate preserved baseline DEV performance
and met the prospective gate, so no expanded final NMC run was commissioned.
This rejects these recipes under this budget; it does not establish that NMC
cannot be fine-tuned. Lower loss did not justify a longer run.

[metrics.json](../reports/model-development/metrics.json) records aggregates, hashes and evidence identities.
The [model manifest](../models/final-nanbeige/manifest.json) identifies final
exports. Private evidence is under `grc-finetune/hyperstack-runs/final-round-v1/`
and `grc-finetune/hyperstack-runs/validation-v1/nanbeige-dev/` in Drive. The
[artifact index](https://drive.google.com/file/d/1C6Jf-WSBFClYwXvH2_22rKVZIUIksmVL/view)
requires authorized access. Raw answers, episodes and training releases stay private.

The synthetic reusable-pipeline smoke models are engineering fixtures, distinct
from the final Nanbeige quality candidate. See the separate
[software qualification report](RESULTS.md#software-qualification).


## Software qualification

The pipeline is an experimental teammate pilot, with scoped engineering checks.
These results establish selected software paths, not model quality or support
for arbitrary architectures. The CLI's broad experimental labels are retained.

| Profile | Measured reusable-pipeline GPU coverage | 16K preflight peak |
| --- | --- | --- |
| Nanbeige-3B | Four updates, interrupted Drive restore, exact resume, HF + Q8 native echo | 20.35 GiB |
| Qwen3-4B | Four updates, interrupted Drive restore, exact resume, HF + Q8 native echo | 14.64 GiB |
| North-Mini-Code | Profile present; no GPU qualification of this reusable pipeline | — |
| Qwen3-8B | Profile present; not GPU-qualified | — |
| Llama-3.1-8B | Profile present; not GPU-qualified; gated model access required | — |

Hardware was one Linux A100 80 GB PCIe, NVIDIA driver 570.195.03. Preflight
performed full 16,384-token backward/optimizer/save/reload checks. Fresh-controller
restores preserved the execution timer; resumed and uninterrupted adapters were
bitwise equal (maximum absolute difference zero) for the measured four-update
recipes. This is not a promise of bitwise portability across different hardware.

The exact shipped synthetic two-step CLI recipe passed preparation, GPU check,
training, HF export and standalone verification in a new controller/project on
the existing VM. Pinned runtimes and public model caches were reused; this was
not a fresh OS. A fresh Windows Python 3.12.13 controller/cache CPU walkthrough
serialized six conversations: four train, two validation, no quarantines,
exclusions, duplicates, capped outputs or over-context records.

A native echo probe checks that a reloaded model emits the expected tool call
with `text: READY`; it executes no tool and reports no accuracy. Nanbeige's
original domain frequency-query probe generated malformed XML. That failure is
retained in the evidence rather than replaced with a quality claim.

[qualification.json](../reports/pipeline-validation/qualification.json) preserves the original frozen bundle
and runtime identities. Nanbeige engineering training used an earlier wheel;
nine critical training/data/recovery modules were byte-identical to the shipped
wheel, and the shipped standalone verifier was tested on its actual HF export.
Qwen and the exact two-step walkthrough used the shipped v1 wheel.

**Teammate feedback (December 11):** success reported by the user. The
[verification record](../reports/pipeline-validation/teammate-verification.json) captures the report without
inferring unreported hardware or stages.

**Still unconfirmed:** detailed teammate fresh-GPU-OS coverage, fresh Colab walkthrough,
longer quality runs and GPU qualification of the other three profiles. The
optional fresh-OS GGUF build helper has syntax checks only. Handoff source/docs
integration receives CPU checks; no additional paid GPU run is claimed.

Private raw evidence: `grc-finetune/hyperstack-runs/validation-v1/` under
`deterministic-v1`, `qwen-smoke-v1` and `teammate-exact-v1`. The
[private qualification report](https://drive.google.com/file/d/10unyEWHlqq1X7IpheGV5G6FruR1nCnAC/view)
is available to authorized reviewers. Follow the [quickstart](../README.md#install-in-a-clean-controller-environment)
to produce a new teammate record.




## Evaluation regression

The reusable pipeline now lives under `finetuning/` in the evaluation repository.
The benchmark root package/environment, launcher, setup script, execution code,
items, splits, review records and declared run list remain unchanged from
upstream `62c094a6718a903218b4bce363abf5961cfc77f1` in this integration commit.
A staged-tree comparison checked all 2,376 protected paths. Existing local
Colab helper edits were backed up and preserved but excluded from the PR.

## Passed checks

- Pinned GNU Radio 3.10.12 / GRC-Agent 6c98128 environment check.
- Nine focused boundary, existing model-server and baseline-naming checks.
- Fresh Python 3.12 training controller installed from the nested subproject;
  installed runtime fingerprint matched the qualified source.
- Actual CPU preparation/review acceptance of six public synthetic examples:
  four training/two validation, zero quarantines, exclusions, duplicates, caps
  or over-context records. Existing public CPU/tokenizer caches were reused.
- Lightweight pipeline suite: 30 passed, 11 optional skips; repeated against
  clean staged Git source.
- Extended CPU suite: 33 passed, eight optional skips without external fixtures;
  seven native-tokenizer checks then passed with explicit pinned local fixtures.
  The remaining skip is the optional 100,000-record scale check.
- Runtime/template hashes, manifest consistency, notebook syntax/default GPU
  gates and changed-setting guards, source-document links and GGUF-verifier checks.
- Staged source excluded private data, model weights and generated artifacts.
  A limited common-token/private-key pattern scan found no matches.

## Broad evaluation regression

Completed `./gb test -m "not slow"` in the pinned WSL evaluation environment,
then compared JUnit case IDs/outcomes with an unchanged upstream checkout at
`62c094a` carrying the same three pre-existing local helper edits.

| Outcome | Upstream control | Integrated branch |
| --- | --- | --- |
| Passed | 1,509 | 1,513 |
| Failed | 47 | 47 |
| Errors | 94 | 94 |
| Skipped | 19 | 19 |
| Slow cases deselected | 78 | 78 |

**All 1,669 shared case outcomes are identical.** The four new integration checks
passed; no new failing shared cases were introduced. Aggregate evidence is in
[regression-summary.json](../reports/pipeline-validation/regression-summary.json). Raw logs/tracebacks stay in
the local analysis workspace; no benchmark answers or training data are published.

This is not an all-green suite: both checkouts fail on existing local setup and
fixture/runtime problems, including missing historical private inputs under
`../data/`, missing plan/spec resources and sandbox/relay fixture expectations.
The Windows-mounted Git checkout also needed process-local `safe.directory` for
ownership-sensitive checks. No permanent Git settings or benchmark guards were
changed to make tests pass.

The original all-marker sandbox runs were interrupted during long golden-replay
gates. Their 577 shared reported cases also had identical failure IDs. A completed
full slow-suite pass is not claimed. The 78 slow cases remain outside the completed
before/after comparison; use the benchmark's fully provisioned environment to
validate them. CI's lightweight training/boundary checks passed across Ubuntu and
Windows on Python 3.11/3.12; those checks do not replace GNU Radio gate replays.

The integration leaves benchmark implementation, pins, data and registered
protocol unchanged. Fixing the baseline setup failures is separate from this
migration. The integration checks did not run a full quality benchmark. The
subsequently reported Q4 comparison is recorded above; complete knowledge grading
and fresh teammate GPU/Colab qualification remain pending. No paid GPU, VM or
model API was used for the integration or December 15 audit/gate development.


## Provenance and reproduction

The original [model-development repository](https://github.com/No1Joycia/grc-model-eval/tree/handoff/qoherent-v1)
retains historical Nanbeige/NMC campaigns and the canonical private release builder.
Those scripts use their own frozen environments; they are not new training entry
points. Historical trainer tests are incompatible with the modern reusable-pipeline
runtime and are not part of this subproject's test command.

Original v1 wheel SHA-256:
`66ee64f271b70cc6df7d43ed1a9c0586540f4832f025ee49918c7766ad647715`.
The current release is rebuilt from its tagged commit and has its own checksums.
Do not substitute one artifact for the other based on package version alone.
The qualified runtime fingerprint remains
`8b58d962bae886de43479f7748b1231a59c22ba08820e5e8efd1275bc4fcb262`.

Trusted private run snapshots preserve exact inputs, environment, checkpoints,
optimizer/RNG state and pipeline code. For recovery install that snapshot's exact
code in a separate controller and follow the [recovery instructions](../README.md#backups-and-recovery).
Do not bypass identity checks or mix a historical runtime into GRC-Agent's environment.
Detailed investigation history remains in Git history and the original repository;
current machine-readable evidence remains under `../reports/`.

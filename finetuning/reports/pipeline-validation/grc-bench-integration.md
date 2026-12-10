# GRC-Bench integration checks — December 10, 2026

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
[regression-summary.json](regression-summary.json). Raw logs/tracebacks stay in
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
migration. Full quality benchmark runs, fresh teammate GPU/Colab qualification
and knowledge grading remain pending. No paid GPU, VM or model API was used here.

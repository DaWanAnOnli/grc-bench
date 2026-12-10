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

The broad pinned sandbox/GNU Radio suite and an unchanged-upstream control
checkout are being compared. The local workspace lacks historical private data
at the benchmark's expected `../data/` paths. The Windows-mounted checkout also
requires process-local Git `safe.directory` for ownership-sensitive tests.
Focused tests passed after applying that process-local setting; no benchmark
code or permanent Git configuration was changed to bypass a guard.

A broad all-green result is not claimed while those runs are pending. The
integration does not resolve missing historical datasets, frozen judging inputs
or site-specific runtime setup by altering the benchmark. Full quality
benchmark runs, fresh teammate GPU/Colab qualification and knowledge grading
remain separate pending work. No VM, paid GPU or model API was used here.

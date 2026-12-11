# Historical benchmark status snapshot

Captured from the root README at commit `ab0265755d3edcaba2b00f17b06c9d0dc9c1831f`. This is a historical delivery record, not a fresh test result or current action list. Use [current documentation](../README.md).

## Status

| Part | State | Where |
|---|---|---|
| Tier K | 285 test questions (185 frozen, 100 GNU Radio behaviour questions answered by running GNU Radio) and 107 dev questions (the eligible part of the training team's validation split); fresh GNU Radio question sets from any seed; closed-book question prompt, rule cascade and judge prompt; the reviewed rubrics, with 8 frozen and 3 dev questions removed as underspecified, so 277 test and 104 dev questions are scored | `items/tier_k/`, `reports/tier_k_block_questions.md`, `reports/tier_k_fresh_sets.md` |
| Tier F | 222 tasks, 30 drafted by hand and 192 from the seeded generator (`./gb tier-f generate`), 27 of them built to replace the tasks the review's first round removed; after both rounds 148 test (L1 33, L2 85, L3 30) and 45 dev tasks remain, 29 removed (28 duplicates); all gates passed, in GRC-Agent's harness as one lookup and one edit | `items/tier_f/`, `reports/tier_f_first_set.md` |
| Tier A | 51 tasks, all gates passed: 42 in the first set and 9 built to replace the 7 the review's first round removed (every knowledge task and 3 of 4 save_block tasks, too short for the 8-call floor); 30 test tasks (3 per category) and 12 dev tasks are scored, and 2 accepted replacements are kept as unscored reserves | `items/tier_a/`, `reports/tier_a_first_set.md` |
| GRC-Agent runner | `./gb agent`: GRC-Agent headless on any request, outputs as files, conversations continued across calls, local or hosted OpenAI-compatible models; `./gb agent-package` builds the teammates' zip (setup script, tutorial, self-test; no benchmark content) | `handoff/agent_runner.md`, `handoff/agent_package/TUTORIAL.md` |
| Tier E | llama-bench protocol, checked on a small model (CPU and the local RTX 5090) | `reports/tier_e/` |
| Pipeline tests | placeholder rubrics for the dev questions (`./gb placeholder-rubrics`: the training release's reference answer as one point; `./gb tier-k score DIR --rubrics FILE`, dev only), so the Tier-K route runs end to end apart from the reviewed rubrics; `./gb colab-package`: `./gb`, the code and the dev split (no test item) for a pipeline test on a Colab GPU | `handoff/colab/` |
| Contamination | 8-gram, TF-IDF and embedding audit of every tier, including Qoherent's 1,853 agent traces; task-level check of the traces (`./gb traces`); the flagged pairs are reviewed (confirmed rate: Tier K test 11.9 %, dev 4.7 %, Tier F 0 %) | `reports/contamination.md`, `reports/agent_traces.md` |
| Review | every review sheet filled in by review agents and an expert agent (`./gb review`); decided records in `reviews/`; the expert review of 433 items (H1b counts the original 397, the 36 replacement tasks beside it) | `reports/review_summary.md`, `docs/guidelines/review_protocol.md` |
| Analysis | `grcbench.stats`, self-check 39/39 | `./gb stats selfcheck` |
| Pre-registration | signed off and declared at the freeze (20 Nov 2026, tag `v1.0`); the run list is `status: declared`, so a test run is accepted only for a configuration on it | `docs/preregistration/` |
| Final check | `./gb test`, `./gb audit`, `./gb baseline check` | `reports/compliance_review.md` |

The reviews of every drafted item (`handoff/review_sheets/`) follow the review protocol; their decided
records are in `reviews/` and their summary in `reports/review_summary.md`. Waiting for the team: the
decisions in pre-registration §8. Waiting for access: model runs, judge calibration and the throughput
pilot (`handoff/joel_actions.md`).

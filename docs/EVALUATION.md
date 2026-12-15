# Evaluation setup and operation

This guide covers the repository-root evaluator. Training uses its own
[setup guide](../finetuning/README.md) and environment. Run evaluation commands from the repository root and retain the run records
described below.

## 1. Choose the evaluation task

- **Evaluate shipped benchmark items:** install the pinned evaluator/agent, set
  up the sandbox and knowledge databases, then supply the model endpoint and
  registered run configuration. Canonical items/splits/reviews are in Git.
- **Headless agent on your own request:** use the [headless runner](../handoff/agent_runner.md).
- **DEV plumbing on Colab:** use the [Colab guide](../handoff/colab/README.md).
  Placeholder rubric scores check plumbing and are not model-quality results.
- **Rebuild data, audit contamination, generate DEV placeholder rubrics or run
  data-dependent regressions:** additional private source inputs are required;
  see the input table below. They are not downloaded by `setup.sh`.

## 2. Install the pinned Linux environment

Use Linux or WSL with Ubuntu 26.04 and its GNU Radio package. Evaluation pins
GNU Radio **3.10.12.0**, GRC-Agent **6c98128**, and model serving **llama.cpp b12020**.
The installed block-catalog hash is also checked. A different GNU Radio build
with the same family name may still be incompatible. Native Windows Python is
not the evaluation runtime.

Install the system prerequisites and the team's approved `uv` tool before the
agent environment (`docker/Dockerfile` records uv 0.12.21 for its reference build):

```bash
sudo apt-get update
sudo apt-get install -y gnuradio bubblewrap util-linux git curl ca-certificates python3 python3-venv
uv --version

# Choose the project parent directory first if you also need private input reproduction.
git clone https://github.com/DaWanAnOnli/grc-bench.git
cd grc-bench
GRC_BENCH_CHECKOUT="$PWD"

git clone https://github.com/qoherent/grc-agent.git "$HOME/grc-agent"
git -C "$HOME/grc-agent" checkout 6c98128
cd "$HOME/grc-agent"
uv venv --system-site-packages --python /usr/bin/python3
uv sync --extra dev --locked --python .venv/bin/python

cd "$GRC_BENCH_CHECKOUT"
./setup.sh
./gb help
```

Obtain authorized access to GRC-Agent before cloning if required. For an existing
agent checkout, verify its commit before changing it; do not overwrite unrelated
agent work. If `uv` is absent, install the team's approved version first using its
normal installation procedure.

`setup.sh` checks prerequisites and pins, tests namespace isolation, builds missing
lexical knowledge databases once in the agent's ignored vectors directory,
caches the tokenizer, and creates read-only database copies for agent runs.
It stops with actionable failures; rerun after fixing them. It does not install
all system tools, fetch private datasets, provision GPUs or execute the full test suite.

`./gb` uses the agent's `.venv` and enforces its pins. Do not install the
fine-tuning dependencies into that environment. Custom locations use these
existing environment variables:

```bash
export GRC_AGENT_REPO=/absolute/path/to/grc-agent
export GRC_BENCH_CACHE="$HOME/grc-bench-cache"
export GRC_BENCH_WORK="$HOME/grc-bench-work"
```

Keep cache/work on the Linux filesystem, especially under WSL. Leave item/source
inputs read-only. `setup.sh`'s one-time database construction is the documented
exception to the agent checkout being used read-only.

## 3. Model endpoint and run protocol

The model must be available through the backend expected by the relevant command.
`./gb help` lists commands; each command's `--help` lists its actual arguments.
`./gb fetch` downloads the pinned plumbing model and llama.cpp; `--cuda` selects
its CUDA downloads. These downloads are separate from private training datasets.

For final Nanbeige, use the [final-model procedure](#final-nanbeige-model) below.
For another model, follow the same protocol and provenance requirements with its
actual artifact hash, native template and declared configuration.

DEV is for engineering and selection. `./gb e2e` is a DEV pipeline check, not a
full benchmark score. Test-split runs must follow the
[preregistration](preregistration/preregistration.md) and
[declared run list](preregistration/run_list.yaml), including required sample counts,
settings, approval flags and logging. For example, Tier K's CLI requires
`--allow-test` and a declared `--config-id` for a test run. Do not copy a short DEV
command or placeholder rubric into a claimed full evaluation. Record endpoint,
model hash, hardware, caps and code revisions with every result.

## Final Nanbeige model

**Quality status:** the December 14 Q4_K_M TEST summary reports this candidate
underperforming base Nanbeige across K/F/A. Retain the base as the preferred
model; the following instructions reproduce the historical candidate. Complete K
grading and raw-run verification remain pending. See the
[negative results and investigation](../finetuning/docs/RESULTS.md#reported-full-nanbeige-comparison-december-14).
No full Q8 comparison is inferred from that Q4 report.

To reproduce candidate **`nanbeige-final-core-v1`**, obtain Viewer access to the
[model folder](https://drive.google.com/drive/folders/1rzlRsBJUPHpE8hT54pe0__cS1CxhUd2c),
then download **`Nanbeige-Q8_0.gguf`**. The
[artifact manifest](../finetuning/models/final-nanbeige/manifest.json) records
exact filenames, sizes, SHA-256 hashes, base revision and training provenance.
The Q4_K_M export is an optional separate quantization comparison. A merged GGUF
needs no adapter, private training dataset or original base weights to load.
Never substitute a base-model download or a synthetic pilot model for this artifact.

From the repository root, using Python 3.11+ for the checksum helper:

```bash
python3 finetuning/tools/verify_final_model.py /absolute/path/Nanbeige-Q8_0.gguf
```

### Serve the verified model

Use llama.cpp **b12020**, source commit
`0ec4027a2a0183de87c007069adddc06e665f7de`, on a Linux x86_64 NVIDIA host.
The CUDA release needs a CUDA 12.8-compatible NVIDIA driver. From the repository root:

```bash
VARIANT=cuda bash finetuning/serve/install_llamacpp.sh
GGUF=/absolute/path/Nanbeige-Q8_0.gguf bash finetuning/serve/run_local.sh nanbeige42 q8_0
```

The installer needs Bash, Python, curl, tar and GitHub access. Its Linux default
is CPU, so keep `VARIANT=cuda` explicit. To reuse an existing correct build,
set `LLAMA_CPP_DIR` to its binary directory consistently for install/launch.
`GGUF` explicitly selects the final model; the helper does not obtain the final
weights from Drive. Do not use the base-model download/conversion route for them.
Keep the endpoint private, or use the launcher's authenticated exposure.

The three identifiers have different roles:

| Identifier | Meaning |
| --- | --- |
| `nanbeige-final-core-v1` | Artifact/candidate identity in your experiment record |
| `nanbeige42` | Model alias exposed by the server |
| `nb-q8-final` / `nb-q4-final` | Already declared benchmark configuration for the corresponding precision |

Never label Q8 as BF16, use an undeclared ID for a test-split run, or change the
frozen run list to fit DEV results. The final configurations require K/F n=5
and A k=4 under the current run list. Use the declared protocol, caps and settings.
The saved small DEV comparison used 65,536 serving context, thinking disabled,
temperature 0.6 and one attempt per task. Training context was 16,384. Those
are provenance fields, not instructions to override the full benchmark protocol.
Client settings must be explicit; server defaults alone do not fix thinking,
sampling or output caps. Formal full evaluation/knowledge grading is recorded
separately from the [development results](../finetuning/docs/RESULTS.md#model-development).
New fine-tuned candidates must pass the prospective
[DEV quality gate](../finetuning/README.md#quality-acceptance-before-full-evaluation)
before full evaluation. Use the same evaluator and real grading; the gate does
not change this benchmark's frozen protocol or registered TEST requirements.

### Native template

The [manifest](../finetuning/models/final-nanbeige/manifest.json) pins
`finetuning/serve/templates/nanbeige42.jinja` and its SHA-256. It joins GRC-Agent's
two leading system messages with a blank line; otherwise it retains Nanbeige's
native template. The original single-system template fails on this agent input.
Do not replace it with an arbitrary upstream version without serialization checks.

### Optional one-answer DEV check

After setup and with the server running, this requests actual model compute.
It uses one DEV item and greedy decoding for a plumbing check, not a quality score
or the registered test protocol. Choose a new output directory each time:

```bash
./gb tier-k run --split dev --base-url http://127.0.0.1:8080/v1 --model nanbeige42 \
  --config-id dev-nanbeige-final --n 1 --limit 1 \
  --sampling '{"temperature":0,"seed":42,"chat_template_kwargs":{"enable_thinking":false}}' \
  --out "$HOME/grc-bench-work/nanbeige-final-dev"
./gb tier-k score "$HOME/grc-bench-work/nanbeige-final-dev"
```

Scoring can create a judge queue; it does not automatically complete formal
knowledge grading. For full evaluation, use the declared sample counts, approved
settings and each tier's actual command instead of this limited DEV example.

## Reproduce and record an evaluation

Pin the evaluator commit before running (`git rev-parse HEAD` and `git status --short`),
then record the agent commit, GNU Radio/catalog version, llama.cpp build, GPU/driver,
model filename/hash/precision, native template hash, endpoint alias, configuration ID,
item split, sample count, sampling/seed/thinking and token/tool/time caps. Record
all intentional protocol departures. A version string alone is not the run identity.

| Output | What it establishes |
| --- | --- |
| `reports/environment.json` from `./gb env` | Actual machine/software record; generated output, review before committing |
| Tier-K output `manifest.json`, `answers.jsonl`, `scores.jsonl`, `summary.json` and judge outputs | Inputs/settings, generated answers, scoring routes and grading completion |
| Tier-A/F episode `episode.json`, `result.json`, transcript/tool traces and grader outputs | Requested episode, execution, failure/cap behavior and outcome |
| `runs/test_run_log.jsonl` | Append-only registration written before an approved test run |

Keep raw answers, episodes and credentials in approved private storage. Share
aggregates, failures, provenance and the exact protocol with Qoherent. Missing
or failed judge requests are not completed grades. Preserve unsuccessful runs;
low loss, a native probe or an old report is not evidence of task accuracy.
To repeat a result, restore the same authorized inputs and immutable versions,
use the recorded settings and a fresh output directory. Do not reuse an old
result directory or bypass the run-log/sandbox guards. Seeds alone do not promise
bitwise generation across hardware/runtimes.

## 4. Source inputs and permissions

The paths below are the evaluator's current fixed layout, relative to the parent
of `grc-bench/`. There is no generic data-root override in `common/paths.py`.
A repository clone or training release asset alone does not provide these inputs.
Do not rename or regenerate private inputs just to make a test pass.

| Input under the parent project directory | Consumers |
| --- | --- |
| `cleaned_data/qoherent_v3_2026-11-01.zip` | Approved cleaned release; DEV reproduction, exclusion audit and placeholder rubric generation; SHA checked by `splits/release.py` |
| `data/GRC_dataset_20261007/dataset/` | Original frozen dataset/twin/label/contamination reproduction and related tests |
| `data/grc-agent-sft-v0.1.0/grc-agent-sft-v0.1.0/` | Original SFT conformance/reference tests |
| `new_data/GRC-Agent_tier1_dataset_v1_toolcalls/tier1_sft_trajectories.jsonl` and `new_data/GRC-Agent_tier2_dataset_v1/tier2_sft_trajectories.jsonl` | Original trace contamination/conformance audits |
| `benchmark and evaluation/_build_scripts/specs_text/` | Original plan/spec text used by some protocol/documentation regressions |

Ask the input owner for authorized copies and verify the relevant manifests/hashes.
Do not put private archives, credentials, raw benchmark answers or run snapshots
into Git. The [training-exclusion contract](../handoff/training_team/START_HERE.md)
protects held-out items; it remains applicable when fine-tuning.

## Checks and known limits

Run from the repository root in the pinned environment:

```bash
./gb env
# Small offline config/serving/integration checks, not end-to-end acceptance:
./gb test tests/test_baseline_names.py tests/test_llama_server.py tests/test_finetuning_handoff.py
# Full regression suite, including input-dependent and slow cases:
./gb test
# Non-slow suite: still needs external inputs for data-dependent cases:
./gb test -m "not slow"
```

`./gb env` writes `reports/environment.json`; review that machine-specific output
before committing it. Tests using scripted models/fixtures differ from actual
model-quality runs. `slow` and `gnuradio` are existing markers, not guarantees
that every remaining test is self-contained. Reproduction/audit commands can
write generated repository outputs; use a separate review checkout when rebuilding.
Do not disable guards, change expected outcomes, delete failed tests or silently
skip missing inputs to claim a green suite.

The last [recorded integration comparison](../finetuning/docs/RESULTS.md#evaluation-regression)
found identical outcomes on 1,669 shared non-slow cases: 47 failures and 94 errors
in both local setups, plus four additional passing integration checks. Those
failures include unavailable legacy inputs and fixture/runtime expectations;
this cleanup is not a claim that they are fixed. The 78 slow cases were outside
that completed comparison. Fine-tuning CI and documentation checks do not establish
a complete sandbox/full-benchmark pass.

### WSL Git ownership

If Git reports dubious ownership for a Windows-mounted checkout, verify that
it is your trusted repository and scope the exception to the command process:

```bash
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD" ./gb test tests/test_baseline_names.py
```

This example assumes no other `GIT_CONFIG_*` overrides are in use. Do not disable
ownership checks globally or trust arbitrary directories. A native Linux-owned
checkout normally avoids this issue.

## Docker

`docker/Dockerfile` is a reference image specification. A completed image-build
qualification is not recorded here; it is not the default setup route. It also
needs authorized GRC-Agent access, and namespace/sandbox support must be checked
in the target container host. Use the native Linux/WSL guide above for the
maintained setup path. The Colab guide documents its own Ubuntu-rootfs route.

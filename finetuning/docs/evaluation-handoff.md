# Final Nanbeige Ã¢â€ â€™ teammate full evaluation

Use candidate **`nanbeige-final-core-v1`**, not a pipeline smoke-test model and
not the downloaded Nanbeige base. Start with its Q8_0 merged GGUF to preserve
comparability with the DEV/base inference format. The Q4 export is an optional
separate quantization comparison. No adapter, original base weights or training
data is needed to load a merged GGUF.

## Obtain and verify the final export

The [manifest](../models/final-nanbeige/manifest.json) contains private Drive URLs,
byte counts, SHA-256 checksums, base revision and training/evidence identities.
Request Viewer access from the owner if necessary. Download `Nanbeige-Q8_0.gguf`
through the linked private folder/file, then verify it before serving:

```bash
python tools/verify_final_model.py /absolute/path/Nanbeige-Q8_0.gguf
```

The verifier also accepts the manifest's exact Q4 filename. It checks size and
SHA-256 by streaming the file; no GPU is used. Never substitute a base GGUF or
call `serve/get_gguf.sh` to obtain this final model: that workflow downloads or
converts base models.

## Serve with pinned tooling

On the approved Linux x86_64 NVIDIA host, use llama.cpp b12020, source commit
`0ec4027a2a0183de87c007069adddc06e665f7de`. From `grc-bench/finetuning/`, install the
CUDA release explicitly (the installer's default Linux variant is CPU):

```bash
VARIANT=cuda bash serve/install_llamacpp.sh
```

This release uses CUDA 12.8; use a compatible NVIDIA driver. The installer needs
Bash, Python 3.11+, GitHub access, curl and tar. If the host already has the
correct CUDA build, set `LLAMA_CPP_DIR` to its binary directory and use it
consistently during install/launch. Then:

```bash
GGUF=/absolute/path/Nanbeige-Q8_0.gguf bash serve/run_local.sh nanbeige42 q8_0
```

This deliberately overrides the base-model path while reusing Nanbeige's native
template and pinned server settings. The server alias remains `nanbeige42`;
label the evaluation candidate `nanbeige-final-core-v1` in the benchmark record.
The native template path/hash are in the manifest. Inspect `serve/models.json`
for context, KV cache and sampling defaults, and record any explicit overrides.
Keep the local endpoint private or use the launcher's authenticated exposure.

## Keep the teammate benchmark authoritative

The evaluation engine at this repository's root remains authoritative; use
`./gb` from `grc-bench/` in its original pinned evaluation environment. Use its agreed baseline protocol, headless GRC agent/sandbox, split,
grader, tool schema, agent commit and execution caps. Supply this candidate's
endpoint/model alias through that benchmark's existing configuration. The training subproject does not replace the benchmark CLI or feed benchmark
items into training.

The saved DEV comparison used 65,536 serving context, thinking disabled,
temperature 0.6 and one attempt per task. Training context was 16,384. Client
settings must be explicit: server defaults alone do not guarantee matching
thinking, token limits or sampling. DEV knowledge token caps are not the full
benchmark contract. Record any departure from the teammate baseline protocol.

The handoff record should include the final GGUF hash, candidate ID, this repo's
commit, benchmark/agent/sandbox revisions, hardware/runtime, template hash,
quantization, context, sampling/thinking, token/tool/time caps, task split and
attempt count. Keep raw episodes/answers in approved private storage; return
aggregate F/A outcomes, graded knowledge scores, failures and runtime metadata.

Formal knowledge grading and independent full-benchmark evaluation remain
pending. Compare against the team's already measured base Nanbeige and base NMC
under the declared protocol; rerun baselines only if protocol differences make
those results incomparable. See [development results](../reports/model-development/README.md).

## Registered test-run configuration

The current declared run list already contains `nb-q8-final` and `nb-q4-final`.
Use `nb-q8-final` for this Q8_0 export or `nb-q4-final` for its Q4_K_M export,
while recording `nanbeige-final-core-v1` plus the exact hash as artifact provenance.
The server's model alias stays `nanbeige42`; it is distinct from the benchmark
configuration ID. Never label the Q8 file as BF16 or use a new unregistered ID
for a test-split run.

Do not change the frozen run list, sample counts, grading, caps or splits to fit
DEV results. The root `docs/preregistration/run_list.yaml` specifies test runs
(K/F n=5, A k=4 for these final configurations). Small one-attempt DEV results
are not substitutes. Training context 16K and earlier DEV serving context 64K
are provenance, not authority to override the registered evaluation protocol.

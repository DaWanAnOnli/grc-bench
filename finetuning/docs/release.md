# Release review and delivery

Proposed first release: **`finetuning-v0.1.0`**, package **`qoherent-ft` 0.1.0**.
This tag has not been created. The benchmark's existing `v1.0` tag is separate.
The current candidate remains on [PR #1](https://github.com/DaWanAnOnli/grc-bench/pull/1).
Review and merge approval come before tagging or publishing a GitHub release.

## Reviewer checklist

- Read [support scope](support.md), [quickstart](quickstart.md) and the
  [teammate guide](../../handoff/finetuning/README.md).
- Check the [verification record](../reports/pipeline-validation/teammate-verification.json):
  teammate success is reported; exact commit/model/hardware/stages are not yet supplied.
  Record those details when available without expanding the claimed scope.
- Confirm source install, synthetic preparation, notebook guards, checksums,
  package contents and CI are passing. Weight downloads/GPU actions are explicit.
- Review the [evaluation comparison](../reports/pipeline-validation/grc-bench-integration.md):
  all 1,669 shared non-slow outcomes match upstream, with four additional passes.
  The 47 failures/94 errors are baseline issues, not an all-green evaluation claim;
  the 78 slow cases were outside the completed comparison.
- Preserve the three unrelated local Colab/preflight edits separately; they are
  not part of this PR. No benchmark source, items, split, pin or run-list edits
  are included in the fine-tuning integration.
- Keep private releases, raw answers, weights, credentials and generated builds
  outside Git. The final model is linked by immutable checksums, not bundled.

## Build a review candidate

From `grc-bench/finetuning/`, in the lightweight controller with `uv==0.9.17`:

```bash
python tools/build_release.py --ref HEAD --out /absolute/path/outside/grc-bench/release-candidates
```

The command reads **only the specified committed Git tree**. It excludes dirty
local edits and builds in a temporary directory, preserving fingerprinted bytes.
It writes a commit-named output directory containing:

- `qoherent_ft-0.1.0-py3-none-any.whl` — installable controller/engine;
- `grc-bench-finetuning-v0.1.0.tar.gz` — training source, examples, docs and handoff;
- `RELEASE.json` — source commit, version, qualified runtime identity and artifact hashes;
- `SHA256SUMS` — checksums for both artifacts and the release manifest.

The source archive excludes benchmark items/answers and the evaluation engine.
For full benchmark work, clone the complete GRC-Bench repository separately.
The archive is for the training workflow; extract it and work in its `finetuning/`
subdirectory. The wheel alone does not contain the notebook/examples. Repository
checkout remains the primary teammate delivery path.

CI builds a review candidate on Ubuntu/Python 3.12 and uploads it as a workflow
artifact. This does not create a Git tag or publish a release. Review artifacts
are tied to that workflow's tested commit; they are not final release assets.

## After the user approves

1. Merge the reviewed PR through the repository's normal maintainer process.
2. Check out the **exact merged commit**, confirm CI, and create the scoped
   `finetuning-v0.1.0` tag there; leave benchmark tags untouched.
3. Rebuild using that merged SHA. A merge/squash changes the source commit, so
   rebuild even if the training files are identical to the review candidate.
4. Publish the tag, release notes, artifacts and `SHA256SUMS` through the maintainer.
   Release notes state scope, tested paths, remaining limits and private data/model access.
5. Send the tagged repository URL and [handoff guide](../../handoff/finetuning/README.md).
   Give final-model evaluators Viewer access to the model folder. No old ZIP is required.

Runtime/project metadata remain at 0.1.0 for this cleanup; the original frozen
qualification manifest remains historical evidence. A newly built wheel has its
own checksum and must not be presented as the original frozen wheel. Future
runtime changes need a version/fingerprint review and appropriate requalification.

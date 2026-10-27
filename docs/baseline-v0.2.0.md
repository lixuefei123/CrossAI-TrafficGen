# Frozen baseline: baseline-v0.2.0

The annotated Git tag `baseline-v0.2.0` freezes package version 0.2.0, transaction
profile/schema v1, default inference/cache configs, handwritten integration
fixtures, pinned test/build dependencies, and seven golden output files under
`baselines/v0.2.0`. Further experiments should reference the tag/commit, not a
moving main branch. An immutable Git tag is a version identifier, not an
assertion of signed provenance or a published cloud environment snapshot.

The intended baseline is open-loop, full uncompressed input KV, Llama 3.1 8B
dimensions with two-byte storage, two prefill/two decode nodes, default
round-robin placement, one QP per used pair, and the explicit illustrative
prefill service model. A separate cache-reference golden fixture tests finite
LRU lifecycle/bytes under independent transfer timing. Neither is measured GPU
performance, a real observed cross-domain trace, or STORM/ns-3 output.

## Restore on Ubuntu without overwriting your work

In your existing repository:

```bash
cd ~/workspace/CrossAI-TrafficGen
git status
git fetch origin --tags
```

With a clean tree, inspect the frozen version using:

```bash
git switch --detach baseline-v0.2.0
```

Older Git without `switch` can use `git checkout --detach baseline-v0.2.0`.
Do not reset/clean local changes to reach the tag. A detached checkout is for
reproduction; create a branch before new development. Return to `main` with
`git switch main` (or `git checkout main`).

## Recreate and verify

From the frozen checkout, use a dedicated virtual environment:

```bash
python3 -m venv .venv-baseline
source .venv-baseline/bin/activate
python -m pip install -r requirements-baseline.txt
python -m pip install --no-build-isolation -e .
python -m pip check
python -m pytest -q
python scripts/verify_baseline.py --require-toolchain
```

The pinned tools and editable build were tested in newly created CPython
3.10.22 and 3.12.14 environments: both passed 117 tests, all seven golden files
and the optional complete public-trace check. Your Ubuntu should run the same
checks rather than infer readiness from a successful pull. Conditional
Python<3.11 test dependencies are pinned as well. Dependency installation needs
package-network access; subsequent golden
verification is offline and requires no GPU, ns-3 or external data. Pins freeze
package versions, not byte-identical OS/interpreter binaries or artifact hashes.

The verifier checks frozen input/config/schema SHA-256, regenerates both profiles
in a temporary directory, compares all seven output files byte for byte, and
validates the normative transaction/completion example. Expected artifacts are
checked into GitHub, so generated files are inspectable without running code.
`baseline.json` contains hashes, exact profile commands and limitations.

To also verify the public full Conversation reference using the file already on
your Ubuntu machine:

```bash
python scripts/verify_baseline.py --require-toolchain \
  --public-trace data/conversation_trace.jsonl
```

This accepts only upstream revision
`ef54c9ad460ad9e1c111675a242322d7d2f8d1aa`'s file content:

```text
SHA-256: b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df
Requests / transactions:          12,031 / 12,031
Full-KV baseline payload bytes:   18,978,415,968,256
Cache-reference transfer bytes:   18,171,230,552,064
Cache-reference saved bytes:         807,185,416,192
```

If the locally downloaded default-branch data has a different checksum, the
optional check fails intentionally. Do not edit expected hashes to make it pass;
obtain the pinned data or skip that optional check and report it unrun. The
public data is not redistributed in this baseline.

## Interface review conclusion

The contract provides the inputs needed for initial STORM work: exact logical
group size, stable directed QP identity, posting eligibility, dependency graph
and application correlation. Size/remaining/backlog are not confused with packet
counts. Timestamp batching, group-tail completion and lossless integer parsing
are explicit. The [integration checklist](storm-integration-checklist.md)
enumerates the observable and runtime assertions a future adapter must pass.

Confirmed here: generator reproducibility and software-level input/output
contract checks. **Not confirmed:** callback mapping, transport execution,
STORM arbitration/grants, packet-level accounting or end-to-end inference in
ns-3. There is no simulator implementation to run yet. Freezing makes these
remaining requirements reviewable; it does not claim integration is complete.

The handwritten completion example is a normative valid outcome, not recorded
simulation. The completion validator is a necessary interface check, not a proof
of STORM correctness. Consult the two JSON schemas and
[transaction semantics](transaction-interface.md) before implementing a loader.

## Changes after freeze

Never move/overwrite the baseline tag or regenerate its golden files to hide a
regression. Make fixes in new commits and identify a new baseline tag when
needed. Breaking fields, event ordering, units, QP/group meaning or completion
semantics require an explicit new schema/profile version. Add new configs or
profiles rather than changing the frozen default input files in place.

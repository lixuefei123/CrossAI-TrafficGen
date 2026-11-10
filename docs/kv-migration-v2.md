# KV migration v2: one task, one STORM logical transaction

## Audit of baseline v0.2.0

The original code maintained target cache state and computed prefix hit lengths,
then emitted a v1 transaction with an aggregate byte count. It did **not** have
an explicit migration task, miss-block token/data ranges, task-to-transaction
registry, WR/SGE slicing, unique-WR completion state, or a lossless WR exporter.
Partial/unhashed tokens were included arithmetically but were not explicit
blocks. In addition, its target lookup stopped at the first gap and could resend
a resident suffix after that gap. Do not claim v1 satisfies this v2 contract.

The `baseline-v0.2.0` tag, schemas and seven golden outputs remain unchanged.
Package 0.3.0 adds the **v2 migration path**; legacy `mooncake` / `mooncake-cache`
commands remain for frozen reproduction, not the migration implementation.

## Business identity and processing order

```text
Mooncake request / explicit node-domain mapping and prefill readiness
  -> destination-domain block lookup
  -> exact miss-block list
  -> MigrationTaskBuilder
  -> TransactionBuilder (one STORM logical group)
  -> deterministic WR Slicer
  -> validated ns-3 interchange export v2
```

Identity is the tuple `(request_id, source_domain, destination_domain)`.
Different requests, source domains or destination domains never merge. The
CLI assigns request IDs by original trace line and records the source SHA-256;
IDs are unique within a run, not global across independent trace files/runs.
Optional fanout routes the same request to multiple distinct destination
domains; each gets a separate task and transaction.

`migration_task_id` is a stable SHA-256 of the canonical identity tuple;
`transaction_id` is a stable SHA-256 of that task ID. Builders are idempotent
within a workload: repeated identical builds return the same object/identity;
conflicting attempts to create a second task/transaction fail. Changing WR
size/SGE limits does not change either ID or task grouping. Empty miss lists
produce **no task and no transaction**. Do not construct a zero-byte group.

## Block lookup and cache residency

`kv_blocks.make_blocks` walks input tokens in original 512-token block order.
Every block records request ID, original index, half-open `[token_start,
token_end)` range, exact KV `size_bytes`, hash ID when supplied, and contextual
cache key when verified. Block data is the logical byte interval `[0,size_bytes)`.
KV size uses the configured model dimensions and element width.

Keys include the model config and chained preceding hashes, not request ID.
Identical prefixes can therefore reuse cache across requests, while a matching
later hash with different prefix context does not falsely hit. Residency is
checked in the actual **destination-domain cache**, not a global seen-hash set.

Two distinct quantities are recorded:

- **Continuous reusable prefix:** stop counting at the first absent block.
- **Network misses:** all blocks absent at this lookup. Resident blocks beyond a
  gap are still not sent: they can be assembled with the missing earlier blocks.

`PrefixLookup` is an immutable hit/miss partition witness. The task builder
requires that witness and rejects hit inclusion or omitted misses. The bundle
validator checks the same relationship across the exported files. This verifies
descriptors against the generator's snapshots, not independently observed
production cache logs or authenticity of manually fabricated snapshots.

The final incomplete block is always represented with its exact token count
and bytes. Partial and unhashed blocks conservatively have no verified reusable
key and always miss; even a supplied tail hash is not treated as proof of an
arbitrary partial-token cache identity. They are never silently dropped or
rounded up to a full 512-token transfer. Supporting reusable partial intervals
would require additional verified trace/cache semantics.

Each configured destination domain has an explicit shared LRU byte pool. Node
mapping is a deployment assumption: two nodes mapped to the same domain share
this logical pool. Hits are pinned during use. New full hashed blocks become
visible only through `admit_completed`, called at reference transfer completion
by the offline replay (actual receive completion in a future live adapter).
An inflight request is not a cache hit; requests are not coalesced. Eviction
causes a later lookup to miss again. Active private KV copies are outside the
reusable-pool capacity; this is not a complete GPU-memory admission model.

## Migration task and transaction data

A task contains exactly:

```text
migration_task_id, request_id, source_domain, destination_domain,
miss_blocks, total_migration_bytes
```

`sum(block.size_bytes) == total_migration_bytes`. Blocks are immutable, ordered,
nonoverlapping, and all belong to the original request. The transaction contains
the same identity and blocks, `total_bytes`, an initially empty `wr_list`,
`remaining_bytes = total_bytes`, plus physical `src`, `dst`, `qp_id` and
`release_time_ns`. Only after creation does the slicer fill its WR list. Domain
identity is separate from physical node and persistent QP identity.

Each WR contains `wr_id`, `transaction_id`, transaction-byte offset, unique
payload bytes and SGEs. Each SGE records block ID, original block token range,
block-byte offset, length and transaction-byte offset. A WR can span several
blocks, including discontiguous misses separated by resident blocks, without
transferring that resident gap. SGEs are symbolic block-buffer ranges, not raw
host pointers or a claim about a GPU tensor's physical allocation.

The validator independently checks:

1. Exactly one transaction per task and no extra/duplicate tasks or transactions.
2. Task blocks equal lookup misses, never hits, with no omitted misses.
3. Sum of miss-block sizes = task bytes = transaction bytes = sum of WR payloads.
4. WR transaction intervals partition `[0,total_bytes)` in order.
5. SGEs cover every needed block interval exactly once, with no holes, overlaps,
   reordered data, foreign/hit blocks, or lost token ranges.
6. QPs and physical nodes have consistent endpoint/domain bindings.
7. Exported traffic starts uncompleted and manifest counts match actual records.

## WR completion semantics

`StormLogicalTransaction.complete_wr(wr_id)` completes a full WR. For partial
callbacks use `complete_wr(wr_id, offset=N, length=M)` with WR-local byte ranges.
The transaction unions completed intervals and credits only newly completed
bytes. Duplicate WR callbacks and overlapping ranges return zero or only the
new delta; packet retransmission does not decrement the same byte twice.
Out-of-order WR completions are supported for accounting. After all WRs complete,
`remaining_bytes == 0`.

The exported discriminator is:

```text
remaining_bytes_semantics = total_minus_unique_wr_completed_bytes
```

This user-requested completion counter is **not** STORM's sender first-TX or
receiver unique-RX remaining counter from the paper. The future RNIC/simulator
must track those separately and preserve group identity until transport group
completion. WR count is not QP logical backlog: one task stays one backlog unit.
Initial traffic export rejects already completed/partially completed objects.

## Run on Ubuntu

If you are currently detached at the old frozen baseline, first return to main
without deleting your downloaded data or outputs:

```bash
cd ~/workspace/CrossAI-TrafficGen
git status
git checkout main
git pull --ff-only origin main
source .venv/bin/activate
python -m pip install -e .

python -m crossai_trafficgen mooncake-migrate \
  --trace data/conversation_trace.jsonl \
  --config configs/mooncake.llama31-8b.example.json \
  --cache-config configs/cache.reference.example.json \
  --migration-config configs/migration.example.json \
  --output-dir outputs/conversation-migration-v2 --limit 128

python -m crossai_trafficgen validate-migrations \
  --bundle-dir outputs/conversation-migration-v2
```

Remove `--limit` for the full trace. Large workloads produce substantial block/
WR descriptors; no actual KV tensors or payload buffers are allocated. Choose
a new output directory; existing results are never overwritten. The default
maximum WR is 64 MiB with at most 16 SGEs, a deterministic slicing cap rather
than a fitted WR distribution. Altering the cap cannot split logical tasks.

Domain mapping/cache budget and `fanout_destination_nodes` are in the migration
config. Empty fanout uses the configured placement's single destination node;
`[2,3]` sends the same request to both example destination domains. Selecting
multiple fanout nodes in one destination domain is rejected, so it cannot
create duplicate tasks for the same request/domain pair.

Output files:

| File | Meaning |
| --- | --- |
| migration_tasks.jsonl | One nonempty migration task per line |
| transactions.jsonl | One v2 logical transaction including nested WRs/SGEs per line |
| ns3_traffic.jsonl | Identical lossless transaction/WR records for the future ns-3 loader |
| cache_lookups.jsonl | Original blocks plus hit/miss ID partition and cache revision |
| requests.jsonl | Original request fields, hash IDs and modeled prefill timing |
| routes.jsonl | Per-request/domain lookup, hit bytes, task link and reference finish |
| manifest.json / cache_report.json | Configs, checksums, counts, assumptions and per-domain occupancy |

V2 JSON Schemas are `schemas/migration-task-v2.schema.json` and
`schemas/ns3-traffic-v2.schema.json`. Schema alone cannot validate cross-record
bijectivity/coverage or duplicate keys; use `validate-migrations` as well.
`read_ns3_traffic` reconstructs real Python transaction/WR/SGE objects and checks
their exact ranges. `read_bundle` additionally verifies tasks, lookups, manifests
and equality of canonical and ns-3 exports.

## Actual execution evidence and limits

T01–T14 are named automatic tests in `tests/test_migration_tasks.py`, alongside
negative cases for missing/overlapping WR data, foreign/hit blocks, duplicate
identities, callback deduplication and range overflow. The handwritten four-
request sample is checked into `examples/migration-v2` and read back by a test.
It has 4 tasks, 4 transactions, 8 WRs and 131,072 bytes of explicit partial tails.

The first 128 requests of the official Conversation file at Mooncake revision
`ef54c9ad460ad9e1c111675a242322d7d2f8d1aa` were converted and read back: **128 tasks,
128 transactions, 3,635 WRs**, using the example configs. Total migration bytes
were 239,276,654,592; 8,388,608,000 resident bytes were excluded. This is a
representative integration check, not a claim that the entire public trace was
executed in ns-3.

**The exporter is implemented; a native C++ ns-3 v2 loader and STORM are not.**
The JSONL is an explicit loader contract, not a legacy five-column flow file.
Do not flatten WRs into unrelated flows or pretend an unchanged ns-3 binary can
consume it. A loader must retain migration_task_id/transaction_id across all WRs,
resolve SGEs to logical payload, manage unique progress and terminal group events.
Reference completion timestamps only drive offline cache snapshots; they are
not prescribed STORM outcomes. Closed-loop comparisons must replace reference
admission with actual receiver-complete callbacks.

## Changed files and verification

| File(s) | Change |
| --- | --- |
| src/crossai_trafficgen/kv_blocks.py | New block representation and destination-domain stateful lookup/LRU/pins |
| src/crossai_trafficgen/migration.py | New task builder, one-to-one transaction builder, unique-WR completion accounting |
| src/crossai_trafficgen/wr_slicer.py | New WR/SGE slicer and exact independent interval coverage validation |
| src/crossai_trafficgen/migration_replay.py | New trace-to-task pipeline, domain/fanout config, timed cache admission and bundle output |
| src/crossai_trafficgen/ns3_export.py | New lossless v2 export/import and cross-file identity/byte/limit validation |
| src/crossai_trafficgen/__main__.py, __init__.py | New CLI commands/API exports; label v1 commands legacy |
| pyproject.toml, README.md | Package 0.3.0 and v2 entry-point guidance |
| configs/migration.example.json | Explicit domain maps, domain cache capacities, WR/SGE caps and optional fanout |
| schemas/migration-task-v2.schema.json, ns3-traffic-v2.schema.json | New interchange record schemas |
| tests/test_migration_tasks.py | T01–T14 plus corruption, completion deduplication, deterministic regeneration and integration tests |
| docs/kv-migration-v2.md | Audit, implemented semantics, limits and runnable commands |
| examples/migration-v2/*.jsonl, *.json | Eight generated task/transaction/WR/cache/provenance example files |

The complete suite passes **157 tests on CPython 3.10.22 and 3.12.14**, including
all T01–T14 cases. Both environments also regenerate the original seven v0.2.0
golden outputs byte for byte. No frozen baseline files or tags are modified.

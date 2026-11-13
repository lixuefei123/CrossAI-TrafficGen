# Dual data center 128-host spine-leaf mapping

This is a **generator-side** topology/host/QP identity profile. It does not
implement another ns-3 adapter, change RDMA core code, select network paths or
set inter-DC links. Use the existing adapter and the unchanged v2 transaction
format. Task -> transaction -> WR/SGE semantics remain unchanged.

## Physical inventory and IDs

`configs/topology.dual-dc-128.json` defines:

| Resource | DC1 | DC2 | Total |
| --- | --- | --- | ---: |
| Hosts | 0–127 | 128–255 | 256 |
| ToRs | 256–263 | 264–271 | 16 |
| Spines | 272–279 | 280–287 | 16 |

Switch IDs are explicit globally disjoint logical labels; they can be changed
to other nonoverlapping uint32 ranges >=256 in the topology config. Host ranges
are fixed by this profile. This mapping does not create or reorder native ns-3
nodes; keep the adapter's ID mapping consistent with these labels.

In each DC, local hosts 0–15 attach to the first ToR, 16–31 to the second, etc.
Every ToR has 16 hosts and connects to **all eight local spines**. The profile
contains 256 host–ToR links and 128 ToR–spine links (384 intra-DC links), counted
once per physical connection. A Host's `spine_ids` lists spines reachable via
its attached ToR, **not direct Host–Spine links**. The inter-DC connection,
bandwidth/delay and routing remain in the existing adapter/simulator config;
no inter-DC link is invented here.

The validator rejects different host/ToR/spine counts, nonuniform attachment,
missing/cross-DC spine adjacency, duplicate switch/host IDs and wrong DC roles.

## Candidate hosts, enabled hosts and actual participants

All 128 DC1 hosts are Prefill candidates, all 128 DC2 hosts Decode candidates.
The topology config defaults to enabling all candidates. It does not force all
enabled hosts to participate, especially for short traces or affinity placement.

Change these fields to limit the candidate set used by a run:

```json
{
  "active_prefill_hosts": 16,
  "active_decode_hosts": 32,
  "selection_policy": "spread_tors",
  "qps_per_pair": 8,
  "prefill_host_ids": null,
  "decode_host_ids": null
}
```

This is a fragment of the config. Counts must be 1–128. `spread_tors` selects
one host from each ToR before taking the next host per ToR, distributing the
enabled set as evenly as possible. `first_n` selects ascending IDs instead.
For any specific candidates, supply explicit lists of the configured lengths,
e.g. `[127]` and `[255]` with counts 1/1. Duplicate, out-of-DC or mismatched IDs
are rejected. Explicit list order is preserved for placement.

Existing round-robin/random/prefix-affinity/least-prefill-finish policies operate
only inside the resolved enabled pools. Round-robin on equally sized pools
visits corresponding pairs, not every potential pair. Use the existing
`uniform_random` policy in the inference config to explore many pairs. No policy
may choose a disabled host or map Prefill to DC2 / Decode to DC1.

When `--topology-config` is supplied, it explicitly owns the host pools,
node-to-domain maps and **8 QPs per pair**, overriding legacy endpoint lists and
QP count in the base inference config. Model, timing, placement policy/seed and
arrival scale still come from the base inference config. The generator records
the fully resolved config in the manifest. API callers must bind using
`topology.bind_inference_config(...)`; incompatible manually supplied configs
are rejected before trace processing.

## Migration/domain configuration

Use `configs/migration.dual-dc.example.json` with the topology profile. Source
and target domain maps are derived for all 256 hosts: source DC1, target DC2.
Explicit maps, if supplied, must agree with the profile; a legacy domain-a/b/c
mapping is rejected rather than silently reused. Enabled hosts must have maps.

The example specifies an 8-GiB **shared destination-domain cache pool for DC2**,
following the existing v2 domain-cache abstraction. It is not 8 GiB per Decode
host or a new GPU memory model. Adjust the explicit DC2 budget for your study.
One request selects one Decode host; the existing one-request/one-target-domain
task identity remains intact. Multiple fanout nodes in the same DC2 domain are
not separate migration tasks and remain rejected by the existing v2 contract.

## Eight persistent QPs, lazy by actual directed pair

`qp_pool.PersistentQPPools` starts with **zero pairs**. The first nonempty
migration transaction for `(src,dst)` registers eight stable QP identities:

```text
qp-<src>-<dst>-0 ... qp-<src>-<dst>-7
```

Transactions on this pair rotate through those eight IDs and then reuse them.
The pool persists across transactions. No Cartesian product of the 128 × 128
possible pairs is instantiated. An all-hit route has no network transaction and
does not register a new pair. Every actual pair has eight logical pool entries;
a short run need not reference every slot. This registry is generator metadata,
not a modification of native RDMA QP allocation.

QP IDs are globally unique **as pool identities**, bind to one directed pair,
and are intentionally repeated by transactions reusing the same persistent QP.
At most eight distinct QP IDs appear for any directed pair. The validator rejects
ninth/foreign/duplicate QPs and pools for pairs that never transmitted a task.

## Run on Ubuntu

```bash
cd ~/workspace/CrossAI-TrafficGen
git checkout main
git pull --ff-only origin main
source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m crossai_trafficgen validate-topology \
  --config configs/topology.dual-dc-128.json

python -m crossai_trafficgen mooncake-migrate \
  --trace data/conversation_trace.jsonl \
  --config configs/mooncake.llama31-8b.example.json \
  --cache-config configs/cache.reference.example.json \
  --migration-config configs/migration.dual-dc.example.json \
  --topology-config configs/topology.dual-dc-128.json \
  --prefill-host-count 4 --decode-host-count 8 \
  --output-dir outputs/dual-dc-128 --limit 128

python -m crossai_trafficgen validate-migrations \
  --bundle-dir outputs/dual-dc-128
python -m crossai_trafficgen validate-topology \
  --bundle-dir outputs/dual-dc-128
```

The host-count flags override the two counts in the topology file. If explicit
host lists are configured they must still match; flags never silently discard
explicit lists. Count flags without a topology profile are rejected. Omit the
flags to use the file's counts, and remove `--limit` to process the full trace.
To smoke-test without a download, use
`tests/fixtures/mooncake.reuse.synthetic.jsonl` as the trace. Use a new output
directory; existing outputs are not overwritten.

## Output compatibility and validation

The existing eight v2 bundle files remain. `transactions.jsonl` and
`ns3_traffic.jsonl` retain their original schema/fields and full task, WR and SGE
information. There are no new requirements inside individual transaction rows.
The new profile additionally writes:

- `topology.json`: every host's DC/Host/ToR/spine mapping, every ToR's hosts and
  uplinks, every spine's ToRs, physical inventory and resolved enabled pools.
- `qp_pools.json`: only actual directed communicating pairs, their eight QP IDs
  and transaction assignment counts.

The manifest contains matching topology/QP metadata and acceptance statistics.
`validate-migrations` checks the existing task/WR invariants and additionally
checks the topology when present. `validate-topology --bundle-dir` checks both
the full graph and actual transaction/QP bindings. Sidecar/manifest disagreement,
incorrect enabled pools, domain confusion and stale counts are rejected.

No adapter, RDMA core, v2 schemas or frozen baseline files are changed. Without
`--topology-config`, old configurations/outputs remain backward compatible;
the old golden outputs and checked-in v2 example still reproduce unchanged.

## Validation evidence

Tests in `tests/test_topology.py` independently count all host and switch sets,
verify every ToR's 16-host/8-spine adjacency, role ranges, enabled-pool selection,
boundary hosts 127/255, all placement policies, lazy QP allocation, persistent
reuse and rejection of invalid bindings. They also check unchanged v2 row
fields and topology/QP sidecar corruption detection.

The first 128 requests of the official Conversation trace at Mooncake revision
`ef54c9ad460ad9e1c111675a242322d7d2f8d1aa` were generated using the command above:

| Item | Observed generator result |
| --- | ---: |
| Physical Hosts / ToRs / Spines | 256 / 16 / 16 |
| Enabled Prefill / Decode hosts | 4 / 8 |
| Tasks / Transactions | 128 / 128 |
| WRs | 3,633 |
| Actual directed communicating pairs | 8 |
| Registered persistent QPs | 64 (8 per pair) |
| Distinct QPs referenced by transactions | 64 |

Both migration and topology validators passed. This establishes generator
mapping and descriptor correctness, not an ns-3 execution/performance result.
The complete suite passes 189 tests on CPython 3.10.22 and 3.12.14, including
the existing task/transaction/WR tests and 32 new topology/QP cases. The original
seven frozen golden outputs and the checked-in v2 example remain unchanged.

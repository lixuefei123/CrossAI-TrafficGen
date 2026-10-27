# Logical transaction interface v1

This JSONL contract separates workload modeling from a future STORM ns-3
implementation. It is not an existing ns-3 flow-file format. No simulator
adapter is implemented yet; Mooncake parsing/generation is available. TrafficEvent remains available
for simple normalized events; Transaction describes replayable logical work.

Each UTF-8 line is a JSON object. Integer times are nanoseconds; payload sizes
are bytes (exclude network headers, ACKs and retransmissions).

| Field | Contract |
| --- | --- |
| schema_version | Required integer, currently 1 |
| transaction_id | Required globally unique nonempty string |
| src, dst | Required distinct uint32 node IDs; topology mapping is external |
| qp_id | Required nonempty string; globally identifies one directed endpoint pair |
| size_bytes | Required positive uint64 integer, total logical transaction payload |
| release_time_ns | Required integer in [0, 2^63-1], earliest submission time in ns |
| dependencies | Array of transaction IDs, default empty; all must complete before submission |
| request_id, job_id | Optional application correlation strings, default null |
| metadata | JSON object, default empty; provenance and assumptions, not scheduling instructions |

Unknown fields, unsupported versions, duplicate IDs, missing dependencies and
dependency cycles must be rejected before simulation. JSON duplicate keys and
non-finite numbers are rejected, including inside metadata. Object keys are
strings. Parse integer fields losslessly (never through a double/uint32 flow-size
temporary). `schemas/transaction-v1.schema.json` is the record-level JSON Schema;
graph validation additionally requires the Python validator or an equivalent.
JSON Schema alone cannot detect duplicate object keys or enforce integer-token
lexical encoding: numeric literals such as 1.0/1e3 are rejected for integer
fields by this profile even when a schema engine regards them as integral.
File order is stable and
breaks ties; it is not an implicit dependency. Forward dependency references are
allowed. Empty workloads are representable but are not readiness tests.

## Runtime semantics

Submit at max(release_time_ns, completion times of all dependencies). A later
record may submit before an earlier record if the earlier one is not ready.
Transactions submitted to the same QP are FIFO in submission order; break equal
submission timestamps by JSONL record order. An unready transaction must not
reserve the QP head or count towards backlog. Submission means enqueueing logical
work, not sending its first packet. The frozen v1 profile has no extra host
posting delay: submission equals this eligibility time. At each timestamp apply
all terminal completions, resolve all eligible submissions, enqueue in file
order for ties, then arbitrate. Do not begin arbitration between same-time posts.

A transaction is one STORM logical group, even if split across WRs or packets.
The simulator tracks its HoL remaining payload, completed bytes and number of
submitted logical groups behind HoL. It must not count fragments as backlog.
The group closes and the QP advances only at group-tail transport completion
(the modeled CQE), following the uploaded STORM paper §3.5/§4.2. A subsequent
group on that QP cannot send its first payload before this point. This profile
does not model speculative cross-group pipelining.

Sender remaining bytes decrease on first transmission of unique payload, receiver
remaining bytes on unique receipt. Retransmissions do not decrement either
counter twice. Sender remaining zero is not a CQE and must not retire a group.
Backlog counts posted groups behind HoL, excludes HoL, and is zero for an idle
QP. Packet/WR fragmentation does not create groups or extra backlog units.

`receiver_complete_time_ns` is unique payload arrival; `completion_time_ns` is
group-tail sender transport completion after the receiver is complete. Dependencies
are released at the latter. Cache admission in a future closed-loop adapter can
use receiver completion, with request pins released separately; it must not
silently reuse a reference-model prediction. The concrete ns-3 callbacks remain
an integration requirement, not a claim of existing adapter support.

QP transport reliability and ordering remain transport responsibilities.
Priority assignment, BDP, receiver slots, grants and packetization are simulator
configuration/runtime state; they are not supplied by this workload format.
Do not turn every transaction into a separate QP implicitly.

## Shared validation fixture

`configs/transactions.v1.example.jsonl` is synthetic, not Mooncake-derived.
At time zero, `small` and `large` submit to q0, in that order, while `incast`
submits from another sender to the same receiver. `large` is queued behind
`small` after the mandatory same-time batch enqueue. `dependent`
cannot submit until `large` completes and time 1000 ns has been reached.
Names small/large are illustrative; BDP classification depends on topology.

The future ns-3 loader should reject invalid inputs and preserve these transaction
boundaries. Completed-run records have exactly `schema_version: 1`,
`transaction_id`, `submit_time_ns`, `first_payload_tx_time_ns`,
`receiver_complete_time_ns`, `completion_time_ns`,
`unique_payload_received_bytes`, and `payload_tx_bytes`. Times use signed-int64
nonnegative ns, bytes uint64. Unique received bytes equal size_bytes;
payload_tx_bytes includes retransmitted payload but excludes headers, ACKs,
grants and other control packets. Completion logs may be in any record order.
Every input transaction has exactly one terminal record in a successful run;
failure/censoring is not a completed-run log. Different completion semantics need
an explicit profile/version change, not silent reinterpretation.

`configs/completions.v1.example.jsonl` is a hand-constructed normative outcome
example, not simulator output or performance evidence. It deliberately includes
a retransmission byte count. Validate it with:

```bash
python -m crossai_trafficgen validate-transactions \
  --transactions configs/transactions.v1.example.jsonl \
  --completions configs/completions.v1.example.jsonl
```

The validator checks eligibility, causality, byte counts, coverage and FIFO group
completion. It cannot prove same-time enqueue barriers, remaining counters,
priorities or grants from a terminal log alone. See the
[integration checklist](storm-integration-checklist.md) for runtime assertions.
Do not infer STORM correctness or performance from merely loading this fixture.

## Workload extensions

Inference adapters will derive KV payload from explicit model parameters and
preserve observed arrivals separately from modeled prefill delays. Training
adapters must expand collectives and retain computation/communication causality.
Cloud adapters may produce independent requests or dependent RPCs.

Version 1 supports fixed earliest times and communication dependencies. It does
not represent compute resource scheduling or delays measured relative to a
dependency completion. Consequently it is suitable for initial network/FCT
experiments, not a complete inference latency or training iteration simulator.
Add explicit compute tasks in a future version before making those claims.

Keep an experiment manifest alongside generated workloads with source/version,
model and dtype, placement/QP mapping, random seed, arrival scaling and modeled
assumptions. Never label modeled cross-domain traffic as observed network traces.

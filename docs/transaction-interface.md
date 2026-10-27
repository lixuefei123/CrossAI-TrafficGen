# Logical transaction interface v1

This JSONL contract separates workload modeling from a future STORM ns-3
implementation. It is not an existing ns-3 flow-file format. No simulator
adapter or Mooncake parser is implemented yet. TrafficEvent remains available
for simple normalized events; Transaction describes replayable logical work.

Each UTF-8 line is a JSON object. Integer times are nanoseconds; payload sizes
are bytes (exclude network headers, ACKs and retransmissions).

| Field | Contract |
| --- | --- |
| schema_version | Required integer, currently 1 |
| transaction_id | Required globally unique nonempty string |
| src, dst | Required distinct nonnegative integer node IDs; topology mapping is external |
| qp_id | Required nonempty string; globally identifies one directed endpoint pair |
| size_bytes | Required positive integer, total logical transaction payload |
| release_time_ns | Required nonnegative integer, earliest submission time |
| dependencies | Array of transaction IDs, default empty; all must complete before submission |
| request_id, job_id | Optional application correlation strings, default null |
| metadata | JSON object, default empty; provenance and assumptions, not scheduling instructions |

Unknown fields, unsupported versions, duplicate IDs, missing dependencies and
dependency cycles must be rejected before simulation. File order is stable and
breaks ties; it is not an implicit dependency. Forward dependency references are
allowed. Empty workloads are representable but are not readiness tests.

## Runtime semantics

Submit at max(release_time_ns, completion times of all dependencies). A later
record may submit before an earlier record if the earlier one is not ready.
Transactions submitted to the same QP are FIFO in submission order; break equal
submission timestamps by JSONL record order. An unready transaction must not
reserve the QP head or count towards backlog. Submission means enqueueing logical
work, not sending its first packet.

A transaction is one STORM logical group, even if split across WRs or packets.
The simulator tracks its HoL remaining payload, completed bytes and number of
submitted logical groups behind HoL. It must not count fragments as backlog.
Network completion means the receiver has the complete transaction payload and
the simulator's transport completion semantics have been satisfied. The adapter
must document the exact completion callback used to release dependencies.

QP transport reliability and ordering remain transport responsibilities.
Priority assignment, BDP, receiver slots, grants and packetization are simulator
configuration/runtime state; they are not supplied by this workload format.
Do not turn every transaction into a separate QP implicitly.

## Shared validation fixture

`configs/transactions.v1.example.jsonl` is synthetic, not Mooncake-derived.
At time zero, `small` and `large` submit to q0, in that order, while `incast`
submits from another sender to the same receiver. `large` is queued behind
`small` if both are enqueued before transmission arbitration. `dependent`
cannot submit until `large` completes and time 1000 ns has been reached.
Names small/large are illustrative; BDP classification depends on topology.

The future ns-3 loader should reject invalid inputs, preserve these transaction
boundaries, and emit completion records containing transaction_id,
submit_time_ns, first_payload_tx_time_ns and completion_time_ns. Byte accounting
must distinguish unique payload from headers and retransmissions. Check every
input transaction completes exactly once, after release and dependencies.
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

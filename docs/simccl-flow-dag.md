# SimCCL AllReduce Flow DAG

SimCCL Standalone generates the Ring or Tree FlowModel. CrossAI-TrafficGen
imports its directed flows as the existing v1 logical transactions, one group
per Flow. `dependencies` contains namespaced parent transaction IDs. The runtime
derives the child index from that graph, so there is one authoritative edge
representation. The importer retains `prev_flow_ids` separately as
`metadata.prev_ranks`, since the SimCCL column contains receive-side ranks.
On Ring output, the generator's channel-local `chunk_id` is also the round
ordinal. Tree imports preserve their chunk and edges without creating a round.

Pass a distinct `--collective-id` per invocation, including repeated instances
of the same cached model. Rank IDs are transport endpoint IDs by default. Use
`--rank-map` with a JSON object such as `{"0":128,"1":129}` for experiment
endpoints. The directed endpoint pair and channel form a persistent logical
QP key. These are adapter inputs. The simulator binds the keys to its own QPs.
Source and destination ranks are retained in transaction metadata.

Use the official C++ Standalone binary first, in a fresh output directory,
with detailed flow export enabled. Then run these commands from the
CrossAI-TrafficGen checkout.

```sh
python -m crossai_trafficgen simccl-allreduce \
  --flow-model /path/to/ncclFlowModel_detailed_flows.csv \
  --collective-id job0-iteration0-allreduce0 --output-dir /path/to/new-output
python -m crossai_trafficgen validate-transactions \
  --transactions /path/to/new-output/transactions.jsonl
```

## Adapter event contract

Load the transaction file with `read_transactions` and construct `FlowDAG`.
On the serialized simulation event loop, use `ready(now_ns)` to get candidates.
A transaction can be dependency-ready before its invocation release time;
`ready(now_ns)` and `submit` both enforce that time. Call
`submit(id, now_ns, enqueue)` for an eligible candidate. The callback receives
a `QPSubmission` with group ID, QP, endpoints and bytes. It must return true
once the logical group is admitted, or false on backpressure. The callback
must not reenter the DAG. An exception must mean no admission occurred.
Retry eligible submissions after a refusal or when the adapter has capacity.

A successfully enqueued transaction is `IN_FLIGHT` at the application
boundary, which includes time waiting in its QP. On actual terminal
**receiver payload** availability, call
`receiver_completed(id, unique_received_bytes=...)`. The transport must
deduplicate bytes and emit the event only once the full payload is
available to the collective. Sender CQE, partial receive and the time of
submission are separate events. Receiver completion releases the
application's children. QP retirement and the STORM transport's sender and
receiver byte counters remain the consumer's responsibility.

The adapter dispatches eligible transactions at the appropriate simulation
event. Its enqueue callback receives one group, regardless of Slice WR count.
All WRs of that group retain the same transaction ID. QP backlog counts
logical groups behind the head, and the transport computes its original
remaining-byte counters for that head. The submission contains no graph
edges, metadata, priority or active-set state.

This receiver-driven SimCCL runtime is separate from the frozen v1
`validate-transactions --completions` sender-terminal-log acceptance profile.
That profile remains useful for its original workloads. A backend that
records both receiver readiness and sender retirement needs to retain both
events to validate a SimCCL run.

## Verification

```sh
SIMCCL_STANDALONE=/absolute/path/to/simccl-standalone python -m pytest -q
```

The opt-in test launches the official binary and checks actual Ring edges
and gated submission. The local tests cover graph validation, event states,
WR grouping and dependency-free submission payloads. The checkout has no
original STORM implementation or ns-3 adapter. Its integration tests must
connect the callbacks above and verify actual per-QP backlog, remaining
bytes, sender arbitration and receiver active-set decisions.

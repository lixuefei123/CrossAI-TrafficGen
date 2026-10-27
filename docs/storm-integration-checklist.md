# STORM integration acceptance profile v1

Status: generator/interface contract frozen; ns-3 adapter and STORM are **not
implemented or validated**. This document is a test plan for that later work,
not a claim that terminal-log validation proves a scheduler correct.

## Input and transport mapping

- Load all records, validate graph/IDs, and check node IDs against the configured
  topology before running. Losslessly parse uint64 payload and int64-ns times.
  Reject overflow in time arithmetic or unsupported topology/protocol semantics.
- Map one `qp_id` to a persistent directed QP; several transaction IDs can share
  it. Do not make one QP per record or make src/dst alone the QP identity.
- One record is one logical RDMA WRITE-like payload group. READ request/response
  semantics are outside v1. Map transaction_id to a stable internal group/wr_id;
  WR splitting, MTU fragmentation and retransmission preserve that group ID.
- No flow row is a control packet. The transport generates ACKs/recovery and
  STORM generates grants/backlog updates; account those separately.
- The generator supplies payload, posting eligibility and dependencies, not
  priorities, remaining bytes, deadlines, receiver slots or grants.

## Event ordering and grouped backlog

Before arbitration at time t, process terminal completions and enqueue all
transactions whose release/dependencies permit posting at t; ties use JSONL
record order. Post exactly at eligibility in this profile, even if its QP is
busy. Eligibility and posting are distinct from first packet transmission.

After batching time-zero posts of the shared fixture:

| QP | HoL | Queued behind HoL | Backlog |
| --- | --- | --- | ---: |
| q0 | small | large | 1 |
| q1 | incast | none | 0 |
| q2 | none | none | 0 |

When small's group-tail completion occurs, q0 advances to large with backlog 0.
Sending small's last payload is not sufficient to retire it. Sender remaining
bytes can be zero while CQE is still pending. Track unique transmitted and
received byte ranges: retransmission must not make remaining negative or inflate
progress. Close the group only at its group-tail transport completion (STORM
paper §3.5/§4.2). This frozen profile does not permit cross-group pipelining.

`dependent` posts at max(1000 ns, large.completion_time_ns), not when large was
posted, not at large's last TX, and not merely when its receiver sees all bytes.
It does not contribute backlog before posting. An earlier file record blocked
on a later same-QP record must not reserve the QP or deadlock it; the later ready
record posts first. Forward references are therefore required.
Keep future releases and dependency-waiting records pending; an idle set of QPs
does not mean the workload has finished.

The concrete mapping to ns-3 sender group-tail completion and receiver unique
payload completion callbacks must be documented and tested in the adapter.
If the intended simulator models a different completion/pipelining profile,
change the contract explicitly before comparing results, not silently in a loader.

## Runtime cases to implement in ns-3

1. Shared four-record input fixture: preserve grouping, batch backlog and
   dependencies. The example completion file only illustrates valid semantics;
   actual times will differ with topology and algorithms.
2. Early file record blocked on a later record on the same QP: no artificial
   dependency on file order, no deadlock.
3. One transaction split into several WRs/packets and retransmitted: one backlog
   unit, unique receive bytes equal payload, no premature completion.
4. Payload over 4 GiB (e.g. 4,294,967,303 bytes): no uint32 truncation. Use small
   payloads for normal smoke tests and an instrumented counter test where
   transmitting billions of bytes is unnecessary.
5. Multiple QPs on the same pair and multiple senders to one receiver: no
   accidental merging of QP state.
6. Sizes BDP-1, BDP, BDP+1 under an explicitly stated BDP formula: <=BDP is
   sub-BDP, >BDP super-BDP. Demonstrate first-BDP behavior independently.
7. Positive-backlog and backlog-zero super-BDP groups: inspect P2/P3 assignment,
   receiver active-set limits, window advancement, drained-priority promotion
   guard and the bounded control-only backlog update exception.
8. Duplicate ACKs/data and reordered control events: no duplicate completion,
   grant-budget bypass or multiple decrements of remaining/group backlog.

Cases 6–8 exercise STORM itself and cannot be discharged by a workload schema.
Store runtime state/event assertions in addition to terminal outcomes.

## Successful-run output

Emit one v1 completion record per input transaction. The
`schemas/completion-v1.schema.json` schema defines record fields. Check it with:

```bash
python -m crossai_trafficgen validate-transactions \
  --transactions /path/to/transactions.jsonl \
  --completions /path/to/ns3-completions.jsonl
```

The validator checks exact coverage, eligibility, timestamp order, unique bytes,
retransmission payload lower bound and grouped FIFO completion. It cannot
reconstruct intermediate remaining/backlog/priority/active-set states. Logs
from failed, timed-out or censored runs must be labeled as such and cannot pass
as complete experiments.

For metrics distinguish FCT from submit to terminal completion, transfer delay
from first payload to terminal completion, and receiver-only completion. Keep
the same definition across schemes and report it. Transport and topology,
priority-queue/buffer budgets, PFC/CC parameters and seeds belong in the simulator
run manifest, not hidden generator metadata.

## Open-loop versus closed-loop use

The frozen full-KV trace is an open-loop network baseline. All schemes replay
the same exogenous transactions; it does not establish end-to-end TTFT or
training iteration behavior. The cache-reference trace has cache decisions
frozen from independent-transfer timing. Replaying it only compares schedulers
on that fixed workload, not their effects on subsequent cache hits.

For a future closed-loop adapter, perform lookups and generate missing-KV
transactions at runtime; admit target cache blocks at actual receiver-complete
events and retire transport groups at terminal completion. Request/cache pins
and compute tasks have their own lifecycle. `reference_*` metadata fields must
never drive actual completion, dependencies or STORM state. Zero-transfer
requests remain application events; no zero-byte network group is invented.

Compute-delay-after-dependency, GPU admission, output-KV growth and training
collectives are outside v1. Add versioned task/runtime interfaces when those
become required. The current fields meet the declared **open-loop grouped RDMA
transaction** requirements, not every future application model.

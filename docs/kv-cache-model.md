# KV statistics and cache reference model

This extension separates observed trace repetition from modeled cache hits and
network savings. It does not implement STORM or predict measured serving
performance. Existing `mooncake` full-KV generation remains unchanged.

## Ubuntu quick start

On your Ubuntu machine (the repository is under **~/workspace**, not /workspace):

```bash
cd ~/workspace/CrossAI-TrafficGen
git pull --ff-only origin main
source .venv/bin/activate
python -m pip install -e .
```

Use the already downloaded official trace to analyze repetition without any
deployment/cache assumption:

```bash
python -m crossai_trafficgen mooncake-stats \
  --trace data/conversation_trace.jsonl \
  --output-dir outputs/conversation-stats
```

Then run the offline reference cache model:

```bash
python -m crossai_trafficgen mooncake-cache \
  --trace data/conversation_trace.jsonl \
  --config configs/mooncake.llama31-8b.example.json \
  --cache-config configs/cache.reference.example.json \
  --output-dir outputs/conversation-cache
```

Use a new output directory each time. Both commands support `--limit N`. For a
small offline smoke test, replace the trace with
`tests/fixtures/mooncake.reuse.synthetic.jsonl` (handwritten, not public data).

`mooncake-stats` writes `trace_statistics.json`. `mooncake-cache` writes
`transactions.jsonl`, `requests.jsonl`, `manifest.json`, and `cache_report.json`.
Outputs stay on the machine where the command runs, not automatically on GitHub.

## Observations versus assumptions

The public Mooncake FAST'25 release describes hash IDs over 512-token prefix
blocks. It supplies request arrivals, token lengths and hashes, not cache
residency, GPUs, network timings or measured cross-domain transfers. The
implementation deliberately uses a conservative contextual identity: each block
key hashes the preceding key and the current hash ID. Thus identical later hash
IDs with different preceding hashes are not reused. Only complete input blocks
covered by hashes are eligible. Trailing partial blocks and unhashed tokens are
always recomputed/accounted as full transfer; extra hash IDs beyond complete
input blocks are ignored for reuse and remain in the source request record.

Pools are separate per node, role and run. One run uses one model, KV width and
unsharded layout from the inference config, so blocks cannot cross models or
formats. Any future multi-model implementation must namespace keys accordingly.

Trace statistics include length/interarrival distributions, contextual block
counts, previously observed continuous prefix lengths, and per-block reuse
intervals in milliseconds and request gaps. Quantiles use nearest rank. Request
gap is **not** unique-block stack distance. Unlimited historical presence is a
structural reference, not a prediction that a cache could have data ready.

## Capacities, lifecycle and timing

The cache config explicitly sets per-node reusable-prefix capacities and
reference transfer/decode timing. The example uses 8 GiB per prefill node and
8 GiB per decode node, 100 Gbit/s independent transfers plus 1 ms one-way delay,
and 1 ms/output-token decode lifetime. **These are illustrative experiment
parameters, not measured production values.** Existing prefill timing is also
illustrative. Change them and report sensitivity before drawing conclusions.

At prefill start the source cache acquires a continuous prefix of completed
blocks. Prefill still takes the full-input service time from the baseline model:
hits are counted, but no uncalibrated compute speedup is assumed. At completion,
full hashed blocks can enter the source reusable pool. A private input KV copy
exists until reference transfer completion, even if reusable admission fails.

At KV readiness the target cache is checked separately. Only its continuous
resident prefix saves transfer bytes:

```text
transfer_bytes = (input_tokens - target_prefix_hit_tokens) * kv_bytes_per_token
finish = kv_ready + latency_ns + ceil(transfer_bytes * 8 * 1e9 / bandwidth_bps)
```

Zero-byte transfers complete immediately with no latency and emit no network
transaction; their requests remain in `requests.jsonl`. Every other request
emits one missing-suffix transaction, not one transaction per block. Prefix
hits at the source do not imply target hits or network savings.

Target blocks become visible **only at reference transfer completion**. Inflight
misses are not reserved, counted as hits or coalesced. Duplicate inflight
full-block bytes are reported separately. The target holds a private input KV
copy for `decode_fixed_ns + output_length * decode_ns_per_output_token`.

Reusable entries acquired by a request are reference-count pinned until release;
LRU cannot evict pinned blocks. Newly admitted continuous-prefix entries are
also acquired for the remaining lifetime. Admission refuses blocks when no
unpinned victim exists or a block exceeds capacity. Private copies permit
progress regardless; this is a reusable-cache budget, **not total GPU memory
admission**. Occupancy and peak private input KV bytes are separate accounting
categories, may overlap/duplicate data, and are not a measured aggregate GPU
footprint. Output KV growth, GPU compute contention, TTL, compression and TP
sharding are not modeled. Retained entries persist until LRU eviction.

Equal-time reference events order decode completion, transfer completion,
prefill completion, prefill start, then source record index. Zero-duration causal
events may run at the same timestamp. After replay all request pins/private
buffers are released; reusable resident entries may remain.

## Outputs and invariants

`requests.jsonl` adds source/target prefix-hit tokens and bytes, full KV bytes,
actual modeled transfer bytes, reference transfer/decode completion timestamps.
The latter are reference-model outcomes, **not STORM completion predictions**.
The manifest captures both configs and the input SHA-256 for reproducibility.

`cache_report.json` reports observed statistics, token/byte/request hit rates,
miss/partial/full target hit counts, baseline/transferred/saved bytes, duplicate
inflight full-block bytes, per-node capacity/occupancy/evictions/admission failures,
and private-input peaks. Token and byte hit rates coincide for a uniform model
and KV width; request hit rate counts any nonzero prefix hit.

The implementation and tests check:

- baseline bytes = transfer bytes + target-hit bytes;
- cache resident bytes never exceed configured reusable capacity;
- incomplete target transfers cannot produce hits;
- active pins prevent eviction, and no pins remain after replay;
- same hash with different context does not yield a false prefix hit;
- partial/unhashed tokens are not silently omitted;
- zero-capacity pools recover full KV transfer sizes;
- repeated runs produce byte-identical results and do not overwrite outputs.

## Boundary with STORM

Reference transfers are independent: no bottleneck sharing, QP execution
serialization, receiver grants, priority arbitration, losses or retransmissions.
Different STORM decisions can change actual cache availability and eviction.
Do not reuse this precomputed cache-dependent trace to claim closed-loop STORM
benefits. It can serve as an explicitly frozen open-loop network workload.

For closed-loop work, the next integration step is an ns-3 adapter that calls
cache lookup at request/KV readiness and cache admission at actual transport
completion, releasing pins on actual request completion. Cache state and new
transactions must then be generated dynamically. The PrefixCache methods are
reusable building blocks; that runtime adapter is not implemented here.

For controlled experiments first compare zero capacity, finite capacity and
large-capacity reference cases using the same trace, placement and timings.
Only subsequently compare original RDMA scheduling and STORM under the same
cache policy. Public trace statistics validate repetition, not real deployment
cache hit rates or inferred end-to-end inference improvements.

The [sensitivity and calibration guide](sensitivity-calibration.md) provides
seeded placement policies, scenario sweeps, CPU logical-storage checks and
held-out external measurement evaluation. None requires STORM integration.

## Reference validation results

All three complete FAST'25 files at upstream revision
`ef54c9ad460ad9e1c111675a242322d7d2f8d1aa` were replayed with both example configs:

| Trace | Requests | Historical repeat-token fraction | Target token hit rate | Saved payload bytes |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 12,031 | 37.34% | 4.25% | 807,185,416,192 |
| Tool/Agent | 23,608 | 57.03% | 31.42% | 8,357,201,051,648 |
| Synthetic | 3,993 | 65.04% | 0.85% | 67,779,952,640 |

These are reproducibility examples under the reference assumptions, not real
Mooncake cache-hit measurements, STORM results or model calibration targets.
Historical repetition is global; target residency also depends on placement,
finite byte capacity and completion time. The CLI's complete conversation output
was read back to verify request count, payload sum and saved-byte conservation.

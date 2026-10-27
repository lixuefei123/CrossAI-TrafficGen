# Mooncake-driven cross-domain inference workloads

## Quick start (no external data required)

From the repository root, after `python -m pip install -e '.[dev]'`:

```bash
python -m crossai_trafficgen mooncake \
  --trace tests/fixtures/mooncake.synthetic.jsonl \
  --config configs/mooncake.llama31-8b.example.json \
  --output-dir /tmp/crossai-demo
```

`crossai-trafficgen mooncake` is equivalent after installation. Use a new output
directory each time; existing directories are refused. The four-record fixture
is hand-written synthetic test data, not redistributed Mooncake requests.

The output contains:

- `transactions.jsonl`: [v1 logical transactions](transaction-interface.md).
- `requests.jsonl`: original timestamp (decimal string, milliseconds), token
  lengths, prefix hash IDs, placement, arrival, prefill start and KV readiness.
- `manifest.json`: generator version, complete configuration, full source-file
  SHA-256, selected record count, timing/payload summaries and assumptions.

## Use the public FAST'25 release

The upstream [release documentation](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release)
defines timestamps in milliseconds and prefix hashes over 512-token blocks.
Use `conversation_trace.jsonl`, `toolagent_trace.jsonl` or
`synthetic_trace.jsonl` under `FAST25-release/traces/`, not the historical arXiv
file. Obtain data from the upstream project and respect its usage terms.
Trace downloads and generated output are not committed here.

Example pinned download, from the repository root:

```bash
curl --fail --location --show-error \
  https://raw.githubusercontent.com/kvcache-ai/Mooncake/ef54c9ad460ad9e1c111675a242322d7d2f8d1aa/FAST25-release/traces/conversation_trace.jsonl \
  --output /tmp/mooncake-conversation.jsonl
python -m crossai_trafficgen mooncake \
  --trace /tmp/mooncake-conversation.jsonl \
  --config configs/mooncake.llama31-8b.example.json \
  --output-dir /tmp/crossai-conversation --limit 100
```

Remove `--limit` to process the complete file. Limit means first N source
records; only those records are parsed/validated, but the checksum covers the
entire source file. Keep the upstream revision/URL in your experiment notes.
Timestamps must be nondecreasing. Invalid inputs fail with source line numbers;
zero-input requests are rejected, not silently dropped. Additional source
fields are rejected so format changes do not silently discard information.

## Physical and timing model

Full KV bytes = input tokens × layers × 2 (K,V) × KV heads × head dimension
× bytes per element. The example uses Llama 3.1 8B dimensions (32 layers,
8 KV heads, head dimension 128) and 2-byte BF16 KV, giving 131,072 bytes/token.
Thus 8,192 input tokens produce a 1 GiB logical payload. No model weights or
GPU are needed. Model selection is a modeling choice, not a claim to reproduce
Mooncake's deployed model. All dimensions are editable in JSON.

**The example's 10,000 ns/input-token prefill service time is an illustrative
placeholder, not a measured Llama/GPU performance result.** Replace both timing
parameters with calibrated measurements before claiming realistic compute or
end-to-end performance. Set both to zero for an explicitly arrival-only network
baseline. One serial FIFO server per prefill node models service as:

```text
arrival = floor((source_timestamp_ms - origin_ms) × 1,000,000 × time_scale)
prefill_start = max(arrival, previous_prefill_finish_on_this_node)
kv_ready = prefill_start + fixed_ns + input_tokens × ns_per_token
```

By default origin is the first selected timestamp; disable normalization to
use zero origin. A smaller positive time scale compresses arrival gaps; it does
not scale compute time. Decimal arithmetic avoids binary-float conversion error.

By default prefill and decode nodes are independently round-robin by source
record order. For equal-sized lists this pairs corresponding nodes; it does not
produce all possible endpoint pairs. Other causal placement policies and
parameter sweeps are described in the [experiment guide](sensitivity-calibration.md).
These disjoint node sets represent two logical domains;
link topology, RTT and bottlenecks must be configured separately in ns-3.
Within each directed pair, requests rotate through `qps_per_pair` persistent QPs.
File order preserves source order; the simulator must schedule submission by
readiness and use record order only for ties, as specified by the v1 interface.

One request yields one full-KV logical transaction. Hash IDs are preserved but
do not reduce size: no target cache residency/eviction model exists yet.
Output lengths are retained but do not create a per-token cross-domain flow.
No TP sharding, compression, chunked prefill, decode resource contention or
network feedback into compute scheduling is modeled. The output therefore
supports open-loop network/FCT studies, not validated TTFT, inference throughput
or training iteration predictions.

## STORM integration boundary

The output is a common transaction format, **not yet a native ns-3 flow file**.
The future loader must enqueue multiple transactions on a persistent QP,
preserve logical groups across WR/packet fragmentation, and implement the
v1 dependency/completion semantics. STORM itself computes remaining bytes,
backlog, BDP classes, priorities and grants. The generator never invents these
runtime states. No communication dependencies are emitted for this first
single-transfer inference model; the common interface supports them for future
training and RPC adapters.

## Validation

Run `python -m pytest -q`. Tests cover KV byte accounting, serial worker queueing,
millisecond conversion, time scaling, QP reuse, prefix preservation, invalid
traces/configuration, deterministic CLI output, and overwrite refusal. The
complete public conversation trace at the pinned revision was also converted:
12,031 requests → 12,031 transactions, 18,978,415,968,256 payload bytes under the
example model. These are modeled bytes, not observed network traffic.
The tool/agent and synthetic files at the same revision were also converted
successfully (23,608 and 3,993 requests respectively).

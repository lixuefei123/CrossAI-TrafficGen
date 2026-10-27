# Placement, sensitivity and calibration without STORM

These tools work before STORM is integrated. They do not turn modeled cache
hits into observed production events. Distinguish four evidence levels:

| Evidence | What it establishes |
| --- | --- |
| Public request trace | Arrivals, lengths and reported prefix identities |
| CPU storage probe | Logical K/V element-byte arithmetic |
| Offline parameter sweep | Sensitivity under stated placement/cache/timing assumptions |
| Held-out external measurements | Fit error conditional on the measurement setup; simulation stays simulation |

No GPU or model weights are needed for the first three. Actual inference timing
calibration still needs compatible GPU benchmark data or a published measured
source. The repository supplies no such evidence and does not invent it.

## Placement policies

Add these optional fields to the inference JSON config (old configs still work):

```json
{
  "placement_policy": "round_robin",
  "placement_seed": 0,
  "affinity_blocks": 1
}
```

These are additional fields, not a complete config. Supported policies are:

| Policy | Exact decision rule |
| --- | --- |
| round_robin | Source and target independently cycle by source-record index; default unchanged |
| uniform_random | Local seeded PRNG independently chooses a prefill and decode node per request |
| prefix_affinity | Stable SHA-256 routing using seed, role and first N complete prefix hashes |
| least_prefill_finish | Choose earliest estimated prefill finish from already assigned work; decode stays round-robin |

Affinity requires N full hashed blocks (`affinity_blocks`); shorter/unhashed
requests fall back to stable request-line identity. It does not inspect caches
or use future requests. Model-specific pools remain separate per run. A shared
first block can concentrate load; this is a feature to measure, not a production
policy claim. Seed changes salt affinity placement as well as random placement.

Least-prefill-finish knows only prior assignments, request arrival and its
declared full-input service model. Candidates are homogeneous; ties follow
configured node order. It is not decode-load-aware or a GPU scheduler. The
existing cache reference replay does not model contention feedback into this
placement decision. All policies preserve source request order and QP mapping.

## Run an explicit sensitivity suite on Ubuntu

```bash
cd ~/workspace/CrossAI-TrafficGen
git pull --ff-only origin main
source .venv/bin/activate
python -m pip install -e .

python -m crossai_trafficgen mooncake-sweep \
  --trace data/conversation_trace.jsonl \
  --config configs/mooncake.llama31-8b.example.json \
  --cache-config configs/cache.reference.example.json \
  --spec configs/sensitivity.example.json \
  --output-dir outputs/conversation-sensitivity
```

The default specification has 13 named cases × 3 seeds = **39 runs**:
baseline and all four policies; zero/8-GiB/64-GiB reusable cache budgets per
node; arrival scaling; transmission delay/bandwidth; prefill/decode service
parameters; and a one-pair case keeping aggregate cache capacity fixed.
Most cases vary one factor around the baseline. This is a sensitivity design,
not an exhaustive search or an optimal parameter configuration.

For interactions, `configs/sensitivity.interactions.example.json` crosses four
policies × three capacities × two delays × three seeds = **72 runs**. Use it in
place of `--spec`; start with `--limit 100` to estimate cost. Repeat suites on
tool/agent and synthetic traces separately. Report any window/limit; first-N
selection is not an unbiased trace sample. Preserve the upstream trace revision
alongside the recorded source SHA-256. Increase seeds for a final study.

Every case explicitly contains `name`, `inference` overrides and `cache`
overrides. Top level contains `cases` and `seeds`; at most 512 runs per suite.
Duplicate names/seeds and unsupported overrides fail before running. Changing
node count normally changes total cache capacity; override per-node capacity
when comparing fixed aggregate budgets. Configure larger "large" capacities
explicitly rather than calling them infinite. Only full blocks consume these
reusable-cache pools, not all GPU memory.

Outputs:

```text
summary.csv / summary.json     # per-run outcomes and aggregate mean/stddev/range
suite.json                    # spec, base configs, source checksum and status
<case>-seed-<seed>/
  manifest.json               # exact resolved config and reference assumptions
  cache_report.json           # hits, bytes, residency, evictions, inflight duplication
  placement.json              # per-node requests/bytes and endpoint-pair counts
```

Suite status is `complete` only after all runs succeed. Partial output with
`running` is not a finished result. Sweeps store reports, not large transaction
files; use each run's manifest config with `mooncake-cache` to regenerate those.

Compare transfer/saved bytes, prefill/target hit rates, inflight duplication,
prefill queue p95, reference transfer p95, and target request concentration.
Request zero-transfer cases count in transfer percentiles as zero. Timing
values are **reference outcomes**, not STORM FCT/TTFT. QP count does not affect
the independent reference transfer model; it should not be interpreted as a
tested scheduling effect.

Seed repetitions explore placement realizations of the same trace, not
independent production samples. Round-robin and least-prefill-finish do not use
the seed, so their repeated results should be identical. Aggregates report
sample standard deviation and range, not unsupported confidence intervals.
Do not choose the best seed or treat deterministic repeats as extra evidence.

## CPU logical-storage verification

```bash
python -m crossai_trafficgen kv-verify \
  --config configs/mooncake.llama31-8b.example.json \
  --output-dir outputs/kv-storage-check
```

This allocates separate typed CPU K and V buffers at 1, 2, 4 and 8 input tokens
and compares actual buffer byte counts against the formula. BF16 uses two-byte
storage slots, without numerical BF16 computation. A 16-MiB per-probe bound
prevents unexpectedly large allocations. `report.json` labels this mechanical
verification. It does not validate an inference engine's physical allocation,
block padding, output KV growth, replication or GPU execution time.

## Controlled ns-3 experiment plan (no GPU required)

Your ns-3 checkout is not part of this repository, so its benchmark runner is
not invoked by these commands. Existing RDMA support is sufficient to collect
an isolated-transfer baseline before STORM exists:

1. Use one source, one receiver, one path/QP, no competing flows; record topology,
   transport/congestion-control settings, MTU, bandwidth, propagation and Git SHA.
2. Sweep several payload sizes across relevant ranges, e.g. 64 KiB to 64 MiB.
   Record eligible/submission and transport completion times plus unique received
   payload bytes. Specify whether completion includes ACK/CQE propagation.
3. Vary bandwidth and path delay in separate experiment groups. Do not fit
   different paths or transport settings into one latency/bandwidth curve.
4. Use at least two distinct sizes for fit and separate sizes/runs for validation;
   preserve repeated measurements and original logs. Zero variability in a
   deterministic simulator is expected, not evidence of real-world variance.
5. Import durations as `transfer_ns` samples. The tool fits nonnegative
   `fixed_ns + payload_bytes * ns_per_byte` and reports held-out error and
   effective bandwidth. Fixed overhead is not automatically raw propagation;
   fitted bandwidth is not automatically the configured link line rate.

Good fit validates only the isolated completion approximation for that setup.
Under incast or shared bottlenecks, the reference model is intentionally
incomplete. Validate ns-3 byte counts and completion semantics independently;
do not change expected values merely to make fit errors small.

## External measurement format and evaluation

Copy `configs/measurements.template.json` outside tracked configs and populate
it from original logs or a compatible published source. Its empty `samples`
array intentionally fails validation; it is not evidence.

Provenance requires source type (`measured`, `simulated`, or `synthetic`), source
reference, hardware, engine/version/settings, model, KV dtype, and layout
`logical_full_unsharded_unpadded`. Keep original evidence. The tool verifies
schema/config compatibility, not authenticity of declared provenance.

Each inference sample contains:

```json
{
  "id": "unique-benchmark-run-id",
  "split": "fit",
  "kind": "prefill_ns",
  "input_tokens": 1024,
  "output_tokens": 0,
  "prefix_hit_tokens": 0,
  "concurrency": 1,
  "value": 123456
}
```

The numeric value above only illustrates syntax. `kind` can be `prefill_ns`,
`decode_ns`, or `kv_bytes`; values are integer ns or unpadded input-KV bytes.
The current model accepts only uncached, concurrency-one measurements. Decode
fits require the same input context across all samples and vary output count.
KV samples must be pre-decode (`output_tokens=0`). Do not compare total reserved
GPU allocator memory with logical KV payload.

Network samples instead have exactly `id`, `split`, `kind: "transfer_ns"`,
`payload_bytes`, `concurrency: 1`, and `value` (duration ns). Mark ns-3 data
`source_type: "simulated"`, name the simulator in hardware/engine metadata, and
keep model/dtype metadata consistent with the workload configuration.

For timing kinds, supply at least two distinct fit sizes and one held-out
validation sample. KV arithmetic checks need validation samples, no fitted
coefficient. Fit nonnegative intercept/slope on **fit samples only**; evaluate
MAE, MAPE, maximum relative error, and flag validation points outside the fit
range. Units and sample IDs are checked; no test/validation point alters fit.

```bash
python -m crossai_trafficgen calibrate \
  --config configs/mooncake.llama31-8b.example.json \
  --measurements /path/to/actual-measurements.json \
  --output-dir outputs/calibration-evaluation
```

The report does not automatically modify config or declare a universal pass.
Inspect residuals, ranges, context and setup; then review any parameter changes.
The linear prefill model may have substantial error over wide context ranges.
Do not generalize fixed-context decode fits to every trace prompt length.
With no GPU evidence, prefill/decode durations remain assumptions to sweep.

`tests/fixtures/measurements.synthetic.json` exercises known coefficients only.
Evaluating it produces `synthetic_test_not_calibrated`, never a real calibration
claim. Simulation measurements are separately labeled
`simulation_measurements_evaluated`; they do not establish real WAN/GPU timings.

## Validation performed in this repository

The complete 12,031-request Conversation trace from Mooncake revision
`ef54c9ad460ad9e1c111675a242322d7d2f8d1aa` was run through the default **39-run**
suite. Source SHA-256, resolved base configs and scenario definitions are saved
in [the suite record](results/conversation-sensitivity-suite.json); all per-run
metrics are in [the CSV](results/conversation-sensitivity-summary.csv).
Every run completed and its request count was checked. Under these assumptions:

| Scenario | Mean target token hit rate across declared seeds |
| --- | ---: |
| Round-robin baseline | 4.2532% |
| Uniform random | 4.2624% |
| Prefix affinity | 4.2709% |
| Least-prefill-finish | 4.2532% |
| Zero reusable cache | 0% |
| 64-GiB reusable cache per node | 4.8462% |

These small differences do not establish a best placement policy or STORM
benefit. Some parameter changes have negligible effect in this reference model;
report that rather than searching only for favorable outcomes. The 72-run
interaction specification was also exercised on the four-request synthetic
fixture; that checks execution, not representative performance.

The CPU storage probe was executed. Measurement fitting was tested against
explicitly synthetic algebra fixtures with held-out samples; no GPU benchmarks
or real ns-3 transfer measurements were executed in this cloud workspace.

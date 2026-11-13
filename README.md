# CrossAI-TrafficGen

Trace-driven workload generation for cross-datacenter AI inference, distributed training, and cloud traffic.

CrossAI-TrafficGen is a research-oriented toolkit for converting workload traces into reproducible traffic events and, eventually, simulator-ready workloads.

## Goals

- Normalize trace records into a common event representation.
- Keep workload parsing, traffic modeling, and simulator export decoupled.
- Start with AI inference traces, then extend to distributed training and cloud traffic.
- Support reproducible experiments through explicit configuration and tests.

## Planned workload families

- **Inference:** request timing, prompt/output lengths, prefill/decode behavior, and KV-cache transfer estimates.
- **Distributed training:** collective communication and parameter/gradient traffic patterns.
- **Cloud:** configurable service-to-service flow workloads.

## Repository layout

```text
src/crossai_trafficgen/   # Python package
configs/                  # Example experiment configurations
docs/                     # Design notes and data formats
tests/                    # Unit tests
```

## Development setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e ".[dev]"
pytest
```

## Status

The optional [dual-DC 128-host spine-leaf profile](docs/dual-dc-topology.md)
maps DC1 Hosts 0–127 to Prefill and DC2 Hosts 128–255 to Decode. It supports
configurable enabled pools, complete Host/ToR/Spine metadata and eight persistent
QPs registered lazily per actual directed pair. Transaction v2 records and the
existing adapter/RDMA core are unchanged. Use `--topology-config` with the
dedicated topology/migration configs; `validate-topology` checks the result.

**For KV migration/STORM integration use `mooncake-migrate` (v2).** It implements
destination-domain lookup → exact miss blocks → one migration task → one logical
transaction → WR/SGE slicing → validated lossless export. See the
[migration v2 guide](docs/kv-migration-v2.md) and checked-in
[generated example](examples/migration-v2). Task boundaries never depend on WR
size. Legacy v1 commands remain only for baseline reproduction.

The reproducible **baseline-v0.2.0** freezes transaction profile v1 and includes
checked-in generated outputs. See the [baseline reproduction guide](docs/baseline-v0.2.0.md)
and [future STORM integration checklist](docs/storm-integration-checklist.md).
Run `python scripts/verify_baseline.py` to regenerate and compare the golden files.
This verifies the generator/contract, not an existing ns-3/STORM integration.

The [logical transaction interface v1](docs/transaction-interface.md) defines
the shared boundary for inference, training and cloud workload generators and
a future STORM ns-3 loader. A synthetic integration fixture is available at
`configs/transactions.v1.example.jsonl`; it is not an executable ns-3 workload
until the corresponding simulator adapter is implemented.

Mooncake FAST'25 JSONL requests can now be converted to modeled full-KV
transactions using `python -m crossai_trafficgen mooncake`. See the
[generation guide](docs/mooncake-generation.md) for a runnable example, public
trace download instructions, model parameters and limitations. Outputs include
transactions, request provenance and a reproducibility manifest. The example
prefill timing is illustrative and must be calibrated for performance studies.

`mooncake-stats` analyzes observed prefix repetition. `mooncake-cache` adds
finite per-node LRU prefix caches and an event-driven offline reference replay,
with separate prefill/decode hits, byte accounting and completion-aware target
admission. See the [KV cache model guide](docs/kv-cache-model.md) for usage,
capacity semantics and timing assumptions. This is not a closed-loop STORM model.

Four causal placement policies, reproducible scenario/seed sweeps, a CPU KV
storage probe and held-out measurement evaluation are available. See
[sensitivity and calibration](docs/sensitivity-calibration.md). GPU inference
timings are not calibrated by this repository; templates and synthetic test
measurements are explicitly distinguished from real or ns-3 evidence.

STORM/ns-3 integration, training/cloud adapters and closed-loop compute
scheduling are not implemented yet.

## Design principles

1. Preserve source-trace fields when practical.
2. Record units explicitly; timestamps use nanoseconds and sizes use bytes in normalized events.
3. Make assumptions and derived values visible in metadata.
4. Keep tests independent of private or licensed trace datasets.

## License

No license has been selected yet. Until one is added, reuse and redistribution are not explicitly granted.

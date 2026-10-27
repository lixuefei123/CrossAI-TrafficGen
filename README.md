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

Early scaffold. The common event schema and trace adapters are being developed; simulator-specific export and validated trace integrations are not yet implemented.

## Design principles

1. Preserve source-trace fields when practical.
2. Record units explicitly; timestamps use nanoseconds and sizes use bytes in normalized events.
3. Make assumptions and derived values visible in metadata.
4. Keep tests independent of private or licensed trace datasets.

## License

No license has been selected yet. Until one is added, reuse and redistribution are not explicitly granted.

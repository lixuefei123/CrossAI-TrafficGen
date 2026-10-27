# Normalized traffic event schema

The initial schema represents a directed transfer or traffic action as one event.

| Field | Type | Unit / meaning |
|---|---|---|
| timestamp_ns | integer | Non-negative event time in nanoseconds |
| src | string | Source endpoint or logical node |
| dst | string | Destination endpoint or logical node |
| size_bytes | integer | Non-negative payload size in bytes |
| event_type | string | Workload-specific event category |
| metadata | object | Source fields, identifiers, and derivation assumptions |

Example JSON record:

    {
      "timestamp_ns": 125000,
      "src": "worker-a",
      "dst": "worker-b",
      "size_bytes": 4096,
      "event_type": "kv_transfer",
      "metadata": {
        "request_id": "req-1",
        "size_basis": "estimated"
      }
    }

## Conventions

- Store timestamps in nanoseconds and sizes in bytes.
- Do not silently discard source trace fields; preserve useful fields in metadata.
- Mark estimated quantities and the assumptions used to derive them.
- This schema describes normalized events, not a claim that any specific trace adapter or simulator exporter already exists.

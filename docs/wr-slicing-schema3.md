# Generic WR Slicing Layer (Schema-3)

## Scope

`src/crossai_trafficgen/wr_slicing.py` is an independent producer-side layer
for converting one existing logical transaction into an ordered `wr_list`.
It does not change the transaction DAG, QP binding, endpoint mapping, release
time, payload size, or any ns-3/STORM code.

The existing KV migration slicer in `wr_slicer.py` remains unchanged. Schema-1
and Schema-2 generation and validation paths remain unchanged.

## Schema-3 record

Schema-3 keeps the Schema-1 transaction fields and adds:

```json
{
  "schema_version": 3,
  "transaction_id": "flow-0001",
  "src": 0,
  "dst": 1,
  "qp_id": "qp-0-1",
  "size_bytes": 131073,
  "release_time_ns": 1000,
  "dependencies": [],
  "request_id": null,
  "job_id": null,
  "metadata": {},
  "wr_list": [
    {
      "wr_id": "flow-0001:wr:0",
      "transaction_id": "flow-0001",
      "transaction_byte_offset": 0,
      "unique_payload_bytes": 131072
    },
    {
      "wr_id": "flow-0001:wr:1",
      "transaction_id": "flow-0001",
      "transaction_byte_offset": 131072,
      "unique_payload_bytes": 1
    }
  ]
}
```

`slice_logical_transaction()` is read-only with respect to its input. With
`slicing_enabled=False`, it emits exactly one WR covering the full logical
transaction. When enabled, `max_wr_bytes` is required and positive. Every
offset/length is checked as an unsigned 64-bit value and every interval ends
at or before `2^64-1`.

`slice_logical_transactions()` additionally checks global transaction IDs,
global WR IDs, one directed endpoint pair per QP, dependency existence/cycles,
and exact byte coverage. Known collective provenance fields such as channel,
chunk, ring round, and `parent_flow_ids` are retained under `metadata`; they
are not converted into extra DAG edges.

## CLI

The new generic command does not alter existing commands:

```text
python -m crossai_trafficgen slice-transactions \
  --transactions input-schema1.jsonl \
  --output output-schema3.jsonl \
  --manifest output-manifest.json \
  --max-wr-bytes 131072
```

Use `--disable-wr-slicing` to emit one WR per logical transaction. The
manifest records `max_wr_bytes`, transaction/WR/payload totals, per-transaction
WR counts, slicing state, and input/output SHA-256 values.

## SimCCL integration boundary

The accessible checkout at the time of this change contains no
`feature/simccl-transaction-generator` branch, SimCCL generator, FlowDAG
converter, `parent_flow_ids` implementation, or the four real SimCCL
calibration CSVs. Therefore this commit provides the generic layer and CLI,
but does not claim SimCCL generation or four-dataset integration. A real
SimCCL source/sample must be supplied before adding the generator-specific
option and before reporting calibration results.

## Validation evidence

- `tests/test_wr_slicing.py` plus `tests/test_transactions.py`: 35 passed.
- Existing full suite: 175 passed, 2 pre-existing frozen-output/fixture
  failures; neither failure is in the new module.
- The existing `configs/transactions.v1.example.jsonl` was converted and
  round-tripped through Schema-3 in the test suite. It is a Schema-1 fixture,
  not a SimCCL trace.
- SimCCL four-CSV integration: **BLOCKED / NOT AVAILABLE**.

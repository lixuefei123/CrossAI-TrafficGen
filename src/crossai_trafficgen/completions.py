"""Validate an adapter's completed-run log against frozen transaction v1.

This checks observable interface invariants, not STORM's internal algorithm.
"""

import json
from pathlib import Path

from .transactions import MAX_PAYLOAD_BYTES, MAX_TIME_NS, _reject_constant, _unique_object, validate_workload

FIELDS = {"schema_version", "transaction_id", "submit_time_ns", "first_payload_tx_time_ns",
          "receiver_complete_time_ns", "completion_time_ns", "unique_payload_received_bytes", "payload_tx_bytes"}


def validate_completions(transactions, records):
    items = validate_workload(transactions)
    records = list(records)
    by_id = {}
    expected = {item.transaction_id: item for item in items}
    for record in records:
        if not isinstance(record, dict) or set(record) != FIELDS:
            raise ValueError("missing required or unknown completion fields")
        identity = record["transaction_id"]
        if not isinstance(identity, str) or identity not in expected or identity in by_id:
            raise ValueError("unknown or duplicate completion transaction_id")
        for name in FIELDS - {"transaction_id"}:
            value = record[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
            if name.endswith("_ns") and value > MAX_TIME_NS:
                raise ValueError("completion timestamp exceeds v1 range")
            if name.endswith("_bytes") and value > MAX_PAYLOAD_BYTES:
                raise ValueError("completion byte count exceeds v1 range")
        if record["schema_version"] != 1:
            raise ValueError("unsupported completion schema_version")
        times = [record[name] for name in ("submit_time_ns", "first_payload_tx_time_ns", "receiver_complete_time_ns", "completion_time_ns")]
        if times != sorted(times):
            raise ValueError("completion timestamps violate causal order")
        if record["unique_payload_received_bytes"] != expected[identity].size_bytes:
            raise ValueError("unique received payload differs from transaction size")
        if record["payload_tx_bytes"] < expected[identity].size_bytes:
            raise ValueError("transmitted payload cannot be smaller than unique payload")
        by_id[identity] = record
    if set(by_id) != set(expected):
        raise ValueError("completed-run log is missing transactions")
    queues = {}
    for index, item in enumerate(items):
        record = by_id[item.transaction_id]
        eligible = max([item.release_time_ns] + [by_id[dep]["completion_time_ns"] for dep in item.dependencies])
        if record["submit_time_ns"] != eligible:
            raise ValueError("submission must equal release/dependency eligibility time")
        queues.setdefault(item.qp_id, []).append((record["submit_time_ns"], index, record))
    for queue in queues.values():
        queue.sort(key=lambda entry: entry[:2])
        for previous, following in zip(queue, queue[1:]):
            if following[2]["first_payload_tx_time_ns"] < previous[2]["completion_time_ns"]:
                raise ValueError("QP group advanced before predecessor group-tail completion")
    return records


def read_completions(path: str | Path):
    records = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            records.append(json.loads(line, parse_constant=_reject_constant, object_pairs_hook=_unique_object))
        except ValueError as error:
            raise ValueError(f"completion line {number}: {error}") from error
    return records

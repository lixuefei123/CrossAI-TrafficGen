from dataclasses import replace
from pathlib import Path

import pytest

from crossai_trafficgen import Transaction, read_transactions, validate_workload, write_transactions


def tx(name="a", **kwargs):
    return Transaction(name, 0, 1, "q0", 4096, 0, **kwargs)


def test_fixture_round_trip(tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "configs/transactions.v1.example.jsonl"
    items = read_transactions(fixture)
    assert len(items) == 4
    assert items[0].qp_id == items[1].qp_id
    assert items[3].dependencies == ("large",)
    output = tmp_path / "transactions.jsonl"
    write_transactions(output, items)
    assert read_transactions(output) == items


@pytest.mark.parametrize("items,match", [
    ([tx(), tx()], "duplicate transaction_id"),
    ([tx(dependencies=("missing",))], "unknown dependency"),
    ([tx(dependencies=("b",)), tx("b", dependencies=("a",))], "cycle"),
    ([tx(), replace(tx("b"), dst=2)], "endpoint pair"),
])
def test_invalid_graph(items, match):
    with pytest.raises(ValueError, match=match):
        validate_workload(items)


def test_forward_reference_is_valid():
    assert len(validate_workload([tx(dependencies=("b",)), tx("b")])) == 2


@pytest.mark.parametrize("changes,error", [
    ({"size_bytes": 0}, ValueError),
    ({"release_time_ns": -1}, ValueError),
    ({"src": True}, TypeError),
    ({"schema_version": 2}, ValueError),
    ({"dependencies": ("a",)}, ValueError),
    ({"dependencies": ("b", "b")}, ValueError),
])
def test_invalid_fields(changes, error):
    with pytest.raises(error):
        replace(tx(), **changes)


@pytest.mark.parametrize("line", [
    '[]',
    '{"schema_version":1}',
    '{"schema_version":1,"transaction_id":"a","src":0,"dst":1,"qp_id":"q","size_bytes":1,"release_time_ns":0,"dependencies":"b"}',
])
def test_bad_records_include_line_number(tmp_path, line):
    path = tmp_path / "bad.jsonl"
    path.write_text(line + "\n")
    with pytest.raises(ValueError, match="line 1"):
        read_transactions(path)

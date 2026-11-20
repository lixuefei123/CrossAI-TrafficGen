from dataclasses import replace
import json

import pytest

from crossai_trafficgen import (
    Schema3Transaction,
    Transaction,
    read_schema3_jsonl,
    slice_logical_transaction,
    slice_logical_transactions,
    write_schema3_jsonl,
)


def tx(name="tx-0", size=1024, **changes):
    return Transaction(name, 0, 1, "qp-0", size, 123, **changes)


@pytest.mark.parametrize("max_wr_bytes", [64 * 1024, 128 * 1024, 256 * 1024, 512 * 1024])
def test_requested_wr_sizes_are_supported(max_wr_bytes):
    item = slice_logical_transaction(tx(size=max_wr_bytes + 7), max_wr_bytes=max_wr_bytes)
    assert [wr.unique_payload_bytes for wr in item.wr_list] == [max_wr_bytes, 7]


@pytest.mark.parametrize("size,max_wr_bytes,expected", [
    (1, 64, [1]),
    (128, 64, [64, 64]),
    (130, 64, [64, 64, 2]),
    (1024, 256, [256, 256, 256, 256]),
])
def test_exact_and_remainder_slicing(size, max_wr_bytes, expected):
    item = slice_logical_transaction(tx(size=size), max_wr_bytes=max_wr_bytes)
    assert [wr.unique_payload_bytes for wr in item.wr_list] == expected
    assert [wr.transaction_byte_offset for wr in item.wr_list] == [0, *[sum(expected[:i]) for i in range(1, len(expected))]]
    assert sum(wr.unique_payload_bytes for wr in item.wr_list) == size
    assert all(wr.transaction_id == item.transaction_id for wr in item.wr_list)


def test_disabled_slicing_emits_one_wr_and_preserves_transaction_fields():
    source = tx(size=130, dependencies=("parent",), metadata={"channel_id": 3, "custom": "keep"})
    item = slice_logical_transaction(source, max_wr_bytes=None, slicing_enabled=False)
    assert len(item.wr_list) == 1
    assert item.wr_list[0].unique_payload_bytes == 130
    assert item.dependencies == ("parent",)
    assert item.metadata == {"channel_id": 3, "custom": "keep"}
    assert source.size_bytes == 130 and not hasattr(source, "wr_list")


def test_provenance_fields_are_retained_as_metadata():
    source = {
        "transaction_id": "tx-0", "src": 0, "dst": 1, "qp_id": "qp-0",
        "size_bytes": 10, "release_time_ns": 9, "dependencies": [],
        "channel_id": 2, "chunk_id": 7, "ring_round": 4,
    }
    item = slice_logical_transaction(source, max_wr_bytes=4)
    assert item.metadata["channel_id"] == 2
    assert item.metadata["chunk_id"] == 7
    assert item.metadata["ring_round"] == 4


@pytest.mark.parametrize("kwargs,error", [
    ({"max_wr_bytes": 0}, ValueError),
    ({"max_wr_bytes": -1}, ValueError),
    ({"max_wr_bytes": True}, TypeError),
    ({"max_wr_bytes": None}, ValueError),
])
def test_invalid_slicing_parameters_are_rejected(kwargs, error):
    with pytest.raises(error):
        slice_logical_transaction(tx(), **kwargs)


def test_uint64_interval_overflow_is_rejected():
    source = {"transaction_id": "tx-0", "src": 0, "dst": 1, "qp_id": "qp-0",
              "size_bytes": (1 << 64) + 1, "release_time_ns": 0}
    with pytest.raises(ValueError, match="uint64"):
        slice_logical_transaction(source, max_wr_bytes=64)


def test_existing_wr_list_is_not_sliced_again():
    source = dict(transaction_id="tx-0", src=0, dst=1, qp_id="qp-0", size_bytes=8,
                  release_time_ns=0, wr_list=[{"wr_id": "old"}])
    with pytest.raises(ValueError, match="already has WRs"):
        slice_logical_transaction(source, max_wr_bytes=4)


def test_dependencies_qp_binding_and_global_wr_ids_are_validated():
    items = slice_logical_transactions([
        tx("child", size=8, dependencies=("parent",)),
        tx("parent", size=8),
    ], max_wr_bytes=4)
    assert [item.transaction_id for item in items] == ["child", "parent"]
    assert [len(item.wr_list) for item in items] == [2, 2]
    with pytest.raises(ValueError, match="WR IDs must be globally unique"):
        slice_logical_transactions([tx("a"), tx("b")], max_wr_bytes=512,
                                    wr_id_factory=lambda _tx, index: f"wr-{index}")


def test_dependency_cycle_and_unknown_dependency_are_rejected():
    with pytest.raises(ValueError, match="dependency cycle"):
        slice_logical_transactions([tx("a", dependencies=("b",)), tx("b", dependencies=("a",))],
                                   max_wr_bytes=4)
    with pytest.raises(ValueError, match="unknown dependency"):
        slice_logical_transactions([tx("a", dependencies=("missing",))], max_wr_bytes=4)


def test_schema3_jsonl_round_trip_and_manifest(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({
        "schema_version": 1, "transaction_id": "tx-0", "src": 0, "dst": 1,
        "qp_id": "qp-0", "size_bytes": 10, "release_time_ns": 0,
        "dependencies": [], "request_id": None, "job_id": None, "metadata": {},
    }) + "\n", encoding="utf-8")
    output = tmp_path / "schema3.jsonl"
    manifest_path = tmp_path / "manifest.json"
    manifest = write_schema3_jsonl(output, [tx(size=10)], max_wr_bytes=4,
                                   input_sha256="input-sha", manifest_path=manifest_path)
    loaded = read_schema3_jsonl(output)
    assert len(loaded) == 1 and len(loaded[0].wr_list) == 3
    assert manifest["transaction_count"] == 1
    assert manifest["total_wr_count"] == 3
    assert manifest["total_payload_bytes"] == 10
    assert manifest["input_sha256"] == "input-sha"
    assert manifest["output_sha256"]
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["slicing_enabled"] is True


def test_existing_real_schema1_fixture_is_accepted_as_generic_input(tmp_path):
    from crossai_trafficgen import read_transactions

    fixture = read_transactions("configs/transactions.v1.example.jsonl")
    output = tmp_path / "fixture.schema3.jsonl"
    manifest = write_schema3_jsonl(output, fixture, max_wr_bytes=512)
    assert manifest["transaction_count"] == len(fixture)
    assert manifest["total_payload_bytes"] == sum(item.size_bytes for item in fixture)
    assert len(read_schema3_jsonl(output)) == len(fixture)

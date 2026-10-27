from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from crossai_trafficgen import Transaction, read_transactions, write_transactions
from crossai_trafficgen.completions import read_completions, validate_completions
from crossai_trafficgen.transactions import MAX_NODE_ID, MAX_PAYLOAD_BYTES, MAX_TIME_NS

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    return (read_transactions(ROOT / "configs/transactions.v1.example.jsonl"),
            read_completions(ROOT / "configs/completions.v1.example.jsonl"))


def test_normative_completion_fixture():
    items, records = fixture()
    assert len(validate_completions(items, records)) == 4
    assert records[1]["payload_tx_bytes"] > items[1].size_bytes


@pytest.mark.parametrize("change", ["missing", "duplicate", "bytes", "eligibility", "qp_fifo", "causal", "bool"])
def test_bad_adapter_outcomes(change):
    items, records = fixture()
    if change == "missing": records.pop()
    elif change == "duplicate": records.append(deepcopy(records[0]))
    elif change == "bytes": records[0]["unique_payload_received_bytes"] -= 1
    elif change == "eligibility": records[-1]["submit_time_ns"] = 1001
    elif change == "qp_fifo": records[1]["first_payload_tx_time_ns"] = 9
    elif change == "causal": records[0]["receiver_complete_time_ns"] = 11
    else: records[0]["submit_time_ns"] = False
    with pytest.raises(ValueError):
        validate_completions(items, records)


def test_unready_record_does_not_reserve_qp():
    blocked = Transaction("blocked", 0, 1, "q", 1, 0, dependencies=("ready",))
    ready = Transaction("ready", 0, 1, "q", 1, 0)
    def completion(identity, submit, start, end):
        return {"schema_version":1,"transaction_id":identity,"submit_time_ns":submit,
                "first_payload_tx_time_ns":start,"receiver_complete_time_ns":end,
                "completion_time_ns":end,"unique_payload_received_bytes":1,"payload_tx_bytes":1}
    records = [completion("ready", 0, 0, 10), completion("blocked", 10, 10, 20)]
    assert len(validate_completions([blocked, ready], records)) == 2


def test_int64_uint64_boundaries_round_trip(tmp_path):
    item = Transaction("wide", MAX_NODE_ID, 0, "q", MAX_PAYLOAD_BYTES, MAX_TIME_NS)
    path = tmp_path / "wide.jsonl"
    write_transactions(path, [item])
    assert read_transactions(path) == [item]
    # ns-3 must not truncate common >4-GiB KV transfers to uint32.
    assert replace(item, size_bytes=(1 << 32) + 7).size_bytes == 4294967303


@pytest.mark.parametrize("field,value", [("src", MAX_NODE_ID + 1), ("dst", MAX_NODE_ID + 1),
                                        ("size_bytes", MAX_PAYLOAD_BYTES + 1), ("release_time_ns", MAX_TIME_NS + 1)])
def test_integer_overflow_rejected(field, value):
    with pytest.raises(ValueError, match="range"):
        replace(Transaction("a", 0, 1, "q", 1, 0), **{field:value})


@pytest.mark.parametrize("metadata", [{"x":float("nan")}, {"x":float("inf")}, {1:"bad key"}, {"nested":{2:"bad key"}}])
def test_metadata_is_portable_json(metadata):
    with pytest.raises(ValueError):
        Transaction("a", 0, 1, "q", 1, 0, metadata=metadata)


@pytest.mark.parametrize("fragment", ['"metadata":{"x":NaN}', '"metadata":{"x":1,"x":2}', '"size_bytes":2'])
def test_ambiguous_json_rejected(tmp_path, fragment):
    text = '{"schema_version":1,"transaction_id":"a","src":0,"dst":1,"qp_id":"q","size_bytes":1,"release_time_ns":0,' + fragment + '}'
    path = tmp_path / "ambiguous.jsonl"
    path.write_text(text)
    with pytest.raises(ValueError, match="line 1"):
        read_transactions(path)


def test_validator_cli():
    run = subprocess.run([sys.executable,"-m","crossai_trafficgen","validate-transactions",
                          "--transactions",str(ROOT / "configs/transactions.v1.example.jsonl"),
                          "--completions",str(ROOT / "configs/completions.v1.example.jsonl")],
                         check=True, text=True, capture_output=True)
    assert json.loads(run.stdout)["completions"] == 4

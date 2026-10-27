from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from crossai_trafficgen.mooncake import generate_workload, read_config, read_requests
from crossai_trafficgen import read_transactions

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "tests/fixtures/mooncake.synthetic.jsonl"
CONFIG = ROOT / "configs/mooncake.llama31-8b.example.json"


def test_kv_queueing_and_provenance():
    config = read_config(CONFIG)
    items, records, manifest = generate_workload(TRACE, config)
    assert config.model.bytes_per_token == 131072
    assert items[0].size_bytes == 1024 ** 3
    assert [r["arrival_time_ns"] for r in records] == [0, 0, 500000, 1000000]
    assert [r["prefill_start_ns"] for r in records] == [0, 0, 81920000, 5120000]
    assert [t.release_time_ns for t in items] == [81920000, 5120000, 92160000, 7680000]
    assert items[0].qp_id == items[2].qp_id
    assert items[1].qp_id == items[3].qp_id
    assert records[0]["hash_ids"] == [1, 2]
    assert manifest["source"]["sha256"] == hashlib.sha256(TRACE.read_bytes()).hexdigest()
    assert manifest["summary"]["total_payload_bytes"] == sum(t.size_bytes for t in items)


def test_scaling_and_non_normalized_time():
    config = replace(read_config(CONFIG), arrival_time_scale="0.5", normalize_start=False)
    _, records, _ = generate_workload(TRACE, config, limit=3)
    assert [r["arrival_time_ns"] for r in records] == [50000000, 50000000, 50250000]


def test_persistent_qp_pool():
    config = replace(read_config(CONFIG), prefill_nodes=(0,), decode_nodes=(2,), qps_per_pair=2)
    items, _, _ = generate_workload(TRACE, config)
    assert [t.qp_id for t in items] == ["qp-0-2-0", "qp-0-2-1", "qp-0-2-0", "qp-0-2-1"]


@pytest.mark.parametrize("changes", [
    {"input_length": 0}, {"input_length": True}, {"output_length": -1},
    {"timestamp": "100"}, {"timestamp": True}, {"hash_ids": "abc"},
    {"hash_ids": [False]}, {"extra": 1},
])
def test_invalid_request(tmp_path, changes):
    record = json.loads(TRACE.read_text().splitlines()[0])
    record.update(changes)
    trace = tmp_path / "bad.jsonl"
    trace.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="trace line 1"):
        read_requests(trace)


@pytest.mark.parametrize("scale", ["0", "-1", "NaN", "Infinity", "abc"])
def test_invalid_scale(scale):
    with pytest.raises(ValueError):
        replace(read_config(CONFIG), arrival_time_scale=scale)


def test_order_empty_and_limit(tmp_path):
    trace = tmp_path / "bad.jsonl"
    trace.write_text("")
    with pytest.raises(ValueError, match="no requests"):
        read_requests(trace)
    lines = TRACE.read_text().splitlines()
    trace.write_text(lines[2] + "\n" + lines[0] + "\n")
    with pytest.raises(ValueError, match="line 2"):
        read_requests(trace)
    assert len(read_requests(trace, limit=1)) == 1
    with pytest.raises(ValueError):
        read_requests(trace, limit=0)


@pytest.mark.parametrize("changes", [
    {"prefill_nodes": []}, {"prefill_nodes": [0, 0]},
    {"decode_nodes": [0]}, {"qps_per_pair": 0},
    {"prefill_ns_per_token": -1}, {"normalize_start": "yes"},
    {"arrival_time_scale": 1}, {"unknown_option": True},
])
def test_invalid_config_file(tmp_path, changes):
    record = json.loads(CONFIG.read_text())
    record.update(changes)
    config = tmp_path / "bad.json"
    config.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        read_config(config)


def test_fractional_timestamp_and_nonfinite_rejection(tmp_path):
    trace = tmp_path / "fractional.jsonl"
    record = json.loads(TRACE.read_text().splitlines()[0])
    record["timestamp"] = 0.000001
    trace.write_text(json.dumps(record) + "\n")
    config = replace(read_config(CONFIG), normalize_start=False)
    _, records, _ = generate_workload(trace, config)
    assert records[0]["arrival_time_ns"] == 1
    trace.write_text(json.dumps(record).replace("1e-06", "NaN") + "\n")
    with pytest.raises(ValueError, match="non-finite"):
        read_requests(trace)


def test_cli_repeatability_and_no_overwrite(tmp_path):
    outputs = [tmp_path / "first", tmp_path / "second"]
    base = [sys.executable, "-m", "crossai_trafficgen", "mooncake", "--trace", str(TRACE), "--config", str(CONFIG)]
    for output in outputs:
        subprocess.run(base + ["--output-dir", str(output)], check=True, capture_output=True, text=True)
    for name in ("transactions.jsonl", "requests.jsonl", "manifest.json"):
        assert (outputs[0] / name).read_bytes() == (outputs[1] / name).read_bytes()
    assert len(read_transactions(outputs[0] / "transactions.jsonl")) == 4
    failed = subprocess.run(base + ["--output-dir", str(outputs[0])], capture_output=True, text=True)
    assert failed.returncode == 2
    assert "already exists" in failed.stderr

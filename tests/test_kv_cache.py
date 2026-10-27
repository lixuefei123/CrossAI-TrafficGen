from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

import pytest

from crossai_trafficgen import read_transactions
from crossai_trafficgen.cache_replay import replay_cache
from crossai_trafficgen.kv_cache import CacheConfig, PrefixCache, prefix_keys, trace_statistics
from crossai_trafficgen.mooncake import KVModel, MooncakeRequest, read_config, read_requests

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "tests/fixtures/mooncake.reuse.synthetic.jsonl"
CONFIG = ROOT / "configs/mooncake.llama31-8b.example.json"


def setup_configs(**cache_changes):
    config = replace(read_config(CONFIG), model=KVModel("tiny-test", 1, 1, 1, 1),
                     prefill_nodes=(0,), decode_nodes=(1,),
                     prefill_fixed_ns=0, prefill_ns_per_token=0)
    cache = CacheConfig(8192, 8192, 1000, 8_000_000_000, 0, 1000)
    return config, replace(cache, **cache_changes)


def test_context_and_partial_block_identity():
    a = MooncakeRequest(1, Decimal(0), 1025, 0, (10, 20, 30))
    b = replace(a, hash_ids=(99, 20, 30))
    assert len(prefix_keys(a)) == 2
    assert not set(prefix_keys(a)) & set(prefix_keys(b))


def test_observed_stats_hand_calculated():
    report = trace_statistics(read_requests(TRACE))
    assert report["requests"] == 4
    assert report["total_input_tokens"] == 4609
    assert report["uncovered_or_partial_tokens"] == 1
    assert report["potential_repeat_tokens"] == 2048
    assert report["unique_contextual_blocks"] == 5
    assert report["block_reuse_request_gap"]["count"] == 4
    assert report["interarrival_ms"]["max"] == 100


def test_pinning_capacity_and_lru():
    cache = PrefixCache(20, 10)
    cache.retain(("a", "b"))
    pins = cache.acquire_prefix(("a",))
    cache.retain(("c",))
    assert set(cache.entries) == {"a", "c"}
    other = cache.acquire_prefix(("c",))
    cache.retain(("d",))
    assert "d" not in cache.entries
    assert cache.admission_failures == 1
    assert cache.used_bytes == cache.peak_bytes == 20
    cache.release(pins)
    cache.release(other)
    cache.retain(("d",))
    assert "a" not in cache.entries
    assert cache.evictions == 2
    assert cache.summary()["pinned_blocks"] == 0


def test_contiguous_hits_only_and_oversize():
    cache = PrefixCache(10, 10)
    cache.retain(("b",))
    assert cache.acquire_prefix(("a", "b")) == ()
    tiny = PrefixCache(9, 10)
    tiny.retain(("a",))
    assert tiny.used_bytes == 0 and tiny.admission_failures == 1


def test_event_replay_no_early_hits_and_byte_conservation():
    config, cache = setup_configs()
    items, records, manifest, report = replay_cache(TRACE, config, cache)
    assert records[0]["decode_hit_tokens"] == 0
    assert records[1]["decode_hit_tokens"] == 0  # identical, still in flight
    assert records[1]["prefill_hit_tokens"] == 1024  # source already ready
    assert records[2]["decode_hit_tokens"] == 1024
    assert records[2]["transfer_bytes"] == 513 * 2  # 512-token block + partial token
    assert records[3]["decode_hit_tokens"] == 0  # same second hash, different context
    assert report["duplicate_inflight_full_block_bytes"] == 2048
    assert report["saved_payload_bytes"] == 2048
    assert report["baseline_full_kv_bytes"] == report["transfer_payload_bytes"] + report["saved_payload_bytes"]
    assert sum(item.size_bytes for item in items) == manifest["summary"]["total_payload_bytes"]
    for section in ("prefill_caches", "decode_caches"):
        assert report[section][str(0 if section == "prefill_caches" else 1)]["pinned_blocks"] == 0


def test_zero_cache_matches_full_transfer_and_retains_timing():
    config, cache = setup_configs(prefill_capacity_bytes=0, decode_capacity_bytes=0)
    items, records, _, report = replay_cache(TRACE, config, cache)
    assert len(items) == 4
    assert report["saved_payload_bytes"] == report["decode_hit_tokens"] == 0
    assert report["transfer_payload_bytes"] == 4609 * 2
    assert all(r["decode_hit_tokens"] == 0 for r in records)


def test_zero_transfer_request_is_preserved(tmp_path):
    trace = tmp_path / "trace.jsonl"
    record = {"timestamp": 0, "input_length": 512, "output_length": 0, "hash_ids": [1]}
    trace.write_text(json.dumps(record) + "\n" + json.dumps({**record, "timestamp": 1}) + "\n")
    config, cache = setup_configs()
    items, records, manifest, report = replay_cache(trace, config, cache)
    assert len(items) == 1 and len(records) == 2
    assert records[1]["transfer_bytes"] == 0
    assert report["zero_transfer_requests"] == 1
    assert manifest["summary"]["requests"] == 2


def test_source_hit_does_not_save_target_transfer():
    config, cache = setup_configs(decode_capacity_bytes=0)
    _, records, _, report = replay_cache(TRACE, config, cache)
    assert records[1]["prefill_hit_tokens"] == 1024
    assert report["saved_payload_bytes"] == 0
    assert all(record["transfer_bytes"] == record["full_kv_bytes"] for record in records)


def test_replay_lru_pressure_and_final_accounting():
    config, cache = setup_configs(prefill_capacity_bytes=1024, decode_capacity_bytes=1024)
    _, _, _, report = replay_cache(TRACE, config, cache)
    for role in ("prefill_caches", "decode_caches"):
        for node in report[role].values():
            assert node["pinned_blocks"] == 0
            assert node["resident_bytes"] <= node["peak_resident_bytes"] <= 1024
            assert node["inserted_blocks"] - node["evicted_blocks"] == node["resident_blocks"]
            assert node["evicted_blocks"] > 0


def test_missing_cache_config_fields_fail(tmp_path):
    from crossai_trafficgen.kv_cache import read_cache_config
    path = tmp_path / "invalid.json"
    path.write_text('{"decode_capacity_bytes": 0}')
    with pytest.raises(ValueError, match="configuration fields"):
        read_cache_config(path)


@pytest.mark.parametrize("changes", [{"decode_capacity_bytes": -1}, {"transfer_bandwidth_bps": 0}, {"decode_fixed_ns": True}])
def test_invalid_cache_configuration(changes):
    with pytest.raises(ValueError):
        setup_configs(**changes)


def test_cli_cache_and_stats(tmp_path):
    base = [sys.executable, "-m", "crossai_trafficgen"]
    output = tmp_path / "cache"
    args = ["mooncake-cache", "--trace", str(TRACE), "--config", str(CONFIG),
            "--cache-config", str(ROOT / "configs/cache.reference.example.json"), "--output-dir", str(output)]
    subprocess.run(base + args, check=True, capture_output=True)
    assert (output / "cache_report.json").exists()
    assert len(read_transactions(output / "transactions.jsonl")) > 0
    repeat = tmp_path / "repeat"
    subprocess.run(base + args[:-1] + [str(repeat)], check=True, capture_output=True)
    for name in ("requests.jsonl", "transactions.jsonl", "manifest.json", "cache_report.json"):
        assert (output / name).read_bytes() == (repeat / name).read_bytes()
    failed = subprocess.run(base + args, capture_output=True)
    assert failed.returncode == 2
    stats = tmp_path / "stats"
    subprocess.run(base + ["mooncake-stats", "--trace", str(TRACE), "--output-dir", str(stats)], check=True, capture_output=True)
    assert json.loads((stats / "trace_statistics.json").read_text())["potential_repeat_tokens"] == 2048

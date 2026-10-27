from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from crossai_trafficgen.experiments import make_plan
from crossai_trafficgen.kv_cache import read_cache_config
from crossai_trafficgen.mooncake import generate_workload, read_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/mooncake.llama31-8b.example.json"
CACHE = ROOT / "configs/cache.reference.example.json"
TRACE = ROOT / "tests/fixtures/mooncake.reuse.synthetic.jsonl"


def test_default_mapping_backwards_compatible():
    _, records, _ = generate_workload(TRACE, read_config(CONFIG))
    assert [(r["prefill_node"], r["decode_node"]) for r in records] == [(0, 2), (1, 3), (0, 2), (1, 3)]


@pytest.mark.parametrize("policy", ["round_robin", "uniform_random", "prefix_affinity", "least_prefill_finish"])
def test_placement_repeatability_and_no_future(policy):
    config = replace(read_config(CONFIG), placement_policy=policy, placement_seed=17)
    first = generate_workload(TRACE, config)
    assert first == generate_workload(TRACE, config)
    prefix = generate_workload(TRACE, config, limit=2)
    assert first[0][:2] == prefix[0]
    assert first[1][:2] == prefix[1]
    assert all(r["prefill_node"] in config.prefill_nodes and r["decode_node"] in config.decode_nodes for r in first[1])


def test_affinity_and_seed_distribution(tmp_path):
    config = replace(read_config(CONFIG), placement_policy="prefix_affinity")
    _, records, _ = generate_workload(TRACE, config)
    assert len({(r["prefill_node"], r["decode_node"]) for r in records[:3]}) == 1
    trace = tmp_path / "many.jsonl"
    trace.write_text("\n".join(json.dumps({"timestamp": i, "input_length": 512, "output_length": 0, "hash_ids": [i]}) for i in range(100)) + "\n")
    random_config = replace(config, placement_policy="uniform_random")
    _, a, _ = generate_workload(trace, random_config)
    _, b, _ = generate_workload(trace, replace(random_config, placement_seed=1))
    assert [(r["prefill_node"], r["decode_node"]) for r in a] != [(r["prefill_node"], r["decode_node"]) for r in b]
    assert len({(r["prefill_node"], r["decode_node"]) for r in a}) == 4


def test_least_prefill_finish_uses_prior_queue(tmp_path):
    trace = tmp_path / "queue.jsonl"
    trace.write_text("\n".join(json.dumps({"timestamp":0,"input_length": n,"output_length":0,"hash_ids":[]}) for n in (1000, 1, 1)) + "\n")
    config = replace(read_config(CONFIG), placement_policy="least_prefill_finish")
    _, records, _ = generate_workload(trace, config)
    assert [r["prefill_node"] for r in records] == [0, 1, 1]


@pytest.mark.parametrize("changes", [{"placement_policy":"unknown"}, {"placement_seed":True}, {"affinity_blocks":0}])
def test_invalid_placement(changes):
    with pytest.raises(ValueError):
        replace(read_config(CONFIG), **changes)


@pytest.mark.parametrize("spec", [
    {"seeds":[0,0],"cases":[{"name":"a","inference":{},"cache":{}}]},
    {"seeds":[0],"cases":[{"name":"../escape","inference":{},"cache":{}}]},
    {"seeds":[0],"cases":[{"name":"a","inference":{"model":{}},"cache":{}}]},
    {"seeds":[],"cases":[]},
])
def test_invalid_sweep(spec):
    with pytest.raises(ValueError):
        make_plan(spec, read_config(CONFIG), read_cache_config(CACHE))


def test_sweep_cli_outputs_and_aggregation(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"seeds":[0,1],"cases":[
        {"name":"rr","inference":{},"cache":{}},
        {"name":"random","inference":{"placement_policy":"uniform_random"},"cache":{}}]}))
    base = [sys.executable,"-m","crossai_trafficgen","mooncake-sweep","--trace",str(TRACE),"--config",str(CONFIG),"--cache-config",str(CACHE),"--spec",str(spec)]
    for name in ("first", "second"):
        subprocess.run(base + ["--output-dir", str(tmp_path / name)], check=True, capture_output=True)
    a, b = tmp_path / "first", tmp_path / "second"
    for path in a.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (b / path.relative_to(a)).read_bytes()
    summary = json.loads((a / "summary.json").read_text())
    assert len(summary["runs"]) == 4
    assert summary["aggregates"][0]["metrics"]["transfer_bytes"]["sample_stddev"] == 0
    assert json.loads((a / "suite.json").read_text())["status"] == "complete"
    assert subprocess.run(base + ["--output-dir", str(a)], capture_output=True).returncode == 2

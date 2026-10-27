"""Explicit scenario/seed sweeps of the offline cache reference model."""

import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import statistics

from .cache_replay import replay_cache
from .kv_cache import distribution
from .mooncake import _integer, _json, _sha256

INFERENCE_OVERRIDES = {
    "placement_policy", "affinity_blocks", "prefill_nodes", "decode_nodes",
    "qps_per_pair", "prefill_fixed_ns", "prefill_ns_per_token", "arrival_time_scale",
}


def _save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def make_plan(spec, inference, cache):
    if not isinstance(spec, dict) or set(spec) != {"seeds", "cases"}:
        raise ValueError("sweep requires seeds and cases only")
    seeds = spec["seeds"]
    cases = spec["cases"]
    if not isinstance(seeds, list) or not seeds or not isinstance(cases, list) or not cases:
        raise ValueError("sweep seeds/cases must be nonempty arrays")
    for seed in seeds:
        _integer("seed", seed)
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seeds")
    if len(seeds) * len(cases) > 512:
        raise ValueError("split sweeps larger than 512 runs into separate specifications")
    names = set()
    plan = []
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"name", "inference", "cache"}:
            raise ValueError("each case requires name, inference and cache")
        name = case["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError("case names must be unique safe path components")
        names.add(name)
        updates, cache_updates = case["inference"], case["cache"]
        if not isinstance(updates, dict) or set(updates) - INFERENCE_OVERRIDES:
            raise ValueError("unsupported inference overrides")
        if not isinstance(cache_updates, dict) or set(cache_updates) - set(asdict(cache)):
            raise ValueError("unsupported cache overrides")
        updates = dict(updates)
        for key in ("prefill_nodes", "decode_nodes"):
            if key in updates:
                if not isinstance(updates[key], list):
                    raise ValueError(f"{key} must be an array")
                updates[key] = tuple(updates[key])
        for seed in seeds:
            plan.append((name, seed, replace(inference, **updates, placement_seed=seed), replace(cache, **cache_updates)))
    return plan


def run_sweep(trace, inference, cache, spec_path, output, limit=None):
    spec = _json(Path(spec_path).read_text(encoding="utf-8"))
    plan = make_plan(spec, inference, cache)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    suite = {"status": "running", "mode": "offline_reference_no_contention",
             "source": {"name": Path(trace).name, "sha256": _sha256(trace), "limit": limit},
             "base_inference": asdict(inference), "base_cache": asdict(cache), "spec": spec,
             "notes": ["These are modeled reference outcomes, not STORM or measured inference results.",
                       "Seed repetitions are placement realizations, not independent trace samples.",
                       "Only uniform_random and prefix_affinity use the seed. Deterministic policies repeat identically.",
                       "Per-node capacities are fixed unless overridden: node-count changes also change aggregate capacity."]}
    _save(output / "suite.json", suite)
    rows = []
    for name, seed, config, cc in plan:
        _, records, manifest, report = replay_cache(trace, config, cc, limit)
        directory = output / f"{name}-seed-{seed}"
        directory.mkdir()
        _save(directory / "manifest.json", manifest)
        _save(directory / "cache_report.json", report)
        placement = {
            "prefill_requests": {str(node): 0 for node in config.prefill_nodes},
            "decode_requests": {str(node): 0 for node in config.decode_nodes},
            "decode_transfer_bytes": {str(node): 0 for node in config.decode_nodes},
            "pair_requests": {},
        }
        for record in records:
            src, dst = str(record["prefill_node"]), str(record["decode_node"])
            placement["prefill_requests"][src] += 1
            placement["decode_requests"][dst] += 1
            placement["decode_transfer_bytes"][dst] += record["transfer_bytes"]
            pair = f"{src}->{dst}"
            placement["pair_requests"][pair] = placement["pair_requests"].get(pair, 0) + 1
        _save(directory / "placement.json", placement)
        waits = [r["prefill_start_ns"] - r["arrival_time_ns"] for r in records]
        latencies = [r["reference_transfer_finish_ns"] - r["kv_ready_time_ns"] for r in records]
        row = {"case": name, "seed": seed, "policy": config.placement_policy,
               "requests": len(records), "transactions": manifest["summary"]["transactions"],
               "prefill_hit_rate": report["prefill_token_hit_rate"],
               "decode_hit_rate": report["decode_token_hit_rate"],
               "transfer_bytes": report["transfer_payload_bytes"],
               "saved_byte_fraction": report["saved_payload_fraction"],
               "duplicate_inflight_bytes": report["duplicate_inflight_full_block_bytes"],
               "prefill_wait_p95_ns": distribution(waits)["p95"],
               "reference_transfer_p95_ns": distribution(latencies)["p95"],
               "decode_max_request_fraction": max(placement["decode_requests"].values()) / len(records)}
        rows.append(row)
    aggregates = []
    metrics = [key for key in rows[0] if key not in ("case", "seed", "policy")]
    for case in spec["cases"]:
        selected = [row for row in rows if row["case"] == case["name"]]
        aggregates.append({"case": case["name"], "runs": len(selected), "metrics": {
            key: {"mean": statistics.mean(row[key] for row in selected),
                  "sample_stddev": statistics.stdev(row[key] for row in selected) if len(selected) > 1 else None,
                  "min": min(row[key] for row in selected), "max": max(row[key] for row in selected)}
            for key in metrics}})
    _save(output / "summary.json", {"runs": rows, "aggregates": aggregates})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    suite["status"] = "complete"
    suite["completed_runs"] = len(rows)
    _save(output / "suite.json", suite)
    return {"runs": len(rows), "cases": len(spec["cases"]), "mode": suite["mode"]}

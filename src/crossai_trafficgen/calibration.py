"""Mechanical KV storage checks and held-out external measurement evaluation.

No measurements are fabricated or treated as GPU benchmarks by this module.
"""

from array import array
from pathlib import Path

from .mooncake import _integer, _json, _sha256


def verify_kv_storage(model):
    codes = {1: "B", 2: "H", 4: "I", 8: "Q"}
    code = codes.get(model.bytes_per_element)
    if code is None or array(code).itemsize != model.bytes_per_element:
        raise ValueError("CPU storage probe supports platform-native 1/2/4/8-byte elements only")
    rows = []
    for tokens in (1, 2, 4, 8):
        # Allocate separate contiguous K and V arrays with the stated dimensions.
        elements = tokens * model.layers * model.kv_heads * model.head_dim
        if elements * model.bytes_per_element * 2 > 16 * 1024 * 1024:
            raise ValueError("storage probe exceeds 16 MiB; use a smaller model configuration")
        key = array(code, [0]) * elements
        value = array(code, [0]) * elements
        measured = memoryview(key).nbytes + memoryview(value).nbytes
        expected = tokens * model.bytes_per_token
        rows.append({"input_tokens": tokens, "allocated_payload_bytes": measured,
                     "formula_bytes": expected, "matches": measured == expected})
    return {"status": "mechanical_cpu_storage_check", "model": model.name,
            "samples": rows, "all_match": all(row["matches"] for row in rows),
            "limitations": ["Typed CPU arrays verify logical element storage only, not inference engine layout or GPU performance.",
                            "No block padding, allocator overhead, TP replication or cache lifecycle validation is implied."]}


def _fit_nonnegative(xs, ys):
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    variance = sum((x - mean_x) ** 2 for x in xs)
    if not variance:
        raise ValueError("timing fit needs distinct training token counts")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / variance
    intercept = mean_y - slope * mean_x
    candidates = [(mean_y, 0.0), (0.0, sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs))]
    if slope >= 0 and intercept >= 0:
        candidates.append((intercept, slope))
    return min(candidates, key=lambda pair: sum((y - pair[0] - pair[1] * x) ** 2 for x, y in zip(xs, ys)))


def evaluate_measurements(path, config):
    data = _json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"provenance", "samples"}:
        raise ValueError("measurement file requires provenance and samples")
    provenance = data["provenance"]
    required = {"source_type", "evidence_reference", "hardware", "engine", "model", "kv_dtype", "kv_layout"}
    if not isinstance(provenance, dict) or set(provenance) != required:
        raise ValueError("invalid measurement provenance fields")
    if any(not isinstance(value, str) or not value.strip() for value in provenance.values()):
        raise ValueError("measurement provenance must contain nonempty strings")
    if provenance["source_type"] not in ("measured", "simulated", "synthetic"):
        raise ValueError("source_type must be measured, simulated or synthetic")
    if provenance["model"] != config.model.name or provenance["kv_layout"] != "logical_full_unsharded_unpadded":
        raise ValueError("measurement model/layout does not match full logical KV model")
    expected_width = {"bf16": 2, "fp16": 2, "fp32": 4, "fp64": 8, "int8": 1}
    if expected_width.get(provenance["kv_dtype"]) != config.model.bytes_per_element:
        raise ValueError("measurement dtype width does not match model configuration")
    samples = data["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("no measurements supplied; template is not calibration evidence")
    ids = set()
    for row in samples:
        transfer = isinstance(row, dict) and row.get("kind") == "transfer_ns"
        required = {"id", "split", "kind", "concurrency", "value"}
        required |= {"payload_bytes"} if transfer else {"input_tokens", "output_tokens", "prefix_hit_tokens"}
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError("invalid measurement sample fields")
        if not isinstance(row["id"], str) or not row["id"].strip() or row["id"] in ids:
            raise ValueError("sample IDs must be unique nonempty strings")
        ids.add(row["id"])
        if row["split"] not in ("fit", "validation") or row["kind"] not in ("prefill_ns", "decode_ns", "kv_bytes", "transfer_ns"):
            raise ValueError("invalid sample split/kind")
        numeric = ("payload_bytes", "concurrency", "value") if transfer else ("input_tokens", "output_tokens", "prefix_hit_tokens", "concurrency", "value")
        for key in numeric:
            _integer(key, row[key], 1 if key in ("input_tokens", "payload_bytes", "concurrency", "value") else 0)
        if (not transfer and row["prefix_hit_tokens"] != 0) or row["concurrency"] != 1:
            raise ValueError("current timing model accepts uncached single-request measurements only")
        if row["kind"] == "kv_bytes" and row["output_tokens"] != 0:
            raise ValueError("KV byte measurements must be pre-decode input KV only")
    reports = {}
    for kind in ("prefill_ns", "decode_ns", "kv_bytes", "transfer_ns"):
        selected = [row for row in samples if row["kind"] == kind]
        if not selected:
            continue
        if kind == "decode_ns" and len({row["input_tokens"] for row in selected}) != 1:
            raise ValueError("decode fit requires a fixed input context length")
        fits = [row for row in selected if row["split"] == "fit"]
        held = [row for row in selected if row["split"] == "validation"]
        if not held:
            raise ValueError(f"{kind} requires held-out validation samples")
        axis = "input_tokens" if kind != "decode_ns" else "output_tokens"
        if kind == "transfer_ns":
            axis = "payload_bytes"
        if kind == "kv_bytes":
            intercept, slope = 0.0, float(config.model.bytes_per_token)
            parameters = {"bytes_per_input_token": config.model.bytes_per_token}
        else:
            if len(fits) < 2:
                raise ValueError(f"{kind} needs at least two fit samples")
            intercept, slope = _fit_nonnegative([row[axis] for row in fits], [row["value"] for row in fits])
            parameters = {"fixed_ns": intercept, "ns_per_byte" if kind == "transfer_ns" else "ns_per_token": slope}
            if kind == "transfer_ns":
                parameters["effective_bandwidth_bps"] = 8_000_000_000 / slope if slope else None
        predictions = []
        for row in selected:
            predicted = intercept + slope * row[axis]
            predictions.append({"id": row["id"], "split": row["split"], "input_value": row[axis], "observed": row["value"],
                                "predicted": predicted, "absolute_error": abs(predicted - row["value"]),
                                "relative_error": abs(predicted - row["value"]) / row["value"],
                                "outside_fit_range": bool(fits) and not min(r[axis] for r in fits) <= row[axis] <= max(r[axis] for r in fits)})
        validation = [row for row in predictions if row["split"] == "validation"]
        reports[kind] = {"parameters": parameters, "input_axis": axis,
                         "fit_input_range": [min(row[axis] for row in fits), max(row[axis] for row in fits)] if fits else None,
                         "fit_samples": len(fits), "validation_samples": len(held),
                         "fixed_input_context_tokens": selected[0]["input_tokens"] if kind == "decode_ns" else None,
                         "validation_mae": sum(row["absolute_error"] for row in validation) / len(validation),
                         "validation_mape": sum(row["relative_error"] for row in validation) / len(validation),
                         "validation_max_relative_error": max(row["relative_error"] for row in validation),
                         "samples": predictions}
    status = {"measured": "external_measurements_evaluated", "simulated": "simulation_measurements_evaluated", "synthetic": "synthetic_test_not_calibrated"}
    return {"status": status[provenance["source_type"]],
            "provenance": provenance, "source_sha256": _sha256(path), "reports": reports,
            "notes": ["Provenance is user-declared, not independently authenticated; preserve original benchmark logs/citations.",
                      "No configuration is automatically updated. Inspect held-out errors and applicable token ranges first.",
                      "Linear timings are conditional approximations, not general GPU performance models.",
                      "Uncached concurrency-one timings do not validate cache-hit speedups or batching. Decode fit is conditional on fixed input length.",
                      "Transfer fits describe isolated effective completion latency, not contention/STORM or real WAN performance; simulated samples remain simulation evidence."]}

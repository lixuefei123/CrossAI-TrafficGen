"""Event-driven offline reference replay, without STORM/network contention."""

from dataclasses import asdict, replace
import heapq

from .kv_cache import BLOCK_TOKENS, CacheConfig, PrefixCache, prefix_keys, trace_statistics
from .mooncake import InferenceConfig, generate_workload, read_requests
from .transactions import validate_workload


def replay_cache(path, config: InferenceConfig, cache_config: CacheConfig, limit=None):
    baseline, records, manifest = generate_workload(path, config, limit)
    requests = read_requests(path, limit)
    block_bytes = BLOCK_TOKENS * config.model.bytes_per_token
    prefill = {node: PrefixCache(cache_config.prefill_capacity_bytes, block_bytes) for node in config.prefill_nodes}
    decode = {node: PrefixCache(cache_config.decode_capacity_bytes, block_bytes) for node in config.decode_nodes}
    keys = [prefix_keys(request) for request in requests]
    source_pins = {}
    target_pins = {}
    pending_blocks: dict[tuple[int, str], int] = {}
    missing_blocks = {}
    events = []
    # Completion before start at equal timestamps; insertion order then index
    # deterministically resolves ties within each phase.
    for index, record in enumerate(records):
        heapq.heappush(events, (record["prefill_start_ns"], 3, index, "prefill_start"))
    transactions = []
    pf_active = {node: 0 for node in prefill}
    dc_active = {node: 0 for node in decode}
    pf_peak = dict(pf_active)
    dc_peak = dict(dc_active)
    duplicate_bytes = 0
    while events:
        now, _, index, event = heapq.heappop(events)
        record = records[index]
        source = record["prefill_node"]
        target = record["decode_node"]
        pc, dc = prefill[source], decode[target]
        payload = baseline[index].size_bytes
        if event == "prefill_start":
            record["full_kv_bytes"] = payload
            source_pins[index] = pc.acquire_prefix(keys[index])
            record["prefill_hit_tokens"] = len(source_pins[index]) * BLOCK_TOKENS
            pf_active[source] += payload
            pf_peak[source] = max(pf_peak[source], pf_active[source])
            heapq.heappush(events, (record["kv_ready_time_ns"], 2, index, "prefill_done"))
        elif event == "prefill_done":
            pc.retain(keys[index])
            new_pins = pc.acquire_prefix(keys[index])
            pc.release(source_pins[index])
            source_pins[index] = new_pins
            target_pins[index] = dc.acquire_prefix(keys[index])
            hit_tokens = len(target_pins[index]) * BLOCK_TOKENS
            size = (record["input_length"] - hit_tokens) * config.model.bytes_per_token
            record["decode_hit_tokens"] = hit_tokens
            record["prefill_hit_bytes"] = record["prefill_hit_tokens"] * config.model.bytes_per_token
            record["decode_hit_bytes"] = hit_tokens * config.model.bytes_per_token
            record["transfer_bytes"] = size
            missing = keys[index][len(target_pins[index]):]
            missing_blocks[index] = missing
            for key in missing:
                identity = (target, key)
                if pending_blocks.get(identity, 0):
                    duplicate_bytes += block_bytes
                pending_blocks[identity] = pending_blocks.get(identity, 0) + 1
            if size:
                numerator = size * 8 * 1_000_000_000
                transfer_ns = (numerator + cache_config.transfer_bandwidth_bps - 1) // cache_config.transfer_bandwidth_bps
                finish = now + cache_config.transfer_latency_ns + transfer_ns
                item = baseline[index]
                transactions.append(replace(item, size_bytes=size, metadata={
                    **item.metadata, "size_basis": "modeled_missing_target_prefix_kv",
                    "prefill_hit_tokens": record["prefill_hit_tokens"],
                    "decode_hit_tokens": hit_tokens,
                    "reference_transfer_finish_ns": finish,
                }))
            else:
                finish = now
            record["reference_transfer_finish_ns"] = finish
            heapq.heappush(events, (finish, 1, index, "transfer_done"))
        elif event == "transfer_done":
            for key in missing_blocks.pop(index):
                identity = (target, key)
                pending_blocks[identity] -= 1
                if not pending_blocks[identity]:
                    del pending_blocks[identity]
            pc.release(source_pins.pop(index))
            pf_active[source] -= payload
            # Target entries become visible only after modeled completion.
            dc.retain(keys[index])
            new_pins = dc.acquire_prefix(keys[index])
            dc.release(target_pins[index])
            target_pins[index] = new_pins
            dc_active[target] += payload
            dc_peak[target] = max(dc_peak[target], dc_active[target])
            finish = now + cache_config.decode_fixed_ns + record["output_length"] * cache_config.decode_ns_per_output_token
            record["reference_decode_finish_ns"] = finish
            heapq.heappush(events, (finish, 0, index, "decode_done"))
        else:
            dc.release(target_pins.pop(index))
            dc_active[target] -= payload
    assert not pending_blocks and not source_pins and not target_pins
    assert all(value == 0 for value in (*pf_active.values(), *dc_active.values()))
    for cache in (*prefill.values(), *decode.values()):
        assert all(pins == 0 for pins in cache.entries.values())
        assert cache.used_bytes <= cache.capacity_bytes
        assert cache.inserted_blocks - cache.evictions == len(cache.entries)
    transactions.sort(key=lambda item: item.metadata["source_line"])
    total_tokens = sum(record["input_length"] for record in records)
    pf_hits = sum(record["prefill_hit_tokens"] for record in records)
    dc_hits = sum(record["decode_hit_tokens"] for record in records)
    full_bytes = sum(item.size_bytes for item in baseline)
    transferred = sum(item.size_bytes for item in transactions)
    assert full_bytes == transferred + dc_hits * config.model.bytes_per_token
    report = {
        "mode": "offline_reference_no_contention", "block_tokens": BLOCK_TOKENS,
        "baseline_full_kv_bytes": full_bytes, "transfer_payload_bytes": transferred,
        "saved_payload_bytes": full_bytes - transferred,
        "saved_payload_fraction": (full_bytes - transferred) / full_bytes,
        "prefill_hit_tokens": pf_hits, "decode_hit_tokens": dc_hits,
        "prefill_token_hit_rate": pf_hits / total_tokens,
        "decode_token_hit_rate": dc_hits / total_tokens,
        "prefill_byte_hit_rate": pf_hits / total_tokens,
        "decode_byte_hit_rate": dc_hits / total_tokens,
        "prefill_request_hit_rate": sum(r["prefill_hit_tokens"] > 0 for r in records) / len(records),
        "decode_request_hit_rate": sum(r["decode_hit_tokens"] > 0 for r in records) / len(records),
        "zero_transfer_requests": sum(r["transfer_bytes"] == 0 for r in records),
        "decode_partial_hit_requests": sum(0 < r["decode_hit_tokens"] < r["input_length"] for r in records),
        "decode_miss_requests": sum(r["decode_hit_tokens"] == 0 for r in records),
        "duplicate_inflight_full_block_bytes": duplicate_bytes,
        "prefill_caches": {str(node): cache.summary() for node, cache in prefill.items()},
        "decode_caches": {str(node): cache.summary() for node, cache in decode.items()},
        "peak_private_input_kv_bytes": {
            "prefill": {str(k): v for k, v in pf_peak.items()},
            "decode": {str(k): v for k, v in dc_peak.items()},
        },
        "trace_statistics": trace_statistics(requests),
    }
    manifest["generator"] = "crossai-trafficgen/mooncake-cache-reference-v1"
    manifest["cache_config"] = asdict(cache_config)
    manifest["summary"].update(transactions=len(transactions), total_payload_bytes=transferred,
                               baseline_full_kv_bytes=full_bytes)
    manifest["assumptions"] = [
        "Offline reference replay, not STORM/ns-3 results; replay must be rerun with real completion callbacks for closed-loop studies.",
        "One model/configuration per run; context-chained complete 512-token blocks; unmatched suffix including partial blocks is always transferred.",
        "Per-node LRU reusable-prefix byte budgets, not total GPU memory limits; active private input KV copies tracked separately and may duplicate cached storage.",
        "Existing and newly admitted prefix hits are pinned during use; private buffers keep requests valid when admission fails.",
        "Prefill uses the original full-input service model; cache hits are counted but do not reduce compute time without calibration.",
        "Independent transfers use configured latency plus payload serialization; no shared-link contention, QP FIFO execution, grants or retransmissions.",
        "Target cache lookup at KV readiness; no reservation or coalescing of inflight misses; complete blocks admitted at transfer completion only.",
        "Decode begins at reference completion with unlimited compute concurrency; duration fixed plus output tokens times configured ns/token.",
        "Output-generated KV growth, TP, compression, TTL and full GPU memory admission are not modeled.",
        "Configured placement policy/seed and persistent QP mapping match baseline; file order remains source order, runtime submission uses readiness.",
        "Zero-payload requests stay in requests.jsonl and have no network transaction. Decode hits save transfer independently of prefill hits.",
        "Equal-time events: decode completion, transfer completion, prefill completion, prefill start, then source index; zero-duration causal events may run in the same timestamp.",
    ]
    return validate_workload(transactions), records, manifest, report

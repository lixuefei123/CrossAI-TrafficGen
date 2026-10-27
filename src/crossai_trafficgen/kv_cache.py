"""Conservative prefix statistics and bounded reusable-block storage.

Only complete 512-token blocks backed by hash IDs can be reused. Chained
identities require the entire preceding hash context to match.
"""

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path

from .mooncake import MooncakeRequest, _integer, _json

BLOCK_TOKENS = 512


def prefix_keys(request: MooncakeRequest) -> tuple[str, ...]:
    parent = b"crossai-prefix-v1"
    keys = []
    for value in request.hash_ids[:request.input_length // BLOCK_TOKENS]:
        parent = hashlib.sha256(parent + b":" + str(value).encode("ascii")).digest()
        keys.append(parent.hex())
    return tuple(keys)


def distribution(values: list[int | float]) -> dict:
    """Nearest-rank quantiles (no interpolation)."""
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    result = {"count": len(values), "min": ordered[0], "mean": sum(values) / len(values), "max": ordered[-1]}
    for name, percentile in (("p50", .5), ("p95", .95), ("p99", .99)):
        result[name] = ordered[math.ceil(len(ordered) * percentile) - 1]
    return result


def trace_statistics(requests: list[MooncakeRequest]) -> dict:
    seen: dict[str, tuple[int, object]] = {}
    potential_tokens = 0
    prefix_lengths = []
    reuse_gaps = []
    reuse_intervals = []
    covered_tokens = 0
    for index, request in enumerate(requests):
        keys = prefix_keys(request)
        covered_tokens += len(keys) * BLOCK_TOKENS
        hits = 0
        for key in keys:
            if key not in seen:
                break
            hits += 1
        prefix_lengths.append(hits * BLOCK_TOKENS)
        potential_tokens += hits * BLOCK_TOKENS
        for key in keys:
            if key in seen:
                previous_index, previous_time = seen[key]
                reuse_gaps.append(index - previous_index)
                reuse_intervals.append(float(request.timestamp_ms - previous_time))
            seen[key] = (index, request.timestamp_ms)
    total = sum(request.input_length for request in requests)
    return {
        "requests": len(requests), "block_tokens": BLOCK_TOKENS,
        "input_tokens": distribution([r.input_length for r in requests]),
        "output_tokens": distribution([r.output_length for r in requests]),
        "interarrival_ms": distribution([float(b.timestamp_ms - a.timestamp_ms) for a, b in zip(requests, requests[1:])]),
        "total_input_tokens": total, "hash_covered_full_block_tokens": covered_tokens,
        "uncovered_or_partial_tokens": total - covered_tokens,
        "partial_tail_tokens": sum(r.input_length % BLOCK_TOKENS for r in requests),
        "extra_hash_ids_ignored": sum(max(0, len(r.hash_ids) - r.input_length // BLOCK_TOKENS) for r in requests),
        "unique_contextual_blocks": len(seen),
        "observed_repeat_prefix_tokens": distribution(prefix_lengths),
        "potential_repeat_tokens": potential_tokens,
        "potential_repeat_token_fraction": potential_tokens / total if total else 0,
        "block_reuse_request_gap": distribution(reuse_gaps),
        "block_reuse_interval_ms": distribution(reuse_intervals),
        "notes": [
            "Observed repetition across prior requests, not measured cache hits.",
            "Context-chained full blocks only; partial/unhashed tokens never reused.",
            "Request gap is not unique-block stack/reuse distance.",
            "Global unlimited historical presence is a structural reference, not timing-feasible cache performance.",
        ],
    }


@dataclass(frozen=True)
class CacheConfig:
    prefill_capacity_bytes: int
    decode_capacity_bytes: int
    transfer_latency_ns: int
    transfer_bandwidth_bps: int
    decode_fixed_ns: int
    decode_ns_per_output_token: int

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _integer(name, value, 1 if name == "transfer_bandwidth_bps" else 0)


def read_cache_config(path: str | Path) -> CacheConfig:
    data = _json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != set(CacheConfig.__dataclass_fields__):
        raise ValueError("missing required or unknown cache configuration fields")
    return CacheConfig(**data)


class PrefixCache:
    """LRU of complete reusable blocks. Pins protect hits until request release.

    Active private KV buffers are external, not charged to this reusable pool.
    Refused admission never invalidates a request's private working copy.
    """

    def __init__(self, capacity_bytes: int, block_bytes: int):
        _integer("capacity_bytes", capacity_bytes)
        _integer("block_bytes", block_bytes, 1)
        self.capacity_bytes = capacity_bytes
        self.block_bytes = block_bytes
        self.entries: OrderedDict[str, int] = OrderedDict()
        self.peak_bytes = 0
        self.evictions = 0
        self.admission_failures = 0
        self.inserted_blocks = 0

    @property
    def used_bytes(self) -> int:
        return len(self.entries) * self.block_bytes

    def acquire_prefix(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        hits = []
        for key in keys:
            if key not in self.entries:
                break
            self.entries[key] += 1
            self.entries.move_to_end(key)
            hits.append(key)
        return tuple(hits)

    def release(self, keys: tuple[str, ...]) -> None:
        for key in keys:
            if self.entries.get(key, 0) <= 0:
                raise ValueError("release without matching pinned cache entry")
            self.entries[key] -= 1

    def retain(self, keys: tuple[str, ...]) -> None:
        for key in keys:
            if key in self.entries:
                self.entries.move_to_end(key)
                continue
            if self.block_bytes > self.capacity_bytes:
                self.admission_failures += 1
                continue
            if self.used_bytes + self.block_bytes > self.capacity_bytes:
                victim = next((key for key, pins in self.entries.items() if pins == 0), None)
                if victim is None:
                    self.admission_failures += 1
                    continue
                del self.entries[victim]
                self.evictions += 1
            self.entries[key] = 0
            self.inserted_blocks += 1
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)

    def summary(self) -> dict:
        return {
            "capacity_bytes": self.capacity_bytes, "block_bytes": self.block_bytes,
            "resident_bytes": self.used_bytes, "peak_resident_bytes": self.peak_bytes,
            "resident_blocks": len(self.entries), "inserted_blocks": self.inserted_blocks,
            "evicted_blocks": self.evictions, "admission_failures": self.admission_failures,
            "pinned_blocks": sum(pins > 0 for pins in self.entries.values()),
        }

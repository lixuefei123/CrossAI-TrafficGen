"""Deterministic Mooncake FAST'25 request-to-KV workload modeling."""

from dataclasses import MISSING, asdict, dataclass, fields
from decimal import Decimal, InvalidOperation
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .transactions import Transaction, validate_workload
from .placement import POLICIES, choose_nodes


def _integer(name: str, value: Any, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _json(text: str) -> Any:
    return json.loads(text, parse_float=Decimal, parse_constant=_reject_constant)


@dataclass(frozen=True)
class KVModel:
    name: str
    layers: int
    kv_heads: int
    head_dim: int
    bytes_per_element: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("model name must be non-empty")
        for name in ("layers", "kv_heads", "head_dim", "bytes_per_element"):
            _integer(name, getattr(self, name), 1)

    @property
    def bytes_per_token(self) -> int:
        return self.layers * 2 * self.kv_heads * self.head_dim * self.bytes_per_element


@dataclass(frozen=True)
class InferenceConfig:
    model: KVModel
    prefill_nodes: tuple[int, ...]
    decode_nodes: tuple[int, ...]
    qps_per_pair: int
    prefill_fixed_ns: int
    prefill_ns_per_token: int
    arrival_time_scale: str = "1"
    normalize_start: bool = True
    placement_policy: str = "round_robin"
    placement_seed: int = 0
    affinity_blocks: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.model, KVModel):
            raise ValueError("model must be a KVModel")
        for name in ("prefill_nodes", "decode_nodes"):
            nodes = getattr(self, name)
            if not isinstance(nodes, tuple) or not nodes:
                raise ValueError(f"{name} must be a non-empty tuple")
            for node in nodes:
                _integer(name, node)
            if len(set(nodes)) != len(nodes):
                raise ValueError(f"duplicate {name}")
        if set(self.prefill_nodes) & set(self.decode_nodes):
            raise ValueError("prefill and decode node sets must be disjoint")
        _integer("qps_per_pair", self.qps_per_pair, 1)
        _integer("prefill_fixed_ns", self.prefill_fixed_ns)
        _integer("prefill_ns_per_token", self.prefill_ns_per_token)
        if self.placement_policy not in POLICIES:
            raise ValueError(f"placement_policy must be one of {POLICIES}")
        _integer("placement_seed", self.placement_seed)
        _integer("affinity_blocks", self.affinity_blocks, 1)
        if not isinstance(self.normalize_start, bool):
            raise ValueError("normalize_start must be boolean")
        if not isinstance(self.arrival_time_scale, str):
            raise ValueError("arrival_time_scale must be a decimal string")
        try:
            scale = Decimal(self.arrival_time_scale)
        except InvalidOperation as error:
            raise ValueError("invalid arrival_time_scale") from error
        if not scale.is_finite() or scale <= 0:
            raise ValueError("arrival_time_scale must be finite and positive")


def read_config(path: str | Path) -> InferenceConfig:
    record = _json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("config must be an object")
    allowed = {entry.name for entry in fields(InferenceConfig)}
    required = {entry.name for entry in fields(InferenceConfig) if entry.default is MISSING and entry.default_factory is MISSING}
    if required - record.keys() or record.keys() - allowed:
        raise ValueError("missing required or unknown configuration fields")
    model = record["model"]
    if not isinstance(model, dict) or set(model) != {entry.name for entry in fields(KVModel)}:
        raise ValueError("invalid model fields")
    record["model"] = KVModel(**model)
    for name in ("prefill_nodes", "decode_nodes"):
        if not isinstance(record[name], list):
            raise ValueError(f"{name} must be an array")
        record[name] = tuple(record[name])
    return InferenceConfig(**record)


@dataclass(frozen=True)
class MooncakeRequest:
    source_line: int
    timestamp_ms: Decimal
    input_length: int
    output_length: int
    hash_ids: tuple[int, ...]


def read_requests(path: str | Path, limit: int | None = None) -> list[MooncakeRequest]:
    if limit is not None:
        _integer("limit", limit, 1)
    requests = []
    previous = Decimal(-1)
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                record = _json(line)
                required = {"timestamp", "input_length", "output_length", "hash_ids"}
                if not isinstance(record, dict) or set(record) != required:
                    raise ValueError("expected timestamp, input_length, output_length, hash_ids only")
                timestamp = record["timestamp"]
                if isinstance(timestamp, bool) or not isinstance(timestamp, (int, Decimal)):
                    raise ValueError("timestamp must be a number")
                timestamp = Decimal(timestamp)
                if not timestamp.is_finite() or timestamp < 0 or timestamp < previous:
                    raise ValueError("timestamps must be finite, nonnegative and nondecreasing")
                previous = timestamp
                prompt = _integer("input_length", record["input_length"], 1)
                output = _integer("output_length", record["output_length"])
                hashes = record["hash_ids"]
                if not isinstance(hashes, list):
                    raise ValueError("hash_ids must be an array")
                for value in hashes:
                    _integer("hash_id", value)
                requests.append(MooncakeRequest(number, timestamp, prompt, output, tuple(hashes)))
            except (ValueError, TypeError) as error:
                raise ValueError(f"trace line {number}: {error}") from error
            if limit is not None and len(requests) == limit:
                break
    if not requests:
        raise ValueError("trace contains no requests")
    return requests


def generate_workload(
    path: str | Path, config: InferenceConfig, limit: int | None = None
) -> tuple[list[Transaction], list[dict[str, Any]], dict[str, Any]]:
    """Model serial FIFO prefill per worker and full, uncompressed KV transfer.

    Decode capacity and network feedback do not influence this open-loop model.
    Seeded placement is optional; no cache reuse, TP sharding or output-token
    traffic is implied by this baseline generator.
    """
    requests = read_requests(path, limit)
    origin = requests[0].timestamp_ms if config.normalize_start else Decimal(0)
    scale = Decimal(config.arrival_time_scale)
    available = {node: 0 for node in config.prefill_nodes}
    pair_counts: dict[tuple[int, int], int] = {}
    transactions = []
    records = []
    rng = random.Random(config.placement_seed)
    for index, request in enumerate(requests):
        # Decimal avoids binary floating-point error; floor to integer ns.
        arrival = int((request.timestamp_ms - origin) * 1_000_000 * scale)
        src, dst = choose_nodes(request, index, config, available, arrival, rng)
        start = max(arrival, available[src])
        ready = start + config.prefill_fixed_ns + request.input_length * config.prefill_ns_per_token
        available[src] = ready
        pair = (src, dst)
        ordinal = pair_counts.get(pair, 0)
        pair_counts[pair] = ordinal + 1
        slot = ordinal % config.qps_per_pair
        request_id = f"request-{request.source_line:08d}"
        transactions.append(Transaction(
            transaction_id=f"{request_id}-kv", src=src, dst=dst,
            qp_id=f"qp-{src}-{dst}-{slot}",
            size_bytes=request.input_length * config.model.bytes_per_token,
            release_time_ns=ready, request_id=request_id,
            metadata={"workload_family": "inference", "phase": "kv_transfer",
                      "size_basis": "modeled_full_kv", "model": config.model.name,
                      "input_length": request.input_length, "output_length": request.output_length,
                      "source_line": request.source_line, "arrival_time_ns": arrival,
                      "prefill_start_ns": start},
        ))
        records.append({
            "request_id": request_id, "source_line": request.source_line,
            "timestamp_ms": str(request.timestamp_ms), "arrival_time_ns": arrival,
            "input_length": request.input_length, "output_length": request.output_length,
            "hash_ids": list(request.hash_ids), "prefill_node": src, "decode_node": dst,
            "prefill_start_ns": start, "kv_ready_time_ns": ready,
        })
    manifest = {
        "schema_version": 1, "generator": "crossai-trafficgen/mooncake-v1",
        "source": {"name": Path(path).name,
                   "sha256": _sha256(path),
                   "format": "Mooncake FAST25 JSONL", "limit": limit},
        "config": asdict(config), "timestamp_origin_ms": str(origin),
        "kv_bytes_per_token": config.model.bytes_per_token,
        "summary": {"requests": len(records), "transactions": len(transactions),
                    "total_payload_bytes": sum(item.size_bytes for item in transactions),
                    "first_arrival_ns": records[0]["arrival_time_ns"],
                    "last_arrival_ns": records[-1]["arrival_time_ns"],
                    "last_kv_ready_ns": max(item.release_time_ns for item in transactions)},
        "assumptions": [
            "Modeled cross-domain P/D placement, not an observed network trace.",
            "Placement uses the configured policy and seed; no future requests or cache residency are consulted.",
            "Serial FIFO prefill per worker; fixed plus per-input-token service time is user supplied, not measured.",
            "Full BF16/other configured-width KV; no cache reuse, compression, replication or TP sharding.",
            "Open-loop decode placement: no decode capacity/backpressure or output-token transfers.",
            "Per-pair round-robin persistent QP pool; simulator enqueues by readiness, not file position.",
            "A local seeded PRNG is used only for uniform_random placement. Time scale multiplies arrival offsets; floor fractional ns.",
            "Hash IDs retained for provenance only; STORM priorities/backlog/grants computed at runtime.",
        ],
    }
    return validate_workload(transactions), records, manifest


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

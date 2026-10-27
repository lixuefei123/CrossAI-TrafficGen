"""Versioned logical-transaction interchange for workload/simulator integration."""

from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

MAX_NODE_ID = (1 << 32) - 1
MAX_PAYLOAD_BYTES = (1 << 64) - 1
MAX_TIME_NS = (1 << 63) - 1


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _string_keys(value) -> None:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("metadata object keys must be strings")
        for child in value.values():
            _string_keys(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _string_keys(child)


@dataclass(frozen=True, slots=True)
class Transaction:
    transaction_id: str
    src: int
    dst: int
    qp_id: str
    size_bytes: int
    release_time_ns: int
    dependencies: tuple[str, ...] = ()
    request_id: str | None = None
    job_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self) -> None:
        for name in ("transaction_id", "qp_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("src", "dst", "size_bytes", "release_time_ns", "schema_version"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.schema_version != 1:
            raise ValueError("unsupported schema_version")
        for name, maximum in (("src", MAX_NODE_ID), ("dst", MAX_NODE_ID),
                              ("size_bytes", MAX_PAYLOAD_BYTES), ("release_time_ns", MAX_TIME_NS)):
            if getattr(self, name) > maximum:
                raise ValueError(f"{name} exceeds v1 integer range")
        if self.src == self.dst or self.size_bytes == 0:
            raise ValueError("transactions require distinct endpoints and positive payload")
        if not isinstance(self.dependencies, tuple):
            raise TypeError("dependencies must be a tuple")
        if any(not isinstance(dep, str) or not dep.strip() for dep in self.dependencies):
            raise ValueError("dependencies must contain non-empty IDs")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("duplicate dependency")
        if self.transaction_id in self.dependencies:
            raise ValueError("self dependency")
        for name in ("request_id", "job_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be null or a non-empty string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        json.dumps(dict(self.metadata), allow_nan=False)
        _string_keys(self.metadata)


def validate_workload(transactions: Iterable[Transaction]) -> list[Transaction]:
    """Validate global IDs, directed QP bindings and an acyclic dependency graph."""
    items = list(transactions)
    by_id = {item.transaction_id: item for item in items}
    if len(by_id) != len(items):
        raise ValueError("duplicate transaction_id")
    bindings = {}
    followers: dict[str, list[str]] = {key: [] for key in by_id}
    pending = {}
    for item in items:
        pair = (item.src, item.dst)
        if bindings.setdefault(item.qp_id, pair) != pair:
            raise ValueError("qp_id must bind to one directed endpoint pair")
        pending[item.transaction_id] = len(item.dependencies)
        for dep in item.dependencies:
            if dep not in by_id:
                raise ValueError(f"unknown dependency: {dep}")
            followers[dep].append(item.transaction_id)
    ready = [key for key, count in pending.items() if count == 0]
    visited = 0
    while ready:
        key = ready.pop()
        visited += 1
        for child in followers[key]:
            pending[child] -= 1
            if pending[child] == 0:
                ready.append(child)
    if visited != len(items):
        raise ValueError("dependency cycle")
    return items


def write_transactions(path: str | Path, transactions: Iterable[Transaction]) -> None:
    items = validate_workload(transactions)
    # Serialize before opening, so invalid JSON metadata does not truncate a file.
    content = "".join(json.dumps(asdict(item), allow_nan=False, sort_keys=True) + "\n" for item in items)
    Path(path).write_text(content, encoding="utf-8")


def read_transactions(path: str | Path) -> list[Transaction]:
    items = []
    allowed = {entry.name for entry in fields(Transaction)}
    required = {"schema_version", "transaction_id", "src", "dst", "qp_id", "size_bytes", "release_time_ns"}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
            if not isinstance(record, dict):
                raise ValueError("record must be an object")
            if required - record.keys() or record.keys() - allowed:
                raise ValueError("missing required or unknown fields")
            dependencies = record.get("dependencies", [])
            if not isinstance(dependencies, list):
                raise TypeError("dependencies must be a JSON array")
            record["dependencies"] = tuple(dependencies)
            items.append(Transaction(**record))
        except (ValueError, TypeError) as error:
            raise ValueError(f"line {number}: {error}") from error
    return validate_workload(items)

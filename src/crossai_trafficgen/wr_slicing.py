"""Generic logical-transaction WR slicing and Schema-3 serialization.

This module is deliberately independent from the KV-migration ``wr_slicer``
module.  It accepts a logical transaction (the existing v1 ``Transaction`` or
an equivalent mapping/object), creates ordinary payload WR descriptors, and
keeps the logical transaction boundary intact.

Schema-3 is a producer-side interchange format.  It does not add scheduling
or dependency semantics: dependencies remain transaction IDs and all WRs
belong to their original transaction.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .transactions import (
    MAX_NODE_ID,
    MAX_PAYLOAD_BYTES,
    MAX_TIME_NS,
    _reject_constant,
    _string_keys,
    _unique_object,
)

MAX_UINT64 = MAX_PAYLOAD_BYTES
_NO_DEFAULT = object()
_MISSING = object()
_PROVENANCE_FIELDS = {
    "channel",
    "channel_id",
    "chunk",
    "chunk_id",
    "ring",
    "ring_round",
    "step",
    "flow_id",
    "parent_flow_ids",
    "collective_id",
}


def _value(record: Any, name: str, default: Any = _NO_DEFAULT):
    if isinstance(record, Mapping):
        if name in record:
            return record[name]
    elif hasattr(record, name):
        return getattr(record, name)
    if default is not _NO_DEFAULT:
        return default
    raise ValueError(f"logical transaction is missing {name}")


def _integer(name: str, value: Any, minimum: int = 0, maximum: int = MAX_UINT64) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if value > maximum:
        raise ValueError(f"{name} exceeds uint64 range" if maximum == MAX_UINT64 else f"{name} is out of range")
    return value


def _nonempty_string(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _dependencies(record: Any, transaction_id: str) -> tuple[str, ...]:
    value = _value(record, "dependencies", ())
    if not isinstance(value, (list, tuple)):
        raise TypeError("dependencies must be a list or tuple")
    result = tuple(_nonempty_string("dependency", dependency) for dependency in value)
    if len(set(result)) != len(result):
        raise ValueError(f"duplicate dependency in {transaction_id}")
    if transaction_id in result:
        raise ValueError(f"self dependency in {transaction_id}")
    return result


def _metadata(record: Any) -> dict[str, Any]:
    value = _value(record, "metadata", {})
    if not isinstance(value, Mapping):
        raise TypeError("metadata must be a mapping")
    result = dict(value)
    _string_keys(result)
    # SimCCL provenance is not a scheduler input.  If a source record exposes
    # one of these fields, keep it under metadata rather than dropping it or
    # turning it into an extra dependency edge.
    for name in _PROVENANCE_FIELDS:
        source = _value(record, name, _MISSING)
        if source is not _MISSING and name not in result:
            result[name] = source
    json.dumps(result, allow_nan=False)
    return result


@dataclass(frozen=True, slots=True)
class Schema3WorkRequest:
    """A generic payload WR; it contains no KV-migration-specific SGE fields."""

    wr_id: str
    transaction_id: str
    transaction_byte_offset: int
    unique_payload_bytes: int

    def __post_init__(self) -> None:
        _nonempty_string("wr_id", self.wr_id)
        _nonempty_string("transaction_id", self.transaction_id)
        _integer("transaction_byte_offset", self.transaction_byte_offset)
        _integer("unique_payload_bytes", self.unique_payload_bytes, 1)
        if self.transaction_byte_offset + self.unique_payload_bytes > MAX_UINT64:
            raise ValueError("WR byte interval overflows uint64")


@dataclass(frozen=True, slots=True)
class Schema3Transaction:
    """A logical transaction plus its generic, ordered WR list."""

    transaction_id: str
    src: int
    dst: int
    qp_id: str
    size_bytes: int
    release_time_ns: int
    dependencies: tuple[str, ...] = ()
    wr_list: tuple[Schema3WorkRequest, ...] = ()
    request_id: str | None = None
    job_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = 3

    def __post_init__(self) -> None:
        _nonempty_string("transaction_id", self.transaction_id)
        _nonempty_string("qp_id", self.qp_id)
        _integer("src", self.src, 0, MAX_NODE_ID)
        _integer("dst", self.dst, 0, MAX_NODE_ID)
        if self.src == self.dst:
            raise ValueError("transaction endpoints must differ")
        _integer("size_bytes", self.size_bytes, 1)
        _integer("release_time_ns", self.release_time_ns, 0, MAX_TIME_NS)
        if self.schema_version != 3:
            raise ValueError("Schema3Transaction requires schema_version=3")
        if not isinstance(self.dependencies, tuple):
            raise TypeError("dependencies must be a tuple")
        if any(not isinstance(dependency, str) or not dependency.strip() for dependency in self.dependencies):
            raise ValueError("dependencies must contain non-empty IDs")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("duplicate dependency")
        if self.transaction_id in self.dependencies:
            raise ValueError("self dependency")
        if self.request_id is not None:
            _nonempty_string("request_id", self.request_id)
        if self.job_id is not None:
            _nonempty_string("job_id", self.job_id)
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        _string_keys(self.metadata)
        json.dumps(dict(self.metadata), allow_nan=False)
        validate_schema3_transaction(self)

    def to_record(self) -> dict[str, Any]:
        record = {
            "schema_version": 3,
            "transaction_id": self.transaction_id,
            "src": self.src,
            "dst": self.dst,
            "qp_id": self.qp_id,
            "size_bytes": self.size_bytes,
            "release_time_ns": self.release_time_ns,
            "dependencies": list(self.dependencies),
            "wr_list": [asdict(wr) for wr in self.wr_list],
            "request_id": self.request_id,
            "job_id": self.job_id,
            "metadata": dict(self.metadata),
        }
        return record


def _make_wr(transaction_id: str, offset: int, length: int, index: int,
             wr_id_factory: Callable[[str, int], str] | None) -> Schema3WorkRequest:
    wr_id = wr_id_factory(transaction_id, index) if wr_id_factory else f"{transaction_id}:wr:{index}"
    return Schema3WorkRequest(wr_id, transaction_id, offset, length)


def slice_logical_transaction(
    transaction: Any,
    *,
    max_wr_bytes: int | None,
    slicing_enabled: bool = True,
    wr_id_factory: Callable[[str, int], str] | None = None,
) -> Schema3Transaction:
    """Convert one logical transaction to Schema-3 with exact WR coverage.

    ``transaction`` is read-only.  A pre-existing non-empty ``wr_list`` is
    rejected so the layer cannot silently slice an already-expanded workload.
    With slicing disabled, exactly one WR covering the whole transaction is
    emitted; no transaction field or dependency is changed.
    """
    if not isinstance(slicing_enabled, bool):
        raise TypeError("slicing_enabled must be a bool")
    if max_wr_bytes is not None:
        _integer("max_wr_bytes", max_wr_bytes, 1)
    if wr_id_factory is not None and not callable(wr_id_factory):
        raise TypeError("wr_id_factory must be callable")
    existing_wrs = _value(transaction, "wr_list", ())
    if existing_wrs:
        raise ValueError("logical transaction already has WRs")

    transaction_id = _nonempty_string("transaction_id", _value(transaction, "transaction_id"))
    src = _integer("src", _value(transaction, "src"), 0, MAX_NODE_ID)
    dst = _integer("dst", _value(transaction, "dst"), 0, MAX_NODE_ID)
    if src == dst:
        raise ValueError("transaction endpoints must differ")
    qp_id = _nonempty_string("qp_id", _value(transaction, "qp_id"))
    size_bytes = _integer("size_bytes", _value(transaction, "size_bytes"), 1)
    release_time_ns = _integer("release_time_ns", _value(transaction, "release_time_ns"), 0, MAX_TIME_NS)
    dependencies = _dependencies(transaction, transaction_id)
    request_id = _value(transaction, "request_id", None)
    job_id = _value(transaction, "job_id", None)
    metadata = _metadata(transaction)
    if not slicing_enabled:
        lengths = (size_bytes,)
    else:
        if max_wr_bytes is None:
            raise ValueError("max_wr_bytes is required when slicing is enabled")
        count, remainder = divmod(size_bytes, max_wr_bytes)
        lengths = (max_wr_bytes,) * count + ((remainder,) if remainder else ())

    wrs = []
    offset = 0
    for index, length in enumerate(lengths):
        wrs.append(_make_wr(transaction_id, offset, length, index, wr_id_factory))
        offset += length
    if offset != size_bytes or not wrs:
        raise ValueError("WR coverage does not equal transaction size")
    return Schema3Transaction(
        transaction_id, src, dst, qp_id, size_bytes, release_time_ns,
        dependencies, tuple(wrs), request_id, job_id, metadata,
    )


def validate_schema3_transaction(transaction: Schema3Transaction) -> None:
    if not isinstance(transaction.wr_list, tuple) or not transaction.wr_list:
        raise ValueError("Schema-3 transaction requires a non-empty wr_list")
    cursor = 0
    ids = set()
    total = 0
    for wr in transaction.wr_list:
        if not isinstance(wr, Schema3WorkRequest):
            raise TypeError("wr_list must contain Schema3WorkRequest values")
        if wr.transaction_id != transaction.transaction_id:
            raise ValueError("WR belongs to a different transaction")
        if wr.wr_id in ids:
            raise ValueError("duplicate WR ID in transaction")
        ids.add(wr.wr_id)
        if wr.transaction_byte_offset != cursor:
            raise ValueError("WR offsets contain a gap or overlap")
        cursor += wr.unique_payload_bytes
        total += wr.unique_payload_bytes
    if total != transaction.size_bytes or cursor != transaction.size_bytes:
        raise ValueError("WR byte sum differs from transaction size")


def validate_schema3_workload(transactions: Iterable[Schema3Transaction]) -> list[Schema3Transaction]:
    """Validate global transaction IDs, QP bindings, WR IDs and DAG edges."""
    items = list(transactions)
    by_id = {}
    qp_bindings = {}
    wr_ids = set()
    followers: dict[str, list[str]] = {}
    pending = {}
    for transaction in items:
        validate_schema3_transaction(transaction)
        if transaction.transaction_id in by_id:
            raise ValueError("duplicate transaction_id")
        by_id[transaction.transaction_id] = transaction
        followers[transaction.transaction_id] = []
        pending[transaction.transaction_id] = len(transaction.dependencies)
        binding = (transaction.src, transaction.dst)
        if transaction.qp_id in qp_bindings and qp_bindings[transaction.qp_id] != binding:
            raise ValueError("qp_id must bind to one directed endpoint pair")
        qp_bindings[transaction.qp_id] = binding
        for wr in transaction.wr_list:
            if wr.wr_id in wr_ids:
                raise ValueError("WR IDs must be globally unique")
            wr_ids.add(wr.wr_id)
        for dependency in transaction.dependencies:
            if dependency not in by_id:
                # Forward references are allowed, just as Schema-1.
                continue
            followers[dependency].append(transaction.transaction_id)
    for transaction in items:
        for dependency in transaction.dependencies:
            if dependency not in by_id:
                raise ValueError(f"unknown dependency: {dependency}")
            if transaction.transaction_id not in followers[dependency]:
                followers[dependency].append(transaction.transaction_id)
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


def slice_logical_transactions(
    transactions: Iterable[Any],
    *,
    max_wr_bytes: int | None,
    slicing_enabled: bool = True,
    wr_id_factory: Callable[[str, int], str] | None = None,
) -> list[Schema3Transaction]:
    source = list(transactions)
    source_ids = [_nonempty_string("transaction_id", _value(item, "transaction_id")) for item in source]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("duplicate transaction_id")
    result = [slice_logical_transaction(item, max_wr_bytes=max_wr_bytes,
                                         slicing_enabled=slicing_enabled,
                                         wr_id_factory=wr_id_factory) for item in source]
    return validate_schema3_workload(result)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def schema3_manifest(transactions: Iterable[Schema3Transaction], *, max_wr_bytes: int | None,
                     slicing_enabled: bool, input_sha256: str | None = None,
                     output_sha256: str | None = None) -> dict[str, Any]:
    items = validate_schema3_workload(transactions)
    return {
        "schema_version": 3,
        "max_wr_bytes": max_wr_bytes,
        "transaction_count": len(items),
        "total_wr_count": sum(len(item.wr_list) for item in items),
        "total_payload_bytes": sum(item.size_bytes for item in items),
        "wr_count_per_transaction": {item.transaction_id: len(item.wr_list) for item in items},
        "slicing_enabled": slicing_enabled,
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
    }


def write_schema3_jsonl(path: str | Path, transactions: Iterable[Any], *, max_wr_bytes: int | None,
                        slicing_enabled: bool = True, input_sha256: str | None = None,
                        manifest_path: str | Path | None = None,
                        wr_id_factory: Callable[[str, int], str] | None = None) -> dict[str, Any]:
    items = slice_logical_transactions(transactions, max_wr_bytes=max_wr_bytes,
                                        slicing_enabled=slicing_enabled,
                                        wr_id_factory=wr_id_factory)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(item.to_record(), sort_keys=True, allow_nan=False) + "\n" for item in items)
    output.write_text(content, encoding="utf-8")
    manifest = schema3_manifest(items, max_wr_bytes=max_wr_bytes,
                                slicing_enabled=slicing_enabled,
                                input_sha256=input_sha256,
                                output_sha256=_sha256(output))
    if manifest_path is not None:
        manifest_file = Path(manifest_path)
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                 encoding="utf-8")
    return manifest


def read_schema3_jsonl(path: str | Path) -> list[Schema3Transaction]:
    """Read strict Schema-3 JSONL for round-trip and integration validation."""
    items = []
    expected = {"schema_version", "transaction_id", "src", "dst", "qp_id", "size_bytes",
                "release_time_ns", "dependencies", "wr_list", "request_id", "job_id", "metadata"}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
            if not isinstance(record, dict) or set(record) != expected:
                raise ValueError("missing or unknown Schema-3 fields")
            if record["schema_version"] != 3 or not isinstance(record["wr_list"], list):
                raise ValueError("unsupported Schema-3 record")
            wrs = []
            for wr in record["wr_list"]:
                if not isinstance(wr, dict) or set(wr) != {"wr_id", "transaction_id",
                                                           "transaction_byte_offset", "unique_payload_bytes"}:
                    raise ValueError("invalid Schema-3 WR fields")
                wrs.append(Schema3WorkRequest(**wr))
            record["dependencies"] = tuple(record["dependencies"])
            record["wr_list"] = tuple(wrs)
            items.append(Schema3Transaction(**record))
        except (ValueError, TypeError) as error:
            raise ValueError(f"line {number}: {error}") from error
    return validate_schema3_workload(items)

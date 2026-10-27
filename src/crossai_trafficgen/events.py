"""Common normalized event model used by workload adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class TrafficEvent:
    """A single directed traffic event.

    timestamp_ns is measured in nanoseconds and size_bytes in bytes.
    event_type is workload-specific; metadata preserves trace-specific fields
    and documents assumptions used to derive this event.
    """

    timestamp_ns: int
    src: str
    dst: str
    size_bytes: int
    event_type: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int):
            raise TypeError("timestamp_ns must be an integer")
        if self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")
        for name in ("src", "dst", "event_type"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")


def event_to_dict(event: TrafficEvent) -> dict[str, Any]:
    """Convert an event to a JSON-compatible dictionary."""
    result = asdict(event)
    result["metadata"] = dict(event.metadata)
    return result


def event_from_dict(record: Mapping[str, Any]) -> TrafficEvent:
    """Parse an event dictionary, rejecting missing or unexpected fields."""
    expected = {"timestamp_ns", "src", "dst", "size_bytes", "event_type", "metadata"}
    missing = expected - record.keys()
    unexpected = record.keys() - expected
    if missing:
        raise ValueError(f"missing event fields: {', '.join(sorted(missing))}")
    if unexpected:
        raise ValueError(f"unexpected event fields: {', '.join(sorted(unexpected))}")
    return TrafficEvent(
        timestamp_ns=record["timestamp_ns"],
        src=record["src"],
        dst=record["dst"],
        size_bytes=record["size_bytes"],
        event_type=record["event_type"],
        metadata=record["metadata"],
    )

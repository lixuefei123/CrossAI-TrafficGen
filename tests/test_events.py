import pytest

from crossai_trafficgen import TrafficEvent, event_from_dict, event_to_dict


def test_event_round_trip():
    event = TrafficEvent(
        timestamp_ns=1250,
        src="worker-a",
        dst="worker-b",
        size_bytes=4096,
        event_type="kv_transfer",
        metadata={"request_id": "req-1", "size_basis": "estimated"},
    )

    assert event_from_dict(event_to_dict(event)) == event


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("timestamp_ns", -1, ValueError),
        ("timestamp_ns", 1.5, TypeError),
        ("size_bytes", -1, ValueError),
        ("size_bytes", True, TypeError),
        ("src", "", ValueError),
        ("dst", "   ", ValueError),
        ("event_type", "", ValueError),
        ("metadata", [], TypeError),
    ],
)
def test_event_validation(field, value, error):
    values = {
        "timestamp_ns": 0,
        "src": "a",
        "dst": "b",
        "size_bytes": 1,
        "event_type": "flow",
        "metadata": {},
    }
    values[field] = value

    with pytest.raises(error):
        TrafficEvent(**values)


def test_parser_rejects_missing_fields():
    with pytest.raises(ValueError, match="missing event fields"):
        event_from_dict({"timestamp_ns": 0})

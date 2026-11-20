"""Application dependencies and logical submission, independent of QP scheduling."""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable

from .transactions import Transaction, validate_workload


class FlowState(str, Enum):
    WAITING = "WAITING"
    READY = "READY"
    IN_FLIGHT = "IN_FLIGHT"
    COMPLETED = "COMPLETED"


@dataclass(frozen=True, slots=True)
class QPSubmission:
    """Transport-facing payload. One submission represents one logical group."""

    transaction_id: str
    qp_id: str
    src: int
    dst: int
    size_bytes: int


class FlowDAG:
    """Run on the adapter's serialized event loop.

    Enqueue callbacks must only admit the group to a QP. They must return a bool
    and must not reenter the runtime. A False result or exception means no
    admission took place and the caller can retry. Complete from the receiver's
    logical payload completion event, after all unique bytes are available.
    """

    def __init__(self, transactions: Iterable[Transaction]):
        items = validate_workload(transactions)
        self._admitting = False
        self._transactions = {item.transaction_id: item for item in items}
        self._children: dict[str, list[str]] = {key: [] for key in self._transactions}
        self._remaining = {item.transaction_id: len(item.dependencies) for item in items}
        self._states = {
            key: FlowState.WAITING if count else FlowState.READY
            for key, count in self._remaining.items()
        }
        self._ready = dict.fromkeys(key for key, count in self._remaining.items() if count == 0)
        for item in items:
            for parent in item.dependencies:
                self._children[parent].append(item.transaction_id)

    def state(self, transaction_id: str) -> FlowState:
        return self._states[transaction_id]

    def children(self, transaction_id: str) -> tuple[str, ...]:
        return tuple(self._children[transaction_id])

    def ready(self, now_ns: int) -> tuple[str, ...]:
        """List dependency-ready transactions whose invocation has been released."""
        return tuple(key for key in self._ready if self._transactions[key].release_time_ns <= now_ns)

    def submit(self, transaction_id: str, now_ns: int, enqueue: Callable[[QPSubmission], bool]) -> bool:
        if self._admitting:
            raise ValueError("enqueue callback must not reenter FlowDAG")
        item = self._transactions[transaction_id]
        if self.state(transaction_id) != FlowState.READY or now_ns < item.release_time_ns:
            raise ValueError("transaction is not ready for submission")
        submission = QPSubmission(item.transaction_id, item.qp_id, item.src, item.dst, item.size_bytes)
        self._admitting = True
        try:
            accepted = enqueue(submission)
        finally:
            self._admitting = False
        if type(accepted) is not bool:
            raise TypeError("enqueue callback must return a bool")
        if not accepted:
            return False
        self._states[transaction_id] = FlowState.IN_FLIGHT
        del self._ready[transaction_id]
        return True

    def receiver_completed(self, transaction_id: str, *, unique_received_bytes: int) -> tuple[str, ...]:
        """Consume one terminal receiver event and return newly dependency-ready IDs."""
        if self._admitting:
            raise ValueError("enqueue callback must not reenter FlowDAG")
        item = self._transactions[transaction_id]
        if self.state(transaction_id) != FlowState.IN_FLIGHT:
            raise ValueError("receiver completion requires an in-flight transaction")
        if type(unique_received_bytes) is not int or unique_received_bytes != item.size_bytes:
            raise ValueError("receiver completion must cover the full unique payload")
        self._states[transaction_id] = FlowState.COMPLETED
        released = []
        for child in self._children[transaction_id]:
            self._remaining[child] -= 1
            if self._remaining[child] == 0:
                self._states[child] = FlowState.READY
                self._ready[child] = None
                released.append(child)
        return tuple(released)

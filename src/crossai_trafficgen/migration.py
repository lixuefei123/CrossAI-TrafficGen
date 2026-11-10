"""One migration task per request/source/destination; one transaction per task."""

from dataclasses import dataclass, field
import hashlib
import json

from .kv_blocks import KVBlock, PrefixLookup, nonempty, validate_block_sequence
from .mooncake import _integer
from .transactions import MAX_NODE_ID, MAX_PAYLOAD_BYTES, MAX_TIME_NS


def task_id_for(request_id, source_domain, destination_domain):
    payload = json.dumps([request_id, source_domain, destination_domain], ensure_ascii=True, separators=(",", ":"))
    return "migration-" + hashlib.sha256(payload.encode()).hexdigest()


def transaction_id_for(task_id):
    return "storm-" + hashlib.sha256(task_id.encode()).hexdigest()


@dataclass(frozen=True)
class MigrationTask:
    migration_task_id: str
    request_id: str
    source_domain: str
    destination_domain: str
    miss_blocks: tuple[KVBlock, ...]
    total_migration_bytes: int

    def __post_init__(self):
        for name in ("request_id", "source_domain", "destination_domain"):
            nonempty(name, getattr(self, name))
        if self.source_domain == self.destination_domain:
            raise ValueError("migration requires distinct domains")
        if self.migration_task_id != task_id_for(self.request_id, self.source_domain, self.destination_domain):
            raise ValueError("migration_task_id does not match task identity")
        if not isinstance(self.miss_blocks, tuple) or not self.miss_blocks:
            raise ValueError("migration task must contain nonempty miss blocks")
        validate_block_sequence(self.miss_blocks, self.request_id)
        _integer("total_migration_bytes", self.total_migration_bytes, 1)
        if self.total_migration_bytes > MAX_PAYLOAD_BYTES or sum(b.size_bytes for b in self.miss_blocks) != self.total_migration_bytes:
            raise ValueError("miss block byte sum differs from migration size or overflows")


class MigrationTaskBuilder:
    def __init__(self):
        self._decisions = {}

    def build(self, request_id, source_domain, destination_domain, miss_blocks, *, lookup: PrefixLookup):
        """A lookup witness is mandatory: never trust an arbitrary list as misses."""
        if not isinstance(lookup, PrefixLookup):
            raise ValueError("task building requires a destination PrefixLookup")
        lookup.__post_init__()
        identity = (request_id, source_domain, destination_domain)
        if identity != (lookup.request_id, lookup.source_domain, lookup.destination_domain):
            raise ValueError("task identity differs from destination lookup")
        blocks = tuple(miss_blocks)
        if blocks != lookup.miss_blocks:
            raise ValueError("task must contain exactly lookup misses; hit inclusion or omission")
        if identity in self._decisions:
            previous = self._decisions[identity]
            if (previous.miss_blocks if previous else ()) != blocks:
                raise ValueError("one request/domain identity cannot create a second migration task")
            return previous
        task = MigrationTask(task_id_for(*identity), *identity, blocks, sum(b.size_bytes for b in blocks)) if blocks else None
        self._decisions[identity] = task
        return task


@dataclass
class StormLogicalTransaction:
    transaction_id: str
    migration_task_id: str
    request_id: str
    source_domain: str
    destination_domain: str
    total_bytes: int
    miss_blocks: tuple[KVBlock, ...]
    src: int
    dst: int
    qp_id: str
    release_time_ns: int
    wr_list: tuple = ()
    remaining_bytes: int = field(init=False)
    _completed_ranges: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.remaining_bytes = self.total_bytes
        nonempty("qp_id", self.qp_id)
        for name, maximum in (("src", MAX_NODE_ID), ("dst", MAX_NODE_ID), ("release_time_ns", MAX_TIME_NS)):
            _integer(name, getattr(self, name))
            if getattr(self, name) > maximum:
                raise ValueError(f"{name} out of range")
        if self.src == self.dst:
            raise ValueError("transaction endpoints must differ")
        MigrationTask(self.migration_task_id, self.request_id, self.source_domain,
                      self.destination_domain, self.miss_blocks, self.total_bytes)
        if self.transaction_id != transaction_id_for(self.migration_task_id):
            raise ValueError("transaction_id does not match migration task")

    def complete_wr(self, wr_id, *, offset=0, length=None):
        """Credit the union of completed WR byte ranges, idempotently.

        Full WR completion is complete_wr(id); partial/duplicate callbacks use
        WR-local offset/length. Retransmission never credits the same byte twice.
        This is completed-WR remaining, not STORM's first-TX remaining counter.
        """
        wr = next((wr for wr in self.wr_list if wr.wr_id == wr_id), None)
        if wr is None:
            raise ValueError("unknown WR completion")
        _integer("offset", offset)
        length = wr.unique_payload_bytes - offset if length is None else length
        _integer("length", length)
        if offset + length > wr.unique_payload_bytes:
            raise ValueError("WR completion range exceeds payload")
        if not length:
            return 0
        previous = self._completed_ranges.get(wr_id, [])
        before = sum(end - start for start, end in previous)
        merged = []
        for start, end in sorted(previous + [(offset, offset + length)]):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        credited = sum(end - start for start, end in merged) - before
        self._completed_ranges[wr_id] = merged
        self.remaining_bytes -= credited
        return credited


class TransactionBuilder:
    def __init__(self):
        self._transactions = {}

    def build(self, task: MigrationTask, *, src, dst, qp_id, release_time_ns):
        if not isinstance(task, MigrationTask):
            raise ValueError("TransactionBuilder requires a nonempty MigrationTask")
        task.__post_init__()
        if task.migration_task_id in self._transactions:
            transaction = self._transactions[task.migration_task_id]
            if (transaction.request_id, transaction.source_domain, transaction.destination_domain,
                transaction.miss_blocks, transaction.total_bytes, transaction.src, transaction.dst,
                transaction.qp_id, transaction.release_time_ns) != (
                task.request_id, task.source_domain, task.destination_domain, task.miss_blocks,
                task.total_migration_bytes, src, dst, qp_id, release_time_ns):
                raise ValueError("task already maps to a different transaction")
            return transaction
        transaction = StormLogicalTransaction(transaction_id_for(task.migration_task_id), task.migration_task_id,
                                               task.request_id, task.source_domain, task.destination_domain,
                                               task.total_migration_bytes, task.miss_blocks, src, dst, qp_id, release_time_ns)
        self._transactions[task.migration_task_id] = transaction
        return transaction

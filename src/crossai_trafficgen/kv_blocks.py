"""Block-level destination lookup for migration v2 (independent of frozen v1)."""

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json

from .mooncake import KVModel, MooncakeRequest, _integer
from .transactions import MAX_PAYLOAD_BYTES


def nonempty(name, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class KVBlock:
    block_id: str
    request_id: str
    block_index: int
    token_start: int
    token_end: int
    size_bytes: int
    cache_key: str | None
    hash_id: int | None

    def __post_init__(self):
        nonempty("block_id", self.block_id)
        nonempty("request_id", self.request_id)
        for name in ("block_index", "token_start", "token_end", "size_bytes"):
            _integer(name, getattr(self, name), 1 if name == "size_bytes" else 0)
        if self.token_end <= self.token_start or self.size_bytes > MAX_PAYLOAD_BYTES:
            raise ValueError("invalid block token range or byte size")
        if self.cache_key is not None:
            nonempty("cache_key", self.cache_key)
        if self.hash_id is not None:
            _integer("hash_id", self.hash_id)


def make_blocks(request: MooncakeRequest, model: KVModel, request_id: str) -> tuple[KVBlock, ...]:
    nonempty("request_id", request_id)
    _integer("input_length", request.input_length, 1)
    if request.input_length * model.bytes_per_token > MAX_PAYLOAD_BYTES:
        raise ValueError("request KV payload exceeds uint64 before block construction")
    namespace = json.dumps(asdict(model), sort_keys=True).encode()
    parent = hashlib.sha256(b"crossai-kv-v2:" + namespace).digest()
    blocks = []
    for index, start in enumerate(range(0, request.input_length, 512)):
        end = min(start + 512, request.input_length)
        hash_id = request.hash_ids[index] if index < len(request.hash_ids) else None
        key = None
        if hash_id is not None and end - start == 512:
            parent = hashlib.sha256(parent + b":" + str(hash_id).encode("ascii")).digest()
            key = parent.hex()
        # Partial/unhashed blocks have no verified reusable identity. They still
        # have exact sizes and always migrate; a partial hash is not sufficient
        # evidence for reuse of an arbitrary shorter token range.
        blocks.append(KVBlock(f"{request_id}:block:{index}", request_id, index,
                              start, end, (end - start) * model.bytes_per_token, key, hash_id))
    return tuple(blocks)


def validate_block_sequence(blocks, request_id):
    ids = set()
    previous_end = -1
    previous_index = -1
    for block in blocks:
        if not isinstance(block, KVBlock):
            raise ValueError("expected KVBlock")
        block.__post_init__()
        if block.request_id != request_id or block.block_id in ids:
            raise ValueError("blocks must belong to one request with unique IDs")
        if block.token_start < previous_end or block.block_index <= previous_index:
            raise ValueError("block token ranges overlap or are out of original order")
        ids.add(block.block_id)
        previous_end, previous_index = block.token_end, block.block_index


@dataclass(frozen=True)
class PrefixLookup:
    request_id: str
    source_domain: str
    destination_domain: str
    blocks: tuple[KVBlock, ...]
    hit_blocks: tuple[KVBlock, ...]
    miss_blocks: tuple[KVBlock, ...]
    reusable_prefix_tokens: int
    cache_revision: int

    def __post_init__(self):
        for name in ("request_id", "source_domain", "destination_domain"):
            nonempty(name, getattr(self, name))
        if self.source_domain == self.destination_domain:
            raise ValueError("cross-domain lookup requires distinct domains")
        validate_block_sequence(self.blocks, self.request_id)
        hit = {block.block_id for block in self.hit_blocks}
        miss = {block.block_id for block in self.miss_blocks}
        if hit & miss or len(hit) != len(self.hit_blocks) or len(miss) != len(self.miss_blocks):
            raise ValueError("hit/miss partition overlaps or duplicates")
        if tuple(b for b in self.blocks if b.block_id in hit) != self.hit_blocks or tuple(b for b in self.blocks if b.block_id in miss) != self.miss_blocks:
            raise ValueError("hit/miss blocks differ from original blocks")
        if hit | miss != {block.block_id for block in self.blocks}:
            raise ValueError("hit/miss partition omits blocks")
        if any(b.cache_key is None for b in self.hit_blocks):
            raise ValueError("unverifiable partial/unhashed blocks cannot hit")
        prefix = 0
        for block in self.blocks:
            if block.block_id not in hit:
                break
            prefix += block.token_end - block.token_start
        _integer("reusable_prefix_tokens", self.reusable_prefix_tokens)
        if self.reusable_prefix_tokens != prefix:
            raise ValueError("incorrect contiguous reusable prefix")
        _integer("cache_revision", self.cache_revision)


class DomainPrefixCache:
    """One explicitly shared destination-domain LRU byte pool.

    lookup pins all resident blocks (including those beyond the continuous
    prefix); only admit_completed makes newly received blocks visible.
    Private active-request copies are outside this reusable-pool budget.
    """

    def __init__(self, destination_domain: str, capacity_bytes: int):
        nonempty("destination_domain", destination_domain)
        _integer("capacity_bytes", capacity_bytes)
        self.destination_domain = destination_domain
        self.capacity_bytes = capacity_bytes
        self.entries = OrderedDict()  # key -> [bytes, reference count]
        self.used_bytes = self.peak_bytes = self.evictions = self.admission_failures = 0
        self.revision = 0
        self._leases = {}

    def lookup(self, request_id, source_domain, blocks):
        blocks = tuple(blocks)
        validate_block_sequence(blocks, request_id)
        lease_key = (request_id, source_domain, self.destination_domain)
        if lease_key in self._leases:
            raise ValueError("request/domain lookup already active")
        hits, misses = [], []
        for block in blocks:
            if block.cache_key is not None and block.cache_key in self.entries:
                if self.entries[block.cache_key][0] != block.size_bytes:
                    raise ValueError("cache identity has inconsistent block size")
                hits.append(block)
            else:
                misses.append(block)
        hit_ids = {b.block_id for b in hits}
        prefix = 0
        for block in blocks:
            if block.block_id not in hit_ids:
                break
            prefix += block.token_end - block.token_start
        result = PrefixLookup(request_id, source_domain, self.destination_domain, blocks,
                              tuple(hits), tuple(misses), prefix, self.revision)
        pinned = []
        for block in hits:
            self.entries[block.cache_key][1] += 1
            self.entries.move_to_end(block.cache_key)
            pinned.append(block.cache_key)
        self._leases[lease_key] = (result, pinned)
        return result

    def _lease(self, lookup):
        key = (lookup.request_id, lookup.source_domain, lookup.destination_domain)
        if key not in self._leases or self._leases[key][0] is not lookup:
            raise ValueError("lookup does not own an active cache lease")
        return self._leases[key][1]

    def admit_completed(self, lookup):
        """Caller must invoke only after unique payload has actually arrived."""
        pinned = self._lease(lookup)
        for block in lookup.miss_blocks:
            key = block.cache_key
            if key is None:
                continue
            if key not in self.entries:
                if block.size_bytes > self.capacity_bytes:
                    self.admission_failures += 1
                    continue
                while self.used_bytes + block.size_bytes > self.capacity_bytes:
                    victim = next((k for k, entry in self.entries.items() if entry[1] == 0), None)
                    if victim is None:
                        break
                    self.used_bytes -= self.entries.pop(victim)[0]
                    self.evictions += 1
                    self.revision += 1
                if self.used_bytes + block.size_bytes > self.capacity_bytes:
                    self.admission_failures += 1
                    continue
                self.entries[key] = [block.size_bytes, 0]
                self.used_bytes += block.size_bytes
                self.peak_bytes = max(self.peak_bytes, self.used_bytes)
                self.revision += 1
            if key not in pinned:
                self.entries[key][1] += 1
                pinned.append(key)
            self.entries.move_to_end(key)

    def release(self, lookup):
        pinned = self._lease(lookup)
        for key in pinned:
            self.entries[key][1] -= 1
        del self._leases[(lookup.request_id, lookup.source_domain, lookup.destination_domain)]

    def summary(self):
        return {"domain": self.destination_domain, "capacity_bytes": self.capacity_bytes,
                "resident_bytes": self.used_bytes, "peak_bytes": self.peak_bytes,
                "evictions": self.evictions, "admission_failures": self.admission_failures,
                "active_leases": len(self._leases)}

"""Slice an already-created logical transaction without changing its boundary."""

from dataclasses import dataclass

from .mooncake import _integer
from .kv_blocks import nonempty


@dataclass(frozen=True)
class SGE:
    block_id: str
    block_token_start: int
    block_token_end: int
    block_byte_offset: int
    length_bytes: int
    transaction_byte_offset: int


@dataclass(frozen=True)
class WorkRequest:
    wr_id: str
    transaction_id: str
    transaction_byte_offset: int
    unique_payload_bytes: int
    sges: tuple[SGE, ...]


def slice_transaction(transaction, *, max_wr_bytes, max_sge=16):
    _integer("max_wr_bytes", max_wr_bytes, 1)
    _integer("max_sge", max_sge, 1)
    if transaction.wr_list or transaction._completed_ranges:
        raise ValueError("transaction is already sliced or has completed bytes")
    blocks = transaction.miss_blocks
    block_index = block_offset = global_offset = 0
    wrs = []
    while block_index < len(blocks):
        start = global_offset
        sges = []
        while block_index < len(blocks) and global_offset - start < max_wr_bytes and len(sges) < max_sge:
            block = blocks[block_index]
            length = min(block.size_bytes - block_offset, max_wr_bytes - (global_offset - start))
            sges.append(SGE(block.block_id, block.token_start, block.token_end, block_offset, length, global_offset))
            block_offset += length
            global_offset += length
            if block_offset == block.size_bytes:
                block_index += 1
                block_offset = 0
        wrs.append(WorkRequest(f"{transaction.transaction_id}:wr:{len(wrs)}", transaction.transaction_id,
                               start, global_offset - start, tuple(sges)))
    transaction.wr_list = tuple(wrs)
    validate_wr_coverage(transaction)
    return transaction.wr_list


def validate_wr_coverage(transaction):
    """Prove exact ordered block coverage, with no holes, overlap or hit SGEs."""
    if not transaction.wr_list:
        raise ValueError("transaction has no WRs")
    _integer("remaining_bytes", transaction.remaining_bytes)
    block_map, block_starts = {}, {}
    size = 0
    for block in transaction.miss_blocks:
        if block.block_id in block_map:
            raise ValueError("duplicate migration block")
        block_map[block.block_id] = block
        block_starts[block.block_id] = size
        size += block.size_bytes
    cursor = 0
    wr_ids = set()
    for wr in transaction.wr_list:
        nonempty("wr_id", wr.wr_id)
        _integer("WR offset", wr.transaction_byte_offset)
        _integer("WR bytes", wr.unique_payload_bytes, 1)
        if wr.wr_id in wr_ids or wr.transaction_id != transaction.transaction_id:
            raise ValueError("duplicate WR or wrong logical transaction")
        wr_ids.add(wr.wr_id)
        if wr.transaction_byte_offset != cursor or not wr.sges:
            raise ValueError("WR payload intervals have gaps/overlap")
        start = cursor
        for sge in wr.sges:
            for name in ("block_byte_offset", "length_bytes", "transaction_byte_offset", "block_token_start", "block_token_end"):
                _integer(name, getattr(sge, name), 1 if name == "length_bytes" else 0)
            block = block_map.get(sge.block_id)
            if block is None:
                raise ValueError("SGE refers to a hit or foreign block")
            if (sge.block_token_start, sge.block_token_end) != (block.token_start, block.token_end):
                raise ValueError("SGE lost block token range")
            if sge.block_byte_offset + sge.length_bytes > block.size_bytes:
                raise ValueError("SGE exceeds block data range")
            if sge.transaction_byte_offset != cursor or block_starts[sge.block_id] + sge.block_byte_offset != cursor:
                raise ValueError("SGE block ranges omitted, overlapped or reordered")
            cursor += sge.length_bytes
        if cursor - start != wr.unique_payload_bytes:
            raise ValueError("WR unique payload differs from SGE sum")
    if cursor != transaction.total_bytes or cursor != size:
        raise ValueError("WR payload sum differs from transaction/miss-block bytes")
    credited = 0
    for wr_id, ranges in transaction._completed_ranges.items():
        if wr_id not in wr_ids:
            raise ValueError("completion state contains foreign WR")
        wr = next(w for w in transaction.wr_list if w.wr_id == wr_id)
        previous = -1
        for begin, end in ranges:
            _integer("completion offset", begin)
            _integer("completion end", end)
            if not previous < begin < end <= wr.unique_payload_bytes:
                raise ValueError("invalid/overlapping completion ranges")
            credited += end - begin
            previous = end
    if transaction.remaining_bytes != transaction.total_bytes - credited:
        raise ValueError("remaining_bytes differs from unique WR completions")

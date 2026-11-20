"""Build logical transactions from SimCCL Standalone's AllReduce FlowModel."""

import csv
from pathlib import Path
from typing import Mapping

from .transactions import Transaction, validate_workload

_COLUMNS = (
    "collective", "op", "data_size", "algorithm", "protocol", "channel_id", "flow_id",
    "src", "dest", "flow_size", "chunk_id", "chunk_count", "conn_type",
    "parent_flow_ids", "prev_flow_ids",
)
_INTEGER_COLUMNS = _COLUMNS[1:12]


def _read_flows(path: str | Path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(_COLUMNS):
            raise ValueError("unexpected SimCCL FlowModel columns")
        for row in reader:
            try:
                if None in row or None in row.values() or not row["collective"] or not row["conn_type"]:
                    raise ValueError("incomplete FlowModel row")
                for field in _INTEGER_COLUMNS:
                    row[field] = int(row[field])
                for field in ("parent_flow_ids", "prev_flow_ids"):
                    row[field] = tuple(map(int, row[field].split(";"))) if row[field] else ()
                yield row
            except ValueError as error:
                raise ValueError(f"FlowModel line {reader.line_num}: {error}") from error


def build_allreduce_transactions(
    path: str | Path, collective_id: str, *, rank_map: Mapping[int, int] | None = None,
    release_time_ns: int = 0,
) -> list[Transaction]:
    """Import one invocation. Supply distinct collective IDs for repeated invocations.

    Rank IDs are distinct transport endpoints by default. An explicit rank map
    can bind them to experiment endpoint IDs. QPs persist per directed endpoint
    pair and channel, including when this builder is called for another instance.
    """
    if not isinstance(collective_id, str) or not collective_id.strip():
        raise ValueError("collective_id must identify the invocation")
    items = []
    provenance = set()
    prefix = f"simccl:{collective_id}:flow:"
    for row in _read_flows(path):
        provenance.add(tuple(row[key] for key in _COLUMNS[:5]))
        if row["op"] != 3 or row["algorithm"] not in (0, 1):
            raise ValueError("expected Ring or Tree AllReduce")
        channel, chunk, count = (row[key] for key in ("channel_id", "chunk_id", "chunk_count"))
        src, dst = row["src"], row["dest"]
        parents = row["parent_flow_ids"]
        if min(channel, row["flow_id"], src, dst, *parents, *row["prev_flow_ids"]) < 0:
            raise ValueError("negative SimCCL identifier")
        if not 0 <= chunk < count or not 0 < row["flow_size"] <= row["data_size"]:
            raise ValueError("invalid SimCCL chunk or payload size")
        if row["conn_type"] not in {"RING", "PXN_INIT", "TREE_INIT"}:
            raise ValueError("unsupported AllReduce connection type")
        try:
            endpoint_src, endpoint_dst = (src, dst) if rank_map is None else (rank_map[src], rank_map[dst])
        except KeyError as error:
            raise ValueError(f"missing endpoint mapping for rank {error.args[0]}") from error
        metadata = {
            "collective_id": collective_id,
            "flow_model": row["collective"],
            "flow_id": row["flow_id"],
            "src_rank": src,
            "dst_rank": dst,
            "channel_id": channel,
            "chunk_id": chunk,
            "chunk_count": count,
            "algorithm": row["algorithm"],
            "protocol": row["protocol"],
            "conn_type": row["conn_type"],
            "prev_ranks": list(row["prev_flow_ids"]),
        }
        if row["conn_type"] != "TREE_INIT":
            metadata["ring_round"] = chunk
        items.append(Transaction(
            f"{prefix}{row['flow_id']}", endpoint_src, endpoint_dst,
            f"simccl-qp-{endpoint_src}-{endpoint_dst}-ch{channel}", row["flow_size"],
            release_time_ns, dependencies=tuple(f"{prefix}{parent}" for parent in parents),
            metadata=metadata,
        ))
    if len(provenance) != 1:
        raise ValueError("expected a nonempty FlowModel for exactly one collective invocation")
    return validate_workload(items)

"""Trace -> domain misses -> task -> transaction -> WR -> export v2.

Cache admission uses explicit reference transfer completion events. This is
not ns-3 execution; live adapters must call admission with their actual events.
"""

from dataclasses import asdict, dataclass
from decimal import Decimal
import heapq
import json
from pathlib import Path
import random

from .kv_blocks import DomainPrefixCache, make_blocks, nonempty
from .migration import MigrationTaskBuilder, TransactionBuilder
from .mooncake import _integer, _json, _sha256, read_requests
from .ns3_export import export_ns3_traffic, lookup_record, transaction_record, validate_migrations, write_jsonl
from .placement import choose_nodes
from .transactions import MAX_NODE_ID, MAX_PAYLOAD_BYTES, MAX_TIME_NS
from .wr_slicer import slice_transaction
from .qp_pool import PersistentQPPools
from .topology import validate_topology_traffic


@dataclass(frozen=True)
class MigrationConfig:
    source_domains: dict[str, str]
    destination_domains: dict[str, str]
    destination_cache_capacity_bytes: dict[str, int]
    max_wr_bytes: int
    max_sge: int
    fanout_destination_nodes: tuple[int, ...] = ()

    def __post_init__(self):
        for name in ("source_domains", "destination_domains"):
            mapping = getattr(self, name)
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(f"{name} must be a nonempty node/domain object")
            for node, domain in mapping.items():
                if not isinstance(node, str) or not node.isascii() or not node.isdigit() or str(int(node)) != node or int(node) > MAX_NODE_ID:
                    raise ValueError("domain map node IDs must be canonical uint32 strings")
                nonempty("domain", domain)
        capacities = self.destination_cache_capacity_bytes
        if not isinstance(capacities, dict) or not capacities:
            raise ValueError("destination capacities must be a nonempty object")
        for domain, capacity in capacities.items():
            nonempty("domain", domain)
            _integer("cache capacity", capacity)
        if not set(self.destination_domains.values()) <= set(capacities):
            raise ValueError("missing destination-domain cache capacity")
        _integer("max_wr_bytes", self.max_wr_bytes, 1)
        _integer("max_sge", self.max_sge, 1)
        if self.max_wr_bytes > MAX_PAYLOAD_BYTES:
            raise ValueError("max_wr_bytes exceeds uint64")
        if not isinstance(self.fanout_destination_nodes, tuple):
            raise ValueError("fanout must be a tuple")
        domains = []
        for node in self.fanout_destination_nodes:
            _integer("fanout node", node)
            if str(node) not in self.destination_domains:
                raise ValueError("fanout node missing domain map")
            domains.append(self.destination_domains[str(node)])
        if len(set(domains)) != len(domains):
            raise ValueError("fanout must select at most one node per destination domain")


def read_migration_config(path, *, topology=None):
    data = _json(Path(path).read_text(encoding="utf-8"))
    allowed = set(MigrationConfig.__dataclass_fields__)
    optional = {"fanout_destination_nodes"}
    if topology is not None:
        optional |= {"source_domains", "destination_domains"}
    if not isinstance(data, dict) or set(data) - allowed or allowed - optional - set(data):
        raise ValueError("missing required or unknown migration configuration fields")
    if topology is not None:
        for name, expected in zip(("source_domains", "destination_domains"), topology.domain_maps()):
            actual = data.get(name, {})
            if not isinstance(actual, dict) or any(expected.get(node) != domain for node, domain in actual.items()):
                raise ValueError(f"{name} conflicts with the DC1/DC2 topology")
            data[name] = expected
    if "fanout_destination_nodes" in data:
        if not isinstance(data["fanout_destination_nodes"], list):
            raise ValueError("fanout_destination_nodes must be an array")
        data["fanout_destination_nodes"] = tuple(data["fanout_destination_nodes"])
    return MigrationConfig(**data)


def generate_migrations(path, config, timing, migration_config, limit=None, *, topology=None):
    if topology is not None:
        topology.validate_generator_config(config, migration_config)
    requests = read_requests(path, limit)
    mc = migration_config
    for node in config.prefill_nodes:
        if str(node) not in mc.source_domains:
            raise ValueError("prefill node missing source-domain mapping")
    for node in config.decode_nodes:
        if str(node) not in mc.destination_domains:
            raise ValueError("decode node missing destination-domain mapping")
    origin = requests[0].timestamp_ms if config.normalize_start else Decimal(0)
    scale = Decimal(config.arrival_time_scale)
    rng = random.Random(config.placement_seed)
    available = {node: 0 for node in config.prefill_nodes}
    caches = {domain: DomainPrefixCache(domain, capacity) for domain, capacity in mc.destination_cache_capacity_bytes.items()}
    tasks, transactions, lookups, route_records = [], [], [], []
    task_builder, transaction_builder = MigrationTaskBuilder(), TransactionBuilder()
    records, routes, events = [], [], []
    for index, request in enumerate(requests):
        request_id = f"request-{request.source_line:08d}"
        arrival = int((request.timestamp_ms - origin) * 1_000_000 * scale)
        src, default_dst = choose_nodes(request, index, config, available, arrival, rng)
        start = max(arrival, available[src])
        ready = start + config.prefill_fixed_ns + request.input_length * config.prefill_ns_per_token
        if ready > MAX_TIME_NS:
            raise ValueError("KV ready timestamp overflows int64 ns")
        available[src] = ready
        blocks = make_blocks(request, config.model, request_id)
        records.append({"request_id": request_id, "source_line": request.source_line,
                        "timestamp_ms": str(request.timestamp_ms), "arrival_time_ns": arrival,
                        "prefill_start_ns": start, "kv_ready_time_ns": ready,
                        "input_length": request.input_length, "output_length": request.output_length,
                        "hash_ids": list(request.hash_ids), "prefill_node": src})
        for dst in mc.fanout_destination_nodes or (default_dst,):
            source_domain, destination_domain = mc.source_domains[str(src)], mc.destination_domains[str(dst)]
            if source_domain == destination_domain or src == dst:
                raise ValueError("cross-domain route must have distinct domains and nodes")
            ordinal = len(routes)
            routes.append((index, src, dst, source_domain, destination_domain, blocks))
            heapq.heappush(events, (ready, 1, ordinal, "lookup"))
    active = {}
    qp_pools = PersistentQPPools(config.qps_per_pair)
    full_bytes = hit_bytes = partial_bytes = 0
    while events:
        now, _, ordinal, event = heapq.heappop(events)
        index, src, dst, source_domain, destination_domain, blocks = routes[ordinal]
        request = requests[index]
        request_id = records[index]["request_id"]
        cache = caches[destination_domain]
        if event == "lookup":
            lookup = cache.lookup(request_id, source_domain, blocks)
            task = task_builder.build(request_id, source_domain, destination_domain, lookup.miss_blocks, lookup=lookup)
            lookups.append(lookup)
            full_bytes += sum(b.size_bytes for b in blocks)
            hit_bytes += sum(b.size_bytes for b in lookup.hit_blocks)
            partial_bytes += sum(b.size_bytes for b in lookup.miss_blocks if b.token_end - b.token_start < 512)
            route_record = {"request_id": request_id, "source_domain": source_domain, "destination_domain": destination_domain,
                            "src": src, "dst": dst, "lookup_time_ns": now,
                            "reusable_prefix_tokens": lookup.reusable_prefix_tokens,
                            "hit_bytes": sum(b.size_bytes for b in lookup.hit_blocks),
                            "migration_task_id": task.migration_task_id if task else None}
            if task is not None:
                # Only a nonempty migration instantiates this directed pair's
                # persistent identity pool. No candidate Cartesian product.
                qp_id = qp_pools.assign(src, dst)
                tx = transaction_builder.build(task, src=src, dst=dst, qp_id=qp_id, release_time_ns=now)
                # Logical identity exists before any WR slicing is performed.
                slice_transaction(tx, max_wr_bytes=mc.max_wr_bytes, max_sge=mc.max_sge)
                tasks.append(task)
                transactions.append(tx)
                numerator = task.total_migration_bytes * 8 * 1_000_000_000
                finish = now + timing.transfer_latency_ns + (numerator + timing.transfer_bandwidth_bps - 1) // timing.transfer_bandwidth_bps
            else:
                finish = now
            if finish > MAX_TIME_NS:
                raise ValueError("reference transfer completion overflows int64 ns")
            route_record["reference_transfer_finish_ns"] = finish
            route_records.append(route_record)
            active[ordinal] = lookup
            heapq.heappush(events, (finish, 0, ordinal, "transfer_done"))
        elif event == "transfer_done":
            cache.admit_completed(active[ordinal])
            end = now + timing.decode_fixed_ns + request.output_length * timing.decode_ns_per_output_token
            if end > MAX_TIME_NS:
                raise ValueError("reference decode completion overflows int64 ns")
            heapq.heappush(events, (end, -1, ordinal, "decode_done"))
        else:
            cache.release(active.pop(ordinal))
    validate_migrations(tasks, transactions, lookups, initial=True)
    transferred = sum(task.total_migration_bytes for task in tasks)
    if full_bytes != transferred + hit_bytes or active or any(c._leases for c in caches.values()):
        raise ValueError("migration replay byte/lifecycle invariant failed")
    summary = {"requests": len(requests), "request_domain_routes": len(routes),
               "migration_tasks": len(tasks), "logical_transactions": len(transactions),
               "work_requests": sum(len(tx.wr_list) for tx in transactions),
               "full_kv_bytes_across_routes": full_bytes, "cache_hit_bytes": hit_bytes,
               "migration_bytes": transferred, "partial_tail_migration_bytes": partial_bytes,
               "all_hit_routes": sum(not lookup.miss_blocks for lookup in lookups)}
    manifest = {"schema_version": 2, "generator": "crossai-trafficgen/migration-v2",
                "source": {"name": Path(path).name, "sha256": _sha256(path), "limit": limit},
                "inference_config": asdict(config), "timing_config": asdict(timing), "migration_config": asdict(mc),
                "timestamp_origin_ms": str(origin), "summary": summary,
                "assumptions": [
                    "One request/source-domain/destination-domain tuple is one task and exactly one logical transaction.",
                    "All resident contextual blocks are excluded from migration, even after a gap; continuous-prefix reuse is recorded separately.",
                    "One shared reusable cache pool per configured destination domain; node/domain maps are explicit deployment assumptions.",
                    "Partial and unhashed blocks always miss conservatively; their exact token and byte ranges are never dropped.",
                    "No in-flight miss coalescing. Target admission occurs only at reference completion; leases pin active resident blocks.",
                    "Reference timing is independent latency plus serialization, not actual ns-3/STORM execution or closed-loop calibration.",
                    "Prefill is full-input FIFO per worker; output KV growth, GPU memory admission, compression and TP are not modeled.",
                    "WR sizing/SGE limits are deterministic; changes do not change task/transaction identities or cache lookup.",
                    "remaining_bytes counts uncompleted unique WR bytes; STORM first-TX/RX remaining counters are separate runtime state.",
                ]}
    if topology is not None:
        manifest["topology"] = topology.to_record()
        manifest["qp_pools"] = qp_pools.records()
        manifest["topology_validation"] = validate_topology_traffic(topology, transactions, manifest["qp_pools"])
        manifest["assumptions"].append("Topology config owns active host pools, node/DC maps and 8 QPs per actual pair; inter-DC links remain in the existing adapter.")
    return tasks, transactions, lookups, records, route_records, manifest, {d: c.summary() for d, c in caches.items()}


def write_migration_bundle(directory, result):
    tasks, transactions, lookups, records, routes, manifest, caches = result
    validate_migrations(tasks, transactions, lookups, initial=True)
    if "topology" in manifest:
        from .topology import topology_from_record
        validate_topology_traffic(topology_from_record(manifest["topology"]), transactions, manifest["qp_pools"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_jsonl(directory / "migration_tasks.jsonl", (asdict(task) for task in tasks))
    write_jsonl(directory / "transactions.jsonl", (transaction_record(tx) for tx in transactions))
    export_ns3_traffic(directory / "ns3_traffic.jsonl", tasks, transactions, lookups)
    write_jsonl(directory / "cache_lookups.jsonl", (lookup_record(lookup) for lookup in lookups))
    write_jsonl(directory / "requests.jsonl", records)
    write_jsonl(directory / "routes.jsonl", routes)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (directory / "cache_report.json").write_text(json.dumps(caches, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if "topology" in manifest:
        (directory / "topology.json").write_text(json.dumps(manifest["topology"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (directory / "qp_pools.json").write_text(json.dumps(manifest["qp_pools"], indent=2, sort_keys=True) + "\n", encoding="utf-8")

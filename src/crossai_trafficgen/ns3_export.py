"""Lossless v2 transaction/WR JSONL export for a future ns-3 loader."""

from dataclasses import asdict
import json
from pathlib import Path

from .kv_blocks import KVBlock, PrefixLookup
from .migration import MigrationTask, StormLogicalTransaction, transaction_id_for
from .transactions import _reject_constant, _unique_object
from .transactions import MAX_NODE_ID, MAX_TIME_NS
from .mooncake import _integer
from .kv_blocks import nonempty
from .wr_slicer import SGE, WorkRequest, validate_wr_coverage

REMAINING_SEMANTICS = "total_minus_unique_wr_completed_bytes"


def validate_migrations(tasks, transactions, lookups=None, *, initial=False):
    tasks, transactions = list(tasks), list(transactions)
    task_map, identities = {}, set()
    for task in tasks:
        task.__post_init__()
        identity = (task.request_id, task.source_domain, task.destination_domain)
        if task.migration_task_id in task_map or identity in identities:
            raise ValueError("duplicate migration task identity")
        identities.add(identity)
        task_map[task.migration_task_id] = task
    mapped, transaction_ids, qp_bindings, node_domains = set(), set(), {}, {}
    for tx in transactions:
        nonempty("qp_id", tx.qp_id)
        _integer("total_bytes", tx.total_bytes, 1)
        for name, maximum in (("src", MAX_NODE_ID), ("dst", MAX_NODE_ID), ("release_time_ns", MAX_TIME_NS)):
            _integer(name, getattr(tx, name))
            if getattr(tx, name) > maximum:
                raise ValueError(f"{name} out of range")
        if tx.src == tx.dst:
            raise ValueError("transaction endpoints must differ")
        for node, domain in ((tx.src, tx.source_domain), (tx.dst, tx.destination_domain)):
            if node_domains.setdefault(node, domain) != domain:
                raise ValueError("one physical node cannot belong to conflicting domains")
        if tx.migration_task_id not in task_map or tx.migration_task_id in mapped or tx.transaction_id in transaction_ids:
            raise ValueError("mapping is not one task to exactly one transaction")
        task = task_map[tx.migration_task_id]
        if (tx.request_id, tx.source_domain, tx.destination_domain, tx.total_bytes, tx.miss_blocks) != (
            task.request_id, task.source_domain, task.destination_domain, task.total_migration_bytes, task.miss_blocks):
            raise ValueError("transaction changed task identity, payload or block boundary")
        if tx.transaction_id != transaction_id_for(task.migration_task_id):
            raise ValueError("transaction ID does not identify its unique task")
        binding = (tx.src, tx.dst, tx.source_domain, tx.destination_domain)
        if qp_bindings.setdefault(tx.qp_id, binding) != binding:
            raise ValueError("persistent QP bound to incompatible endpoints/domains")
        validate_wr_coverage(tx)
        if initial and (tx.remaining_bytes != tx.total_bytes or tx._completed_ranges):
            raise ValueError("traffic export requires initial, uncompleted transactions")
        mapped.add(tx.migration_task_id)
        transaction_ids.add(tx.transaction_id)
    if mapped != set(task_map):
        raise ValueError("migration task missing its transaction")
    if lookups is not None:
        expected = {}
        for lookup in lookups:
            lookup.__post_init__()
            identity = (lookup.request_id, lookup.source_domain, lookup.destination_domain)
            if identity in expected:
                raise ValueError("duplicate lookup for request/source/destination")
            expected[identity] = lookup.miss_blocks
        if {key for key, blocks in expected.items() if blocks} != identities:
            raise ValueError("tasks omit misses or create tasks for all-hit lookups")
        for task in tasks:
            if task.miss_blocks != expected[(task.request_id, task.source_domain, task.destination_domain)]:
                raise ValueError("hit included or miss omitted from migration task")
    return transactions


def transaction_record(tx):
    return {"schema_version": 2, "record_type": "kv_migration_transaction",
            "transaction_id": tx.transaction_id, "migration_task_id": tx.migration_task_id,
            "request_id": tx.request_id, "source_domain": tx.source_domain,
            "destination_domain": tx.destination_domain, "total_bytes": tx.total_bytes,
            "miss_blocks": [asdict(block) for block in tx.miss_blocks],
            "wr_list": [asdict(wr) for wr in tx.wr_list], "remaining_bytes": tx.remaining_bytes,
            "remaining_bytes_semantics": REMAINING_SEMANTICS,
            "src": tx.src, "dst": tx.dst, "qp_id": tx.qp_id, "release_time_ns": tx.release_time_ns}


def lookup_record(lookup):
    return {"request_id": lookup.request_id, "source_domain": lookup.source_domain,
            "destination_domain": lookup.destination_domain, "blocks": [asdict(b) for b in lookup.blocks],
            "hit_block_ids": [b.block_id for b in lookup.hit_blocks],
            "miss_block_ids": [b.block_id for b in lookup.miss_blocks],
            "reusable_prefix_tokens": lookup.reusable_prefix_tokens, "cache_revision": lookup.cache_revision}


def write_jsonl(path, records):
    with Path(path).open("x", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                yield json.loads(line, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
            except ValueError as error:
                raise ValueError(f"{Path(path).name} line {number}: {error}") from error


def _fields(record, expected):
    if not isinstance(record, dict) or set(record) != set(expected):
        raise ValueError("missing or unknown v2 fields")


def _block(record):
    _fields(record, KVBlock.__dataclass_fields__)
    return KVBlock(**record)


def transaction_from_record(record):
    expected = {"schema_version", "record_type", "transaction_id", "migration_task_id", "request_id",
                "source_domain", "destination_domain", "total_bytes", "miss_blocks", "wr_list", "remaining_bytes",
                "remaining_bytes_semantics", "src", "dst", "qp_id", "release_time_ns"}
    _fields(record, expected)
    if type(record["schema_version"]) is not int or record["schema_version"] != 2 or record["record_type"] != "kv_migration_transaction":
        raise ValueError("unsupported migration traffic version/type")
    if record["remaining_bytes_semantics"] != REMAINING_SEMANTICS:
        raise ValueError("unsupported remaining-bytes meaning")
    if not isinstance(record["miss_blocks"], list) or not isinstance(record["wr_list"], list):
        raise ValueError("miss_blocks/wr_list must be arrays")
    blocks = tuple(_block(b) for b in record["miss_blocks"])
    tx = StormLogicalTransaction(record["transaction_id"], record["migration_task_id"], record["request_id"],
                                 record["source_domain"], record["destination_domain"], record["total_bytes"], blocks,
                                 record["src"], record["dst"], record["qp_id"], record["release_time_ns"])
    wrs = []
    for wr in record["wr_list"]:
        _fields(wr, WorkRequest.__dataclass_fields__)
        if not isinstance(wr["sges"], list):
            raise ValueError("SGEs must be an array")
        for sge in wr["sges"]:
            _fields(sge, SGE.__dataclass_fields__)
        wrs.append(WorkRequest(**{**wr, "sges": tuple(SGE(**sge) for sge in wr["sges"])}))
    tx.wr_list = tuple(wrs)
    if type(record["remaining_bytes"]) is not int or record["remaining_bytes"] != tx.total_bytes:
        raise ValueError("imported traffic must start with remaining_bytes = total_bytes")
    return tx


def read_ns3_traffic(path):
    transactions = [transaction_from_record(record) for record in _read_jsonl(path)]
    tasks = [MigrationTask(tx.migration_task_id, tx.request_id, tx.source_domain, tx.destination_domain,
                           tx.miss_blocks, tx.total_bytes) for tx in transactions]
    return validate_migrations(tasks, transactions, initial=True)


def export_ns3_traffic(path, tasks, transactions, lookups):
    transactions = validate_migrations(tasks, transactions, lookups, initial=True)
    write_jsonl(path, (transaction_record(tx) for tx in transactions))


def read_bundle(directory):
    directory = Path(directory)
    tasks = []
    for record in _read_jsonl(directory / "migration_tasks.jsonl"):
        _fields(record, MigrationTask.__dataclass_fields__)
        if not isinstance(record["miss_blocks"], list):
            raise ValueError("task miss_blocks must be an array")
        tasks.append(MigrationTask(**{**record, "miss_blocks": tuple(_block(b) for b in record["miss_blocks"])}))
    lookups = []
    for record in _read_jsonl(directory / "cache_lookups.jsonl"):
        _fields(record, {"request_id", "source_domain", "destination_domain", "blocks", "hit_block_ids",
                         "miss_block_ids", "reusable_prefix_tokens", "cache_revision"})
        if any(not isinstance(record[field], list) for field in ("blocks", "hit_block_ids", "miss_block_ids")):
            raise ValueError("lookup blocks and hit/miss IDs must be arrays")
        blocks = tuple(_block(b) for b in record["blocks"])
        by_id = {b.block_id: b for b in blocks}
        try:
            lookups.append(PrefixLookup(record["request_id"], record["source_domain"], record["destination_domain"], blocks,
                                        tuple(by_id[k] for k in record["hit_block_ids"]),
                                        tuple(by_id[k] for k in record["miss_block_ids"]), record["reusable_prefix_tokens"], record["cache_revision"]))
        except KeyError as error:
            raise ValueError("lookup references an unknown block") from error
    transactions = read_ns3_traffic(directory / "ns3_traffic.jsonl")
    validate_migrations(tasks, transactions, lookups, initial=True)
    canonical = read_ns3_traffic(directory / "transactions.jsonl")
    if [transaction_record(tx) for tx in canonical] != [transaction_record(tx) for tx in transactions]:
        raise ValueError("canonical transactions differ from ns-3 export")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"),
                          parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 2:
        raise ValueError("unsupported bundle manifest schema")
    summary = manifest.get("summary", {})
    if not isinstance(summary, dict):
        raise ValueError("bundle summary must be an object")
    actual = {"migration_tasks": len(tasks), "logical_transactions": len(transactions),
              "work_requests": sum(len(tx.wr_list) for tx in transactions),
              "migration_bytes": sum(task.total_migration_bytes for task in tasks),
              "request_domain_routes": len(lookups),
              "full_kv_bytes_across_routes": sum(b.size_bytes for lookup in lookups for b in lookup.blocks),
              "cache_hit_bytes": sum(b.size_bytes for lookup in lookups for b in lookup.hit_blocks),
              "all_hit_routes": sum(not lookup.miss_blocks for lookup in lookups)}
    if any(type(summary.get(key)) is not int or summary[key] != value for key, value in actual.items()):
        raise ValueError("bundle manifest totals differ from tasks/transactions/lookups")
    config = manifest.get("migration_config")
    if not isinstance(config, dict):
        raise ValueError("bundle missing migration configuration")
    for field in ("max_wr_bytes", "max_sge"):
        _integer(field, config.get(field), 1)
    if any(not isinstance(config.get(field), dict) for field in ("source_domains", "destination_domains")):
        raise ValueError("bundle missing node/domain maps")
    for tx in transactions:
        if config["source_domains"].get(str(tx.src)) != tx.source_domain or config["destination_domains"].get(str(tx.dst)) != tx.destination_domain:
            raise ValueError("traffic endpoints disagree with configured domain mapping")
        if any(wr.unique_payload_bytes > config["max_wr_bytes"] or len(wr.sges) > config["max_sge"] for wr in tx.wr_list):
            raise ValueError("WR/SGE limits differ from migration configuration")
    return tasks, transactions, lookups

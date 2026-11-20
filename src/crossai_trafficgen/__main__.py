"""Command-line workload generation; no external runtime dependencies."""

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from .mooncake import generate_workload, read_config
from .transactions import read_transactions, write_transactions
from .simccl import build_allreduce_transactions
from .completions import read_completions, validate_completions
from .cache_replay import replay_cache
from .kv_cache import read_cache_config, trace_statistics
from .mooncake import read_requests, _sha256
from .experiments import run_sweep
from .calibration import evaluate_measurements, verify_kv_storage
from .migration_replay import generate_migrations, read_migration_config, write_migration_bundle
from .ns3_export import read_bundle
from .topology import build_topology, read_topology_config, validate_topology_bundle
from .wr_slicing import write_schema3_jsonl
from .wr_slicing import write_schema3_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(prog="crossai-trafficgen")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-transactions", help="Validate frozen v1 input and optional completed-run log")
    validate.add_argument("--transactions", type=Path, required=True)
    validate.add_argument("--completions", type=Path)
    simccl = commands.add_parser("simccl-allreduce", help="Convert one official SimCCL AllReduce CSV into a transaction DAG")
    simccl.add_argument("--flow-model", type=Path, required=True)
    simccl.add_argument("--collective-id", required=True)
    simccl.add_argument("--output-dir", type=Path, required=True)
    simccl.add_argument("--release-time-ns", type=int, default=0)
    simccl.add_argument("--rank-map", type=Path, help="JSON object mapping rank IDs to transport endpoint IDs")
    migration_validate = commands.add_parser("validate-migrations", help="Validate task/transaction/WR/lookup bijection and exact byte ranges")
    migration_validate.add_argument("--bundle-dir", type=Path, required=True)
    topology_validate = commands.add_parser("validate-topology", help="Validate the dual-DC graph or generated host/QP mappings")
    topology_input = topology_validate.add_mutually_exclusive_group(required=True)
    topology_input.add_argument("--config", type=Path)
    topology_input.add_argument("--bundle-dir", type=Path)
    slicing = commands.add_parser("slice-transactions", help="Emit generic Schema-3 WR-sliced logical transactions")
    slicing.add_argument("--transactions", type=Path, required=True, help="Schema-1 JSONL input")
    slicing.add_argument("--output", type=Path, required=True, help="Schema-3 JSONL output")
    slicing.add_argument("--manifest", type=Path, required=True)
    slicing.add_argument("--max-wr-bytes", type=int)
    slicing.add_argument("--disable-wr-slicing", action="store_true")
    for name, description in (
        ("mooncake", "Legacy v1 full KV baseline (no explicit migration task/WR)"),
        ("mooncake-cache", "Legacy v1 cache reference replay (no explicit migration task/WR)"),
        ("mooncake-stats", "Observed trace statistics without a cache deployment model"),
        ("mooncake-sweep", "Explicit placement/capacity/timing sensitivity scenarios"),
        ("mooncake-migrate", "Domain cache misses -> migration task -> transaction -> WR -> ns-3 JSONL v2"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--trace", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True, help="New directory; never overwrites existing results")
        command.add_argument("--limit", type=int, help="Read only the first N requests")
        if name != "mooncake-stats":
            command.add_argument("--config", type=Path, required=True)
        if name in ("mooncake-cache", "mooncake-sweep", "mooncake-migrate"):
            command.add_argument("--cache-config", type=Path, required=True)
        if name == "mooncake-migrate":
            command.add_argument("--migration-config", type=Path, required=True)
            command.add_argument("--topology-config", type=Path)
            command.add_argument("--prefill-host-count", type=int)
            command.add_argument("--decode-host-count", type=int)
        if name == "mooncake-sweep":
            command.add_argument("--spec", type=Path, required=True)
    for name in ("kv-verify", "calibrate"):
        command = commands.add_parser(name, help="CPU logical KV storage check" if name == "kv-verify" else "Evaluate held-out external timing/KV measurements")
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        if name == "calibrate":
            command.add_argument("--measurements", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "validate-topology":
            report = build_topology(read_topology_config(args.config)).summary() if args.config else validate_topology_bundle(args.bundle_dir)
            if report is None:
                raise ValueError("bundle has no topology profile")
            print(json.dumps(report, sort_keys=True))
            return
        if args.command == "validate-migrations":
            tasks, transactions, lookups = read_bundle(args.bundle_dir)
            topology_report = validate_topology_bundle(args.bundle_dir, transactions)
            print(json.dumps({"migration_tasks": len(tasks), "logical_transactions": len(transactions),
                              "work_requests": sum(len(tx.wr_list) for tx in transactions),
                              "lookups": len(lookups), "mapping": "one_to_one", "scope": "descriptors_not_ns3_execution",
                              **({"topology": topology_report} if topology_report else {})}))
            return
        if args.command == "slice-transactions":
            source = read_transactions(args.transactions)
            manifest = write_schema3_jsonl(
                args.output,
                source,
                max_wr_bytes=args.max_wr_bytes,
                slicing_enabled=not args.disable_wr_slicing,
                input_sha256=hashlib.sha256(args.transactions.read_bytes()).hexdigest(),
                manifest_path=args.manifest,
            )
            print(json.dumps(manifest, sort_keys=True))
            return
        if args.command == "validate-transactions":
            items = read_transactions(args.transactions)
            count = None
            if args.completions is not None:
                count = len(validate_completions(items, read_completions(args.completions)))
            print(json.dumps({"transactions": len(items), "completions": count,
                              "scope": "interface_invariants_only_not_STORM_correctness"}))
            return
        if args.output_dir.exists():
            raise ValueError("output directory already exists; choose a new directory")
        if args.command == "simccl-allreduce":
            rank_map = None
            if args.rank_map:
                mapping = json.loads(args.rank_map.read_text(encoding="utf-8"))
                if not isinstance(mapping, dict):
                    raise ValueError("rank map must be a JSON object")
                rank_map = {int(rank): endpoint for rank, endpoint in mapping.items()}
            transactions = build_allreduce_transactions(
                args.flow_model, args.collective_id, rank_map=rank_map, release_time_ns=args.release_time_ns,
            )
            args.output_dir.mkdir(parents=True, exist_ok=False)
            write_transactions(args.output_dir / "transactions.jsonl", transactions)
            print(json.dumps({"transactions": len(transactions),
                              "roots": sum(not item.dependencies for item in transactions)}))
            return
        if args.command in ("kv-verify", "calibrate"):
            config = read_config(args.config)
            report = verify_kv_storage(config.model) if args.command == "kv-verify" else evaluate_measurements(args.measurements, config)
            args.output_dir.mkdir(parents=True, exist_ok=False)
            (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps({"status": report["status"]}))
            return
        if args.command == "mooncake-stats":
            report = trace_statistics(read_requests(args.trace, args.limit))
            report["source"] = {"name": args.trace.name, "sha256": _sha256(args.trace), "limit": args.limit}
            args.output_dir.mkdir(parents=True, exist_ok=False)
            (args.output_dir / "trace_statistics.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
            )
            print(json.dumps({"requests": report["requests"], "potential_repeat_token_fraction": report["potential_repeat_token_fraction"]}))
            return
        config = read_config(args.config)
        if args.command == "mooncake-migrate":
            topology = None
            if args.topology_config is not None:
                topology_config = read_topology_config(args.topology_config)
                counts = {key: value for key, value in (("active_prefill_hosts", args.prefill_host_count),
                                                       ("active_decode_hosts", args.decode_host_count)) if value is not None}
                topology = build_topology(replace(topology_config, **counts))
                config = topology.bind_inference_config(config)
            elif args.prefill_host_count is not None or args.decode_host_count is not None:
                raise ValueError("host-count overrides require --topology-config")
            result = generate_migrations(args.trace, config, read_cache_config(args.cache_config),
                                         read_migration_config(args.migration_config, topology=topology), args.limit, topology=topology)
            write_migration_bundle(args.output_dir, result)
            print(json.dumps(result[5]["summary"], sort_keys=True))
            return
        if args.command == "mooncake-sweep":
            print(json.dumps(run_sweep(args.trace, config, read_cache_config(args.cache_config), args.spec, args.output_dir, args.limit)))
            return
        report = None
        if args.command == "mooncake-cache":
            transactions, requests, manifest, report = replay_cache(
                args.trace, config, read_cache_config(args.cache_config), args.limit,
            )
        else:
            transactions, requests, manifest = generate_workload(args.trace, config, args.limit)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_transactions(args.output_dir / "transactions.jsonl", transactions)
        (args.output_dir / "requests.jsonl").write_text(
            "".join(json.dumps(record, sort_keys=True, allow_nan=False) + "\n" for record in requests),
            encoding="utf-8",
        )
        (args.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )
        if report is not None:
            (args.output_dir / "cache_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
            )
    except (OSError, ValueError, TypeError, csv.Error) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(manifest["summary"], sort_keys=True))


if __name__ == "__main__":
    main()

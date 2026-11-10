"""Command-line workload generation; no external runtime dependencies."""

import argparse
import json
from pathlib import Path

from .mooncake import generate_workload, read_config
from .transactions import read_transactions, write_transactions
from .completions import read_completions, validate_completions
from .cache_replay import replay_cache
from .kv_cache import read_cache_config, trace_statistics
from .mooncake import read_requests, _sha256
from .experiments import run_sweep
from .calibration import evaluate_measurements, verify_kv_storage
from .migration_replay import generate_migrations, read_migration_config, write_migration_bundle
from .ns3_export import read_bundle


def main() -> None:
    parser = argparse.ArgumentParser(prog="crossai-trafficgen")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-transactions", help="Validate frozen v1 input and optional completed-run log")
    validate.add_argument("--transactions", type=Path, required=True)
    validate.add_argument("--completions", type=Path)
    migration_validate = commands.add_parser("validate-migrations", help="Validate task/transaction/WR/lookup bijection and exact byte ranges")
    migration_validate.add_argument("--bundle-dir", type=Path, required=True)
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
        if args.command == "validate-migrations":
            tasks, transactions, lookups = read_bundle(args.bundle_dir)
            print(json.dumps({"migration_tasks": len(tasks), "logical_transactions": len(transactions),
                              "work_requests": sum(len(tx.wr_list) for tx in transactions),
                              "lookups": len(lookups), "mapping": "one_to_one", "scope": "descriptors_not_ns3_execution"}))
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
            result = generate_migrations(args.trace, config, read_cache_config(args.cache_config),
                                         read_migration_config(args.migration_config), args.limit)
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
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(manifest["summary"], sort_keys=True))


if __name__ == "__main__":
    main()

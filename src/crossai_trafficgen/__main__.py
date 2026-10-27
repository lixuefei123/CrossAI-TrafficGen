"""Command-line workload generation; no external runtime dependencies."""

import argparse
import json
from pathlib import Path

from .mooncake import generate_workload, read_config
from .transactions import write_transactions
from .cache_replay import replay_cache
from .kv_cache import read_cache_config, trace_statistics
from .mooncake import read_requests, _sha256
from .experiments import run_sweep
from .calibration import evaluate_measurements, verify_kv_storage


def main() -> None:
    parser = argparse.ArgumentParser(prog="crossai-trafficgen")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("mooncake", "Model full KV transfers from FAST25 JSONL"),
        ("mooncake-cache", "Offline finite-cache reference replay (not STORM)"),
        ("mooncake-stats", "Observed trace statistics without a cache deployment model"),
        ("mooncake-sweep", "Explicit placement/capacity/timing sensitivity scenarios"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--trace", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True, help="New directory; never overwrites existing results")
        command.add_argument("--limit", type=int, help="Read only the first N requests")
        if name != "mooncake-stats":
            command.add_argument("--config", type=Path, required=True)
        if name in ("mooncake-cache", "mooncake-sweep"):
            command.add_argument("--cache-config", type=Path, required=True)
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

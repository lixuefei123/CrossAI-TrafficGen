"""Command-line workload generation; no external runtime dependencies."""

import argparse
import json
from pathlib import Path

from .mooncake import generate_workload, read_config
from .transactions import write_transactions


def main() -> None:
    parser = argparse.ArgumentParser(prog="crossai-trafficgen")
    commands = parser.add_subparsers(dest="command", required=True)
    mooncake = commands.add_parser("mooncake", help="Model full KV transfers from FAST25 JSONL")
    mooncake.add_argument("--trace", type=Path, required=True)
    mooncake.add_argument("--config", type=Path, required=True)
    mooncake.add_argument("--output-dir", type=Path, required=True, help="New directory; never overwrites existing results")
    mooncake.add_argument("--limit", type=int, help="Read only the first N requests")
    args = parser.parse_args()
    try:
        if args.output_dir.exists():
            raise ValueError("output directory already exists; choose a new directory")
        config = read_config(args.config)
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
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(manifest["summary"], sort_keys=True))


if __name__ == "__main__":
    main()

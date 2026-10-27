"""Verify frozen inputs and regenerate offline golden outputs without network."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "baselines/v0.2.0"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-toolchain", action="store_true", help="Also check all conditional baseline dependency pins")
    parser.add_argument("--public-trace", type=Path, help="Optionally verify the pinned full Conversation file, without downloading it")
    args = parser.parse_args()
    index = json.loads((BASELINE / "baseline.json").read_text())
    if args.require_toolchain:
        from packaging.requirements import Requirement
        for line in (ROOT / "requirements-baseline.txt").read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate():
                if version(requirement.name) not in requirement.specifier:
                    raise ValueError(f"toolchain pin mismatch: {requirement.name}")
        if version("crossai-trafficgen") != "0.2.0":
            raise ValueError("baseline package version mismatch")
    for name, expected in index["input_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"frozen input changed: {name}")
    with tempfile.TemporaryDirectory(prefix="crossai-baseline-") as temporary:
        temporary = Path(temporary)
        for profile in index["profiles"]:
            destination = temporary / profile["name"]
            command = [sys.executable, "-m", "crossai_trafficgen", profile["command"],
                       "--trace", str(ROOT / profile["trace"]),
                       "--config", str(ROOT / profile["config"]), "--output-dir", str(destination)]
            if "cache_config" in profile:
                command += ["--cache-config", str(ROOT / profile["cache_config"])]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
        for name, expected in index["output_sha256"].items():
            if digest(BASELINE / name) != expected:
                raise ValueError(f"golden artifact changed: {name}")
            generated = temporary / name
            if digest(generated) != expected or generated.read_bytes() != (BASELINE / name).read_bytes():
                raise ValueError(f"generated output differs from baseline: {name}")
    subprocess.run([sys.executable, "-m", "crossai_trafficgen", "validate-transactions",
                    "--transactions", str(ROOT / "configs/transactions.v1.example.jsonl"),
                    "--completions", str(ROOT / "configs/completions.v1.example.jsonl")],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    if args.public_trace:
        from crossai_trafficgen.cache_replay import replay_cache
        from crossai_trafficgen.kv_cache import read_cache_config
        from crossai_trafficgen.mooncake import read_config
        expected = index["public_conversation_reference"]
        if digest(args.public_trace) != expected["sha256"]:
            raise ValueError("public trace differs from pinned upstream content")
        items, records, manifest, report = replay_cache(
            args.public_trace, read_config(ROOT / "configs/mooncake.llama31-8b.example.json"),
            read_cache_config(ROOT / "configs/cache.reference.example.json"))
        actual = {"requests": len(records), "transactions": len(items),
                  "baseline_full_kv_bytes": report["baseline_full_kv_bytes"],
                  "transfer_payload_bytes": report["transfer_payload_bytes"],
                  "saved_payload_bytes": report["saved_payload_bytes"]}
        if actual != expected["summary"]:
            raise ValueError("public trace reference summary mismatch")
    print(json.dumps({"baseline": index["tag"], "golden_files": len(index["output_sha256"]),
                      "python": platform.python_version(), "public_trace_checked": bool(args.public_trace),
                      "scope": "generator_and_interface_not_ns3_or_STORM"}))


if __name__ == "__main__":
    main()

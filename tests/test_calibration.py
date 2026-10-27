import json
from pathlib import Path
import subprocess
import sys

import pytest

from crossai_trafficgen.calibration import evaluate_measurements, verify_kv_storage
from crossai_trafficgen.mooncake import read_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/mooncake.llama31-8b.example.json"
MEASUREMENTS = ROOT / "tests/fixtures/measurements.synthetic.json"


def test_cpu_storage_probe():
    report = verify_kv_storage(read_config(CONFIG).model)
    assert report["all_match"]
    assert report["samples"][0]["allocated_payload_bytes"] == 131072
    assert report["status"] == "mechanical_cpu_storage_check"


def test_known_coefficients_and_synthetic_label():
    report = evaluate_measurements(MEASUREMENTS, read_config(CONFIG))
    assert report["status"] == "synthetic_test_not_calibrated"
    assert report["reports"]["prefill_ns"]["parameters"] == {"fixed_ns":100,"ns_per_token":10}
    assert report["reports"]["decode_ns"]["parameters"] == {"fixed_ns":50,"ns_per_token":20}
    assert all(r["validation_mae"] == 0 for r in report["reports"].values())


def test_held_out_error_does_not_change_fit(tmp_path):
    data = json.loads(MEASUREMENTS.read_text())
    data["samples"][2]["value"] = 3200
    path = tmp_path / "measure.json"
    path.write_text(json.dumps(data))
    report = evaluate_measurements(path, read_config(CONFIG))["reports"]["prefill_ns"]
    assert report["parameters"] == {"fixed_ns":100,"ns_per_token":10}
    assert report["validation_mape"] == .5


@pytest.mark.parametrize("mutation", ["empty", "no_holdout", "duplicate_id", "cache_hit", "dtype", "model", "decode_context"])
def test_bad_measurements(tmp_path, mutation):
    data = json.loads(MEASUREMENTS.read_text())
    if mutation == "empty": data["samples"] = []
    elif mutation == "no_holdout":
        for row in data["samples"]: row["split"] = "fit"
    elif mutation == "duplicate_id": data["samples"][1]["id"] = data["samples"][0]["id"]
    elif mutation == "cache_hit": data["samples"][0]["prefix_hit_tokens"] = 1
    elif mutation == "dtype": data["provenance"]["kv_dtype"] = "fp32"
    elif mutation == "model": data["provenance"]["model"] = "other"
    else: data["samples"][4]["input_tokens"] = 999
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        evaluate_measurements(path, read_config(CONFIG))


def test_calibration_cli(tmp_path):
    base = [sys.executable,"-m","crossai_trafficgen"]
    for name in ("calibrate", "kv-verify"):
        args = [name, "--config", str(CONFIG), "--output-dir", str(tmp_path / name)]
        if name == "calibrate": args += ["--measurements", str(MEASUREMENTS)]
        subprocess.run(base + args, check=True, capture_output=True)
        assert (tmp_path / name / "report.json").exists()


def test_transfer_fit_and_simulation_label(tmp_path):
    data = json.loads(MEASUREMENTS.read_text())
    data["provenance"]["source_type"] = "simulated"
    data["samples"] = [
        {"id":str(i),"split":"fit" if i < 2 else "validation", "kind":"transfer_ns",
         "payload_bytes":size,"concurrency":1,"value":100 + 2 * size}
        for i, size in enumerate((1000, 2000, 1500, 3000))]
    path = tmp_path / "transfer.json"
    path.write_text(json.dumps(data))
    result = evaluate_measurements(path, read_config(CONFIG))
    assert result["status"] == "simulation_measurements_evaluated"
    report = result["reports"]["transfer_ns"]
    assert report["parameters"] == {"fixed_ns":100,"ns_per_byte":2,"effective_bandwidth_bps":4_000_000_000}
    assert report["validation_mae"] == 0
    assert report["samples"][-1]["outside_fit_range"]


def test_negative_intercept_fit_is_constrained(tmp_path):
    data = json.loads(MEASUREMENTS.read_text())
    data["samples"] = data["samples"][:3]
    data["samples"][0]["value"] = 1
    data["samples"][1]["value"] = 1000
    path = tmp_path / "nonnegative.json"
    path.write_text(json.dumps(data))
    params = evaluate_measurements(path, read_config(CONFIG))["reports"]["prefill_ns"]["parameters"]
    assert params["fixed_ns"] >= 0 and params["ns_per_token"] >= 0

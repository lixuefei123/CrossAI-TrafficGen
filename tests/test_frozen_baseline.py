from pathlib import Path
import subprocess
import sys


def test_frozen_outputs_regenerate_byte_for_byte():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts/verify_baseline.py")], cwd=root,
                   check=True, capture_output=True, text=True)

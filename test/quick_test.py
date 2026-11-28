#!/usr/bin/env python3
"""Quick end-to-end check: two synthetic models + one real target.

Usage:
    python quick_test.py              # all three checks (synthetic + real)
    python quick_test.py --skip-real  # synthetic only

The real-data check uses the packaged 13-target certification data (N3, the
smallest target) with a small bootstrap count (10), so it needs no network access and
finishes quickly.
"""

import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).parent

TESTS = [
    ("Sigmoid", [sys.executable, "run_test_plan.py",
                 "--model", "Sigmoid", "--bootstrap-n", "10"]),
    ("Gaussian Ring", [sys.executable, "run_test_plan.py",
                       "--model", "Gaussian Ring", "--bootstrap-n", "10"]),
    ("Real Pipeline", [sys.executable, "run_test_plan_real.py",
                       "--only", "N3", "--n-bootstrap", "10",
                       "--out", str(_HERE / "test_plots_real" / "quick_test")]),
]


def main() -> int:
    skip_real = "--skip-real" in sys.argv
    total = 0
    failed = []

    for name, cmd in TESTS:
        if skip_real and name == "Real Pipeline":
            print(f"\n\u23ed  Skipping: {name}\n")
            continue

        total += 1
        print(f"\n{'=' * 60}")
        print(f"[{total}/{len(TESTS)}] Running: {name}")
        print(f"  {' '.join(cmd)}")
        print(f"{'=' * 60}\n")

        t0 = time.time()
        result = subprocess.run(cmd, cwd=_HERE)
        elapsed = time.time() - t0

        if result.returncode != 0:
            print(f"\n  FAIL: {name} (exit {result.returncode}, {elapsed:.0f}s)")
            failed.append(name)
        else:
            print(f"\n  PASS: {name} ({elapsed:.0f}s)")

    print(f"\n{'=' * 60}")
    print(f"Summary: {total - len(failed)}/{total} passed")
    if failed:
        print(f"Failed: {', '.join(failed)}")
        return 1
    print("All tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

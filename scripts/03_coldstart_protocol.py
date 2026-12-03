#!/usr/bin/env python
"""Build the A2 cold-start splits and verify them; exits with status 1 if any leakage check fails."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.config import load_dataset_cfg, load_paths, load_protocol_cfg  # noqa: E402
from care_coldstart.protocol import run_protocol  # noqa: E402


def main() -> int:
    paths = load_paths()
    tables = run_protocol(
        paths["CACHE_ROOT"],
        paths["RESULTS_ROOT"] / "03_protocol",
        load_dataset_cfg(),
        load_protocol_cfg(),
        paths["RESULTS_ROOT"] / "01_hygiene",
    )
    checks = tables["leakage_checks"]
    failed = checks[~checks["all_pass"]]
    if len(failed):
        print(f"LEAKAGE CHECK FAILED for {len(failed)} split(s); see 03_protocol/leakage_checks.csv")
        print(failed.to_string(index=False))
        return 1
    print(f"{len(checks)} splits built; every leakage check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

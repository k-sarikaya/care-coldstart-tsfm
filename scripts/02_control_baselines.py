#!/usr/bin/env python
"""Run A1 control baselines and CARE-score variants."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.baselines import run_baselines  # noqa: E402
from care_coldstart.config import load_dataset_cfg, load_paths  # noqa: E402


def main() -> int:
    paths = load_paths()
    run_baselines(
        paths["CACHE_ROOT"],
        paths["RESULTS_ROOT"] / "02_baselines",
        load_dataset_cfg(),
        paths["RESULTS_ROOT"] / "01_hygiene",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Run train-only data-hygiene checks against the Parquet cache."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.config import load_dataset_cfg, load_paths  # noqa: E402
from care_coldstart.hygiene import run_hygiene  # noqa: E402


def main() -> int:
    paths = load_paths()
    run_hygiene(paths["CACHE_ROOT"], paths["RESULTS_ROOT"] / "01_hygiene", load_dataset_cfg())
    return 0


if __name__ == "__main__":
    sys.exit(main())

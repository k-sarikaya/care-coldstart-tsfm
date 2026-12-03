#!/usr/bin/env python
"""Check each dataset file's time axis against the other turbines of its farm (A2.3)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.alignment import build_report, check_alignment  # noqa: E402
from care_coldstart.config import load_dataset_cfg, load_paths  # noqa: E402


def main() -> int:
    paths = load_paths()
    out_dir = paths["RESULTS_ROOT"] / "03_protocol" / "alignment"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = check_alignment(paths["CACHE_ROOT"], load_dataset_cfg())
    table.to_csv(out_dir / "alignment.csv", index=False)
    versions_path = paths["RESULTS_ROOT"] / "03_protocol" / "duplicates_deep" / "dup_version_groups.csv"
    versions = pd.read_csv(versions_path, dtype={"asset": str}) if versions_path.exists() else None
    text = build_report(table, versions)
    print(text)
    (out_dir / "report_a2_3.md").write_text("```text\n" + text + "\n```\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

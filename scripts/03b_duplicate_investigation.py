#!/usr/bin/env python
"""Investigate why copies of the same turbine and timestamp disagree across dataset files (A2.2)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.config import load_dataset_cfg, load_paths  # noqa: E402
from care_coldstart.duplicates_deep import build_report, investigate  # noqa: E402


def main() -> int:
    paths = load_paths()
    protocol_dir = paths["RESULTS_ROOT"] / "03_protocol"
    out_dir = protocol_dir / "duplicates_deep"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in investigate(paths["CACHE_ROOT"], protocol_dir, load_dataset_cfg()).items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    text = build_report(out_dir)
    print(text)
    (out_dir / "report_a2_2.md").write_text("```text\n" + text + "\n```\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

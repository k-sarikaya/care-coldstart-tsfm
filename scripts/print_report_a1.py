#!/usr/bin/env python
"""Print the A1 data report from 01_hygiene and 02_baselines outputs."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.a1_report import build_report  # noqa: E402
from care_coldstart.config import load_paths  # noqa: E402


def main() -> int:
    text = build_report(load_paths()["RESULTS_ROOT"])
    print(text)
    out = load_paths()["RESULTS_ROOT"] / "02_baselines" / "report_a1.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("```text\n" + text + "\n```\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

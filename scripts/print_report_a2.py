#!/usr/bin/env python
"""Print the A2 data report from 03_protocol outputs."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.a2_report import build_report  # noqa: E402
from care_coldstart.config import load_paths  # noqa: E402


def main() -> int:
    results = load_paths()["RESULTS_ROOT"]
    text = build_report(results)
    print(text)
    out = results / "03_protocol" / "report_a2.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("```text\n" + text + "\n```\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Print the A0 data report built only from files in RESULTS_ROOT/00_audit/."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.config import audit_dir, load_paths  # noqa: E402
from care_coldstart.report import build_report  # noqa: E402


def main() -> int:
    out = audit_dir(load_paths())
    text = build_report(out)
    print(text)
    (out / "report_a0.md").write_text("```text\n" + text + "\n```\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

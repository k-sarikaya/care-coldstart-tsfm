#!/usr/bin/env python
"""Audit the Parquet cache; outputs go to RESULTS_ROOT/00_audit/."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.audit import run_audit  # noqa: E402
from care_coldstart.config import audit_dir, load_dataset_cfg, load_paths  # noqa: E402


def main() -> int:
    paths, cfg = load_paths(), load_dataset_cfg()
    out = audit_dir(paths)
    run_audit(paths["CACHE_ROOT"], out, cfg)
    print(f"[audit] outputs written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Convert every dataset CSV under DATA_ROOT to zstd Parquet in CACHE_ROOT."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.config import audit_dir, load_dataset_cfg, load_paths  # noqa: E402
from care_coldstart.convert import convert_all, storage_summary  # noqa: E402


def main() -> int:
    paths, cfg = load_paths(), load_dataset_cfg()
    manifest = convert_all(paths["DATA_ROOT"], paths["CACHE_ROOT"], cfg)
    if manifest.empty:
        print("[convert] no dataset CSV files found under DATA_ROOT", file=sys.stderr)
        return 1
    out = audit_dir(paths) / "storage.csv"
    storage_summary(manifest).to_csv(out, index=False)
    print(f"[convert] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Environment facts (Python, GPU, free disk space) recorded for the A0 report."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _free(p: Path) -> int | None:
    while not p.exists():
        if p.parent == p:
            return None
        p = p.parent
    return shutil.disk_usage(p).free


def _gpu() -> str:
    if shutil.which("nvidia-smi") is None:
        return "none"
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True)
        return res.stdout.strip() or "none"
    except (subprocess.SubprocessError, OSError):
        return "none"


def collect(paths: dict[str, Path]) -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": _gpu(),
        "free_bytes_data_root": _free(paths["DATA_ROOT"]),
        "free_bytes_drive_cache": _free(paths["CACHE_ROOT"]),
        "data_root": str(paths["DATA_ROOT"]),
        "cache_root": str(paths["CACHE_ROOT"]),
    }


def main() -> int:
    from .config import audit_dir, load_paths
    paths = load_paths()
    info = collect(paths)
    out = audit_dir(paths) / "environment.json"
    out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    for k, v in info.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

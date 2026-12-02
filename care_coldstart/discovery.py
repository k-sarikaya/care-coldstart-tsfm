"""Locating farms, dataset files and documentation inside a CARE-like directory tree."""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path


def find_farms(root: Path, cfg: dict) -> list[Path]:
    """A farm is any directory that directly contains the event_info file."""
    name = cfg["layout"]["event_info_filename"]
    farms = []
    for dirpath, _dirs, files in os.walk(root):
        if name in files:
            farms.append(Path(dirpath))
    return sorted(farms, key=lambda p: p.name)


def farm_datasets(farm_dir: Path, cfg: dict, suffix: str) -> list[Path]:
    d = farm_dir / cfg["layout"]["datasets_subdir"]
    if not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if p.suffix == suffix), key=lambda p: _natural_key(p.stem))


def _natural_key(s: str):
    return (0, int(s), s) if s.isdigit() else (1, 0, s)


def find_docs(root: Path, cfg: dict) -> list[Path]:
    """Text documentation files (README etc.) up to doc_max_depth, outside dataset folders."""
    layout = cfg["layout"]
    skip = layout["datasets_subdir"]
    max_depth = layout["doc_max_depth"]
    found = []
    for dirpath, dirs, files in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        depth = len(rel.parts)
        dirs[:] = [d for d in dirs if d != skip and not d.startswith("_docs")] if depth < max_depth else []
        for f in files:
            if any(fnmatch.fnmatch(f, g) for g in layout["doc_globs"]):
                found.append(Path(dirpath) / f)
    return sorted(found)

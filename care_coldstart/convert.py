"""CSV -> Parquet (zstd) conversion into the cache with an idempotency manifest."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .discovery import farm_datasets, find_docs, find_farms

MANIFEST_NAME = "conversion_manifest.csv"
MANIFEST_COLS = ["farm", "dataset", "csv_bytes", "csv_rows", "parquet_bytes", "timestamp_parsed"]


def _load_manifest(cache_root: Path) -> dict:
    p = cache_root / MANIFEST_NAME
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype={"farm": str, "dataset": str})
    return {(r.farm, r.dataset): r._asdict() for r in df.itertuples(index=False)}


def _up_to_date(entry: dict | None, csv_path: Path, pq_path: Path) -> bool:
    if entry is None or not pq_path.exists():
        return False
    if int(entry["csv_bytes"]) != csv_path.stat().st_size:
        return False
    return pq.ParquetFile(pq_path).metadata.num_rows == int(entry["csv_rows"])


def convert_all(data_root: Path, cache_root: Path, cfg: dict, log=print) -> pd.DataFrame:
    sep, enc = cfg["csv"]["sep"], cfg["csv"]["encoding"]
    tcol = cfg["columns"]["time"]
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(cache_root)

    for farm_dir in find_farms(data_root, cfg):
        farm = farm_dir.name
        out_farm = cache_root / farm
        (out_farm / cfg["layout"]["datasets_subdir"]).mkdir(parents=True, exist_ok=True)
        for name in (cfg["layout"]["event_info_filename"], cfg["layout"]["feature_description_filename"]):
            if (farm_dir / name).exists():
                shutil.copyfile(farm_dir / name, out_farm / name)
        for csv_path in farm_datasets(farm_dir, cfg, ".csv"):
            pq_path = out_farm / cfg["layout"]["datasets_subdir"] / (csv_path.stem + ".parquet")
            key = (farm, csv_path.stem)
            if _up_to_date(manifest.get(key), csv_path, pq_path):
                log(f"[convert] up to date: {farm}/{csv_path.name}")
                continue
            df = pd.read_csv(csv_path, sep=sep, encoding=enc, low_memory=False)
            parsed = 0
            if tcol in df.columns:
                try:
                    df[tcol] = pd.to_datetime(df[tcol])
                    parsed = 1
                except (ValueError, TypeError):
                    parsed = 0  # kept as written; the audit reports it
            tmp = pq_path.with_suffix(".parquet.part")
            df.to_parquet(tmp, compression="zstd", index=False)
            os.replace(tmp, pq_path)
            manifest[key] = {"farm": farm, "dataset": csv_path.stem, "csv_bytes": csv_path.stat().st_size,
                             "csv_rows": len(df), "parquet_bytes": pq_path.stat().st_size,
                             "timestamp_parsed": parsed}
            log(f"[convert] {farm}/{csv_path.name}: {len(df)} rows")

    docs_dir = cache_root / "_docs"
    for doc in find_docs(data_root, cfg):
        target = docs_dir / doc.relative_to(data_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(doc, target)

    df = pd.DataFrame(list(manifest.values()), columns=MANIFEST_COLS).sort_values(["farm", "dataset"])
    df.to_csv(cache_root / MANIFEST_NAME, index=False)
    return df


def storage_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "kind": ["csv", "parquet_zstd"],
        "n_files": [len(manifest), len(manifest)],
        "total_bytes": [int(manifest["csv_bytes"].sum()), int(manifest["parquet_bytes"].sum())],
    })

"""Diagnostics for timestamps that occur in more than one dataset of the same turbine.

For every pair of datasets that share a turbine, the rows with a common timestamp
are compared: status, partition, and the values of a fixed, evenly spaced subset
of sensor columns (the same subset for every dataset of a farm). Nothing here
changes the data; the outputs only describe how far the copies agree.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .discovery import farm_datasets, find_farms
from .hygiene import feature_columns


PAIR_COLUMNS = [
    "farm", "asset", "dataset_a", "dataset_b", "n_shared_timestamps", "n_status_differ",
    "n_columns_compared", "n_cells_compared", "n_cells_differ", "n_cells_nan_vs_value",
    "n_rows_sensor_differ", "n_rows_status_and_sensor_differ", "max_abs_diff", "partition_pairs",
]


def _sensor_subset(path: Path, cfg: dict, max_columns: int) -> list[str]:
    schema = pq.read_schema(path)
    numeric = [
        field.name for field in schema
        if field.name in feature_columns(schema.names, cfg)
        and (pd.api.types.is_numeric_dtype(field.type.to_pandas_dtype()))
    ]
    if len(numeric) <= max_columns:
        return numeric
    index = np.unique(np.linspace(0, len(numeric) - 1, max_columns).round().astype(int))
    return [numeric[i] for i in index]


def duplicate_diagnostics(cache_root: Path, cfg: dict, max_columns: int = 40,
                          atol: float = 1e-9) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = cfg["columns"]
    tcol, acol, pcol, scol = columns["time"], columns["asset"], columns["partition"], columns["status"]
    pair_rows, status_rows = [], []
    for farm_dir in find_farms(cache_root, cfg):
        farm = farm_dir.name
        paths = farm_datasets(farm_dir, cfg, ".parquet")
        if not paths:
            continue
        sensors = _sensor_subset(paths[0], cfg, max_columns)
        frames, assets = {}, {}
        for path in paths:
            present = set(pq.read_schema(path).names)
            wanted = [tcol, acol, pcol, scol] + [c for c in sensors if c in present]
            frame = pd.read_parquet(path, columns=wanted)
            frame["_ts"] = pd.to_datetime(frame[tcol], errors="coerce")
            frames[path.stem] = frame.drop(columns=[tcol]).drop_duplicates("_ts").set_index("_ts")
            assets[path.stem] = str(frame[acol].dropna().iloc[0]) if frame[acol].notna().any() else ""
        by_asset: dict[str, list[str]] = {}
        for dataset, asset in assets.items():
            by_asset.setdefault(asset, []).append(dataset)
        for asset, members in sorted(by_asset.items()):
            for left, right in combinations(members, 2):
                a, b = frames[left], frames[right]
                shared = a.index.intersection(b.index)
                row = {"farm": farm, "asset": asset, "dataset_a": left, "dataset_b": right,
                       "n_shared_timestamps": len(shared)}
                if len(shared) == 0:
                    pair_rows.append(row)
                    continue
                a, b = a.loc[shared], b.loc[shared]
                sa = pd.to_numeric(a[scol], errors="coerce")
                sb = pd.to_numeric(b[scol], errors="coerce")
                status_differ = ~((sa == sb) | (sa.isna() & sb.isna()))
                cols = [c for c in sensors if c in a.columns and c in b.columns]
                va = a[cols].to_numpy(dtype=float)
                vb = b[cols].to_numpy(dtype=float)
                same = np.isclose(va, vb, rtol=0.0, atol=atol) | (np.isnan(va) & np.isnan(vb))
                diff = np.where(np.isnan(va) | np.isnan(vb), np.nan, np.abs(va - vb))
                row_differ = ~same.all(axis=1)
                combos = (a[pcol].astype(str) + "/" + b[pcol].astype(str)).value_counts()
                row.update({
                    "n_status_differ": int(status_differ.sum()),
                    "n_columns_compared": len(cols),
                    "n_cells_compared": int(same.size),
                    "n_cells_differ": int((~same).sum()),
                    "n_cells_nan_vs_value": int((np.isnan(va) ^ np.isnan(vb)).sum()),
                    "n_rows_sensor_differ": int(row_differ.sum()),
                    "n_rows_status_and_sensor_differ": int((status_differ.to_numpy() & row_differ).sum()),
                    "max_abs_diff": float(np.nanmax(diff)) if np.isfinite(diff).any() else np.nan,
                    "partition_pairs": "|".join(f"{k}:{v}" for k, v in combos.items()),
                })
                pair_rows.append(row)
                if status_differ.any():
                    counts = pd.DataFrame({"status_a": sa[status_differ], "status_b": sb[status_differ]})
                    for (x, y), n in counts.value_counts().items():
                        status_rows.append({"farm": farm, "asset": asset, "dataset_a": left,
                                            "dataset_b": right, "status_a": x, "status_b": y, "n_rows": int(n)})
        del frames
    pairs = pd.DataFrame(pair_rows, columns=PAIR_COLUMNS)
    statuses = pd.DataFrame(status_rows, columns=["farm", "asset", "dataset_a", "dataset_b",
                                                  "status_a", "status_b", "n_rows"])
    return pairs, statuses

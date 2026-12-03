"""Why do copies of the same turbine and timestamp disagree across dataset files?

Reads 03_protocol/duplicate_pairs.csv and, for the pairs whose sensor values
differ, separates three explanations:

* version groups   - which files of a turbine are identical on their common timestamps;
* column fit       - per column, b = slope * a + intercept on the common timestamps
                     (slope 1 / intercept 0 / R2 1 means the same values);
* time shift       - per calendar month, the lag (in sampling intervals) at which the
                     two files agree best;
* other turbine    - whether a file that disagrees with its own turbine's other files
                     agrees with a file of a different turbine (wrong asset label).

Agreement is the fraction of compared cells that are equal (np.isclose with
rtol=atol=1e-6, NaN equal to NaN), over columns that are not constant in the
compared rows. Only diagnostics are written; no data are changed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .discovery import farm_datasets, find_farms
from .hygiene import feature_columns


def _numeric_sensors(path: Path, cfg: dict) -> list[str]:
    schema = pq.read_schema(path)
    keep = set(feature_columns(schema.names, cfg))
    return [f.name for f in schema if f.name in keep
            and pd.api.types.is_numeric_dtype(f.type.to_pandas_dtype())]


def _spaced(columns: list[str], limit: int) -> list[str]:
    if len(columns) <= limit:
        return list(columns)
    index = np.unique(np.linspace(0, len(columns) - 1, limit).round().astype(int))
    return [columns[i] for i in index]


def _load(path: Path, cfg: dict, columns: list[str]) -> pd.DataFrame:
    tcol = cfg["columns"]["time"]
    present = set(pq.read_schema(path).names)
    frame = pd.read_parquet(path, columns=[tcol] + [c for c in columns if c in present])
    frame.index = pd.to_datetime(frame.pop(tcol), errors="coerce")
    frame = frame[~frame.index.duplicated()].astype("float64")
    return frame


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, int, int]:
    """Equal-cell fraction over non-constant common columns of two row-aligned frames."""
    cols = [c for c in a.columns if c in b.columns]
    if not cols or len(a) == 0:
        return np.nan, 0, 0
    va, vb = a[cols].to_numpy(), b[cols].to_numpy()
    both = np.concatenate([va, vb])
    varying = np.nanstd(both, axis=0) > 0
    if not varying.any():
        return np.nan, 0, len(a)
    va, vb = va[:, varying], vb[:, varying]
    present = ~(np.isnan(va) & np.isnan(vb))
    same = (np.isclose(va, vb, rtol=1e-6, atol=1e-6) | (np.isnan(va) & np.isnan(vb))) & present
    n = int(present.sum())
    return (float(same.sum() / n) if n else np.nan), int(varying.sum()), len(a)


def _shifted(frame: pd.DataFrame, index: pd.DatetimeIndex, lag: int, step: pd.Timedelta) -> pd.DataFrame:
    out = frame.reindex(index + lag * step)
    out.index = index
    return out


def version_groups(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (farm, asset), group in pairs.groupby(["farm", "asset"]):
        members = sorted(set(group["dataset_a"]) | set(group["dataset_b"]), key=_natural)
        parent = {m: m for m in members}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for row in group.itertuples():
            if row.n_shared_timestamps > 0 and row.n_rows_sensor_differ == 0:
                parent[find(row.dataset_a)] = find(row.dataset_b)
        groups: dict[str, list[str]] = {}
        for m in members:
            groups.setdefault(find(m), []).append(m)
        ordered = sorted(groups.values(), key=lambda g: (-len(g), _natural(g[0])))
        for i, g in enumerate(ordered):
            rows.append({"farm": farm, "asset": asset, "version": i, "n_datasets": len(g),
                         "datasets": "|".join(sorted(g, key=_natural)), "n_versions": len(ordered)})
    return pd.DataFrame(rows)


def _natural(value):
    s = str(value)
    return (0, int(s), s) if s.isdigit() else (1, 0, s)


def investigate(cache_root: Path, protocol_dir: Path, cfg: dict, *, max_pair_columns: int = 120,
                max_lag_columns: int = 30, max_lag: int = 12, cross_sample: int = 3000,
                seed: int = 42) -> dict[str, pd.DataFrame]:
    pairs = pd.read_csv(protocol_dir / "duplicate_pairs.csv",
                        dtype={"dataset_a": str, "dataset_b": str, "asset": str})
    groups = version_groups(pairs)
    differing = pairs[(pairs["n_shared_timestamps"] > 0) & (pairs["n_rows_sensor_differ"] > 0)]
    paths = {(d.name, p.stem): p for d in find_farms(cache_root, cfg) for p in farm_datasets(d, cfg, ".parquet")}
    acol = cfg["columns"]["asset"]
    rng = np.random.default_rng(seed)
    column_rows, lag_rows, cross_rows = [], [], []

    for farm, farm_pairs in differing.groupby("farm"):
        farm_paths = {d: p for (f, d), p in paths.items() if f == farm}
        sensors = _numeric_sensors(next(iter(farm_paths.values())), cfg)
        pair_cols = _spaced(sensors, max_pair_columns)
        lag_cols = _spaced(sensors, max_lag_columns)

        for row in farm_pairs.itertuples():
            a = _load(farm_paths[row.dataset_a], cfg, pair_cols)
            b = _load(farm_paths[row.dataset_b], cfg, pair_cols)
            shared = a.index.intersection(b.index)
            step = pd.Series(a.index).sort_values().diff().median()
            sa, sb = a.loc[shared], b.loc[shared]
            for column in pair_cols:
                if column not in sa or column not in sb:
                    continue
                x, y = sa[column].to_numpy(), sb[column].to_numpy()
                ok = ~(np.isnan(x) | np.isnan(y))
                equal = np.isclose(x[ok], y[ok], rtol=1e-6, atol=1e-6)
                fit = {"slope": np.nan, "intercept": np.nan, "r2": np.nan}
                if ok.sum() > 2 and np.std(x[ok]) > 0:
                    slope, intercept = np.polyfit(x[ok], y[ok], 1)
                    resid = y[ok] - (slope * x[ok] + intercept)
                    total = np.sum((y[ok] - y[ok].mean()) ** 2)
                    fit = {"slope": slope, "intercept": intercept,
                           "r2": 1 - np.sum(resid ** 2) / total if total > 0 else np.nan}
                column_rows.append({
                    "farm": farm, "asset": row.asset, "dataset_a": row.dataset_a, "dataset_b": row.dataset_b,
                    "column": column, "n_rows": int(ok.sum()),
                    "frac_equal": float(equal.mean()) if ok.any() else np.nan,
                    "median_abs_diff": float(np.median(np.abs(x[ok] - y[ok]))) if ok.any() else np.nan,
                    **fit,
                })
            la, lb = a[[c for c in lag_cols if c in a]], b[[c for c in lag_cols if c in b]]
            months = pd.Series(shared.to_period("M").astype(str), index=shared)
            for month, stamps in months.groupby(months):
                index = pd.DatetimeIndex(stamps.index)
                scores = {}
                for lag in range(-max_lag, max_lag + 1):
                    shifted = _shifted(lb, index, lag, step)
                    covered = shifted.notna().any(axis=1).to_numpy()  # timestamp exists in file b
                    scores[lag] = (agreement(la.loc[index[covered]], shifted[covered])[0]
                                   if covered.sum() >= 10 else np.nan)
                valid = {k: v for k, v in scores.items() if not np.isnan(v)}
                best = max(valid, key=valid.get) if valid else np.nan
                lag_rows.append({
                    "farm": farm, "asset": row.asset, "dataset_a": row.dataset_a, "dataset_b": row.dataset_b,
                    "month": month, "n_rows": len(index), "agreement_lag0": scores.get(0, np.nan),
                    "best_lag_intervals": best, "agreement_best": valid.get(best, np.nan) if valid else np.nan,
                })
            del a, b, sa, sb

        # Cross-turbine check for every file involved in a disagreeing pair.
        involved = sorted(set(farm_pairs["dataset_a"]) | set(farm_pairs["dataset_b"]), key=_natural)
        frames = {d: _load(p, cfg, lag_cols) for d, p in farm_paths.items()}
        assets = {d: str(pd.read_parquet(p, columns=[acol])[acol].iloc[0]) for d, p in farm_paths.items()}
        for d in involved:
            base = frames[d]
            sample = base.index[np.sort(rng.choice(len(base), size=min(cross_sample, len(base)), replace=False))]
            step = pd.Series(base.index).sort_values().diff().median()
            for other, frame in frames.items():
                if other == d or frame.empty:
                    continue
                margin = max_lag * step
                if frame.index.max() < sample.min() - margin or frame.index.min() > sample.max() + margin:
                    continue
                best_lag, best_score, score0, n0 = np.nan, -1.0, np.nan, 0
                for lag in range(-max_lag, max_lag + 1):
                    shifted = _shifted(frame, sample, lag, step)
                    covered = shifted.notna().any(axis=1).to_numpy()
                    if covered.sum() < 100:
                        continue
                    score, _, n = agreement(base.loc[sample[covered]], shifted[covered])
                    if lag == 0:
                        score0, n0 = score, n
                    if not np.isnan(score) and score > best_score:
                        best_lag, best_score = lag, score
                if best_score < 0:
                    continue
                cross_rows.append({
                    "farm": farm, "dataset": d, "asset": assets[d], "other_dataset": other,
                    "other_asset": assets[other], "same_asset": assets[d] == assets[other],
                    "n_rows_lag0": n0, "agreement_lag0": score0,
                    "best_lag_intervals": best_lag, "agreement_best": best_score,
                })
        del frames

    return {
        "dup_version_groups": groups,
        "dup_pair_columns": pd.DataFrame(column_rows),
        "dup_pair_lags": pd.DataFrame(lag_rows),
        "dup_cross_asset": pd.DataFrame(cross_rows),
    }


def build_report(out_dir: Path) -> str:
    def read(name):
        path = out_dir / f"{name}.csv"
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(path, dtype={"dataset": str, "dataset_a": str, "dataset_b": str,
                                        "other_dataset": str, "asset": str, "other_asset": str})

    lines = ["=" * 60, "RAPOR A2.2 — VERİ (kopya uyuşmazlığı)", "=" * 60, ""]
    groups = read("dup_version_groups")
    lines.append("1. Türbin başına sürüm grupları (ortak zaman damgalarında birebir aynı dosyalar bir grup).")
    multi = groups[groups["n_versions"] > 1] if len(groups) else groups
    lines.append(multi.to_string(index=False) if len(multi) else "(birden çok sürümlü türbin yok)")

    cols = read("dup_pair_columns")
    lines.append("\n2. Uyuşmayan çiftlerde sütun bazında uyum (çift başına özet).")
    if len(cols):
        summary = cols.groupby(["farm", "asset", "dataset_a", "dataset_b"]).agg(
            n_columns=("column", "size"),
            cols_all_equal=("frac_equal", lambda s: int((s >= 0.999).sum())),
            cols_none_equal=("frac_equal", lambda s: int((s <= 0.001).sum())),
            median_frac_equal=("frac_equal", "median"),
            median_r2=("r2", "median"),
            median_slope=("slope", "median"),
        ).reset_index()
        lines.append(summary.to_string(index=False))
        top = cols.sort_values("frac_equal").groupby("farm").head(15)
        lines.append("\nEn az uyuşan sütunlar (çiftlik başına 15):")
        lines.append(top[["farm", "dataset_a", "dataset_b", "column", "frac_equal",
                          "median_abs_diff", "slope", "intercept", "r2"]].to_string(index=False))
    else:
        lines.append("(yok)")

    lags = read("dup_pair_lags")
    lines.append("\n3. Ay başına en iyi gecikme (aralık sayısı; 1 aralık = 10 dk).")
    if len(lags):
        lines.append(lags.to_string(index=False))
    else:
        lines.append("(yok)")

    cross = read("dup_cross_asset")
    lines.append("\n4. Uyuşmazlığa karışan her dosya için en iyi eşleşen 3 dosya (tüm türbinler, ±gecikme).")
    if len(cross):
        best = cross.sort_values("agreement_best", ascending=False).groupby(["farm", "dataset"]).head(3)
        lines.append(best.sort_values(["farm", "dataset", "agreement_best"], ascending=[True, True, False])
                     .to_string(index=False))
    else:
        lines.append("(yok)")
    return "\n".join(lines)

"""Does each dataset file sit on the farm's real time axis?

Turbines of one farm share the weather, so the daily mean wind speed (or power)
of a correctly time-stamped file correlates strongly, at lag 0, with the median
of the other turbines' files. For every file this module computes the Pearson
correlation between its daily series and that reference for day lags in
[-max_lag_days, max_lag_days], then refines the best day lag with hourly means.

Lag convention: corr(file(t), reference(t + lag)). A best lag of k days means
the file's value stamped t matches the farm at t + k.
Only diagnostics are written; no data are changed.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .discovery import farm_datasets, find_farms

SIGNAL_PATTERNS = (r"^wind_speed.*_avg$", r"^power.*_avg$", r".*_avg$")


def choose_signal(columns: list[str], patterns=SIGNAL_PATTERNS) -> str | None:
    for pattern in patterns:
        hits = sorted(c for c in columns if re.match(pattern, c))
        if hits:
            return hits[0]
    return None


def _corr(x: np.ndarray, y: np.ndarray, min_overlap: int) -> tuple[float, int]:
    ok = ~(np.isnan(x) | np.isnan(y))
    n = int(ok.sum())
    if n < min_overlap:
        return np.nan, n
    a, b = x[ok], y[ok]
    if a.std() == 0 or b.std() == 0:
        return np.nan, n
    return float(np.corrcoef(a, b)[0, 1]), n


def lag_scan(series: pd.Series, reference: pd.Series, lags, min_overlap: int, unit: pd.Timedelta):
    """Correlation of series(t) with reference(t + lag*unit) for each lag, on a common regular index."""
    start = min(series.index.min(), reference.index.min()) - max(abs(l) for l in lags) * unit
    end = max(series.index.max(), reference.index.max()) + max(abs(l) for l in lags) * unit
    index = pd.date_range(start.floor(unit), end.ceil(unit), freq=unit)
    s = series.reindex(index).to_numpy(dtype=float)
    r = reference.reindex(index).to_numpy(dtype=float)
    out = []
    for lag in lags:
        shifted = np.roll(r, -lag)  # shifted[i] = r[i + lag]; edges are NaN-padded below
        if lag > 0:
            shifted[-lag:] = np.nan
        elif lag < 0:
            shifted[:-lag] = np.nan
        out.append((lag, *_corr(s, shifted, min_overlap)))
    return pd.DataFrame(out, columns=["lag", "corr", "n"])


def check_alignment(cache_root: Path, cfg: dict, *, max_lag_days: int = 730, min_overlap_days: int = 60,
                    refine_hours: int = 36, min_overlap_hours: int = 24 * 30) -> pd.DataFrame:
    tcol, acol = cfg["columns"]["time"], cfg["columns"]["asset"]
    rows = []
    for farm_dir in find_farms(cache_root, cfg):
        paths = farm_datasets(farm_dir, cfg, ".parquet")
        if not paths:
            continue
        common = set(pq.read_schema(paths[0]).names)
        for p in paths[1:]:
            common &= set(pq.read_schema(p).names)
        signal = choose_signal(sorted(common))
        if signal is None:
            continue
        daily, hourly, assets = {}, {}, {}
        for p in paths:
            frame = pd.read_parquet(p, columns=[tcol, acol, signal])
            ts = pd.to_datetime(frame[tcol], errors="coerce")
            values = pd.Series(pd.to_numeric(frame[signal], errors="coerce").to_numpy(), index=ts).dropna()
            values = values[~values.index.duplicated()]
            daily[p.stem] = values.resample("1D").mean()
            hourly[p.stem] = values.resample("1h").mean()
            assets[p.stem] = str(frame[acol].iloc[0])
        for dataset in daily:
            others = [d for d in daily if assets[d] != assets[dataset]]
            if not others:
                continue
            ref_daily = pd.concat([daily[d] for d in others], axis=1).median(axis=1)
            ref_hourly = pd.concat([hourly[d] for d in others], axis=1).median(axis=1)
            scan = lag_scan(daily[dataset], ref_daily, range(-max_lag_days, max_lag_days + 1),
                            min_overlap_days, pd.Timedelta("1D")).dropna(subset=["corr"])
            row = {"farm": farm_dir.name, "dataset": dataset, "asset": assets[dataset], "signal": signal,
                   "first_day": daily[dataset].index.min().date(), "last_day": daily[dataset].index.max().date(),
                   "corr_lag0": np.nan, "best_lag_days": np.nan, "corr_best": np.nan, "corr_second_peak": np.nan,
                   "peak_z": np.nan, "best_lag_hours": np.nan, "corr_best_hourly": np.nan, "corr_lag0_hourly": np.nan}
            if len(scan):
                zero = scan[scan["lag"] == 0]
                best = scan.loc[scan["corr"].idxmax()]
                far = scan[(scan["lag"] - best["lag"]).abs() > 3]
                row.update({
                    "corr_lag0": float(zero["corr"].iloc[0]) if len(zero) else np.nan,
                    "best_lag_days": int(best["lag"]),
                    "corr_best": float(best["corr"]),
                    "corr_second_peak": float(far["corr"].max()) if len(far) else np.nan,
                    "peak_z": float((best["corr"] - scan["corr"].mean()) / scan["corr"].std())
                    if scan["corr"].std() > 0 else np.nan,
                })
                centre = int(best["lag"]) * 24
                fine = lag_scan(hourly[dataset], ref_hourly, range(centre - refine_hours, centre + refine_hours + 1),
                                min_overlap_hours, pd.Timedelta("1h")).dropna(subset=["corr"])
                if len(fine):
                    top = fine.loc[fine["corr"].idxmax()]
                    zero_h = fine[fine["lag"] == 0]
                    row.update({"best_lag_hours": int(top["lag"]), "corr_best_hourly": float(top["corr"]),
                                "corr_lag0_hourly": float(zero_h["corr"].iloc[0]) if len(zero_h) else np.nan})
            rows.append(row)
        del daily, hourly
    return pd.DataFrame(rows)


def build_report(table: pd.DataFrame, versions: pd.DataFrame | None = None) -> str:
    lines = ["=" * 60, "RAPOR A2.3 — VERİ (zaman ekseni doğrulama)", "=" * 60, ""]
    if table.empty:
        return "\n".join(lines + ["(sonuç yok)"])
    lines.append("Gecikme: dosyanın t anındaki değeri, çiftlik referansının t + gecikme anıyla eşleşir.")
    lines.append("Sinyal: " + ", ".join(f"{f}={s}" for f, s in table.groupby("farm")["signal"].first().items()))
    t = table.copy()
    if versions is not None and len(versions):
        odd = set()
        for v in versions[versions["version"] > 0].itertuples():
            odd |= {(v.farm, d) for d in str(v.datasets).split("|")}
        t["minority_version"] = [(f, str(d)) in odd for f, d in zip(t["farm"], t["dataset"])]
    lines.append("\n1. Çiftlik başına özet (0 gecikmede günlük korelasyon).")
    lines.append(t.groupby("farm").agg(
        n_files=("dataset", "size"),
        corr_lag0_median=("corr_lag0", "median"),
        corr_lag0_min=("corr_lag0", "min"),
        best_lag_nonzero=("best_lag_days", lambda s: int((s != 0).sum())),
    ).reset_index().to_string(index=False))
    lines.append("\n2. En iyi gecikmesi 0 olmayan ya da 0 gecikmede korelasyonu < 0.8 olan dosyalar.")
    flagged = t[(t["best_lag_days"] != 0) | (t["corr_lag0"] < 0.8) | t["corr_lag0"].isna()]
    cols = ["farm", "dataset", "asset", "first_day", "last_day", "corr_lag0", "best_lag_days", "corr_best",
            "corr_second_peak", "peak_z", "best_lag_hours", "corr_best_hourly"]
    if "minority_version" in t:
        cols.append("minority_version")
    lines.append(flagged[cols].to_string(index=False) if len(flagged) else "(yok)")
    lines.append("\n3. Tüm dosyalar.")
    lines.append(t[cols].to_string(index=False))
    return "\n".join(lines)

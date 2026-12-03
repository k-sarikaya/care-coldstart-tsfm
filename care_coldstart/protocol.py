"""A2 cold-start protocol.

For every dataset (one evaluation event) and every history window this module
defines three row sets, using metadata columns only (time, asset, partition,
status); sensor values are never read here:

* target history  - the last k days of the target dataset's training partition
                    before its first prediction timestamp (minus a gap), keeping
                    only normal-status rows outside every anomaly window of the
                    target turbine;
* source pool     - training rows of the *other* turbines of the same farm that
                    are strictly earlier than the target's first prediction
                    timestamp, normal status, outside every anomaly window of
                    their own turbine, de-duplicated over overlapping datasets;
* evaluation set  - the complete prediction partition of the target dataset.

``check_split`` re-verifies each materialised split from the rows themselves,
so a construction error shows up as a failed check rather than a silent leak.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .discovery import farm_datasets, find_farms
from .hygiene import read_event_info

FULL = "full"
META = ("ts", "asset", "partition", "status")

HISTORY_CHECKS = (
    "hist_before_cutoff",
    "hist_train_partition",
    "hist_target_asset",
    "hist_normal_status",
    "hist_normal_in_every_copy",
    "hist_outside_anomaly_windows",
    "hist_eval_disjoint",
)
SOURCE_CHECKS = (
    "source_asset_disjoint",
    "source_before_cutoff",
    "source_normal_status",
    "source_normal_in_every_copy",
    "source_outside_anomaly_windows",
    "source_partition",
    "source_no_duplicates",
    "source_majority_version_only",
)
EVAL_CHECKS = ("eval_full_prediction_partition",)


# --------------------------------------------------------------------------- helpers
def parse_window(value) -> pd.Timedelta | None:
    """Timedelta for a duration string; None for "full"."""
    if str(value).strip().lower() == FULL:
        return None
    return pd.Timedelta(str(value))


def normal_status(status: pd.Series, cfg: dict) -> pd.Series:
    """True where status is one of normal_status_values; non-numeric status raises."""
    numeric = pd.to_numeric(status, errors="raise")
    normal = [float(value) for value in cfg["normal_status_values"]]
    return numeric.astype(float).isin(normal)


def window_mask(asset: pd.Series, ts: pd.Series, windows: pd.DataFrame) -> pd.Series:
    """True for rows whose (asset, ts) falls inside any [win_start, win_end] of that asset."""
    mask = np.zeros(len(ts), dtype=bool)
    if len(ts) and len(windows):
        a = asset.to_numpy() if asset.map(type).eq(str).all() else asset.astype(str).to_numpy()
        t = ts.to_numpy()
        for w in windows.itertuples(index=False):
            if pd.isna(w.win_start) or pd.isna(w.win_end):
                continue
            mask |= (a == str(w.asset)) & (t >= w.win_start.to_datetime64()) & (t <= w.win_end.to_datetime64())
    return pd.Series(mask, index=ts.index)


def row_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([frame["asset"].astype(str).to_numpy(), frame["ts"].to_numpy()],
                                     names=["asset", "ts"])


def nonnormal_keys(meta: dict, farm: str, cfg: dict) -> tuple[pd.MultiIndex, dict]:
    """(asset, ts) keys that carry a non-normal status in at least one dataset of the farm.

    The same turbine and timestamp occurs in several dataset files whose status
    values do not always agree; a row counts as normal only if every copy is normal."""
    parts = [frame[["asset", "ts", "status"]] for (f, _d), frame in meta.items() if f == farm]
    allrows = pd.concat(parts, ignore_index=True)
    allrows["normal"] = normal_status(allrows["status"], cfg)
    grouped = allrows.groupby(["asset", "ts"], sort=False).agg(
        n_copies=("status", "size"), n_status=("status", "nunique"), all_normal=("normal", "all"))
    stats = {
        "farm": farm,
        "n_keys": len(grouped),
        "n_keys_multi_copy": int((grouped["n_copies"] > 1).sum()),
        "n_keys_status_disagree": int((grouped["n_status"] > 1).sum()),
        "n_keys_nonnormal_any_copy": int((~grouped["all_normal"]).sum()),
        "n_keys_disagree_with_nonnormal_copy":
            int(((~grouped["all_normal"]) & (grouped["n_status"] > 1)).sum()),
    }
    return grouped.index[~grouped["all_normal"].to_numpy()], stats


# --------------------------------------------------------------------------- loading
def read_metadata(cache_root: Path, cfg: dict, extra: list[str] | None = None,
                  farms: set[str] | None = None) -> dict[tuple[str, str], pd.DataFrame]:
    """Metadata columns of every cached dataset, renamed to ts/asset/partition/status.

    ``extra`` adds further columns (those present in a file) after the metadata columns;
    ``farms`` restricts the farms that are read."""
    import pyarrow.parquet as pq

    columns = cfg["columns"]
    rename = {columns["time"]: "ts", columns["asset"]: "asset",
              columns["partition"]: "partition", columns["status"]: "status"}
    meta = {}
    for farm_dir in find_farms(cache_root, cfg):
        if farms is not None and farm_dir.name not in farms:
            continue
        for path in farm_datasets(farm_dir, cfg, ".parquet"):
            present = set(pq.read_schema(path).names)
            more = [c for c in (extra or []) if c in present and c not in rename]
            frame = pd.read_parquet(path, columns=list(rename) + more).rename(columns=rename)
            frame["ts"] = pd.to_datetime(frame["ts"], errors="coerce")
            frame["asset"] = frame["asset"].astype(str)
            frame["partition"] = frame["partition"].astype(str)
            meta[(farm_dir.name, path.stem)] = frame[list(META) + more]
    return meta


def read_events(cache_root: Path, cfg: dict, meta: dict) -> pd.DataFrame:
    """event_info of every farm with asset ids filled from the dataset files where
    the event_info file lacks them (Wind Farm A ships without an asset_id column)."""
    ec = cfg["event_info_columns"]
    frames = []
    for farm_dir in find_farms(cache_root, cfg):
        farm = farm_dir.name
        raw = read_event_info(farm_dir / cfg["layout"]["event_info_filename"], cfg)
        events = pd.DataFrame({
            "farm": farm,
            "event_id": raw[ec["event_id"]].astype(str),
            "label": raw[ec["label"]].astype(str),
            "start": pd.to_datetime(raw[ec["start"]], errors="coerce"),
            "end": pd.to_datetime(raw[ec["end"]], errors="coerce"),
            "asset": raw[ec["asset"]].astype(str) if ec["asset"] in raw.columns else "",
        })
        fallback = {
            dataset: frame["asset"].dropna().iloc[0]
            for (f, dataset), frame in meta.items()
            if f == farm and frame["asset"].notna().any()
        }
        blank = events["asset"].eq("") | events["asset"].isna()
        events.loc[blank, "asset"] = events.loc[blank, "event_id"].map(fallback).fillna("")
        frames.append(events)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["farm", "event_id", "label", "start", "end", "asset"])


def exclusion_windows(events: pd.DataFrame, pcfg: dict) -> pd.DataFrame:
    """Anomaly events widened by the configured margins."""
    excl = pcfg["exclusion"]
    before = pd.Timedelta(str(excl["anomaly_margin_before"]))
    after = pd.Timedelta(str(excl["anomaly_margin_after"]))
    windows = events[events["label"].eq("anomaly")].copy()
    windows["win_start"] = windows["start"] - before
    windows["win_end"] = windows["end"] + after
    return windows[["farm", "asset", "event_id", "label", "start", "end", "win_start", "win_end"]].reset_index(drop=True)


# --------------------------------------------------------------------------- checks
def check_history(hist: pd.DataFrame, evaluation: pd.DataFrame, *, target_asset: str,
                  prediction_start: pd.Timestamp, gap: pd.Timedelta, windows: pd.DataFrame,
                  nonnormal: pd.MultiIndex, cfg: dict, pcfg: dict) -> dict:
    train_values = {str(v) for v in cfg["partition_train_values"]}
    status_required = bool(pcfg["exclusion"]["normal_status_only"])
    cutoff = prediction_start - gap
    shared = np.intersect1d(hist["ts"].to_numpy(), evaluation["ts"].to_numpy())
    return {
        "hist_before_cutoff": bool(hist.empty or hist["ts"].max() < cutoff),
        "hist_train_partition": bool(hist["partition"].isin(train_values).all()),
        "hist_target_asset": bool(hist["asset"].eq(str(target_asset)).all()),
        "hist_normal_status": bool(not status_required or normal_status(hist["status"], cfg).all()),
        "hist_normal_in_every_copy": bool(not status_required or not row_keys(hist).isin(nonnormal).any()),
        "hist_outside_anomaly_windows": bool(not window_mask(hist["asset"], hist["ts"], windows).any()),
        "hist_eval_disjoint": bool(len(shared) == 0),
    }


def check_source(source: pd.DataFrame, *, target_asset: str, prediction_start: pd.Timestamp,
                 windows: pd.DataFrame, nonnormal: pd.MultiIndex, cfg: dict, pcfg: dict,
                 excluded_datasets=frozenset()) -> dict:
    source_partitions = {str(v) for v in pcfg["source_pool"]["partitions"]}
    status_required = bool(pcfg["exclusion"]["normal_status_only"])
    return {
        "source_asset_disjoint": bool(not source["asset"].eq(str(target_asset)).any()),
        "source_before_cutoff": bool(source.empty or source["ts"].max() < prediction_start),
        "source_normal_status": bool(not status_required or normal_status(source["status"], cfg).all()),
        "source_normal_in_every_copy": bool(not status_required or not row_keys(source).isin(nonnormal).any()),
        "source_outside_anomaly_windows": bool(not window_mask(source["asset"], source["ts"], windows).any()),
        "source_partition": bool(source["partition"].isin(source_partitions).all()),
        "source_no_duplicates": bool(not source.duplicated(["asset", "ts"]).any()),
        "source_majority_version_only": bool(
            "src" not in source.columns or not source["src"].astype(str).isin(set(map(str, excluded_datasets))).any()
        ),
    }


def check_eval(evaluation: pd.DataFrame, *, target_asset: str, n_prediction_rows: int, cfg: dict) -> dict:
    pred_values = {str(v) for v in cfg["partition_prediction_values"]}
    return {
        "eval_full_prediction_partition": bool(
            len(evaluation) == n_prediction_rows
            and evaluation["partition"].isin(pred_values).all()
            and evaluation["asset"].eq(str(target_asset)).all()
        ),
    }


def check_split(hist: pd.DataFrame, source: pd.DataFrame, evaluation: pd.DataFrame, *,
                target_asset: str, prediction_start: pd.Timestamp, gap: pd.Timedelta,
                n_prediction_rows: int, windows: pd.DataFrame, nonnormal: pd.MultiIndex,
                cfg: dict, pcfg: dict, excluded_datasets=frozenset()) -> dict:
    """Verify a materialised split from its rows. Every value is True when the split is clean."""
    return {
        **check_history(hist, evaluation, target_asset=target_asset, prediction_start=prediction_start,
                        gap=gap, windows=windows, nonnormal=nonnormal, cfg=cfg, pcfg=pcfg),
        **check_source(source, target_asset=target_asset, prediction_start=prediction_start,
                       windows=windows, nonnormal=nonnormal, cfg=cfg, pcfg=pcfg,
                       excluded_datasets=excluded_datasets),
        **check_eval(evaluation, target_asset=target_asset, n_prediction_rows=n_prediction_rows, cfg=cfg),
    }


# --------------------------------------------------------------------------- core
def _source_pool(meta: dict, farm: str, windows: pd.DataFrame, nonnormal: pd.MultiIndex,
                 cfg: dict, pcfg: dict, excluded: frozenset = frozenset()) -> tuple[pd.DataFrame, dict]:
    partitions = {str(v) for v in pcfg["source_pool"]["partitions"]}
    members = [(d, frame) for (f, d), frame in meta.items() if f == farm]
    kept = [(d, frame) for d, frame in members if (farm, str(d)) not in excluded]
    parts = [frame[frame["partition"].isin(partitions)].assign(src=str(d)) for d, frame in kept]
    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(META))
    disagreements = int(
        raw.drop_duplicates(["asset", "ts", "status"]).duplicated(["asset", "ts"]).sum()
    )
    pool = raw.drop_duplicates(["asset", "ts"], keep="first").reset_index(drop=True)
    keep = ~window_mask(pool["asset"], pool["ts"], windows)
    other_copy = pd.Series(False, index=pool.index)
    if pcfg["exclusion"]["normal_status_only"]:
        own = normal_status(pool["status"], cfg)
        other_copy = own & row_keys(pool).isin(nonnormal)
        keep &= own & ~other_copy
    clean = pool[keep].sort_values(["ts", "asset"]).reset_index(drop=True)
    stats = {
        "farm": farm,
        "n_pool_rows_raw": len(raw),
        "n_pool_rows_dedup": len(pool),
        "n_pool_status_disagreements": disagreements,
        "n_pool_rows_excluded_other_copy_status": int((other_copy & ~window_mask(pool["asset"], pool["ts"], windows)).sum()),
        "n_pool_rows_clean": len(clean),
        "n_pool_assets": pool["asset"].nunique(),
        "n_pool_datasets": len(kept),
        "n_pool_datasets_excluded_version": len(members) - len(kept),
    }
    return clean, stats


def build_protocol(meta: dict, events: pd.DataFrame, cfg: dict, pcfg: dict,
                   excluded: set | None = None) -> dict[str, pd.DataFrame]:
    """``excluded``: (farm, dataset) files kept out of the source pool (minority sensor versions).
    They are still evaluated as targets and still count when deciding whether a status is normal in every copy."""
    excluded = frozenset(excluded or ())
    train_values = {str(v) for v in cfg["partition_train_values"]}
    pred_values = {str(v) for v in cfg["partition_prediction_values"]}
    gap = pd.Timedelta(str(pcfg["gap"]))
    lookback = parse_window(pcfg["source_pool"]["lookback"])
    if pcfg["source_pool"]["scope"] != "same_farm_other_assets":
        raise ValueError(f"unsupported source_pool.scope: {pcfg['source_pool']['scope']}")
    if pcfg["source_pool"]["time_cutoff"] != "target_prediction_start":
        raise ValueError(f"unsupported source_pool.time_cutoff: {pcfg['source_pool']['time_cutoff']}")
    histories = [(str(h), parse_window(h)) for h in pcfg["history_windows"]]
    short_fraction = float(pcfg["history_short_fraction"])
    all_windows = exclusion_windows(events, pcfg)

    split_rows, check_rows, dataset_rows, pool_rows, copy_rows = [], [], [], [], []
    for farm in sorted({f for f, _ in meta}):
        windows = all_windows[all_windows["farm"].eq(farm)]
        farm_events = events[events["farm"].eq(farm)]
        nonnormal, copy_stats = nonnormal_keys(meta, farm, cfg)
        copy_rows.append(copy_stats)
        pool, stats = _source_pool(meta, farm, windows, nonnormal, cfg, pcfg, excluded)
        farm_excluded = frozenset(d for f, d in excluded if f == farm)
        pool_rows.append(stats)
        for (f, dataset), m in sorted(meta.items(), key=lambda item: (item[0][0], _natural(item[0][1]))):
            if f != farm:
                continue
            train = m["partition"].isin(train_values)
            pred = m["partition"].isin(pred_values)
            assets = m["asset"].dropna().unique()
            asset = str(assets[0]) if len(assets) else ""
            pred_start, pred_end = m.loc[pred, "ts"].min(), m.loc[pred, "ts"].max()
            train_first, train_last = m.loc[train, "ts"].min(), m.loc[train, "ts"].max()
            interval = m["ts"].dropna().sort_values().diff().dropna().median()
            own = farm_events[farm_events["event_id"].eq(str(dataset))]
            own_label = own["label"].iloc[0] if len(own) else ""
            own_start = own["start"].iloc[0] if len(own) else pd.NaT
            own_end = own["end"].iloc[0] if len(own) else pd.NaT
            asset_windows = windows[windows["asset"].astype(str).eq(asset)]
            in_own = window_mask(m["asset"], m["ts"], asset_windows[asset_windows["event_id"].eq(str(dataset))])
            in_other = window_mask(m["asset"], m["ts"], asset_windows[asset_windows["event_id"].ne(str(dataset))])
            normal = normal_status(m["status"], cfg)
            other_copy_bad = pd.Series(row_keys(m).isin(nonnormal), index=m.index) & normal
            overlapping = farm_events[
                farm_events["asset"].astype(str).eq(asset)
                & farm_events["event_id"].ne(str(dataset))
                & (farm_events["start"] <= own_end)
                & (farm_events["end"] >= own_start)
            ]
            dataset_rows.append({
                "farm": farm, "dataset": dataset, "asset": asset, "event_label": own_label,
                "event_start": own_start, "event_end": own_end,
                "train_first": train_first, "train_last": train_last,
                "prediction_start": pred_start, "prediction_end": pred_end,
                "interval_seconds": interval.total_seconds() if pd.notna(interval) else np.nan,
                "single_asset": len(assets) == 1,
                "nat_timestamps": int(m["ts"].isna().sum()),
                "unknown_partition_rows": int((~train & ~pred).sum()),
                "train_before_prediction": bool(train_last < pred_start),
                "event_start_minus_prediction_start_days":
                    (own_start - pred_start) / pd.Timedelta("1D") if pd.notna(own_start) else np.nan,
                "n_train_rows_in_own_event": int((train & in_own).sum()),
                "n_train_rows_in_other_events": int((train & in_other).sum()),
                "overlapping_event_ids": "|".join(overlapping["event_id"].astype(str)),
                "overlapping_event_labels": "|".join(overlapping["label"].astype(str)),
            })

            evaluation = m[pred]
            source = pool[~pool["asset"].eq(asset) & (pool["ts"] < pred_start)]
            if lookback is not None:
                source = source[source["ts"] >= pred_start - lookback]
            source_assets = sorted(source["asset"].unique(), key=_natural)
            # Source and evaluation sets do not depend on the history window: check them once.
            fixed_checks = {
                **check_source(source, target_asset=asset, prediction_start=pred_start,
                               windows=windows, nonnormal=nonnormal, cfg=cfg, pcfg=pcfg,
                               excluded_datasets=farm_excluded),
                **check_eval(evaluation, target_asset=asset, n_prediction_rows=int(pred.sum()), cfg=cfg),
            }
            for label, length in histories:
                win_end = pred_start - gap
                win_start = train_first if length is None else win_end - length
                in_window = train & (m["ts"] >= win_start) & (m["ts"] < win_end)
                keep = in_window & ~in_own & ~in_other
                if pcfg["exclusion"]["normal_status_only"]:
                    keep &= normal & ~other_copy_bad
                hist = m[keep]
                nominal = (
                    int(round((win_end - win_start) / interval))
                    if pd.notna(interval) and interval > pd.Timedelta(0) and win_end > win_start else 0
                )
                fraction = len(hist) / nominal if nominal else np.nan
                split_rows.append({
                    "farm": farm, "dataset": dataset, "asset": asset, "event_label": own_label,
                    "history": label,
                    "history_start": win_start, "history_end": win_end,
                    "n_history_nominal": nominal,
                    "n_history_window_rows": int(in_window.sum()),
                    "n_history": len(hist),
                    "n_excluded_own_event": int((in_window & in_own).sum()),
                    "n_excluded_other_events": int((in_window & in_other).sum()),
                    "n_excluded_status": int((in_window & ~normal).sum()),
                    "n_excluded_status_other_copy": int((in_window & other_copy_bad).sum()),
                    "history_fraction": fraction,
                    "history_short": bool(nominal and fraction < short_fraction),
                    "prediction_start": pred_start, "prediction_end": pred_end,
                    "n_eval_rows": int(pred.sum()),
                    "n_source_rows": len(source),
                    "n_source_assets": len(source_assets),
                    "source_assets": "|".join(source_assets),
                    "source_first": source["ts"].min(), "source_last": source["ts"].max(),
                    "overlapping_event_ids": dataset_rows[-1]["overlapping_event_ids"],
                })
                checks = check_history(
                    hist, evaluation, target_asset=asset, prediction_start=pred_start,
                    gap=gap, windows=windows, nonnormal=nonnormal, cfg=cfg, pcfg=pcfg,
                )
                checks = {"farm": farm, "dataset": dataset, "history": label, **checks, **fixed_checks}
                checks["all_pass"] = all(checks[name] for name in HISTORY_CHECKS + SOURCE_CHECKS + EVAL_CHECKS)
                check_rows.append(checks)

    datasets = pd.DataFrame(dataset_rows)
    groups = (
        datasets.groupby(["farm", "asset"], sort=True)
        .agg(n_datasets=("dataset", "size"),
             datasets=("dataset", lambda s: "|".join(sorted(map(str, s), key=_natural))),
             n_anomaly=("event_label", lambda s: int(s.eq("anomaly").sum())),
             n_normal=("event_label", lambda s: int(s.eq("normal").sum())))
        .reset_index()
        if len(datasets) else pd.DataFrame()
    )
    return {
        "splits": pd.DataFrame(split_rows),
        "leakage_checks": pd.DataFrame(check_rows),
        "dataset_checks": datasets,
        "turbine_groups": groups,
        "pool_stats": pd.DataFrame(pool_rows),
        "status_copies": pd.DataFrame(copy_rows),
        "exclusion_windows": all_windows,
    }


def _natural(value):
    s = str(value)
    return (0, int(s), s) if s.isdigit() else (1, 0, s)


def consistency_with_hygiene(dataset_checks: pd.DataFrame, hygiene_dir: Path) -> pd.DataFrame:
    """Compare the train rows inside other anomaly events with the independently
    computed contaminating_train_rows of A1 (margins must be zero for equality)."""
    path = hygiene_dir / "train_contamination.csv"
    if not path.exists():
        return pd.DataFrame()
    hygiene = pd.read_csv(path, dtype={"dataset": str}, keep_default_na=False)
    merged = dataset_checks[["farm", "dataset", "n_train_rows_in_other_events"]].merge(
        hygiene[["farm", "dataset", "contaminating_train_rows"]], on=["farm", "dataset"], how="outer"
    )
    merged["contaminating_train_rows"] = pd.to_numeric(merged["contaminating_train_rows"], errors="coerce")
    merged["match"] = merged["n_train_rows_in_other_events"].eq(merged["contaminating_train_rows"])
    return merged


def run_protocol(cache_root: Path, out_dir: Path, cfg: dict, pcfg: dict, hygiene_dir: Path | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = read_metadata(cache_root, cfg)
    events = read_events(cache_root, cfg, meta)
    diag = pcfg.get("duplicate_diagnostics", {})
    rule = str(pcfg["source_pool"].get("version_rule", "all"))
    if rule not in ("all", "majority"):
        raise ValueError(f"unsupported source_pool.version_rule: {rule}")
    pairs = statuses = None
    if diag.get("enabled", True):
        from .duplicates import duplicate_diagnostics

        pairs, statuses = duplicate_diagnostics(cache_root, cfg, max_columns=int(diag.get("max_sensor_columns", 40)))
    if rule == "majority" and pairs is None:
        raise ValueError("source_pool.version_rule=majority needs duplicate_diagnostics.enabled=true")
    from .versions import excluded_datasets, file_roles

    roles = file_roles(pairs) if pairs is not None else pd.DataFrame()
    excluded = excluded_datasets(roles) if rule == "majority" else set()
    tables = build_protocol(meta, events, cfg, pcfg, excluded)
    margins_zero = (
        pd.Timedelta(str(pcfg["exclusion"]["anomaly_margin_before"])) == pd.Timedelta(0)
        and pd.Timedelta(str(pcfg["exclusion"]["anomaly_margin_after"])) == pd.Timedelta(0)
    )
    if hygiene_dir is not None and margins_zero:
        tables["consistency_with_hygiene"] = consistency_with_hygiene(tables["dataset_checks"], hygiene_dir)
    if pairs is not None:
        tables["duplicate_pairs"] = pairs
        tables["duplicate_status_pairs"] = statuses
        tables["file_versions"] = roles.assign(excluded_from_source_pool=roles["role"].isin(("minority", "tied")) & (rule == "majority")) \
            if len(roles) else roles
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / "protocol_config.yaml").write_text(
        yaml.safe_dump(pcfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return tables

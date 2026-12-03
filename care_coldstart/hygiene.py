"""Data-hygiene checks that learn all train-only transformations per dataset."""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from .discovery import farm_datasets, find_farms


def feature_columns(columns, cfg: dict) -> list[str]:
    excluded = set(cfg["columns"].values())
    return [column for column in columns if column not in excluded]


def read_event_info(path: Path, cfg: dict) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=cfg["csv"]["sep"],
        encoding=cfg["csv"]["encoding"],
        dtype=str,
        keep_default_na=False,
    )


def read_dataset(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def _zero_run(values: pd.Series) -> int:
    if not pd.api.types.is_numeric_dtype(values):
        return 0
    zeros = values.fillna(False).eq(0).to_numpy(dtype=np.int8)
    if not zeros.any():
        return 0
    changes = np.diff(np.concatenate(([0], zeros, [0])))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return int((ends - starts).max())


def _status_distribution(values: pd.Series) -> str:
    counts = values.value_counts(dropna=False)
    pairs = []
    for key, value in sorted(counts.items(), key=lambda item: str(item[0])):
        label = "NaN" if pd.isna(key) else str(key)
        pairs.append(f"{label}:{int(value)}")
    return ";".join(pairs)


def _dataset_asset_lookup(datasets, farm: str, acol: str) -> dict:
    """Map event_id (= dataset file stem) to an asset id read from that
    dataset's own parquet column, for farms whose event_info.csv is
    missing the asset column (observed in Wind Farm A's shipped data)."""
    lookup: dict[str, str] = {}
    for farm_name, dataset, frame in datasets:
        if farm_name != farm or acol not in frame.columns:
            continue
        values = frame[acol].dropna().astype(str)
        if len(values):
            lookup[str(dataset)] = values.iloc[0]
    return lookup


def _empty_constant_row(farm: str, dataset: str) -> dict:
    return {
        "farm": farm,
        "dataset": dataset,
        "n_train_rows": 0,
        "n_feature_columns": 0,
        "constant_count": 0,
        "constant_columns": "",
        "all_nan_columns": "",
    }


def run_hygiene(cache_root: Path, out_dir: Path, cfg: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tcol = cfg["columns"]["time"]
    acol = cfg["columns"]["asset"]
    pcol = cfg["columns"]["partition"]
    scol = cfg["columns"]["status"]
    train_values = set(str(value) for value in cfg["partition_train_values"])
    constant_rows: list[dict] = []
    zero_rows: list[dict] = []
    partition_rows: list[dict] = []
    event_tables: dict[str, pd.DataFrame] = {}
    datasets: list[tuple[str, str, pd.DataFrame]] = []

    farms = find_farms(cache_root, cfg)
    for farm_dir in farms:
        farm = farm_dir.name
        events = read_event_info(farm_dir / cfg["layout"]["event_info_filename"], cfg)
        event_tables[farm] = events
        for parquet_path in farm_datasets(farm_dir, cfg, ".parquet"):
            dataset = parquet_path.stem
            frame = read_dataset(parquet_path)
            metadata = [column for column in (tcol, acol, pcol, scol) if column in frame]
            datasets.append((farm, dataset, frame[metadata].copy()))
            train_mask = frame[pcol].astype(str).isin(train_values) if pcol in frame else pd.Series(
                False, index=frame.index
            )
            train = frame.loc[train_mask]
            features = feature_columns(frame.columns, cfg)
            constants = []
            all_nan = []
            for column in features:
                values = train[column]
                if values.isna().all():
                    constants.append(column)
                    all_nan.append(column)
                elif values.nunique(dropna=True) <= 1:
                    constants.append(column)
            constant_rows.append(
                {
                    "farm": farm,
                    "dataset": dataset,
                    "n_train_rows": len(train),
                    "n_feature_columns": len(features),
                    "constant_count": len(constants),
                    "constant_columns": "|".join(constants),
                    "all_nan_columns": "|".join(all_nan),
                }
            )

            remaining = [column for column in features if column not in constants]
            zero_stats = []
            for column in remaining:
                zero_stats.append(
                    {
                        "column": column,
                        "zero_run": _zero_run(frame[column]),
                        "zero_fraction": float(frame[column].eq(0).mean()),
                    }
                )
            zero_stats.sort(key=lambda row: (-row["zero_run"], row["column"]))
            top = sorted(zero_stats, key=lambda row: (-row["zero_fraction"], row["column"]))[:5]
            best = zero_stats[0] if zero_stats else {"column": "", "zero_run": 0}
            interval_seconds = np.nan
            timestamps = pd.to_datetime(frame[tcol], errors="coerce") if tcol in frame else pd.Series(
                dtype="datetime64[ns]"
            )
            differences = timestamps.dropna().sort_values().diff().dropna().dt.total_seconds()
            if len(differences):
                interval_seconds = differences.median()
            zero_rows.append(
                {
                    "farm": farm,
                    "dataset": dataset,
                    "n_remaining_features": len(remaining),
                    "longest_zero_run_rows": int(best["zero_run"]),
                    "longest_zero_run_days": (
                        float(best["zero_run"] * interval_seconds / 86400)
                        if pd.notna(interval_seconds)
                        else np.nan
                    ),
                    "longest_zero_run_column": best["column"],
                    "top_5_zero_fraction": "|".join(
                        f"{row['column']}:{row['zero_fraction']:.12g}" for row in top
                    ),
                }
            )
            if pcol in frame and scol in frame:
                for partition, part in frame.groupby(frame[pcol].astype(str), dropna=False):
                    counts = part[scol].value_counts(dropna=False)
                    for status, count in counts.items():
                        partition_rows.append(
                            {
                                "farm": farm,
                                "dataset": dataset,
                                "partition": str(partition),
                                "status_type_id": status,
                                "n_rows": int(count),
                            }
                        )
            del train, timestamps, train_mask, frame
            gc.collect()

    constants = pd.DataFrame(constant_rows)
    constants.to_csv(out_dir / "constant_columns.csv", index=False)
    if len(constants):
        # A column is farm-wide constant only when it occurs in every dataset of that farm.
        farm_constant_rows = []
        for farm, group in constants.groupby("farm"):
            total_datasets = group["dataset"].nunique()
            counts = (
                group.assign(column=group["constant_columns"].str.split("|"))
                .explode("column")
                .query("column != ''")
                .groupby("column")["dataset"]
                .nunique()
            )
            for column, count in counts.items():
                if count == total_datasets:
                    farm_constant_rows.append(
                        {
                            "farm": farm,
                            "dataset": "__ALL_DATASETS__",
                            "n_train_rows": "",
                            "n_feature_columns": "",
                            "constant_count": 1,
                            "constant_columns": column,
                            "all_nan_columns": "",
                        }
                    )
        if farm_constant_rows:
            constants = pd.concat([constants, pd.DataFrame(farm_constant_rows)], ignore_index=True)
            constants.to_csv(out_dir / "constant_columns.csv", index=False)

    pd.DataFrame(zero_rows).to_csv(out_dir / "zero_runs.csv", index=False)
    pd.DataFrame(partition_rows).to_csv(out_dir / "status_by_partition.csv", index=False)

    conflict_rows = []
    contamination_rows = []
    for farm, events in event_tables.items():
        start_col = cfg["event_info_columns"]["start"]
        end_col = cfg["event_info_columns"]["end"]
        label_col = cfg["event_info_columns"]["label"]
        asset_event_col = cfg["event_info_columns"]["asset"]
        event_id_col = cfg["event_info_columns"]["event_id"]
        parsed = events.copy()
        if asset_event_col not in parsed.columns:
            parsed[asset_event_col] = ""
        blank_asset = parsed[asset_event_col].astype(str).eq("")
        if blank_asset.any():
            # Some farms' shipped event_info.csv has no asset column at all
            # (observed for Wind Farm A); fall back to the asset id stored
            # in that event's own dataset file, the same source audit.py
            # uses for the same gap.
            fallback = _dataset_asset_lookup(datasets, farm, acol)
            parsed.loc[blank_asset, asset_event_col] = [
                fallback.get(str(eid), "") for eid in parsed.loc[blank_asset, event_id_col]
            ]
        parsed["_start"] = pd.to_datetime(parsed[start_col], errors="coerce")
        parsed["_end"] = pd.to_datetime(parsed[end_col], errors="coerce")
        for left_index, left in parsed.reset_index(drop=True).iterrows():
            for right_index in range(left_index + 1, len(parsed)):
                right = parsed.reset_index(drop=True).iloc[right_index]
                if left[asset_event_col] != right[asset_event_col]:
                    continue
                if pd.notna(left["_start"]) and pd.notna(right["_start"]) and left["_start"] <= right["_end"] and right["_start"] <= left["_end"]:
                    conflict_rows.append(
                        {
                            "farm": farm,
                            "asset_id": left[asset_event_col],
                            "event_id_left": left[event_id_col],
                            "event_label_left": left[label_col],
                            "event_start_left": left[start_col],
                            "event_end_left": left[end_col],
                            "event_id_right": right[event_id_col],
                            "event_label_right": right[label_col],
                            "event_start_right": right[start_col],
                            "event_end_right": right[end_col],
                        }
                    )

        anomalies = parsed[parsed[label_col].eq("anomaly")]
        for farm_name, dataset, frame in datasets:
            if farm_name != farm or pcol not in frame or tcol not in frame or acol not in frame:
                continue
            train_mask = frame[pcol].astype(str).isin(train_values)
            timestamps = pd.to_datetime(frame[tcol], errors="coerce")
            train_times = timestamps[train_mask]
            if train_times.empty:
                contamination_rows.append(
                    {
                        "farm": farm,
                        "dataset": dataset,
                        "asset_id": "",
                        "train_first": "",
                        "train_last": "",
                        "contaminating_event_ids": "",
                        "contaminating_event_count": 0,
                        "contaminating_train_rows": 0,
                        "contaminating_status_distribution": "",
                    }
                )
                continue
            asset = str(frame.loc[train_mask, acol].iloc[0])
            matching = anomalies[
                anomalies[asset_event_col].astype(str).eq(asset)
                & anomalies[event_id_col].astype(str).ne(str(dataset))
                & (anomalies["_start"] <= train_times.max())
                & (anomalies["_end"] >= train_times.min())
            ]
            selected = frame.loc[
                train_mask
                & timestamps.ge(train_times.min())
                & timestamps.le(train_times.max())
                & frame[acol].astype(str).eq(asset)
            ]
            contamination_rows.append(
                {
                    "farm": farm,
                    "dataset": dataset,
                    "asset_id": asset,
                    "train_first": str(train_times.min()),
                    "train_last": str(train_times.max()),
                    "contaminating_event_ids": "|".join(matching[event_id_col].astype(str)),
                    "contaminating_event_count": len(matching),
                    "contaminating_train_rows": 0,
                    "contaminating_status_distribution": "",
                }
            )
            if len(matching):
                mask = pd.Series(False, index=frame.index)
                for _, event in matching.iterrows():
                    mask |= (
                        train_mask
                        & timestamps.ge(event["_start"])
                        & timestamps.le(event["_end"])
                        & frame[acol].astype(str).eq(asset)
                    )
                contamination_rows[-1]["contaminating_train_rows"] = int(mask.sum())
                contamination_rows[-1]["contaminating_status_distribution"] = _status_distribution(frame.loc[mask, scol])

    conflict_columns = [
        "farm", "asset_id", "event_id_left", "event_label_left", "event_start_left",
        "event_end_left", "event_id_right", "event_label_right", "event_start_right", "event_end_right",
    ]
    contamination_columns = [
        "farm", "dataset", "asset_id", "train_first", "train_last",
        "contaminating_event_ids", "contaminating_event_count", "contaminating_train_rows",
        "contaminating_status_distribution",
    ]
    pd.DataFrame(conflict_rows, columns=conflict_columns).to_csv(
        out_dir / "event_conflicts.csv", index=False
    )
    pd.DataFrame(contamination_rows, columns=contamination_columns).to_csv(
        out_dir / "train_contamination.csv", index=False
    )

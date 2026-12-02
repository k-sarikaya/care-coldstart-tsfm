"""Thin adapters around the vendored CAREScore implementation."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


_VENDORED_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "energy_fault_detector"
if str(_VENDORED_ROOT) not in sys.path:
    sys.path.insert(0, str(_VENDORED_ROOT))

from energy_fault_detector.evaluation.care_score import CAREScore  # noqa: E402


VARIANTS = ("authors_note", "strict", "authors_note_no_conflict")


def care_default_parameters() -> dict:
    """Return the values explicitly assigned by the vendored CAREScore constructor."""
    scorer = CAREScore()
    return {
        "coverage_beta": scorer.coverage_beta,
        "reliability_beta": scorer.reliability_beta,
        "coverage_w": scorer.coverage_w,
        "accuracy_w": scorer.accuracy_w,
        "earliness_w": scorer.earliness_w,
        "reliability_w": scorer.reliability_w,
        "criticality_threshold": scorer.criticality_threshold,
        "min_fraction_anomalous": scorer.min_fraction_anomalous,
        "ws_start_of_descend": scorer.ws_start_of_descend,
        "anomaly_detection_method": scorer.anomaly_detection_method,
    }


def normal_index_from_status(
    frame: pd.DataFrame,
    status_column: str,
    normal_status_values: Iterable,
) -> pd.Series:
    """Build the normal-operation mask from status values only."""
    if status_column not in frame:
        raise KeyError(f"status column not found: {status_column}")
    numeric = pd.to_numeric(frame[status_column], errors="coerce")
    invalid = numeric.isna() & frame[status_column].notna()
    if invalid.any():
        values = sorted(frame.loc[invalid, status_column].astype(str).unique())
        raise ValueError(f"status column contains non-numeric values: {values}")
    return numeric.isin(pd.Series(list(normal_status_values), dtype=float))


def cached_event_record(
    cache_root: Path,
    farm: str,
    dataset: str,
    model_output,
    cfg: dict,
) -> dict:
    """Load one cached prediction section and pair it with its event_info row."""
    dataset_path = cache_root / farm / cfg["layout"]["datasets_subdir"] / f"{dataset}.parquet"
    event_path = cache_root / farm / cfg["layout"]["event_info_filename"]
    time_column = cfg["columns"]["time"]
    partition_column = cfg["columns"]["partition"]
    status_column = cfg["columns"]["status"]
    frame = pd.read_parquet(
        dataset_path,
        columns=[time_column, partition_column, status_column],
    )
    event_info = pd.read_csv(
        event_path,
        sep=cfg["csv"]["sep"],
        encoding=cfg["csv"]["encoding"],
        dtype=str,
        keep_default_na=False,
    )
    event_id_column = cfg["event_info_columns"]["event_id"]
    event = event_info[event_info[event_id_column].astype(str).eq(str(dataset))]
    if event.empty:
        raise ValueError(f"no event_info row for {farm}/{dataset}")
    event = event.iloc[0]
    prediction_mask = frame[partition_column].astype(str).eq("prediction")
    prediction = frame.loc[prediction_mask].copy()
    timestamps = pd.to_datetime(prediction[time_column], errors="coerce")
    prediction.index = pd.DatetimeIndex(timestamps)
    output = pd.Series(model_output, index=prediction.index, dtype=bool)
    if len(output) != len(prediction):
        raise ValueError(f"model output length does not match prediction rows for {farm}/{dataset}")
    start = pd.to_datetime(event[cfg["event_info_columns"]["start"]])
    end = pd.to_datetime(event[cfg["event_info_columns"]["end"]])
    conflict = False
    return {
        "event_id": event[event_id_column],
        "farm": farm,
        "dataset": dataset,
        "event_label": event[cfg["event_info_columns"]["label"]],
        "event_start": start,
        "event_end": end,
        "predicted_anomalies": output,
        "normal_index": normal_index_from_status(
            prediction,
            status_column,
            cfg["normal_status_values"],
        ).set_axis(prediction.index),
        "event_conflict": conflict,
    }


def evaluate_records(records: Iterable[dict], variant: str) -> tuple[pd.DataFrame, dict]:
    """Evaluate records, then calculate aggregate CARE and its four component metrics.

    Each record contains event metadata and aligned prediction/normal-index Series.
    """
    scorer = CAREScore()
    rows = []
    for record in records:
        label = str(record["event_label"])
        if variant == "authors_note_no_conflict" and label == "normal" and record.get("event_conflict", False):
            continue
        ignore = variant != "strict" and record["farm"] == "Wind Farm A" and label == "anomaly"
        result = scorer.evaluate_event(
            event_start=record["event_start"],
            event_end=record["event_end"],
            event_label=label,
            predicted_anomalies=record["predicted_anomalies"].astype(bool),
            normal_index=record["normal_index"].astype(bool),
            event_id=record["event_id"],
            ignore_normal_index=ignore,
        )
        rows.append(
            {
                **result,
                "farm": record["farm"],
                "dataset": record["dataset"],
                "n_prediction_rows": len(record["predicted_anomalies"]),
                "variant": variant,
            }
        )
    events = pd.DataFrame(rows)
    if events.empty or events["event_label"].nunique() < 2:
        aggregate = {
            "CARE": np.nan,
            "coverage": np.nan,
            "accuracy": np.nan,
            "earliness": np.nan,
            "reliability": np.nan,
            "coverage_event_count": 0,
            "accuracy_event_count": 0,
            "n_events": len(events),
        }
    else:
        aggregate = {
            "CARE": float(scorer.get_final_score()),
            "coverage": float(scorer.calculate_avg_coverage()),
            "accuracy": float(scorer.calculate_avg_accuracy()),
            "earliness": float(scorer.calculate_avg_earliness()),
            "reliability": float(scorer.calculate_reliability()),
            "coverage_event_count": int((events["event_label"] == "anomaly").sum()),
            "accuracy_event_count": int((events["event_label"] == "normal").sum()),
            "n_events": len(events),
        }
    return events, aggregate

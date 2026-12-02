"""A1 control baselines and CARE-score aggregation."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .discovery import farm_datasets, find_farms
from .hygiene import feature_columns
from .scoring import cached_event_record, care_default_parameters, evaluate_records


def _numeric_features(frame: pd.DataFrame, cfg: dict) -> list[str]:
    return [
        column
        for column in feature_columns(frame.columns, cfg)
        if pd.api.types.is_numeric_dtype(frame[column])
    ]


def _event_conflict_ids(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    conflicts = pd.read_csv(path, dtype=str, keep_default_na=False)
    if conflicts.empty:
        return set()
    return {
        (row.farm, row.event_id_right)
        for row in conflicts.itertuples()
        if row.event_label_right == "normal"
    } | {
        (row.farm, row.event_id_left)
        for row in conflicts.itertuples()
        if row.event_label_left == "normal"
    }


def _all_records(cache_root: Path, cfg: dict, predictions: dict[tuple[str, str], np.ndarray], conflict_ids) -> list[dict]:
    records = []
    for farm_dir in find_farms(cache_root, cfg):
        farm = farm_dir.name
        for path in farm_datasets(farm_dir, cfg, ".parquet"):
            key = (farm, path.stem)
            record = cached_event_record(cache_root, farm, path.stem, predictions[key], cfg)
            record["event_conflict"] = key in conflict_ids
            records.append(record)
    return records


def _isolation_forest_predictions(cache_root: Path, cfg: dict) -> tuple[dict, list[dict]]:
    pcol = cfg["columns"]["partition"]
    scol = cfg["columns"]["status"]
    train_values = set(str(value) for value in cfg["partition_train_values"])
    normal_values = set(cfg["normal_status_values"])
    params = cfg["baselines"]["isolation_forest"]
    predictions: dict[tuple[str, str], np.ndarray] = {}
    diagnostics = []
    for farm_dir in find_farms(cache_root, cfg):
        farm = farm_dir.name
        for path in farm_datasets(farm_dir, cfg, ".parquet"):
            frame = pd.read_parquet(path)
            train_mask = frame[pcol].astype(str).isin(train_values)
            normal_train_mask = train_mask & pd.to_numeric(frame[scol], errors="coerce").isin(normal_values)
            candidate = _numeric_features(frame, cfg)
            constant = [
                column
                for column in candidate
                if frame.loc[normal_train_mask, column].isna().all()
                or frame.loc[normal_train_mask, column].nunique(dropna=True) <= 1
            ]
            features = [column for column in candidate if column not in constant]
            if not features:
                raise ValueError(f"{farm}/{path.stem}: no non-constant numeric features for isolation forest")
            medians = frame.loc[normal_train_mask, features].median()
            train = frame.loc[normal_train_mask, features].fillna(medians).fillna(0.0)
            prediction_mask = frame[pcol].astype(str).eq("prediction")
            prediction = frame.loc[prediction_mask, features].fillna(medians).fillna(0.0)
            if len(train) < 2:
                raise ValueError(f"{farm}/{path.stem}: fewer than two normal training rows")
            model = make_pipeline(
                StandardScaler(),
                PCA(n_components=params["pca_variance"]),
                IsolationForest(
                    n_estimators=params["n_estimators"],
                    contamination=params["contamination"],
                    random_state=params["random_state"],
                ),
            )
            start = time.perf_counter()
            model.fit(train)
            predicted = model.predict(prediction) == -1
            elapsed = time.perf_counter() - start
            pca = model.named_steps["pca"]
            predictions[(farm, path.stem)] = np.asarray(predicted, dtype=bool)
            diagnostics.append(
                {
                    "farm": farm,
                    "dataset": path.stem,
                    "runtime_seconds": elapsed,
                    "pca_components": pca.n_components_,
                    "n_train_rows": len(train),
                    "n_prediction_rows": len(prediction),
                }
            )
    return predictions, diagnostics


def _summary_row(method, variant, farm, aggregate, runtime, rows, seed="", pca_components=""):
    return {
        "method": method,
        "seed": seed,
        "variant": variant,
        "farm": farm,
        "CARE": aggregate["CARE"],
        "coverage": aggregate["coverage"],
        "accuracy": aggregate["accuracy"],
        "earliness": aggregate["earliness"],
        "reliability": aggregate["reliability"],
        "n_events": aggregate["n_events"],
        "n_prediction_rows": rows,
        "runtime_seconds": runtime,
        "pca_components": pca_components,
    }


def run_baselines(cache_root: Path, out_dir: Path, cfg: dict, hygiene_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    conflict_ids = _event_conflict_ids(hygiene_dir / "event_conflicts.csv")
    all_events = []
    summary = []
    paper = []

    methods: list[tuple[str, str, dict[tuple[str, str], np.ndarray], float, list[dict]]] = []
    keys = [
        (farm_dir.name, path.stem)
        for farm_dir in find_farms(cache_root, cfg)
        for path in farm_datasets(farm_dir, cfg, ".parquet")
    ]
    pcol = cfg["columns"]["partition"]
    for method, values in (
        ("all_normal", False),
        ("all_anomaly", True),
    ):
        start = time.perf_counter()
        predictions = {}
        for farm_dir in find_farms(cache_root, cfg):
            for path in farm_datasets(farm_dir, cfg, ".parquet"):
                frame = pd.read_parquet(path)
                n = int(frame[pcol].astype(str).eq("prediction").sum())
                predictions[(farm_dir.name, path.stem)] = np.full(n, values, dtype=bool)
        methods.append((method, "", predictions, time.perf_counter() - start, []))

    for seed in cfg["baselines"]["random_seeds"]:
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        predictions = {}
        for farm_dir in find_farms(cache_root, cfg):
            for path in farm_datasets(farm_dir, cfg, ".parquet"):
                frame = pd.read_parquet(path)
                n = int(frame[pcol].astype(str).eq("prediction").sum())
                predictions[(farm_dir.name, path.stem)] = rng.random(n) < cfg["baselines"]["random_probability"]
        methods.append(("random", seed, predictions, time.perf_counter() - start, []))

    start = time.perf_counter()
    forest_predictions, diagnostics = _isolation_forest_predictions(cache_root, cfg)
    methods.append(("isolation_forest", "", forest_predictions, time.perf_counter() - start, diagnostics))

    for method, seed, predictions, generation_runtime, diagnostics in methods:
        records = _all_records(cache_root, cfg, predictions, conflict_ids)
        for variant in ("authors_note", "strict", "authors_note_no_conflict"):
            variant_events, aggregate = evaluate_records(records, variant)
            variant_events.insert(0, "method", method)
            variant_events.insert(1, "seed", seed)
            variant_events["runtime_seconds"] = generation_runtime
            if diagnostics:
                diag = pd.DataFrame(diagnostics)[["farm", "dataset", "pca_components"]]
                variant_events = variant_events.merge(diag, on=["farm", "dataset"], how="left")
            else:
                variant_events["pca_components"] = ""
            all_events.append(variant_events)

            for farm in sorted(variant_events["farm"].unique()) if len(variant_events) else []:
                selected = [record for record in records if record["farm"] == farm]
                _, farm_aggregate = evaluate_records(selected, variant)
                rows = int(sum(len(record["predicted_anomalies"]) for record in selected))
                farm_runtime = generation_runtime
                pca_values = [d["pca_components"] for d in diagnostics if d["farm"] == farm]
                summary.append(
                    _summary_row(
                        method, variant, farm, farm_aggregate, farm_runtime, rows, seed,
                        int(np.median(pca_values)) if pca_values else "",
                    )
                )
            summary.append(_summary_row(method, variant, "ALL", aggregate, generation_runtime,
                                        int(sum(len(record["predicted_anomalies"]) for record in records)), seed,
                                        int(np.median([d["pca_components"] for d in diagnostics]))
                                        if diagnostics else ""))

    per_event = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
    per_event.to_csv(out_dir / "per_event.csv", index=False)
    summary_df = pd.DataFrame(summary)
    random_rows = summary_df[summary_df["method"].eq("random")].copy()
    if len(random_rows):
        numeric_metrics = ["CARE", "coverage", "accuracy", "earliness", "reliability"]
        for statistic in ("mean", "std"):
            grouped = random_rows.groupby(["variant", "farm"], dropna=False)[numeric_metrics].agg(statistic)
            for (variant, farm), values in grouped.iterrows():
                summary.append(
                    _summary_row(
                        "random",
                        variant,
                        farm,
                        {
                            **values.to_dict(),
                            "n_events": random_rows[
                                random_rows["variant"].eq(variant) & random_rows["farm"].eq(farm)
                            ]["n_events"].iloc[0],
                        },
                        float(random_rows[
                            random_rows["variant"].eq(variant) & random_rows["farm"].eq(farm)
                        ]["runtime_seconds"].mean()),
                        int(random_rows[
                            random_rows["variant"].eq(variant) & random_rows["farm"].eq(farm)
                        ]["n_prediction_rows"].iloc[0]),
                        statistic,
                    )
                )
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "summary.csv", index=False)

    for method in ("all_normal", "all_anomaly", "random", "isolation_forest"):
        candidates = summary_df[
            (summary_df["method"] == method)
            & (summary_df["farm"] == "ALL")
            & (summary_df["variant"] == "authors_note")
        ]
        if method == "random" and (candidates["seed"] == "mean").any():
            found = float(candidates.loc[candidates["seed"] == "mean", "CARE"].iloc[0])
        else:
            found = candidates["CARE"].mean()
        if method in {"all_normal", "all_anomaly"}:
            expected, fits = "0", bool(np.isclose(found, 0.0, equal_nan=False))
        elif method == "isolation_forest":
            expected, fits = "<0.5", bool(pd.notna(found) and found < 0.5)
        else:
            expected, fits = "approximately 0.5 (tolerance not specified)", ""
        paper.append(
            {
                "method": method,
                "variant": "authors_note",
                "expected_from_paper": expected,
                "found_CARE": found,
                "fits": fits,
                "note": "The paper statement is for an older dataset version; no correction is attempted."
                if fits != ""
                else "No numerical tolerance was specified for approximately 0.5.",
            }
        )
    pd.DataFrame(paper).to_csv(out_dir / "comparison_to_paper.csv", index=False)
    pd.DataFrame([care_default_parameters()]).to_csv(
        out_dir / "care_score_parameters.csv", index=False
    )
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(out_dir / "isolation_forest_diagnostics.csv", index=False)

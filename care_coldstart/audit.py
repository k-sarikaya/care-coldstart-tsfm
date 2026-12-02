"""Audit of the Parquet cache: documentation quotes, farm/event/dataset statistics."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .discovery import farm_datasets, find_docs, find_farms

NOT_IN_DOCS = "belgede yok"


def sensor_columns(columns, cfg: dict) -> list[str]:
    meta = set(cfg["columns"].values())
    return [c for c in columns if c not in meta]


def longest_zero_run(df: pd.DataFrame, cols: list[str]) -> tuple[int, str]:
    best, best_col = 0, ""
    for c in cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        z = (df[c].to_numpy() == 0).astype(np.int8)
        if not z.any():
            continue
        d = np.diff(np.concatenate(([0], z, [0])))
        run = int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())
        if run > best:
            best, best_col = run, c
    return best, best_col


def _fmt_counts(s: pd.Series) -> str:
    vc = s.value_counts(dropna=False)
    items = sorted(((("NaN" if pd.isna(k) else str(k)), int(v)) for k, v in vc.items()))
    return ";".join(f"{k}:{v}" for k, v in items)


# ---------------------------------------------------------------- documentation quotes
def build_readme_summary(cache_root: Path, cfg: dict) -> tuple[str, list[str]]:
    """Verbatim passages only. Returns (markdown, groups with no match)."""
    sources: list[Path] = []
    docs_dir = cache_root / "_docs"
    if docs_dir.is_dir():
        sources += find_docs(docs_dir, {**cfg, "layout": {**cfg["layout"], "doc_max_depth": 10}})
    farms = find_farms(cache_root, cfg)
    for farm in farms:
        fd = farm / cfg["layout"]["feature_description_filename"]
        if fd.exists():
            sources.append(fd)

    cap = cfg["doc_max_matches_per_file"]
    lines_md = [
        "# Documentation quotes",
        "",
        "Verbatim lines from the files shipped with the dataset. Passages are selected by the",
        "case-insensitive keywords in `configs/dataset.yaml` (`doc_keywords`); no interpretation is added.",
        f"At most {cap} matching lines are quoted per file and group.",
        "",
    ]
    missing = []
    for group, words in cfg["doc_keywords"].items():
        lines_md += [f"## {group}", ""]
        hits = 0
        for src in sources:
            text = src.read_text(encoding="utf-8", errors="replace").splitlines()
            rel = src.relative_to(cache_root)
            n = 0
            for i, line in enumerate(text, start=1):
                if any(w.lower() in line.lower() for w in words):
                    if n == 0:
                        lines_md.append(f"Source: `{rel}`")
                        lines_md.append("")
                    lines_md += [f"line {i}:", "```text", line, "```", ""]
                    n += 1
                    hits += 1
                    if n >= cap:
                        break
        if hits == 0:
            lines_md += [f"{NOT_IN_DOCS}: no line in the documentation files matched {words}.", ""]
            missing.append(group)

    lines_md += ["## event_info headers", ""]
    for farm in farms:
        ei = farm / cfg["layout"]["event_info_filename"]
        first = ei.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
        lines_md += [f"Source: `{ei.relative_to(cache_root)}` (header line)", "", "```text",
                     first[0] if first else "", "```", ""]
    if not sources:
        missing.append("no README / feature_description text files found")
    return "\n".join(lines_md), missing


# ---------------------------------------------------------------- main audit
def _read_event_info(path: Path, cfg: dict) -> pd.DataFrame:
    return pd.read_csv(path, sep=cfg["csv"]["sep"], encoding=cfg["csv"]["encoding"], dtype=str,
                       keep_default_na=False)


def run_audit(cache_root: Path, out_dir: Path, cfg: dict, log=print) -> None:
    cols = cfg["columns"]
    ev_cols = cfg["event_info_columns"]
    train_vals = set(cfg["partition_train_values"])
    notes: list[tuple[str, str]] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_md, missing_groups = build_readme_summary(cache_root, cfg)
    (out_dir / "readme_summary.md").write_text(summary_md + "\n", encoding="utf-8")
    for g in missing_groups:
        notes.append(("documentation", f"no matching text for '{g}' ({NOT_IN_DOCS})"))

    farms = find_farms(cache_root, cfg)
    if not farms:
        raise SystemExit("no farms found in cache")

    # events
    event_rows = []
    event_start: dict[tuple[str, str], str] = {}
    for farm_dir in farms:
        farm = farm_dir.name
        ei = _read_event_info(farm_dir / cfg["layout"]["event_info_filename"], cfg)
        for key, col in ev_cols.items():
            if col not in ei.columns:
                notes.append(("event_info", f"{farm}: column '{col}' ({key}) not present"))
        if ev_cols["event_id"] not in ei.columns:
            continue
        ds_ids = {p.stem for p in farm_datasets(farm_dir, cfg, ".parquet")}
        for _, r in ei.iterrows():
            eid = r[ev_cols["event_id"]]
            row = {"event_id": eid, "farm": farm}
            for key in ("asset", "label", "start", "end", "description"):
                row[{"asset": "asset_id", "label": "event_label", "start": "event_start",
                     "end": "event_end", "description": "event_description"}[key]] = r.get(ev_cols[key], "")
            row["has_dataset"] = int(eid in ds_ids)
            event_rows.append(row)
            event_start[(farm, eid)] = row["event_start"]
        for eid in sorted(ds_ids - set(ei[ev_cols["event_id"]])):
            notes.append(("events", f"{farm}: dataset {eid} has no row in event_info"))
    events = pd.DataFrame(event_rows, columns=["event_id", "farm", "asset_id", "event_label", "event_start",
                                               "event_end", "event_description", "has_dataset"])

    # datasets (single pass)
    ds_rows, hist_rows = [], []
    farm_assets: dict[str, set] = {f.name: set() for f in farms}
    farm_features: dict[str, set] = {f.name: set() for f in farms}
    for farm_dir in farms:
        farm = farm_dir.name
        for path in farm_datasets(farm_dir, cfg, ".parquet"):
            df = pd.read_parquet(path)
            n = len(df)
            sens = sensor_columns(df.columns, cfg)
            farm_features[farm].update(sens)
            tcol = cols["time"]
            ts = None
            if tcol in df.columns:
                ts = df[tcol]
                if not pd.api.types.is_datetime64_any_dtype(ts):
                    ts = pd.to_datetime(ts, errors="coerce")
                    notes.append(("timestamps", f"{farm}/{path.stem}: '{tcol}' not stored as datetime in cache"))
            else:
                notes.append(("columns", f"{farm}/{path.stem}: time column '{tcol}' absent"))

            pcol = cols["partition"]
            has_part = pcol in df.columns
            if not has_part:
                notes.append(("columns", f"{farm}/{path.stem}: partition column '{pcol}' absent"))
            scol = cols["status"]
            acol = cols["asset"]
            assets = sorted(df[acol].dropna().astype(str).unique()) if acol in df.columns else []
            farm_assets[farm].update(assets)

            miss = df[sens].isna().mean() if sens else pd.Series(dtype=float)
            zrun, zcol = longest_zero_run(df, sens)
            row = {
                "farm": farm, "dataset": path.stem, "n_rows": n,
                "partition_column": pcol if has_part else "",
                "partition_counts": _fmt_counts(df[pcol]) if has_part else "",
                "status_counts": _fmt_counts(df[scol]) if scol in df.columns else "",
                "asset_ids": "|".join(assets),
                "n_sensor_cols": len(sens),
                "missing_mean": float(miss.mean()) if len(miss) else np.nan,
                "missing_max": float(miss.max()) if len(miss) else np.nan,
                "missing_max_col": miss.idxmax() if len(miss) else "",
                "longest_zero_run": zrun, "longest_zero_run_col": zcol,
                "duplicate_timestamps": int(ts.duplicated().sum()) if ts is not None else np.nan,
                "timestamps_sorted": bool(ts.is_monotonic_increasing) if ts is not None else "",
                "sampling_interval_median_s": np.nan, "first_ts": "", "last_ts": "",
            }
            interval = np.nan
            if ts is not None and ts.notna().any():
                d = ts.dropna().diff().dropna().dt.total_seconds()
                interval = float(d.median()) if len(d) else np.nan
                row.update(sampling_interval_median_s=interval, first_ts=str(ts.min()), last_ts=str(ts.max()))
            ds_rows.append(row)

            # history before the event, from the dataset's own partition labels only
            h = {"farm": farm, "event_id": path.stem, "train_rows": 0, "train_first_ts": "", "train_last_ts": "",
                 "train_span_days": np.nan, "train_rows_days": np.nan, "train_before_event_start_days": np.nan}
            if has_part and ts is not None:
                mask = df[pcol].astype(str).isin(train_vals)
                tt = ts[mask].dropna()
                h["train_rows"] = int(mask.sum())
                if len(tt):
                    h.update(train_first_ts=str(tt.min()), train_last_ts=str(tt.max()),
                             train_span_days=(tt.max() - tt.min()).total_seconds() / 86400)
                    if not np.isnan(interval):
                        h["train_rows_days"] = len(tt) * interval / 86400
                    es = pd.to_datetime(event_start.get((farm, path.stem), ""), errors="coerce")
                    if pd.notna(es):
                        before = tt[tt < es]
                        if len(before):
                            h["train_before_event_start_days"] = (before.max() - before.min()).total_seconds() / 86400
                elif mask.sum() == 0:
                    notes.append(("partition", f"{farm}/{path.stem}: no rows with partition value in {sorted(train_vals)}"))
            hist_rows.append(h)
            log(f"[audit] {farm}/{path.stem}: {n} rows")

    datasets = pd.DataFrame(ds_rows)
    datasets.to_csv(out_dir / "datasets.csv", index=False)

    # asset ids from datasets where event_info lacks them
    ds_assets = datasets.set_index(["farm", "dataset"])["asset_ids"].to_dict() if len(datasets) else {}
    if len(events):
        blank = events["asset_id"].eq("")
        events.loc[blank, "asset_id"] = [ds_assets.get((f, e), "") for f, e in
                                         zip(events.loc[blank, "farm"], events.loc[blank, "event_id"])]
    events.to_csv(out_dir / "events.csv", index=False)

    hist = pd.DataFrame(hist_rows)
    if len(hist) and len(events):
        hist = hist.merge(events[["farm", "event_id", "asset_id", "event_label", "event_start"]],
                          on=["farm", "event_id"], how="left")
    hist.to_csv(out_dir / "turbine_history.csv", index=False)

    # farms
    farm_rows = []
    for farm_dir in farms:
        farm = farm_dir.name
        d = datasets[datasets["farm"] == farm]
        intervals = d["sampling_interval_median_s"].dropna().unique() if len(d) else []
        farm_rows.append({
            "farm": farm, "n_datasets": len(d), "n_assets": len(farm_assets[farm]),
            "n_features": len(farm_features[farm]),
            "sampling_interval_median_s": float(d["sampling_interval_median_s"].median()) if len(d) else np.nan,
            "n_distinct_sampling_intervals": len(intervals),
            "first_ts": min((x for x in d["first_ts"] if x), default=""),
            "last_ts": max((x for x in d["last_ts"] if x), default=""),
        })
        if len(intervals) > 1:
            notes.append(("sampling", f"{farm}: more than one median sampling interval across datasets"))
    pd.DataFrame(farm_rows).to_csv(out_dir / "farms.csv", index=False)

    # feature overlap
    rx = re.compile(cfg["anonymized_feature_regex"])
    names = sorted(set().union(*farm_features.values()))
    ov = pd.DataFrame({"feature": names})
    for farm in farm_features:
        ov[f"in_{farm}"] = [int(n in farm_features[farm]) for n in names]
    flags = [c for c in ov.columns if c.startswith("in_")]
    ov["n_farms"] = ov[flags].sum(axis=1)
    ov["scope"] = np.where(ov["n_farms"] == len(farm_features), "common", "farm_specific")
    ov["looks_anonymized"] = [int(bool(rx.search(n))) for n in names]
    ov.to_csv(out_dir / "feature_overlap.csv", index=False)
    if len(ov) and ov["looks_anonymized"].all():
        notes.append(("features", "all feature names look anonymized; names may not correspond across farms"))

    # notes derived from data
    if len(datasets):
        if (datasets["timestamps_sorted"] == False).any():  # noqa: E712
            notes.append(("timestamps", "some datasets have unsorted timestamps"))
        if datasets["partition_counts"].eq("").all():
            notes.append(("partition", f"partition column '{cols['partition']}' not found in any dataset"))
        seen = set()
        for pc in datasets["partition_counts"]:
            seen.update(p.rsplit(":", 1)[0] for p in pc.split(";") if p)
        if seen and not (seen & train_vals):
            notes.append(("partition", f"none of {sorted(train_vals)} found among partition values {sorted(seen)}"))
    notes.append(("normal definition", "'normal history' uses only the partition column; alternatives: "
                  "train_span_days (first-to-last train timestamp), train_rows_days (rows x median interval), "
                  "train_before_event_start_days (train rows before event_start)"))
    pd.DataFrame(notes, columns=["area", "note"]).to_csv(out_dir / "audit_notes.csv", index=False)

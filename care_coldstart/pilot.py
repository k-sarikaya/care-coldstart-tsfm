"""A3-pilot: does an in-context foundation-model normal-behaviour model beat simple baselines at cold start?

One farm, history windows from the A2 protocol, three methods that see exactly the same rows:

* ``chronos2``  - Chronos-2 forecasts the target sensors from covariates; the context is a sample of
                  source-turbine days followed by the target turbine's clean history. The context is frozen:
                  rows of the prediction partition never enter it.
* ``gbm``       - gradient-boosted regression from covariates to each target sensor (a plain NBM).
* ``iforest``   - Isolation Forest on covariates and targets.

Scores are calibrated on source-turbine days that are disjoint from the context days. An alarm is a
smoothed score above the (1 - alpha) quantile of the calibration scores. The official CARE score is then
computed with the vendored implementation. The pilot reports a pre-registered go / grey / stop decision.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import roc_auc_score

from .discovery import farm_datasets, find_farms
from .protocol import (
    _natural, _source_pool, check_history, check_source, exclusion_windows, nonnormal_keys, normal_status,
    parse_window, read_events, read_metadata, row_keys, window_mask,
)
from .scoring import cached_event_record, evaluate_records

METHODS = ("chronos2", "gbm", "iforest")
BASELINES = ("gbm", "iforest")
PILOT_CHECKS = ("pilot_cal_ctx_disjoint", "pilot_has_context", "pilot_has_calibration")


# --------------------------------------------------------------------------- column selection
def select_columns(description: pd.DataFrame, available, pilot: dict) -> pd.DataFrame:
    """Target and covariate columns chosen from the sensor descriptions.

    Returns one row per column: role, sensor_name, description, column. Raises if a covariate pattern
    matches zero or several sensors, or if no target is found, so the selection is always auditable."""
    sel = pilot["selection"]
    stat = sel["statistic"]
    suffix = sel["statistic_suffix"][stat]
    available = set(available)
    candidates = []
    for row in description.itertuples():
        stats = [s.strip() for s in str(row.statistics_type).split(",")]
        column = f"{row.sensor_name}_{suffix}"
        if stat in stats and column in available:
            candidates.append((str(row.sensor_name), str(row.description).strip(), column))
    rows = []
    for name, text, column in candidates:
        if re.search(sel["target_include"], text) and not re.search(sel["target_exclude"], text):
            rows.append({"role": "target", "sensor_name": name, "description": text, "column": column})
    targets = rows[: int(sel["max_targets"])]
    if not targets:
        raise ValueError("no target sensor matches selection.target_include")
    covariates = []
    for pattern in sel["covariates"]:
        hits = [c for c in candidates if re.search(pattern, c[1])]
        if len(hits) != 1:
            raise ValueError(f"covariate pattern {pattern!r} matches {len(hits)} sensors: {[h[1] for h in hits]}")
        name, text, column = hits[0]
        covariates.append({"role": "covariate", "sensor_name": name, "description": text, "column": column})
    overlap = {t["column"] for t in targets} & {c["column"] for c in covariates}
    if overlap:
        raise ValueError(f"columns are both target and covariate: {sorted(overlap)}")
    return pd.DataFrame(targets + covariates)


# --------------------------------------------------------------------------- preparation
@dataclass
class Prepared:
    farm: str
    cache_root: Path
    cfg: dict
    pcfg: dict
    pilot: dict
    meta: dict
    windows: pd.DataFrame
    nonnormal: object
    pool: pd.DataFrame
    excluded: frozenset
    selection: pd.DataFrame
    targets: list
    covariates: list
    versions_applied: bool

    @property
    def datasets(self) -> list[str]:
        return sorted((d for (f, d) in self.meta if f == self.farm), key=_natural)


def _excluded_from_file(results_root: Path | None, pcfg: dict) -> tuple[frozenset, bool]:
    if str(pcfg["source_pool"].get("version_rule", "all")) != "majority":
        return frozenset(), False
    path = None if results_root is None else Path(results_root) / "03_protocol" / "file_versions.csv"
    if path is None or not path.exists() or path.stat().st_size == 0:
        return frozenset(), False
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = table[table["excluded_from_source_pool"].str.lower().eq("true")]
    return frozenset((r.farm, r.dataset) for r in bad.itertuples()), True


def prepare(cache_root: Path, cfg: dict, pcfg: dict, pilot: dict, results_root: Path | None = None) -> Prepared:
    farm = pilot["farm"]
    farm_dirs = [d for d in find_farms(cache_root, cfg) if d.name == farm]
    if not farm_dirs:
        raise ValueError(f"farm not found in cache: {farm}")
    farm_dir = farm_dirs[0]
    description = pd.read_csv(farm_dir / cfg["layout"]["feature_description_filename"], sep=cfg["csv"]["sep"],
                              encoding=cfg["csv"]["encoding"], encoding_errors="replace", dtype=str)
    first = farm_datasets(farm_dir, cfg, ".parquet")[0]
    selection = select_columns(description, pq.read_schema(first).names, pilot)
    extra = list(selection["column"])
    meta = read_metadata(cache_root, cfg, extra=extra, farms={farm})
    events = read_events(cache_root, cfg, meta)
    events = events[events["farm"].eq(farm)]
    windows = exclusion_windows(events, pcfg)
    nonnormal, _ = nonnormal_keys(meta, farm, cfg)
    excluded, applied = _excluded_from_file(results_root, pcfg)
    pool, _ = _source_pool(meta, farm, windows, nonnormal, cfg, pcfg, excluded)
    return Prepared(
        farm=farm, cache_root=cache_root, cfg=cfg, pcfg=pcfg, pilot=pilot, meta=meta, windows=windows,
        nonnormal=nonnormal, pool=pool, excluded=excluded, selection=selection,
        targets=list(selection.loc[selection["role"].eq("target"), "column"]),
        covariates=list(selection.loc[selection["role"].eq("covariate"), "column"]),
        versions_applied=applied,
    )


# --------------------------------------------------------------------------- row sets
def history_rows(prep: Prepared, dataset: str, label: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Clean target history of one dataset and window, built like the A2 protocol."""
    cfg, pcfg = prep.cfg, prep.pcfg
    m = prep.meta[(prep.farm, dataset)]
    train = m["partition"].isin({str(v) for v in cfg["partition_train_values"]})
    pred = m["partition"].isin({str(v) for v in cfg["partition_prediction_values"]})
    pred_start = m.loc[pred, "ts"].min()
    train_first = m.loc[train, "ts"].min()
    asset = str(m["asset"].dropna().iloc[0])
    length = parse_window(label)
    win_end = pred_start - pd.Timedelta(str(pcfg["gap"]))
    win_start = train_first if length is None else win_end - length
    in_window = train & (m["ts"] >= win_start) & (m["ts"] < win_end)
    in_event = window_mask(m["asset"], m["ts"], prep.windows)
    keep = in_window & ~in_event
    if pcfg["exclusion"]["normal_status_only"]:
        keep &= normal_status(m["status"], cfg) & ~pd.Series(row_keys(m).isin(prep.nonnormal), index=m.index)
    return m[keep], pred_start


def _blocks(source: pd.DataFrame, steps: int, min_fraction: float) -> dict:
    day = source["ts"].dt.floor("1D")
    groups = source.reset_index(drop=True).groupby([source["asset"].to_numpy(), day.to_numpy()]).indices
    return {key: pos for key, pos in groups.items() if len(pos) >= min_fraction * steps}


def sample_blocks(source: pd.DataFrame, rng, n_cal: int, n_ctx: int, steps: int, min_fraction: float):
    """Disjoint calibration and context blocks (turbine, day) from the source rows."""
    source = source.reset_index(drop=True)
    eligible = _blocks(source, steps, min_fraction)
    keys = sorted(eligible, key=lambda k: (k[1], _natural(k[0])))
    order = rng.permutation(len(keys))
    cal_keys = [keys[i] for i in order[:n_cal]]
    ctx_keys = [keys[i] for i in order[n_cal: n_cal + n_ctx]]

    def take(selected):
        frames = [source.iloc[eligible[k]].sort_values("ts") for k in sorted(selected, key=lambda k: (k[1], _natural(k[0])))]
        return frames

    return take(cal_keys), take(ctx_keys), cal_keys, ctx_keys


def target_split(prep: Prepared, dataset: str, label: str) -> dict:
    """History, source context and calibration blocks for one target and window, with all checks."""
    cfg, pcfg, ctxcfg = prep.cfg, prep.pcfg, prep.pilot["context"]
    hist, pred_start = history_rows(prep, dataset, label)
    m = prep.meta[(prep.farm, dataset)]
    asset = str(m["asset"].dropna().iloc[0])
    pred = m["partition"].isin({str(v) for v in cfg["partition_prediction_values"]})
    evaluation = m[pred]
    source = prep.pool[~prep.pool["asset"].eq(asset) & (prep.pool["ts"] < pred_start)]
    lookback = parse_window(pcfg["source_pool"]["lookback"])
    if lookback is not None:
        source = source[source["ts"] >= pred_start - lookback]
    rng = np.random.default_rng(int(prep.pilot["seed"]) + zlib.crc32(f"{prep.farm}/{dataset}".encode()))
    cal_blocks, ctx_blocks, cal_keys, ctx_keys = sample_blocks(
        source, rng, int(ctxcfg["calibration_blocks"]), int(ctxcfg["source_blocks"]),
        int(ctxcfg["block_steps"]), float(ctxcfg["min_block_fraction"]))
    sampled = pd.concat(cal_blocks + ctx_blocks, ignore_index=True) if (cal_blocks or ctx_blocks) else source.iloc[:0]
    gap = pd.Timedelta(str(pcfg["gap"]))
    checks = {
        **check_history(hist, evaluation, target_asset=asset, prediction_start=pred_start, gap=gap,
                        windows=prep.windows, nonnormal=prep.nonnormal, cfg=cfg, pcfg=pcfg),
        **check_source(sampled, target_asset=asset, prediction_start=pred_start, windows=prep.windows,
                       nonnormal=prep.nonnormal, cfg=cfg, pcfg=pcfg,
                       excluded_datasets=frozenset(d for f, d in prep.excluded if f == prep.farm)),
        "pilot_cal_ctx_disjoint": not (set(cal_keys) & set(ctx_keys)),
        "pilot_has_context": len(ctx_blocks) > 0,
        "pilot_has_calibration": len(cal_blocks) > 0,
    }
    return {"hist": hist, "cal": cal_blocks, "ctx": ctx_blocks, "eval": evaluation, "asset": asset,
            "pred_start": pred_start, "checks": checks, "n_source_rows": len(source)}


def arrays(frame: pd.DataFrame, prep: Prepared, zero_missing_targets: bool = True):
    x = frame[prep.covariates].to_numpy(dtype=float) if len(frame) else np.empty((0, len(prep.covariates)))
    y = frame[prep.targets].to_numpy(dtype=float) if len(frame) else np.empty((0, len(prep.targets)))
    if zero_missing_targets:
        y = np.where(y == 0.0, np.nan, y)
    return x, y


# --------------------------------------------------------------------------- models
def _chunks(x: np.ndarray, horizon: int):
    return [x[i: i + horizon] for i in range(0, len(x), horizon)]


class Chronos2Nbm:
    """In-context normal-behaviour model on top of a Chronos-2 pipeline (frozen context)."""

    name = "chronos2"

    def __init__(self, pipeline, horizon: int = 144, max_context: int = 4096, batch_size: int = 256):
        self.pipeline, self.horizon, self.max_context, self.batch_size = pipeline, horizon, max_context, batch_size
        self.sigma = None

    def fit(self, src, hist):
        x = np.vstack([src[0], hist[0]])
        y = np.vstack([src[1], hist[1]])
        self.ctx_x, self.ctx_y = x[-self.max_context:], y[-self.max_context:]
        fill = np.nanmedian(self.ctx_x, axis=0) if len(self.ctx_x) else np.zeros(x.shape[1])
        self.fill = np.where(np.isnan(fill), 0.0, fill)
        quantiles = list(self.pipeline.quantiles)
        self.q_index = int(np.argmin([abs(q - 0.5) for q in quantiles]))

    def predict_many(self, xs: list[np.ndarray]) -> list[np.ndarray]:
        n_cov, h = self.ctx_x.shape[1], self.horizon
        names = [f"cov_{i}" for i in range(n_cov)]
        target = np.ascontiguousarray(self.ctx_y.T, dtype=np.float32)
        past = {n: np.ascontiguousarray(self.ctx_x[:, i], dtype=np.float32) for i, n in enumerate(names)}
        inputs, owners = [], []
        for k, x in enumerate(xs):
            for chunk in _chunks(x, h):
                filled = np.where(np.isnan(chunk), self.fill, chunk)
                padded = np.vstack([filled, np.repeat(filled[-1:], h - len(filled), axis=0)]) if len(filled) < h else filled
                inputs.append({"target": target, "past_covariates": past,
                               "future_covariates": {n: np.ascontiguousarray(padded[:, i], dtype=np.float32)
                                                     for i, n in enumerate(names)}})
                owners.append((k, len(chunk)))
        outputs = self.pipeline.predict(inputs, prediction_length=h, batch_size=self.batch_size,
                                        context_length=len(self.ctx_y))
        results = [[] for _ in xs]
        for (k, n), out in zip(owners, outputs):
            median = np.asarray(out.detach().cpu().float().numpy() if hasattr(out, "detach") else out)[:, self.q_index, :]
            results[k].append(median.T[:n])
        return [np.vstack(r) if r else np.empty((0, self.ctx_y.shape[1])) for r in results]

    def calibrate(self, cal_blocks):
        _calibrate_residual(self, cal_blocks)

    def scores(self, blocks):
        return _residual_scores(self, blocks)


class GbmNbm:
    """Plain regression NBM: covariates -> each target sensor."""

    name = "gbm"

    def __init__(self, seed: int = 42, max_iter: int = 100):
        self.seed, self.max_iter, self.sigma = seed, max_iter, None

    def fit(self, src, hist):
        x = np.vstack([src[0], hist[0]])
        y = np.vstack([src[1], hist[1]])
        self.models = []
        for j in range(y.shape[1]):
            ok = ~np.isnan(y[:, j])
            model = HistGradientBoostingRegressor(max_iter=self.max_iter, random_state=self.seed)
            if ok.sum() >= 10:
                model.fit(x[ok], y[ok, j])
            else:
                model = None
            self.models.append((model, float(np.nanmedian(y[:, j])) if ok.any() else 0.0))

    def predict_many(self, xs):
        out = []
        for x in xs:
            cols = [(m.predict(x) if m is not None else np.full(len(x), c)) for m, c in self.models]
            out.append(np.column_stack(cols) if len(x) else np.empty((0, len(self.models))))
        return out

    def calibrate(self, cal_blocks):
        _calibrate_residual(self, cal_blocks)

    def scores(self, blocks):
        return _residual_scores(self, blocks)


def _calibrate_residual(model, cal_blocks):
    predictions = model.predict_many([x for x, _ in cal_blocks])
    residuals = np.vstack([y - p for (_, y), p in zip(cal_blocks, predictions)])
    with np.errstate(all="ignore"):
        centre = np.nanmedian(residuals, axis=0)
        sigma = 1.4826 * np.nanmedian(np.abs(residuals - centre), axis=0)
    sigma = np.where(np.isnan(sigma) | (sigma < 1e-6), 1.0, sigma)
    model.centre, model.sigma = np.where(np.isnan(centre), 0.0, centre), sigma


def _residual_scores(model, blocks):
    predictions = model.predict_many([x for x, _ in blocks])
    out = []
    for (_, y), p in zip(blocks, predictions):
        z = (y - p - model.centre) / model.sigma
        with np.errstate(all="ignore"):
            s = np.sqrt(np.nanmean(z ** 2, axis=1))
        out.append(np.where(np.isnan(s), 0.0, s))
    return out


class IsolationNbm:
    """Isolation Forest on covariates and targets."""

    name = "iforest"

    def __init__(self, seed: int = 42, n_estimators: int = 100):
        self.seed, self.n_estimators = seed, n_estimators

    def fit(self, src, hist):
        data = np.hstack([np.vstack([src[0], hist[0]]), np.vstack([src[1], hist[1]])])
        self.median = np.where(np.isnan(np.nanmedian(data, axis=0)), 0.0, np.nanmedian(data, axis=0))
        filled = np.where(np.isnan(data), self.median, data)
        self.mean, self.std = filled.mean(axis=0), np.where(filled.std(axis=0) < 1e-9, 1.0, filled.std(axis=0))
        self.model = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed)
        self.model.fit((filled - self.mean) / self.std)

    def calibrate(self, cal_blocks):
        return None

    def scores(self, blocks):
        out = []
        for x, y in blocks:
            data = np.hstack([x, y])
            filled = np.where(np.isnan(data), self.median, data)
            out.append(-self.model.score_samples((filled - self.mean) / self.std) if len(data) else np.empty(0))
        return out


def smooth(values: np.ndarray, steps: int) -> np.ndarray:
    if len(values) == 0:
        return values
    return pd.Series(values).rolling(int(steps), min_periods=1).median().to_numpy()


# --------------------------------------------------------------------------- run
def _auc(label: np.ndarray, score: np.ndarray):
    if label.sum() == 0 or (~label).sum() == 0:
        return np.nan
    return float(roc_auc_score(label, score))


def run_pilot(prep: Prepared, factories: dict, *, datasets: list[str] | None = None,
              progress=None) -> dict[str, pd.DataFrame]:
    """Run every method on every dataset and history window; return result tables."""
    pilot, cfg = prep.pilot, prep.cfg
    alphas = [float(a) for a in pilot["scoring"]["alphas"]]
    smoothing = int(pilot["scoring"]["smoothing_steps"])
    histories = list(pilot["histories"])
    datasets = [str(d) for d in (datasets or prep.datasets)]
    unknown = [d for d in datasets if (prep.farm, d) not in prep.meta]
    if unknown:
        raise ValueError(f"unknown datasets for {prep.farm}: {unknown}; available: {prep.datasets}")
    records: dict[tuple, list] = {}
    split_rows, score_rows, check_rows = [], [], []
    for dataset in datasets:
        for label in histories:
            split = target_split(prep, dataset, label)
            failed = [k for k, ok in split["checks"].items() if not ok]
            check_rows.append({"farm": prep.farm, "dataset": dataset, "history": label,
                               **split["checks"], "all_pass": not failed})
            if failed:
                raise RuntimeError(f"{prep.farm}/{dataset}/{label}: failed checks {failed}")
            hist_x, hist_y = arrays(split["hist"], prep)
            ctx = pd.concat(split["ctx"], ignore_index=True)
            src_x, src_y = arrays(ctx, prep)
            cal = [arrays(b, prep) for b in split["cal"]]
            ev_x, ev_y = arrays(split["eval"], prep)
            split_rows.append({
                "farm": prep.farm, "dataset": dataset, "asset": split["asset"], "history": label,
                "n_history": len(split["hist"]), "history_fallback_0d": bool(len(split["hist"]) == 0 and label != "0D"),
                "n_context_source_rows": len(ctx), "n_calibration_rows": int(sum(len(b[0]) for b in cal)),
                "n_source_rows_available": split["n_source_rows"], "n_eval_rows": len(split["eval"]),
            })
            for name, factory in factories.items():
                model = factory()
                model.fit((src_x, src_y), (hist_x, hist_y))
                model.calibrate(cal)
                cal_scores = [smooth(s, smoothing) for s in model.scores(cal)]
                ev_scores = smooth(model.scores([(ev_x, ev_y)])[0], smoothing)
                pooled = np.concatenate(cal_scores)
                for alpha in alphas:
                    threshold = float(np.quantile(pooled, 1.0 - alpha))
                    predicted = ev_scores > threshold
                    record = cached_event_record(prep.cache_root, prep.farm, dataset, predicted, cfg)
                    record["event_conflict"] = False
                    records.setdefault((name, label, alpha), []).append(record)
                    score_rows.append({"method": name, "history": label, "alpha": alpha, "dataset": dataset,
                                       "threshold": threshold, "alarm_fraction": float(predicted.mean())})
                normal = record["normal_index"].to_numpy()
                ts = record["predicted_anomalies"].index
                label_row = np.zeros(len(ts), dtype=bool)
                if str(record["event_label"]) == "anomaly":
                    label_row = (ts >= record["event_start"]) & (ts <= record["event_end"])
                score_rows.append({
                    "method": name, "history": label, "alpha": np.nan, "dataset": dataset,
                    "row_auc": _auc(label_row[normal], ev_scores[normal]) if normal.any() else np.nan,
                    "score_q99_normal_rows": float(np.quantile(ev_scores[normal], 0.99)) if normal.any() else np.nan,
                })
            if progress:
                progress(dataset, label)
    summary_rows, event_rows = [], []
    for (name, label, alpha), recs in sorted(records.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        events, aggregate = evaluate_records(recs, pilot["scoring"]["primary_variant"])
        events.insert(0, "method", name)
        events.insert(1, "history", label)
        events.insert(2, "alpha", alpha)
        events["event_score"] = np.where(events["event_label"].eq("anomaly"), events["weighted_score"], events["accuracy"])
        event_rows.append(events)
        summary_rows.append({"method": name, "history": label, "alpha": alpha, **aggregate})
    scores = pd.DataFrame(score_rows)
    summary = pd.DataFrame(summary_rows)
    case_auc = _case_auc(scores, records)
    if len(case_auc):
        summary = summary.merge(case_auc, on=["method", "history"], how="left")
    row_auc = scores[scores["alpha"].isna()].groupby(["method", "history"])["row_auc"].median().rename("row_auc_median")
    summary = summary.merge(row_auc.reset_index(), on=["method", "history"], how="left")
    return {
        "summary": summary,
        "events": pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame(),
        "scores": scores,
        "splits": pd.DataFrame(split_rows),
        "checks": pd.DataFrame(check_rows),
        "selection": prep.selection,
    }


def _case_auc(scores: pd.DataFrame, records: dict) -> pd.DataFrame:
    """Case-level AUC: anomaly datasets vs normal datasets by the 99th percentile of the score."""
    label_of = {}
    for recs in records.values():
        for r in recs:
            label_of[r["dataset"]] = str(r["event_label"]) == "anomaly"
    rows = []
    q = scores[scores["alpha"].isna()]
    for (method, history), g in q.groupby(["method", "history"]):
        y = g["dataset"].map(label_of).to_numpy(dtype=bool)
        rows.append({"method": method, "history": history,
                     "case_auc": _auc(y, g["score_q99_normal_rows"].to_numpy(dtype=float))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- gate
def decide(summary: pd.DataFrame, events: pd.DataFrame, pilot: dict, window: str = "7D") -> dict:
    """Pre-registered decision (configs/pilot.yaml gate.margin) for chronos2 against the best baseline."""
    alpha = float(pilot["scoring"]["alphas"][0])
    margin = float(pilot["gate"]["margin"])
    sel = summary[summary["history"].eq(window) & np.isclose(summary["alpha"].astype(float), alpha)]
    if "chronos2" not in set(sel["method"]) or not set(BASELINES) & set(sel["method"]):
        return {"decision": "unknown", "reason": "missing methods", "window": window, "alpha": alpha}
    care = sel.set_index("method")["CARE"]
    base = {m: care[m] for m in BASELINES if m in care.index}
    best = max(base, key=lambda m: -np.inf if pd.isna(base[m]) else base[m])
    diff = float(care["chronos2"] - base[best])
    ev = events[events["history"].eq(window) & np.isclose(events["alpha"].astype(float), alpha)]
    a = ev[ev["method"].eq("chronos2")].set_index("dataset")["event_score"]
    b = ev[ev["method"].eq(best)].set_index("dataset")["event_score"]
    common = a.index.intersection(b.index)
    wins, losses = int((a[common] > b[common]).sum()), int((a[common] < b[common]).sum())
    if pd.isna(diff):
        decision = "unknown"
    elif diff >= margin and wins > losses:
        decision = "go"
    elif diff <= -margin:
        decision = "stop"
    else:
        decision = "grey"
    return {"decision": decision, "window": window, "alpha": alpha, "margin": margin,
            "chronos2_CARE": float(care["chronos2"]), "best_baseline": best, "best_baseline_CARE": float(base[best]),
            "difference": diff, "datasets_compared": len(common), "chronos2_wins": wins, "chronos2_losses": losses}

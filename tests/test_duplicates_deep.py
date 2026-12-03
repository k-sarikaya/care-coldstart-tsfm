"""A2.2 duplicate investigation tests. All data here is SYNTHETIC, not real CARE data."""
import numpy as np
import pandas as pd

from care_coldstart.config import load_dataset_cfg
from care_coldstart.duplicates import duplicate_diagnostics
from care_coldstart.duplicates_deep import investigate, version_groups

N = 400
SHIFT = 6


def _frame(ts, asset, values):
    out = pd.DataFrame({"time_stamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "asset_id": asset, "id": range(len(ts)),
                        "train_test": "train", "status_type_id": 0})
    for i in range(values.shape[1]):
        out[f"sensor_{i}_avg"] = values[:, i]
    return out


def _cache(tmp_path):
    """Turbine T1: files 1 and 2 identical, file 5 is file 1 delayed by SHIFT intervals.
    Turbine T2: file 3. File 4 is labelled T1 but carries T2's values."""
    rng = np.random.default_rng(0)
    farm = tmp_path / "cache" / "Farm X"
    (farm / "datasets").mkdir(parents=True)
    (farm / "event_info.csv").write_text("event_id;event_label\n", encoding="utf-8")
    ts = pd.date_range("2021-03-01", periods=N, freq="10min")
    t1 = rng.normal(size=(N, 5)).round(3)
    t2 = rng.normal(size=(N, 5)).round(3)
    _frame(ts, "T1", t1).to_parquet(farm / "datasets" / "1.parquet")
    _frame(ts, "T1", t1).to_parquet(farm / "datasets" / "2.parquet")
    _frame(ts, "T2", t2).to_parquet(farm / "datasets" / "3.parquet")
    _frame(ts, "T1", t2).to_parquet(farm / "datasets" / "4.parquet")
    delayed = np.vstack([np.full((SHIFT, 5), np.nan), t1[:-SHIFT]])
    _frame(ts, "T1", delayed).to_parquet(farm / "datasets" / "5.parquet")
    return tmp_path / "cache"


def test_investigation_separates_time_shift_and_wrong_turbine(tmp_path):
    cfg = load_dataset_cfg()
    cache = _cache(tmp_path)
    pairs, _ = duplicate_diagnostics(cache, cfg)
    protocol = tmp_path / "protocol"
    protocol.mkdir()
    pairs.to_csv(protocol / "duplicate_pairs.csv", index=False)

    groups = version_groups(pd.read_csv(protocol / "duplicate_pairs.csv",
                                        dtype={"dataset_a": str, "dataset_b": str, "asset": str}))
    t1 = groups[groups["asset"] == "T1"]
    assert set(t1["datasets"]) == {"1|2", "4", "5"} and (t1["n_versions"] == 3).all()

    out = investigate(cache, protocol, cfg, max_lag=8, cross_sample=300)
    lags = out["dup_pair_lags"]
    shifted = lags[(lags["dataset_a"] == "1") & (lags["dataset_b"] == "5")]
    # file 5 at t holds file 1's value from t - SHIFT, so file 1 at t matches file 5 at t + SHIFT
    assert (shifted["best_lag_intervals"] == SHIFT).all()
    assert (shifted["agreement_best"] > 0.999).all() and (shifted["agreement_lag0"] < 0.05).all()

    cross = out["dup_cross_asset"]
    four = cross[cross["dataset"] == "4"].sort_values("agreement_best", ascending=False).iloc[0]
    assert four["other_dataset"] == "3" and four["other_asset"] == "T2"
    assert four["best_lag_intervals"] == 0 and four["agreement_best"] > 0.999

    cols = out["dup_pair_columns"]
    same = cols[(cols["dataset_a"] == "1") & (cols["dataset_b"] == "4")]
    assert (same["frac_equal"] < 0.05).all() and (same["r2"].abs() < 0.1).all()

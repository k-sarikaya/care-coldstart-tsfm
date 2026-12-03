"""A2 cold-start protocol tests. All data here is SYNTHETIC, not real CARE data."""
import pandas as pd
import pytest
import yaml

from conftest import run_script
from care_coldstart.config import load_dataset_cfg
from care_coldstart.protocol import (
    EVAL_CHECKS, HISTORY_CHECKS, SOURCE_CHECKS, build_protocol, check_split, exclusion_windows,
)

T0 = pd.Timestamp("2021-01-01 00:00:00")
STEP = pd.Timedelta("10min")


def _pcfg(**over) -> dict:
    cfg = {
        "history_windows": ["0h", "3h", "full"],
        "gap": "0h",
        "exclusion": {"anomaly_margin_before": "0h", "anomaly_margin_after": "0h", "normal_status_only": True},
        "source_pool": {"scope": "same_farm_other_assets", "partitions": ["train"],
                        "time_cutoff": "target_prediction_start", "lookback": "full"},
        "history_short_fraction": 0.5,
    }
    for key, value in over.items():
        cfg[key] = value
    return cfg


def _meta(start, n_train, n_pred, asset, bad_status_at=()):
    ts = pd.date_range(start, periods=n_train + n_pred, freq=STEP)
    status = [0] * (n_train + n_pred)
    for i in bad_status_at:
        status[i] = 4
    return pd.DataFrame({"ts": ts, "asset": asset,
                         "partition": ["train"] * n_train + ["prediction"] * (n_pred),
                         "status": status})


def _toy():
    """Farm F, turbines T1 and T2.
    d2 (target, T1): train rows 0..99, prediction rows 100..119, status 4 at row 95.
    d1 (T1): anomaly event covering d2 rows 90..92 (15:00-15:20).
    d3 (T2): train rows 0..109 on the same clock, status 5 at row 10, normal event."""
    meta = {
        ("F", "1"): _meta(T0 + 85 * STEP, 5, 10, "T1"),
        ("F", "2"): _meta(T0, 100, 20, "T1", bad_status_at=(95,)),
        ("F", "3"): _meta(T0, 110, 10, "T2"),
    }
    meta[("F", "3")].loc[10, "status"] = 5
    events = pd.DataFrame({
        "farm": "F",
        "event_id": ["1", "2", "3"],
        "label": ["anomaly", "normal", "normal"],
        "start": [T0 + 90 * STEP, T0 + 100 * STEP, T0 + 110 * STEP],
        "end": [T0 + 92 * STEP, T0 + 119 * STEP, T0 + 119 * STEP],
        "asset": ["T1", "T1", "T2"],
    })
    return meta, events


def _row(table, dataset, history):
    out = table[(table["dataset"] == dataset) & (table["history"] == history)]
    assert len(out) == 1
    return out.iloc[0]


def test_history_window_excludes_other_anomaly_and_bad_status():
    cfg = load_dataset_cfg()
    meta, events = _toy()
    tables = build_protocol(meta, events, cfg, _pcfg())
    split = _row(tables["splits"], "2", "3h")
    # window [13:40, 16:40) = rows 82..99 (18 rows); rows 90-92 lie in event 1, row 95 has status 4
    assert split["n_history_nominal"] == 18
    assert split["n_history_window_rows"] == 18
    assert split["n_excluded_other_events"] == 3
    assert split["n_excluded_status"] == 1
    assert split["n_history"] == 14
    assert not split["history_short"]
    # source: T2 train rows before 16:40 (rows 0..99) minus the status-5 row
    assert split["n_source_rows"] == 99
    assert split["source_assets"] == "T2"
    assert split["source_last"] < T0 + 100 * STEP
    assert tables["leakage_checks"]["all_pass"].all()


def test_zero_and_full_history():
    cfg = load_dataset_cfg()
    meta, events = _toy()
    tables = build_protocol(meta, events, cfg, _pcfg())
    zero = _row(tables["splits"], "2", "0h")
    assert zero["n_history"] == 0 and zero["n_history_nominal"] == 0 and not zero["history_short"]
    full = _row(tables["splits"], "2", "full")
    assert full["n_history_window_rows"] == 100
    assert full["n_history"] == 100 - 3 - 1


def test_source_pool_never_contains_target_turbine_and_is_deduplicated():
    cfg = load_dataset_cfg()
    meta, events = _toy()
    tables = build_protocol(meta, events, cfg, _pcfg())
    # target d3 (T2): source = T1 train rows of d1 and d2 before T2's prediction start, deduplicated,
    # minus the event-1 window (3 rows) and the status-4 row
    split = _row(tables["splits"], "3", "full")
    assert split["source_assets"] == "T1"
    assert split["n_source_rows"] == 100 - 3 - 1
    pool = tables["pool_stats"].iloc[0]
    assert pool["n_pool_rows_raw"] == 5 + 100 + 110
    assert pool["n_pool_rows_dedup"] == 100 + 110


def test_gap_and_margin_move_the_window():
    cfg = load_dataset_cfg()
    meta, events = _toy()
    pcfg = _pcfg(gap="1h", exclusion={"anomaly_margin_before": "20min", "anomaly_margin_after": "0h",
                                      "normal_status_only": True})
    tables = build_protocol(meta, events, cfg, pcfg)
    split = _row(tables["splits"], "2", "3h")
    # window [12:40, 15:40) = rows 76..93; event-1 window widened to rows 88..92; row 95 outside
    assert split["n_history_window_rows"] == 18
    assert split["n_excluded_other_events"] == 5
    assert split["n_excluded_status"] == 0
    assert split["n_history"] == 13
    assert pd.Timestamp(split["history_end"]) == T0 + 100 * STEP - pd.Timedelta("1h")
    assert tables["leakage_checks"]["all_pass"].all()


def test_short_history_is_flagged():
    cfg = load_dataset_cfg()
    meta, events = _toy()
    meta[("F", "2")].loc[82:99, "status"] = 4
    tables = build_protocol(meta, events, cfg, _pcfg())
    split = _row(tables["splits"], "2", "3h")
    assert split["n_history"] == 0 and split["history_short"]


# ---------------------------------------------------------------- each check must be able to fail
def _clean_split():
    cfg = load_dataset_cfg()
    meta, events = _toy()
    windows = exclusion_windows(events, _pcfg())
    target = meta[("F", "2")]
    hist = target.iloc[82:90].copy()
    source = meta[("F", "3")].iloc[11:100].copy()
    evaluation = target[target["partition"].eq("prediction")].copy()
    kwargs = dict(target_asset="T1", prediction_start=T0 + 100 * STEP, gap=pd.Timedelta(0),
                  n_prediction_rows=20, windows=windows, cfg=cfg, pcfg=_pcfg())
    return hist, source, evaluation, kwargs, meta


def test_clean_split_passes_every_check():
    hist, source, evaluation, kwargs, _ = _clean_split()
    out = check_split(hist, source, evaluation, **kwargs)
    assert set(out) == set(HISTORY_CHECKS + SOURCE_CHECKS + EVAL_CHECKS)
    assert all(out.values())


@pytest.mark.parametrize("corruption, failing", [
    ("hist_prediction_row", {"hist_before_cutoff", "hist_train_partition", "hist_eval_disjoint"}),
    ("hist_other_turbine", {"hist_target_asset"}),
    ("hist_bad_status", {"hist_normal_status"}),
    ("hist_anomaly_row", {"hist_outside_anomaly_windows"}),
    ("source_target_turbine", {"source_asset_disjoint", "source_outside_anomaly_windows"}),
    ("source_future_row", {"source_before_cutoff", "source_partition"}),
    ("source_bad_status", {"source_normal_status"}),
    ("source_duplicate", {"source_no_duplicates"}),
    ("eval_truncated", {"eval_full_prediction_partition"}),
])
def test_each_leakage_check_detects_its_violation(corruption, failing):
    hist, source, evaluation, kwargs, meta = _clean_split()
    target = meta[("F", "2")]
    if corruption == "hist_prediction_row":
        hist = pd.concat([hist, target.iloc[[100]]])
    elif corruption == "hist_other_turbine":
        hist = pd.concat([hist, meta[("F", "3")].iloc[[50]]])
    elif corruption == "hist_bad_status":
        hist = pd.concat([hist, target.iloc[[95]]])
    elif corruption == "hist_anomaly_row":
        hist = pd.concat([hist, target.iloc[[91]]])
    elif corruption == "source_target_turbine":
        source = pd.concat([source, target.iloc[[91]]])
    elif corruption == "source_future_row":
        source = pd.concat([source, meta[("F", "3")].iloc[[115]]])
    elif corruption == "source_bad_status":
        source = pd.concat([source, meta[("F", "3")].iloc[[10]]])
    elif corruption == "source_duplicate":
        source = pd.concat([source, source.iloc[[0]]])
    elif corruption == "eval_truncated":
        evaluation = evaluation.iloc[:-1]
    out = check_split(hist, source, evaluation, **kwargs)
    assert {name for name, ok in out.items() if not ok} == failing


# ---------------------------------------------------------------- end to end on the synthetic CARE tree
def test_protocol_scripts_end_to_end(synthetic, env, tmp_path):
    protocol_yaml = tmp_path / "protocol.yaml"
    protocol_yaml.write_text(yaml.safe_dump(_pcfg(history_windows=["0h", "2h", "full"])), encoding="utf-8")
    execution_env = {**env, "CARE_DATA_ROOT": synthetic.parent, "CARE_PROTOCOL_YAML": protocol_yaml}
    run_script("convert_to_parquet.py", execution_env)
    run_script("01_data_hygiene.py", execution_env)
    run_script("03_coldstart_protocol.py", execution_env)
    out = env["CARE_RESULTS_ROOT"] / "03_protocol"
    splits = pd.read_csv(out / "splits.csv", dtype={"dataset": str})
    checks = pd.read_csv(out / "leakage_checks.csv", dtype={"dataset": str})
    consistency = pd.read_csv(out / "consistency_with_hygiene.csv", dtype={"dataset": str})
    assert len(splits) == 4 * 3 and checks["all_pass"].all()
    assert consistency["match"].all() and len(consistency) == 4
    # Wind Farm A dataset 0 (turbine A1): prediction starts at row 60 (10:00);
    # 2h window = rows 48..59; source = turbine A2 train rows before 10:00 (rows 0..59)
    row = splits[(splits["farm"] == "Wind Farm A") & (splits["dataset"] == "0") & (splits["history"] == "2h")].iloc[0]
    assert row["n_history"] == 12 and row["n_source_rows"] == 60 and row["source_assets"] == "A2"
    report = run_script("print_report_a2.py", execution_env)
    assert "RAPOR A2 — VERİ" in report.stdout
    assert "all_pass = False: 0" in report.stdout

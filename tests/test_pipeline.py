import json
import os

import pandas as pd
from conftest import run_script


def _pipeline(synthetic, env):
    e = {**env, "CARE_DATA_ROOT": synthetic.parent}
    run_script("convert_to_parquet.py", e)
    run_script("00_data_audit.py", e)
    return e


def test_end_to_end(synthetic, env):
    e = _pipeline(synthetic, env)
    audit = env["CARE_RESULTS_ROOT"] / "00_audit"
    (audit / "environment.json").write_text(json.dumps(
        {"python": "x", "gpu": "none", "free_bytes_data_root": 1, "free_bytes_drive_cache": 2}))
    res = run_script("print_report_a0.py", e)

    assert (env["CARE_CACHE_ROOT"] / "Wind Farm A" / "datasets" / "0.parquet").exists()
    assert (env["CARE_CACHE_ROOT"] / "Wind Farm A" / "event_info.csv").exists()
    storage = pd.read_csv(audit / "storage.csv")
    assert list(storage["kind"]) == ["csv", "parquet_zstd"] and (storage["total_bytes"] > 0).all()

    farms = pd.read_csv(audit / "farms.csv").set_index("farm")
    assert farms.loc["Wind Farm A", "n_datasets"] == 2
    assert farms.loc["Wind Farm A", "n_assets"] == 2
    assert farms.loc["Wind Farm A", "n_features"] == 3
    assert farms.loc["Wind Farm B", "sampling_interval_median_s"] == 600

    events = pd.read_csv(audit / "events.csv")
    assert len(events) == 4 and set(events["event_label"]) == {"anomaly", "normal"}

    ds = pd.read_csv(audit / "datasets.csv", dtype={"dataset": str})
    a0 = ds[(ds.farm == "Wind Farm A") & (ds.dataset == "0")].iloc[0]
    assert a0.n_rows == 120 and a0.partition_column == "train_test"
    assert a0.partition_counts == "prediction:60;train:60"
    assert a0.duplicate_timestamps == 1
    assert ds[ds.farm == "Wind Farm B"].longest_zero_run.max() == 10
    assert ds[ds.farm == "Wind Farm A"].longest_zero_run.max() < 10

    hist = pd.read_csv(audit / "turbine_history.csv", dtype={"event_id": str})
    h = hist[(hist.farm == "Wind Farm A") & (hist.event_id == "0")].iloc[0]
    assert h.train_rows == 60
    assert abs(h.train_span_days - 59 * 600 / 86400) < 1e-9

    overlap = pd.read_csv(audit / "feature_overlap.csv").set_index("feature")
    assert overlap.loc["sensor_0_avg", "scope"] == "common"
    assert overlap.loc["power_avg", "scope"] == "farm_specific"

    md = (audit / "readme_summary.md").read_text()
    assert "status_type_id is an integer column; its meaning is not described here." in md

    assert "RAPOR A0 — VERİ" in res.stdout
    assert "eğitim/tahmin sütunu: ['train_test']" in res.stdout
    assert "(dosya yok: events.csv)" not in res.stdout


def test_convert_is_idempotent(synthetic, env):
    e = {**env, "CARE_DATA_ROOT": synthetic.parent}
    run_script("convert_to_parquet.py", e)
    pq = env["CARE_CACHE_ROOT"] / "Wind Farm A" / "datasets" / "0.parquet"
    before = os.stat(pq).st_mtime_ns
    res = run_script("convert_to_parquet.py", e)
    assert os.stat(pq).st_mtime_ns == before
    assert "up to date" in res.stdout
    (synthetic / "Wind Farm A" / "datasets" / "0.csv").write_text(
        (synthetic / "Wind Farm A" / "datasets" / "0.csv").read_text() + "\n")
    # a changed CSV size triggers regeneration
    run_script("convert_to_parquet.py", e)
    assert os.stat(pq).st_mtime_ns != before


def test_report_without_audit_files(env):
    res = run_script("print_report_a0.py", env)
    assert res.stdout.count("(dosya yok") >= 8

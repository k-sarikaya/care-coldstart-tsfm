import gc
import tracemalloc

import pandas as pd

from conftest import run_script
from synthetic_care import make_synthetic_care
from care_coldstart.config import load_dataset_cfg
from care_coldstart.convert import convert_all
from care_coldstart.hygiene import run_hygiene


EXPECTED_CONSTANT_COLUMNS = [
    ("Wind Farm A", "0", 60, 3, 0, "", ""),
    ("Wind Farm A", "1", 80, 3, 0, "", ""),
    ("Wind Farm B", "0", 60, 2, 0, "", ""),
    ("Wind Farm B", "1", 80, 2, 0, "", ""),
]

EXPECTED_ZERO_RUNS = [
    ("Wind Farm A", "0", 3, 1, 0.0069444444444444, "wind_speed_avg",
     "sensor_0_avg:0|sensor_1_avg:0|wind_speed_avg:0"),
    ("Wind Farm A", "1", 3, 1, 0.0069444444444444, "wind_speed_avg",
     "sensor_0_avg:0|sensor_1_avg:0|wind_speed_avg:0"),
    ("Wind Farm B", "0", 2, 10, 0.0694444444444444, "sensor_0_avg",
     "sensor_0_avg:0.0833333333333|power_avg:0"),
    ("Wind Farm B", "1", 2, 10, 0.0694444444444444, "sensor_0_avg",
     "sensor_0_avg:0.0833333333333|power_avg:0"),
]

EXPECTED_CONTAMINATION = [
    ("Wind Farm A", "0", "A1", "2020-01-01 00:00:00", "2020-01-01 09:50:00", "", 0, 0, ""),
    ("Wind Farm A", "1", "A2", "2020-01-01 00:00:00", "2020-01-01 13:10:00", "", 0, 0, ""),
    ("Wind Farm B", "0", "B1", "2020-01-01 00:00:00", "2020-01-01 09:50:00", "", 0, 0, ""),
    ("Wind Farm B", "1", "B2", "2020-01-01 00:00:00", "2020-01-01 13:10:00", "", 0, 0, ""),
]

EXPECTED_STATUS_BY_PARTITION = [
    ("Wind Farm A", "0", "prediction", 2, 30),
    ("Wind Farm A", "0", "prediction", 0, 30),
    ("Wind Farm A", "0", "train", 2, 33),
    ("Wind Farm A", "0", "train", 0, 27),
    ("Wind Farm A", "1", "prediction", 2, 20),
    ("Wind Farm A", "1", "prediction", 0, 20),
    ("Wind Farm A", "1", "train", 0, 43),
    ("Wind Farm A", "1", "train", 2, 37),
    ("Wind Farm B", "0", "prediction", 0, 37),
    ("Wind Farm B", "0", "prediction", 2, 23),
    ("Wind Farm B", "0", "train", 0, 34),
    ("Wind Farm B", "0", "train", 2, 26),
    ("Wind Farm B", "1", "prediction", 0, 22),
    ("Wind Farm B", "1", "prediction", 2, 18),
    ("Wind Farm B", "1", "train", 0, 41),
    ("Wind Farm B", "1", "train", 2, 39),
]


def test_hygiene_and_baselines_end_to_end(synthetic, env):
    execution_env = {**env, "CARE_DATA_ROOT": synthetic.parent}
    run_script("convert_to_parquet.py", execution_env)
    run_script("01_data_hygiene.py", execution_env)
    hygiene = env["CARE_RESULTS_ROOT"] / "01_hygiene"
    constants = pd.read_csv(hygiene / "constant_columns.csv")
    assert constants["constant_count"].max() >= 0
    assert (hygiene / "zero_runs.csv").exists()
    assert (hygiene / "event_conflicts.csv").exists()
    assert (hygiene / "train_contamination.csv").exists()
    assert (hygiene / "status_by_partition.csv").exists()

    run_script("02_control_baselines.py", execution_env)
    baseline = env["CARE_RESULTS_ROOT"] / "02_baselines"
    per_event = pd.read_csv(baseline / "per_event.csv")
    summary = pd.read_csv(baseline / "summary.csv")
    comparison = pd.read_csv(baseline / "comparison_to_paper.csv")
    assert {"all_normal", "all_anomaly", "random", "isolation_forest"} <= set(per_event["method"])
    assert set(summary["variant"]) == {
        "authors_note",
        "strict",
        "authors_note_no_conflict",
    }
    assert len(comparison) == 4
    assert (summary["n_prediction_rows"] > 0).all()

    report = run_script("print_report_a1.py", execution_env)
    assert "RAPOR A1 — VERİ" in report.stdout


def test_hygiene_outputs_match_pre_memory_fix_snapshot(synthetic, tmp_path):
    cache = tmp_path / "cache"
    output = tmp_path / "hygiene"
    cfg = load_dataset_cfg()
    convert_all(synthetic.parent, cache, cfg, log=lambda *_args: None)
    run_hygiene(cache, output, cfg)

    constants = pd.read_csv(
        output / "constant_columns.csv",
        dtype={"dataset": str},
        keep_default_na=False,
    )
    assert list(constants.itertuples(index=False, name=None)) == EXPECTED_CONSTANT_COLUMNS

    zero_runs = pd.read_csv(
        output / "zero_runs.csv",
        dtype={"dataset": str},
        keep_default_na=False,
    )
    assert list(zero_runs.itertuples(index=False, name=None)) == EXPECTED_ZERO_RUNS

    conflicts = pd.read_csv(output / "event_conflicts.csv", keep_default_na=False)
    assert conflicts.empty
    assert list(conflicts.columns) == [
        "farm", "asset_id", "event_id_left", "event_label_left",
        "event_start_left", "event_end_left", "event_id_right",
        "event_label_right", "event_start_right", "event_end_right",
    ]

    contamination = pd.read_csv(
        output / "train_contamination.csv",
        dtype={"dataset": str},
        keep_default_na=False,
    )
    assert list(contamination.itertuples(index=False, name=None)) == EXPECTED_CONTAMINATION

    statuses = pd.read_csv(
        output / "status_by_partition.csv",
        dtype={"dataset": str},
        keep_default_na=False,
    )
    assert list(statuses.itertuples(index=False, name=None)) == EXPECTED_STATUS_BY_PARTITION


def test_hygiene_synthetic_peak_memory_is_recorded(synthetic, tmp_path):
    cache = tmp_path / "cache"
    output = tmp_path / "hygiene"
    cfg = load_dataset_cfg()
    convert_all(synthetic.parent, cache, cfg, log=lambda *_args: None)
    gc.collect()
    tracemalloc.start()
    run_hygiene(cache, output, cfg)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak > 0
    print(f"synthetic_hygiene_peak_bytes={peak}")


def test_hygiene_handles_event_info_missing_asset_column(tmp_path):
    """Mirrors the real Wind Farm A data, whose shipped event_info.csv has
    no asset_id column at all (observed via 00_data_audit.py on the real
    CARE to Compare download). run_hygiene must fall back to the asset id
    stored in each event's own dataset file instead of raising KeyError,
    and must produce the SAME event_conflicts.csv / train_contamination.csv
    rows as when the column is present and already filled in."""
    cfg = load_dataset_cfg()

    root_with = make_synthetic_care(tmp_path / "with_asset" / "src")
    cache_with = tmp_path / "with_asset" / "cache"
    output_with = tmp_path / "with_asset" / "hygiene"
    convert_all(root_with.parent, cache_with, cfg, log=lambda *_args: None)
    run_hygiene(cache_with, output_with, cfg)

    root_without = make_synthetic_care(tmp_path / "without_asset" / "src")
    event_path = root_without / "Wind Farm A" / "event_info.csv"
    events = pd.read_csv(event_path, sep=";", dtype=str, keep_default_na=False)
    assert "asset_id" in events.columns  # sanity check on the fixture itself
    events.drop(columns=["asset_id"]).to_csv(event_path, sep=";", index=False)
    cache_without = tmp_path / "without_asset" / "cache"
    output_without = tmp_path / "without_asset" / "hygiene"
    convert_all(root_without.parent, cache_without, cfg, log=lambda *_args: None)
    run_hygiene(cache_without, output_without, cfg)  # must not raise KeyError

    for name in ("event_conflicts.csv", "train_contamination.csv"):
        with_asset = pd.read_csv(output_with / name, dtype=str, keep_default_na=False)
        without_asset = pd.read_csv(output_without / name, dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(with_asset, without_asset)

"""A2.3 time-axis check tests. All data here is SYNTHETIC, not real CARE data."""
import numpy as np
import pandas as pd

from care_coldstart.alignment import check_alignment, choose_signal
from care_coldstart.config import load_dataset_cfg

SHIFT_DAYS = 40


def _write(farm, name, ts, asset, values):
    pd.DataFrame({"time_stamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "asset_id": asset, "id": range(len(ts)),
                  "train_test": "train", "status_type_id": 0, "wind_speed_3_avg": values,
                  "sensor_1_avg": 1.0}).to_parquet(farm / "datasets" / f"{name}.parquet")


def test_alignment_finds_day_shift_and_unrelated_file(tmp_path):
    rng = np.random.default_rng(1)
    farm = tmp_path / "cache" / "Farm X"
    (farm / "datasets").mkdir(parents=True)
    (farm / "event_info.csv").write_text("event_id\n", encoding="utf-8")
    full = pd.date_range("2021-01-01", "2023-06-30 23:50", freq="10min")
    daily_weather = pd.Series(rng.normal(size=len(full) // 144 + 2), index=pd.date_range("2021-01-01", periods=len(full) // 144 + 2, freq="1D"))
    weather = daily_weather.reindex(full, method="ffill").to_numpy() + np.sin(np.arange(len(full)) / 144 * 2 * np.pi)
    window = (full >= "2022-01-01") & (full < "2023-01-01")
    ts = full[window]
    for i, asset in enumerate(["T1", "T2", "T3", "T4"]):
        _write(farm, str(i), ts, asset, weather[window] + rng.normal(scale=0.3, size=len(ts)))
    shifted = full[window] - pd.Timedelta(days=SHIFT_DAYS)  # values from 40 days earlier
    _write(farm, "4", ts, "T1", pd.Series(weather, index=full).reindex(shifted).to_numpy())
    _write(farm, "5", ts, "T2", rng.normal(size=len(ts)))
    table = check_alignment(tmp_path / "cache", load_dataset_cfg(), max_lag_days=60, min_overlap_days=30)
    table = table.set_index("dataset")
    for d in ["0", "1", "2", "3"]:
        assert table.loc[d, "best_lag_days"] == 0 and table.loc[d, "corr_lag0"] > 0.9
        assert table.loc[d, "best_lag_hours"] == 0
    # file 4 stamped t holds the weather of t - 40 days
    assert table.loc["4", "best_lag_days"] == -SHIFT_DAYS and table.loc["4", "corr_best"] > 0.9
    assert table.loc["4", "corr_lag0"] < 0.5
    assert table.loc["4", "best_lag_hours"] == -SHIFT_DAYS * 24
    assert abs(table.loc["5", "corr_best"]) < 0.5
    assert (table["signal"] == "wind_speed_3_avg").all()


def test_choose_signal_order():
    assert choose_signal(["power_1_avg", "wind_speed_9_avg", "x_avg"]) == "wind_speed_9_avg"
    assert choose_signal(["power_1_avg", "x_avg"]) == "power_1_avg"
    assert choose_signal(["sensor_2_avg", "sensor_1_avg"]) == "sensor_1_avg"
    assert choose_signal(["a", "b"]) is None

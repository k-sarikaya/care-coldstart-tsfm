"""Generator for a SYNTHETIC CARE-like directory tree used only by the tests.

Nothing here is real data. All values come from a fixed-seed random generator.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT_NAME = "SYNTHETIC_CARE_LIKE_NOT_REAL_DATA"
SEP = ";"

README = """SYNTHETIC TEST DATA - NOT REAL DATA
This file belongs to a synthetic structure created for unit tests.
The column train_test marks each row as train or prediction.
status_type_id is an integer column; its meaning is not described here.
Missing values in farm B are filled with zero (synthetic statement).
event_start and event_end delimit the event (synthetic statement).
"""

FARMS = {
    "Wind Farm A": {"features": ["sensor_0_avg", "sensor_1_avg", "wind_speed_avg"], "zero_fill": False},
    "Wind Farm B": {"features": ["sensor_0_avg", "power_avg"], "zero_fill": True},
}


def _make_dataset(rng, n_rows: int, features, asset: str, n_train: int, zero_fill: bool, dup: bool):
    ts = pd.date_range("2020-01-01", periods=n_rows, freq="10min")
    df = pd.DataFrame({"time_stamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "asset_id": asset,
                       "id": np.arange(n_rows)})
    df["train_test"] = ["train"] * n_train + ["prediction"] * (n_rows - n_train)
    df["status_type_id"] = rng.choice([0, 2], size=n_rows)
    for f in features:
        df[f] = rng.normal(10, 2, size=n_rows).round(3)
    if zero_fill:
        df.loc[5:14, features[0]] = 0.0  # a run of 10 zeros
    df.loc[3, features[-1]] = np.nan
    if dup:
        df.loc[n_rows - 1, "time_stamp"] = df.loc[n_rows - 2, "time_stamp"]
    return df


def make_synthetic_care(base: Path) -> Path:
    rng = np.random.default_rng(SEED)
    root = base / ROOT_NAME
    root.mkdir(parents=True)
    (root / "README.md").write_text(README, encoding="utf-8")
    for farm, spec in FARMS.items():
        fd = root / farm
        (fd / "datasets").mkdir(parents=True)
        events = []
        for i, (label, n_train) in enumerate([("anomaly", 60), ("normal", 80)]):
            asset = f"{farm[-1]}{i + 1}"
            df = _make_dataset(rng, 120, spec["features"], asset, n_train, spec["zero_fill"], dup=(i == 0))
            df.to_csv(fd / "datasets" / f"{i}.csv", sep=SEP, index=False)
            start = df.loc[n_train, "time_stamp"]
            events.append({"event_id": i, "asset_id": asset, "event_label": label, "event_start": start,
                           "event_end": df.loc[n_train + 10, "time_stamp"],
                           "event_description": f"synthetic {label} event"})
        pd.DataFrame(events).to_csv(fd / "event_info.csv", sep=SEP, index=False)
        pd.DataFrame({"feature": spec["features"] + ["train_test"],
                      "description": ["synthetic"] * (len(spec["features"]) + 1)}
                     ).to_csv(fd / "feature_description.csv", sep=SEP, index=False)
    return root


def zip_tree(root: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(root.rglob("*")):
            zf.write(p, p.relative_to(root.parent))
    return zip_path

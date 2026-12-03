"""A3-pilot tests. All data is SYNTHETIC; the Chronos-2 pipeline is replaced by a fake."""
import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import REPO, run_script
from care_coldstart.config import load_dataset_cfg, load_pilot_cfg, load_protocol_cfg
from care_coldstart import pilot as P

FARM = "Wind Farm B"
START = pd.Timestamp("2021-01-01")
TRAIN_DAYS, PRED_DAYS = 8, 3
DESCRIPTIONS = [
    ("wind_speed", "Wind speed"), ("power", "Active power"), ("temp_out", "Outside temperature"),
    ("rotor", "Rotor speed"), ("gear_rot", "Gearbox rotational speed"),
    ("gb_temp", "Gearbox bearing temperature"), ("gen_temp", "Generator bearing temperature"),
    ("amb", "Ambient temperature of nacelle"),
]
#            dataset, asset, label; T4 runs on a later clock so that some source rows lie after other targets' cutoff
DATASETS = [("0", "T1", "anomaly"), ("1", "T2", "normal"), ("2", "T3", "normal"), ("3", "T4", "anomaly")]
OFFSET_DAYS = {"3": 5}


def make_cache(root, seed=7):
    rng = np.random.default_rng(seed)
    farm = root / FARM
    (farm / "datasets").mkdir(parents=True)
    n_train, n_pred = TRAIN_DAYS * 144, PRED_DAYS * 144
    events = []
    for dataset, asset, label in DATASETS:
        ts = pd.date_range(START + pd.Timedelta(days=OFFSET_DAYS.get(dataset, 0)), periods=n_train + n_pred, freq="10min")
        wind = np.clip(8 + 3 * np.sin(np.arange(len(ts)) / 90 + int(dataset)) + rng.normal(0, .5, len(ts)), 0, None)
        power = np.clip(wind ** 3 * 2.0, 0, 1500) + rng.normal(0, 5, len(ts))
        temp_out = 10 + 5 * np.sin(np.arange(len(ts)) / 500) + rng.normal(0, .2, len(ts))
        frame = pd.DataFrame({
            "time_stamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "asset_id": asset, "id": np.arange(len(ts)),
            "train_test": ["train"] * n_train + ["prediction"] * n_pred,
            "status_type_id": 0,
            "wind_speed_avg": wind, "power_avg": power, "temp_out_avg": temp_out,
            "rotor_avg": wind * 1.5 + rng.normal(0, .1, len(ts)), "gear_rot_avg": wind * 60 + rng.normal(0, 1, len(ts)),
            "gb_temp_avg": 30 + 0.02 * power + 0.5 * temp_out + rng.normal(0, .3, len(ts)),
            "gen_temp_avg": 35 + 0.03 * power + 0.3 * temp_out + rng.normal(0, .3, len(ts)),
            "amb_avg": rng.normal(20, 1, len(ts)),
        })
        start = n_train + 60
        end = start + 120
        if label == "anomaly":
            frame.loc[start:end, ["gb_temp_avg", "gen_temp_avg"]] += 25.0
        frame.to_parquet(farm / "datasets" / f"{dataset}.parquet")
        events.append({"event_id": dataset, "asset_id": asset, "event_label": label,
                       "event_start": ts[start].strftime("%Y-%m-%d %H:%M:%S"),
                       "event_end": ts[end].strftime("%Y-%m-%d %H:%M:%S"), "event_description": "synthetic"})
    pd.DataFrame(events).to_csv(farm / "event_info.csv", sep=";", index=False)
    pd.DataFrame({"sensor_name": [n for n, _ in DESCRIPTIONS],
                  "statistics_type": ["average,maximum"] * len(DESCRIPTIONS),
                  "description": [d for _, d in DESCRIPTIONS]}).to_csv(farm / "feature_description.csv", sep=";", index=False)
    return root


def pilot_cfg(**over):
    cfg = copy.deepcopy(load_pilot_cfg())
    cfg.update(histories=["0D", "2D", "full"],
               context={"block_steps": 144, "min_block_fraction": 0.9, "source_blocks": 4,
                        "calibration_blocks": 3, "max_context_steps": 4096})
    cfg["selection"]["covariates"] = ['^Wind speed$', '^Active power$', '^Outside temperature$', '^Rotor speed$',
                                      '^Gearbox rotational speed$']
    cfg.update(over)
    return cfg


def protocol_cfg():
    cfg = copy.deepcopy(load_protocol_cfg())
    cfg["source_pool"]["version_rule"] = "all"
    return cfg


@pytest.fixture
def prep(tmp_path):
    cache = make_cache(tmp_path / "cache")
    return P.prepare(cache, load_dataset_cfg(), protocol_cfg(), pilot_cfg())


class FakePipeline:
    """Linear regression of the context targets on the context covariates, applied to future covariates."""
    quantiles = [0.1, 0.5, 0.9]

    def __init__(self):
        self.calls = []

    def predict(self, inputs, prediction_length, batch_size=256, context_length=None, **kw):
        self.calls.append({"n": len(inputs), "prediction_length": prediction_length, "context_length": context_length,
                           "inputs": inputs})
        out = []
        for item in inputs:
            names = sorted(item["past_covariates"])
            x = np.column_stack([item["past_covariates"][n] for n in names])
            ok = ~np.isnan(x).any(axis=1)
            design = np.column_stack([x[ok], np.ones(ok.sum())])
            future = np.column_stack([item["future_covariates"][n] for n in names])
            fdesign = np.column_stack([future, np.ones(len(future))])
            rows = []
            for series in item["target"]:
                good = ok & ~np.isnan(series)
                coef, *_ = np.linalg.lstsq(np.column_stack([x[good], np.ones(good.sum())]), series[good], rcond=None)
                mid = fdesign @ coef
                rows.append(np.stack([mid - 1, mid, mid + 1]))
            out.append(np.stack(rows).astype(np.float32))
        return out


# --------------------------------------------------------------------------- selection
def test_selection_picks_targets_and_covariates(prep):
    assert prep.targets == ["gb_temp_avg", "gen_temp_avg"]
    assert prep.covariates == ["wind_speed_avg", "power_avg", "temp_out_avg", "rotor_avg", "gear_rot_avg"]
    assert "amb_avg" not in prep.targets


def test_selection_rejects_ambiguous_or_missing_covariate():
    description = pd.DataFrame({"sensor_name": ["a", "b", "t"], "statistics_type": ["average"] * 3,
                                "description": ["Wind speed", "Wind speed 2", "Gearbox bearing temperature"]})
    pilot = pilot_cfg()
    pilot["selection"]["covariates"] = ["Wind speed"]
    with pytest.raises(ValueError, match="matches 2"):
        P.select_columns(description, ["a_avg", "b_avg", "t_avg"], pilot)
    pilot["selection"]["covariates"] = ["Nothing"]
    with pytest.raises(ValueError, match="matches 0"):
        P.select_columns(description, ["a_avg", "b_avg", "t_avg"], pilot)


# --------------------------------------------------------------------------- splits
def test_split_is_clean_and_disjoint(prep):
    for dataset in prep.datasets:
        for label in prep.pilot["histories"]:
            split = P.target_split(prep, dataset, label)
            assert all(split["checks"].values()), split["checks"]
            asset = split["asset"]
            cal = pd.concat(split["cal"])
            ctx = pd.concat(split["ctx"])
            hist = split["hist"]
            for part in (cal, ctx):
                assert len(part) and (part["asset"] != asset).all()
                assert part["ts"].max() < split["pred_start"]
            assert hist.empty or hist["ts"].max() < split["pred_start"]
            keys = lambda f: set(zip(f["asset"], f["ts"].dt.floor("1D")))
            assert not (keys(cal) & keys(ctx))
            assert len(split["cal"]) == 3 and len(split["ctx"]) == 4


def test_history_lengths_follow_the_window(prep):
    n0 = len(P.history_rows(prep, "1", "0D")[0])
    n2 = len(P.history_rows(prep, "1", "2D")[0])
    nf = len(P.history_rows(prep, "1", "full")[0])
    assert n0 == 0 and n2 == 2 * 144 and nf == TRAIN_DAYS * 144


def test_split_matches_protocol_row_counts(prep):
    from care_coldstart.protocol import build_protocol
    pcfg = {**prep.pcfg, "history_windows": ["2D", "full"]}
    tables = build_protocol(prep.meta, P.read_events(prep.cache_root, prep.cfg, prep.meta), prep.cfg, pcfg)
    splits = tables["splits"]
    for dataset in prep.datasets:
        for label in ("2D", "full"):
            row = splits[(splits["dataset"] == dataset) & (splits["history"] == label)].iloc[0]
            assert row["n_history"] == len(P.history_rows(prep, dataset, label)[0])


def test_sample_blocks_are_disjoint_and_deterministic():
    ts = pd.date_range("2021-01-01", periods=144 * 6, freq="10min")
    frames = [pd.DataFrame({"ts": ts, "asset": a}) for a in ("A", "B", "C")]
    source = pd.concat(frames, ignore_index=True)
    one = P.sample_blocks(source, np.random.default_rng(1), 3, 5, 144, 0.9)
    two = P.sample_blocks(source, np.random.default_rng(1), 3, 5, 144, 0.9)
    assert one[2] == two[2] and one[3] == two[3]
    assert not set(one[2]) & set(one[3])
    assert len(one[0]) == 3 and len(one[1]) == 5


def test_run_pilot_stops_on_failed_check(prep, monkeypatch):
    real = P.target_split

    def broken(*args, **kwargs):
        split = real(*args, **kwargs)
        split["checks"]["source_asset_disjoint"] = False
        return split

    monkeypatch.setattr(P, "target_split", broken)
    with pytest.raises(RuntimeError, match="failed checks"):
        P.run_pilot(prep, {"gbm": lambda: P.GbmNbm()}, datasets=["0"])


def test_run_pilot_rejects_unknown_dataset(prep):
    with pytest.raises(ValueError, match="unknown datasets"):
        P.run_pilot(prep, {"gbm": lambda: P.GbmNbm()}, datasets=["999"])


# --------------------------------------------------------------------------- models
def test_chronos_adapter_chunks_and_freezes_context():
    pipeline = FakePipeline()
    model = P.Chronos2Nbm(pipeline, horizon=144, max_context=500)
    rng = np.random.default_rng(0)
    src = (rng.normal(size=(400, 2)), rng.normal(size=(400, 3)))
    hist = (rng.normal(size=(300, 2)), rng.normal(size=(300, 3)))
    model.fit(src, hist)
    assert len(model.ctx_y) == 500
    xs = [rng.normal(size=(300, 2)), rng.normal(size=(144, 2)), np.empty((0, 2))]
    out = model.predict_many(xs)
    assert [len(o) for o in out] == [300, 144, 0]
    assert out[0].shape == (300, 3)
    call = pipeline.calls[0]
    assert call["n"] == 4 and call["prediction_length"] == 144 and call["context_length"] == 500
    first = call["inputs"][0]
    assert first["target"].shape == (3, 500)
    assert all(len(v) == 500 for v in first["past_covariates"].values())
    assert all(len(v) == 144 for v in first["future_covariates"].values())
    assert all(item["target"] is first["target"] for item in call["inputs"])  # same frozen context object


def test_models_detect_a_shifted_sensor(prep):
    split = P.target_split(prep, "0", "2D")
    hist = P.arrays(split["hist"], prep)
    src = P.arrays(pd.concat(split["ctx"], ignore_index=True), prep)
    cal = [P.arrays(b, prep) for b in split["cal"]]
    ev_x, ev_y = P.arrays(split["eval"], prep)
    for model in (P.Chronos2Nbm(FakePipeline(), horizon=144), P.GbmNbm(seed=0), P.IsolationNbm(seed=0)):
        model.fit(src, hist)
        model.calibrate(cal)
        score = P.smooth(model.scores([(ev_x, ev_y)])[0], 6)
        ts = split["eval"]["ts"].reset_index(drop=True)
        event = ((ts >= split["eval"]["ts"].iloc[60]) & (ts <= split["eval"]["ts"].iloc[180])).to_numpy()
        assert score[event].mean() > score[~event].mean(), model.name


# --------------------------------------------------------------------------- end to end
def test_run_pilot_end_to_end_is_deterministic(prep):
    factories = {"chronos2": lambda: P.Chronos2Nbm(FakePipeline(), horizon=144),
                 "gbm": lambda: P.GbmNbm(seed=1), "iforest": lambda: P.IsolationNbm(seed=1)}
    a = P.run_pilot(prep, factories)
    b = P.run_pilot(prep, factories)
    summary = a["summary"]
    assert len(summary) == 3 * 3 * 3  # methods x histories x alphas
    assert summary["CARE"].notna().all()
    pd.testing.assert_frame_equal(summary, b["summary"])
    assert a["checks"]["all_pass"].all()
    assert set(a["events"]["event_label"]) == {"anomaly", "normal"}
    assert {"event_score", "method", "history", "alpha", "dataset"} <= set(a["events"].columns)
    best = summary[(summary["method"] == "chronos2") & (summary["history"] == "2D")]["CARE"].max()
    assert best > 0.5
    decision = P.decide(summary, a["events"], {**prep.pilot, "histories": ["2D"]}, window="2D")
    assert decision["decision"] in {"go", "grey", "stop"}


def test_zero_target_rows_are_missing(prep):
    frame = pd.DataFrame({"gb_temp_avg": [0.0, 5.0], "gen_temp_avg": [3.0, 0.0], "wind_speed_avg": [0.0, 1.0],
                          "power_avg": [0.0, 1.0], "temp_out_avg": [0.0, 1.0], "rotor_avg": [0.0, 1.0],
                          "gear_rot_avg": [0.0, 1.0]})
    x, y = P.arrays(frame, prep)
    assert np.isnan(y[0, 0]) and np.isnan(y[1, 1]) and y[1, 0] == 5.0
    assert x[0, 0] == 0.0  # a zero covariate is a real value


# --------------------------------------------------------------------------- gate
def _tables(chronos, gbm, iforest, wins=None):
    rows = [{"method": m, "history": "7D", "alpha": 0.05, "CARE": c}
            for m, c in (("chronos2", chronos), ("gbm", gbm), ("iforest", iforest))]
    wins = wins if wins is not None else (3, 1)
    datasets = [str(i) for i in range(4)]
    chron = [1.0] * wins[0] + [0.0] * wins[1] + [0.5] * (4 - sum(wins))
    base = [0.0] * wins[0] + [1.0] * wins[1] + [0.5] * (4 - sum(wins))
    ev = [{"method": "chronos2", "history": "7D", "alpha": 0.05, "dataset": d, "event_score": s} for d, s in zip(datasets, chron)]
    ev += [{"method": "gbm", "history": "7D", "alpha": 0.05, "dataset": d, "event_score": s} for d, s in zip(datasets, base)]
    return pd.DataFrame(rows), pd.DataFrame(ev)


@pytest.mark.parametrize("chronos,gbm,iforest,wins,expected", [
    (0.75, 0.60, 0.55, (3, 1), "go"),
    (0.75, 0.60, 0.55, (1, 3), "grey"),     # margin met but fewer paired wins
    (0.62, 0.60, 0.55, (3, 1), "grey"),
    (0.50, 0.60, 0.55, (1, 3), "stop"),
])
def test_gate(chronos, gbm, iforest, wins, expected):
    summary, events = _tables(chronos, gbm, iforest, wins)
    decision = P.decide(summary, events, load_pilot_cfg(), window="7D")
    assert decision["decision"] == expected, decision
    assert decision["best_baseline"] == "gbm"


# --------------------------------------------------------------------------- script
def test_script_runs_baselines_and_writes_results(tmp_path):
    cache = make_cache(tmp_path / "cache")
    pilot_yaml, protocol_yaml = tmp_path / "pilot.yaml", tmp_path / "protocol.yaml"
    pilot_yaml.write_text(yaml.safe_dump(pilot_cfg()))
    protocol_yaml.write_text(yaml.safe_dump(protocol_cfg()))
    res = run_script("04_pilot.py", {"CARE_CACHE_ROOT": cache, "CARE_RESULTS_ROOT": tmp_path / "results",
                                     "CARE_PILOT_YAML": pilot_yaml, "CARE_PROTOCOL_YAML": protocol_yaml},
                     args=["--no-chronos", "--histories", "0D", "2D", "--limit", "2"])
    assert "RAPOR A3-PİLOT" in res.stdout
    out = tmp_path / "results" / "04_pilot"
    for name in ("summary.csv", "events.csv", "checks.csv", "selection.csv", "report_pilot.md"):
        assert (out / name).exists()
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["method"]) == {"gbm", "iforest"}
    assert "datasets: ['0', '1']" in res.stdout

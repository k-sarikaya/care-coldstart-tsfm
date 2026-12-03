"""Majority sensor version of a turbine's dataset files. All data here is SYNTHETIC."""
import pandas as pd

from care_coldstart.config import load_dataset_cfg
from care_coldstart.protocol import build_protocol
from care_coldstart.versions import excluded_datasets, file_roles
from test_a2_protocol import _pcfg, _row, _toy


def _pairs(rows):
    return pd.DataFrame(rows, columns=["farm", "asset", "dataset_a", "dataset_b", "n_shared_timestamps",
                                       "n_rows_sensor_differ"])


def _roles(pairs):
    out = file_roles(_pairs(pairs))
    return {r.dataset: r.role for r in out.itertuples()}


def test_one_odd_file_is_minority():
    roles = _roles([
        ("F", "T1", "1", "2", 50, 0),
        ("F", "T1", "1", "3", 50, 0),
        ("F", "T1", "2", "3", 50, 0),
        ("F", "T1", "1", "9", 50, 40),
        ("F", "T1", "2", "9", 50, 40),
        ("F", "T1", "3", "9", 50, 40),
    ])
    assert roles == {"1": "majority", "2": "majority", "3": "majority", "9": "minority"}


def test_tie_trusts_neither_file():
    roles = _roles([("F", "T1", "1", "2", 50, 40)])
    assert roles == {"1": "tied", "2": "tied"}


def test_agreeing_files_are_all_majority_and_unjudged_files_are_absent():
    roles = _roles([
        ("F", "T1", "1", "2", 50, 0),
        ("F", "T1", "1", "7", 0, 0),      # no shared timestamps: file 7 cannot be judged
    ])
    assert roles == {"1": "majority", "2": "majority"}


def test_farms_and_assets_are_judged_separately():
    roles = file_roles(_pairs([
        ("A", "T1", "1", "2", 10, 40),
        ("B", "T1", "1", "2", 10, 0),
    ]))
    assert set(roles.loc[roles["farm"].eq("A"), "role"]) == {"tied"}
    assert set(roles.loc[roles["farm"].eq("B"), "role"]) == {"majority"}


def test_excluded_datasets_lists_minority_and_tied_only():
    roles = file_roles(_pairs([
        ("F", "T1", "1", "2", 50, 0), ("F", "T1", "1", "9", 50, 40), ("F", "T1", "2", "9", 50, 40),
        ("F", "T2", "4", "5", 50, 40),
    ]))
    assert excluded_datasets(roles) == {("F", "9"), ("F", "4"), ("F", "5")}


def test_excluded_file_leaves_the_source_pool_but_is_still_a_target():
    cfg = load_dataset_cfg()
    meta, events = _toy()
    base = build_protocol(meta, events, cfg, _pcfg())
    out = build_protocol(meta, events, cfg, _pcfg(), excluded={("F", "2")})
    # target d3 (T2): the T1 source rows came from d1 and d2. Without d2 only d1's 5 rows remain,
    # of which 3 lie in the event window.
    split = _row(out["splits"], "3", "full")
    assert split["n_source_rows"] < _row(base["splits"], "3", "full")["n_source_rows"]
    assert out["pool_stats"].iloc[0]["n_pool_datasets_excluded_version"] == 1
    # d2 is still evaluated as a target with all checks passing
    assert len(_row(out["splits"], "2", "full")) > 0
    assert out["leakage_checks"]["all_pass"].all()
    assert out["leakage_checks"]["source_majority_version_only"].all()

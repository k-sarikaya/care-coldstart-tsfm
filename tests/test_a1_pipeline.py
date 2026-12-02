import pandas as pd

from conftest import run_script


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

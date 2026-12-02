import numpy as np
import pandas as pd
import pytest

from care_coldstart.scoring import CAREScore, normal_index_from_status


def _event(predictions, label):
    index = pd.date_range("2020-01-01", periods=len(predictions), freq="10min")
    series = pd.Series(predictions, index=index)
    return CAREScore().evaluate_event(
        event_start=index[0],
        event_end=index[-1],
        event_label=label,
        predicted_anomalies=series,
        normal_index=pd.Series(True, index=index),
        event_id=label,
    )


def test_all_normal_predictions_score_zero():
    scorer = CAREScore()
    index = pd.date_range("2020-01-01", periods=10, freq="10min")
    normal = pd.Series(False, index=index)
    anomaly = pd.Series(False, index=index)
    scorer.evaluate_event(index[0], index[-1], "anomaly", anomaly, normal, event_id="a")
    scorer.evaluate_event(index[0], index[-1], "normal", normal, normal, event_id="n")
    assert scorer.get_final_score() == 0.0


def test_all_anomaly_predictions_make_normal_accuracy_zero():
    scorer = CAREScore()
    index = pd.date_range("2020-01-01", periods=10, freq="10min")
    anomaly = pd.Series(True, index=index)
    normal = pd.Series(True, index=index)
    scorer.evaluate_event(index[0], index[-1], "anomaly", anomaly, normal, event_id="a")
    scorer.evaluate_event(index[0], index[-1], "normal", anomaly, normal, event_id="n")
    assert scorer.calculate_avg_accuracy() == 0.0
    assert scorer.get_final_score() == 0.0


def test_criticality_threshold_is_inclusive_at_72():
    index = pd.date_range("2020-01-01", periods=72, freq="10min")
    scorer = CAREScore()
    scorer.evaluate_event(
        index[0],
        index[-1],
        "anomaly",
        pd.Series(True, index=index),
        pd.Series(True, index=index),
        event_id="boundary",
    )
    assert scorer.evaluated_events.iloc[0]["max_criticality"] == 72
    assert bool(scorer.evaluated_events.iloc[0]["anomaly_detected"]) is True


def test_normal_index_accepts_string_status_values():
    frame = pd.DataFrame({"status_type_id": ["0", "2", "4"]})
    assert normal_index_from_status(frame, "status_type_id", [0, 2]).tolist() == [
        True,
        True,
        False,
    ]


def test_normal_index_rejects_non_numeric_status_values():
    frame = pd.DataFrame({"status_type_id": ["0", "unknown"]})
    with pytest.raises(ValueError, match="non-numeric"):
        normal_index_from_status(frame, "status_type_id", [0, 2])

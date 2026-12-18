"""Focused checks for the strict provisional ML feature allowlist."""
import pandas as pd
from features import (
    feature_columns,
    load_policy,
    select_features,
    validate_feature_allowlist,
)


def test_strict_feature_allowlist():
    expected = [
        "train_no",
        "train_type_normalized",
        "current_station_code",
        "destination_station_code",
        "current_delay_min",
        "scheduled_segment_duration_min",
        "current_zone",
        "destination_zone",
    ]
    assert feature_columns == expected

    policy = load_policy()
    assert validate_feature_allowlist(feature_columns, policy=policy) == expected

    # Select features from a DataFrame containing identifiers, targets, and audit/prohibited columns
    df = pd.DataFrame(
        {
            "sample_id": [1],
            "journey_id": ["12004|2025-12-01"],
            "trigger_id": ["t1"],
            "destination_event_id": ["d1"],
            "train_no": ["12004"],
            "train_type": ["SHT"],
            "train_type_normalized": ["SHT"],
            "current_station_code": ["GZB"],
            "destination_station_code": ["CNB"],
            "current_delay_min": [5.0],
            "scheduled_segment_duration_min": [280.0],
            "current_zone": ["NR"],
            "destination_zone": ["NCR"],
            "target_arrival_delay_min": [12.0],
            "act_departure_ist": ["2025-12-01 06:45:00+05:30"],
            "split": ["train"],
        }
    )
    X = select_features(df)
    assert list(X.columns) == expected
    assert X.shape == (1, 8)
    assert "sample_id" not in X.columns
    assert "target_arrival_delay_min" not in X.columns
    assert "train_type" not in X.columns
    assert "split" not in X.columns

    # Reject any non-allowlisted / identifier / target / prohibited column
    for bad_col in ["sample_id", "target_arrival_delay_min", "act_departure", "unknown_col"]:
        bad_policy = load_policy()
        bad_policy["ml_feature_allowlist"]["columns"] = expected + [bad_col]
        try:
            validate_feature_allowlist(expected + [bad_col], policy=bad_policy)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for disallowed column: {bad_col}")

    # Reject missing required allowlisted column
    try:
        select_features(df.drop(columns=["train_type_normalized"]))
    except KeyError:
        pass
    else:
        raise AssertionError("Expected KeyError when required allowlisted column is missing")


if __name__ == "__main__":
    test_strict_feature_allowlist()
    print("ML feature allowlist checks passed")

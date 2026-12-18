"""Focused tests for integer identifier bounds and collision prevention."""
import numpy as np
import pandas as pd

import build


def _frame(train_nos, dates, seqs):
    return pd.DataFrame(
        {
            "train_no": train_nos,
            "date": dates,
            "journey_id": [f"{t}|{d}" for t, d in zip(train_nos, dates)],
            "reconstructed_seq": pd.Series(seqs, dtype="float64"),
        }
    )


def test_valid_boundary_offsets_and_sequences():
    # day_offset=0 (2025-12-01), day_offset=99 (2026-03-10), seq in [0, 999] plus NaN
    df = _frame(
        ["12004", "12004", "12004", "12005"],
        ["2025-12-01", "2025-12-01", "2026-03-10", "2026-03-10"],
        [0, 999, np.nan, 1],
    )
    out = build.assign_identifiers(df)
    assert out["journey_key"].tolist() == [1200400, 1200400, 1200499, 1200599]
    assert out["event_key"].iloc[0] == 1200400000
    assert out["event_key"].iloc[1] == 1200400999
    assert pd.isna(out["event_key"].iloc[2])
    assert out["event_key"].iloc[3] == 1200599001


def test_rejects_day_offset_above_99():
    # 2026-03-11 is day_offset=100 relative to 2025-12-01 and would collide with train_no+1
    df = _frame(["12004", "12005"], ["2026-03-11", "2025-12-01"], [1, 1])
    try:
        build.assign_identifiers(df)
    except AssertionError:
        return
    raise AssertionError("Expected day_offset > 99 to fail assertion")


def test_rejects_negative_day_offset():
    df = _frame(["12004"], ["2025-11-30"], [1])
    try:
        build.assign_identifiers(df)
    except AssertionError:
        return
    raise AssertionError("Expected day_offset < 0 to fail assertion")


def test_rejects_reconstructed_seq_out_of_range():
    for bad_seq in [-1, 1000]:
        df = _frame(["12004"], ["2025-12-01"], [bad_seq])
        try:
            build.assign_identifiers(df)
        except AssertionError:
            continue
        raise AssertionError(f"Expected reconstructed_seq={bad_seq} to fail assertion")


def test_rejects_duplicate_event_key():
    df = _frame(["12004", "12004"], ["2025-12-01", "2025-12-01"], [5, 5])
    try:
        build.assign_identifiers(df)
    except AssertionError:
        return
    raise AssertionError("Expected duplicate event_key to fail assertion")


if __name__ == "__main__":
    test_valid_boundary_offsets_and_sequences()
    test_rejects_day_offset_above_99()
    test_rejects_negative_day_offset()
    test_rejects_reconstructed_seq_out_of_range()
    test_rejects_duplicate_event_key()
    print("5 identifier checks passed")

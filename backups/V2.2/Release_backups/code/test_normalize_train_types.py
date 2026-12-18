"""Focused checks for train_type_mapping and normalize_train_type."""
import pandas as pd
from lookup import normalize_train_type, train_type_mapping


def test_mapping_and_edge_cases():
    df = pd.DataFrame(
        {
            "train_type": [
                "MAIL/EXPRESS",
                " mail/express ",
                "SUPERFAST",
                " superfast",
                "EMU - DELHI",
                "emu - delhi ",
                "MEX",
                "SUF",
                "EMU",
                "PAS",
                " raj ",
            ]
        }
    )
    out = normalize_train_type(df.copy())
    assert list(out["train_type"]) == list(df["train_type"]), "Raw train_type must remain untouched"
    assert list(out["train_type_normalized"]) == [
        "MEX",
        "MEX",
        "SUF",
        "SUF",
        "EMU",
        "EMU",
        "MEX",
        "SUF",
        "EMU",
        "PAS",
        "RAJ",
    ]
    assert train_type_mapping == {
        "MAIL/EXPRESS": "MEX",
        "SUPERFAST": "SUF",
        "EMU - DELHI": "EMU",
    }
    assert set(out["train_type_normalized"]).isdisjoint(train_type_mapping.keys())


if __name__ == "__main__":
    test_mapping_and_edge_cases()
    print("train_type normalization checks passed")

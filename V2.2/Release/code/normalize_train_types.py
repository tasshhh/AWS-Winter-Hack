"""Normalize train_type categories into train_type_normalized and verify counts before and after."""
from lookup import *


def apply_normalization():
    # 1. Normalize V2.2/Release/review/train_types.csv
    tt_path = audit / "train_types.csv"
    tt_df = pd.read_csv(tt_path, dtype=str, keep_default_na=False)
    tt_before = tt_df["train_type"].value_counts(dropna=False)
    normalize_train_type(tt_df)
    tt_after = tt_df["train_type_normalized"].value_counts(dropna=False)
    tt_df = tt_df[["train_no", "date", "train_type", "train_type_normalized"]]
    tt_df.to_csv(tt_path, index=False)

    # 2. Normalize all V2.2/Release/stage2a/*.parquet files
    before_chunks = []
    after_chunks = []
    for path in sorted((root / "stage2a").glob("*.parquet")):
        df = pd.read_parquet(path)
        before_chunks.append(df["train_type"])
        normalize_train_type(df)
        after_chunks.append(df["train_type_normalized"])
        # Place train_type_normalized right after train_type to match build.py column order
        cols = [c for c in df.columns if c != "train_type_normalized"]
        idx = cols.index("train_type") + 1
        cols.insert(idx, "train_type_normalized")
        save(df[cols], path)

    s2a_before = pd.concat(before_chunks, ignore_index=True).value_counts(dropna=False)
    s2a_after = pd.concat(after_chunks, ignore_index=True).value_counts(dropna=False)

    print("=== review/train_types.csv (runs) ===")
    print(f"Total rows: {int(tt_before.sum())} -> {int(tt_after.sum())}")
    print(f"Distinct categories: {len(tt_before)} -> {len(tt_after)}")
    print("\nBefore:")
    print(tt_before.to_string())
    print("\nAfter:")
    print(tt_after.to_string())

    print("\n=== stage2a/*.parquet (observations) ===")
    print(f"Total rows: {int(s2a_before.sum())} -> {int(s2a_after.sum())}")
    print(f"Distinct categories: {len(s2a_before)} -> {len(s2a_after)}")
    print("\nBefore:")
    print(s2a_before.to_string())
    print("\nAfter:")
    print(s2a_after.to_string())


if __name__ == "__main__":
    apply_normalization()

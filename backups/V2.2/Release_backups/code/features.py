"""Strict provisional ML feature allowlist, subject to live input availability."""
import json
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1] / "column_policy.json"

# Provisional starting list, subject to live input availability.
feature_columns = [
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "current_zone",
    "destination_zone",
]

ELIGIBLE_FEATURE_ROLES = frozenset(
    {
        "prediction_time_available",
        "schedule_assumption_required",
    }
)


def load_policy(policy_path=POLICY_PATH):
    return json.loads(Path(policy_path).read_text(encoding="utf-8"))


def validate_feature_allowlist(columns=feature_columns, policy=None):
    """Validate that feature_columns strictly match column_policy.json and exclude denied/non-feature roles."""
    if policy is None:
        policy = load_policy()
    policy_allowlist = policy["ml_feature_allowlist"]["columns"]
    if list(columns) != list(policy_allowlist):
        raise ValueError(
            f"Feature allowlist mismatch with column_policy.json: {list(columns)} != {list(policy_allowlist)}"
        )
    if len(set(columns)) != len(columns):
        raise ValueError("Feature allowlist contains duplicate columns")

    context_roles = policy["tables"]["prediction_context.parquet"]
    denied = {
        col
        for group in policy.get("denylist_prohibited_categories", {}).values()
        for col in group
    }
    target_cols = set(policy["tables"]["prediction_targets.parquet"].keys())

    for col in columns:
        if col in denied:
            raise ValueError(f"Prohibited denylist column in feature allowlist: {col}")
        if col in target_cols:
            raise ValueError(f"Target/identifier column from prediction_targets in feature allowlist: {col}")
        if col not in context_roles:
            raise ValueError(f"Unclassified column denied by default policy: {col}")
        role = context_roles[col]
        if role not in ELIGIBLE_FEATURE_ROLES:
            raise ValueError(f"Disallowed role '{role}' for ML feature column: {col}")
    return list(columns)


def select_features(df, columns=None, policy=None):
    """Return X = df[feature_columns] after enforcing the strict ML feature allowlist."""
    allowed = validate_feature_allowlist(
        feature_columns if columns is None else columns,
        policy=policy,
    )
    missing = [col for col in allowed if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required allowlisted feature columns: {missing}")
    return df[allowed].copy()

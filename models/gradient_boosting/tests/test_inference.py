"""Unit and integration tests for Fog Mode Stage 3C inference & ETA.

Run from repository root:
    py -m unittest discover -s models/gradient_boosting/tests -p test_inference.py -v
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.gradient_boosting.inference.predict_validation import (
    run_validation_inference,
)
from models.gradient_boosting.inference.predictor import (
    CAT_FEATURES,
    CAT_FEATURE_INDICES,
    CONTRACT_VERSION,
    EXPERIMENTS,
    FEATURES,
    IDS,
    PRED_COLUMNS,
    RELEASE_NAME,
    DelayPredictor,
    PredictionArtifactError,
    PredictionInputError,
    compute_eta_ist,
    sha256_file,
)
from models.gradient_boosting.inputs.pipeline import (
    iter_batches as agent1_iter_batches,
    prepare_features as agent1_prepare_features,
)

HAS_CATBOOST = importlib.util.find_spec("catboost") is not None


class _StubCatBoostModel:
    """Deterministic CatBoostRegressor test double exposing CatBoost metadata."""

    def __init__(
        self,
        *,
        constant_output: float | None = None,
        per_row_fn=None,
        feature_names: list[str] | None = None,
        cat_indices: list[int] | None = None,
        tree_count: int = 10,
    ) -> None:
        self._constant_output = constant_output
        self._per_row_fn = per_row_fn
        self.feature_names_ = list(FEATURES) if feature_names is None else feature_names
        self._cat_indices = list(CAT_FEATURE_INDICES) if cat_indices is None else cat_indices
        self.tree_count_ = tree_count
        self.predict_calls = 0

    def get_cat_feature_indices(self) -> list[int]:
        return list(self._cat_indices)

    def predict(self, frame: pd.DataFrame, *, prediction_type: str = "RawFormulaVal") -> np.ndarray:
        assert prediction_type == "RawFormulaVal"
        self.predict_calls += 1
        if self._per_row_fn is not None:
            return np.asarray(self._per_row_fn(frame), dtype=np.float64)
        assert self._constant_output is not None
        return np.full(len(frame), float(self._constant_output), dtype=np.float64)


def _canonical_sha256(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _make_sample_record(
    *,
    train_no: str = "01204",
    train_type_normalized: str = "SUF",
    current_station_code: str = "GZB",
    destination_station_code: str = "CNB",
    current_zone: str = "NR",
    destination_zone: str = "NCR",
    current_delay_min: float = 60.0,
    scheduled_segment_duration_min: float = 240.0,
) -> dict[str, object]:
    return {
        "train_no": train_no,
        "train_type_normalized": train_type_normalized,
        "current_station_code": current_station_code,
        "destination_station_code": destination_station_code,
        "current_zone": current_zone,
        "destination_zone": destination_zone,
        "current_delay_min": current_delay_min,
        "scheduled_segment_duration_min": scheduled_segment_duration_min,
    }


def _make_ids_frame(sample_ids: list[int]) -> pd.DataFrame:
    arr = np.asarray(sample_ids, dtype=np.int64)
    journey = arr // 1_000_000
    trigger = arr // 1_000
    dest = journey * 1_000 + (arr % 1_000)
    return pd.DataFrame(
        {
            "sample_id": pd.Series(arr, dtype="int64"),
            "journey_id": pd.Series(journey, dtype="int64"),
            "trigger_id": pd.Series(trigger, dtype="int64"),
            "destination_event_id": pd.Series(dest, dtype="int64"),
        },
        index=pd.RangeIndex(len(sample_ids)),
    )


def _make_feature_frame(records: list[dict[str, object]], columns: list[str] | None = None) -> pd.DataFrame:
    cols = list(FEATURES) if columns is None else list(columns)
    if not records:
        data = {
            c: pd.Series([], dtype="object" if c in CAT_FEATURES else "float64")
            for c in cols
        }
        return pd.DataFrame(data, index=pd.RangeIndex(0))
    df = pd.DataFrame(records, index=pd.RangeIndex(len(records)))
    return df[cols]


def _write_model_artifact(
    model_dir: Path,
    *,
    experiment: str = "G1",
    run_id: str = "g1_v1",
    data_id: str | None = None,
    tree_count: int = 10,
    best_iteration: int = 9,
    model_bytes: bytes = b"stub-cbm-payload-v1",
    manifest_overrides: dict[str, object] | None = None,
) -> tuple[Path, dict[str, object]]:
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.cbm"
    model_path.write_bytes(model_bytes)
    model_sha = sha256_file(model_path)

    target_mode, loss_function, weight_mode = EXPERIMENTS[experiment]
    if data_id is None:
        data_id = _canonical_sha256({"fixture": "v2.2-test", "experiment": experiment})

    manifest: dict[str, object] = {
        "contract_version": CONTRACT_VERSION,
        "status": "complete",
        "release": RELEASE_NAME,
        "experiment": experiment,
        "run_id": run_id,
        "data_id": data_id,
        "target_mode": target_mode,
        "weight_mode": weight_mode,
        "loss_function": loss_function,
        "features": list(FEATURES),
        "cat_features": list(CAT_FEATURES),
        "model_sha256": model_sha,
        "model_file": "model.cbm",
        "best_iteration": best_iteration,
        "tree_count": tree_count,
        "params": {
            "iterations": 100,
            "depth": 6,
            "learning_rate": 0.05,
            "loss_function": loss_function,
            "eval_metric": "MAE",
            "task_type": "CPU",
            "thread_count": 4,
            "allow_writing_files": False,
        },
        "seed": 42,
        "versions": {"python": "3.14", "catboost": "stub"},
        "validation_mae": 7.5,
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)

    (model_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return model_path, manifest


def _write_audit_file(
    audit_path: Path,
    *,
    inventory: dict[str, object] | None = None,
    validation_rows: int = 12,
    status: str = "complete",
) -> str:
    inv = inventory or {"policy": "abc", "partitions": ["part_000.parquet"]}
    data_id = _canonical_sha256(inv)
    audit = {
        "contract_version": CONTRACT_VERSION,
        "status": status,
        "release": RELEASE_NAME,
        "data_id": data_id,
        "features": list(FEATURES),
        "cat_features": list(CAT_FEATURES),
        "splits": {
            "train": {"pairs": 20, "journeys": 5, "partitions": 1},
            "validation": {"pairs": validation_rows, "journeys": 3, "partitions": 1},
        },
        "inventory": inv,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    return data_id


class TestDelayPredictorContractAndMath(unittest.TestCase):
    """Covers G1-G5 registry, worked 60/45/48 example, midnight rollover, negatives, parity."""

    def test_all_five_experiments_and_worked_60_45_48_example(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = _make_sample_record(current_delay_min=60.0)
            y_actual = 45.0

            for exp, (expected_mode, _, _) in EXPERIMENTS.items():
                run_id = f"{exp.lower()}_v1"
                model_dir = root / run_id
                _write_model_artifact(model_dir, experiment=exp, run_id=run_id)

                raw_value = -12.0 if expected_mode == "change" else 48.0
                stub = _StubCatBoostModel(constant_output=raw_value)
                predictor = DelayPredictor(model_dir, model_loader=lambda _p, s=stub: s)

                # Read-only metadata check
                self.assertEqual(predictor.experiment, exp)
                self.assertEqual(predictor.run_id, run_id)
                self.assertEqual(predictor.target_mode, expected_mode)
                self.assertEqual(len(predictor.model_sha256), 64)
                with self.assertRaises(AttributeError):
                    predictor.target_mode = "direct"  # type: ignore[misc]
                with self.assertRaises(AttributeError):
                    predictor.model_sha256 = "0" * 64  # type: ignore[misc]

                # Worked example: scheduled 12:00 IST -> ETA 12:48 IST
                res = predictor.predict_one(
                    record,
                    scheduled_arrival_ist="2026-01-08T12:00:00+05:30",
                )
                self.assertEqual(
                    set(res.keys()),
                    {"experiment", "run_id", "predicted_change_min", "predicted_delay_min", "eta_ist"},
                )
                self.assertEqual(res["experiment"], exp)
                self.assertEqual(res["run_id"], run_id)
                self.assertAlmostEqual(res["predicted_change_min"], -12.0, places=9)
                self.assertAlmostEqual(res["predicted_delay_min"], 48.0, places=9)
                self.assertEqual(res["eta_ist"], "2026-01-08T12:48:00+05:30")

                # Signed error e = y - y_hat = 45 - 48 = -3, abs error = 3
                signed_error = y_actual - res["predicted_delay_min"]
                self.assertAlmostEqual(signed_error, -3.0, places=9)
                self.assertAlmostEqual(abs(signed_error), 3.0, places=9)

                # Midnight rollover example from brief: 2026-01-08T23:40:00+05:30 -> 2026-01-09T00:28:00+05:30
                midnight_res = predictor.predict_one(
                    record,
                    scheduled_arrival_ist="2026-01-08T23:40:00+05:30",
                )
                self.assertEqual(midnight_res["eta_ist"], "2026-01-09T00:28:00+05:30")

                # Omitted schedule -> eta_ist is None
                no_sched = predictor.predict_one(record)
                self.assertIsNone(no_sched["eta_ist"])

                # Cached model reused across repeated calls without reloading
                self.assertEqual(stub.predict_calls, 3)

    def test_utc_and_non_ist_timezone_conversion_and_negative_delays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "g1_neg"
            _write_model_artifact(model_dir, experiment="G1", run_id="g1_neg")
            # Negative d=-15.5, negative predicted change=-7.25 -> arrival=-22.75 (never clipped/rounded)
            stub = _StubCatBoostModel(constant_output=-7.25)
            predictor = DelayPredictor(model_dir, model_loader=lambda _p: stub)

            record = _make_sample_record(current_delay_min=-15.5)
            # 2026-01-08T18:30:00+00:00 == 2026-01-09T00:00:00+05:30; minus 22.75 min == 2026-01-08T23:37:15+05:30
            res = predictor.predict_one(
                record,
                scheduled_arrival_ist=datetime(2026, 1, 8, 18, 30, 0, tzinfo=timezone.utc),
            )
            self.assertAlmostEqual(res["predicted_change_min"], -7.25, places=9)
            self.assertAlmostEqual(res["predicted_delay_min"], -22.75, places=9)
            self.assertEqual(res["eta_ist"], "2026-01-08T23:37:15+05:30")

    def test_naive_and_malformed_datetimes_rejected(self) -> None:
        for bad_dt in [
            "2026-01-08T23:40:00",
            "2026-01-08 23:40:00",
            "2026-01-08",
            "",
            "not-a-date",
            datetime(2026, 1, 8, 23, 40, 0),
            pd.NaT,
            1234567890,
        ]:
            with self.assertRaises(PredictionInputError, msg=f"Should reject {bad_dt!r}"):
                compute_eta_ist(bad_dt, 10.0)  # type: ignore[arg-type]

    def test_single_vs_batch_parity_unseen_categories_shuffled_cols_and_large_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [
                _make_sample_record(
                    train_no="00421",  # leading zeros preserved
                    current_station_code="NEWSTN1",  # unseen category
                    destination_station_code="NEWSTN2",
                    current_delay_min=60.0,
                    scheduled_segment_duration_min=180.0,
                ),
                _make_sample_record(
                    train_no="12004",
                    current_station_code="GZB",
                    destination_station_code="CNB",
                    current_delay_min=-18.5,
                    scheduled_segment_duration_min=95.5,
                ),
                _make_sample_record(
                    train_no="04099",
                    current_station_code="NDLS",
                    destination_station_code="ALD",
                    current_delay_min=0.0,
                    scheduled_segment_duration_min=0.0,
                ),
            ]
            # Large int64 IDs exceeding 2^53 (float64 loses precision here!)
            large_ids = [
                9_007_199_254_740_993,
                9_007_199_254_740_995,
                8_999_999_999_999_999_999,
            ]
            ids_df = _make_ids_frame(large_ids)

            def _deterministic_model_fn(frame: pd.DataFrame) -> np.ndarray:
                # Depends on exact categorical string (including leading zeros) + numeric values
                out = []
                for idx in range(len(frame)):
                    tno = frame["train_no"].iloc[idx]
                    stn = frame["current_station_code"].iloc[idx]
                    d = float(frame["current_delay_min"].iloc[idx])
                    seg = float(frame["scheduled_segment_duration_min"].iloc[idx])
                    out.append(-0.1 * d + 0.02 * seg + (1.5 if tno.startswith("0") else -0.5) + (0.25 if stn == "NEWSTN1" else 0.0))
                return np.asarray(out, dtype=np.float64)

            for exp in ("G1", "G2"):
                model_dir = root / f"{exp}_parity"
                _write_model_artifact(model_dir, experiment=exp, run_id=f"{exp.lower()}_parity")
                stub = _StubCatBoostModel(per_row_fn=_deterministic_model_fn)
                predictor = DelayPredictor(model_dir, model_loader=lambda _p, s=stub: s)

                # Canonical order
                X_canon = _make_feature_frame(records)
                pred_canon = predictor.predict_batch(X_canon, ids_df)

                # Shuffled column order -> exact same output
                shuffled_cols = list(reversed(FEATURES))
                X_shuf = _make_feature_frame(records, columns=shuffled_cols)
                pred_shuf = predictor.predict_batch(X_shuf, ids_df)

                self.assertEqual(list(pred_canon.columns), list(PRED_COLUMNS))
                self.assertEqual(pred_canon["sample_id"].dtype, np.dtype("int64"))
                self.assertEqual(pred_canon["predicted_change_min"].dtype, np.dtype("float64"))
                self.assertEqual(pred_canon["predicted_delay_min"].dtype, np.dtype("float64"))
                self.assertEqual(pred_canon["sample_id"].tolist(), large_ids)
                pd.testing.assert_frame_equal(pred_canon, pred_shuf)

                # Single-vs-batch exact parity
                for row_idx, rec in enumerate(records):
                    single = predictor.predict_one(rec)
                    self.assertEqual(
                        single["predicted_change_min"],
                        float(pred_canon["predicted_change_min"].iloc[row_idx]),
                    )
                    self.assertEqual(
                        single["predicted_delay_min"],
                        float(pred_canon["predicted_delay_min"].iloc[row_idx]),
                    )

    def test_zero_row_typed_empty_batch_succeeds_for_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "g1_empty"
            _write_model_artifact(model_dir, experiment="G1", run_id="g1_empty")
            stub = _StubCatBoostModel(constant_output=-5.0)
            predictor = DelayPredictor(model_dir, model_loader=lambda _p: stub)

            X_empty = _make_feature_frame([])
            ids_empty = _make_ids_frame([])
            pred = predictor.predict_batch(X_empty, ids_empty)

            self.assertEqual(len(pred), 0)
            self.assertEqual(list(pred.columns), list(PRED_COLUMNS))
            self.assertEqual(pred["sample_id"].dtype, np.dtype("int64"))
            self.assertEqual(pred["predicted_change_min"].dtype, np.dtype("float64"))
            self.assertEqual(pred["predicted_delay_min"].dtype, np.dtype("float64"))
            self.assertEqual(stub.predict_calls, 0)


class TestValidationAndErrorRejection(unittest.TestCase):
    """Covers corrupt digests, bad schemas, malformed inputs, extra columns, ordering."""

    def test_artifact_and_manifest_corruption_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Corrupted model.cbm digest (loader must never even be called)
            d1 = root / "corrupt_digest"
            model_path, _ = _write_model_artifact(d1, experiment="G1", run_id="g1_v1")
            model_path.write_bytes(b"tampered-bytes")
            loader_called = False

            def _should_not_run(_p: Path):
                nonlocal loader_called
                loader_called = True
                return _StubCatBoostModel(constant_output=0.0)

            with self.assertRaises(PredictionArtifactError):
                DelayPredictor(d1, model_loader=_should_not_run)
            self.assertFalse(loader_called)

            # 2. Incomplete status
            d2 = root / "incomplete_status"
            _write_model_artifact(d2, manifest_overrides={"status": "in_progress"})
            with self.assertRaises(PredictionArtifactError):
                DelayPredictor(d2, model_loader=lambda _p: _StubCatBoostModel(constant_output=0.0))

            # 3. Wrong contract version
            d3 = root / "bad_contract"
            _write_model_artifact(d3, manifest_overrides={"contract_version": "3C-v0"})
            with self.assertRaises(PredictionArtifactError):
                DelayPredictor(d3, model_loader=lambda _p: _StubCatBoostModel(constant_output=0.0))

            # 4. Mismatched experiment vs target_mode/loss/weight
            d4 = root / "mismatched_exp"
            _write_model_artifact(d4, experiment="G2", manifest_overrides={"target_mode": "change"})
            with self.assertRaises(PredictionArtifactError):
                DelayPredictor(d4, model_loader=lambda _p: _StubCatBoostModel(constant_output=0.0))

            # 5. Path traversal in model_file
            d5 = root / "path_traversal"
            _write_model_artifact(d5, manifest_overrides={"model_file": "../model.cbm"})
            with self.assertRaises(PredictionArtifactError):
                DelayPredictor(d5, model_loader=lambda _p: _StubCatBoostModel(constant_output=0.0))

            # 6. Wrong model feature_names_
            d6 = root / "wrong_model_features"
            _write_model_artifact(d6)
            bad_names = list(reversed(FEATURES))
            with self.assertRaises(PredictionArtifactError):
                DelayPredictor(
                    d6,
                    model_loader=lambda _p: _StubCatBoostModel(
                        constant_output=0.0, feature_names=bad_names
                    ),
                )

            # 7. Wrong model categorical indices
            d7 = root / "wrong_cat_indices"
            _write_model_artifact(d7)
            with self.assertRaises(PredictionArtifactError):
                DelayPredictor(
                    d7,
                    model_loader=lambda _p: _StubCatBoostModel(
                        constant_output=0.0, cat_indices=[0, 1, 2, 3, 4]
                    ),
                )

            # 8. Mismatched tree_count_
            d8 = root / "wrong_tree_count"
            _write_model_artifact(d8, tree_count=10, best_iteration=9)
            with self.assertRaises(PredictionArtifactError):
                DelayPredictor(
                    d8,
                    model_loader=lambda _p: _StubCatBoostModel(
                        constant_output=0.0, tree_count=11
                    ),
                )

            # 9. Missing catboost package yields actionable RuntimeError when no loader injected
            if not HAS_CATBOOST:
                d9 = root / "missing_catboost"
                _write_model_artifact(d9)
                with self.assertRaises(RuntimeError) as ctx:
                    DelayPredictor(d9)
                self.assertIn("catboost", str(ctx.exception).lower())

    def test_input_schema_malformed_and_alignment_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "g1_checks"
            _write_model_artifact(model_dir, experiment="G1", run_id="g1_checks")
            predictor = DelayPredictor(
                model_dir,
                model_loader=lambda _p: _StubCatBoostModel(constant_output=-2.0),
            )

            base_X = _make_feature_frame([_make_sample_record(), _make_sample_record(train_no="12005")])
            base_ids = _make_ids_frame([10_000_001, 10_000_002])

            # Extra target column in X
            X_with_target = base_X.copy()
            X_with_target["target_arrival_delay_min"] = [50.0, 55.0]
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(X_with_target, base_ids)

            # Extra ID column in X
            X_with_id = base_X.copy()
            X_with_id["sample_id"] = [10_000_001, 10_000_002]
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(X_with_id, base_ids)

            # Duplicate columns in X
            X_dup = pd.concat([base_X, base_X[["train_no"]]], axis=1)
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(X_dup, base_ids)

            # Non-RangeIndex on X or ids
            X_bad_idx = base_X.copy()
            X_bad_idx.index = pd.Index([10, 20])
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(X_bad_idx, base_ids)

            # Mismatched lengths
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(base_X, _make_ids_frame([10_000_001]))

            # Duplicate sample_id
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(base_X, _make_ids_frame([10_000_001, 10_000_001]))

            # Non-int64 sample_id (float64)
            bad_ids = base_ids.copy()
            bad_ids["sample_id"] = bad_ids["sample_id"].astype("float64")
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(base_X, bad_ids)

            # NaN numeric
            X_nan = base_X.copy()
            X_nan.loc[0, "current_delay_min"] = np.nan
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(X_nan, base_ids)

            # Infinite numeric
            X_inf = base_X.copy()
            X_inf.loc[0, "scheduled_segment_duration_min"] = np.inf
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(X_inf, base_ids)

            # Empty categorical string
            X_empty_cat = base_X.copy()
            X_empty_cat.loc[0, "current_station_code"] = ""
            with self.assertRaises(PredictionInputError):
                predictor.predict_batch(X_empty_cat, base_ids)

            # Malformed predict_one: extra target key, int train_no, NaN delay, missing key
            bad_rec_extra = _make_sample_record()
            bad_rec_extra["target_delay_change_min"] = -5.0
            with self.assertRaises(PredictionInputError):
                predictor.predict_one(bad_rec_extra)

            bad_rec_int_cat = _make_sample_record()
            bad_rec_int_cat["train_no"] = 1204  # int loses leading zero
            with self.assertRaises(PredictionInputError):
                predictor.predict_one(bad_rec_int_cat)

            bad_rec_nan = _make_sample_record(current_delay_min=float("nan"))
            with self.assertRaises(PredictionInputError):
                predictor.predict_one(bad_rec_nan)

            bad_rec_missing = _make_sample_record()
            bad_rec_missing.pop("destination_zone")
            with self.assertRaises(PredictionInputError):
                predictor.predict_one(bad_rec_missing)


class TestValidationInferencePipeline(unittest.TestCase):
    """Tests label-free validation streaming, target-absence proof, atomic publish & failure cleanup."""

    def _build_synthetic_context_only_v22(self, source_root: Path, rows: int = 12) -> tuple[list[int], dict[str, object]]:
        """Create a V2.2 24-field context-only validation partition with NO targets directory."""
        import shutil

        repo_v22 = Path(__file__).resolve().parents[3] / "V2.2" / "Release"
        ctx_dir = source_root / "context" / "validation"
        ctx_dir.mkdir(parents=True, exist_ok=True)
        code_dir = source_root / "code"
        code_dir.mkdir(parents=True, exist_ok=True)
        # Deliberately ensure targets/validation does NOT exist!
        assert not (source_root / "targets").exists()

        policy_path = source_root / "column_policy.json"
        selector_path = code_dir / "features.py"
        shutil.copy2(repo_v22 / "column_policy.json", policy_path)
        shutil.copy2(repo_v22 / "code" / "features.py", selector_path)

        # Build valid int64 IDs obeying the input-preparation stage's decomposition:
        # journey_id = sample_id // 1_000_000, trigger_id = sample_id // 1_000,
        # destination_event_id = journey_id * 1_000 + sample_id % 1_000
        sample_ids = [9_007_199_254_001_000 + (i + 1) * 1_001 for i in range(rows)]
        # Reverse order intentionally to verify request-order preservation
        sample_ids = sample_ids[::-1]
        arr = np.asarray(sample_ids, dtype=np.int64)
        journey_ids = arr // 1_000_000
        trigger_ids = arr // 1_000
        dest_ids = journey_ids * 1_000 + (arr % 1_000)

        base_ts = pd.Timestamp("2026-01-05 10:00:00+05:30")
        cur_sch = [base_ts + pd.Timedelta(minutes=15 * i) for i in range(rows)]
        delays = np.linspace(-10.0, 60.0, rows, dtype=np.float64)
        seg_durs = np.linspace(30.0, 300.0, rows, dtype=np.float64)
        cur_act = [cur_sch[i] + pd.Timedelta(minutes=float(delays[i])) for i in range(rows)]
        pred_ts = [cur_act[i] + pd.Timedelta(minutes=2) for i in range(rows)]
        dst_sch = [cur_sch[i] + pd.Timedelta(minutes=float(seg_durs[i])) for i in range(rows)]
        sched_rem = [(dst_sch[i] - pred_ts[i]).total_seconds() / 60.0 for i in range(rows)]

        df = pd.DataFrame(
            {
                "sample_id": arr,
                "journey_id": journey_ids,
                "trigger_id": trigger_ids,
                "destination_event_id": dest_ids,
                "train_no": [f"0{1200 + (i % 5)}" for i in range(rows)],
                "journey_date": ["2026-01-05" for _ in range(rows)],
                "train_type": ["SUPERFAST" if i % 2 == 0 else "MAIL/EXPRESS" for i in range(rows)],
                "train_type_normalized": ["SUF" if i % 2 == 0 else "MEX" for i in range(rows)],
                "current_station_code": ["GZB" if i % 3 else "NEWSTN" for i in range(rows)],
                "destination_station_code": ["CNB" for _ in range(rows)],
                "current_zone": ["NR" for _ in range(rows)],
                "destination_zone": ["NCR" for _ in range(rows)],
                "current_original_seq": np.full(rows, 2, dtype=np.int64),
                "destination_original_seq": np.full(rows, 5, dtype=np.int64),
                "prediction_timestamp_ist": pd.Series(pred_ts),
                "current_scheduled_arrival_ist": pd.Series(cur_sch),
                "current_actual_arrival_ist": pd.Series(cur_act),
                "destination_scheduled_arrival_ist": pd.Series(dst_sch),
                "current_delay_min": delays,
                "reporting_latency_min": np.full(rows, 2.0, dtype=np.float64),
                "suspicious_arrival": np.zeros(rows, dtype=bool),
                "scheduled_remaining_min": np.asarray(sched_rem, dtype=np.float64),
                "scheduled_segment_duration_min": seg_durs,
                "weather_mapping_valid": np.ones(rows, dtype=bool),
            }
        )
        part_path = ctx_dir / "part_000.parquet"
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), part_path)

        inventory: dict[str, object] = {
            "policy": {"path": "column_policy.json", "sha256": sha256_file(policy_path)},
            "feature_selector": {"path": "code/features.py", "sha256": sha256_file(selector_path)},
            "splits": {
                "validation": {
                    "context": {"context/validation/part_000.parquet": sha256_file(part_path)},
                    "targets": {},
                }
            },
        }
        return sample_ids, inventory

    def test_feature_only_validation_run_with_targets_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v22_root = root / "V2.2_fixture"
            expected_ids, inventory = self._build_synthetic_context_only_v22(v22_root, rows=12)

            gb_root = root / "gradient_boosting"
            audit_path = gb_root / "local" / "inputs" / "audit.json"
            data_id = _write_audit_file(audit_path, inventory=inventory, validation_rows=12)

            run_id = "g1_v1"
            _write_model_artifact(
                gb_root / "local" / "training" / run_id,
                experiment="G1",
                run_id=run_id,
                data_id=data_id,
            )

            # Use the input-preparation stage's REAL iter_batches pointed at our context-only V2.2 root (no targets folder!)
            def _iter_from_context_only(split: str, *, include_targets: bool = False, batch_size: int = 100000):
                self.assertEqual(split, "validation")
                self.assertFalse(include_targets)
                return agent1_iter_batches(
                    split,
                    include_targets=include_targets,
                    batch_size=batch_size,
                    source_root=v22_root,
                    audit_path=audit_path,
                )

            stub = _StubCatBoostModel(constant_output=-12.0)
            out_dir = run_validation_inference(
                run_id,
                gradient_boosting_root=gb_root,
                batch_size=5,
                expected_rows=12,
                latency_warmup=3,
                latency_samples=10,
                iter_batches_fn=_iter_from_context_only,
                prepare_features_fn=agent1_prepare_features,
                model_loader=lambda _p: stub,
            )

            self.assertEqual(out_dir, gb_root / "local" / "inference" / run_id)
            self.assertEqual(
                sorted(p.name for p in out_dir.iterdir()),
                ["inference_report.md", "manifest.json", "predictions.parquet"],
            )

            # Verify manifest
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["contract_version"], CONTRACT_VERSION)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["release"], RELEASE_NAME)
            self.assertEqual(manifest["run_id"], run_id)
            self.assertEqual(manifest["experiment"], "G1")
            self.assertEqual(manifest["data_id"], data_id)
            self.assertEqual(manifest["rows"], 12)
            self.assertEqual(manifest["split"], "validation")
            self.assertEqual(
                manifest["prediction_sha256"],
                sha256_file(out_dir / "predictions.parquet"),
            )

            # Verify predictions.parquet exact schema, ordering, values, and no targets
            table = pq.read_table(out_dir / "predictions.parquet")
            self.assertEqual(table.column_names, list(PRED_COLUMNS))
            self.assertEqual(table.schema.field("sample_id").type, pa.int64())
            self.assertEqual(table.schema.field("predicted_change_min").type, pa.float64())
            self.assertEqual(table.schema.field("predicted_delay_min").type, pa.float64())

            pred_df = table.to_pandas()
            self.assertEqual(pred_df["sample_id"].tolist(), expected_ids)
            np.testing.assert_allclose(pred_df["predicted_change_min"].to_numpy(), -12.0)

            # Verify inference_report.md contains required timing/memory/CPU metrics
            report = (out_dir / "inference_report.md").read_text(encoding="utf-8")
            for required_section in (
                "Model load & verify time",
                "End-to-end validation scoring",
                "Throughput",
                "Measured peak memory",
                "p50 latency",
                "p95 latency",
                "Measured sample size",
                "Logical CPUs",
            ):
                self.assertIn(required_section, report)

            # Refuses conflicting overwrite on second run
            with self.assertRaises(FileExistsError):
                run_validation_inference(
                    run_id,
                    gradient_boosting_root=gb_root,
                    batch_size=5,
                    expected_rows=12,
                    latency_warmup=2,
                    latency_samples=5,
                    iter_batches_fn=_iter_from_context_only,
                    prepare_features_fn=agent1_prepare_features,
                    model_loader=lambda _p: stub,
                )

    def test_failed_run_leaves_no_production_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gb_root = root / "gradient_boosting"
            audit_path = gb_root / "local" / "inputs" / "audit.json"
            data_id = _write_audit_file(audit_path, validation_rows=10)

            # Case A: mid-stream crash -> zero output left behind
            run_a = "g1_crash"
            _write_model_artifact(
                gb_root / "local" / "training" / run_a,
                experiment="G1",
                run_id=run_a,
                data_id=data_id,
            )

            def _crashing_iter(split: str, *, include_targets: bool = False, batch_size: int = 100000):
                yield {
                    "ids": _make_ids_frame([1, 2, 3]),
                    "X": _make_feature_frame([_make_sample_record() for _ in range(3)]),
                    "y": None,
                }
                raise RuntimeError("Simulated mid-stream IO failure")

            with self.assertRaises(RuntimeError):
                run_validation_inference(
                    run_a,
                    gradient_boosting_root=gb_root,
                    expected_rows=10,
                    iter_batches_fn=_crashing_iter,
                    model_loader=lambda _p: _StubCatBoostModel(constant_output=-1.0),
                )
            inf_root = gb_root / "local" / "inference"
            self.assertFalse((inf_root / run_a).exists())
            self.assertEqual(list(inf_root.iterdir()), [])

            # Case B: empty production stream -> hard failure, zero output
            run_b = "g1_empty_prod"
            _write_model_artifact(
                gb_root / "local" / "training" / run_b,
                experiment="G1",
                run_id=run_b,
                data_id=data_id,
            )

            def _empty_iter(split: str, *, include_targets: bool = False, batch_size: int = 100000):
                if False:
                    yield {}

            with self.assertRaises(PredictionInputError):
                run_validation_inference(
                    run_b,
                    gradient_boosting_root=gb_root,
                    expected_rows=10,
                    iter_batches_fn=_empty_iter,
                    model_loader=lambda _p: _StubCatBoostModel(constant_output=-1.0),
                )
            self.assertFalse((inf_root / run_b).exists())
            self.assertEqual(list(inf_root.iterdir()), [])

            # Case C: duplicate sample_id across batches -> hard failure, zero output
            run_c = "g1_dup_cross_batch"
            _write_model_artifact(
                gb_root / "local" / "training" / run_c,
                experiment="G1",
                run_id=run_c,
                data_id=data_id,
            )

            def _dup_iter(split: str, *, include_targets: bool = False, batch_size: int = 100000):
                for batch_ids in ([1001, 1002, 1003, 1004, 1005], [1005, 1006, 1007, 1008, 1009]):
                    yield {
                        "ids": _make_ids_frame(batch_ids),
                        "X": _make_feature_frame([_make_sample_record() for _ in batch_ids]),
                        "y": None,
                    }

            with self.assertRaises(PredictionInputError):
                run_validation_inference(
                    run_c,
                    gradient_boosting_root=gb_root,
                    expected_rows=10,
                    iter_batches_fn=_dup_iter,
                    model_loader=lambda _p: _StubCatBoostModel(constant_output=-1.0),
                )
            self.assertFalse((inf_root / run_c).exists())
            self.assertEqual(list(inf_root.iterdir()), [])

            # Case D: audit data_id mismatch -> rejected before scoring, zero output
            run_d = "g1_stale_audit"
            _write_model_artifact(
                gb_root / "local" / "training" / run_d,
                experiment="G1",
                run_id=run_d,
                data_id="f" * 64,
            )
            with self.assertRaises(PredictionArtifactError):
                run_validation_inference(
                    run_d,
                    gradient_boosting_root=gb_root,
                    expected_rows=10,
                    iter_batches_fn=_empty_iter,
                    model_loader=lambda _p: _StubCatBoostModel(constant_output=-1.0),
                )
            self.assertFalse((inf_root / run_d).exists())

            # Case E: batch containing targets ('y' not None) -> rejected, zero output
            run_e = "g1_has_targets"
            _write_model_artifact(
                gb_root / "local" / "training" / run_e,
                experiment="G1",
                run_id=run_e,
                data_id=data_id,
            )

            def _leaky_iter(split: str, *, include_targets: bool = False, batch_size: int = 100000):
                yield {
                    "ids": _make_ids_frame([1, 2]),
                    "X": _make_feature_frame([_make_sample_record(), _make_sample_record()]),
                    "y": pd.DataFrame({"target_arrival_delay_min": [10.0, 20.0]}),
                }

            with self.assertRaises(PredictionInputError):
                run_validation_inference(
                    run_e,
                    gradient_boosting_root=gb_root,
                    expected_rows=10,
                    iter_batches_fn=_leaky_iter,
                    model_loader=lambda _p: _StubCatBoostModel(constant_output=-1.0),
                )
            self.assertFalse((inf_root / run_e).exists())


class TestNativeCatBoostIntegration(unittest.TestCase):
    """Real temporary small .cbm native load and prediction test when catboost is installed."""

    @unittest.skipUnless(
        HAS_CATBOOST,
        "catboost is not installed in the current Python environment; skipping native .cbm integration test",
    )
    def test_real_small_cbm_load_and_single_batch_parity(self) -> None:
        from catboost import CatBoostRegressor, Pool

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [
                _make_sample_record(
                    train_no=f"0{1200 + i}",
                    current_station_code=f"STN{i % 3}",
                    destination_station_code=f"DST{i % 2}",
                    current_delay_min=float(-10 + i * 5),
                    scheduled_segment_duration_min=float(40 + i * 10),
                )
                for i in range(16)
            ]
            X_train = agent1_prepare_features(_make_feature_frame(records))
            y_change = np.linspace(-5.0, 10.0, len(records), dtype=np.float64)

            pool = Pool(X_train, label=y_change, cat_features=list(CAT_FEATURE_INDICES))
            cb = CatBoostRegressor(
                iterations=5,
                depth=3,
                learning_rate=0.1,
                loss_function="MAE",
                random_seed=42,
                allow_writing_files=False,
                verbose=False,
            )
            cb.fit(pool)

            model_dir = root / "g1_native"
            model_dir.mkdir(parents=True, exist_ok=True)
            cb.save_model(str(model_dir / "model.cbm"), format="cbm")
            model_sha = sha256_file(model_dir / "model.cbm")

            manifest = {
                "contract_version": CONTRACT_VERSION,
                "status": "complete",
                "release": RELEASE_NAME,
                "experiment": "G1",
                "run_id": "g1_native",
                "data_id": "a" * 64,
                "target_mode": "change",
                "weight_mode": "pair",
                "loss_function": "MAE",
                "features": list(FEATURES),
                "cat_features": list(CAT_FEATURES),
                "model_sha256": model_sha,
                "model_file": "model.cbm",
                "best_iteration": cb.tree_count_ - 1,
                "tree_count": cb.tree_count_,
                "params": {"task_type": "CPU", "thread_count": 2, "allow_writing_files": False},
                "seed": 42,
                "versions": {"python": "native"},
                "validation_mae": 1.0,
            }
            (model_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            predictor = DelayPredictor(model_dir)
            # Include an unseen station category at inference time
            test_records = [
                records[0],
                _make_sample_record(current_station_code="BRAND_NEW_STN", current_delay_min=60.0),
            ]
            X_test = _make_feature_frame(test_records)
            ids_test = _make_ids_frame([9_007_199_254_740_993, 9_007_199_254_740_997])

            batch_pred = predictor.predict_batch(X_test, ids_test)
            for idx, rec in enumerate(test_records):
                one_pred = predictor.predict_one(rec, scheduled_arrival_ist="2026-01-08T23:40:00+05:30")
                self.assertAlmostEqual(
                    one_pred["predicted_change_min"],
                    float(batch_pred["predicted_change_min"].iloc[idx]),
                    places=12,
                )
                self.assertAlmostEqual(
                    one_pred["predicted_delay_min"],
                    float(batch_pred["predicted_delay_min"].iloc[idx]),
                    places=12,
                )
                self.assertIsNotNone(one_pred["eta_ist"])


if __name__ == "__main__":
    unittest.main()

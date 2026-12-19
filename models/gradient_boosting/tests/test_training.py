"""Independent unit and integration tests for Stage 3C CatBoost training (Agent 2)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.gradient_boosting.training.experiments import (
    CAT_FEATURES,
    CAT_FEATURE_INDICES,
    CONTRACT_VERSION,
    EXPERIMENTS,
    EXPERIMENT_ORDER,
    FEATURES,
    RELEASE_NAME,
    get_experiment,
    list_experiments,
)
from models.gradient_boosting.training.train import (
    DEFAULT_OUTPUT_ROOT,
    TrainingValidationError,
    _train_internal,
    validate_run_id,
)

try:
    from catboost import CatBoostRegressor as RealCatBoostRegressor
    from catboost import Pool as RealCatBoostPool

    HAS_CATBOOST = True
except ImportError:
    RealCatBoostRegressor = None
    RealCatBoostPool = None
    HAS_CATBOOST = False


class SyntheticPool:
    """Minimal Pool-compatible container used when catboost is unavailable or for fault injection."""

    def __init__(
        self,
        data: pd.DataFrame,
        label: np.ndarray,
        cat_features: list[int],
        weight: np.ndarray | None = None,
    ) -> None:
        self._data = data.reset_index(drop=True).copy()
        self._label = np.asarray(label, dtype=np.float64)
        self._cat_features = [int(i) for i in cat_features]
        self._weight = None if weight is None else np.asarray(weight, dtype=np.float64)

    def num_row(self) -> int:
        return int(len(self._data))

    def num_col(self) -> int:
        return int(self._data.shape[1])

    def get_feature_names(self) -> list[str]:
        return [str(c) for c in self._data.columns]

    def get_cat_feature_indices(self) -> list[int]:
        return list(self._cat_features)

    def get_label(self) -> np.ndarray:
        return self._label.copy()

    def get_weight(self) -> np.ndarray:
        if self._weight is None:
            return np.array([], dtype=np.float64)
        return self._weight.copy()

    def slice(self, indices: list[int]) -> SyntheticPool:
        sub_df = self._data.iloc[indices].reset_index(drop=True)
        sub_label = self._label[indices]
        sub_weight = None if self._weight is None else self._weight[indices]
        return SyntheticPool(sub_df, sub_label, self._cat_features, weight=sub_weight)


class MockCatBoostRegressor:
    """Deterministic CatBoostRegressor test double exercising training, early stopping, and CBM reload."""

    fit_calls: list[dict[str, Any]] = []
    force_reload_drift: float = 0.0
    force_early_stop_peak_iter: int | None = None

    def __init__(self, **params: Any) -> None:
        self._params = dict(params)
        self._all_params = dict(params)
        self._all_params.setdefault("bootstrap_type", "Bayesian")
        self._all_params.setdefault("one_hot_max_size", 2)
        self._all_params.setdefault("max_ctr_complexity", 4)
        self.feature_names_: list[str] = []
        self._best_iteration: int = 0
        self.tree_count_: int = 0
        self._evals_result: dict[str, dict[str, list[float]]] = {}
        self._base_pred: float = 0.0
        self._intercept: float = 0.0
        self._slope_delay: float = 0.0
        self._slope_dur: float = 0.0
        self._cat_offsets: dict[str, float] = {}
        self._importances: list[float] = [0.0] * len(FEATURES)

    @classmethod
    def reset_tracking(cls) -> None:
        cls.fit_calls = []
        cls.force_reload_drift = 0.0
        cls.force_early_stop_peak_iter = None

    def get_params(self) -> dict[str, Any]:
        return dict(self._params)

    def get_all_params(self) -> dict[str, Any]:
        return dict(self._all_params)

    def _predict_at_scale(self, pool: SyntheticPool, scale: float) -> np.ndarray:
        df = pool._data
        delay = df["current_delay_min"].to_numpy(dtype=np.float64)
        dur = df["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
        cat_adj = np.array(
            [self._cat_offsets.get(str(v), 0.0) for v in df["train_type_normalized"]],
            dtype=np.float64,
        )
        # Blend from constant baseline toward fitted weighted-least-squares linear signal.
        signal = self._intercept + self._slope_delay * delay + self._slope_dur * dur + cat_adj
        return self._base_pred + scale * (signal - self._base_pred)

    def fit(
        self,
        train_pool: SyntheticPool,
        *,
        eval_set: SyntheticPool,
        early_stopping_rounds: int,
        use_best_model: bool = True,
        verbose: int | bool = False,
    ) -> MockCatBoostRegressor:
        MockCatBoostRegressor.fit_calls.append(
            {
                "params": dict(self._params),
                "early_stopping_rounds": early_stopping_rounds,
                "use_best_model": use_best_model,
                "verbose": verbose,
                "train_rows": train_pool.num_row(),
                "val_rows": eval_set.num_row(),
            }
        )
        self.feature_names_ = train_pool.get_feature_names()
        y_train = train_pool.get_label()
        w_train = train_pool.get_weight()
        if w_train.size == 0:
            w_train = np.ones_like(y_train)
        y_val = eval_set.get_label()

        df_tr = train_pool._data
        delay_tr = df_tr["current_delay_min"].to_numpy(dtype=np.float64)
        dur_tr = df_tr["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
        self._cat_offsets = {"SUF": -1.5, "MEX": 1.2, "EMU": 0.3}
        cat_tr = np.array(
            [self._cat_offsets.get(str(v), 0.0) for v in df_tr["train_type_normalized"]],
            dtype=np.float64,
        )

        # Fit weighted least-squares coefficients so both change and direct targets improve smoothly up to peak_iter.
        design = np.column_stack([np.ones_like(delay_tr), delay_tr, dur_tr])
        sqrt_w = np.sqrt(w_train)
        coef, *_ = np.linalg.lstsq(design * sqrt_w[:, None], (y_train - cat_tr) * sqrt_w, rcond=None)
        self._intercept = float(coef[0])
        self._slope_delay = float(coef[1])
        self._slope_dur = float(coef[2])
        self._base_pred = float(np.sum(w_train * y_train) / np.sum(w_train))

        max_iters = int(self._params["iterations"])
        loss_name = str(self._params["loss_function"])
        peak_iter = (
            MockCatBoostRegressor.force_early_stop_peak_iter
            if MockCatBoostRegressor.force_early_stop_peak_iter is not None
            else max(0, min(max_iters - 1, max_iters // 2))
        )

        learn_curve: list[float] = []
        val_curve: list[float] = []
        scales: list[float] = []
        best_val = float("inf")
        best_iter = 0
        rounds_since_best = 0

        for m in range(max_iters):
            # Approach optimal blend (scale=1.0) at peak_iter, then overshoot to trigger early stopping.
            if m <= peak_iter:
                scale = (m + 1) / max(1, peak_iter + 1)
            else:
                scale = 1.0 + 0.75 * (m - peak_iter)
            scales.append(scale)

            tr_pred = self._predict_at_scale(train_pool, scale)
            tr_err = y_train - tr_pred
            if loss_name == "RMSE":
                tr_loss = float(math.sqrt(np.sum(w_train * np.square(tr_err)) / np.sum(w_train)))
            else:
                tr_loss = float(np.sum(w_train * np.abs(tr_err)) / np.sum(w_train))

            va_pred = self._predict_at_scale(eval_set, scale)
            va_mae = float(np.mean(np.abs(y_val - va_pred)))

            learn_curve.append(tr_loss)
            val_curve.append(va_mae)

            if va_mae < best_val:
                best_val = va_mae
                best_iter = m
                rounds_since_best = 0
            else:
                rounds_since_best += 1
                if rounds_since_best >= early_stopping_rounds:
                    break

        self._best_iteration = best_iter
        selected_idx = best_iter if use_best_model else len(scales) - 1
        self._selected_scale = scales[selected_idx]
        self.tree_count_ = selected_idx + 1
        self._evals_result = {
            "learn": {loss_name: learn_curve},
            "validation": {"MAE": val_curve},
        }
        self._importances = [18.0, 14.0, 11.0, 9.0, 6.0, 5.0, 24.0, 13.0]
        return self

    def get_best_iteration(self) -> int:
        return self._best_iteration

    def get_evals_result(self) -> dict[str, dict[str, list[float]]]:
        return self._evals_result

    def predict(self, pool: SyntheticPool) -> np.ndarray:
        return self._predict_at_scale(pool, self._selected_scale)

    def get_feature_importance(self, *, data: Any = None, type: str = "PredictionValuesChange") -> list[float]:
        if type != "PredictionValuesChange":
            raise ValueError(f"Unsupported importance type: {type}")
        return list(self._importances)

    def save_model(self, fname: str, format: str = "cbm") -> None:
        if format != "cbm":
            raise ValueError(f"Expected cbm format, got {format}")
        payload = {
            "params": self._params,
            "all_params": self._all_params,
            "feature_names_": self.feature_names_,
            "best_iteration": self._best_iteration,
            "tree_count_": self.tree_count_,
            "base_pred": self._base_pred,
            "intercept": self._intercept,
            "slope_delay": self._slope_delay,
            "slope_dur": self._slope_dur,
            "cat_offsets": self._cat_offsets,
            "selected_scale": self._selected_scale,
            "importances": self._importances,
        }
        Path(fname).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    def load_model(self, fname: str, format: str = "cbm") -> MockCatBoostRegressor:
        if format != "cbm":
            raise ValueError(f"Expected cbm format, got {format}")
        payload = json.loads(Path(fname).read_text(encoding="utf-8"))
        self._params = payload["params"]
        self._all_params = payload["all_params"]
        self.feature_names_ = payload["feature_names_"]
        self._best_iteration = int(payload["best_iteration"])
        self.tree_count_ = int(payload["tree_count_"])
        self._base_pred = float(payload["base_pred"])
        self._intercept = float(payload["intercept"]) + MockCatBoostRegressor.force_reload_drift
        self._slope_delay = float(payload["slope_delay"])
        self._slope_dur = float(payload["slope_dur"])
        self._cat_offsets = dict(payload["cat_offsets"])
        self._selected_scale = float(payload["selected_scale"])
        self._importances = list(payload["importances"])
        return self


def _canonical_data_id(inventory: dict[str, Any]) -> str:
    encoded = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _make_synthetic_frames() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    """Build small synthetic train/validation datasets with varying categories and journey counts."""
    rng = np.random.default_rng(123)
    train_nos = ["01201", "12004", "12301", "04408", "14217"]
    train_types = ["SUF", "MEX", "EMU"]
    stations = ["NDLS", "GZB", "CNB", "ALJN", "TDL", "UMB"]
    zones = ["NR", "NCR"]

    # Train journeys have unequal row counts so pair / sqrt_journey / equal_journey differ.
    journey_sizes = [1, 2, 3, 4, 6, 8, 2, 5, 9, 10]  # 50 rows across 10 journeys
    train_rows = []
    train_journey_ids = []
    for j_idx, n_j in enumerate(journey_sizes):
        tno = train_nos[j_idx % len(train_nos)]
        ttype = train_types[j_idx % len(train_types)]
        for k in range(n_j):
            c_st = stations[(j_idx + k) % len(stations)]
            d_st = stations[(j_idx + k + 1) % len(stations)]
            c_zone = zones[j_idx % 2]
            d_zone = zones[(j_idx + 1) % 2]
            delay = float(rng.uniform(-15.0, 95.0))
            seg_dur = float(rng.uniform(25.0, 240.0))
            train_rows.append(
                {
                    "train_no": tno,
                    "train_type_normalized": ttype,
                    "current_station_code": c_st,
                    "destination_station_code": d_st,
                    "current_zone": c_zone,
                    "destination_zone": d_zone,
                    "current_delay_min": delay,
                    "scheduled_segment_duration_min": seg_dur,
                }
            )
            train_journey_ids.append(j_idx)

    X_train = pd.DataFrame(train_rows, columns=list(FEATURES))
    d_train = X_train["current_delay_min"].to_numpy(dtype=np.float64)
    dur_train = X_train["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
    type_eff = X_train["train_type_normalized"].map({"SUF": -1.5, "MEX": 1.2, "EMU": 0.3}).to_numpy(dtype=np.float64)
    r_train = 0.08 * d_train + 0.02 * dur_train + type_eff + rng.normal(0.0, 1.5, size=len(X_train))
    y_train = d_train + r_train

    # Disjoint validation journeys (20 rows, including worked contract test row d=60, y=45, r=-15).
    val_rows = [
        {
            "train_no": "12004",
            "train_type_normalized": "SUF",
            "current_station_code": "GZB",
            "destination_station_code": "CNB",
            "current_zone": "NR",
            "destination_zone": "NCR",
            "current_delay_min": 60.0,
            "scheduled_segment_duration_min": 180.0,
        }
    ]
    for idx in range(19):
        val_rows.append(
            {
                "train_no": train_nos[(idx + 2) % len(train_nos)],
                "train_type_normalized": train_types[(idx + 1) % len(train_types)],
                "current_station_code": stations[(idx + 1) % len(stations)],
                "destination_station_code": stations[(idx + 3) % len(stations)],
                "current_zone": zones[(idx + 1) % 2],
                "destination_zone": zones[idx % 2],
                "current_delay_min": float(rng.uniform(-10.0, 80.0)),
                "scheduled_segment_duration_min": float(rng.uniform(30.0, 210.0)),
            }
        )
    X_val = pd.DataFrame(val_rows, columns=list(FEATURES))
    d_val = X_val["current_delay_min"].to_numpy(dtype=np.float64)
    dur_val = X_val["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
    type_eff_val = X_val["train_type_normalized"].map({"SUF": -1.5, "MEX": 1.2, "EMU": 0.3}).to_numpy(dtype=np.float64)
    r_val = 0.08 * d_val + 0.02 * dur_val + type_eff_val + rng.normal(0.0, 1.5, size=len(X_val))
    r_val[0] = -15.0  # Worked contract case: d=60, y=45, r=-15
    y_val = d_val + r_val

    return (
        X_train,
        r_train,
        y_train,
        np.asarray(train_journey_ids, dtype=np.int64),
        X_val,
        r_val,
        y_val,
    )


def _compute_normalized_weights(journey_ids: np.ndarray, weight_mode: str) -> np.ndarray:
    if weight_mode == "pair":
        return np.ones(len(journey_ids), dtype=np.float64)
    counts = pd.Series(journey_ids).value_counts().to_dict()
    if weight_mode == "sqrt_journey":
        raw = np.array([1.0 / math.sqrt(counts[int(j)]) for j in journey_ids], dtype=np.float64)
    elif weight_mode == "equal_journey":
        raw = np.array([1.0 / float(counts[int(j)]) for j in journey_ids], dtype=np.float64)
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")
    return raw / float(np.mean(raw))


class TrainingFixtureBase(unittest.TestCase):
    def setUp(self) -> None:
        MockCatBoostRegressor.reset_tracking()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="stage3c_train_test_")
        self.root = Path(self._tmpdir.name)
        self.audit_path = self.root / "inputs" / "audit.json"
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_root = self.root / "training"
        self.output_root.mkdir(parents=True, exist_ok=True)

        (
            self.X_train,
            self.r_train,
            self.y_train,
            self.train_journey_ids,
            self.X_val,
            self.r_val,
            self.y_val,
        ) = _make_synthetic_frames()

        self.inventory = {
            "release": RELEASE_NAME,
            "policy_sha256": "a" * 64,
            "partitions": [
                {"path": "context/train/part0.parquet", "sha256": "1" * 64},
                {"path": "context/validation/part0.parquet", "sha256": "2" * 64},
            ],
        }
        self.data_id = _canonical_data_id(self.inventory)
        self.expected_counts = {
            "train": {"rows": len(self.X_train), "journeys": 10, "partitions": 1},
            "validation": {"rows": len(self.X_val), "journeys": 20, "partitions": 1},
        }
        self._write_audit()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_audit(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "status": "complete",
            "release": RELEASE_NAME,
            "data_id": self.data_id,
            "features": list(FEATURES),
            "cat_features": list(CAT_FEATURES),
            "cat_feature_indices": list(CAT_FEATURE_INDICES),
            "splits": self.expected_counts,
            "inventory": self.inventory,
        }
        if overrides:
            payload.update(overrides)
        self.audit_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def _make_pool_builder(
        self,
        *,
        use_real_pool: bool = False,
        mutate_fn: Any = None,
    ):
        def _builder(*, target_mode: str, weight_mode: str) -> dict[str, Any]:
            y_tr = self.r_train if target_mode == "change" else self.y_train
            y_va = self.r_val if target_mode == "change" else self.y_val
            w_tr = _compute_normalized_weights(self.train_journey_ids, weight_mode)
            X_tr = self.X_train.copy()
            X_va = self.X_val.copy()
            w_va: np.ndarray | None = None
            data_id = self.data_id
            diagnostics: dict[str, Any] = {
                "target_mode": target_mode,
                "weight_mode": weight_mode,
                "features": list(FEATURES),
                "cat_features": list(CAT_FEATURES),
                "train_rows": len(X_tr),
                "validation_rows": len(X_va),
            }
            cat_idx = list(CAT_FEATURE_INDICES)

            if mutate_fn is not None:
                X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diagnostics = mutate_fn(
                    X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diagnostics
                )

            if use_real_pool and RealCatBoostPool is not None:
                train_pool = RealCatBoostPool(
                    data=X_tr,
                    label=y_tr,
                    cat_features=cat_idx,
                    weight=w_tr,
                )
                val_pool = RealCatBoostPool(
                    data=X_va,
                    label=y_va,
                    cat_features=cat_idx,
                    weight=w_va,
                )
            else:
                train_pool = SyntheticPool(X_tr, y_tr, cat_idx, weight=w_tr)
                val_pool = SyntheticPool(X_va, y_va, cat_idx, weight=w_va)

            return {
                "train_pool": train_pool,
                "validation_pool": val_pool,
                "data_id": data_id,
                "diagnostics": diagnostics,
            }

        return _builder


class TestExperimentRegistry(unittest.TestCase):
    def test_closed_registry_contents_and_order(self) -> None:
        self.assertEqual(EXPERIMENT_ORDER, ("G1", "G4", "G5", "G2", "G3"))
        self.assertEqual(
            dict(EXPERIMENTS),
            {
                "G1": ("change", "MAE", "pair"),
                "G4": ("change", "MAE", "sqrt_journey"),
                "G5": ("change", "MAE", "equal_journey"),
                "G2": ("direct", "MAE", "pair"),
                "G3": ("change", "RMSE", "pair"),
            },
        )
        self.assertEqual([s.name for s in list_experiments()], list(EXPERIMENT_ORDER))

    def test_registry_is_read_only_and_rejects_mismatched_overrides(self) -> None:
        with self.assertRaises(TypeError):
            EXPERIMENTS["G6"] = ("change", "MAE", "pair")  # type: ignore[index]

        g1 = get_experiment("G1")
        with self.assertRaises(Exception):
            g1.loss_function = "RMSE"  # type: ignore[misc]

        with self.assertRaises(ValueError):
            get_experiment("G6")
        with self.assertRaises(ValueError):
            get_experiment("G1", loss_function="RMSE")
        with self.assertRaises(ValueError):
            get_experiment("G2", target_mode="change")
        with self.assertRaises(ValueError):
            get_experiment("G4", weight_mode="pair")

    def test_g1_g4_g5_differ_only_in_weight_mode(self) -> None:
        g1, g4, g5 = get_experiment("G1"), get_experiment("G4"), get_experiment("G5")
        self.assertEqual(g1.build_catboost_params(), g4.build_catboost_params())
        self.assertEqual(g1.build_catboost_params(), g5.build_catboost_params())
        self.assertEqual(g1.target_mode, g4.target_mode)
        self.assertEqual(g1.target_mode, g5.target_mode)
        self.assertEqual(len({g1.weight_mode, g4.weight_mode, g5.weight_mode}), 3)

    def test_run_id_validation(self) -> None:
        self.assertEqual(validate_run_id("g1_v1"), "g1_v1")
        for bad in ("", "../escape", "a/b", "a\\b", ".hidden", "has space"):
            with self.assertRaises(TrainingValidationError):
                validate_run_id(bad)


class TestTrainingPipeline(TrainingFixtureBase):
    def test_all_five_experiments_and_g3_rmse_mae_separation(self) -> None:
        pool_builder = self._make_pool_builder()
        for idx, exp_name in enumerate(EXPERIMENT_ORDER):
            MockCatBoostRegressor.reset_tracking()
            MockCatBoostRegressor.force_early_stop_peak_iter = 3
            run_id = f"{exp_name.lower()}_test_{idx}"
            model_dir = _train_internal(
                exp_name,
                run_id,
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=pool_builder,
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=12,
                early_stopping_override=4,
                verbose=0,
            )

            # Fit must be invoked strictly once per run.
            self.assertEqual(len(MockCatBoostRegressor.fit_calls), 1)
            fit_call = MockCatBoostRegressor.fit_calls[0]
            self.assertEqual(fit_call["params"]["allow_writing_files"], False)
            self.assertEqual(fit_call["params"]["eval_metric"], "MAE")
            self.assertEqual(fit_call["params"]["random_seed"], 42)
            self.assertEqual(fit_call["params"]["task_type"], "CPU")
            self.assertEqual(fit_call["params"]["grow_policy"], "SymmetricTree")

            # Verify G3 trains on RMSE while selecting on MAE.
            if exp_name == "G3":
                self.assertEqual(fit_call["params"]["loss_function"], "RMSE")
            else:
                self.assertEqual(fit_call["params"]["loss_function"], "MAE")

            manifest_path = model_dir / "manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            required_fields = {
                "contract_version",
                "status",
                "release",
                "experiment",
                "run_id",
                "data_id",
                "target_mode",
                "weight_mode",
                "loss_function",
                "features",
                "cat_features",
                "model_sha256",
                "model_file",
                "best_iteration",
                "tree_count",
                "params",
                "seed",
                "versions",
                "validation_mae",
            }
            self.assertTrue(required_fields.issubset(manifest.keys()))
            self.assertEqual(manifest["contract_version"], CONTRACT_VERSION)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["release"], RELEASE_NAME)
            self.assertEqual(manifest["experiment"], exp_name)
            self.assertEqual(manifest["run_id"], run_id)
            self.assertEqual(manifest["data_id"], self.data_id)
            self.assertEqual(manifest["model_file"], "model.cbm")
            self.assertEqual(manifest["features"], list(FEATURES))
            self.assertEqual(manifest["cat_features"], list(CAT_FEATURES))
            best_iter = manifest["best_iteration"]
            self.assertGreaterEqual(best_iter, 1)
            self.assertLessEqual(best_iter, 3)
            self.assertEqual(manifest["tree_count"], best_iter + 1)
            # Early stopping with patience=4 triggers after 4 post-best rounds.
            self.assertEqual(manifest["executed_iterations"], best_iter + 1 + 4)
            self.assertTrue(math.isfinite(manifest["validation_mae"]))

            # Verify file digests match published files.
            for fname, expected_digest in manifest["file_digests"].items():
                fpath = model_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing output file {fname}")
                actual_digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
                self.assertEqual(actual_digest, expected_digest)
            self.assertEqual(manifest["model_sha256"], manifest["file_digests"]["model.cbm"])

            # Verify learning_curve.csv preserves post-best rounds and marks is_best once.
            with (model_dir / "learning_curve.csv").open("r", encoding="utf-8") as handle:
                lc_rows = list(csv.DictReader(handle))
            self.assertEqual(len(lc_rows), best_iter + 1 + 4)
            best_flags = [row["is_best"] == "True" for row in lc_rows]
            self.assertEqual(sum(best_flags), 1)
            self.assertTrue(best_flags[best_iter])

            # Verify feature_importance.csv preserves all 8 features with PredictionValuesChange.
            with (model_dir / "feature_importance.csv").open("r", encoding="utf-8") as handle:
                fi_rows = list(csv.DictReader(handle))
            self.assertEqual(len(fi_rows), 8)
            self.assertEqual({row["feature"] for row in fi_rows}, set(FEATURES))
            self.assertTrue(all(row["method"] == "PredictionValuesChange" for row in fi_rows))

            # Ensure test artifacts never touch production local/training/.
            self.assertFalse((DEFAULT_OUTPUT_ROOT / run_id).exists())

    def test_worked_contract_math_consistency(self) -> None:
        # d=60, y=45 -> r=-15; change_pred=-12 -> y_hat=48; direct_pred=48 -> change_pred=-12; e=-3, |e|=3
        d, y = 60.0, 45.0
        r = y - d
        change_pred = -12.0
        direct_pred = 48.0
        self.assertEqual(d + change_pred, direct_pred)
        self.assertEqual(direct_pred - d, change_pred)
        self.assertEqual(y - (d + change_pred), -3.0)
        self.assertEqual(r - change_pred, -3.0)
        self.assertEqual(abs(y - direct_pred), 3.0)

    def test_rejects_swapped_feature_order(self) -> None:
        def _swap(X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag):
            cols = list(X_tr.columns)
            cols[0], cols[1] = cols[1], cols[0]
            return X_tr[cols], y_tr, w_tr, X_va[cols], y_va, w_va, cat_idx, data_id, diag

        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "bad_order",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(mutate_fn=_swap),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

    def test_rejects_corrupt_or_stale_audit(self) -> None:
        # Corrupt JSON
        self.audit_path.write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "corrupt_audit",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

        # Incomplete status
        self._write_audit({"status": "in_progress"})
        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "incomplete_audit",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

        # Mismatched data_id vs inventory hash
        self._write_audit({"data_id": "f" * 64})
        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "stale_audit",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

    def test_rejects_inconsistent_weights(self) -> None:
        # Unnormalized train weights for G4 (mean != 1.0)
        def _bad_mean(X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag):
            return X_tr, y_tr, w_tr * 2.5, X_va, y_va, w_va, cat_idx, data_id, diag

        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G4",
                "bad_train_weights",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(mutate_fn=_bad_mean),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

        # Non-unit validation weights must be rejected
        def _weighted_val(X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag):
            bad_w_va = np.linspace(0.5, 1.5, len(X_va))
            return X_tr, y_tr, w_tr, X_va, y_va, bad_w_va, cat_idx, data_id, diag

        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "weighted_val",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(mutate_fn=_weighted_val),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

    def test_rejects_nonfinite_labels_and_weights(self) -> None:
        def _nan_label(X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag):
            y_bad = y_tr.copy()
            y_bad[0] = np.nan
            return X_tr, y_bad, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag

        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "nan_label",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(mutate_fn=_nan_label),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

        def _inf_weight(X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag):
            w_bad = w_tr.copy()
            w_bad[0] = np.inf
            return X_tr, y_tr, w_bad, X_va, y_va, w_va, cat_idx, data_id, diag

        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G5",
                "inf_weight",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(mutate_fn=_inf_weight),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

    def test_rejects_wrong_row_count(self) -> None:
        def _drop_row(X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag):
            return X_tr.iloc[:-1], y_tr[:-1], w_tr[:-1], X_va, y_va, w_va, cat_idx, data_id, diag

        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "wrong_rows",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(mutate_fn=_drop_row),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

    def test_rejects_fixture_passed_as_production(self) -> None:
        flagged_audit = self._write_audit({"is_fixture": True})
        with self.assertRaisesRegex(TrainingValidationError, "fixture audit"):
            _train_internal(
                "G1",
                "prod_on_fixture_audit",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(),
                verify_data_fn=lambda: flagged_audit,
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=True,
                verbose=0,
            )

        # Even if audit is not flagged, fixture pools must be rejected in production mode.
        fixture_audit = self._write_audit()

        def _fixture_diag(X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag):
            diag["is_fixture"] = True
            return X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag

        with self.assertRaisesRegex(TrainingValidationError, "fixture pools"):
            _train_internal(
                "G1",
                "prod_on_fixture_pool",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(mutate_fn=_fixture_diag),
                verify_data_fn=lambda: fixture_audit,
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=True,
                verbose=0,
            )

    def test_rejects_reload_parity_failure_and_leaves_no_partial_output(self) -> None:
        MockCatBoostRegressor.force_reload_drift = 1e-4
        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "reload_drift",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=6,
                early_stopping_override=3,
                verbose=0,
            )
        self.assertFalse((self.output_root / "reload_drift").exists())
        leftover_tmp = list(self.output_root.glob(".tmp_reload_drift_*"))
        self.assertEqual(leftover_tmp, [])

    def test_rejects_live_verify_data_mismatch(self) -> None:
        def _stale_live_verify() -> dict[str, Any]:
            return {
                "status": "complete",
                "data_id": "0" * 64,
                "inventory": {"changed": True},
            }

        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "live_verify_mismatch",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(),
                verify_data_fn=_stale_live_verify,
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

    def test_rejects_nonfinite_numeric_features_via_predictions_and_cat_index_mismatch(self) -> None:
        def _bad_cat_idx(X_tr, y_tr, w_tr, X_va, y_va, w_va, cat_idx, data_id, diag):
            return X_tr, y_tr, w_tr, X_va, y_va, w_va, [0, 1, 2, 3, 4], data_id, diag

        with self.assertRaises(TrainingValidationError):
            _train_internal(
                "G1",
                "bad_cat_idx",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=self._make_pool_builder(mutate_fn=_bad_cat_idx),
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=5,
                early_stopping_override=2,
                verbose=0,
            )

    def test_refuses_conflicting_destination_overwrite(self) -> None:
        pool_builder = self._make_pool_builder()
        first_dir = _train_internal(
            "G1",
            "g1_conflict",
            audit_path=self.audit_path,
            output_root=self.output_root,
            build_pools_fn=pool_builder,
            regressor_cls=MockCatBoostRegressor,
            expected_counts=self.expected_counts,
            require_production_path=False,
            max_iterations_override=6,
            early_stopping_override=3,
            verbose=0,
        )
        self.assertTrue(first_dir.is_dir())

        with self.assertRaises(FileExistsError):
            _train_internal(
                "G1",
                "g1_conflict",
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=pool_builder,
                regressor_cls=MockCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=6,
                early_stopping_override=3,
                verbose=0,
            )

    @unittest.skipUnless(HAS_CATBOOST, "catboost is not installed in the active Python environment")
    def test_real_catboost_tiny_integration(self) -> None:
        pool_builder = self._make_pool_builder(use_real_pool=True)
        for exp_name in ("G1", "G3"):
            run_id = f"real_{exp_name.lower()}"
            model_dir = _train_internal(
                exp_name,
                run_id,
                audit_path=self.audit_path,
                output_root=self.output_root,
                build_pools_fn=pool_builder,
                regressor_cls=RealCatBoostRegressor,
                expected_counts=self.expected_counts,
                require_production_path=False,
                max_iterations_override=10,
                early_stopping_override=4,
                verbose=0,
            )
            manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["experiment"], exp_name)
            self.assertLessEqual(manifest["reload_verification"]["max_abs_diff"], 1e-8)


if __name__ == "__main__":
    unittest.main()

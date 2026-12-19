"""Closed experiment registry for Fog Mode Stage 3C CatBoost models."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

CONTRACT_VERSION = "3C-v1"
RELEASE_NAME = "V2.2"

CAT_FEATURES: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
)
NUM_FEATURES: tuple[str, ...] = (
    "current_delay_min",
    "scheduled_segment_duration_min",
)
FEATURES: tuple[str, ...] = CAT_FEATURES + NUM_FEATURES
CAT_FEATURE_INDICES: tuple[int, ...] = tuple(range(len(CAT_FEATURES)))

VALID_TARGET_MODES: frozenset[str] = frozenset({"change", "direct"})
VALID_LOSS_FUNCTIONS: frozenset[str] = frozenset({"MAE", "RMSE"})
VALID_WEIGHT_MODES: frozenset[str] = frozenset({"pair", "sqrt_journey", "equal_journey"})

DEFAULT_CPU_THREADS = 4
DEFAULT_RANDOM_SEED = 42
DEFAULT_ITERATIONS = 1000
DEFAULT_EARLY_STOPPING_ROUNDS = 75
DEFAULT_VERBOSE = 50

DEFAULT_HYPERPARAMETERS: Mapping[str, object] = MappingProxyType(
    {
        "iterations": DEFAULT_ITERATIONS,
        "depth": 6,
        "learning_rate": 0.05,
        "eval_metric": "MAE",
        "l2_leaf_reg": 3,
        "random_seed": DEFAULT_RANDOM_SEED,
        "task_type": "CPU",
        "grow_policy": "SymmetricTree",
        "allow_writing_files": False,
        "early_stopping_rounds": DEFAULT_EARLY_STOPPING_ROUNDS,
        "use_best_model": True,
    }
)

# Priority order from Stage 3C contract: G1 first, then G4 -> G5 -> G2 -> G3.
EXPERIMENT_ORDER: tuple[str, ...] = ("G1", "G4", "G5", "G2", "G3")


@dataclass(frozen=True)
class ExperimentSpec:
    """Immutable specification of a single Stage 3C CatBoost experiment."""

    name: str
    target_mode: str
    loss_function: str
    weight_mode: str
    purpose: str
    eval_metric: str = "MAE"
    iterations: int = DEFAULT_ITERATIONS
    depth: int = 6
    learning_rate: float = 0.05
    l2_leaf_reg: float = 3.0
    random_seed: int = DEFAULT_RANDOM_SEED
    task_type: str = "CPU"
    grow_policy: str = "SymmetricTree"
    allow_writing_files: bool = False
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS
    use_best_model: bool = True

    def __post_init__(self) -> None:
        if self.name not in EXPERIMENT_ORDER:
            raise ValueError(
                f"Unknown experiment '{self.name}'. Allowed experiments: {list(EXPERIMENT_ORDER)}"
            )
        if self.target_mode not in VALID_TARGET_MODES:
            raise ValueError(f"Invalid target_mode '{self.target_mode}'")
        if self.loss_function not in VALID_LOSS_FUNCTIONS:
            raise ValueError(f"Invalid loss_function '{self.loss_function}'")
        if self.weight_mode not in VALID_WEIGHT_MODES:
            raise ValueError(f"Invalid weight_mode '{self.weight_mode}'")
        if self.eval_metric != "MAE":
            raise ValueError(
                f"eval_metric must be 'MAE' for all Stage 3C experiments, got '{self.eval_metric}'"
            )
        if self.task_type != "CPU":
            raise ValueError(f"Stage 3C requires CPU training, got task_type='{self.task_type}'")
        if self.grow_policy != "SymmetricTree":
            raise ValueError(
                f"Stage 3C requires grow_policy='SymmetricTree', got '{self.grow_policy}'"
            )
        if self.allow_writing_files is not False:
            raise ValueError("Stage 3C requires allow_writing_files=False")
        if self.use_best_model is not True:
            raise ValueError("Stage 3C requires use_best_model=True")
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if self.early_stopping_rounds < 1:
            raise ValueError(
                f"early_stopping_rounds must be >= 1, got {self.early_stopping_rounds}"
            )

    @property
    def loss(self) -> str:
        """Alias for loss_function matching the Stage 3C specification snippet."""
        return self.loss_function

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.target_mode, self.loss_function, self.weight_mode)

    def build_catboost_params(
        self,
        *,
        thread_count: int = DEFAULT_CPU_THREADS,
        iterations: int | None = None,
    ) -> dict[str, object]:
        """Return immutable CatBoostRegressor constructor kwargs for this experiment."""
        if not isinstance(thread_count, int) or isinstance(thread_count, bool) or thread_count < 1:
            raise ValueError(f"thread_count must be a positive integer, got {thread_count!r}")
        resolved_iterations = self.iterations if iterations is None else iterations
        if (
            not isinstance(resolved_iterations, int)
            or isinstance(resolved_iterations, bool)
            or resolved_iterations < 1
        ):
            raise ValueError(f"iterations must be a positive integer, got {resolved_iterations!r}")
        return {
            "iterations": resolved_iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "loss_function": self.loss_function,
            "eval_metric": self.eval_metric,
            "l2_leaf_reg": self.l2_leaf_reg,
            "random_seed": self.random_seed,
            "task_type": self.task_type,
            "grow_policy": self.grow_policy,
            "allow_writing_files": False,
            "thread_count": thread_count,
        }


_REGISTRY: dict[str, ExperimentSpec] = {
    "G1": ExperimentSpec(
        name="G1",
        target_mode="change",
        loss_function="MAE",
        weight_mode="pair",
        purpose="Main reference",
    ),
    "G4": ExperimentSpec(
        name="G4",
        target_mode="change",
        loss_function="MAE",
        weight_mode="sqrt_journey",
        purpose="Partial journey balancing",
    ),
    "G5": ExperimentSpec(
        name="G5",
        target_mode="change",
        loss_function="MAE",
        weight_mode="equal_journey",
        purpose="Equal total influence per journey",
    ),
    "G2": ExperimentSpec(
        name="G2",
        target_mode="direct",
        loss_function="MAE",
        weight_mode="pair",
        purpose="Isolate target choice",
    ),
    "G3": ExperimentSpec(
        name="G3",
        target_mode="change",
        loss_function="RMSE",
        weight_mode="pair",
        purpose="Isolate tail penalty",
    ),
}

# Read-only tuple view matching the exact contract table.
EXPERIMENTS: Mapping[str, tuple[str, str, str]] = MappingProxyType(
    {name: _REGISTRY[name].as_tuple() for name in EXPERIMENT_ORDER}
)

EXPERIMENT_SPECS: Mapping[str, ExperimentSpec] = MappingProxyType(_REGISTRY)


def get_experiment(
    experiment: str,
    *,
    target_mode: str | None = None,
    loss_function: str | None = None,
    weight_mode: str | None = None,
) -> ExperimentSpec:
    """Resolve a registered experiment and reject any mismatched overrides."""
    if not isinstance(experiment, str):
        raise ValueError(f"Experiment name must be a string, got {type(experiment).__name__}")
    key = experiment.strip()
    if key not in EXPERIMENT_SPECS:
        raise ValueError(
            f"Unknown experiment '{experiment}'. Closed registry contains: {list(EXPERIMENT_ORDER)}"
        )
    spec = EXPERIMENT_SPECS[key]
    mismatches: list[str] = []
    if target_mode is not None and target_mode != spec.target_mode:
        mismatches.append(f"target_mode={target_mode!r} (expected {spec.target_mode!r})")
    if loss_function is not None and loss_function != spec.loss_function:
        mismatches.append(f"loss_function={loss_function!r} (expected {spec.loss_function!r})")
    if weight_mode is not None and weight_mode != spec.weight_mode:
        mismatches.append(f"weight_mode={weight_mode!r} (expected {spec.weight_mode!r})")
    if mismatches:
        raise ValueError(
            f"Mismatched override(s) for closed experiment {key}: {', '.join(mismatches)}"
        )
    return spec


def list_experiments() -> tuple[ExperimentSpec, ...]:
    """Return all registered experiments in Stage 3C execution priority order."""
    return tuple(EXPERIMENT_SPECS[name] for name in EXPERIMENT_ORDER)

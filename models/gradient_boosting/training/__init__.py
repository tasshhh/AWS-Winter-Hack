"""CatBoost training and model publication for Fog Mode Stage 3C."""

from models.gradient_boosting.training.experiments import (
    CAT_FEATURES,
    CONTRACT_VERSION,
    DEFAULT_CPU_THREADS,
    DEFAULT_HYPERPARAMETERS,
    EXPERIMENTS,
    FEATURES,
    NUM_FEATURES,
    RELEASE_NAME,
    ExperimentSpec,
    get_experiment,
    list_experiments,
)


def __getattr__(name: str):
    if name == "train_one":
        from models.gradient_boosting.training.train import train_one

        return train_one
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CAT_FEATURES",
    "CONTRACT_VERSION",
    "DEFAULT_CPU_THREADS",
    "DEFAULT_HYPERPARAMETERS",
    "EXPERIMENTS",
    "FEATURES",
    "NUM_FEATURES",
    "RELEASE_NAME",
    "ExperimentSpec",
    "get_experiment",
    "list_experiments",
    "train_one",
]

"""Fog Mode H6 preliminary uncertainty estimation package.

Provides U0 (fixed Gaussian baseline) and U1 (duration-conditioned empirical
residual distributions) calibrated on historical residuals without altering
underlying point predictions.
"""

from models.uncertainty.models import (
    GaussianBaselineModel,
    EmpiricalDurationModel,
    BucketDistribution,
    load_calibrated_u1,
)

__all__ = [
    "GaussianBaselineModel",
    "EmpiricalDurationModel",
    "BucketDistribution",
    "load_calibrated_u1",
]

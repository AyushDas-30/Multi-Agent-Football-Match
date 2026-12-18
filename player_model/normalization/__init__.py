"""Positional percentile normalization and sample-size shrinkage (§7.5–7.6)."""

from player_model.normalization.percentiles import (
    DEFAULT_MIN_COHORT_SIZE,
    DEFAULT_SMOOTHING_K_MINUTES,
    ROLE_TO_GROUP,
    DerivedFeatureMetadata,
    compute_empirical_percentile,
    compute_sample_confidence,
    role_group_for,
    select_normalization_cohort,
    shrink_percentile_score,
)

__all__ = [
    "DEFAULT_MIN_COHORT_SIZE",
    "DEFAULT_SMOOTHING_K_MINUTES",
    "DerivedFeatureMetadata",
    "ROLE_TO_GROUP",
    "compute_empirical_percentile",
    "compute_sample_confidence",
    "role_group_for",
    "select_normalization_cohort",
    "shrink_percentile_score",
]

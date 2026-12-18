"""Competition/role-aware positional percentiles and empirical shrinkage (§7.5–7.6)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat
from simulation.player_state import PlayerRole

DEFAULT_SMOOTHING_K_MINUTES = 450.0
DEFAULT_MIN_COHORT_SIZE = 3

ROLE_TO_GROUP: dict[PlayerRole, str] = {
    PlayerRole.GK: "GK",
    PlayerRole.CB: "DEF",
    PlayerRole.LB: "DEF",
    PlayerRole.RB: "DEF",
    PlayerRole.LWB: "DEF",
    PlayerRole.RWB: "DEF",
    PlayerRole.CDM: "MID",
    PlayerRole.CM: "MID",
    PlayerRole.CAM: "MID",
    PlayerRole.LM: "MID",
    PlayerRole.RM: "MID",
    PlayerRole.LW: "FWD",
    PlayerRole.RW: "FWD",
    PlayerRole.CF: "FWD",
    PlayerRole.ST: "FWD",
}


class DerivedFeatureMetadata(BaseModel):
    """Per-attribute provenance, units, shrinkage confidence, and proxy flags (§7.6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    inputs: tuple[str, ...]
    units: str
    mapping_version: str = "1.0.0"
    is_proxy: bool = False
    raw_value: FiniteFloat | None = None
    percentile: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    sample_confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    shrunk_score: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    cohort_key: str
    cohort_size: int = Field(ge=0)
    missing_context: tuple[str, ...] = ()


def role_group_for(role: PlayerRole) -> str:
    """Group tactical PlayerRole into positional comparison buckets (GK/DEF/MID/FWD)."""
    return ROLE_TO_GROUP[role]


def compute_sample_confidence(
    sample_size: float,
    smoothing_k: float = DEFAULT_SMOOTHING_K_MINUTES,
) -> float:
    """Compute bounded empirical confidence n / (n + k) in [0, 1] (§7.6)."""
    if sample_size <= 0.0:
        return 0.0
    if smoothing_k <= 0.0:
        raise ValueError("smoothing_k must be positive.")
    return sample_size / (sample_size + smoothing_k)


def shrink_percentile_score(
    percentile: float,
    sample_size: float,
    smoothing_k: float = DEFAULT_SMOOTHING_K_MINUTES,
) -> float:
    """Apply §7.6 shrinkage formula 0.5 + n/(n+k) * (p - 0.5)."""
    confidence = compute_sample_confidence(sample_size, smoothing_k)
    shrunk = 0.5 + confidence * (percentile - 0.5)
    return max(0.0, min(1.0, shrunk))


def compute_empirical_percentile(
    value: float,
    cohort_values: Sequence[float],
) -> float:
    """Compute tie-aware empirical percentile p in [0, 1] over cohort_values."""
    n = len(cohort_values)
    if n <= 1:
        return 0.5
    below = sum(1 for item in cohort_values if item < value)
    equal = sum(1 for item in cohort_values if item == value)
    rank = below + 0.5 * max(0, equal - 1)
    return max(0.0, min(1.0, rank / float(n - 1)))


def select_normalization_cohort(
    competition: str,
    role: PlayerRole,
    metric_name: str,
    grouped_values: dict[tuple[str, str, str], list[float]],
    global_values: dict[tuple[str, str], list[float]],
    *,
    min_cohort_size: int = DEFAULT_MIN_COHORT_SIZE,
) -> tuple[list[float], str, tuple[str, ...]]:
    """Select (competition, role_group) cohort or record explicit fallback context."""
    group = role_group_for(role)
    role_vals = grouped_values.get((competition, group, metric_name), [])
    if len(role_vals) >= min_cohort_size:
        return role_vals, f"{competition}:{group}", ()

    comp_vals = global_values.get((competition, metric_name), [])
    if comp_vals:
        return (
            comp_vals,
            f"{competition}:ALL",
            (f"small_{group}_cohort_fallback_to_competition",),
        )
    return [], f"{competition}:{group}", ("missing_cohort_values",)

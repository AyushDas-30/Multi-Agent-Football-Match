"""Pre-profile dataset coverage, required-field, and fixture-label validation (§6.2, §8)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from player_model.ingestion.schemas import IngestedDatasetBundle, IngestedMatchRecord
from simulation.player_state import PlayerRole


class DatasetValidationReport(BaseModel):
    """Structured validation outcome required before profile generation or MVP use."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    matches_checked: int = Field(ge=0)
    players_validated: int = Field(ge=0)
    events_validated: int = Field(ge=0)


def _check_team_xi(
    match_id: str,
    side_label: str,
    team_id: str,
    lineup_ids: tuple[str, ...],
    roles_by_key: dict[tuple[str, str], PlayerRole],
    errors: list[str],
) -> None:
    if len(set(lineup_ids)) != 11:
        errors.append(
            f"Match {match_id} {side_label} starting XI must have 11 distinct players, "
            f"got {len(set(lineup_ids))}."
        )
        return
    gk_count = sum(
        1 for pid in lineup_ids if roles_by_key.get((pid, team_id)) == PlayerRole.GK
    )
    if gk_count < 1:
        errors.append(
            f"Match {match_id} {side_label} starting XI is missing a designated GK."
        )


def _check_match_coverage(
    match: IngestedMatchRecord,
    roles_by_key: dict[tuple[str, str], PlayerRole],
    errors: list[str],
) -> None:
    if match.home_team_id == match.away_team_id:
        errors.append(f"Match {match.match_id} has identical home and away team_id.")
    _check_team_xi(
        match.match_id,
        "home",
        match.home_team_id,
        match.home_starting_xi,
        roles_by_key,
        errors,
    )
    _check_team_xi(
        match.match_id,
        "away",
        match.away_team_id,
        match.away_starting_xi,
        roles_by_key,
        errors,
    )


def validate_ingested_dataset(
    bundle: IngestedDatasetBundle,
    *,
    require_real_data: bool = True,
) -> DatasetValidationReport:
    """Validate §6.2 two-XI + GK coverage, §6.3 provenance, and §8 required fields."""
    errors: list[str] = []
    warnings: list[str] = []

    if require_real_data and bundle.provenance.is_synthetic_test_fixture:
        errors.append(
            "Synthetic test fixtures cannot satisfy real-data MVP acceptance (§6.2)."
        )
    if not bundle.matches:
        errors.append("Dataset contains zero matches.")

    identity_keys = {(rec.player_id, rec.team_id) for rec in bundle.identities}
    roles_by_key = {(rec.player_id, rec.team_id): rec.canonical_role for rec in bundle.identities}
    for match in bundle.matches:
        _check_match_coverage(match, roles_by_key, errors)

    for stat in bundle.season_stats:
        key = (stat.player_id, stat.team_id)
        if key not in identity_keys:
            errors.append(f"Season stats for {key} lack a matching PlayerIdentityRecord.")
        if stat.passes_completed is not None and stat.passes_attempted is not None:
            if stat.passes_completed > stat.passes_attempted:
                errors.append(f"Completed passes exceed attempted passes for {key}.")
        if stat.xa is None:
            warnings.append(f"Optional field xa unavailable for player {stat.player_id}.")

    if not bundle.provenance.known_coverage_limitations:
        warnings.append("Provenance does not list known_coverage_limitations.")

    unique_warnings = tuple(dict.fromkeys(warnings))
    return DatasetValidationReport(
        valid=len(errors) == 0,
        errors=tuple(errors),
        warnings=unique_warnings,
        matches_checked=len(bundle.matches),
        players_validated=len(bundle.identities),
        events_validated=len(bundle.events),
    )

"""Tests for Step 14 season-specific player profile generation, shrinkage, and leakage isolation (§7–§8)."""

from __future__ import annotations

from pathlib import Path

import pytest

from player_model.features.per90 import split_bundle_by_matches
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.normalization.percentiles import (
    compute_empirical_percentile,
    compute_sample_confidence,
    shrink_percentile_score,
)
from player_model.profiles.__main__ import main
from player_model.profiles.generator import generate_player_profiles
from player_model.profiles.schemas import ProfileGenerationConfig
from player_model.profiles.storage import (
    load_player_profiles,
    save_player_profiles,
    select_player_profile,
)
from simulation.player_state import PlayerRole


def _role_list() -> list[tuple[str, PlayerRole]]:
    return [
        ("Goalkeeper", PlayerRole.GK),
        ("Right Back", PlayerRole.RB),
        ("Right Center Back", PlayerRole.CB),
        ("Left Center Back", PlayerRole.CB),
        ("Left Back", PlayerRole.LB),
        ("Center Defensive Midfield", PlayerRole.CDM),
        ("Right Center Midfield", PlayerRole.CM),
        ("Left Center Midfield", PlayerRole.CM),
        ("Right Wing", PlayerRole.RW),
        ("Left Wing", PlayerRole.LW),
        ("Center Forward", PlayerRole.ST),
    ]


def _make_two_match_bundle(*, synthetic_label: bool = True) -> IngestedDatasetBundle:
    provenance = DataProvenance(
        provider="synthetic_test" if synthetic_label else "test_real_mock",
        source_url_or_id="test://fixture",
        retrieval_date="2026-12-18",
        competition="Test League",
        season="2025/26",
        data_version="v1",
        license_reference="Test-only",
        known_coverage_limitations=("No optical tracking",),
        is_synthetic_test_fixture=synthetic_label,
    )
    roles = _role_list()
    identities: list[PlayerIdentityRecord] = []
    home_xi: list[str] = []
    away_xi: list[str] = []
    for team_id, team_name, xi in (("h1", "Home", home_xi), ("a1", "Away", away_xi)):
        for idx, (pos_name, role) in enumerate(roles):
            pid = f"{team_id}_{idx:02d}"
            xi.append(pid)
            identities.append(
                PlayerIdentityRecord(
                    player_id=pid,
                    player_name=f"{team_name} {role.value.upper()} {idx}",
                    team_id=team_id,
                    team_name=team_name,
                    competition="Test League",
                    season="2025/26",
                    primary_position=pos_name,
                    canonical_role=role,
                )
            )

    matches = (
        IngestedMatchRecord(
            match_id="m1",
            competition="Test League",
            season="2025/26",
            home_team_id="h1",
            home_team_name="Home",
            away_team_id="a1",
            away_team_name="Away",
            home_starting_xi=tuple(home_xi),
            away_starting_xi=tuple(away_xi),
            duration_seconds=5400.0,
            event_count=6,
        ),
        IngestedMatchRecord(
            match_id="m2",
            competition="Test League",
            season="2025/26",
            home_team_id="h1",
            home_team_name="Home",
            away_team_id="a1",
            away_team_name="Away",
            home_starting_xi=tuple(home_xi),
            away_starting_xi=tuple(away_xi),
            duration_seconds=5400.0,
            event_count=4,
        ),
    )

    events: list[IngestedEventRecord] = [
        # m1 events: CB (h1_02) progressive passes vs FWD (h1_10) higher volume, zero shots for GK.
        IngestedEventRecord(
            event_id="e1",
            match_id="m1",
            period=1,
            timestamp_seconds=120.0,
            player_id="h1_02",
            team_id="h1",
            event_type="Pass",
            start_x_m=30.0,
            start_y_m=34.0,
            end_x_m=55.0,
            end_y_m=34.0,
            outcome="complete",
        ),
        IngestedEventRecord(
            event_id="e2",
            match_id="m1",
            period=1,
            timestamp_seconds=200.0,
            player_id="h1_10",
            team_id="h1",
            event_type="Shot",
            start_x_m=92.0,
            start_y_m=34.0,
            end_x_m=105.0,
            end_y_m=34.0,
            shot_outcome="Saved",
            xg=0.25,
        ),
        # m2 events: held-out hat-trick by h1_10 that must NOT leak into train m1 split.
        IngestedEventRecord(
            event_id="e3",
            match_id="m2",
            period=1,
            timestamp_seconds=100.0,
            player_id="h1_10",
            team_id="h1",
            event_type="Shot",
            start_x_m=96.0,
            start_y_m=34.0,
            end_x_m=105.0,
            end_y_m=34.0,
            shot_outcome="Goal",
            xg=0.60,
        ),
        IngestedEventRecord(
            event_id="e4",
            match_id="m2",
            period=2,
            timestamp_seconds=3100.0,
            player_id="h1_10",
            team_id="h1",
            event_type="Shot",
            start_x_m=97.0,
            start_y_m=34.0,
            end_x_m=105.0,
            end_y_m=34.0,
            shot_outcome="Goal",
            xg=0.65,
        ),
    ]

    season_stats: list[RawSeasonStatsRecord] = []
    for ident in identities:
        is_cb = ident.player_id == "h1_02"
        is_st = ident.player_id == "h1_10"
        is_fwd = ident.canonical_role in {PlayerRole.LW, PlayerRole.RW, PlayerRole.ST}
        season_stats.append(
            RawSeasonStatsRecord(
                player_id=ident.player_id,
                team_id=ident.team_id,
                competition="Test League",
                season="2025/26",
                minutes_played=180.0 if not ident.player_id.endswith("01") else 90.0,
                appearances=2,
                starts=2,
                goals=2 if is_st else (1 if is_fwd else 0),
                shots=3 if is_st else (2 if is_fwd else 0),
                shots_on_target=3 if is_st else (1 if is_fwd else 0),
                xg=1.50 if is_st else (0.35 if is_fwd else 0.0),
                xa=None,
                passes_attempted=20 if is_cb else (10 if ident.canonical_role != PlayerRole.GK else 5),
                passes_completed=18 if is_cb else (8 if ident.canonical_role != PlayerRole.GK else 4),
                progressive_passes=6 if is_cb else 2,
                key_passes=2 if is_st else 0,
                crosses=1 if ident.canonical_role in {PlayerRole.LW, PlayerRole.RW} else 0,
                dribbles_attempted=4 if ident.canonical_role == PlayerRole.RW else 0,
                dribbles_completed=3 if ident.canonical_role == PlayerRole.RW else 0,
                tackles=4 if ident.canonical_role == PlayerRole.CB else 1,
                interceptions=3 if ident.canonical_role == PlayerRole.CB else 1,
                pressures=12,
                defensive_actions=8 if ident.canonical_role == PlayerRole.CB else 2,
                fouls_committed=1,
            )
        )
    return IngestedDatasetBundle(
        provenance=provenance,
        matches=matches,
        identities=tuple(identities),
        season_stats=tuple(season_stats),
        events=tuple(events),
    )


def test_empirical_percentile_and_shrinkage_sample_size_handling() -> None:
    assert compute_empirical_percentile(20.0, [10.0, 20.0, 30.0]) == 0.5
    assert compute_empirical_percentile(30.0, [10.0, 20.0, 30.0]) == 1.0
    assert compute_sample_confidence(0.0, 450.0) == 0.0
    assert abs(compute_sample_confidence(150.0, 450.0) - 0.25) < 1e-9
    low_min = shrink_percentile_score(0.95, 150.0, 450.0)
    high_min = shrink_percentile_score(0.95, 2500.0, 450.0)
    assert 0.5 < low_min < high_min < 0.95


def test_positional_normalization_and_omitted_dependent_ratings() -> None:
    bundle = _make_two_match_bundle(synthetic_label=True)
    with pytest.raises(ValueError, match="Synthetic test fixtures"):
        generate_player_profiles(bundle, require_real_data=True)

    cohort = generate_player_profiles(
        bundle,
        config=ProfileGenerationConfig(smoothing_k_minutes=450.0, min_cohort_size=3),
        require_real_data=False,
    )
    assert len(cohort.profiles) == 22

    cb = select_player_profile(cohort, "h1_02")
    st = select_player_profile(cohort, "h1_10")

    # CB has 0 shots so finishing must stay omitted (None) rather than fabricated; physical pace stays None.
    assert cb.technical["finishing"] is None
    assert cb.physical["pace"] is None
    assert "stamina_proxy" in cb.data_quality.proxy_fields
    assert cb.derived_features["stamina_proxy"].is_proxy is True
    assert cb.derived_features["passing"].cohort_key == "Test League:DEF"
    assert st.derived_features["finishing"].cohort_key == "Test League:FWD"
    assert st.technical["finishing"] is not None
    # Role defaults stay separated cleanly from sourced physical ratings.
    assert cb.role_policy_defaults["strength"] > st.role_policy_defaults["strength"]

    # Explicit small-cohort fallback labels missing positional context cleanly.
    fallback_cohort = generate_player_profiles(
        bundle,
        config=ProfileGenerationConfig(smoothing_k_minutes=450.0, min_cohort_size=10),
        require_real_data=False,
    )
    st_fb = select_player_profile(fallback_cohort, "h1_10")
    assert st_fb.derived_features["finishing"].cohort_key == "Test League:ALL"
    assert "small_FWD_cohort_fallback_to_competition" in st_fb.data_quality.missing_context


def test_split_bundle_prevents_held_out_match_leakage() -> None:
    full_bundle = _make_two_match_bundle(synthetic_label=True)
    train_bundle, held_out_bundle = split_bundle_by_matches(full_bundle, held_out_match_ids=["m2"])

    assert len(train_bundle.matches) == 1
    assert len(held_out_bundle.matches) == 1

    train_cohort = generate_player_profiles(train_bundle, require_real_data=False)
    train_st = select_player_profile(train_cohort, "h1_10")
    assert train_st.raw_statistics.goals == 0
    assert train_st.raw_statistics.shots == 1
    assert abs((train_st.raw_statistics.xg or 0.0) - 0.25) < 1e-6


def test_profile_storage_cli_and_bundesliga_real_profiles(tmp_path: Path, capsys) -> None:
    bundle = _make_two_match_bundle(synthetic_label=True)
    cohort = generate_player_profiles(bundle, require_real_data=False)

    saved = save_player_profiles(cohort, tmp_path / "profiles")
    reloaded = load_player_profiles(saved)
    assert reloaded == cohort
    assert (tmp_path / "profiles" / "cohort_index.json").exists()
    with pytest.raises(KeyError):
        select_player_profile(reloaded, "nonexistent_player")

    real_profiles_path = Path("data/profiles/statsbomb_9_281/profiles.json.gz")
    if real_profiles_path.exists():
        real_cohort = load_player_profiles(real_profiles_path)
        wirtz = select_player_profile(real_cohort, "40724")
        assert wirtz.player_name == "Florian Wirtz"
        assert wirtz.source_references.is_synthetic_test_fixture is False
        assert wirtz.physical["pace"] is None

        exit_code = main(
            ["--out-dir", "data/profiles/statsbomb_9_281", "--inspect", "40724"]
        )
        assert exit_code == 0
        assert "Florian Wirtz" in capsys.readouterr().out

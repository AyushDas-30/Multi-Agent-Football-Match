"""Season-specific PlayerProfile generation from validated ingested datasets (§7–§8)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from player_model.features.per90 import PlayerFeatureRow, compute_player_feature_row
from player_model.ingestion.schemas import (
    IngestedDatasetBundle,
    IngestedEventRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.normalization.percentiles import (
    DerivedFeatureMetadata,
    compute_empirical_percentile,
    compute_sample_confidence,
    role_group_for,
    select_normalization_cohort,
    shrink_percentile_score,
)
from player_model.profiles.evidence import build_profile_with_evidence
from player_model.profiles.schemas import (
    PlayerProfile,
    PlayerProfileCohort,
    ProfileDataQuality,
    ProfileGenerationConfig,
)
from player_model.validation.coverage import validate_ingested_dataset


@dataclass(frozen=True)
class _AttributeSpec:
    section: str
    name: str
    metrics: tuple[str, ...]
    units: str
    is_proxy: bool = False
    missing_context: tuple[str, ...] = ()


_ATTRIBUTE_SPECS: tuple[_AttributeSpec, ...] = (
    # Technical attributes (§7.1)
    _AttributeSpec("technical", "passing", ("passes_per90", "pass_completion_rate"), "per90+ratio"),
    _AttributeSpec("technical", "playmaking", ("key_passes_per90", "progressive_passes_per90"), "per90"),
    _AttributeSpec("technical", "dribbling", ("dribbles_completed_per90", "dribble_success_rate"), "per90+ratio"),
    _AttributeSpec("technical", "finishing", ("goals_per90", "shot_accuracy", "xg_per_shot"), "per90+ratio"),
    _AttributeSpec("technical", "crossing", ("crosses_per90",), "per90"),
    _AttributeSpec("technical", "tackling", ("tackles_per90",), "per90"),
    _AttributeSpec("technical", "interception", ("interceptions_per90",), "per90"),
    # Physical proxies only; true sprint/strength unavailable without optical tracking (§7.2)
    _AttributeSpec(
        "physical",
        "stamina_proxy",
        ("minutes_per_appearance",),
        "minutes_per_appearance",
        is_proxy=True,
        missing_context=("no_optical_tracking_velocity_or_distance",),
    ),
    # Tactical attributes (§7.3)
    _AttributeSpec("tactical", "pressing_tendency", ("pressures_per90",), "per90"),
    _AttributeSpec("tactical", "defensive_awareness", ("defensive_actions_per90", "interceptions_per90"), "per90"),
    _AttributeSpec("tactical", "progression_involvement", ("progressive_passes_per90", "passes_per90"), "per90"),
    # Behavioural fingerprint (§7.4)
    _AttributeSpec("behaviour", "dribble_tendency", ("dribbles_attempted_per90",), "per90"),
    _AttributeSpec("behaviour", "forward_pass_tendency", ("forward_pass_rate",), "ratio"),
    _AttributeSpec("behaviour", "safe_pass_tendency", ("safe_pass_rate",), "ratio"),
    _AttributeSpec("behaviour", "shooting_tendency", ("shooting_tendency_raw",), "ratio"),
    _AttributeSpec("behaviour", "crossing_tendency", ("crossing_share",), "ratio"),
    _AttributeSpec("behaviour", "risk_preference", ("pressure_pass_rate", "forward_pass_rate"), "ratio"),
    _AttributeSpec("behaviour", "defensive_aggression", ("fouls_per90", "tackles_per90"), "per90"),
    _AttributeSpec("behaviour", "ball_retention_tendency", ("pass_completion_rate", "safe_pass_rate"), "ratio"),
)

# Role policy defaults kept strictly separate from sourced player values (§8 line 748).
_ROLE_POLICY_DEFAULTS: dict[str, dict[str, float]] = {
    "GK": {"pace": 0.45, "acceleration": 0.48, "stamina": 0.65, "strength": 0.72, "jumping": 0.80},
    "DEF": {"pace": 0.68, "acceleration": 0.66, "stamina": 0.74, "strength": 0.76, "jumping": 0.74},
    "MID": {"pace": 0.68, "acceleration": 0.70, "stamina": 0.80, "strength": 0.64, "jumping": 0.60},
    "FWD": {"pace": 0.78, "acceleration": 0.78, "stamina": 0.72, "strength": 0.64, "jumping": 0.64},
}


def _metric_value(row: PlayerFeatureRow, metric: str) -> float | None:
    if metric == "minutes_per_appearance":
        if row.appearances <= 0 or row.minutes_played <= 0.0:
            return None
        return row.minutes_played / float(row.appearances)
    return getattr(row, metric)


def _collect_cohort_distributions(
    entries: list[tuple[PlayerIdentityRecord, PlayerFeatureRow]],
) -> tuple[dict[tuple[str, str, str], list[float]], dict[tuple[str, str], list[float]]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    overall: dict[tuple[str, str], list[float]] = defaultdict(list)
    tracked_metrics = tuple(dict.fromkeys(m for spec in _ATTRIBUTE_SPECS for m in spec.metrics))
    for identity, row in entries:
        group = role_group_for(identity.canonical_role)
        for metric in tracked_metrics:
            val = _metric_value(row, metric)
            if val is not None:
                grouped[(identity.competition, group, metric)].append(val)
                overall[(identity.competition, metric)].append(val)
    return grouped, overall


def _build_missing_meta(
    spec: _AttributeSpec,
    identity: PlayerIdentityRecord,
    confidence: float,
    missing: tuple[str, ...],
    config: ProfileGenerationConfig,
) -> DerivedFeatureMetadata:
    return DerivedFeatureMetadata(
        inputs=spec.metrics,
        units=spec.units,
        mapping_version=config.transformation_version,
        is_proxy=spec.is_proxy,
        raw_value=None,
        percentile=None,
        sample_confidence=confidence,
        shrunk_score=None,
        cohort_key=f"{identity.competition}:{role_group_for(identity.canonical_role)}",
        cohort_size=0,
        missing_context=spec.missing_context + tuple(f"missing:{m}" for m in missing),
    )


def _evaluate_attribute(
    spec: _AttributeSpec,
    identity: PlayerIdentityRecord,
    row: PlayerFeatureRow,
    grouped: dict[tuple[str, str, str], list[float]],
    overall: dict[tuple[str, str], list[float]],
    config: ProfileGenerationConfig,
) -> tuple[float | None, DerivedFeatureMetadata]:
    confidence = compute_sample_confidence(row.minutes_played, config.smoothing_k_minutes)
    raw_components = {m: _metric_value(row, m) for m in spec.metrics}
    missing = tuple(m for m, val in raw_components.items() if val is None)
    if missing:
        return None, _build_missing_meta(spec, identity, confidence, missing, config)

    percentiles: list[float] = []
    contexts: list[str] = list(spec.missing_context)
    cohort_sizes: list[int] = []
    cohort_label = f"{identity.competition}:{role_group_for(identity.canonical_role)}"
    for metric, raw_val in raw_components.items():
        assert raw_val is not None
        vals, cohort_label, fb_ctx = select_normalization_cohort(
            identity.competition,
            identity.canonical_role,
            metric,
            grouped,
            overall,
            min_cohort_size=config.min_cohort_size,
        )
        cohort_sizes.append(len(vals))
        contexts.extend(fb_ctx)
        percentiles.append(compute_empirical_percentile(raw_val, vals))

    mean_p = sum(percentiles) / len(percentiles)
    shrunk = shrink_percentile_score(mean_p, row.minutes_played, config.smoothing_k_minutes)
    meta = DerivedFeatureMetadata(
        inputs=spec.metrics,
        units=spec.units,
        mapping_version=config.transformation_version,
        is_proxy=spec.is_proxy,
        raw_value=raw_components[spec.metrics[0]],
        percentile=mean_p,
        sample_confidence=confidence,
        shrunk_score=shrunk,
        cohort_key=cohort_label,
        cohort_size=min(cohort_sizes) if cohort_sizes else 0,
        missing_context=tuple(dict.fromkeys(contexts)),
    )
    return shrunk, meta


def _build_single_profile(
    identity: PlayerIdentityRecord,
    raw_stats: RawSeasonStatsRecord,
    row: PlayerFeatureRow,
    bundle: IngestedDatasetBundle,
    grouped: dict[tuple[str, str, str], list[float]],
    overall: dict[tuple[str, str], list[float]],
    config: ProfileGenerationConfig,
) -> PlayerProfile:
    sections: dict[str, dict[str, float | None]] = {
        "technical": {},
        "physical": {"pace": None, "acceleration": None, "strength": None, "jumping": None},
        "tactical": {},
        "behaviour": {},
    }
    derived: dict[str, DerivedFeatureMetadata] = {}
    proxy_fields: list[str] = []
    missing_context: list[str] = list(bundle.provenance.known_coverage_limitations)

    for spec in _ATTRIBUTE_SPECS:
        score, meta = _evaluate_attribute(spec, identity, row, grouped, overall, config)
        sections[spec.section][spec.name] = score
        derived[spec.name] = meta
        if spec.is_proxy and score is not None:
            proxy_fields.append(spec.name)
        missing_context.extend(meta.missing_context)

    flat_attributes = {
        name: float(val)
        for sec in ("technical", "physical", "tactical")
        for name, val in sections[sec].items()
        if val is not None
    }
    quality = ProfileDataQuality(
        sample_confidence=compute_sample_confidence(
            raw_stats.minutes_played, config.smoothing_k_minutes
        ),
        minutes_played=raw_stats.minutes_played,
        smoothing_k_minutes=config.smoothing_k_minutes,
        missing_fields=row.missing_fields,
        missing_context=tuple(dict.fromkeys(missing_context)),
        proxy_fields=tuple(proxy_fields),
        source_ids=(bundle.provenance.source_url_or_id, bundle.provenance.data_version),
        is_synthetic_test_fixture=bundle.provenance.is_synthetic_test_fixture,
    )
    role_defaults = dict(_ROLE_POLICY_DEFAULTS[role_group_for(identity.canonical_role)])
    return PlayerProfile(
        player_id=identity.player_id,
        player_name=identity.player_name,
        team_id=identity.team_id,
        team_name=identity.team_name,
        season=identity.season,
        competition=identity.competition,
        position=identity.canonical_role.value.upper(),
        canonical_role=identity.canonical_role,
        primary_position=identity.primary_position,
        minutes_played=raw_stats.minutes_played,
        raw_statistics=raw_stats,
        feature_row=row,
        technical=sections["technical"],
        physical=sections["physical"],
        tactical=sections["tactical"],
        behaviour=sections["behaviour"],
        attributes=flat_attributes,
        derived_features=derived,
        role_policy_defaults=role_defaults,
        data_quality=quality,
        source_references=bundle.provenance,
        transformation_version=config.transformation_version,
        profile_version=config.profile_version,
    )


def generate_player_profiles(
    bundle: IngestedDatasetBundle,
    *,
    config: ProfileGenerationConfig | None = None,
    historical_profiles: Sequence[PlayerProfile] = (),
    require_real_data: bool = True,
) -> PlayerProfileCohort:
    """Validate ingested dataset and build season-specific profiles without leakage (§7–§8)."""
    report = validate_ingested_dataset(bundle, require_real_data=require_real_data)
    if not report.valid:
        joined = "; ".join(report.errors)
        raise ValueError(f"Cannot generate profiles from invalid dataset: {joined}")

    active_config = config or ProfileGenerationConfig()
    events_by_player: dict[tuple[str, str], list[IngestedEventRecord]] = defaultdict(list)
    for ev in bundle.events:
        if ev.player_id is not None:
            events_by_player[(ev.player_id, ev.team_id)].append(ev)

    stats_by_key = {(s.player_id, s.team_id): s for s in bundle.season_stats}
    hist_by_player: dict[str, list[PlayerProfile]] = defaultdict(list)
    for hp in historical_profiles:
        hist_by_player[hp.player_id].append(hp)

    entries: list[tuple[PlayerIdentityRecord, PlayerFeatureRow, RawSeasonStatsRecord]] = []
    for identity in bundle.identities:
        key = (identity.player_id, identity.team_id)
        stat = stats_by_key.get(key)
        if stat is None:
            continue
        row = compute_player_feature_row(identity, stat, events_by_player[key])
        entries.append((identity, row, stat))

    grouped, overall = _collect_cohort_distributions([(i, r) for i, r, _ in entries])
    profiles = tuple(
        build_profile_with_evidence(
            _build_single_profile(identity, stat, row, bundle, grouped, overall, active_config),
            historical_profiles=hist_by_player.get(identity.player_id, ()),
            config=active_config,
        )
        for identity, row, stat in entries
    )
    return PlayerProfileCohort(
        competition=bundle.provenance.competition,
        season=bundle.provenance.season,
        config=active_config,
        source_references=bundle.provenance,
        profiles=profiles,
    )

"""Evidence blending and category provenance for season-specific player profiles (Step 29)."""

from __future__ import annotations

from collections.abc import Sequence

from player_model.normalization.percentiles import role_group_for
from player_model.profiles.schemas import (
    PlayerProfile,
    ProfileGenerationConfig,
    RatingCategoryEvidence,
    RatingCategoryName,
    RatingSourceKind,
)
from simulation.player_state import PlayerRole


def _mean_present(values: Sequence[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _extract_category_raw_scores(profile: PlayerProfile) -> dict[RatingCategoryName, float | None]:
    defensive_score = _mean_present(
        [
            profile.technical.get("tackling"),
            profile.technical.get("interception"),
            profile.tactical.get("defensive_awareness"),
            profile.tactical.get("pressing_tendency"),
        ]
    )
    mental_score = _mean_present(
        [
            profile.tactical.get("defensive_awareness"),
            profile.behaviour.get("ball_retention_tendency"),
            profile.tactical.get("progression_involvement"),
        ]
    )
    technical_score = _mean_present(
        [
            profile.technical.get("passing"),
            profile.technical.get("playmaking"),
            profile.technical.get("dribbling"),
            profile.technical.get("finishing"),
            profile.technical.get("crossing"),
        ]
    )
    physical_score = _mean_present(
        [
            profile.physical.get("stamina_proxy"),
            profile.physical.get("pace"),
            profile.physical.get("acceleration"),
            profile.physical.get("strength"),
            profile.physical.get("jumping"),
        ]
    )
    behavioural_score = _mean_present(list(profile.behaviour.values()))
    gk_score = _mean_present(list(profile.goalkeeping.values())) if profile.goalkeeping else None
    return {
        "physical": physical_score,
        "technical": technical_score,
        "defensive": defensive_score,
        "mental": mental_score,
        "goalkeeping": gk_score,
        "behavioural": behavioural_score,
    }


def blend_evidence_rating(
    category: RatingCategoryName,
    *,
    current_score: float | None,
    current_minutes: float,
    historical_score: float | None,
    historical_minutes: float,
    positional_prior: float | None,
    smoothing_k_minutes: float,
    historical_decay: float,
    force_proxy: bool = False,
    notes: tuple[str, ...] = (),
) -> RatingCategoryEvidence:
    """Blend current, historical, and positional-prior evidence with explicit provenance."""
    if current_score is None and historical_score is None and positional_prior is None:
        return RatingCategoryEvidence(
            category=category,
            rating=None,
            source="missing",
            confidence=0.0,
            is_estimate=False,
            notes=notes or ("no_source_data",),
        )

    w_curr = max(0.0, float(current_minutes)) if current_score is not None else 0.0
    w_hist = (
        max(0.0, float(historical_minutes)) * float(historical_decay)
        if historical_score is not None
        else 0.0
    )
    w_prior = float(smoothing_k_minutes) if positional_prior is not None else 0.0
    total = w_curr + w_hist + w_prior
    if total <= 0.0:
        return RatingCategoryEvidence(
            category=category,
            rating=None,
            source="missing",
            confidence=0.0,
            is_estimate=False,
            notes=notes,
        )

    blended = (
        w_curr * (current_score or 0.0)
        + w_hist * (historical_score or 0.0)
        + w_prior * (positional_prior or 0.0)
    ) / total
    blended = max(0.0, min(1.0, round(blended, 4)))
    curr_frac = w_curr / total
    hist_frac = w_hist / total
    prior_frac = w_prior / total
    confidence = max(0.0, min(1.0, round((w_curr + w_hist) / total, 4)))

    source: RatingSourceKind
    is_estimate: bool
    if force_proxy:
        source = "proxy" if (w_curr > 0.0 or w_hist > 0.0) else "role_default"
        is_estimate = True
    elif w_curr == 0.0 and w_hist == 0.0:
        source = "positional_prior"
        is_estimate = True
    elif w_hist > 0.0 and curr_frac < 0.70:
        source = "historical_blend"
        is_estimate = True
    elif curr_frac >= 0.65:
        source = "observed"
        is_estimate = False
    else:
        source = "positional_prior"
        is_estimate = True

    return RatingCategoryEvidence(
        category=category,
        rating=blended,
        source=source,
        confidence=confidence,
        is_estimate=is_estimate,
        current_weight=round(curr_frac, 4),
        historical_weight=round(hist_frac, 4),
        prior_weight=round(prior_frac, 4),
        notes=notes,
    )


def _historical_weighted_average(
    profiles: Sequence[PlayerProfile],
) -> tuple[dict[RatingCategoryName, float | None], float]:
    if not profiles:
        empty: dict[RatingCategoryName, float | None] = {
            "physical": None,
            "technical": None,
            "defensive": None,
            "mental": None,
            "goalkeeping": None,
            "behavioural": None,
        }
        return empty, 0.0
    total_minutes = sum(max(0.0, float(p.minutes_played)) for p in profiles)
    out: dict[RatingCategoryName, float | None] = {}
    categories: tuple[RatingCategoryName, ...] = (
        "physical",
        "technical",
        "defensive",
        "mental",
        "goalkeeping",
        "behavioural",
    )
    for cat in categories:
        num = 0.0
        den = 0.0
        for prof in profiles:
            score = _extract_category_raw_scores(prof)[cat]
            mins = max(0.0, float(prof.minutes_played))
            if score is not None and mins > 0.0:
                num += score * mins
                den += mins
        out[cat] = (num / den) if den > 0.0 else None
    return out, total_minutes


def build_profile_with_evidence(
    profile: PlayerProfile,
    *,
    historical_profiles: Sequence[PlayerProfile] = (),
    positional_averages: dict[str, float] | None = None,
    config: ProfileGenerationConfig | None = None,
) -> PlayerProfile:
    """Attach six-category ratings, evidence provenance, and estimate flags to a PlayerProfile."""
    cfg = config or ProfileGenerationConfig()
    curr_scores = _extract_category_raw_scores(profile)
    hist_scores, hist_minutes = _historical_weighted_average(historical_profiles)
    pos_avgs = positional_averages or {}
    prior_default = float(cfg.positional_prior_score)
    is_gk = profile.canonical_role == PlayerRole.GK

    defensive_map = {
        "tackling": (
            profile.technical.get("tackling")
            if profile.technical.get("tackling") is not None
            else profile.defensive.get("tackling")
        ),
        "interception": (
            profile.technical.get("interception")
            if profile.technical.get("interception") is not None
            else profile.defensive.get("interception")
        ),
        "defensive_awareness": (
            profile.tactical.get("defensive_awareness")
            if profile.tactical.get("defensive_awareness") is not None
            else profile.defensive.get("defensive_awareness")
        ),
        "pressing_tendency": (
            profile.tactical.get("pressing_tendency")
            if profile.tactical.get("pressing_tendency") is not None
            else profile.defensive.get("pressing_tendency")
        ),
    }
    mental_map = {
        "defensive_awareness": profile.tactical.get("defensive_awareness"),
        "ball_retention": profile.behaviour.get("ball_retention_tendency"),
        "progression_vision": profile.tactical.get("progression_involvement"),
    }
    gk_map = (
        dict(profile.goalkeeping)
        if profile.goalkeeping
        else ({"shot_stopping": None, "claiming": None, "distribution": None} if is_gk else {})
    )

    role_group = role_group_for(profile.canonical_role)
    physical_default = _mean_present(list(profile.role_policy_defaults.values())) or prior_default
    ev_physical = blend_evidence_rating(
        "physical",
        current_score=curr_scores["physical"],
        current_minutes=profile.minutes_played,
        historical_score=hist_scores["physical"],
        historical_minutes=hist_minutes,
        positional_prior=pos_avgs.get("physical", physical_default),
        smoothing_k_minutes=cfg.smoothing_k_minutes,
        historical_decay=cfg.historical_decay,
        force_proxy=True,
        notes=("no_optical_tracking_velocity_or_distance", f"role_group:{role_group}"),
    )
    ev_technical = blend_evidence_rating(
        "technical",
        current_score=curr_scores["technical"],
        current_minutes=profile.minutes_played,
        historical_score=hist_scores["technical"],
        historical_minutes=hist_minutes,
        positional_prior=pos_avgs.get("technical", prior_default),
        smoothing_k_minutes=cfg.smoothing_k_minutes,
        historical_decay=cfg.historical_decay,
        notes=("historical_evidence_used",) if hist_scores["technical"] is not None else (),
    )
    ev_defensive = blend_evidence_rating(
        "defensive",
        current_score=curr_scores["defensive"],
        current_minutes=profile.minutes_played,
        historical_score=hist_scores["defensive"],
        historical_minutes=hist_minutes,
        positional_prior=pos_avgs.get("defensive", prior_default),
        smoothing_k_minutes=cfg.smoothing_k_minutes,
        historical_decay=cfg.historical_decay,
        notes=("historical_evidence_used",) if hist_scores["defensive"] is not None else (),
    )
    ev_mental = blend_evidence_rating(
        "mental",
        current_score=curr_scores["mental"],
        current_minutes=profile.minutes_played,
        historical_score=hist_scores["mental"],
        historical_minutes=hist_minutes,
        positional_prior=pos_avgs.get("mental", prior_default),
        smoothing_k_minutes=cfg.smoothing_k_minutes,
        historical_decay=cfg.historical_decay,
        force_proxy=True,
        notes=("derived_from_tactical_and_retention_events",),
    )
    ev_gk = blend_evidence_rating(
        "goalkeeping",
        current_score=curr_scores["goalkeeping"],
        current_minutes=profile.minutes_played if is_gk else 0.0,
        historical_score=hist_scores["goalkeeping"],
        historical_minutes=hist_minutes if is_gk else 0.0,
        positional_prior=pos_avgs.get("goalkeeping", prior_default) if is_gk else None,
        smoothing_k_minutes=cfg.smoothing_k_minutes,
        historical_decay=cfg.historical_decay,
        force_proxy=is_gk,
        notes=("no_gk_psxg_save_feed",) if is_gk else ("outfield_player",),
    )
    ev_behavioural = blend_evidence_rating(
        "behavioural",
        current_score=curr_scores["behavioural"],
        current_minutes=profile.minutes_played,
        historical_score=hist_scores["behavioural"],
        historical_minutes=hist_minutes,
        positional_prior=pos_avgs.get("behavioural", prior_default),
        smoothing_k_minutes=cfg.smoothing_k_minutes,
        historical_decay=cfg.historical_decay,
        notes=("historical_evidence_used",) if hist_scores["behavioural"] is not None else (),
    )
    evidence_map: dict[str, RatingCategoryEvidence] = {
        "physical": ev_physical,
        "technical": ev_technical,
        "defensive": ev_defensive,
        "mental": ev_mental,
        "goalkeeping": ev_gk,
        "behavioural": ev_behavioural,
    }
    non_proxy_estimated = any(
        evidence_map[name].is_estimate for name in ("technical", "defensive", "behavioural")
    )
    is_estimated = non_proxy_estimated or profile.data_quality.sample_confidence < 0.70

    return profile.model_copy(
        update={
            "defensive": defensive_map,
            "mental": mental_map,
            "goalkeeping": gk_map,
            "rating_evidence": evidence_map,
            "is_estimated_profile": is_estimated,
        }
    )

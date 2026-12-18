"""Extract contextual decision examples and behavioural fingerprints from events (§6.1C, §7.4, §11.3)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import math

from player_model.behaviour.schemas import (
    BehaviouralActionLabel,
    BehaviouralConfig,
    BehaviouralDataset,
    CoarseDecisionClass,
    ContextualBehaviourExample,
    PassDirectionBin,
    PassLengthBin,
    PitchZone,
    PlayerBehaviouralProfile,
    RiskTier,
)
from player_model.ingestion.schemas import (
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
)
from player_model.normalization.percentiles import (
    compute_empirical_percentile,
    role_group_for,
    select_normalization_cohort,
    shrink_percentile_score,
)
from player_model.validation.coverage import validate_ingested_dataset
from simulation.coordinates import PITCH_LENGTH_METERS, PITCH_WIDTH_METERS, normalize_angle
from simulation.player_state import PlayerRole

_EVENT_TYPE_TO_LABEL: dict[str, BehaviouralActionLabel] = {
    "Pass": BehaviouralActionLabel.PASS,
    "Dribble": BehaviouralActionLabel.DRIBBLE,
    "Carry": BehaviouralActionLabel.CARRY,
    "Shot": BehaviouralActionLabel.SHOOT,
    "Clearance": BehaviouralActionLabel.CLEAR,
    "Pressure": BehaviouralActionLabel.PRESS,
    "Duel": BehaviouralActionLabel.TACKLE,
    "Interception": BehaviouralActionLabel.INTERCEPT,
    "Ball Recovery": BehaviouralActionLabel.RECOVERY,
    "Block": BehaviouralActionLabel.BLOCK,
    "Goal Keeper": BehaviouralActionLabel.GOALKEEPER,
    "Foul Committed": BehaviouralActionLabel.FOUL,
}

_LABEL_TO_COARSE: dict[BehaviouralActionLabel, CoarseDecisionClass] = {
    BehaviouralActionLabel.PASS: CoarseDecisionClass.PASS,
    BehaviouralActionLabel.DRIBBLE: CoarseDecisionClass.DRIBBLE,
    BehaviouralActionLabel.CARRY: CoarseDecisionClass.DRIBBLE,
    BehaviouralActionLabel.SHOOT: CoarseDecisionClass.SHOOT,
    BehaviouralActionLabel.CLEAR: CoarseDecisionClass.CLEAR,
    BehaviouralActionLabel.PRESS: CoarseDecisionClass.DEFEND,
    BehaviouralActionLabel.TACKLE: CoarseDecisionClass.DEFEND,
    BehaviouralActionLabel.INTERCEPT: CoarseDecisionClass.DEFEND,
    BehaviouralActionLabel.RECOVERY: CoarseDecisionClass.DEFEND,
    BehaviouralActionLabel.BLOCK: CoarseDecisionClass.DEFEND,
    BehaviouralActionLabel.FOUL: CoarseDecisionClass.DEFEND,
    BehaviouralActionLabel.GOALKEEPER: CoarseDecisionClass.OTHER,
    BehaviouralActionLabel.OTHER: CoarseDecisionClass.OTHER,
}

_ON_BALL_COARSE = {
    CoarseDecisionClass.PASS,
    CoarseDecisionClass.DRIBBLE,
    CoarseDecisionClass.SHOOT,
    CoarseDecisionClass.CLEAR,
}
_ATT_ZONES = {PitchZone.ATT_LEFT, PitchZone.ATT_CENTER, PitchZone.ATT_RIGHT}
_SUCCESS_OUTCOMES = frozenset({"complete", "won", "goal", "saved", "saved to post", "success", "success in play", "success out"})
_FAILURE_OUTCOMES = frozenset({"incomplete", "lost", "lost in play", "lost out", "off t", "blocked", "wayward", "fail", "missed"})

# Map conditioning field names -> raw PlayerBehaviouralProfile tendency attribute names.
_TENDENCY_NORMALIZATION_MAP: tuple[tuple[str, str], ...] = (
    ("forward_pass_tendency", "forward_pass_rate"),
    ("safe_pass_tendency", "safe_pass_rate"),
    ("dribble_tendency", "dribble_frequency"),
    ("shooting_tendency", "shooting_tendency"),
    ("crossing_tendency", "crossing_tendency"),
    ("risk_preference", "risk_taking_rate"),
    ("defensive_aggression", "defensive_aggression"),
    ("ball_retention_tendency", "ball_retention_rate"),
    ("pressing_tendency", "pressing_tendency"),
)


def classify_pitch_zone(x_m: float, y_m: float) -> PitchZone:
    """Discretize attacking-right pitch coordinates into a 3x3 PitchZone (+y is left)."""
    x_idx = 0 if x_m < (PITCH_LENGTH_METERS / 3.0) else (1 if x_m < (2.0 * PITCH_LENGTH_METERS / 3.0) else 2)
    y_idx = 0 if y_m >= (2.0 * PITCH_WIDTH_METERS / 3.0) else (1 if y_m >= (PITCH_WIDTH_METERS / 3.0) else 2)
    grid = (
        (PitchZone.DEF_LEFT, PitchZone.DEF_CENTER, PitchZone.DEF_RIGHT),
        (PitchZone.MID_LEFT, PitchZone.MID_CENTER, PitchZone.MID_RIGHT),
        (PitchZone.ATT_LEFT, PitchZone.ATT_CENTER, PitchZone.ATT_RIGHT),
    )
    return grid[x_idx][y_idx]


def map_event_to_action_label(raw_event_type: str) -> BehaviouralActionLabel:
    """Map provider event type strings onto canonical BehaviouralActionLabel categories."""
    return _EVENT_TYPE_TO_LABEL.get(raw_event_type, BehaviouralActionLabel.OTHER)


def _safe_rate(numerator: int | float, denominator: int) -> float | None:
    return None if denominator <= 0 else max(0.0, min(1.0, float(numerator) / float(denominator)))


def _normalized_distribution(counts: Counter[str]) -> dict[str, float]:
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {key: counts[key] / float(total) for key in sorted(counts)}


def _classify_outcome_success(label: BehaviouralActionLabel, ev: IngestedEventRecord) -> bool | None:
    if label == BehaviouralActionLabel.SHOOT and ev.shot_outcome is not None:
        return ev.shot_outcome.lower() in {"goal", "saved", "saved to post"}
    if ev.outcome is not None:
        low = ev.outcome.lower()
        if low in _SUCCESS_OUTCOMES:
            return True
        if low in _FAILURE_OUTCOMES:
            return False
    if label in {BehaviouralActionLabel.CARRY, BehaviouralActionLabel.CLEAR, BehaviouralActionLabel.PRESS, BehaviouralActionLabel.RECOVERY}:
        return True
    return None


def _classify_pass_bins(
    label: BehaviouralActionLabel,
    displacement_m: float | None,
    forward_gain_m: float | None,
    config: BehaviouralConfig,
) -> tuple[PassDirectionBin | None, PassLengthBin | None]:
    if label != BehaviouralActionLabel.PASS:
        return None, None
    dir_bin = None
    if forward_gain_m is not None:
        if forward_gain_m >= config.forward_dx_threshold_m:
            dir_bin = PassDirectionBin.FORWARD
        elif forward_gain_m <= config.backward_dx_threshold_m:
            dir_bin = PassDirectionBin.BACKWARD
        else:
            dir_bin = PassDirectionBin.SQUARE
    len_bin = None
    if displacement_m is not None:
        if displacement_m < config.short_pass_max_m:
            len_bin = PassLengthBin.SHORT
        elif displacement_m >= config.long_pass_min_m:
            len_bin = PassLengthBin.LONG
        else:
            len_bin = PassLengthBin.MEDIUM
    return dir_bin, len_bin


def _is_cross_event(label: BehaviouralActionLabel, sx: float, sy: float, ex: float | None, ey: float | None) -> bool:
    if label != BehaviouralActionLabel.PASS or ex is None or ey is None:
        return False
    mid_y = PITCH_WIDTH_METERS / 2.0
    return sx >= 68.0 and abs(sy - mid_y) >= 18.0 and ex >= 86.5 and abs(ey - mid_y) <= 14.0


def _is_progressive_event(
    label: BehaviouralActionLabel,
    sx: float,
    sy: float,
    ex: float | None,
    ey: float | None,
    config: BehaviouralConfig,
) -> bool:
    if label not in {BehaviouralActionLabel.PASS, BehaviouralActionLabel.CARRY} or ex is None or ey is None:
        return False
    gx, gy = PITCH_LENGTH_METERS, PITCH_WIDTH_METERS / 2.0
    return (math.hypot(gx - sx, gy - sy) - math.hypot(gx - ex, gy - ey)) >= config.progressive_gain_m


def _classify_risk_tier(
    label: BehaviouralActionLabel,
    ev: IngestedEventRecord,
    displacement_m: float | None,
    is_progressive: bool,
    config: BehaviouralConfig,
) -> RiskTier:
    if label in {BehaviouralActionLabel.SHOOT, BehaviouralActionLabel.DRIBBLE, BehaviouralActionLabel.TACKLE, BehaviouralActionLabel.FOUL}:
        return RiskTier.HIGH
    if label == BehaviouralActionLabel.PASS:
        if (displacement_m is not None and displacement_m >= config.long_pass_min_m) or (
            is_progressive and ev.under_pressure
        ) or ev.pass_type == "High Pass":
            return RiskTier.HIGH
        if not ev.under_pressure and displacement_m is not None and displacement_m < config.short_pass_max_m:
            return RiskTier.LOW
    if label in {BehaviouralActionLabel.CLEAR, BehaviouralActionLabel.RECOVERY}:
        return RiskTier.LOW
    return RiskTier.MEDIUM


def _build_single_example(
    ev: IngestedEventRecord,
    identity: PlayerIdentityRecord,
    match: IngestedMatchRecord,
    prev_event: IngestedEventRecord | None,
    home_goals: int,
    away_goals: int,
    config: BehaviouralConfig,
) -> ContextualBehaviourExample:
    sx, sy = float(ev.start_x_m), float(ev.start_y_m)  # type: ignore[arg-type]
    gx, gy = PITCH_LENGTH_METERS, PITCH_WIDTH_METERS / 2.0
    dist_goal = float(math.hypot(gx - sx, gy - sy))
    ang_goal = normalize_angle(math.atan2(gy - sy, gx - sx))
    disp, fwd_gain, act_dir = None, None, None
    if ev.end_x_m is not None and ev.end_y_m is not None:
        dx, dy = float(ev.end_x_m) - sx, float(ev.end_y_m) - sy
        disp = float(math.hypot(dx, dy))
        fwd_gain = float(dx)
        act_dir = normalize_angle(math.atan2(dy, dx))

    label = map_event_to_action_label(ev.event_type)
    coarse = _LABEL_TO_COARSE[label]
    pass_dir, pass_len = _classify_pass_bins(label, disp, fwd_gain, config)
    is_prog = _is_progressive_event(label, sx, sy, ev.end_x_m, ev.end_y_m, config)
    is_home = ev.team_id == match.home_team_id
    own_s = home_goals if is_home else away_goals
    opp_s = away_goals if is_home else home_goals
    prev_dt = (
        max(0.0, float(ev.timestamp_seconds - prev_event.timestamp_seconds))
        if prev_event is not None and prev_event.period == ev.period
        else None
    )
    return ContextualBehaviourExample(
        example_id=f"{ev.match_id}:{ev.event_id}",
        match_id=ev.match_id,
        event_id=ev.event_id,
        period=ev.period,
        timestamp_seconds=ev.timestamp_seconds,
        player_id=identity.player_id,
        team_id=ev.team_id,
        canonical_role=identity.canonical_role,
        is_home=is_home,
        start_x_m=sx,
        start_y_m=sy,
        end_x_m=ev.end_x_m,
        end_y_m=ev.end_y_m,
        pitch_zone=classify_pitch_zone(sx, sy),
        distance_to_goal_m=dist_goal,
        angle_to_goal_rad=ang_goal,
        displacement_m=disp,
        forward_gain_m=fwd_gain,
        action_direction_rad=act_dir,
        under_pressure=ev.under_pressure,
        previous_event_type=prev_event.event_type if prev_event is not None else None,
        previous_action_label=(
            map_event_to_action_label(prev_event.event_type) if prev_event is not None else None
        ),
        same_team_previous=(prev_event.team_id == ev.team_id) if prev_event is not None else None,
        seconds_since_previous_event=prev_dt,
        own_score=own_s,
        opponent_score=opp_s,
        score_diff=own_s - opp_s,
        action_label=label,
        coarse_decision=coarse,
        raw_event_type=ev.event_type,
        outcome_success=_classify_outcome_success(label, ev),
        pass_direction_bin=pass_dir,
        pass_length_bin=pass_len,
        is_cross=_is_cross_event(label, sx, sy, ev.end_x_m, ev.end_y_m),
        is_progressive=is_prog,
        shot_xg=ev.xg,
        risk_tier=_classify_risk_tier(label, ev, disp, is_prog, config),
    )


def build_contextual_behaviour_examples(
    bundle: IngestedDatasetBundle,
    *,
    config: BehaviouralConfig | None = None,
    require_real_data: bool = True,
) -> tuple[ContextualBehaviourExample, ...]:
    """Build chronologically ordered contextual decision examples from an ingested bundle."""
    report = validate_ingested_dataset(bundle, require_real_data=require_real_data)
    if not report.valid:
        joined = "; ".join(report.errors)
        raise ValueError(f"Cannot extract behavioural events from invalid dataset: {joined}")

    cfg = config or BehaviouralConfig()
    ident_map = {(ident.player_id, ident.team_id): ident for ident in bundle.identities}
    ident_by_pid = {ident.player_id: ident for ident in bundle.identities}
    events_by_match: dict[str, list[tuple[int, IngestedEventRecord]]] = defaultdict(list)
    for idx, ev in enumerate(bundle.events):
        events_by_match[ev.match_id].append((idx, ev))

    examples: list[ContextualBehaviourExample] = []
    for match in bundle.matches:
        ordered = sorted(
            events_by_match[match.match_id],
            key=lambda item: (item[1].period, item[1].timestamp_seconds, item[0]),
        )
        home_goals, away_goals = 0, 0
        prev_ev: IngestedEventRecord | None = None
        for _, ev in ordered:
            ident = (
                ident_map.get((ev.player_id, ev.team_id)) or ident_by_pid.get(ev.player_id)
                if ev.player_id is not None
                else None
            )
            if (
                ev.event_type in _EVENT_TYPE_TO_LABEL
                and ident is not None
                and ev.start_x_m is not None
                and ev.start_y_m is not None
            ):
                examples.append(
                    _build_single_example(ev, ident, match, prev_ev, home_goals, away_goals, cfg)
                )
            if ev.event_type == "Shot" and ev.shot_outcome == "Goal":
                if ev.team_id == match.home_team_id:
                    home_goals += 1
                elif ev.team_id == match.away_team_id:
                    away_goals += 1
            prev_ev = ev
    return tuple(examples)


def _raw_profile_from_examples(
    identity: PlayerIdentityRecord,
    evs: Sequence[ContextualBehaviourExample],
    bundle: IngestedDatasetBundle,
    config: BehaviouralConfig,
) -> PlayerBehaviouralProfile:
    on_ball = [e for e in evs if e.coarse_decision in _ON_BALL_COARSE]
    passes = [e for e in evs if e.action_label == BehaviouralActionLabel.PASS]
    dir_passes = [e for e in passes if e.pass_direction_bin is not None]
    len_passes = [e for e in passes if e.pass_length_bin is not None]
    dribbles = [e for e in evs if e.coarse_decision == CoarseDecisionClass.DRIBBLE]
    shots = [e for e in evs if e.action_label == BehaviouralActionLabel.SHOOT]
    defensive = [e for e in evs if e.coarse_decision == CoarseDecisionClass.DEFEND]
    press_passes = [e for e in dir_passes if e.under_pressure]
    press_on_ball = [e for e in on_ball if e.under_pressure]
    att_on_ball = [e for e in on_ball if e.pitch_zone in _ATT_ZONES]

    zone_counts = Counter(e.pitch_zone.value for e in evs)
    att_zone_counts = Counter(e.pitch_zone for e in evs if e.pitch_zone in _ATT_ZONES)
    preferred_zones = tuple(
        zone for zone, _ in (att_zone_counts.most_common(3) or Counter(e.pitch_zone for e in evs).most_common(2))
    )
    retained = sum(1 for e in passes + dribbles if e.outcome_success is True)
    notes: list[str] = list(bundle.provenance.known_coverage_limitations)
    if len(evs) < 15:
        notes.append("low_event_sample_size")
    mid_y = PITCH_WIDTH_METERS / 2.0
    return PlayerBehaviouralProfile(
        player_id=identity.player_id,
        player_name=identity.player_name,
        team_id=identity.team_id,
        competition=identity.competition,
        season=identity.season,
        canonical_role=identity.canonical_role,
        match_count=len({e.match_id for e in evs}),
        decision_count=len(evs),
        on_ball_count=len(on_ball),
        pass_count=len(passes),
        dribble_carry_count=len(dribbles),
        shot_count=len(shots),
        defensive_count=len(defensive),
        on_ball_action_distribution=_normalized_distribution(Counter(e.coarse_decision.value for e in on_ball)),
        pass_direction_distribution=_normalized_distribution(Counter(e.pass_direction_bin.value for e in dir_passes if e.pass_direction_bin)),
        pass_length_distribution=_normalized_distribution(Counter(e.pass_length_bin.value for e in len_passes if e.pass_length_bin)),
        zone_distribution=_normalized_distribution(zone_counts),
        forward_pass_rate=_safe_rate(sum(1 for e in dir_passes if e.pass_direction_bin == PassDirectionBin.FORWARD), len(dir_passes)),
        safe_pass_rate=_safe_rate(sum(1 for e in passes if e.outcome_success is True and not e.under_pressure), len(passes)),
        dribble_frequency=_safe_rate(len(dribbles), len(on_ball)),
        shooting_tendency=_safe_rate(len(shots), len(on_ball)),
        crossing_tendency=_safe_rate(sum(1 for e in passes if e.is_cross), len(passes)),
        risk_taking_rate=_safe_rate(sum(1 for e in on_ball if e.risk_tier == RiskTier.HIGH), len(on_ball)),
        defensive_aggression=_safe_rate(sum(1 for e in defensive if e.action_label in {BehaviouralActionLabel.TACKLE, BehaviouralActionLabel.FOUL}), len(defensive)),
        ball_retention_rate=_safe_rate(retained, len(passes) + len(dribbles)),
        pressing_tendency=_safe_rate(sum(1 for e in defensive if e.action_label == BehaviouralActionLabel.PRESS), len(defensive)),
        under_pressure_forward_rate=_safe_rate(sum(1 for e in press_passes if e.pass_direction_bin == PassDirectionBin.FORWARD), len(press_passes)),
        under_pressure_dribble_rate=_safe_rate(sum(1 for e in press_on_ball if e.coarse_decision == CoarseDecisionClass.DRIBBLE), len(press_on_ball)),
        final_third_shoot_rate=_safe_rate(sum(1 for e in att_on_ball if e.action_label == BehaviouralActionLabel.SHOOT), len(att_on_ball)),
        mean_action_x_m=(sum(e.start_x_m for e in evs) / len(evs)) if evs else None,
        mean_abs_width_offset_m=(sum(abs(e.start_y_m - mid_y) for e in evs) / len(evs)) if evs else None,
        preferred_attacking_zones=preferred_zones,
        data_quality_notes=tuple(dict.fromkeys(notes)),
        source_references=bundle.provenance,
        transformation_version=config.transformation_version,
    )


def _normalize_behaviour_cohort(
    raw_profiles: Sequence[PlayerBehaviouralProfile],
    config: BehaviouralConfig,
) -> tuple[PlayerBehaviouralProfile, ...]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    overall: dict[tuple[str, str], list[float]] = defaultdict(list)
    for prof in raw_profiles:
        group = role_group_for(prof.canonical_role)
        for _, raw_attr in _TENDENCY_NORMALIZATION_MAP:
            val = getattr(prof, raw_attr)
            if val is not None:
                grouped[(prof.competition, group, raw_attr)].append(float(val))
                overall[(prof.competition, raw_attr)].append(float(val))

    enriched: list[PlayerBehaviouralProfile] = []
    for prof in raw_profiles:
        norm_map: dict[str, float | None] = {}
        extra_notes: list[str] = list(prof.data_quality_notes)
        for cond_key, raw_attr in _TENDENCY_NORMALIZATION_MAP:
            val = getattr(prof, raw_attr)
            if val is None:
                norm_map[cond_key] = None
                continue
            cohort_vals, _, fb_notes = select_normalization_cohort(
                prof.competition,
                prof.canonical_role,
                raw_attr,
                grouped,
                overall,
                min_cohort_size=config.min_cohort_size,
            )
            extra_notes.extend(fb_notes)
            p_score = compute_empirical_percentile(float(val), cohort_vals)
            sample_n = float(prof.pass_count if "pass" in raw_attr or "cross" in raw_attr else prof.decision_count)
            norm_map[cond_key] = shrink_percentile_score(p_score, sample_n, config.smoothing_k_decisions)
        enriched.append(
            prof.model_copy(
                update={
                    "normalized_tendencies": norm_map,
                    "data_quality_notes": tuple(dict.fromkeys(extra_notes)),
                }
            )
        )
    return tuple(enriched)


def extract_player_behavioural_profiles(
    examples: Sequence[ContextualBehaviourExample],
    bundle: IngestedDatasetBundle,
    *,
    config: BehaviouralConfig | None = None,
) -> tuple[PlayerBehaviouralProfile, ...]:
    """Aggregate player behavioural fingerprints cleanly from contextual examples."""
    cfg = config or BehaviouralConfig()
    by_player: dict[tuple[str, str], list[ContextualBehaviourExample]] = defaultdict(list)
    for ex in examples:
        by_player[(ex.player_id, ex.team_id)].append(ex)
    raw = [
        _raw_profile_from_examples(ident, by_player.get((ident.player_id, ident.team_id), ()), bundle, cfg)
        for ident in bundle.identities
    ]
    return _normalize_behaviour_cohort(raw, cfg)


def build_behavioural_dataset(
    bundle: IngestedDatasetBundle,
    *,
    config: BehaviouralConfig | None = None,
    require_real_data: bool = True,
) -> BehaviouralDataset:
    """Build complete Step 16 BehaviouralDataset (examples + event-derived player fingerprints)."""
    cfg = config or BehaviouralConfig()
    examples = build_contextual_behaviour_examples(
        bundle, config=cfg, require_real_data=require_real_data
    )
    profiles = extract_player_behavioural_profiles(examples, bundle, config=cfg)
    return BehaviouralDataset(
        competition=bundle.provenance.competition,
        season=bundle.provenance.season,
        config=cfg,
        source_references=bundle.provenance,
        transformation_version=cfg.transformation_version,
        match_ids=tuple(m.match_id for m in bundle.matches),
        examples=examples,
        player_profiles=profiles,
    )

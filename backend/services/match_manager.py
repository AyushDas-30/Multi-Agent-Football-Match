"""Authoritative match session manager backing FastAPI REST, WS streaming, and PySide6 UI."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time
from typing import TYPE_CHECKING
import uuid

from backend.api.schemas.api_models import (
    LineupPreviewPlayer,
    ManualSubstitutionRequest,
    ManualSubstitutionResponse,
    MatchCreateRequest,
    MatchPreviewRequest,
    MatchPreviewResponse,
    MatchStateResponse,
    MatchStatisticsResponse,
    MatchStatus,
    MatchStreamMessage,
    PlayerMatchStatsSummary,
    PlayerSlotSelection,
    PlayerSummary,
    PolicyChoice,
    TeamLineupSelection,
    TeamMatchStatsSummary,
)
from backend.services.catalog_service import CatalogService
from player_model.profiles.schemas import PlayerProfile
from simulation.config import (
    PHYSICS_VERSION_V2,
    PhysicsConfig,
    SimulationConfig,
    make_simulation_config_for_version,
)
from simulation.coordinates import TeamSide, team_attacks_positive_x
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState
from simulation.replay.period_transition import (
    pick_kickoff_taker,
    place_kickoff_taker_at_center,
    prepare_second_half_world,
)
from simulation.replay.recorder import ReplayRecorder
from simulation.replay.schemas import ManualSubstitutionInput, MatchReplay, ReproducibilityMetadata
from simulation.world_state import (
    MatchPeriod,
    MatchPlayPhase,
    WorldState,
    create_kickoff_world_state,
)
from tactics.controller import BasicTacticalController, create_team_controllers
from tactics.formations import FormationName, get_formation_template, resolve_slot_position
from tactics.instructions import TeamInstruction

if TYPE_CHECKING:
    from agents.player_agent import PlayerAgent


def _role_similarity_key(candidate: PlayerRole, target: PlayerRole) -> int:
    if candidate == target:
        return 0
    if (candidate == PlayerRole.GK) != (target == PlayerRole.GK):
        return 100
    def_roles = {PlayerRole.CB, PlayerRole.LB, PlayerRole.RB, PlayerRole.LWB, PlayerRole.RWB}
    mid_roles = {PlayerRole.CDM, PlayerRole.CM, PlayerRole.CAM, PlayerRole.LM, PlayerRole.RM}
    fwd_roles = {PlayerRole.LW, PlayerRole.RW, PlayerRole.ST, PlayerRole.CF}
    for group in (def_roles, mid_roles, fwd_roles):
        if candidate in group and target in group:
            return 1
    return 2


def _make_reserve_summary(team_id: str, team_name: str, slot_index: int, role: PlayerRole) -> PlayerSummary:
    return PlayerSummary(
        player_id=f"{team_id}_res_{slot_index:02d}",
        player_name=f"{team_name} Reserve #{slot_index + 1:02d} ({role.value.upper()})",
        team_id=team_id,
        team_name=team_name,
        competition="Exhibition",
        season="Standard",
        position=role.value.upper(),
        canonical_role=role,
        minutes_played=0.0,
        sample_confidence=0.2,
        is_baseline=True,
    )


def _auto_pick_starting_eleven(
    roster: tuple[PlayerSummary, ...],
    team_id: str,
    team_name: str,
    formation: FormationName,
) -> list[PlayerSummary]:
    template = get_formation_template(formation)
    pool = list(roster)
    chosen: list[PlayerSummary | None] = [None] * 11
    for idx, slot in enumerate(template.slots):
        matching = [
            p
            for p in pool
            if (p.canonical_role == PlayerRole.GK) == (slot.role == PlayerRole.GK)
        ]
        if matching:
            best = min(
                matching,
                key=lambda p: (
                    _role_similarity_key(p.canonical_role, slot.role),
                    -p.minutes_played,
                    p.player_id,
                ),
            )
            chosen[idx] = best
            pool.remove(best)
    return [
        entry if entry is not None else _make_reserve_summary(team_id, team_name, idx, template.slots[idx].role)
        for idx, entry in enumerate(chosen)
    ]


def _resolve_manual_side(
    lineup: TeamLineupSelection,
    catalog: CatalogService,
    pitch: Pitch,
    side: TeamSide,
    default_competition: str | None,
    default_season: str | None,
    display_name: str,
) -> tuple[list[PlayerState], list[PlayerState], dict[str, str], list[str], dict[str, PlayerProfile]]:
    """Resolve a user-built mixed-club XI independently of source club membership (Step 34)."""
    side_label = "Home" if side == TeamSide.HOME else "Away"
    template = get_formation_template(lineup.formation)
    facing = 0.0 if team_attacks_positive_x(side, True) else math.pi
    errors: list[str] = []
    profiles: dict[str, PlayerProfile] = {}
    names: dict[str, str] = {}

    if lineup.slots:
        ordered_slots = sorted(
            enumerate(lineup.slots),
            key=lambda pair: (pair[1].slot_index if pair[1].slot_index is not None else pair[0], pair[0]),
        )
        starter_refs = [ref for _, ref in ordered_slots]
    else:
        starter_refs = [
            PlayerSlotSelection(
                slot_index=idx,
                player_id=pid,
                competition=default_competition,
                season=default_season,
            )
            for idx, pid in enumerate(lineup.player_ids)
        ]

    if lineup.substitutes:
        sub_refs = list(lineup.substitutes)
    else:
        sub_refs = [
            PlayerSlotSelection(
                player_id=pid,
                competition=default_competition,
                season=default_season,
            )
            for pid in lineup.substitute_ids
        ]

    if len(starter_refs) != 11:
        errors.append(
            f"{side_label} side '{display_name}' requires 11 starters (got {len(starter_refs)})."
        )

    seen_starter_internals: set[str] = set()
    starters: list[PlayerState] = []
    gk_count = 0
    for idx, ref in enumerate(starter_refs[:11]):
        slot = template.slots[idx]
        slot_label = f"{side_label} slot {ref.slot_index if ref.slot_index is not None else idx}"
        info = catalog.get_player_summary(
            ref.player_id,
            team_id=ref.source_team_id,
            competition=ref.competition,
            season=ref.season,
            provider=ref.provider,
        )
        if info is None:
            errors.append(f"{slot_label}: unknown player ID {ref.player_id!r}.")
            info = _make_reserve_summary(lineup.team_id, display_name, idx, slot.role)
        else:
            internal = catalog.resolve_player_id(info.player_id, provider=ref.provider)
            if internal in seen_starter_internals:
                errors.append(f"{slot_label}: duplicate player identity {info.player_name} ({internal}).")
            seen_starter_internals.add(internal)
            prof = catalog.get_profile(
                ref.player_id,
                team_id=ref.source_team_id,
                competition=ref.competition,
                season=ref.season,
                provider=ref.provider,
            )
            if prof is not None:
                profiles[info.player_id] = prof
        if info.canonical_role == PlayerRole.GK:
            gk_count += 1
        if idx == 0 and info.canonical_role != PlayerRole.GK:
            errors.append(
                f"{slot_label}: requires a GK, but {info.player_name} is {info.canonical_role.value.upper()}."
            )
        elif idx > 0 and info.canonical_role == PlayerRole.GK:
            errors.append(
                f"{slot_label}: outfield slot cannot use GK {info.player_name}."
            )
        pos = resolve_slot_position(slot, pitch, side, True)
        starters.append(
            PlayerState(
                player_id=info.player_id,
                team_id=lineup.team_id,
                role=slot.role,
                x=pos.x,
                y=pos.y,
                facing_angle=facing,
                movement_constraints=MovementConstraints(),
            )
        )
        names[info.player_id] = info.player_name

    if len(starter_refs) == 11 and gk_count != 1:
        errors.append(f"{side_label} side '{display_name}' requires exactly 1 GK (got {gk_count}).")

    seen_sub_internals: set[str] = set()
    bench: list[PlayerState] = []
    for sub_idx, ref in enumerate(sub_refs):
        sub_label = f"{side_label} substitute {sub_idx}"
        info = catalog.get_player_summary(
            ref.player_id,
            team_id=ref.source_team_id,
            competition=ref.competition,
            season=ref.season,
            provider=ref.provider,
        )
        if info is None:
            errors.append(f"{sub_label}: unknown player ID {ref.player_id!r}.")
            continue
        internal = catalog.resolve_player_id(info.player_id, provider=ref.provider)
        if internal in seen_starter_internals:
            errors.append(f"{sub_label}: {info.player_name} ({internal}) is already in the Starting XI.")
        elif internal in seen_sub_internals:
            errors.append(f"{sub_label}: duplicate substitute identity {info.player_name} ({internal}).")
        seen_sub_internals.add(internal)
        prof = catalog.get_profile(
            ref.player_id,
            team_id=ref.source_team_id,
            competition=ref.competition,
            season=ref.season,
            provider=ref.provider,
        )
        if prof is not None:
            profiles[info.player_id] = prof
        bench.append(
            PlayerState(
                player_id=info.player_id,
                team_id=lineup.team_id,
                role=info.canonical_role,
                x=0.0,
                y=0.0,
                facing_angle=facing,
                movement_constraints=MovementConstraints(),
            )
        )
        names[info.player_id] = info.player_name

    return starters, bench, names, errors, profiles


def _is_manual_lineup(lineup: TeamLineupSelection, allow_mixed_clubs: bool) -> bool:
    return bool(allow_mixed_clubs or lineup.manual_mode or lineup.slots or lineup.substitutes)


def _build_slot_players(
    lineup: TeamLineupSelection,
    catalog: CatalogService,
    pitch: Pitch,
    side: TeamSide,
    competition: str | None,
    season: str | None,
    match_date: str | None = None,
) -> tuple[list[PlayerState], list[PlayerState], dict[str, str], list[str]]:
    template = get_formation_template(lineup.formation)
    team_name = catalog.resolve_team_name(lineup.team_id, competition=competition, season=season)
    roster = catalog.list_team_players(lineup.team_id, competition=competition, season=season)
    if not roster:
        roster = catalog.list_team_players(lineup.team_id)

    parsed_date = None
    if match_date is not None:
        from datetime import date as _date

        parsed_date = _date.fromisoformat(match_date.strip())

    errors: list[str] = []
    summaries: list[PlayerSummary] = []
    roster_map = {p.player_id: p for p in roster}
    if lineup.player_ids:
        if len(lineup.player_ids) != 11:
            errors.append(
                f"Team {lineup.team_id!r} requires 11 players in custom lineup (got {len(lineup.player_ids)})."
            )
        if len(set(lineup.player_ids)) != len(lineup.player_ids):
            errors.append(f"Team {lineup.team_id!r} contains duplicate player IDs.")
        for idx, pid in enumerate(lineup.player_ids):
            slot = template.slots[idx] if idx < 11 else template.slots[-1]
            info = roster_map.get(pid) or catalog.get_player_summary(
                pid,
                team_id=lineup.team_id,
                competition=competition,
                season=season,
                on_date=parsed_date,
            )
            if info is None:
                errors.append(f"Unknown player_id {pid!r} for team {lineup.team_id!r}.")
                info = _make_reserve_summary(lineup.team_id, team_name, idx, slot.role)
            elif info.team_id != lineup.team_id:
                errors.append(f"Player {pid!r} belongs to team {info.team_id!r}, not {lineup.team_id!r}.")
            if idx == 0 and info.canonical_role != PlayerRole.GK:
                errors.append(
                    f"Slot 0 for {lineup.team_id!r} requires a GK, but {info.player_name} is {info.canonical_role.value.upper()}."
                )
            elif idx > 0 and info.canonical_role == PlayerRole.GK:
                errors.append(
                    f"Outfield slot {idx} for {lineup.team_id!r} cannot use GK {info.player_name}."
                )
            summaries.append(info)
    else:
        pick_pool = roster
        if parsed_date is not None and competition is not None and season is not None:
            eligible_pool = [
                p
                for p in roster
                if not catalog.registrations.player_ineligibility_reasons(
                    catalog.resolve_player_id(p.player_id),
                    catalog.registry.resolve_by_any_id(lineup.team_id, entity_type="club") or lineup.team_id,
                    competition,
                    season,
                    parsed_date,
                )
            ]
            if len(eligible_pool) >= 11:
                pick_pool = tuple(eligible_pool)
        summaries = _auto_pick_starting_eleven(pick_pool, lineup.team_id, team_name, lineup.formation)

    facing = 0.0 if team_attacks_positive_x(side, True) else math.pi
    starters: list[PlayerState] = []
    names: dict[str, str] = {}
    for slot, summary in zip(template.slots, summaries[:11]):
        pos = resolve_slot_position(slot, pitch, side, True)
        starters.append(
            PlayerState(
                player_id=summary.player_id,
                team_id=lineup.team_id,
                role=slot.role,
                x=pos.x,
                y=pos.y,
                facing_angle=facing,
                movement_constraints=MovementConstraints(),
            )
        )
        names[summary.player_id] = summary.player_name

    starter_ids = {s.player_id for s in starters}
    bench: list[PlayerState] = []
    if lineup.substitute_ids:
        if len(set(lineup.substitute_ids)) != len(lineup.substitute_ids):
            errors.append(f"Team {lineup.team_id!r} contains duplicate substitute IDs.")
        overlap_subs = sorted(starter_ids & set(lineup.substitute_ids))
        if overlap_subs:
            errors.append(
                f"Team {lineup.team_id!r} lists player(s) as both starter and substitute: {', '.join(overlap_subs)}."
            )
        for sub_idx, pid in enumerate(lineup.substitute_ids):
            info = roster_map.get(pid) or catalog.get_player_summary(
                pid,
                team_id=lineup.team_id,
                competition=competition,
                season=season,
                on_date=parsed_date,
            )
            if info is None:
                errors.append(f"Unknown substitute {pid!r} for team {lineup.team_id!r}.")
                info = _make_reserve_summary(lineup.team_id, team_name, 11 + sub_idx, PlayerRole.CM)
            elif info.team_id != lineup.team_id:
                errors.append(
                    f"Substitute {pid!r} belongs to team {info.team_id!r}, not {lineup.team_id!r}."
                )
            bench.append(
                PlayerState(
                    player_id=info.player_id,
                    team_id=lineup.team_id,
                    role=info.canonical_role,
                    x=0.0,
                    y=0.0,
                    facing_angle=facing,
                    movement_constraints=MovementConstraints(),
                )
            )
            names[info.player_id] = info.player_name
    else:
        for sub in roster:
            if sub.player_id in starter_ids or len(bench) >= 7:
                continue
            if parsed_date is not None and competition is not None and season is not None:
                if catalog.registrations.player_ineligibility_reasons(
                    catalog.resolve_player_id(sub.player_id),
                    catalog.registry.resolve_by_any_id(lineup.team_id, entity_type="club") or lineup.team_id,
                    competition,
                    season,
                    parsed_date,
                ):
                    continue
            bench.append(
                PlayerState(
                    player_id=sub.player_id,
                    team_id=lineup.team_id,
                    role=sub.canonical_role,
                    x=0.0,
                    y=0.0,
                    facing_angle=facing,
                    movement_constraints=MovementConstraints(),
                )
            )
            names[sub.player_id] = sub.player_name

    if parsed_date is not None and competition is not None and season is not None:
        internal_team = (
            catalog.registry.resolve_by_any_id(lineup.team_id, entity_type="club") or lineup.team_id
        )
        raw_starters = [catalog.resolve_player_id(p.player_id) for p in starters]
        raw_subs = [catalog.resolve_player_id(p.player_id) for p in bench]
        report = catalog.registrations.validate_match_selection(
            internal_team,
            competition,
            season,
            parsed_date,
            starters=raw_starters,
            substitutes=raw_subs,
        )
        for msg in report.errors:
            if msg not in errors:
                errors.append(msg)
    return starters, bench, names, errors


def _build_agents_map(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    physics: PhysicsConfig,
    policy_variant: PolicyChoice,
    profiles: dict[str, PlayerProfile],
) -> dict[str, "PlayerAgent"]:
    from agents.player_agent import create_baseline_agents, create_utility_agents

    if policy_variant == PolicyChoice.BASELINE:
        return create_baseline_agents(players, pitch=pitch, physics=physics)
    return create_utility_agents(players, pitch=pitch, profiles=profiles, physics=physics)


def _create_bench_agents(
    bench: list[PlayerState],
    pitch: Pitch,
    physics: PhysicsConfig,
    policy_variant: PolicyChoice,
    profiles: dict[str, PlayerProfile],
) -> dict[str, "PlayerAgent"]:
    from agents.player_agent import PlayerAgent
    from agents.policies.rule_based import RuleBasedPolicy
    from agents.policies.utility import UtilityPolicy

    out: dict[str, PlayerAgent] = {}
    for slot_offset, player in enumerate(bench, start=11):
        prof = profiles.get(player.player_id)
        policy = (
            RuleBasedPolicy(pitch=pitch, physics=physics, slot_index=slot_offset % 11)
            if policy_variant == PolicyChoice.BASELINE
            else UtilityPolicy(pitch=pitch, physics=physics, profile=prof, slot_index=slot_offset % 11)
        )
        out[player.player_id] = PlayerAgent(
            player_id=player.player_id,
            team_id=player.team_id,
            role=player.role,
            policy=policy,
            pitch=pitch,
            profile=prof,
        )
    return out


DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE = 64


def _enqueue_with_snapshot_recovery(queue: object, msg: MatchStreamMessage) -> None:
    """Bound subscriber memory and replace overflows with a snapshot-recovery sentinel (None)."""
    if hasattr(queue, "full") and queue.full():  # type: ignore[attr-defined]
        while not queue.empty():  # type: ignore[attr-defined]
            try:
                queue.get_nowait()  # type: ignore[attr-defined]
            except Exception:
                break
        try:
            queue.put_nowait(None)  # type: ignore[attr-defined]
        except Exception:
            return
        return
    try:
        queue.put_nowait(msg)  # type: ignore[attr-defined]
    except Exception:
        return


@dataclass
class _TeamCounters:
    passes_attempted: int = 0
    passes_completed: int = 0
    shots: int = 0
    shots_on_target: int = 0
    fouls: int = 0
    yellow_cards: int = 0
    red_cards: int = 0
    offsides: int = 0
    substitutions: int = 0
    possession_ticks: int = 0


@dataclass
class _PlayerCounters:
    passes: int = 0
    shots: int = 0
    goals: int = 0
    tackles: int = 0
    fouls: int = 0


@dataclass
class MatchSession:
    """Thread-safe container managing one SimulationEngine and replay/stream history."""

    match_id: str
    seed: int
    home_team_id: str
    away_team_id: str
    home_team_name: str
    away_team_name: str
    home_formation: FormationName
    away_formation: FormationName
    max_ticks: int
    pitch: Pitch
    engine: object
    recorder: ReplayRecorder
    metadata: ReproducibilityMetadata
    player_names: dict[str, str]
    use_controllers: bool
    home_tactics: TeamInstruction
    away_tactics: TeamInstruction
    competition: str | None = None
    season: str | None = None
    status: MatchStatus = MatchStatus.READY
    speed: float = 1.0
    sequence_number: int = 0
    events: list[MatchEvent] = field(default_factory=list)
    stream_history: list[MatchStreamMessage] = field(default_factory=list)
    team_counters: dict[str, _TeamCounters] = field(default_factory=dict)
    player_counters: dict[str, _PlayerCounters] = field(default_factory=dict)
    pending_manual_subs: list[ManualSubstitutionInput] = field(default_factory=list)
    pending_pre_events: list[MatchEvent] = field(default_factory=list)
    subscribers: list[object] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)
    stop_event: threading.Event = field(default_factory=threading.Event)
    worker: threading.Thread | None = None

    def record_events_and_possession(self, new_events: tuple[MatchEvent, ...], world: WorldState) -> None:
        owner_id = world.ball.owner_id
        if owner_id is not None:
            owner = world.get_player(owner_id)
            if owner is not None and owner.team_id in self.team_counters:
                self.team_counters[owner.team_id].possession_ticks += 1

        for evt in new_events:
            self.events.append(evt)
            tc = self.team_counters.get(evt.team_id) if evt.team_id else None
            pc = self.player_counters.setdefault(evt.player_id, _PlayerCounters()) if evt.player_id else None
            if evt.event_type == MatchEventType.PASS:
                if tc:
                    tc.passes_attempted += 1
                    if evt.outcome == EventOutcome.SUCCESS:
                        tc.passes_completed += 1
                if pc:
                    pc.passes += 1
            elif evt.event_type == MatchEventType.SHOT:
                if tc:
                    tc.shots += 1
                    if evt.outcome in {EventOutcome.GOAL, EventOutcome.SAVED}:
                        tc.shots_on_target += 1
                if pc:
                    pc.shots += 1
            elif evt.event_type == MatchEventType.GOAL and pc:
                pc.goals += 1
            elif evt.event_type == MatchEventType.TACKLE and pc:
                pc.tackles += 1
            elif evt.event_type == MatchEventType.FOUL:
                if tc:
                    tc.fouls += 1
                if pc:
                    pc.fouls += 1
            elif evt.event_type == MatchEventType.CARD and tc:
                card_val = str(evt.metadata.get("card_type", evt.reason))
                if "red" in card_val:
                    tc.red_cards += 1
                else:
                    tc.yellow_cards += 1
            elif evt.event_type == MatchEventType.OFFSIDE and tc:
                tc.offsides += 1
            elif evt.event_type == MatchEventType.SUBSTITUTION and tc:
                tc.substitutions += 1

    def build_statistics(self) -> MatchStatisticsResponse:
        world: WorldState = self.engine.world  # type: ignore[attr-defined]
        h_cnt = self.team_counters[self.home_team_id]
        a_cnt = self.team_counters[self.away_team_id]
        total_poss = h_cnt.possession_ticks + a_cnt.possession_ticks
        h_pct = round(100.0 * h_cnt.possession_ticks / total_poss, 1) if total_poss > 0 else 50.0
        a_pct = round(100.0 - h_pct, 1) if total_poss > 0 else 50.0
        player_rows = tuple(
            PlayerMatchStatsSummary(
                player_id=p.player_id,
                player_name=self.player_names.get(p.player_id, p.player_id),
                team_id=p.team_id,
                role=p.role,
                stamina=round(p.stamina, 1),
                passes=self.player_counters.get(p.player_id, _PlayerCounters()).passes,
                shots=self.player_counters.get(p.player_id, _PlayerCounters()).shots,
                goals=self.player_counters.get(p.player_id, _PlayerCounters()).goals,
                tackles=self.player_counters.get(p.player_id, _PlayerCounters()).tackles,
                fouls=self.player_counters.get(p.player_id, _PlayerCounters()).fouls,
                yellow_cards=p.yellow_cards,
                red_card=p.red_card,
            )
            for p in world.players
        )
        return MatchStatisticsResponse(
            match_id=self.match_id,
            tick=world.tick,
            sequence_number=self.sequence_number,
            status=self.status,
            home_stats=TeamMatchStatsSummary(
                team_id=self.home_team_id,
                team_name=self.home_team_name,
                score=world.home_score,
                possession_pct=h_pct,
                passes_attempted=h_cnt.passes_attempted,
                passes_completed=h_cnt.passes_completed,
                shots=h_cnt.shots,
                shots_on_target=h_cnt.shots_on_target,
                fouls=h_cnt.fouls,
                yellow_cards=h_cnt.yellow_cards,
                red_cards=h_cnt.red_cards,
                offsides=h_cnt.offsides,
                substitutions=h_cnt.substitutions,
            ),
            away_stats=TeamMatchStatsSummary(
                team_id=self.away_team_id,
                team_name=self.away_team_name,
                score=world.away_score,
                possession_pct=a_pct,
                passes_attempted=a_cnt.passes_attempted,
                passes_completed=a_cnt.passes_completed,
                shots=a_cnt.shots,
                shots_on_target=a_cnt.shots_on_target,
                fouls=a_cnt.fouls,
                yellow_cards=a_cnt.yellow_cards,
                red_cards=a_cnt.red_cards,
                offsides=a_cnt.offsides,
                substitutions=a_cnt.substitutions,
            ),
            player_stats=player_rows,
        )

    def build_state_response(self) -> MatchStateResponse:
        world: WorldState = self.engine.world  # type: ignore[attr-defined]
        return MatchStateResponse(
            match_id=self.match_id,
            seed=self.seed,
            physics_config_version=self.metadata.physics_config_version,
            status=self.status,
            tick=world.tick,
            sequence_number=self.sequence_number,
            speed=self.speed,
            world=world,
            player_names=self.player_names,
            statistics=self.build_statistics(),
            recent_events=tuple(self.events[-25:]),
            home_tactics=self.home_tactics,
            away_tactics=self.away_tactics,
        )

    def build_snapshot_message(self) -> MatchStreamMessage:
        world: WorldState = self.engine.world  # type: ignore[attr-defined]
        return MatchStreamMessage(
            match_id=self.match_id,
            tick=world.tick,
            sequence_number=self.sequence_number,
            status=self.status,
            world=world,
            new_events=(),
            statistics=self.build_statistics(),
            is_snapshot=True,
        )


class MatchSessionManager:
    """Manages active simulated matches cleanly for FastAPI and desktop UI clients."""

    def __init__(self, catalog: CatalogService) -> None:
        self.catalog = catalog
        self._sessions: dict[str, MatchSession] = {}
        self._order: list[str] = []
        self._global_lock = threading.RLock()

    def _resolve_side(
        self,
        lineup: TeamLineupSelection,
        pitch: Pitch,
        side: TeamSide,
        req_comp: str | None,
        req_season: str | None,
        match_date: str | None,
        allow_mixed_clubs: bool,
        display_name: str,
    ) -> tuple[list[PlayerState], list[PlayerState], dict[str, str], list[str], dict[str, PlayerProfile]]:
        if _is_manual_lineup(lineup, allow_mixed_clubs):
            return _resolve_manual_side(
                lineup, self.catalog, pitch, side, req_comp, req_season, display_name
            )
        starters, bench, names, errs = _build_slot_players(
            lineup, self.catalog, pitch, side, req_comp, req_season, match_date=match_date
        )
        profs = self.catalog.profiles_for_ids(
            [p.player_id for p in starters + bench],
            team_id=lineup.team_id,
            competition=req_comp,
            season=req_season,
        )
        return starters, bench, names, errs, profs

    def preview_match(self, req: MatchPreviewRequest) -> MatchPreviewResponse:
        """Validate team/XI/formation selections and return projected kickoff coordinates."""
        pitch = Pitch()
        errors: list[str] = []
        home_display = (
            req.home_name
            or req.home.team_name
            or self.catalog.resolve_team_name(req.home.team_id, req.competition, req.season)
        )
        away_display = (
            req.away_name
            or req.away.team_name
            or self.catalog.resolve_team_name(req.away.team_id, req.competition, req.season)
        )
        if req.home.team_id == req.away.team_id:
            errors.append("Home and away teams must be distinct.")

        home_starters, home_bench, home_names, h_errs, _ = self._resolve_side(
            req.home,
            pitch,
            TeamSide.HOME,
            req.competition,
            req.season,
            req.match_date,
            req.allow_mixed_clubs,
            home_display,
        )
        away_starters, away_bench, away_names, a_errs, _ = self._resolve_side(
            req.away,
            pitch,
            TeamSide.AWAY,
            req.competition,
            req.season,
            req.match_date,
            req.allow_mixed_clubs,
            away_display,
        )
        errors.extend(h_errs)
        errors.extend(a_errs)

        home_internals = {
            self.catalog.resolve_player_id(p.player_id) for p in home_starters + home_bench
        }
        away_internals = {
            self.catalog.resolve_player_id(p.player_id) for p in away_starters + away_bench
        }
        overlap = sorted(home_internals & away_internals)
        if overlap:
            errors.append(f"Players cannot appear on both teams: {', '.join(overlap)}.")

        home_slots = tuple(
            LineupPreviewPlayer(
                slot_index=idx,
                player_id=p.player_id,
                player_name=home_names.get(p.player_id, p.player_id),
                team_id=p.team_id,
                role=p.role,
                x=p.x,
                y=p.y,
            )
            for idx, p in enumerate(home_starters)
        )
        away_slots = tuple(
            LineupPreviewPlayer(
                slot_index=idx,
                player_id=p.player_id,
                player_name=away_names.get(p.player_id, p.player_id),
                team_id=p.team_id,
                role=p.role,
                x=p.x,
                y=p.y,
            )
            for idx, p in enumerate(away_starters)
        )
        return MatchPreviewResponse(
            valid=not errors,
            errors=tuple(errors),
            home_team_name=home_display,
            away_team_name=away_display,
            home_slots=home_slots,
            away_slots=away_slots,
        )

    def create_match(self, req: MatchCreateRequest) -> MatchStateResponse:
        """Validate selections and initialize an interactive/headless SimulationEngine match."""
        preview = self.preview_match(
            MatchPreviewRequest(
                competition=req.competition,
                season=req.season,
                match_date=req.match_date,
                home_name=req.home_name,
                away_name=req.away_name,
                allow_mixed_clubs=req.allow_mixed_clubs,
                home=req.home,
                away=req.away,
                home_tactics=req.home_tactics,
                away_tactics=req.away_tactics,
            )
        )
        if not preview.valid:
            raise ValueError("; ".join(preview.errors))

        from simulation.engine import SimulationEngine

        phys_version = req.physics_config_version or PHYSICS_VERSION_V2
        config = make_simulation_config_for_version(phys_version, seed=req.seed)
        pitch = Pitch(config=config.pitch)
        home_s, home_b, h_names, _, home_profiles = self._resolve_side(
            req.home,
            pitch,
            TeamSide.HOME,
            req.competition,
            req.season,
            req.match_date,
            req.allow_mixed_clubs,
            preview.home_team_name,
        )
        away_s, away_b, a_names, _, away_profiles = self._resolve_side(
            req.away,
            pitch,
            TeamSide.AWAY,
            req.competition,
            req.season,
            req.match_date,
            req.allow_mixed_clubs,
            preview.away_team_name,
        )
        all_starters = tuple(home_s + away_s)
        taker = pick_kickoff_taker(all_starters, req.home.team_id, pitch)
        placed = place_kickoff_taker_at_center(all_starters, taker.player_id, pitch)

        match_id = req.match_id or f"match_{uuid.uuid4().hex[:8]}"
        initial_world = create_kickoff_world_state(
            match_id=match_id,
            home_team_id=req.home.team_id,
            away_team_id=req.away.team_id,
            players=placed,
            pitch=pitch,
            taker_id=taker.player_id,
            nominal_half_seconds=req.nominal_half_seconds,
        ).model_copy(
            update={
                "bench_players": {
                    req.home.team_id: tuple(home_b),
                    req.away.team_id: tuple(away_b),
                },
                "substitutions_used": {req.home.team_id: 0, req.away.team_id: 0},
            }
        )

        profiles = {**home_profiles, **away_profiles}
        agents = _build_agents_map(placed, pitch, config.physics, req.policy_variant, profiles)
        bench_agents = _create_bench_agents(
            home_b + away_b, pitch, config.physics, req.policy_variant, profiles
        )
        home_inst = req.home_tactics.model_copy(update={"formation": req.home.formation})
        away_inst = req.away_tactics.model_copy(update={"formation": req.away.formation})
        controllers = (
            create_team_controllers(
                home_team_id=req.home.team_id,
                away_team_id=req.away.team_id,
                config=config,
                pitch=pitch,
                home_instruction=home_inst,
                away_instruction=away_inst,
                home_profiles=home_profiles,
                away_profiles=away_profiles,
            )
            if req.use_tactical_controllers
            else None
        )
        engine = SimulationEngine(
            initial_world=initial_world,
            agents=agents,
            config=config,
            pitch=pitch,
            controllers=controllers,
            team_instructions={req.home.team_id: home_inst, req.away.team_id: away_inst},
            bench_agents=bench_agents or None,
        )
        profile_versions = {
            pid: f"{prof.season}:{prof.profile_version}:{prof.transformation_version}"
            for pid, prof in profiles.items()
        }
        dataset_prov = (
            f"{req.competition or 'mixed'}:{req.season or 'mixed'}"
            if profiles
            else "synthetic_stage1_baseline"
        )
        metadata = ReproducibilityMetadata(
            match_id=match_id,
            seed=req.seed,
            engine_version=config.engine_version,
            physics_config_version=config.physics_config_version,
            rule_config_version=config.rule_config_version,
            dt_seconds=config.timing.dt_seconds,
            home_team_id=req.home.team_id,
            away_team_id=req.away.team_id,
            home_team_name=preview.home_team_name,
            away_team_name=preview.away_team_name,
            home_formation=req.home.formation,
            away_formation=req.away.formation,
            home_lineup=tuple(p.player_id for p in home_s),
            away_lineup=tuple(p.player_id for p in away_s),
            player_profile_versions=profile_versions,
            player_skills=dict(engine._player_skills),
            policy_versions={"variant": req.policy_variant.value},
            dataset_provenance=dataset_prov,
            config=config,
        )
        recorder = ReplayRecorder(metadata=metadata, initial_world=initial_world, hash_interval_ticks=20)
        session = MatchSession(
            match_id=match_id,
            seed=req.seed,
            home_team_id=req.home.team_id,
            away_team_id=req.away.team_id,
            home_team_name=preview.home_team_name,
            away_team_name=preview.away_team_name,
            home_formation=req.home.formation,
            away_formation=req.away.formation,
            max_ticks=req.max_ticks,
            pitch=pitch,
            engine=engine,
            recorder=recorder,
            metadata=metadata,
            player_names={**h_names, **a_names},
            use_controllers=req.use_tactical_controllers,
            home_tactics=home_inst,
            away_tactics=away_inst,
            competition=req.competition,
            season=req.season,
            team_counters={req.home.team_id: _TeamCounters(), req.away.team_id: _TeamCounters()},
        )
        session.stream_history.append(session.build_snapshot_message())

        with self._global_lock:
            self._sessions[match_id] = session
            self._order.insert(0, match_id)

        if req.auto_start:
            self.resume_match(match_id)
        return self.get_match_state(match_id)

    def _require(self, match_id: str) -> MatchSession:
        session = self._sessions.get(match_id)
        if session is None:
            raise KeyError(f"Match {match_id!r} not found.")
        return session

    def list_matches(self) -> tuple[MatchStateResponse, ...]:
        with self._global_lock:
            ids = list(self._order)
        return tuple(self.get_match_state(mid) for mid in ids)

    def get_match_state(self, match_id: str) -> MatchStateResponse:
        session = self._require(match_id)
        with session.lock:
            return session.build_state_response()

    def step_match(
        self, match_id: str, ticks: int = 1, *, client_initiated: bool = False
    ) -> MatchStateResponse:
        """Advance match synchronously by up to `ticks` ticks.

        When `client_initiated=True` and the authoritative server worker is already
        running, return the current state instead of double-advancing the match clock.
        """
        session = self._require(match_id)
        with session.lock:
            if (
                client_initiated
                and session.status == MatchStatus.RUNNING
                and session.worker is not None
                and session.worker.is_alive()
                and threading.current_thread() is not session.worker
            ):
                return session.build_state_response()
            for _ in range(ticks):
                world = session.engine.world  # type: ignore[attr-defined]
                if world.play_phase == MatchPlayPhase.FULL_TIME or world.tick >= session.max_ticks:
                    session.status = MatchStatus.FULL_TIME
                    break
                pre_events: tuple[MatchEvent, ...] = tuple(session.pending_pre_events)
                manual_subs: tuple[ManualSubstitutionInput, ...] = tuple(session.pending_manual_subs)
                session.pending_pre_events.clear()
                session.pending_manual_subs.clear()
                second_half_started = False
                if world.clock.period == MatchPeriod.HALF_TIME:
                    ht = prepare_second_half_world(
                        world, session.pitch, session.home_formation, session.away_formation
                    )
                    session.engine.apply_external_world_update(ht.world)  # type: ignore[attr-defined]
                    pre_events = pre_events + ht.events
                    second_half_started = True
                step_tick = session.engine.world.tick  # type: ignore[attr-defined]
                res = session.engine.step()  # type: ignore[attr-defined]
                session.recorder.record_tick(
                    tick=step_tick,
                    result=res,
                    active_instructions=session.engine.active_instructions,  # type: ignore[attr-defined]
                    pre_step_events=pre_events,
                    second_half_started=second_half_started,
                    manual_substitutions=manual_subs,
                )
                combined_events = pre_events + res.events
                session.sequence_number += 1
                if res.world.play_phase == MatchPlayPhase.FULL_TIME or res.world.tick >= session.max_ticks:
                    session.status = MatchStatus.FULL_TIME
                session.record_events_and_possession(combined_events, res.world)
                msg = MatchStreamMessage(
                    match_id=session.match_id,
                    tick=res.world.tick,
                    sequence_number=session.sequence_number,
                    status=session.status,
                    world=res.world,
                    new_events=combined_events,
                    statistics=session.build_statistics(),
                    is_snapshot=False,
                )
                session.stream_history.append(msg)
                if len(session.stream_history) > 512:
                    session.stream_history = session.stream_history[-512:]
                self._broadcast_locked(session, msg)
            return session.build_state_response()

    def subscribe(self, match_id: str, queue: object) -> None:
        """Register a listener queue (callable or (loop, asyncio.Queue)) for live pushes."""
        session = self._require(match_id)
        with session.lock:
            if queue not in session.subscribers:
                session.subscribers.append(queue)

    def unsubscribe(self, match_id: str, queue: object) -> None:
        session = self._sessions.get(match_id)
        if session is None:
            return
        with session.lock:
            if queue in session.subscribers:
                session.subscribers.remove(queue)

    def _broadcast_locked(self, session: MatchSession, msg: MatchStreamMessage) -> None:
        dead: list[object] = []
        for sub in session.subscribers:
            try:
                if callable(sub):
                    sub(msg)
                else:
                    loop, q = sub  # type: ignore[misc]
                    loop.call_soon_threadsafe(_enqueue_with_snapshot_recovery, q, msg)
            except Exception:
                dead.append(sub)
        for item in dead:
            session.subscribers.remove(item)

    def pause_match(self, match_id: str) -> MatchStateResponse:
        session = self._require(match_id)
        session.stop_event.set()
        if session.worker is not None and session.worker.is_alive() and threading.current_thread() is not session.worker:
            session.worker.join(timeout=1.0)
        with session.lock:
            if session.status not in {MatchStatus.STOPPED, MatchStatus.FULL_TIME}:
                session.status = MatchStatus.PAUSED
            self._broadcast_locked(session, session.build_snapshot_message())
            return session.build_state_response()

    def resume_match(self, match_id: str) -> MatchStateResponse:
        session = self._require(match_id)
        with session.lock:
            if session.status in {MatchStatus.STOPPED, MatchStatus.FULL_TIME}:
                return session.build_state_response()
            if session.status == MatchStatus.RUNNING and session.worker is not None and session.worker.is_alive():
                return session.build_state_response()
            session.stop_event.clear()
            session.status = MatchStatus.RUNNING
            self._broadcast_locked(session, session.build_snapshot_message())

            def _run_loop() -> None:
                next_tick_at = time.monotonic()
                while not session.stop_event.is_set():
                    with session.lock:
                        if session.status != MatchStatus.RUNNING:
                            break
                        dt = session.engine.config.timing.dt_seconds  # type: ignore[attr-defined]
                        spd = session.speed
                        self.step_match(match_id, ticks=1)
                        if session.status == MatchStatus.FULL_TIME:
                            break
                    now = time.monotonic()
                    interval = max(0.004, dt / spd)
                    next_tick_at = max(now, next_tick_at + interval)
                    session.stop_event.wait(timeout=max(0.0, next_tick_at - now))

            session.worker = threading.Thread(target=_run_loop, daemon=True)
            session.worker.start()
            return session.build_state_response()

    def stop_match(self, match_id: str) -> MatchStateResponse:
        session = self._require(match_id)
        session.stop_event.set()
        if session.worker is not None and session.worker.is_alive() and threading.current_thread() is not session.worker:
            session.worker.join(timeout=1.0)
        with session.lock:
            session.status = MatchStatus.STOPPED
            self._broadcast_locked(session, session.build_snapshot_message())
            return session.build_state_response()

    def set_speed(self, match_id: str, speed: float) -> MatchStateResponse:
        if speed <= 0.0:
            raise ValueError("Playback speed must be positive.")
        session = self._require(match_id)
        with session.lock:
            session.speed = float(speed)
            self._broadcast_locked(session, session.build_snapshot_message())
            return session.build_state_response()

    def update_tactics(
        self, match_id: str, home_tactics: TeamInstruction | None, away_tactics: TeamInstruction | None
    ) -> MatchStateResponse:
        session = self._require(match_id)
        with session.lock:
            if home_tactics is not None:
                session.home_tactics = home_tactics
                session.engine._instructions[session.home_team_id] = home_tactics  # type: ignore[attr-defined]
                if session.home_team_id in session.engine._controllers:  # type: ignore[attr-defined]
                    ctrl = session.engine._controllers[session.home_team_id]  # type: ignore[attr-defined]
                    session.engine._controllers[session.home_team_id] = BasicTacticalController(  # type: ignore[attr-defined]
                        team_id=session.home_team_id,
                        baseline_instruction=home_tactics,
                        pitch=session.pitch,
                        review_interval_ticks=ctrl.review_interval_ticks,
                        player_profiles=getattr(ctrl, "_player_profiles", None),
                    )
            if away_tactics is not None:
                session.away_tactics = away_tactics
                session.engine._instructions[session.away_team_id] = away_tactics  # type: ignore[attr-defined]
                if session.away_team_id in session.engine._controllers:  # type: ignore[attr-defined]
                    ctrl = session.engine._controllers[session.away_team_id]  # type: ignore[attr-defined]
                    session.engine._controllers[session.away_team_id] = BasicTacticalController(  # type: ignore[attr-defined]
                        team_id=session.away_team_id,
                        baseline_instruction=away_tactics,
                        pitch=session.pitch,
                        review_interval_ticks=ctrl.review_interval_ticks,
                        player_profiles=getattr(ctrl, "_player_profiles", None),
                    )
            return session.build_state_response()

    def apply_manual_substitution(
        self, match_id: str, req: ManualSubstitutionRequest
    ) -> ManualSubstitutionResponse:
        """Apply a manual substitution and queue it to be recorded at the next ticked input."""
        session = self._require(match_id)
        with session.lock:
            sub_res, err = session.engine.apply_manual_substitution(  # type: ignore[attr-defined]
                req.team_id, req.player_out_id, req.player_in_id, reason=req.reason
            )
            if sub_res.substituted:
                session.pending_manual_subs.append(
                    ManualSubstitutionInput(
                        team_id=req.team_id,
                        player_out_id=req.player_out_id,
                        player_in_id=req.player_in_id,
                        reason=req.reason,
                    )
                )
                session.pending_pre_events.extend(sub_res.events)
            return ManualSubstitutionResponse(
                accepted=sub_res.substituted,
                tick=int(session.engine.world.tick),  # type: ignore[attr-defined]
                reason=req.reason if sub_res.substituted else (err or "rejected"),
                state=session.build_state_response(),
            )

    def get_events(self, match_id: str) -> tuple[MatchEvent, ...]:
        session = self._require(match_id)
        with session.lock:
            return tuple(session.events)

    def get_statistics(self, match_id: str) -> MatchStatisticsResponse:
        session = self._require(match_id)
        with session.lock:
            return session.build_statistics()

    def get_replay(self, match_id: str) -> MatchReplay:
        session = self._require(match_id)
        with session.lock:
            return session.recorder.finalize(  # type: ignore[attr-defined]
                session.engine.world,  # type: ignore[attr-defined]
                pending_substitutions=tuple(session.pending_manual_subs),
                pending_events=tuple(session.pending_pre_events),
            )

    def get_analytics(self, match_id: str):
        """Compute §15 match analytics report, reconstructing from full replay when buffer rolled over."""
        from analytics.reports.match_analytics import (
            build_match_analytics_from_replay,
            build_match_analytics_report,
        )
        from analytics.xg.model import load_or_fit_default_xg_model

        session = self._require(match_id)
        if not hasattr(self, "_cached_xg_model"):
            self._cached_xg_model = load_or_fit_default_xg_model(
                self.catalog.data_dir / "processed" / "statsbomb_9_281" / "dataset_bundle.json.gz",
                pitch=session.pitch,
            )
        with session.lock:
            player_names = dict(session.player_names)
            confs = {
                pid: float(prof.data_quality.sample_confidence)
                for pid, prof in self.catalog.profiles_for_ids(
                    player_names.keys(),
                    competition=session.competition,
                    season=session.season,
                ).items()
            }
            world = session.engine.world  # type: ignore[attr-defined]
            pitch = session.pitch
            needs_replay = world.tick + 1 > len(session.stream_history)
            if needs_replay:
                full_replay = session.recorder.finalize(  # type: ignore[attr-defined]
                    world,
                    pending_substitutions=tuple(session.pending_manual_subs),
                    pending_events=tuple(session.pending_pre_events),
                )
                events_snapshot = ()
                snapshots = ()
            else:
                full_replay = None
                events_snapshot = tuple(session.events)
                snapshots = tuple(msg.world for msg in session.stream_history)
        # Run expensive replay reconstruction and analytics outside session.lock
        # so active match progression is never blocked.
        if needs_replay and full_replay is not None:
            return build_match_analytics_from_replay(
                full_replay,
                xg_model=self._cached_xg_model,
                player_names=player_names,
                sample_confidence_by_player=confs,
            )
        return build_match_analytics_report(
            world,
            events_snapshot,
            snapshots,
            pitch=pitch,
            player_names=player_names,
            xg_model=self._cached_xg_model,
            sample_confidence_by_player=confs,
        )

    def get_snapshot(self, match_id: str) -> MatchStreamMessage:
        session = self._require(match_id)
        with session.lock:
            return session.build_snapshot_message()

    def get_messages_after(self, match_id: str, after_seq: int) -> tuple[MatchStreamMessage, ...]:
        session = self._require(match_id)
        with session.lock:
            if not session.stream_history:
                return (session.build_snapshot_message(),)
            oldest_seq = session.stream_history[0].sequence_number
            if after_seq < oldest_seq - 1:
                return (session.build_snapshot_message(),)
            return tuple(m for m in session.stream_history if m.sequence_number > after_seq)

    def shutdown(self) -> None:
        """Stop all active match worker threads cleanly."""
        with self._global_lock:
            ids = list(self._sessions.keys())
        for mid in ids:
            self.stop_match(mid)

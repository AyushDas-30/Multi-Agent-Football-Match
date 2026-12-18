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
    MatchCreateRequest,
    MatchPreviewRequest,
    MatchPreviewResponse,
    MatchStateResponse,
    MatchStatisticsResponse,
    MatchStatus,
    MatchStreamMessage,
    PlayerMatchStatsSummary,
    PlayerSummary,
    PolicyChoice,
    TeamLineupSelection,
    TeamMatchStatsSummary,
)
from backend.services.catalog_service import CatalogService
from player_model.profiles.schemas import PlayerProfile
from simulation.config import PhysicsConfig, SimulationConfig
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
from simulation.replay.schemas import MatchReplay, ReproducibilityMetadata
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


def _build_slot_players(
    lineup: TeamLineupSelection,
    catalog: CatalogService,
    pitch: Pitch,
    side: TeamSide,
    competition: str | None,
    season: str | None,
) -> tuple[list[PlayerState], list[PlayerState], dict[str, str], list[str]]:
    template = get_formation_template(lineup.formation)
    team_name = catalog.resolve_team_name(lineup.team_id, competition=competition, season=season)
    roster = catalog.list_team_players(lineup.team_id, competition=competition, season=season)
    if not roster:
        roster = catalog.list_team_players(lineup.team_id)

    errors: list[str] = []
    summaries: list[PlayerSummary] = []
    if lineup.player_ids:
        if len(lineup.player_ids) != 11:
            errors.append(
                f"Team {lineup.team_id!r} requires 11 players in custom lineup (got {len(lineup.player_ids)})."
            )
        if len(set(lineup.player_ids)) != len(lineup.player_ids):
            errors.append(f"Team {lineup.team_id!r} contains duplicate player IDs.")
        roster_map = {p.player_id: p for p in roster}
        for idx, pid in enumerate(lineup.player_ids):
            slot = template.slots[idx] if idx < 11 else template.slots[-1]
            info = roster_map.get(pid) or catalog.get_player_summary(pid, team_id=lineup.team_id)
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
        summaries = _auto_pick_starting_eleven(roster, lineup.team_id, team_name, lineup.formation)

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
    for sub in roster:
        if sub.player_id in starter_ids or len(bench) >= 7:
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
    status: MatchStatus = MatchStatus.READY
    speed: float = 1.0
    sequence_number: int = 0
    events: list[MatchEvent] = field(default_factory=list)
    stream_history: list[MatchStreamMessage] = field(default_factory=list)
    team_counters: dict[str, _TeamCounters] = field(default_factory=dict)
    player_counters: dict[str, _PlayerCounters] = field(default_factory=dict)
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

    def preview_match(self, req: MatchPreviewRequest) -> MatchPreviewResponse:
        """Validate team/XI/formation selections and return projected kickoff coordinates."""
        pitch = Pitch()
        errors: list[str] = []
        if req.home.team_id == req.away.team_id:
            errors.append("Home and away teams must be distinct.")

        home_starters, _, home_names, h_errs = _build_slot_players(
            req.home, self.catalog, pitch, TeamSide.HOME, req.competition, req.season
        )
        away_starters, _, away_names, a_errs = _build_slot_players(
            req.away, self.catalog, pitch, TeamSide.AWAY, req.competition, req.season
        )
        errors.extend(h_errs)
        errors.extend(a_errs)

        home_ids = {p.player_id for p in home_starters}
        away_ids = {p.player_id for p in away_starters}
        overlap = sorted(home_ids & away_ids)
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
            home_team_name=self.catalog.resolve_team_name(req.home.team_id, req.competition, req.season),
            away_team_name=self.catalog.resolve_team_name(req.away.team_id, req.competition, req.season),
            home_slots=home_slots,
            away_slots=away_slots,
        )

    def create_match(self, req: MatchCreateRequest) -> MatchStateResponse:
        """Validate selections and initialize an interactive/headless SimulationEngine match."""
        preview = self.preview_match(
            MatchPreviewRequest(
                competition=req.competition,
                season=req.season,
                home=req.home,
                away=req.away,
                home_tactics=req.home_tactics,
                away_tactics=req.away_tactics,
            )
        )
        if not preview.valid:
            raise ValueError("; ".join(preview.errors))

        from simulation.engine import SimulationEngine

        config = SimulationConfig(seed=req.seed)
        pitch = Pitch(config=config.pitch)
        home_s, home_b, h_names, _ = _build_slot_players(
            req.home, self.catalog, pitch, TeamSide.HOME, req.competition, req.season
        )
        away_s, away_b, a_names, _ = _build_slot_players(
            req.away, self.catalog, pitch, TeamSide.AWAY, req.competition, req.season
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

        all_ids = [p.player_id for p in placed] + [p.player_id for p in home_b + away_b]
        profiles = self.catalog.profiles_for_ids(all_ids)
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
                home_profiles=profiles,
                away_profiles=profiles,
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
        metadata = ReproducibilityMetadata(
            match_id=match_id,
            seed=req.seed,
            engine_version=config.engine_version,
            physics_config_version=config.physics_config_version,
            rule_config_version=config.rule_config_version,
            dt_seconds=config.timing.dt_seconds,
            home_team_id=req.home.team_id,
            away_team_id=req.away.team_id,
            home_formation=req.home.formation,
            away_formation=req.away.formation,
            home_lineup=tuple(p.player_id for p in home_s),
            away_lineup=tuple(p.player_id for p in away_s),
            policy_versions={"variant": req.policy_variant.value},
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

    def step_match(self, match_id: str, ticks: int = 1) -> MatchStateResponse:
        """Advance match synchronously by up to `ticks` ticks."""
        session = self._require(match_id)
        with session.lock:
            for _ in range(ticks):
                world = session.engine.world  # type: ignore[attr-defined]
                if world.play_phase == MatchPlayPhase.FULL_TIME or world.tick >= session.max_ticks:
                    session.status = MatchStatus.FULL_TIME
                    break
                pre_events: tuple[MatchEvent, ...] = ()
                second_half_started = False
                if world.clock.period == MatchPeriod.HALF_TIME:
                    ht = prepare_second_half_world(
                        world, session.pitch, session.home_formation, session.away_formation
                    )
                    session.engine.apply_external_world_update(ht.world)  # type: ignore[attr-defined]
                    pre_events = ht.events
                    second_half_started = True
                step_tick = session.engine.world.tick  # type: ignore[attr-defined]
                res = session.engine.step()  # type: ignore[attr-defined]
                session.recorder.record_tick(
                    tick=step_tick,
                    result=res,
                    active_instructions=session.engine.active_instructions,  # type: ignore[attr-defined]
                    pre_step_events=pre_events,
                    second_half_started=second_half_started,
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
            return session.build_state_response()

    def pause_match(self, match_id: str) -> MatchStateResponse:
        session = self._require(match_id)
        session.stop_event.set()
        if session.worker is not None and session.worker.is_alive() and threading.current_thread() is not session.worker:
            session.worker.join(timeout=1.0)
        with session.lock:
            if session.status not in {MatchStatus.STOPPED, MatchStatus.FULL_TIME}:
                session.status = MatchStatus.PAUSED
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

            def _run_loop() -> None:
                while not session.stop_event.is_set():
                    with session.lock:
                        if session.status != MatchStatus.RUNNING:
                            break
                        dt = session.engine.config.timing.dt_seconds  # type: ignore[attr-defined]
                        spd = session.speed
                        self.step_match(match_id, ticks=1)
                        if session.status == MatchStatus.FULL_TIME:
                            break
                    time.sleep(max(0.004, dt / spd))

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
            return session.build_state_response()

    def set_speed(self, match_id: str, speed: float) -> MatchStateResponse:
        if speed <= 0.0:
            raise ValueError("Playback speed must be positive.")
        session = self._require(match_id)
        with session.lock:
            session.speed = float(speed)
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
            return session.recorder.finalize(session.engine.world)  # type: ignore[attr-defined]

    def get_analytics(self, match_id: str):
        """Compute §15 match analytics report (xG/xA, heatmaps, pass networks, ratings)."""
        from analytics.reports.match_analytics import build_match_analytics_report
        from analytics.xg.model import load_or_fit_default_xg_model

        session = self._require(match_id)
        if not hasattr(self, "_cached_xg_model"):
            self._cached_xg_model = load_or_fit_default_xg_model(
                self.catalog.data_dir / "processed" / "statsbomb_9_281" / "dataset_bundle.json.gz",
                pitch=session.pitch,
            )
        with session.lock:
            snapshots = tuple(msg.world for msg in session.stream_history)
            confs = {
                pid: float(prof.data_quality.sample_confidence)
                for pid, prof in self.catalog.profiles_for_ids(session.player_names.keys()).items()
            }
            return build_match_analytics_report(
                session.engine.world,  # type: ignore[attr-defined]
                tuple(session.events),
                snapshots,
                pitch=session.pitch,
                player_names=session.player_names,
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

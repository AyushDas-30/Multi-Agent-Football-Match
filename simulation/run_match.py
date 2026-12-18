"""Headless 22-agent match runner and CLI entrypoint (§18, §23 Step 11, §26)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import time

from pydantic import BaseModel, ConfigDict, Field

from agents.player_agent import create_baseline_agents
from simulation.ball_state import BallPossessionState
from simulation.config import SimulationConfig
from simulation.coordinates import FiniteFloat
from simulation.engine import SimulationEngine, TickResult
from simulation.events.schemas import MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability
from simulation.replay.period_transition import (
    pick_kickoff_taker,
    place_kickoff_taker_at_center,
    prepare_second_half_world,
)
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import ReplayRecorder, hash_world_state, save_replay
from simulation.replay.schemas import MatchReplay, ReproducibilityMetadata
from simulation.world_state import (
    MatchPeriod,
    MatchPlayPhase,
    WorldState,
    create_kickoff_world_state,
)
from tactics.controller import create_team_controllers
from tactics.formations import FormationName, create_twenty_two_players
from tactics.instructions import TeamInstruction

DEFAULT_MAX_TICKS = 60_000


class HeadlessMatchSummary(BaseModel):
    """Aggregate statistics, timing, and invariant checks from a headless match."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str
    seed: int
    ticks_executed: int = Field(ge=0)
    final_period: MatchPeriod
    home_score: int = Field(ge=0)
    away_score: int = Field(ge=0)
    total_events: int = Field(ge=0)
    goals: int = Field(ge=0)
    passes_attempted: int = Field(ge=0)
    shots_attempted: int = Field(ge=0)
    boundary_restarts: int = Field(ge=0)
    possession_ticks_by_team: dict[str, int] = Field(default_factory=dict)
    boundary_violations: int = Field(ge=0)
    illegal_possession_states: int = Field(ge=0)
    wall_time_seconds: FiniteFloat = Field(ge=0.0)
    steps_per_second: FiniteFloat = Field(ge=0.0)
    final_state_hash: str = Field(min_length=64, max_length=64)


class HeadlessMatchResult(BaseModel):
    """Complete result returned by running a deterministic headless match."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: HeadlessMatchSummary
    final_world: WorldState
    events: tuple[MatchEvent, ...] = ()
    replay: MatchReplay | None = None


@dataclass
class _RunMetrics:
    home_team_id: str
    away_team_id: str
    events: list[MatchEvent] = field(default_factory=list)
    possession_ticks: dict[str, int] = field(default_factory=dict)
    boundary_violations: int = 0
    illegal_possession_states: int = 0

    def __post_init__(self) -> None:
        self.possession_ticks = {self.home_team_id: 0, self.away_team_id: 0}


def has_illegal_possession(world: WorldState) -> bool:
    """Return True when ball ownership invariants fail on world."""
    ball = world.ball
    if ball.possession_state == BallPossessionState.CONTROLLED:
        if ball.owner_id is None:
            return True
        owner = world.get_player(ball.owner_id)
        return owner is None or owner.availability != PlayerAvailability.AVAILABLE
    return ball.owner_id is not None


def count_boundary_violations(world: WorldState, pitch: Pitch) -> int:
    """Count active players outside pitch boundaries during live or kick-off phases."""
    if world.play_phase in {MatchPlayPhase.STOPPAGE, MatchPlayPhase.RESTART}:
        return 0
    return sum(
        1
        for player in world.players
        if player.availability == PlayerAvailability.AVAILABLE
        and not pitch.contains(player.position)
    )


def _record_tick_metrics(
    metrics: _RunMetrics,
    result: TickResult,
    pre_step_events: tuple[MatchEvent, ...],
    pitch: Pitch,
) -> None:
    metrics.events.extend(pre_step_events)
    metrics.events.extend(result.events)
    owner_id = result.world.ball.owner_id
    if owner_id is not None:
        owner = result.world.get_player(owner_id)
        if owner is not None and owner.team_id in metrics.possession_ticks:
            metrics.possession_ticks[owner.team_id] += 1
    metrics.boundary_violations += count_boundary_violations(result.world, pitch)
    if has_illegal_possession(result.world):
        metrics.illegal_possession_states += 1


def _build_metadata(
    match_id: str,
    config: SimulationConfig,
    initial_world: WorldState,
    home_formation: FormationName,
    away_formation: FormationName,
) -> ReproducibilityMetadata:
    home_ids = tuple(p.player_id for p in initial_world.players_for_team(initial_world.home_team_id))
    away_ids = tuple(p.player_id for p in initial_world.players_for_team(initial_world.away_team_id))
    return ReproducibilityMetadata(
        match_id=match_id,
        seed=config.seed,
        engine_version=config.engine_version,
        physics_config_version=config.physics_config_version,
        dt_seconds=config.timing.dt_seconds,
        home_team_id=initial_world.home_team_id,
        away_team_id=initial_world.away_team_id,
        home_formation=home_formation,
        away_formation=away_formation,
        home_lineup=home_ids,
        away_lineup=away_ids,
        player_profile_versions={"default": "stage1_default"},
        policy_versions={
            "outfield": "rule_based_v1",
            "goalkeeper": "simple_goalkeeper_v1",
        },
        tactical_controller_versions={
            initial_world.home_team_id: "basic_tactical_controller_v1",
            initial_world.away_team_id: "basic_tactical_controller_v1",
        },
        config=config,
    )


def setup_match_engine(
    *,
    match_id: str,
    config: SimulationConfig,
    nominal_half_seconds: float | None,
    home_team_id: str,
    away_team_id: str,
    home_formation: FormationName,
    away_formation: FormationName,
    home_instruction: TeamInstruction | None,
    away_instruction: TeamInstruction | None,
) -> tuple[Pitch, WorldState, SimulationEngine]:
    """Initialize Pitch, kick-off WorldState with taker at center, agents, and controllers."""
    pitch = Pitch(config=config.pitch)
    base_players = create_twenty_two_players(
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        pitch=pitch,
        home_formation=home_formation,
        away_formation=away_formation,
    )
    taker = pick_kickoff_taker(base_players, home_team_id, pitch)
    players = place_kickoff_taker_at_center(base_players, taker.player_id, pitch)
    effective_half = (
        nominal_half_seconds
        if nominal_half_seconds is not None
        else config.timing.half_duration_seconds
    )
    initial_world = create_kickoff_world_state(
        match_id=match_id,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        players=players,
        pitch=pitch,
        taker_id=taker.player_id,
        nominal_half_seconds=effective_half,
    )
    agents = create_baseline_agents(players, pitch=pitch, physics=config.physics)
    controllers = create_team_controllers(
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        config=config,
        pitch=pitch,
        home_instruction=home_instruction,
        away_instruction=away_instruction,
    )
    engine = SimulationEngine(
        initial_world=initial_world,
        agents=agents,
        config=config,
        pitch=pitch,
        controllers=controllers,
    )
    return pitch, initial_world, engine


def _build_summary(
    *,
    match_id: str,
    seed: int,
    ticks_executed: int,
    final_world: WorldState,
    metrics: _RunMetrics,
    elapsed_seconds: float,
) -> HeadlessMatchSummary:
    event_types = [event.event_type for event in metrics.events]
    boundary_types = {
        MatchEventType.THROW_IN,
        MatchEventType.GOAL_KICK,
        MatchEventType.CORNER_KICK,
    }
    return HeadlessMatchSummary(
        match_id=match_id,
        seed=seed,
        ticks_executed=ticks_executed,
        final_period=final_world.clock.period,
        home_score=final_world.home_score,
        away_score=final_world.away_score,
        total_events=len(metrics.events),
        goals=sum(1 for t in event_types if t == MatchEventType.GOAL),
        passes_attempted=sum(1 for t in event_types if t == MatchEventType.PASS),
        shots_attempted=sum(1 for t in event_types if t == MatchEventType.SHOT),
        boundary_restarts=sum(1 for t in event_types if t in boundary_types),
        possession_ticks_by_team=metrics.possession_ticks,
        boundary_violations=metrics.boundary_violations,
        illegal_possession_states=metrics.illegal_possession_states,
        wall_time_seconds=elapsed_seconds,
        steps_per_second=(ticks_executed / elapsed_seconds) if elapsed_seconds > 0.0 else 0.0,
        final_state_hash=hash_world_state(final_world),
    )


def _advance_one_match_tick(
    *,
    engine: SimulationEngine,
    pitch: Pitch,
    home_formation: FormationName,
    away_formation: FormationName,
    metrics: _RunMetrics,
    recorder: ReplayRecorder | None,
) -> None:
    pre_step_events: tuple[MatchEvent, ...] = ()
    second_half_started = False
    if engine.world.clock.period == MatchPeriod.HALF_TIME:
        clock_res = prepare_second_half_world(
            engine.world, pitch, home_formation, away_formation
        )
        engine.apply_external_world_update(clock_res.world)
        pre_step_events = clock_res.events
        second_half_started = True

    step_tick = engine.world.tick
    tick_result = engine.step()
    _record_tick_metrics(metrics, tick_result, pre_step_events, pitch)
    if recorder is not None:
        recorder.record_tick(
            tick=step_tick,
            result=tick_result,
            active_instructions=engine.active_instructions,
            pre_step_events=pre_step_events,
            second_half_started=second_half_started,
        )


def run_headless_match(
    *,
    seed: int = 42,
    match_id: str | None = None,
    config: SimulationConfig | None = None,
    max_ticks: int | None = None,
    nominal_half_seconds: float | None = None,
    home_team_id: str = "home",
    away_team_id: str = "away",
    home_formation: FormationName = FormationName.FOUR_THREE_THREE,
    away_formation: FormationName = FormationName.FOUR_FOUR_TWO,
    home_instruction: TeamInstruction | None = None,
    away_instruction: TeamInstruction | None = None,
    record_replay: bool = True,
    hash_interval_ticks: int = 20,
) -> HeadlessMatchResult:
    """Execute a deterministic 22-agent headless match with full period handling."""
    base_config = (config or SimulationConfig()).model_copy(update={"seed": seed})
    effective_match_id = match_id or f"match_seed_{seed}"
    pitch, initial_world, engine = setup_match_engine(
        match_id=effective_match_id,
        config=base_config,
        nominal_half_seconds=nominal_half_seconds,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        home_formation=home_formation,
        away_formation=away_formation,
        home_instruction=home_instruction,
        away_instruction=away_instruction,
    )
    metadata = _build_metadata(
        effective_match_id, base_config, initial_world, home_formation, away_formation
    )
    recorder = (
        ReplayRecorder(metadata, initial_world, hash_interval_ticks=hash_interval_ticks)
        if record_replay
        else None
    )
    metrics = _RunMetrics(home_team_id=home_team_id, away_team_id=away_team_id)

    tick_limit = max_ticks if max_ticks is not None else DEFAULT_MAX_TICKS
    ticks_executed = 0
    start_time = time.perf_counter()

    while ticks_executed < tick_limit and engine.world.play_phase != MatchPlayPhase.FULL_TIME:
        _advance_one_match_tick(
            engine=engine,
            pitch=pitch,
            home_formation=home_formation,
            away_formation=away_formation,
            metrics=metrics,
            recorder=recorder,
        )
        ticks_executed += 1

    elapsed = max(1e-9, time.perf_counter() - start_time)
    replay = recorder.finalize(engine.world) if recorder is not None else None
    summary = _build_summary(
        match_id=effective_match_id,
        seed=seed,
        ticks_executed=ticks_executed,
        final_world=engine.world,
        metrics=metrics,
        elapsed_seconds=elapsed,
    )
    return HeadlessMatchResult(
        summary=summary,
        final_world=engine.world,
        events=tuple(metrics.events),
        replay=replay,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a deterministic headless football match.")
    parser.add_argument("--seed", type=int, default=42, help="Match RNG seed.")
    parser.add_argument("--ticks", type=int, default=None, help="Maximum ticks to execute.")
    parser.add_argument(
        "--half-seconds",
        type=float,
        default=None,
        help="Override nominal half duration in match seconds.",
    )
    parser.add_argument("--replay-out", type=Path, default=None, help="Optional .json/.json.gz output.")
    parser.add_argument(
        "--verify-replay",
        action="store_true",
        help="Replay recorded inputs and assert zero divergent ticks.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for headless match simulation and optional replay verification."""
    args = _parse_args(argv)
    result = run_headless_match(
        seed=args.seed,
        max_ticks=args.ticks,
        nominal_half_seconds=args.half_seconds,
        record_replay=args.replay_out is not None or args.verify_replay,
    )
    if args.replay_out is not None and result.replay is not None:
        save_replay(result.replay, args.replay_out)
    payload = result.summary.model_dump(mode="json")
    if args.verify_replay and result.replay is not None:
        verification = replay_recorded_match(result.replay)
        payload["replay_verification"] = verification.model_dump(mode="json")
        print(json.dumps(payload, indent=2))
        return 0 if verification.matched else 1
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

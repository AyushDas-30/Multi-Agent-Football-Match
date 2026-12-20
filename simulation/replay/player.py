"""Deterministic match replay execution and divergence verification (§16.1)."""

from __future__ import annotations

from collections import defaultdict

from agents.base import BasePlayerAgent
from agents.memory import AgentMemory
from agents.observations import (
    AgentObservation,
    ObservationConfig,
    build_agent_observation,
)
from simulation.actions.schemas import Action, HoldAction
from simulation.engine import SimulationEngine
from simulation.events.schemas import MatchEvent
from simulation.pitch import Pitch
from simulation.replay.period_transition import prepare_second_half_world
from simulation.replay.recorder import hash_world_state
from simulation.replay.schemas import (
    MatchReplay,
    RecordedTickInputs,
    ReplayVerificationResult,
)
from simulation.world_state import WorldState
from tactics.instructions import TeamInstruction


class _FixedInstructionController:
    """Replays recorded TeamInstructions keyed by tick during verification."""

    def __init__(
        self,
        instructions_by_tick: dict[int, TeamInstruction],
        initial_instruction: TeamInstruction | None = None,
    ) -> None:
        self._instructions_by_tick = instructions_by_tick
        self._last_instruction = initial_instruction or TeamInstruction()

    def review_if_due(self, snapshot: WorldState) -> TeamInstruction:
        if snapshot.tick in self._instructions_by_tick:
            self._last_instruction = self._instructions_by_tick[snapshot.tick]
        return self._last_instruction


class ReplayActionAgent(BasePlayerAgent):
    """PlayerAgent adapter returning pre-recorded actions at each tick."""

    def __init__(
        self,
        player_id: str,
        team_id: str,
        pitch: Pitch,
        actions_by_tick: dict[int, Action],
    ) -> None:
        self.player_id = player_id
        self.team_id = team_id
        self._pitch = pitch
        self._observation_config = ObservationConfig()
        self._actions_by_tick = actions_by_tick
        self._memory = AgentMemory()
        self._current_tick = 0

    def observe(self, world_state: WorldState) -> AgentObservation:
        self._current_tick = world_state.tick
        observer = world_state.get_player(self.player_id)
        assert observer is not None
        return build_agent_observation(
            observer=observer,
            world=world_state,
            memory=self._memory,
            pitch=self._pitch,
            config=self._observation_config,
        )

    def decide(
        self, observation: AgentObservation, team_instruction: TeamInstruction
    ) -> Action:
        del observation, team_instruction
        return self._actions_by_tick.get(self._current_tick, HoldAction())

    def update_memory(
        self,
        observation: AgentObservation,
        action: Action,
        outcome,
    ) -> None:
        del observation, action, outcome


def _build_replay_inputs(
    replay: MatchReplay,
) -> tuple[dict[str, dict[int, Action]], dict[str, dict[int, TeamInstruction]]]:
    actions_by_player: dict[str, dict[int, Action]] = defaultdict(dict)
    instructions_by_team: dict[str, dict[int, TeamInstruction]] = defaultdict(dict)
    for record in replay.tick_inputs:
        for player_id, action in record.actions.items():
            actions_by_player[player_id][record.tick] = action
        for team_id, instruction in record.instructions.items():
            instructions_by_team[team_id][record.tick] = instruction
    return actions_by_player, instructions_by_team


def _events_match(
    actual: list[MatchEvent], expected: list[MatchEvent]
) -> bool:
    return [e.model_dump(mode="json") for e in actual] == [
        e.model_dump(mode="json") for e in expected
    ]


def step_replay_tick(
    engine: SimulationEngine,
    record: RecordedTickInputs,
    replay: MatchReplay,
    pitch: Pitch,
) -> tuple[list[MatchEvent], WorldState]:
    """Advance one recorded replay tick using authoritative SimulationEngine."""
    emitted: list[MatchEvent] = []
    if record.second_half_started:
        clock_res = prepare_second_half_world(
            engine.world,
            pitch=pitch,
            home_formation=replay.metadata.home_formation,
            away_formation=replay.metadata.away_formation,
        )
        engine.apply_external_world_update(clock_res.world)
        emitted.extend(clock_res.events)
    for sub in record.substitutions:
        sub_res, _ = engine.apply_manual_substitution(
            sub.team_id, sub.player_out_id, sub.player_in_id, reason=sub.reason
        )
        emitted.extend(sub_res.events)
    result = engine.step()
    emitted.extend(result.events)
    return emitted, result.world


def create_replay_engine(
    replay: MatchReplay,
    pitch: Pitch,
) -> SimulationEngine:
    """Create a SimulationEngine wired with recorded actions and team instructions."""
    config = replay.metadata.config
    actions_by_player, instructions_by_team = _build_replay_inputs(replay)
    agents = [
        ReplayActionAgent(
            player_id=player.player_id,
            team_id=player.team_id,
            pitch=pitch,
            actions_by_tick=actions_by_player[player.player_id],
        )
        for player in replay.initial_world.players
    ]
    bench_agents = [
        ReplayActionAgent(
            player_id=player.player_id,
            team_id=player.team_id,
            pitch=pitch,
            actions_by_tick=actions_by_player[player.player_id],
        )
        for team_bench in replay.initial_world.bench_players.values()
        for player in team_bench
    ]
    controllers = {
        team_id: _FixedInstructionController(instructions_by_team[team_id])
        for team_id in (replay.metadata.home_team_id, replay.metadata.away_team_id)
    }
    return SimulationEngine(
        initial_world=replay.initial_world,
        agents=agents,
        config=config,
        pitch=pitch,
        controllers=controllers,
        bench_agents=bench_agents or None,
        player_skills=replay.metadata.player_skills or None,
    )


def _apply_pending_substitutions(
    engine: SimulationEngine,
    replay: MatchReplay,
    expected_events_by_tick: dict[int, list[MatchEvent]],
    verified: int,
) -> ReplayVerificationResult | None:
    """Apply substitutions finalized before the next simulation tick and verify their events."""
    if not replay.pending_substitutions:
        return None
    pending_tick = engine.world.tick
    emitted: list[MatchEvent] = []
    for sub in replay.pending_substitutions:
        sub_res, _ = engine.apply_manual_substitution(
            sub.team_id, sub.player_out_id, sub.player_in_id, reason=sub.reason
        )
        emitted.extend(sub_res.events)
    if not _events_match(emitted, expected_events_by_tick.get(pending_tick, [])):
        return ReplayVerificationResult(
            matched=False,
            first_divergent_tick=pending_tick,
            divergence_reason="events_mismatch",
            verified_ticks=verified,
        )
    return None


def replay_recorded_match(replay: MatchReplay) -> ReplayVerificationResult:
    """Replay recorded actions and external commands, checking hashes and event order."""
    pitch = Pitch(config=replay.metadata.config.pitch)
    engine = create_replay_engine(replay, pitch)
    expected_hashes = {item.tick: item.state_hash for item in replay.state_hashes}
    expected_events_by_tick: dict[int, list[MatchEvent]] = defaultdict(list)
    for event in replay.events:
        expected_events_by_tick[event.tick].append(event)

    verified = 0
    for record in replay.tick_inputs:
        emitted, next_world = step_replay_tick(engine, record, replay, pitch)
        if not _events_match(emitted, expected_events_by_tick.get(record.tick, [])):
            return ReplayVerificationResult(
                matched=False,
                first_divergent_tick=record.tick,
                divergence_reason="events_mismatch",
                verified_ticks=verified,
            )
        if record.tick in expected_hashes and (
            hash_world_state(next_world) != expected_hashes[record.tick]
        ):
            return ReplayVerificationResult(
                matched=False,
                first_divergent_tick=record.tick,
                divergence_reason="state_hash_mismatch",
                verified_ticks=verified,
            )
        verified += 1

    pending_failure = _apply_pending_substitutions(
        engine, replay, expected_events_by_tick, verified
    )
    if pending_failure is not None:
        return pending_failure

    if hash_world_state(engine.world) != hash_world_state(replay.final_world):
        fail_tick = replay.tick_inputs[-1].tick if replay.tick_inputs else 0
        return ReplayVerificationResult(
            matched=False,
            first_divergent_tick=fail_tick,
            divergence_reason="final_world_mismatch",
            verified_ticks=verified,
        )
    return ReplayVerificationResult(matched=True, verified_ticks=verified)

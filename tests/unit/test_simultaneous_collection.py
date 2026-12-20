"""Unit and integration tests for simultaneous snapshot observation and decision cadence."""

from agents.base import BasePlayerAgent
from agents.memory import ActionOutcomeSummary, AgentMemory
from agents.observations import AgentObservation, ObservationConfig, build_agent_observation
from agents.player_agent import create_baseline_agents
from simulation.actions.schemas import Action, HoldAction, MoveAction, PassAction
from simulation.config import SimulationConfig
from simulation.coordinates import Position2D
from simulation.engine import SimulationEngine
from simulation.events import MatchEventType
from simulation.pitch import Pitch
from simulation.world_state import MatchPlayPhase, WorldState, create_kickoff_world_state
from tactics.formations import FormationName, create_twenty_two_players
from tactics.instructions import TeamInstruction


class _SpyAgent(BasePlayerAgent):
    """Wraps a real PlayerAgent to record snapshots observed and decide() call ticks."""

    def __init__(self, inner: BasePlayerAgent) -> None:
        self._inner = inner
        self.player_id = inner.player_id
        self.team_id = inner.team_id
        self.role = inner.role
        self.memory: AgentMemory = inner.memory
        self.observed_snapshots: list[WorldState] = []
        self.decide_ticks: list[int] = []

    def observe(self, world_state: WorldState) -> AgentObservation:
        self.observed_snapshots.append(world_state)
        return self._inner.observe(world_state)

    def decide(
        self, observation: AgentObservation, team_instruction: TeamInstruction
    ) -> Action:
        self.decide_ticks.append(observation.tick)
        return self._inner.decide(observation, team_instruction)

    def update_memory(
        self,
        observation: AgentObservation,
        action: Action,
        result: ActionOutcomeSummary,
    ) -> None:
        self._inner.update_memory(observation, action, result)


def _setup_kickoff_match() -> tuple[WorldState, Pitch, SimulationConfig]:
    pitch = Pitch()
    config = SimulationConfig()
    players = create_twenty_two_players("home", "away", pitch, FormationName.FOUR_THREE_THREE)
    adjusted = tuple(
        p.model_copy(update={"x": 52.3, "y": 34.0}) if p.player_id == "home_09" else p
        for p in players
    )
    world = create_kickoff_world_state(
        "m_sim", "home", "away", adjusted, pitch, taker_id="home_09"
    )
    return world, pitch, config


def test_all_agents_observe_same_snapshot_and_follow_4_tick_cadence() -> None:
    world, pitch, config = _setup_kickoff_match()
    raw_agents = create_baseline_agents(world.players, pitch, config.physics)
    spies = {pid: _SpyAgent(agent) for pid, agent in raw_agents.items()}
    engine = SimulationEngine(world, spies, config=config, pitch=pitch)

    tick_results = [engine.step() for _ in range(9)]

    # Tick 0: every active agent saw the exact same snapshot object
    snapshots_tick0 = [spy.observed_snapshots[0] for spy in spies.values()]
    assert all(snap is snapshots_tick0[0] for snap in snapshots_tick0)

    # Off-ball continuous mover decides only on ticks 0, 4, 8 while moving continuously
    offball_spy = spies["away_09"]
    assert offball_spy.decide_ticks == [0, 4, 8]
    assert isinstance(tick_results[1].proposed_actions.get("away_09"), MoveAction)
    assert "away_09" not in tick_results[1].decision_player_ids

    # Kickoff taker turns for vision on tick 0 (Step 67), then executes one targeted PassAction.
    kicker_spy = spies["home_09"]
    assert 0 in kicker_spy.decide_ticks
    assert isinstance(tick_results[0].proposed_actions.get("home_09"), (HoldAction, PassAction))
    pass_events = [
        evt
        for res in tick_results
        for evt in res.events
        if evt.event_type == MatchEventType.PASS and evt.player_id == "home_09"
    ]
    assert len(pass_events) == 1
    assert tick_results[-1].world.play_phase == MatchPlayPhase.LIVE


def test_reversing_agent_iteration_and_seed_preserve_exact_results() -> None:
    world, pitch, config = _setup_kickoff_match()
    agents_fwd = list(create_baseline_agents(world.players, pitch, config.physics).values())
    agents_rev = list(reversed(list(create_baseline_agents(world.players, pitch, config.physics).values())))

    engine_fwd = SimulationEngine(world, agents_fwd, config=config, pitch=pitch)
    engine_rev = SimulationEngine(world, agents_rev, config=config, pitch=pitch)

    for _ in range(25):
        res_fwd = engine_fwd.step()
        res_rev = engine_rev.step()
        assert res_fwd.world == res_rev.world
        assert res_fwd.events == res_rev.events
        assert res_fwd.contacts == res_rev.contacts
        assert res_fwd.decision_player_ids == res_rev.decision_player_ids

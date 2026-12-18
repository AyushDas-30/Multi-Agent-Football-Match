"""Unit tests for sight-cone observation filtering, expiry, and bounded agent memory."""

import math

from agents.memory import ActionOutcomeSummary, AgentMemory
from agents.observations import ObservationConfig, build_agent_observation
from simulation.actions.schemas import ActionType
from simulation.ball_state import BallPossessionState, BallState
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.world_state import MatchClockState, MatchPeriod, MatchPlayPhase, WorldState


def _world(players: tuple[PlayerState, ...], tick: int = 5) -> WorldState:
    return WorldState(
        match_id="m_obs",
        tick=tick,
        simulation_time_seconds=tick * 0.05,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF, period_elapsed_seconds=tick * 0.05),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        ball=BallState(x=55.0, y=34.0, possession_state=BallPossessionState.FREE),
        players=players,
    )


def test_moving_unseen_opponent_cannot_change_local_observation() -> None:
    pitch = Pitch()
    cfg = ObservationConfig(sight_range_m=45.0, sight_half_angle_rad=math.pi / 2.0, memory_expiry_ticks=20)
    observer = PlayerState(
        player_id="home_6", team_id="home", role=PlayerRole.CM, x=50.0, y=34.0, facing_angle=0.0
    )
    teammate = PlayerState(
        player_id="home_9", team_id="home", role=PlayerRole.ST, x=75.0, y=34.0
    )
    opp_visible = PlayerState(
        player_id="away_4", team_id="away", role=PlayerRole.CB, x=65.0, y=34.0
    )
    opp_behind_a = PlayerState(
        player_id="away_9", team_id="away", role=PlayerRole.ST, x=25.0, y=34.0
    )
    opp_far_a = PlayerState(
        player_id="away_gk", team_id="away", role=PlayerRole.GK, x=102.0, y=34.0
    )

    w1 = _world((observer, teammate, opp_visible, opp_behind_a, opp_far_a))
    obs1 = build_agent_observation(observer, w1, AgentMemory(), pitch, cfg)

    # Move both unseen opponents (behind cone and beyond sight_range_m)
    opp_behind_b = opp_behind_a.model_copy(update={"x": 45.0, "y": 55.0})
    opp_far_b = opp_far_a.model_copy(update={"x": 100.0, "y": 20.0})
    w2 = _world((observer, teammate, opp_visible, opp_behind_b, opp_far_b))
    obs2 = build_agent_observation(observer, w2, AgentMemory(), pitch, cfg)

    assert [o.player_id for o in obs1.opponents] == ["away_4"]
    assert obs1 == obs2
    assert obs1.passing_lanes[0].interception_risk == obs2.passing_lanes[0].interception_risk


def test_sighting_cache_persists_until_expiry_and_full_info_mode() -> None:
    pitch = Pitch()
    cfg = ObservationConfig(sight_range_m=45.0, sight_half_angle_rad=math.pi / 2.0, memory_expiry_ticks=10)
    memory = AgentMemory()
    observer_west = PlayerState(
        player_id="home_6", team_id="home", role=PlayerRole.CM, x=50.0, y=34.0, facing_angle=math.pi
    )
    opp = PlayerState(player_id="away_9", team_id="away", role=PlayerRole.ST, x=35.0, y=34.0)

    # Tick 5: sees away_9 ahead (West)
    obs_seen = build_agent_observation(observer_west, _world((observer_west, opp), tick=5), memory, pitch, cfg)
    assert len(obs_seen.opponents) == 1
    assert obs_seen.opponents[0].is_stale is False

    # Tick 12: turns East and unseen opponent moves -> retains stale tick-5 sighting
    observer_east = observer_west.model_copy(update={"facing_angle": 0.0})
    opp_moved = opp.model_copy(update={"x": 15.0, "y": 20.0})
    obs_cached = build_agent_observation(observer_east, _world((observer_east, opp_moved), tick=12), memory, pitch, cfg)
    assert len(obs_cached.opponents) == 1
    assert obs_cached.opponents[0].is_stale is True
    assert obs_cached.opponents[0].position.x == 35.0
    assert obs_cached.opponents[0].seen_tick == 5

    # Tick 16: 16 - 5 = 11 > 10 -> sighting expired
    obs_expired = build_agent_observation(observer_east, _world((observer_east, opp_moved), tick=16), memory, pitch, cfg)
    assert obs_expired.opponents == ()

    # Full information sees all regardless of cone/range
    full_cfg = ObservationConfig(full_information=True)
    obs_full = build_agent_observation(observer_east, _world((observer_east, opp_moved), tick=16), AgentMemory(), pitch, full_cfg)
    assert len(obs_full.opponents) == 1
    assert obs_full.opponents[0].is_stale is False


def test_agent_memory_is_bounded() -> None:
    memory = AgentMemory(max_recent_actions=4)
    for tick in range(10):
        memory.record_action(
            ActionOutcomeSummary(tick=tick, action_type=ActionType.MOVE, succeeded=True),
            fatigue_level=tick * 0.05,
        )
    assert len(memory.recent_actions) == 4
    assert [entry.tick for entry in memory.recent_actions] == [6, 7, 8, 9]
    assert memory.last_decision_tick == 9
    assert memory.fatigue_level == 0.45

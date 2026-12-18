"""Match clock advancement, stoppage time tracking, half-time, and full-time."""

from pydantic import BaseModel, ConfigDict

from simulation.actions.execution import clear_pending_actions
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import TimingConfig
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.world_state import (
    MatchPeriod,
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)


class ClockUpdateResult(BaseModel):
    """Updated world state and period transition events from advancing the clock."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    world: WorldState
    events: tuple[MatchEvent, ...] = ()


def _end_first_half(world: WorldState, pitch: Pitch, new_sim_time: float, new_total: float, new_period_elapsed: float) -> ClockUpdateResult:
    cleared_players = clear_pending_actions(world.players)
    dead_ball = BallState(
        x=pitch.center.x,
        y=pitch.center.y,
        possession_state=BallPossessionState.DEAD,
    )
    clock = world.clock.model_copy(
        update={
            "period": MatchPeriod.HALF_TIME,
            "period_elapsed_seconds": new_period_elapsed,
            "total_elapsed_seconds": new_total,
            "is_stoppage_time": new_period_elapsed >= world.clock.nominal_half_seconds,
        }
    )
    updated_world = world.model_copy(
        update={
            "simulation_time_seconds": new_sim_time,
            "clock": clock,
            "play_phase": MatchPlayPhase.STOPPAGE,
            "restart": RestartState(
                restart_type=RestartType.KICK_OFF,
                team_id=world.away_team_id,
                spot=pitch.center,
            ),
            "home_attacks_positive_x": False,
            "ball": dead_ball,
            "players": cleared_players,
        }
    )
    event = MatchEvent(
        event_id=f"period_end_{world.tick}_first_half",
        tick=world.tick,
        match_time_seconds=new_sim_time,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.PERIOD_END,
        outcome=EventOutcome.NEUTRAL,
    )
    return ClockUpdateResult(world=updated_world, events=(event,))


def _end_second_half(world: WorldState, new_sim_time: float, new_total: float, new_period_elapsed: float) -> ClockUpdateResult:
    cleared_players = clear_pending_actions(world.players)
    dead_ball = BallState(
        x=world.ball.x,
        y=world.ball.y,
        possession_state=BallPossessionState.DEAD,
        last_touch_player_id=world.ball.last_touch_player_id,
        last_touch_team_id=world.ball.last_touch_team_id,
    )
    clock = world.clock.model_copy(
        update={
            "period": MatchPeriod.FULL_TIME,
            "period_elapsed_seconds": new_period_elapsed,
            "total_elapsed_seconds": new_total,
            "is_stoppage_time": new_period_elapsed >= world.clock.nominal_half_seconds,
        }
    )
    updated_world = world.model_copy(
        update={
            "simulation_time_seconds": new_sim_time,
            "clock": clock,
            "play_phase": MatchPlayPhase.FULL_TIME,
            "restart": None,
            "ball": dead_ball,
            "players": cleared_players,
        }
    )
    event = MatchEvent(
        event_id=f"period_end_{world.tick}_second_half",
        tick=world.tick,
        match_time_seconds=new_sim_time,
        period=MatchPeriod.SECOND_HALF,
        event_type=MatchEventType.PERIOD_END,
        outcome=EventOutcome.NEUTRAL,
    )
    return ClockUpdateResult(world=updated_world, events=(event,))


def update_match_clock(
    world: WorldState, timing: TimingConfig, pitch: Pitch
) -> ClockUpdateResult:
    """Advance simulation and match clocks by one tick and handle period end."""
    if world.play_phase == MatchPlayPhase.FULL_TIME or world.clock.period in {
        MatchPeriod.PRE_MATCH,
        MatchPeriod.FULL_TIME,
    }:
        return ClockUpdateResult(world=world)

    sim_dt = timing.dt_seconds
    new_sim_time = world.simulation_time_seconds + sim_dt
    if world.clock.period == MatchPeriod.HALF_TIME:
        return ClockUpdateResult(
            world=world.model_copy(update={"simulation_time_seconds": new_sim_time})
        )

    match_dt = sim_dt / timing.simulation_seconds_per_match_second
    new_period_elapsed = world.clock.period_elapsed_seconds + match_dt
    new_total = world.clock.total_elapsed_seconds + match_dt
    limit = world.clock.nominal_half_seconds + world.clock.stoppage_time_seconds

    if new_period_elapsed >= limit:
        if world.clock.period == MatchPeriod.FIRST_HALF:
            return _end_first_half(world, pitch, new_sim_time, new_total, new_period_elapsed)
        if world.clock.period == MatchPeriod.SECOND_HALF:
            return _end_second_half(world, new_sim_time, new_total, new_period_elapsed)

    new_clock = world.clock.model_copy(
        update={
            "period_elapsed_seconds": new_period_elapsed,
            "total_elapsed_seconds": new_total,
            "is_stoppage_time": new_period_elapsed >= world.clock.nominal_half_seconds,
        }
    )
    return ClockUpdateResult(
        world=world.model_copy(
            update={"simulation_time_seconds": new_sim_time, "clock": new_clock}
        )
    )


def start_second_half(
    world: WorldState,
    pitch: Pitch,
    taker_id: str | None = None,
    stoppage_time_seconds: float = 0.0,
) -> ClockUpdateResult:
    """Transition from HALF_TIME to SECOND_HALF kick-off."""
    if world.clock.period != MatchPeriod.HALF_TIME:
        raise ValueError("start_second_half requires HALF_TIME period.")
    clock = world.clock.model_copy(
        update={
            "period": MatchPeriod.SECOND_HALF,
            "period_elapsed_seconds": 0.0,
            "stoppage_time_seconds": stoppage_time_seconds,
            "is_stoppage_time": False,
        }
    )
    updated_world = world.model_copy(
        update={
            "clock": clock,
            "play_phase": MatchPlayPhase.KICK_OFF,
            "home_attacks_positive_x": False,
            "restart": RestartState(
                restart_type=RestartType.KICK_OFF,
                team_id=world.away_team_id,
                spot=pitch.center,
                taker_id=taker_id,
            ),
            "ball": BallState(
                x=pitch.center.x,
                y=pitch.center.y,
                possession_state=BallPossessionState.DEAD,
            ),
        }
    )
    event = MatchEvent(
        event_id=f"period_start_{world.tick}_second_half",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=MatchPeriod.SECOND_HALF,
        event_type=MatchEventType.PERIOD_START,
        outcome=EventOutcome.NEUTRAL,
    )
    return ClockUpdateResult(world=updated_world, events=(event,))

"""Pure HUD and event-timeline formatting decoupled from Pygame rendering (§18)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from simulation.ball_state import BallPossessionState
from simulation.events.schemas import MatchEvent
from simulation.world_state import MatchPeriod, WorldState

_PERIOD_LABELS: dict[MatchPeriod, str] = {
    MatchPeriod.PRE_MATCH: "PRE",
    MatchPeriod.FIRST_HALF: "1H",
    MatchPeriod.HALF_TIME: "HT",
    MatchPeriod.SECOND_HALF: "2H",
    MatchPeriod.FULL_TIME: "FT",
}


class HudSnapshot(BaseModel):
    """Formatted score, clock, possession, playback, and event timeline strings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    score_text: str
    clock_text: str
    possession_text: str
    playback_text: str
    event_lines: tuple[str, ...] = ()


def format_match_clock(world: WorldState) -> str:
    """Format football clock MM:SS with period code and optional stoppage indicator."""
    total_seconds = int(world.clock.total_elapsed_seconds)
    minutes, seconds = divmod(total_seconds, 60)
    period_label = _PERIOD_LABELS[world.clock.period]
    stoppage_tag = " +" if world.clock.is_stoppage_time else ""
    return f"{period_label} {minutes:02d}:{seconds:02d}{stoppage_tag}"


def format_possession_summary(world: WorldState) -> str:
    """Format current authoritative ball possession and owner status."""
    ball = world.ball
    if ball.possession_state == BallPossessionState.CONTROLLED and ball.owner_id is not None:
        owner = world.get_player(ball.owner_id)
        team = owner.team_id.upper() if owner is not None else "UNKNOWN"
        return f"Possession: {team} ({ball.owner_id})"
    if ball.last_touch_team_id is not None:
        return f"Ball: {ball.possession_state.value.upper()} (last: {ball.last_touch_team_id})"
    return f"Ball: {ball.possession_state.value.upper()}"


def format_event_line(event: MatchEvent) -> str:
    """Format a compact timeline line for an authoritative MatchEvent."""
    minutes, seconds = divmod(int(event.match_time_seconds), 60)
    actor = event.player_id or event.team_id or "-"
    event_label = event.event_type.value.upper()
    return f"{minutes:02d}:{seconds:02d} {event_label} [{actor}]"


def build_hud_snapshot(
    world: WorldState,
    recent_events: Sequence[MatchEvent],
    *,
    paused: bool,
    speed: float,
    max_events: int = 10,
) -> HudSnapshot:
    """Assemble HUD text snapshot without reading or mutating simulation physics."""
    home_label = world.home_team_id.upper()
    away_label = world.away_team_id.upper()
    playback_state = "PAUSED" if paused else "LIVE"
    lines = tuple(format_event_line(event) for event in list(recent_events)[-max_events:])
    return HudSnapshot(
        score_text=f"{home_label} {world.home_score} - {world.away_score} {away_label}",
        clock_text=format_match_clock(world),
        possession_text=format_possession_summary(world),
        playback_text=f"{playback_state} | {speed:.2f}x",
        event_lines=lines,
    )

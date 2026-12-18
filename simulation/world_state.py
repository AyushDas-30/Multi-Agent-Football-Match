"""Typed authoritative world snapshot and match-state schemas."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simulation.ball_state import BallPossessionState, BallState
from simulation.coordinates import (
    FiniteFloat,
    Position2D,
    TeamSide,
    team_attacks_positive_x,
)
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerState


class MatchPeriod(str, Enum):
    """Macroscopic match clock periods."""

    PRE_MATCH = "pre_match"
    FIRST_HALF = "first_half"
    HALF_TIME = "half_time"
    SECOND_HALF = "second_half"
    FULL_TIME = "full_time"


class MatchPlayPhase(str, Enum):
    """Section 13.9 match state lifecycle phases."""

    KICK_OFF = "kick_off"
    LIVE = "live"
    STOPPAGE = "stoppage"
    RESTART = "restart"
    FULL_TIME = "full_time"


class RestartType(str, Enum):
    """Set-piece and restart classifications."""

    KICK_OFF = "kick_off"
    THROW_IN = "throw_in"
    GOAL_KICK = "goal_kick"
    CORNER_KICK = "corner_kick"
    FREE_KICK = "free_kick"
    PENALTY = "penalty"


RESTART_REQUIRED_PHASES: frozenset[MatchPlayPhase] = frozenset(
    {MatchPlayPhase.KICK_OFF, MatchPlayPhase.STOPPAGE, MatchPlayPhase.RESTART}
)


class MatchClockState(BaseModel):
    """Separates simulation clock elapsed time from football match period state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period: MatchPeriod = MatchPeriod.PRE_MATCH
    period_elapsed_seconds: FiniteFloat = Field(default=0.0, ge=0.0)
    total_elapsed_seconds: FiniteFloat = Field(default=0.0, ge=0.0)
    nominal_half_seconds: FiniteFloat = Field(default=2700.0, gt=0.0)
    stoppage_time_seconds: FiniteFloat = Field(default=0.0, ge=0.0)
    is_stoppage_time: bool = False

    @property
    def display_minute(self) -> int:
        """Whole-minute football clock value for display."""
        if self.period == MatchPeriod.PRE_MATCH:
            return 0
        if self.period == MatchPeriod.HALF_TIME:
            return int(self.nominal_half_seconds // 60.0)
        if self.period == MatchPeriod.SECOND_HALF:
            half_minutes = int(self.nominal_half_seconds // 60.0)
            return half_minutes + int(self.period_elapsed_seconds // 60.0)
        if self.period == MatchPeriod.FULL_TIME:
            return 2 * int(self.nominal_half_seconds // 60.0)
        return int(self.period_elapsed_seconds // 60.0)


class RestartState(BaseModel):
    """Authoritative details for an active stoppage or restart."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    restart_type: RestartType
    team_id: str = Field(min_length=1)
    spot: Position2D
    taker_id: str | None = Field(default=None, min_length=1)


class PendingOffsideState(BaseModel):
    """Tracks attackers in an offside position when an open-play kick was released (§13.9)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passer_id: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    origin_tick: int = Field(ge=0)
    offside_candidate_ids: tuple[str, ...] = ()
    offside_line_x_m: FiniteFloat


class WorldState(BaseModel):
    """Immutable snapshot of the entire match world at a single simulation tick."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str = Field(min_length=1)
    tick: int = Field(default=0, ge=0)
    sequence_number: int = Field(default=0, ge=0)
    simulation_time_seconds: FiniteFloat = Field(default=0.0, ge=0.0)
    clock: MatchClockState = Field(default_factory=MatchClockState)
    play_phase: MatchPlayPhase = MatchPlayPhase.KICK_OFF
    restart: RestartState | None = None
    home_team_id: str = Field(min_length=1)
    away_team_id: str = Field(min_length=1)
    home_attacks_positive_x: bool = True
    home_score: int = Field(default=0, ge=0)
    away_score: int = Field(default=0, ge=0)
    ball: BallState = Field(default_factory=BallState)
    players: tuple[PlayerState, ...] = ()
    substitutions_used: dict[str, int] = Field(default_factory=dict)
    bench_players: dict[str, tuple[PlayerState, ...]] = Field(default_factory=dict)
    substituted_players: dict[str, tuple[PlayerState, ...]] = Field(default_factory=dict)
    pending_offside: PendingOffsideState | None = None

    @model_validator(mode="after")
    def _validate_world_invariants(self) -> "WorldState":
        self._validate_teams_and_players()
        self._validate_ball_references()
        self._validate_phase_and_orientation()
        return self

    def _validate_teams_and_players(self) -> None:
        if self.home_team_id == self.away_team_id:
            raise ValueError("home_team_id and away_team_id must be distinct.")
        if len(self.players) > 22:
            raise ValueError("WorldState supports at most 22 players.")
        seen_ids: set[str] = set()
        team_counts = {self.home_team_id: 0, self.away_team_id: 0}
        for player in self.players:
            if player.player_id in seen_ids:
                raise ValueError(f"Duplicate player_id {player.player_id!r}.")
            seen_ids.add(player.player_id)
            if player.team_id not in team_counts:
                raise ValueError(f"Unknown team_id {player.team_id!r} on player.")
            team_counts[player.team_id] += 1
            if team_counts[player.team_id] > 11:
                raise ValueError(f"Team {player.team_id!r} exceeds 11 players.")

    def _validate_ball_references(self) -> None:
        if self.ball.owner_id is not None:
            owner = self.get_player(self.ball.owner_id)
            if owner is None:
                raise ValueError("ball.owner_id must match a player in WorldState.")
            if owner.availability != PlayerAvailability.AVAILABLE:
                raise ValueError("Unavailable player cannot hold ball ownership.")
        if self.ball.last_touch_team_id is not None:
            if self.ball.last_touch_team_id not in {self.home_team_id, self.away_team_id}:
                raise ValueError("ball.last_touch_team_id must belong to a match team.")

    def _validate_phase_and_orientation(self) -> None:
        self._validate_restart_phase()
        if self.play_phase == MatchPlayPhase.LIVE:
            if self.ball.possession_state == BallPossessionState.DEAD:
                raise ValueError("Ball cannot be DEAD during LIVE play.")
        if self.play_phase == MatchPlayPhase.FULL_TIME:
            if self.clock.period != MatchPeriod.FULL_TIME:
                raise ValueError("FULL_TIME play_phase requires FULL_TIME clock period.")
            if self.ball.possession_state != BallPossessionState.DEAD:
                raise ValueError("Ball must be DEAD at FULL_TIME.")
        if self.clock.period == MatchPeriod.FIRST_HALF and not self.home_attacks_positive_x:
            raise ValueError("Home team must attack +x in FIRST_HALF.")
        if self.clock.period == MatchPeriod.SECOND_HALF and self.home_attacks_positive_x:
            raise ValueError("Home team must attack -x in SECOND_HALF.")

    def _validate_restart_phase(self) -> None:
        if self.play_phase not in RESTART_REQUIRED_PHASES:
            if self.restart is not None:
                raise ValueError("restart must be None when play is LIVE or FULL_TIME.")
            return
        if self.restart is None:
            raise ValueError(f"restart is required during {self.play_phase.value}.")
        if self.restart.team_id not in {self.home_team_id, self.away_team_id}:
            raise ValueError("restart.team_id must belong to a match team.")
        if self.play_phase == MatchPlayPhase.KICK_OFF:
            if self.restart.restart_type != RestartType.KICK_OFF:
                raise ValueError("KICK_OFF phase requires KICK_OFF restart_type.")
        if self.restart.taker_id is not None:
            taker = self.get_player(self.restart.taker_id)
            if taker is None or taker.team_id != self.restart.team_id:
                raise ValueError("restart.taker_id must belong to restart.team_id.")
            if taker.availability != PlayerAvailability.AVAILABLE:
                raise ValueError("restart.taker_id must refer to an available player.")

    @property
    def ball_owner_id(self) -> str | None:
        """Authoritative owner ID derived from BallState (None unless Controlled)."""
        return self.ball.owner_id

    def player_has_ball(self, player_id: str) -> bool:
        """Derive player possession flag solely from authoritative BallState."""
        return (
            self.ball.possession_state == BallPossessionState.CONTROLLED
            and self.ball.owner_id == player_id
        )

    def get_player(self, player_id: str) -> PlayerState | None:
        """Look up a player by ID, returning None if absent."""
        for player in self.players:
            if player.player_id == player_id:
                return player
        return None

    def players_for_team(self, team_id: str) -> tuple[PlayerState, ...]:
        """Return all players belonging to the requested team_id."""
        return tuple(player for player in self.players if player.team_id == team_id)

    def team_side(self, team_id: str) -> TeamSide:
        """Map a match team_id to HOME or AWAY."""
        if team_id == self.home_team_id:
            return TeamSide.HOME
        if team_id == self.away_team_id:
            return TeamSide.AWAY
        raise ValueError(f"Unknown team_id {team_id!r}.")

    def team_attacks_positive_x(self, team_id: str) -> bool:
        """Return True if the given team currently attacks toward +x."""
        return team_attacks_positive_x(
            self.team_side(team_id), self.home_attacks_positive_x
        )


def clamp_player_to_pitch(
    player: PlayerState, pitch: Pitch, margin_m: float = 0.0
) -> PlayerState:
    """Return a copy of player with coordinates clamped within pitch bounds."""
    clamped = pitch.clamp_position(player.position, margin_m=margin_m)
    if clamped.x == player.x and clamped.y == player.y:
        return player
    return player.model_copy(update={"x": clamped.x, "y": clamped.y})


def _validate_kickoff_positions(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    home_team_id: str,
    home_attacks_positive_x: bool,
    kickoff_team_id: str,
) -> None:
    for player in players:
        if not pitch.contains(player.position):
            raise ValueError(f"Player {player.player_id!r} lies outside pitch bounds.")
        side = TeamSide.HOME if player.team_id == home_team_id else TeamSide.AWAY
        if not pitch.is_in_own_half(player.position, side, home_attacks_positive_x):
            raise ValueError(f"Player {player.player_id!r} must start in own half.")
        if player.team_id != kickoff_team_id and pitch.is_in_center_circle(player.position):
            raise ValueError(
                f"Defending player {player.player_id!r} cannot start inside center circle."
            )


def create_kickoff_world_state(
    match_id: str,
    home_team_id: str,
    away_team_id: str,
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    period: MatchPeriod = MatchPeriod.FIRST_HALF,
    kickoff_team_id: str | None = None,
    taker_id: str | None = None,
    nominal_half_seconds: float = 2700.0,
    stoppage_time_seconds: float = 0.0,
) -> WorldState:
    """Build a validated kick-off WorldState for 22 initialized players."""
    if period not in {MatchPeriod.FIRST_HALF, MatchPeriod.SECOND_HALF}:
        raise ValueError("Kick-off period must be FIRST_HALF or SECOND_HALF.")
    if len(players) != 22:
        raise ValueError("Kick-off world state requires exactly 22 players.")
    home_attacks_pos = period == MatchPeriod.FIRST_HALF
    active_kickoff_team = kickoff_team_id or (
        home_team_id if period == MatchPeriod.FIRST_HALF else away_team_id
    )
    _validate_kickoff_positions(
        players, pitch, home_team_id, home_attacks_pos, active_kickoff_team
    )
    return WorldState(
        match_id=match_id,
        clock=MatchClockState(
            period=period,
            nominal_half_seconds=nominal_half_seconds,
            stoppage_time_seconds=stoppage_time_seconds,
        ),
        play_phase=MatchPlayPhase.KICK_OFF,
        restart=RestartState(
            restart_type=RestartType.KICK_OFF,
            team_id=active_kickoff_team,
            spot=pitch.center,
            taker_id=taker_id,
        ),
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        home_attacks_positive_x=home_attacks_pos,
        ball=BallState(
            x=pitch.center.x,
            y=pitch.center.y,
            possession_state=BallPossessionState.DEAD,
        ),
        players=players,
    )

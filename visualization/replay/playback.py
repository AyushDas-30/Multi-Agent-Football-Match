"""Authoritative replay trace construction and UI playback speed/pause state (§18)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import angle_difference, distance_2d, normalize_angle
from simulation.events.schemas import MatchEvent
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerState
from simulation.replay.player import create_replay_engine, step_replay_tick
from simulation.replay.schemas import MatchReplay
from simulation.world_state import MatchPlayPhase, WorldState

PLAYBACK_SPEED_FACTORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_EVENT_HISTORY_WINDOW = 10
DEFAULT_MAX_INTERP_JUMP_M = 4.5


class PlaybackFrame(BaseModel):
    """Single immutable visualization frame backed by authoritative simulation state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_index: int = Field(ge=0)
    total_frames: int = Field(ge=1)
    world: WorldState
    tick_events: tuple[MatchEvent, ...] = ()
    recent_events: tuple[MatchEvent, ...] = ()


class PlaybackController:
    """Pause/resume and playback-speed accumulator decoupled from rendering FPS (§24.3)."""

    def __init__(self, initial_speed: float = 1.0, paused: bool = False) -> None:
        if initial_speed not in PLAYBACK_SPEED_FACTORS:
            raise ValueError(
                f"initial_speed must be one of {PLAYBACK_SPEED_FACTORS}, got {initial_speed}."
            )
        self.paused = paused
        self._speed_index = PLAYBACK_SPEED_FACTORS.index(initial_speed)
        self._elapsed_accumulator = 0.0

    @property
    def speed(self) -> float:
        return PLAYBACK_SPEED_FACTORS[self._speed_index]

    def toggle_pause(self) -> bool:
        """Flip pause state cleanly without losing speed setting."""
        self.paused = not self.paused
        return self.paused

    def step_speed_up(self) -> float:
        """Increase playback speed one preset step."""
        self._speed_index = min(len(PLAYBACK_SPEED_FACTORS) - 1, self._speed_index + 1)
        return self.speed

    def step_speed_down(self) -> float:
        """Decrease playback speed one preset step."""
        self._speed_index = max(0, self._speed_index - 1)
        return self.speed

    def set_speed(self, multiplier: float) -> float:
        """Select exact supported playback speed multiplier."""
        if multiplier not in PLAYBACK_SPEED_FACTORS:
            raise ValueError(
                f"speed multiplier must be one of {PLAYBACK_SPEED_FACTORS}, got {multiplier}."
            )
        self._speed_index = PLAYBACK_SPEED_FACTORS.index(multiplier)
        return self.speed

    def advance_elapsed(
        self,
        real_dt_seconds: float,
        sim_dt_seconds: float,
        max_steps_per_frame: int = 8,
    ) -> int:
        """Convert elapsed wall time into integer simulation ticks to step this frame."""
        if self.paused or real_dt_seconds <= 0.0:
            return 0
        self._elapsed_accumulator += real_dt_seconds * self.speed
        steps = int(self._elapsed_accumulator / sim_dt_seconds)
        if steps <= 0:
            return 0
        capped_steps = min(steps, max_steps_per_frame)
        self._elapsed_accumulator -= steps * sim_dt_seconds
        return capped_steps

    def interpolation_alpha(self, sim_dt_seconds: float) -> float:
        """Return fractional sub-tick blend ratio in [0, 1] without changing state."""
        if self.paused or sim_dt_seconds <= 0.0:
            return 0.0
        return max(0.0, min(1.0, self._elapsed_accumulator / sim_dt_seconds))

    def reset_interpolation(self) -> None:
        """Discard sub-tick residual so seeks, restarts, and jumps never blend."""
        self._elapsed_accumulator = 0.0


def is_continuous_display_transition(
    prev_world: WorldState,
    next_world: WorldState,
    max_jump_m: float = DEFAULT_MAX_INTERP_JUMP_M,
) -> bool:
    """Return True when two consecutive snapshots can safely interpolate without teleport jumps."""
    if prev_world.clock.period != next_world.clock.period:
        return False
    if prev_world.play_phase != next_world.play_phase and (
        prev_world.play_phase != MatchPlayPhase.LIVE
        or next_world.play_phase != MatchPlayPhase.LIVE
    ):
        return False
    if prev_world.restart != next_world.restart:
        return False
    if distance_2d(prev_world.ball.position, next_world.ball.position) > max_jump_m:
        return False
    next_by_id = {player.player_id: player for player in next_world.players}
    for player in prev_world.players:
        other = next_by_id.get(player.player_id)
        if other is not None and distance_2d(player.position, other.position) > max_jump_m:
            return False
    return True


def _interpolate_player(
    prev_player: PlayerState, next_player: PlayerState, alpha: float
) -> PlayerState:
    if (
        prev_player.availability != PlayerAvailability.AVAILABLE
        or next_player.availability != PlayerAvailability.AVAILABLE
    ):
        return prev_player
    new_x = prev_player.x + (next_player.x - prev_player.x) * alpha
    new_y = prev_player.y + (next_player.y - prev_player.y) * alpha
    delta_angle = angle_difference(prev_player.facing_angle, next_player.facing_angle)
    new_angle = normalize_angle(prev_player.facing_angle + delta_angle * alpha)
    return prev_player.model_copy(update={"x": new_x, "y": new_y, "facing_angle": new_angle})


def interpolate_world_for_display(
    prev_world: WorldState,
    next_world: WorldState,
    alpha: float,
    max_jump_m: float = DEFAULT_MAX_INTERP_JUMP_M,
) -> WorldState:
    """Build a display-only interpolated WorldState between consecutive ticks."""
    clamped = max(0.0, min(1.0, alpha))
    if clamped <= 0.0 or not is_continuous_display_transition(
        prev_world, next_world, max_jump_m=max_jump_m
    ):
        return prev_world
    if clamped >= 1.0:
        return next_world

    next_by_id = {player.player_id: player for player in next_world.players}
    blended_players = tuple(
        _interpolate_player(player, next_by_id[player.player_id], clamped)
        if player.player_id in next_by_id
        else player
        for player in prev_world.players
    )
    blended_ball = prev_world.ball.model_copy(
        update={
            "x": prev_world.ball.x + (next_world.ball.x - prev_world.ball.x) * clamped,
            "y": prev_world.ball.y + (next_world.ball.y - prev_world.ball.y) * clamped,
            "height": max(
                0.0,
                prev_world.ball.height
                + (next_world.ball.height - prev_world.ball.height) * clamped,
            ),
        }
    )
    return prev_world.model_copy(update={"players": blended_players, "ball": blended_ball})


def build_replay_trace(
    replay: MatchReplay,
    event_window: int = DEFAULT_EVENT_HISTORY_WINDOW,
) -> tuple[PlaybackFrame, ...]:
    """Materialize navigable frames from recorded inputs via SimulationEngine (§17.3)."""
    pitch = Pitch(config=replay.metadata.config.pitch)
    engine = create_replay_engine(replay, pitch)
    total_frames = 1 + len(replay.tick_inputs) + (1 if replay.pending_substitutions else 0)

    frames: list[PlaybackFrame] = [
        PlaybackFrame(
            frame_index=0,
            total_frames=total_frames,
            world=replay.initial_world,
            tick_events=(),
            recent_events=(),
        )
    ]
    rolling_events: list[MatchEvent] = []
    for idx, record in enumerate(replay.tick_inputs, start=1):
        emitted, next_world = step_replay_tick(engine, record, replay, pitch)
        rolling_events.extend(emitted)
        frames.append(
            PlaybackFrame(
                frame_index=idx,
                total_frames=total_frames,
                world=next_world,
                tick_events=tuple(emitted),
                recent_events=tuple(rolling_events[-event_window:]),
            )
        )
    if replay.pending_substitutions:
        pending_events: list[MatchEvent] = []
        for sub in replay.pending_substitutions:
            sub_res, _ = engine.apply_manual_substitution(
                sub.team_id, sub.player_out_id, sub.player_in_id, reason=sub.reason
            )
            pending_events.extend(sub_res.events)
        rolling_events.extend(pending_events)
        frames.append(
            PlaybackFrame(
                frame_index=len(frames),
                total_frames=total_frames,
                world=engine.world,
                tick_events=tuple(pending_events),
                recent_events=tuple(rolling_events[-event_window:]),
            )
        )
    return tuple(frames)

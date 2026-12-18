"""Pitch-grid heatmap generation from authoritative WorldState snapshots (§15)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability
from simulation.world_state import WorldState


class HeatmapGrid(BaseModel):
    """Normalized 2D occupancy grid in canonical bottom-left pitch coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject_id: str = Field(min_length=1)
    nx: int = Field(ge=1)
    ny: int = Field(ge=1)
    cell_width_m: FiniteFloat = Field(gt=0.0)
    cell_height_m: FiniteFloat = Field(gt=0.0)
    sample_count: int = Field(ge=0)
    # Row-major [y_idx][x_idx] normalized so max cell == 1.0 when sample_count > 0.
    values: tuple[tuple[FiniteFloat, ...], ...]


def _bin_index(coord: float, extent: float, bins: int) -> int:
    ratio = max(0.0, min(0.999999, coord / extent))
    return int(ratio * bins)


def _normalize_grid(counts: list[list[int]]) -> tuple[tuple[float, ...], ...]:
    peak = max((val for row in counts for val in row), default=0)
    if peak <= 0:
        return tuple(tuple(0.0 for _ in row) for row in counts)
    return tuple(tuple(round(val / peak, 4) for val in row) for row in counts)


def compute_player_heatmap(
    snapshots: Sequence[WorldState],
    player_id: str,
    pitch: Pitch | None = None,
    *,
    nx: int = 21,
    ny: int = 14,
) -> HeatmapGrid:
    """Aggregate normalized occupancy grid for a single player across authoritative ticks."""
    active_pitch = pitch or Pitch()
    counts = [[0 for _ in range(nx)] for _ in range(ny)]
    samples = 0
    for world in snapshots:
        player = world.get_player(player_id)
        if player is None or player.availability != PlayerAvailability.AVAILABLE:
            continue
        ix = _bin_index(player.x, active_pitch.length_m, nx)
        iy = _bin_index(player.y, active_pitch.width_m, ny)
        counts[iy][ix] += 1
        samples += 1
    return HeatmapGrid(
        subject_id=player_id,
        nx=nx,
        ny=ny,
        cell_width_m=active_pitch.length_m / nx,
        cell_height_m=active_pitch.width_m / ny,
        sample_count=samples,
        values=_normalize_grid(counts),
    )


def compute_team_heatmap(
    snapshots: Sequence[WorldState],
    team_id: str,
    pitch: Pitch | None = None,
    *,
    nx: int = 21,
    ny: int = 14,
) -> HeatmapGrid:
    """Aggregate normalized occupancy grid for all active players of a team."""
    active_pitch = pitch or Pitch()
    counts = [[0 for _ in range(nx)] for _ in range(ny)]
    samples = 0
    for world in snapshots:
        for player in world.players_for_team(team_id):
            if player.availability != PlayerAvailability.AVAILABLE:
                continue
            ix = _bin_index(player.x, active_pitch.length_m, nx)
            iy = _bin_index(player.y, active_pitch.width_m, ny)
            counts[iy][ix] += 1
            samples += 1
    return HeatmapGrid(
        subject_id=team_id,
        nx=nx,
        ny=ny,
        cell_width_m=active_pitch.length_m / nx,
        cell_height_m=active_pitch.width_m / ny,
        sample_count=samples,
        values=_normalize_grid(counts),
    )

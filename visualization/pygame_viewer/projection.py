"""Pure Cartesian pitch-to-screen projection and viewport geometry (§13.1, §17.3)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import Position2D
from simulation.pitch import Pitch


class ViewportConfig(BaseModel):
    """Display layout geometry for the 2D match viewer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_width: int = Field(default=1240, ge=640)
    window_height: int = Field(default=760, ge=420)
    hud_height_px: int = Field(default=84, ge=48)
    event_panel_width_px: int = Field(default=280, ge=160)
    margin_px: int = Field(default=28, ge=8)
    fps_limit: int = Field(default=60, ge=10)
    player_radius_px: int = Field(default=9, ge=4)
    possession_ring_radius_px: int = Field(default=14, ge=6)
    ball_base_radius_px: int = Field(default=5, ge=3)


class PitchTransform:
    """Aspect-preserving mapping from canonical pitch metres to Pygame screen pixels."""

    def __init__(
        self,
        pitch: Pitch | None = None,
        viewport: ViewportConfig | None = None,
    ) -> None:
        self.pitch = pitch or Pitch()
        self.viewport = viewport or ViewportConfig()
        avail_w = max(
            100,
            self.viewport.window_width
            - self.viewport.event_panel_width_px
            - 2 * self.viewport.margin_px,
        )
        avail_h = max(
            100,
            self.viewport.window_height
            - self.viewport.hud_height_px
            - 2 * self.viewport.margin_px,
        )
        self.pixels_per_meter = min(
            avail_w / self.pitch.length_m,
            avail_h / self.pitch.width_m,
        )
        self.pitch_pixel_width = int(round(self.pitch.length_m * self.pixels_per_meter))
        self.pitch_pixel_height = int(round(self.pitch.width_m * self.pixels_per_meter))
        self.origin_x = self.viewport.margin_px + (avail_w - self.pitch_pixel_width) // 2
        self.origin_y = (
            self.viewport.hud_height_px
            + self.viewport.margin_px
            + (avail_h - self.pitch_pixel_height) // 2
        )

    def meters_to_pixels(self, meters: float) -> int:
        """Convert a pitch distance in metres to an integer pixel span."""
        return int(round(meters * self.pixels_per_meter))

    def world_to_screen(self, position: Position2D) -> tuple[int, int]:
        """Project canonical bottom-left pitch coordinates (+x East, +y North) to screen."""
        px = self.origin_x + int(round(position.x * self.pixels_per_meter))
        # Screen +y points downward while world +y points North.
        py = self.origin_y + int(
            round((self.pitch.width_m - position.y) * self.pixels_per_meter)
        )
        return (px, py)

    def box_to_screen_rect(
        self, x_min_m: float, x_max_m: float, y_min_m: float, y_max_m: float
    ) -> tuple[int, int, int, int]:
        """Project world rectangle [x_min..x_max, y_min..y_max] to (left, top, w, h)."""
        left, bottom = self.world_to_screen(Position2D(x=x_min_m, y=y_min_m))
        right, top = self.world_to_screen(Position2D(x=x_max_m, y=y_max_m))
        return (left, top, max(1, right - left), max(1, bottom - top))

    def ball_radius_px(self, height_m: float) -> int:
        """Scale apparent ball radius slightly for airborne visibility only."""
        lift_px = min(5, int(round(height_m * 1.1)))
        return self.viewport.ball_base_radius_px + lift_px

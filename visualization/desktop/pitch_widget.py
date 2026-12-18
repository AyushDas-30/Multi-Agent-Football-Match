"""Stateless PySide6 QPainter 2D pitch widget consuming authoritative snapshots (§17.3)."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from backend.api.schemas.api_models import LineupPreviewPlayer
from simulation.ball_state import BallPossessionState
from simulation.coordinates import Position2D
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.world_state import WorldState
from visualization.pygame_viewer.projection import PitchTransform, ViewportConfig

_BG_COLOR = QColor(18, 24, 30)
_TURF_DARK = QColor(33, 108, 56)
_TURF_LIGHT = QColor(39, 120, 63)
_LINE_COLOR = QColor(238, 244, 240)
_HOME_OUTFIELD = QColor(52, 136, 238)
_HOME_GK = QColor(235, 188, 54)
_AWAY_OUTFIELD = QColor(222, 68, 72)
_AWAY_GK = QColor(236, 122, 42)
_POSSESSION_RING = QColor(255, 224, 72)
_SELECTED_RING = QColor(88, 230, 255)


class PitchCanvasWidget(QWidget):
    """Aspect-preserving Cartesian pitch renderer for live, preview, and replay frames."""

    playerSelected = Signal(str)

    def __init__(self, pitch: Pitch | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.pitch = pitch or Pitch()
        self._world: WorldState | None = None
        self._preview_players: tuple[LineupPreviewPlayer, ...] = ()
        self._selected_player_id: str | None = None
        self._screen_positions: dict[str, tuple[int, int]] = {}
        self.setMinimumSize(420, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_world(self, world: WorldState | None) -> None:
        """Render an authoritative WorldState snapshot."""
        self._world = world
        self._preview_players = ()
        self.update()

    def set_preview_slots(
        self,
        home_slots: tuple[LineupPreviewPlayer, ...],
        away_slots: tuple[LineupPreviewPlayer, ...],
    ) -> None:
        """Render a tactical/formation lineup preview without simulation state."""
        self._world = None
        self._preview_players = home_slots + away_slots
        self.update()

    def set_selected_player(self, player_id: str | None) -> None:
        self._selected_player_id = player_id
        self.update()

    def _current_transform(self) -> PitchTransform:
        w = max(640, self.width())
        h = max(420, self.height())
        viewport = ViewportConfig(
            window_width=w,
            window_height=h,
            hud_height_px=48,
            event_panel_width_px=160,
            margin_px=12,
        )
        # Re-center across full widget canvas without Pygame's HUD/event chrome offsets.
        transform = PitchTransform(self.pitch, viewport)
        avail_w = max(100, self.width() - 24)
        avail_h = max(100, self.height() - 24)
        ppm = min(avail_w / self.pitch.length_m, avail_h / self.pitch.width_m)
        transform.pixels_per_meter = ppm
        transform.pitch_pixel_width = int(round(self.pitch.length_m * ppm))
        transform.pitch_pixel_height = int(round(self.pitch.width_m * ppm))
        transform.origin_x = 12 + (avail_w - transform.pitch_pixel_width) // 2
        transform.origin_y = 12 + (avail_h - transform.pitch_pixel_height) // 2
        return transform

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._screen_positions:
            click = event.position()
            nearest_id: str | None = None
            nearest_dist = 24.0
            for pid, (px, py) in self._screen_positions.items():
                dist = math.hypot(click.x() - px, click.y() - py)
                if dist <= nearest_dist:
                    nearest_dist = dist
                    nearest_id = pid
            if nearest_id is not None:
                self._selected_player_id = nearest_id
                self.playerSelected.emit(nearest_id)
                self.update()
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), _BG_COLOR)
        transform = self._current_transform()
        self._draw_pitch(painter, transform)
        self._screen_positions.clear()
        if self._world is not None:
            self._draw_world_players(painter, transform, self._world)
            self._draw_ball(painter, transform, self._world)
        elif self._preview_players:
            self._draw_preview_players(painter, transform)
        painter.end()

    def _draw_pitch(self, painter: QPainter, tr: PitchTransform) -> None:
        pitch_rect = QRectF(tr.origin_x, tr.origin_y, tr.pitch_pixel_width, tr.pitch_pixel_height)
        painter.fillRect(pitch_rect, _TURF_DARK)
        stripe_w = self.pitch.length_m / 10.0
        for idx in range(0, 10, 2):
            sx, sy, sw, sh = tr.box_to_screen_rect(idx * stripe_w, (idx + 1) * stripe_w, 0.0, self.pitch.width_m)
            painter.fillRect(QRectF(sx, sy, sw, sh), _TURF_LIGHT)

        painter.setPen(QPen(_LINE_COLOR, 2))
        painter.drawRect(pitch_rect)
        top_mid = tr.world_to_screen(Position2D(x=self.pitch.halfway_x, y=self.pitch.width_m))
        bot_mid = tr.world_to_screen(Position2D(x=self.pitch.halfway_x, y=0.0))
        painter.drawLine(top_mid[0], top_mid[1], bot_mid[0], bot_mid[1])

        cx, cy = tr.world_to_screen(self.pitch.center)
        circle_r = tr.meters_to_pixels(self.pitch.config.center_circle_radius_m)
        painter.drawEllipse(QPointF(cx, cy), circle_r, circle_r)
        for box in (
            self.pitch.west_penalty_area,
            self.pitch.east_penalty_area,
            self.pitch.west_goal_area,
            self.pitch.east_goal_area,
        ):
            bx, by, bw, bh = tr.box_to_screen_rect(box.x_min, box.x_max, box.y_min, box.y_max)
            painter.drawRect(QRectF(bx, by, bw, bh))
        for spot in (self.pitch.west_penalty_spot, self.pitch.east_penalty_spot):
            px, py = tr.world_to_screen(spot)
            painter.drawEllipse(QPointF(px, py), 2.5, 2.5)
        for goal in (self.pitch.west_goal, self.pitch.east_goal):
            g_top = tr.world_to_screen(Position2D(x=goal.goal_line_x, y=goal.y_max))
            g_bot = tr.world_to_screen(Position2D(x=goal.goal_line_x, y=goal.y_min))
            depth = tr.meters_to_pixels(1.8)
            gx = g_top[0] - depth if goal.goal_line_x <= 0.0 else g_top[0]
            painter.setPen(QPen(QColor(220, 232, 228), 2))
            painter.drawRect(QRectF(gx, g_top[1], depth, max(2, g_bot[1] - g_top[1])))

    def _draw_world_players(
        self, painter: QPainter, tr: PitchTransform, world: WorldState
    ) -> None:
        owner_id = (
            world.ball.owner_id
            if world.ball.possession_state == BallPossessionState.CONTROLLED
            else None
        )
        radius = max(7.0, tr.meters_to_pixels(0.8))
        font = QFont("Sans", max(7, int(radius * 0.68)))
        painter.setFont(font)
        for p in world.players:
            if p.availability != PlayerAvailability.AVAILABLE:
                continue
            self._draw_single_marker(
                painter=painter,
                tr=tr,
                player_id=p.player_id,
                pos=p.position,
                is_home=p.team_id == world.home_team_id,
                is_gk=p.role == PlayerRole.GK,
                label=p.role.value.upper()[:2],
                facing_angle=p.facing_angle,
                has_ball=p.player_id == owner_id,
                yellow_cards=p.yellow_cards,
                radius=radius,
            )

    def _draw_preview_players(self, painter: QPainter, tr: PitchTransform) -> None:
        home_team = self._preview_players[0].team_id if self._preview_players else "home"
        radius = max(8.0, tr.meters_to_pixels(0.9))
        painter.setFont(QFont("Sans", max(7, int(radius * 0.68))))
        for item in self._preview_players:
            self._draw_single_marker(
                painter=painter,
                tr=tr,
                player_id=item.player_id,
                pos=Position2D(x=item.x, y=item.y),
                is_home=item.team_id == home_team,
                is_gk=item.role == PlayerRole.GK,
                label=item.role.value.upper()[:2],
                facing_angle=0.0 if item.team_id == home_team else math.pi,
                has_ball=False,
                yellow_cards=0,
                radius=radius,
            )

    def _draw_single_marker(
        self,
        *,
        painter: QPainter,
        tr: PitchTransform,
        player_id: str,
        pos: Position2D,
        is_home: bool,
        is_gk: bool,
        label: str,
        facing_angle: float | None,
        has_ball: bool,
        yellow_cards: int,
        radius: float,
    ) -> None:
        px, py = tr.world_to_screen(pos)
        self._screen_positions[player_id] = (px, py)
        if has_ball:
            painter.setPen(QPen(_POSSESSION_RING, 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(px, py), radius + 4.5, radius + 4.5)
        if player_id == self._selected_player_id:
            painter.setPen(QPen(_SELECTED_RING, 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(px, py), radius + 7.0, radius + 7.0)

        fill = (_HOME_GK if is_gk else _HOME_OUTFIELD) if is_home else (_AWAY_GK if is_gk else _AWAY_OUTFIELD)
        painter.setPen(QPen(QColor(15, 18, 24), 1.5))
        painter.setBrush(QBrush(fill))
        painter.drawEllipse(QPointF(px, py), radius, radius)

        if facing_angle is not None:
            hx = px + math.cos(facing_angle) * (radius + 4.0)
            hy = py - math.sin(facing_angle) * (radius + 4.0)
            painter.setPen(QPen(_LINE_COLOR, 1.5))
            painter.drawLine(QPointF(px, py), QPointF(hx, hy))

        painter.setPen(QPen(QColor(250, 252, 255)))
        painter.drawText(
            QRectF(px - radius, py - radius, 2 * radius, 2 * radius),
            Qt.AlignmentFlag.AlignCenter,
            label,
        )
        if yellow_cards > 0:
            painter.fillRect(QRectF(px + radius - 4, py - radius - 2, 5, 7), QColor(248, 212, 56))

    def _draw_ball(self, painter: QPainter, tr: PitchTransform, world: WorldState) -> None:
        bx, by = tr.world_to_screen(world.ball.position)
        r = float(tr.ball_radius_px(world.ball.height))
        if world.ball.height > 0.2:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(12, 20, 14, 150)))
            painter.drawEllipse(QPointF(bx + 2, by + 3), r, r)
        painter.setPen(QPen(QColor(20, 20, 20), 1.2))
        painter.setBrush(QBrush(QColor(252, 252, 252)))
        painter.drawEllipse(QPointF(bx, by), r, r)

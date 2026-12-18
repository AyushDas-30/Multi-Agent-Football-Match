"""Pure PySide6 QPainter widgets for heatmaps, passing networks, shot maps, and bar charts."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from analytics.heatmaps.generator import HeatmapGrid
from analytics.passing_networks.network import TeamPassingNetwork
from analytics.reports.match_analytics import ShotMapPoint
from simulation.coordinates import Position2D
from simulation.pitch import Pitch
from visualization.pygame_viewer.projection import PitchTransform, ViewportConfig

_BG = QColor(18, 24, 30)
_TURF = QColor(30, 86, 48)
_LINE = QColor(220, 232, 226)
_HOME = QColor(64, 152, 245)
_AWAY = QColor(232, 82, 88)
_TEXT = QColor(232, 238, 245)
_THRESH = QColor(250, 198, 72)


class AnalyticsCanvasWidget(QWidget):
    """Renders heatmap density, directed passing network, and xG-sized shot map on a pitch."""

    def __init__(self, pitch: Pitch | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.pitch = pitch or Pitch()
        self._mode = "heatmap"
        self._heatmap: HeatmapGrid | None = None
        self._network: TeamPassingNetwork | None = None
        self._shots: tuple[ShotMapPoint, ...] = ()
        self._home_team_id = "home"
        self.setMinimumSize(360, 230)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_overlay(
        self,
        *,
        mode: str,
        heatmap: HeatmapGrid | None = None,
        network: TeamPassingNetwork | None = None,
        shots: Sequence[ShotMapPoint] = (),
        home_team_id: str = "home",
    ) -> None:
        self._mode = mode
        self._heatmap = heatmap
        self._network = network
        self._shots = tuple(shots)
        self._home_team_id = home_team_id
        self.update()

    def _transform(self) -> PitchTransform:
        w = max(640, self.width())
        h = max(420, self.height())
        tr = PitchTransform(self.pitch, ViewportConfig(window_width=w, window_height=h))
        avail_w = max(100, self.width() - 24)
        avail_h = max(100, self.height() - 24)
        ppm = min(avail_w / self.pitch.length_m, avail_h / self.pitch.width_m)
        tr.pixels_per_meter = ppm
        tr.pitch_pixel_width = int(round(self.pitch.length_m * ppm))
        tr.pitch_pixel_height = int(round(self.pitch.width_m * ppm))
        tr.origin_x = 12 + (avail_w - tr.pitch_pixel_width) // 2
        tr.origin_y = 12 + (avail_h - tr.pitch_pixel_height) // 2
        return tr

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), _BG)
        tr = self._transform()
        pitch_rect = QRectF(tr.origin_x, tr.origin_y, tr.pitch_pixel_width, tr.pitch_pixel_height)
        painter.fillRect(pitch_rect, _TURF)
        painter.setPen(QPen(_LINE, 1.5))
        painter.drawRect(pitch_rect)
        mid_top = tr.world_to_screen(Position2D(x=self.pitch.halfway_x, y=self.pitch.width_m))
        mid_bot = tr.world_to_screen(Position2D(x=self.pitch.halfway_x, y=0.0))
        painter.drawLine(mid_top[0], mid_top[1], mid_bot[0], mid_bot[1])

        if self._mode == "heatmap" and self._heatmap is not None:
            self._draw_heatmap(painter, tr, self._heatmap)
        elif self._mode == "network" and self._network is not None:
            self._draw_network(painter, tr, self._network)
        elif self._mode == "shots":
            self._draw_shots(painter, tr)
        painter.end()

    def _draw_heatmap(self, painter: QPainter, tr: PitchTransform, grid: HeatmapGrid) -> None:
        cw = grid.cell_width_m
        ch = grid.cell_height_m
        for iy, row in enumerate(grid.values):
            for ix, val in enumerate(row):
                if val <= 0.0:
                    continue
                sx, sy, sw, sh = tr.box_to_screen_rect(
                    ix * cw, (ix + 1) * cw, iy * ch, (iy + 1) * ch
                )
                alpha = int(min(220, max(25, val * 215)))
                color = QColor(int(255 * val), int(180 * (1.0 - 0.5 * val)), 40, alpha)
                painter.fillRect(QRectF(sx, sy, sw + 0.5, sh + 0.5), color)

    def _draw_network(
        self, painter: QPainter, tr: PitchTransform, net: TeamPassingNetwork
    ) -> None:
        node_map = {n.player_id: n for n in net.nodes}
        for edge in net.edges:
            src = node_map.get(edge.source_player_id)
            dst = node_map.get(edge.target_player_id)
            if src is None or dst is None:
                continue
            p1 = tr.world_to_screen(Position2D(x=src.mean_x_m, y=src.mean_y_m))
            p2 = tr.world_to_screen(Position2D(x=dst.mean_x_m, y=dst.mean_y_m))
            painter.setPen(QPen(QColor(245, 224, 96, 200), min(6.0, 1.2 + edge.pass_count * 0.9)))
            painter.drawLine(p1[0], p1[1], p2[0], p2[1])
        painter.setFont(QFont("Sans", 8))
        for node in net.nodes:
            px, py = tr.world_to_screen(Position2D(x=node.mean_x_m, y=node.mean_y_m))
            rad = min(16.0, 6.0 + (node.passes_sent + node.passes_received) * 0.7)
            painter.setPen(QPen(_LINE, 1.2))
            painter.setBrush(QBrush(_HOME))
            painter.drawEllipse(QPointF(px, py), rad, rad)

    def _draw_shots(self, painter: QPainter, tr: PitchTransform) -> None:
        for shot in self._shots:
            px, py = tr.world_to_screen(Position2D(x=shot.x_m, y=shot.y_m))
            rad = 4.5 + shot.xg * 14.0
            fill = _HOME if shot.team_id == self._home_team_id else _AWAY
            outline = QColor(110, 240, 140) if shot.outcome == "goal" else _LINE
            painter.setPen(QPen(outline, 2.0))
            painter.setBrush(QBrush(fill))
            painter.drawEllipse(QPointF(px, py), rad, rad)


class MetricBarChartWidget(QWidget):
    """Simple QPainter bar chart comparing experiment arms with optional threshold line."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = ""
        self._bars: tuple[tuple[str, float], ...] = ()
        self._threshold: float | None = None
        self.setMinimumHeight(200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(
        self, title: str, bars: Sequence[tuple[str, float]], *, threshold: float | None = None
    ) -> None:
        self._title = title
        self._bars = tuple(bars)
        self._threshold = threshold
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), _BG)
        painter.setPen(QPen(_TEXT))
        painter.setFont(QFont("Sans", 10, QFont.Weight.Bold))
        painter.drawText(QRectF(12, 6, self.width() - 24, 22), Qt.AlignmentFlag.AlignLeft, self._title)

        if not self._bars:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No numeric comparison bars.")
            painter.end()
            return

        left, right, top, bottom = 36, 18, 36, 40
        plot_w = max(40, self.width() - left - right)
        plot_h = max(40, self.height() - top - bottom)
        peak = max([v for _, v in self._bars] + ([self._threshold] if self._threshold is not None else []) + [0.05])
        step_w = plot_w / len(self._bars)
        bar_w = max(14.0, step_w * 0.56)

        painter.setFont(QFont("Sans", 8))
        for idx, (label, val) in enumerate(self._bars):
            frac = max(0.0, val / peak)
            bh = frac * plot_h
            bx = left + idx * step_w + (step_w - bar_w) / 2.0
            by = top + plot_h - bh
            color = QColor(90, 210, 130) if (self._threshold is not None and val <= self._threshold) else _HOME
            painter.fillRect(QRectF(bx, by, bar_w, bh), color)
            painter.setPen(QPen(_TEXT))
            painter.drawText(QRectF(bx - 6, by - 16, bar_w + 12, 14), Qt.AlignmentFlag.AlignCenter, f"{val:.3f}")
            painter.drawText(QRectF(left + idx * step_w, top + plot_h + 6, step_w, 24), Qt.AlignmentFlag.AlignCenter, label[:14])

        if self._threshold is not None:
            ty = top + plot_h - (self._threshold / peak) * plot_h
            pen = QPen(_THRESH, 1.8, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(left, ty), QPointF(left + plot_w, ty))
            painter.drawText(QPointF(left + 4, ty - 5), f"max {self._threshold:.2f}")
        painter.end()

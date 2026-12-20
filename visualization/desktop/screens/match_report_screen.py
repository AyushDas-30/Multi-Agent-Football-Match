"""Screen 6: Post-match report, team/player statistics, key events, and replay player (§17.2)."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from analytics.reports.match_analytics import MatchAnalyticsReport
from backend.api.schemas.api_models import MatchStateResponse, MatchStatisticsResponse
from simulation.events.schemas import MatchEvent
from visualization.desktop.analytics_canvas import AnalyticsCanvasWidget
from visualization.desktop.client import BackendBridge
from visualization.desktop.pitch_widget import PitchCanvasWidget
from visualization.pygame_viewer.hud import build_hud_snapshot, format_event_line
from visualization.replay.playback import (
    PLAYBACK_SPEED_FACTORS,
    PlaybackController,
    PlaybackFrame,
    build_replay_trace,
    interpolate_world_for_display,
    is_continuous_display_transition,
)


class MatchReportScreen(QWidget):
    """Screen 6 final report, team/player summaries, key events, and interactive replay."""

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._match_id: str | None = None
        self._frames: tuple[PlaybackFrame, ...] = ()
        self._frame_idx: int = 0
        self._sim_dt: float = 0.05
        self._analytics: MatchAnalyticsReport | None = None
        self.replay_controller = PlaybackController(initial_speed=1.0, paused=True)
        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(40)
        self._replay_timer.timeout.connect(self._on_replay_timer)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self.summary_label = QLabel("Match Report (select or finish a match)")
        self.summary_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        root.addWidget(self.summary_label)

        self.tabs = QTabWidget()

        stats_tab = QWidget()
        s_lay = QVBoxLayout(stats_tab)
        self.team_table = QTableWidget(7, 3)
        self.team_table.setHorizontalHeaderLabels(["Metric", "Home", "Away"])
        self.player_table = QTableWidget(0, 8)
        self.player_table.setHorizontalHeaderLabels(
            ["Player", "Team", "Role", "Stamina", "Passes", "Shots", "Goals", "Cards/Fouls"]
        )
        s_lay.addWidget(QLabel("Team Summary"))
        s_lay.addWidget(self.team_table)
        s_lay.addWidget(QLabel("Player Contributions"))
        s_lay.addWidget(self.player_table, stretch=1)
        self.tabs.addTab(stats_tab, "Match Report & Stats")

        events_tab = QWidget()
        e_lay = QVBoxLayout(events_tab)
        self.key_events_list = QListWidget()
        e_lay.addWidget(QLabel("Chronological Match Events"))
        e_lay.addWidget(self.key_events_list)
        self.tabs.addTab(events_tab, "Key Events")

        replay_tab = QWidget()
        r_lay = QVBoxLayout(replay_tab)
        r_ctrl = QHBoxLayout()
        self.replay_load_btn = QPushButton("Load Replay")
        self.replay_load_btn.clicked.connect(self.load_replay)
        self.replay_play_btn = QPushButton("Play")
        self.replay_play_btn.clicked.connect(self.toggle_replay)
        self.replay_reset_btn = QPushButton("Reset")
        self.replay_reset_btn.clicked.connect(self.reset_replay)
        self.replay_speed_combo = QComboBox()
        for spd in PLAYBACK_SPEED_FACTORS:
            self.replay_speed_combo.addItem(f"{spd:.2f}x", spd)
        self.replay_speed_combo.setCurrentIndex(PLAYBACK_SPEED_FACTORS.index(1.0))
        self.replay_speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        self.replay_frame_lbl = QLabel("Frame: 0/0")
        r_ctrl.addWidget(self.replay_load_btn)
        r_ctrl.addWidget(self.replay_play_btn)
        r_ctrl.addWidget(self.replay_reset_btn)
        r_ctrl.addWidget(self.replay_speed_combo)
        r_ctrl.addWidget(self.replay_frame_lbl)
        r_ctrl.addStretch(1)

        self.replay_slider = QSlider(Qt.Orientation.Horizontal)
        self.replay_slider.setRange(0, 0)
        self.replay_slider.valueChanged.connect(self._on_slider_seek)
        self.replay_pitch = PitchCanvasWidget()
        r_lay.addLayout(r_ctrl)
        r_lay.addWidget(self.replay_slider)
        r_lay.addWidget(self.replay_pitch, stretch=1)
        self.tabs.addTab(replay_tab, "Match Replay")

        analytics_tab = QWidget()
        a_lay = QVBoxLayout(analytics_tab)
        a_ctrl = QHBoxLayout()
        self.analytics_mode_combo = QComboBox()
        self.analytics_mode_combo.addItem("Home Heatmap", ("heatmap", "home"))
        self.analytics_mode_combo.addItem("Away Heatmap", ("heatmap", "away"))
        self.analytics_mode_combo.addItem("Home Pass Network", ("network", "home"))
        self.analytics_mode_combo.addItem("Away Pass Network", ("network", "away"))
        self.analytics_mode_combo.addItem("Shot Map (xG)", ("shots", "all"))
        self.analytics_mode_combo.currentIndexChanged.connect(lambda _i=0: self._render_analytics_overlay())
        self.xg_summary_lbl = QLabel("xG / xA: -")
        a_ctrl.addWidget(self.analytics_mode_combo)
        a_ctrl.addWidget(self.xg_summary_lbl, stretch=1)
        self.analytics_canvas = AnalyticsCanvasWidget()
        self.ratings_table = QTableWidget(0, 6)
        self.ratings_table.setHorizontalHeaderLabels(
            ["Player", "Role", "Rating", "Offense", "Defense", "Possession"]
        )
        a_lay.addLayout(a_ctrl)
        a_lay.addWidget(self.analytics_canvas, stretch=2)
        a_lay.addWidget(QLabel("Role-Aware Explainable Player Ratings (§15.2)"))
        a_lay.addWidget(self.ratings_table, stretch=1)
        self.tabs.addTab(analytics_tab, "Analytics")

        root.addWidget(self.tabs, stretch=1)

    def load_match_report(self, match_id: str) -> None:
        """Fetch authoritative match state, events, statistics, and replay trace."""
        self._replay_timer.stop()
        self._match_id = match_id
        state = self.bridge.get_match(match_id)
        events = self.bridge.get_match_events(match_id)
        stats = self.bridge.get_match_statistics(match_id)
        self._render_summary(state)
        self._render_tables(stats)
        self._render_events(events)
        self._analytics = self.bridge.get_match_analytics(match_id)
        self._render_analytics()
        self.load_replay()

    def _render_analytics(self) -> None:
        report = self._analytics
        if report is None:
            return
        h, a = report.home_analytics, report.away_analytics
        self.xg_summary_lbl.setText(
            f"xG: {h.xg:.2f} - {a.xg:.2f} | xA: {h.xa:.2f} - {a.xa:.2f} | "
            f"Prog Passes: {h.progressive_passes}-{a.progressive_passes} | Model: {report.xg_model.model_version}"
        )
        self.ratings_table.setRowCount(len(report.player_ratings))
        for r_idx, pr in enumerate(report.player_ratings):
            vals = (
                pr.player_name,
                pr.role.value.upper(),
                f"{pr.overall_rating:.2f}",
                f"{pr.offensive_score:.2f}",
                f"{pr.defensive_score:.2f}",
                f"{pr.possession_score:.2f}",
            )
            for c_idx, val in enumerate(vals):
                self.ratings_table.setItem(r_idx, c_idx, QTableWidgetItem(val))
        self._render_analytics_overlay()

    def _render_analytics_overlay(self) -> None:
        report = self._analytics
        if report is None:
            return
        mode, side = self.analytics_mode_combo.currentData()
        heatmap = report.home_heatmap if side == "home" else report.away_heatmap
        network = report.home_passing_network if side == "home" else report.away_passing_network
        self.analytics_canvas.set_overlay(
            mode=mode,
            heatmap=heatmap,
            network=network,
            shots=report.shot_map,
            home_team_id=report.home_analytics.team_id,
        )

    def _render_summary(self, state: MatchStateResponse) -> None:
        h = state.statistics.home_stats
        a = state.statistics.away_stats
        self.summary_label.setText(
            f"Final / Snapshot Report: {h.team_name} {h.score} - {a.score} {a.team_name} "
            f"| Tick {state.tick} | Status: {state.status.value} | Seed: {state.seed}"
        )

    def _render_tables(self, stats: MatchStatisticsResponse) -> None:
        team_rows = (
            ("Score", str(stats.home_stats.score), str(stats.away_stats.score)),
            ("Possession", f"{stats.home_stats.possession_pct:.1f}%", f"{stats.away_stats.possession_pct:.1f}%"),
            ("Passes", f"{stats.home_stats.passes_completed}/{stats.home_stats.passes_attempted}", f"{stats.away_stats.passes_completed}/{stats.away_stats.passes_attempted}"),
            ("Shots (On Target)", f"{stats.home_stats.shots} ({stats.home_stats.shots_on_target})", f"{stats.away_stats.shots} ({stats.away_stats.shots_on_target})"),
            ("Fouls", str(stats.home_stats.fouls), str(stats.away_stats.fouls)),
            ("Offsides", str(stats.home_stats.offsides), str(stats.away_stats.offsides)),
            ("Substitutions", str(stats.home_stats.substitutions), str(stats.away_stats.substitutions)),
        )
        for row_idx, (metric, hv, av) in enumerate(team_rows):
            self.team_table.setItem(row_idx, 0, QTableWidgetItem(metric))
            self.team_table.setItem(row_idx, 1, QTableWidgetItem(hv))
            self.team_table.setItem(row_idx, 2, QTableWidgetItem(av))

        self.player_table.setRowCount(len(stats.player_stats))
        for r_idx, p in enumerate(stats.player_stats):
            cards = f"Y:{p.yellow_cards} R:{int(p.red_card)} F:{p.fouls}"
            vals = (
                p.player_name,
                p.team_id,
                p.role.value.upper(),
                f"{p.stamina:.1f}%",
                str(p.passes),
                str(p.shots),
                str(p.goals),
                cards,
            )
            for c_idx, val in enumerate(vals):
                self.player_table.setItem(r_idx, c_idx, QTableWidgetItem(val))

    def _render_events(self, events: tuple[MatchEvent, ...]) -> None:
        self.key_events_list.clear()
        for evt in events:
            self.key_events_list.addItem(format_event_line(evt))

    def load_replay(self) -> None:
        if self._match_id is None:
            return
        replay = self.bridge.get_match_replay(self._match_id)
        self._sim_dt = replay.metadata.dt_seconds
        self._frames = build_replay_trace(replay)
        self._frame_idx = 0
        self.replay_controller.paused = True
        self.replay_controller.reset_interpolation()
        self.replay_play_btn.setText("Play")
        self.replay_slider.blockSignals(True)
        self.replay_slider.setRange(0, max(0, len(self._frames) - 1))
        self.replay_slider.setValue(0)
        self.replay_slider.blockSignals(False)
        self._show_frame(0)

    def toggle_replay(self) -> None:
        if not self._frames:
            return
        paused = self.replay_controller.toggle_pause()
        self.replay_controller.reset_interpolation()
        if paused:
            self._replay_timer.stop()
            self.replay_play_btn.setText("Play")
        else:
            if self._frame_idx >= len(self._frames) - 1:
                self._frame_idx = 0
                self.replay_slider.blockSignals(True)
                self.replay_slider.setValue(0)
                self.replay_slider.blockSignals(False)
                self._show_frame(0)
            self._replay_timer.start()
            self.replay_play_btn.setText("Pause")

    def reset_replay(self) -> None:
        self._replay_timer.stop()
        self.replay_controller.paused = True
        self.replay_controller.reset_interpolation()
        self.replay_play_btn.setText("Play")
        self._frame_idx = 0
        self.replay_slider.setValue(0)
        self._show_frame(0)

    def _on_speed_changed(self) -> None:
        self.replay_controller.set_speed(float(self.replay_speed_combo.currentData()))

    def _on_slider_seek(self, value: int) -> None:
        if not self._frames:
            return
        self.replay_controller.reset_interpolation()
        self._frame_idx = max(0, min(len(self._frames) - 1, value))
        self._show_frame(self._frame_idx)

    def _on_replay_timer(self) -> None:
        if not self._frames or self.replay_controller.paused:
            return
        steps = self.replay_controller.advance_elapsed(0.04, self._sim_dt)
        next_idx = min(len(self._frames) - 1, self._frame_idx + steps)
        if next_idx != self._frame_idx:
            if not is_continuous_display_transition(
                self._frames[next_idx - 1].world, self._frames[next_idx].world
            ):
                self.replay_controller.reset_interpolation()
            self._frame_idx = next_idx
            self.replay_slider.blockSignals(True)
            self.replay_slider.setValue(next_idx)
            self.replay_slider.blockSignals(False)
        self._show_frame(self._frame_idx)
        if self._frame_idx >= len(self._frames) - 1:
            self._replay_timer.stop()
            self.replay_controller.paused = True
            self.replay_play_btn.setText("Play")

    def _show_frame(self, idx: int) -> None:
        if not self._frames:
            return
        current = self._frames[idx].world
        if not self.replay_controller.paused and idx + 1 < len(self._frames):
            alpha = self.replay_controller.interpolation_alpha(self._sim_dt)
            current = interpolate_world_for_display(current, self._frames[idx + 1].world, alpha)
        hud = build_hud_snapshot(
            current,
            self._frames[idx].recent_events,
            paused=self.replay_controller.paused,
            speed=self.replay_controller.speed,
        )
        self.replay_pitch.set_world(current)
        self.replay_frame_lbl.setText(
            f"Frame: {idx}/{max(0, len(self._frames) - 1)} | {hud.clock_text} | {hud.score_text}"
        )

"""Screen 5: Interactive live 2D match viewer, controls, stats, timeline, and player inspector (§17.2)."""

from __future__ import annotations

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from backend.api.schemas.api_models import (
    MatchStateResponse,
    MatchStatisticsResponse,
    MatchStatus,
    MatchStreamMessage,
)
from simulation.events.schemas import MatchEvent
from tactics.instructions import TacticalMode, TeamInstruction
from visualization.desktop.client import BackendBridge, SequenceStreamTracker
from visualization.desktop.pitch_widget import PitchCanvasWidget
from visualization.pygame_viewer.hud import build_hud_snapshot, format_event_line
from visualization.replay.playback import (
    PLAYBACK_SPEED_FACTORS,
    PlaybackController,
    interpolate_world_for_display,
)


class MatchViewerScreen(QWidget):
    """Screen 5 live 2D pitch screen with playback controls, timeline, stats, and tactics."""

    openReportRequested = Signal(str)

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self.playback = PlaybackController(initial_speed=1.0, paused=True)
        self.seq_tracker = SequenceStreamTracker()
        self._match_id: str | None = None
        self._state: MatchStateResponse | None = None
        self._prev_world = None
        self._events: list[MatchEvent] = []
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(45)
        self._tick_timer.timeout.connect(self._on_timer_tick)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        hud_row = QHBoxLayout()
        self.score_label = QLabel("NO ACTIVE MATCH")
        self.score_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        self.clock_label = QLabel("PRE 00:00")
        self.poss_label = QLabel("Ball: DEAD")
        self.seq_label = QLabel("seq: 0")
        hud_row.addWidget(self.score_label, stretch=1)
        hud_row.addWidget(self.clock_label)
        hud_row.addWidget(self.poss_label)
        hud_row.addWidget(self.seq_label)
        root.addLayout(hud_row)

        ctrl_row = QHBoxLayout()
        self.play_pause_btn = QPushButton("Play")
        self.play_pause_btn.clicked.connect(self.toggle_play_pause)
        self.step_btn = QPushButton("Step +1")
        self.step_btn.clicked.connect(lambda: self.step_ticks(1))
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_match)
        self.speed_combo = QComboBox()
        for spd in PLAYBACK_SPEED_FACTORS:
            self.speed_combo.addItem(f"{spd:.2f}x", spd)
        self.speed_combo.setCurrentIndex(PLAYBACK_SPEED_FACTORS.index(1.0))
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        self.report_btn = QPushButton("Open Match Report")
        self.report_btn.clicked.connect(self._request_report)
        ctrl_row.addWidget(self.play_pause_btn)
        ctrl_row.addWidget(self.step_btn)
        ctrl_row.addWidget(self.stop_btn)
        ctrl_row.addWidget(QLabel("Speed:"))
        ctrl_row.addWidget(self.speed_combo)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.report_btn)
        root.addLayout(ctrl_row)

        body = QHBoxLayout()
        self.pitch_canvas = PitchCanvasWidget()
        self.pitch_canvas.playerSelected.connect(self._on_player_clicked)
        body.addWidget(self.pitch_canvas, stretch=3)

        side_tabs = QTabWidget()
        self.events_list = QListWidget()
        side_tabs.addTab(self.events_list, "Events")

        self.stats_table = QTableWidget(8, 3)
        self.stats_table.setHorizontalHeaderLabels(["Metric", "Home", "Away"])
        side_tabs.addTab(self.stats_table, "Team Stats")

        tactics_widget = QWidget()
        t_lay = QVBoxLayout(tactics_widget)
        t_lay.addWidget(QLabel("Home Live Mode:"))
        self.home_mode_combo = QComboBox()
        self.away_mode_combo = QComboBox()
        for mode in TacticalMode:
            self.home_mode_combo.addItem(mode.value, mode)
            self.away_mode_combo.addItem(mode.value, mode)
        self.apply_tactics_btn = QPushButton("Apply Tactical Override")
        self.apply_tactics_btn.clicked.connect(self._apply_live_tactics)
        t_lay.addWidget(self.home_mode_combo)
        t_lay.addWidget(QLabel("Away Live Mode:"))
        t_lay.addWidget(self.away_mode_combo)
        t_lay.addWidget(self.apply_tactics_btn)
        t_lay.addStretch(1)
        side_tabs.addTab(tactics_widget, "Live Tactics")

        self.player_inspector = QTextEdit()
        self.player_inspector.setReadOnly(True)
        side_tabs.addTab(self.player_inspector, "Player Detail")

        body.addWidget(side_tabs, stretch=2)
        root.addLayout(body, stretch=1)

    def bind_match(self, state: MatchStateResponse, *, start_paused: bool = True) -> None:
        """Load an active or newly created match into the Screen 5 viewer."""
        self._tick_timer.stop()
        self._match_id = state.match_id
        self.seq_tracker.reset()
        self._prev_world = None
        self.playback = PlaybackController(initial_speed=state.speed if state.speed in PLAYBACK_SPEED_FACTORS else 1.0, paused=start_paused)
        self._events = list(self.bridge.get_match_events(state.match_id))
        snap = MatchStreamMessage(
            match_id=state.match_id,
            tick=state.tick,
            sequence_number=state.sequence_number,
            status=state.status,
            world=state.world,
            new_events=(),
            statistics=state.statistics,
            is_snapshot=True,
        )
        self.seq_tracker.apply_message(snap)
        self._apply_state(state)
        self.play_pause_btn.setText("Play" if self.playback.paused else "Pause")
        if not self.playback.paused:
            self._tick_timer.start()

    def apply_stream_message(self, message: MatchStreamMessage) -> bool:
        """Apply ordered stream updates, ignoring stale/duplicate sequences and resyncing on gaps."""
        accepted, needs_resync = self.seq_tracker.apply_message(message)
        if needs_resync and self._match_id is not None:
            snapshot = self.bridge.get_match_snapshot(self._match_id)
            self.seq_tracker.apply_message(snapshot)
            full_state = self.bridge.get_match(self._match_id)
            self._events = list(self.bridge.get_match_events(self._match_id))
            self._apply_state(full_state)
            return False
        if not accepted or self._state is None:
            return False
        self._prev_world = self._state.world
        self._events.extend(message.new_events)
        updated = self._state.model_copy(
            update={
                "tick": message.tick,
                "sequence_number": message.sequence_number,
                "status": message.status,
                "world": message.world,
                "statistics": message.statistics,
                "recent_events": tuple(self._events[-25:]),
            }
        )
        self._apply_state(updated)
        return True

    def _apply_state(self, state: MatchStateResponse, *, interp_alpha: float = 1.0) -> None:
        self._state = state
        display_world = (
            interpolate_world_for_display(self._prev_world, state.world, interp_alpha)
            if self._prev_world is not None and interp_alpha < 1.0
            else state.world
        )
        self.pitch_canvas.set_world(display_world)
        hud = build_hud_snapshot(
            state.world,
            self._events,
            paused=self.playback.paused,
            speed=self.playback.speed,
        )
        self.score_label.setText(hud.score_text)
        self.clock_label.setText(hud.clock_text)
        self.poss_label.setText(hud.possession_text)
        self.seq_label.setText(f"seq: {state.sequence_number} ({state.status.value})")
        self._render_events()
        self._render_stats(state.statistics)

    def _render_events(self) -> None:
        self.events_list.clear()
        for evt in reversed(self._events[-40:]):
            self.events_list.addItem(format_event_line(evt))

    def _render_stats(self, stats: MatchStatisticsResponse) -> None:
        rows = (
            ("Score", str(stats.home_stats.score), str(stats.away_stats.score)),
            ("Possession %", f"{stats.home_stats.possession_pct:.1f}%", f"{stats.away_stats.possession_pct:.1f}%"),
            ("Passes (Cmp/Att)", f"{stats.home_stats.passes_completed}/{stats.home_stats.passes_attempted}", f"{stats.away_stats.passes_completed}/{stats.away_stats.passes_attempted}"),
            ("Shots (On Target)", f"{stats.home_stats.shots} ({stats.home_stats.shots_on_target})", f"{stats.away_stats.shots} ({stats.away_stats.shots_on_target})"),
            ("Fouls", str(stats.home_stats.fouls), str(stats.away_stats.fouls)),
            ("Yellow / Red Cards", f"{stats.home_stats.yellow_cards}/{stats.home_stats.red_cards}", f"{stats.away_stats.yellow_cards}/{stats.away_stats.red_cards}"),
            ("Offsides", str(stats.home_stats.offsides), str(stats.away_stats.offsides)),
            ("Substitutions", str(stats.home_stats.substitutions), str(stats.away_stats.substitutions)),
        )
        for row_idx, (label, h_val, a_val) in enumerate(rows):
            self.stats_table.setItem(row_idx, 0, QTableWidgetItem(label))
            self.stats_table.setItem(row_idx, 1, QTableWidgetItem(h_val))
            self.stats_table.setItem(row_idx, 2, QTableWidgetItem(a_val))

    def toggle_play_pause(self) -> None:
        if self._match_id is None:
            return
        paused = self.playback.toggle_pause()
        self.playback.reset_interpolation()
        if paused:
            self._tick_timer.stop()
            state = self.bridge.pause_match(self._match_id)
            self._apply_state(state)
            self.play_pause_btn.setText("Play")
        else:
            self._tick_timer.start()
            self.play_pause_btn.setText("Pause")

    def step_ticks(self, ticks: int = 1) -> None:
        if self._match_id is None:
            return
        prev_len = len(self._events)
        prev_world = self._state.world if self._state is not None else None
        state = self.bridge.step_match(self._match_id, ticks=ticks)
        self._prev_world = prev_world
        all_evts = list(self.bridge.get_match_events(self._match_id))
        if len(all_evts) >= prev_len:
            self._events = all_evts
        snap = MatchStreamMessage(
            match_id=state.match_id,
            tick=state.tick,
            sequence_number=state.sequence_number,
            status=state.status,
            world=state.world,
            new_events=(),
            statistics=state.statistics,
            is_snapshot=True,
        )
        self.seq_tracker.apply_message(snap)
        self._apply_state(state)
        if state.status in {MatchStatus.FULL_TIME, MatchStatus.STOPPED}:
            self._tick_timer.stop()
            self.playback.paused = True
            self.play_pause_btn.setText("Play")

    def stop_match(self) -> None:
        self._tick_timer.stop()
        self.playback.paused = True
        self.play_pause_btn.setText("Play")
        if self._match_id is not None:
            state = self.bridge.stop_match(self._match_id)
            self._apply_state(state)

    def _on_speed_changed(self) -> None:
        spd = float(self.speed_combo.currentData())
        self.playback.set_speed(spd)
        if self._match_id is not None:
            state = self.bridge.set_match_speed(self._match_id, spd)
            self._apply_state(state)

    def _on_timer_tick(self) -> None:
        if self._match_id is None or self.playback.paused:
            return
        steps = max(1, self.playback.advance_elapsed(0.045, 0.05, max_steps_per_frame=4))
        self.step_ticks(steps)

    def _apply_live_tactics(self) -> None:
        if self._match_id is None or self._state is None:
            return
        h_mode = TacticalMode(self.home_mode_combo.currentData())
        a_mode = TacticalMode(self.away_mode_combo.currentData())
        state = self.bridge.update_match_tactics(
            self._match_id,
            self._state.home_tactics.model_copy(update={"mode": h_mode}),
            self._state.away_tactics.model_copy(update={"mode": a_mode}),
        )
        self._apply_state(state)

    def _on_player_clicked(self, player_id: str) -> None:
        if self._state is None:
            return
        player = self._state.world.get_player(player_id)
        name = self._state.player_names.get(player_id, player_id)
        lines = [f"{name} ({player_id})"]
        if player is not None:
            lines.extend(
                [
                    f"Team: {player.team_id} | Role: {player.role.value.upper()}",
                    f"Pos: ({player.x:.1f} m, {player.y:.1f} m) | Speed: {player.speed_mps:.2f} m/s",
                    f"Stamina: {player.stamina:.1f}% | Cards Y:{player.yellow_cards} R:{player.red_card}",
                ]
            )
        pstat = next(
            (row for row in self._state.statistics.player_stats if row.player_id == player_id),
            None,
        )
        if pstat is not None:
            lines.append(
                f"Match Stats: Passes {pstat.passes}, Shots {pstat.shots}, Goals {pstat.goals}, Tackles {pstat.tackles}, Fouls {pstat.fouls}"
            )
        try:
            detail = self.bridge.get_player_detail(player_id)
            lines.append("Season Attributes: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(detail.attributes.items())))
        except Exception:
            pass
        self.player_inspector.setPlainText("\n".join(lines))

    def _request_report(self) -> None:
        if self._match_id is not None:
            self.openReportRequested.emit(self._match_id)

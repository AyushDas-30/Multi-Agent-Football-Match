"""Screen 5: Interactive live 2D match viewer, controls, stats, timeline, and player inspector (§17.2)."""

from __future__ import annotations

import time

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
    ManualSubstitutionRequest,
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
    is_continuous_display_transition,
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
        self._last_frame_perf: float | None = None
        self._sim_dt_seconds: float = 0.05
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(16)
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

        bench_widget = QWidget()
        b_lay = QVBoxLayout(bench_widget)
        b_lay.addWidget(QLabel("Team:"))
        self.sub_team_combo = QComboBox()
        self.sub_team_combo.currentIndexChanged.connect(self._refresh_bench_panel)
        b_lay.addWidget(self.sub_team_combo)
        b_lay.addWidget(QLabel("Player Off (on pitch):"))
        self.sub_out_combo = QComboBox()
        b_lay.addWidget(self.sub_out_combo)
        b_lay.addWidget(QLabel("Replacement (eligible bench):"))
        self.sub_in_combo = QComboBox()
        b_lay.addWidget(self.sub_in_combo)
        self.apply_sub_btn = QPushButton("Make Substitution")
        self.apply_sub_btn.clicked.connect(self.apply_manual_substitution)
        b_lay.addWidget(self.apply_sub_btn)
        self.sub_status_label = QLabel("No substitutions queued.")
        self.sub_status_label.setWordWrap(True)
        b_lay.addWidget(self.sub_status_label)
        b_lay.addStretch(1)
        side_tabs.addTab(bench_widget, "Bench")

        body.addWidget(side_tabs, stretch=2)
        root.addLayout(body, stretch=1)

    def bind_match(self, state: MatchStateResponse, *, start_paused: bool = True) -> None:
        """Load an active or newly created match into the Screen 5 viewer."""
        self._tick_timer.stop()
        self._match_id = state.match_id
        self.seq_tracker.reset()
        self._prev_world = None
        self._last_frame_perf = None
        self._sim_dt_seconds = float(state.world.clock.tick_rate_hz and (1.0 / state.world.clock.tick_rate_hz) or 0.05) if hasattr(state.world.clock, "tick_rate_hz") else 0.05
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
            self._last_frame_perf = time.perf_counter()
            self._tick_timer.start()

    def _reset_display_interpolation(self) -> None:
        self._prev_world = None
        self.playback.reset_interpolation()

    def _active_display_alpha(self) -> float:
        if self.playback.paused or self._prev_world is None:
            return 1.0
        return self.playback.interpolation_alpha(self._sim_dt_seconds)

    def apply_stream_message(self, message: MatchStreamMessage) -> bool:
        """Apply ordered stream updates, ignoring stale/duplicate sequences and resyncing on gaps."""
        accepted, needs_resync = self.seq_tracker.apply_message(message)
        if needs_resync and self._match_id is not None:
            snapshot = self.bridge.get_match_snapshot(self._match_id)
            self.seq_tracker.apply_message(snapshot)
            full_state = self.bridge.get_match(self._match_id)
            self._events = list(self.bridge.get_match_events(self._match_id))
            self._reset_display_interpolation()
            self._apply_state(full_state, interp_alpha=1.0)
            return False
        if not accepted or self._state is None:
            return False
        prev_world = self._state.world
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
        if not self.playback.paused and is_continuous_display_transition(prev_world, message.world):
            self._prev_world = prev_world
            self._apply_state(updated, interp_alpha=self._active_display_alpha())
        else:
            self._reset_display_interpolation()
            self._apply_state(updated, interp_alpha=1.0)
        return True

    def _apply_state(self, state: MatchStateResponse, *, interp_alpha: float = 1.0) -> None:
        self._state = state
        if self._prev_world is not None and interp_alpha < 1.0:
            if is_continuous_display_transition(self._prev_world, state.world):
                display_world = interpolate_world_for_display(
                    self._prev_world, state.world, interp_alpha
                )
            else:
                self._reset_display_interpolation()
                display_world = state.world
        else:
            display_world = state.world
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
        self._sync_sub_team_options(state)
        self._refresh_bench_panel()

    def _sync_sub_team_options(self, state: MatchStateResponse) -> None:
        h_id = state.world.home_team_id
        a_id = state.world.away_team_id
        if self.sub_team_combo.count() == 2 and self.sub_team_combo.itemData(0) == h_id and self.sub_team_combo.itemData(1) == a_id:
            return
        prev_team = self.sub_team_combo.currentData()
        self.sub_team_combo.blockSignals(True)
        self.sub_team_combo.clear()
        self.sub_team_combo.addItem(state.statistics.home_stats.team_name, h_id)
        self.sub_team_combo.addItem(state.statistics.away_stats.team_name, a_id)
        if prev_team is not None:
            idx = self.sub_team_combo.findData(prev_team)
            if idx >= 0:
                self.sub_team_combo.setCurrentIndex(idx)
        self.sub_team_combo.blockSignals(False)

    @staticmethod
    def _sync_sub_combo(
        combo: QComboBox,
        items: tuple[tuple[str, str], ...],
        preferred_id: str | None,
    ) -> None:
        current_items = tuple(
            (combo.itemText(i), str(combo.itemData(i))) for i in range(combo.count())
        )
        if current_items == items:
            return
        combo.blockSignals(True)
        combo.clear()
        for label, pid in items:
            combo.addItem(label, pid)
        if preferred_id is not None:
            idx = combo.findData(preferred_id)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _refresh_bench_panel(self) -> None:
        if self._state is None:
            return
        team_id = self.sub_team_combo.currentData()
        if not team_id:
            return
        tid = str(team_id)
        prev_out_id = self.sub_out_combo.currentData()
        prev_in_id = self.sub_in_combo.currentData()
        out_items = tuple(
            (
                f"{self._state.player_names.get(player.player_id, player.player_id)} ({player.role.value.upper()})",
                player.player_id,
            )
            for player in self._state.world.players
            if player.team_id == tid
        )
        in_items = tuple(
            (
                f"{self._state.player_names.get(bench_player.player_id, bench_player.player_id)} ({bench_player.role.value.upper()})",
                bench_player.player_id,
            )
            for bench_player in self._state.world.bench_players.get(tid, ())
        )
        self._sync_sub_combo(self.sub_out_combo, out_items, str(prev_out_id) if prev_out_id else None)
        self._sync_sub_combo(self.sub_in_combo, in_items, str(prev_in_id) if prev_in_id else None)
        self.apply_sub_btn.setEnabled(self.sub_out_combo.count() > 0 and self.sub_in_combo.count() > 0)

    def apply_manual_substitution(self) -> None:
        if self._match_id is None:
            return
        team_id = self.sub_team_combo.currentData()
        out_id = self.sub_out_combo.currentData()
        in_id = self.sub_in_combo.currentData()
        if not team_id or not out_id or not in_id:
            self.sub_status_label.setText("Select a team, outgoing player, and eligible bench player.")
            return
        resp = self.bridge.apply_manual_substitution(
            self._match_id,
            ManualSubstitutionRequest(
                team_id=str(team_id),
                player_out_id=str(out_id),
                player_in_id=str(in_id),
                reason="desktop_bench_panel",
            ),
        )
        if resp.accepted:
            self.sub_status_label.setStyleSheet("color: #9be0aa;")
            self.sub_status_label.setText(f"Accepted at tick {resp.tick}: {out_id} -> {in_id} (recorded on next step).")
            self._reset_display_interpolation()
            self._apply_state(resp.state, interp_alpha=1.0)
        else:
            self.sub_status_label.setStyleSheet("color: #f07878;")
            self.sub_status_label.setText(f"Rejected: {resp.reason}")
            self._apply_state(resp.state, interp_alpha=self._active_display_alpha())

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
        self._reset_display_interpolation()
        if paused:
            self._tick_timer.stop()
            self._last_frame_perf = None
            state = self.bridge.pause_match(self._match_id)
            self._apply_state(state, interp_alpha=1.0)
            self.play_pause_btn.setText("Play")
        else:
            self._last_frame_perf = time.perf_counter()
            self._tick_timer.start()
            self.play_pause_btn.setText("Pause")

    def _advance_match_keeping_prev_world(self, ticks: int, *, keep_prev: bool):
        assert self._match_id is not None
        if keep_prev and ticks > 1:
            mid_state = self.bridge.step_match(self._match_id, ticks=ticks - 1)
            if mid_state.status in {MatchStatus.FULL_TIME, MatchStatus.STOPPED}:
                return None, mid_state
            return mid_state.world, self.bridge.step_match(self._match_id, ticks=1)
        prev_world = self._state.world if keep_prev and self._state is not None else None
        return prev_world, self.bridge.step_match(self._match_id, ticks=ticks)

    def step_ticks(self, ticks: int = 1, *, _from_timer: bool = False) -> None:
        if self._match_id is None or ticks < 1:
            return
        prev_len = len(self._events)
        prev_world, state = self._advance_match_keeping_prev_world(ticks, keep_prev=_from_timer)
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
        is_terminal = state.status in {MatchStatus.FULL_TIME, MatchStatus.STOPPED}
        if is_terminal:
            self._tick_timer.stop()
            self.playback.paused = True
            self.play_pause_btn.setText("Play")
            self._reset_display_interpolation()
            self._apply_state(state, interp_alpha=1.0)
        elif _from_timer and prev_world is not None and is_continuous_display_transition(prev_world, state.world):
            self._prev_world = prev_world
            self._apply_state(state, interp_alpha=self.playback.interpolation_alpha(self._sim_dt_seconds))
        else:
            self._reset_display_interpolation()
            self._apply_state(state, interp_alpha=1.0)

    def stop_match(self) -> None:
        self._tick_timer.stop()
        self.playback.paused = True
        self._reset_display_interpolation()
        self.play_pause_btn.setText("Play")
        if self._match_id is not None:
            state = self.bridge.stop_match(self._match_id)
            self._apply_state(state, interp_alpha=1.0)

    def _on_speed_changed(self) -> None:
        spd = float(self.speed_combo.currentData())
        self.playback.set_speed(spd)
        if self._match_id is not None:
            state = self.bridge.set_match_speed(self._match_id, spd)
            self._apply_state(state, interp_alpha=self._active_display_alpha())

    def _on_timer_tick(self, *, elapsed_override_s: float | None = None) -> int:
        """Advance simulation using real elapsed time, allowing 0 ticks with sub-tick interpolation."""
        if self._match_id is None or self.playback.paused:
            return 0
        if self._state is not None and self._state.status == MatchStatus.RUNNING:
            return 0  # Authoritative server clock drives ticks when match is RUNNING.
        now = time.perf_counter()
        if elapsed_override_s is not None:
            real_dt = elapsed_override_s
        elif self._last_frame_perf is None:
            real_dt = 0.0
        else:
            real_dt = min(0.25, max(0.0, now - self._last_frame_perf))
        self._last_frame_perf = now

        steps = self.playback.advance_elapsed(real_dt, self._sim_dt_seconds, max_steps_per_frame=4)
        if steps > 0:
            self.step_ticks(steps, _from_timer=True)
        elif self._state is not None and self._prev_world is not None:
            if is_continuous_display_transition(self._prev_world, self._state.world):
                alpha = self.playback.interpolation_alpha(self._sim_dt_seconds)
                blended = interpolate_world_for_display(self._prev_world, self._state.world, alpha)
                self.pitch_canvas.set_world(blended)
            else:
                self._reset_display_interpolation()
                self.pitch_canvas.set_world(self._state.world)
        return steps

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
        self._apply_state(state, interp_alpha=self._active_display_alpha())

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

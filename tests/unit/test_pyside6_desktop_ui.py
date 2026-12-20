"""Headless offscreen Qt widget & end-to-end UI workflow tests for manual mixed-club XIs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from backend.api.schemas.api_models import MatchStreamMessage
from tactics.formations import FormationName
from tactics.instructions import TeamInstruction
from visualization.desktop.client import BackendBridge, SavedLineupPreset
from visualization.desktop.main_window import FootballDesktopWindow, run_desktop_app
from visualization.desktop.screens import TeamSelectionConfig


def _qt_app() -> QApplication:
    app = QApplication.instance()
    return app if app is not None else QApplication([])


def test_desktop_end_to_end_screens_one_through_six_offscreen(tmp_path: Path) -> None:
    app = _qt_app()
    bridge = BackendBridge(
        data_dir="data",
        results_dir="experiments/results",
        presets_path=tmp_path / "saved_lineups.json",
    )
    win = FootballDesktopWindow(bridge=bridge)
    try:
        win.resize(1200, 780)
        # Screen 1 -> Screen 2 navigation.
        assert win.stack.currentIndex() == 0
        win.home_screen.create_btn.click()
        assert win.stack.currentIndex() == 1

        # Screen 2 editable side names & formations (no predefined club picker).
        win.team_screen.home_name_edit.setText("Munich Custom XI")
        win.team_screen.away_name_edit.setText("London Custom XI")
        cfg = TeamSelectionConfig(
            home_team_id="home",
            away_team_id="away",
            home_name="Munich Custom XI",
            away_name="London Custom XI",
            seed=29,
            nominal_half_seconds=20.0,
            max_ticks=80,
        )
        win._on_teams_confirmed(cfg, switch=True)
        assert win.stack.currentIndex() == 2

        # Screen 3 starts with 11 EMPTY slots per side (never auto-fills!).
        assert all(s is None for s in win.lineup_screen._home_slots)
        assert all(s is None for s in win.lineup_screen._away_slots)
        assert win.lineup_screen.next_btn.isEnabled() is False

        # Global search finds baseline & real players, shows profile card, assigns manually.
        win.lineup_screen.search_edit.setText("home_00")
        assert win.lineup_screen.squad_list.count() == 1
        win.lineup_screen.squad_list.setCurrentRow(0)
        assert "home_00" in win.lineup_screen.detail_box.toPlainText()

        # Fill all 11 Home slots manually.
        for idx in range(11):
            win.lineup_screen.search_edit.setText(f"home_{idx:02d}")
            win.lineup_screen.squad_list.setCurrentRow(0)
            win.lineup_screen.xi_list.setCurrentRow(idx)
            win.lineup_screen._assign_to_slot()

        # Clear and re-assign slot 2 to verify removal + replacement.
        win.lineup_screen.xi_list.setCurrentRow(2)
        win.lineup_screen._clear_selected_slot()
        assert win.lineup_screen._home_slots[2] is None
        win.lineup_screen.search_edit.setText("home_02")
        win.lineup_screen.squad_list.setCurrentRow(0)
        win.lineup_screen.xi_list.setCurrentRow(2)
        win.lineup_screen._assign_to_slot()

        # Switch to Away side & fill 11 Away slots manually.
        win.lineup_screen.side_combo.setCurrentIndex(1)
        for idx in range(11):
            win.lineup_screen.search_edit.setText(f"away_{idx:02d}")
            win.lineup_screen.squad_list.setCurrentRow(0)
            win.lineup_screen.xi_list.setCurrentRow(idx)
            win.lineup_screen._assign_to_slot()

        assert win.lineup_screen.next_btn.isEnabled() is True
        home_sel, away_sel = win.lineup_screen.current_selections()
        bridge.save_lineup_preset(
            SavedLineupPreset(
                preset_name="test_preset",
                home=home_sel,
                away=away_sel,
                home_tactics=TeamInstruction(formation=home_sel.formation),
                away_tactics=TeamInstruction(formation=away_sel.formation),
            )
        )
        win.lineup_screen.next_btn.click()
        assert win.stack.currentIndex() == 3

        # Screen 4 Tactical Setup & Formation preview rendering.
        win.tactics_screen.home_panel.pressing_slider.setValue(85)
        idx_442 = win.tactics_screen.away_panel.formation_combo.findData(FormationName.FOUR_FOUR_TWO)
        win.tactics_screen.away_panel.formation_combo.setCurrentIndex(idx_442)
        assert win.tactics_screen.home_panel.to_instruction().pressing_intensity == 0.85
        preview_pix = win.tactics_screen.preview_pitch.grab()
        assert not preview_pix.isNull()

        win.tactics_screen.launch_btn.click()
        assert win.stack.currentIndex() == 4

        # Screen 5 Match Viewer: step ticks, speed, live tactics, player click, pitch render.
        win.viewer_screen.step_ticks(8)
        assert win.viewer_screen._state is not None
        assert win.viewer_screen._state.tick == 8
        assert win.viewer_screen._state.sequence_number == 8
        assert win.viewer_screen._state.statistics.home_stats.team_name == "Munich Custom XI"
        assert "seq: 8" in win.viewer_screen.seq_label.text()

        speed_idx = win.viewer_screen.speed_combo.findData(2.0)
        win.viewer_screen.speed_combo.setCurrentIndex(speed_idx)
        assert win.viewer_screen.playback.speed == 2.0

        win.viewer_screen._on_player_clicked("home_00")
        assert "home_00" in win.viewer_screen.player_inspector.toPlainText()
        win.viewer_screen._apply_live_tactics()
        live_pix = win.viewer_screen.pitch_canvas.grab()
        assert not live_pix.isNull()

        # Verify stream duplicate rejection & gap snapshot recovery.
        cur_state = win.viewer_screen._state
        stale_msg = MatchStreamMessage(
            match_id=cur_state.match_id,
            tick=cur_state.tick,
            sequence_number=cur_state.sequence_number,
            status=cur_state.status,
            world=cur_state.world,
            statistics=cur_state.statistics,
            is_snapshot=False,
        )
        assert win.viewer_screen.apply_stream_message(stale_msg) is False
        gap_msg = stale_msg.model_copy(update={"sequence_number": cur_state.sequence_number + 5})
        assert win.viewer_screen.apply_stream_message(gap_msg) is False

        # Verify Pause/Play toggle transitions cleanly.
        win.viewer_screen.toggle_play_pause()
        assert win.viewer_screen.play_pause_btn.text() == "Pause"
        win.viewer_screen.toggle_play_pause()
        assert win.viewer_screen.play_pause_btn.text() == "Play"

        # Screen 6 Match Report & Replay playback.
        win.viewer_screen.report_btn.click()
        assert win.stack.currentIndex() == 5
        assert win.report_screen.player_table.rowCount() == 22
        assert len(win.report_screen._frames) == 9
        win.report_screen.replay_slider.setValue(5)
        assert win.report_screen._frame_idx == 5
        replay_pix = win.report_screen.replay_pitch.grab()
        assert not replay_pix.isNull()

        # Screen 1 refreshes recent simulations & saved presets.
        win.navigate_to(0)
        assert win.home_screen.recent_list.count() >= 1
        assert win.home_screen.presets_list.count() == 1
        win.home_screen.presets_list.setCurrentRow(0)
        win.home_screen._load_selected_preset()
        assert win.stack.currentIndex() == 2
        assert win.home_screen.recent_list.count() >= 1
    finally:
        win.close()
        bridge.close()
        app.processEvents()


def test_desktop_cli_headless_smoke_exits_cleanly() -> None:
    rc = run_desktop_app(["--headless-smoke", "--data-dir", "data"])
    assert rc == 0

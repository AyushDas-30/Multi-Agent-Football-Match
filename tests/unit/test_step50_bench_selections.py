"""Regression tests for Step 50: preserve Screen 5 bench selections across refreshes."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from backend.api.schemas.api_models import (
    MatchCreateRequest,
    PlayerSlotSelection,
    TeamLineupSelection,
)
from simulation.replay.player import replay_recorded_match
from visualization.desktop.client import BackendBridge
from visualization.desktop.screens.match_viewer_screen import MatchViewerScreen


def test_step50_bench_selections_preserved_during_live_playback_and_refresh() -> None:
    app = QApplication.instance() or QApplication([])
    bridge = BackendBridge(data_dir="data")
    viewer = MatchViewerScreen(bridge)
    try:
        used = {f"home_{i:02d}" for i in range(11)} | {f"away_{i:02d}" for i in range(11)}
        search = bridge.search_players("", include_baseline=False, limit=30)
        extras = [h for h in search.results if h.player_id not in used]
        assert len(extras) >= 2
        home_subs = tuple(
            PlayerSlotSelection(
                player_id=h.player_id,
                source_team_id=h.team_id,
                competition=h.competition,
                season=h.season,
            )
            for h in extras[:2]
        )
        state = bridge.create_match(
            MatchCreateRequest(
                seed=50,
                max_ticks=60,
                nominal_half_seconds=30.0,
                home_name="Bench Home",
                away_name="Bench Away",
                allow_mixed_clubs=True,
                home=TeamLineupSelection(
                    team_id="home",
                    team_name="Bench Home",
                    slots=tuple(PlayerSlotSelection(slot_index=i, player_id=f"home_{i:02d}") for i in range(11)),
                    substitutes=home_subs,
                    manual_mode=True,
                ),
                away=TeamLineupSelection(
                    team_id="away",
                    team_name="Bench Away",
                    slots=tuple(PlayerSlotSelection(slot_index=i, player_id=f"away_{i:02d}") for i in range(11)),
                    manual_mode=True,
                ),
            )
        )
        viewer.bind_match(state, start_paused=True)

        # Select non-zero outgoing and incoming players.
        target_out = "home_07"
        target_in = extras[1].player_id
        out_idx = viewer.sub_out_combo.findData(target_out)
        in_idx = viewer.sub_in_combo.findData(target_in)
        assert out_idx > 0 and in_idx > 0
        viewer.sub_out_combo.setCurrentIndex(out_idx)
        viewer.sub_in_combo.setCurrentIndex(in_idx)

        # Advance live playback across multiple updates (timer ticks + speed change).
        viewer.toggle_play_pause()
        for _ in range(12):
            viewer._on_timer_tick(elapsed_override_s=0.04)
        assert viewer._state is not None and viewer._state.tick >= 5
        assert viewer.sub_out_combo.currentData() == target_out
        assert viewer.sub_in_combo.currentData() == target_in

        # Also preserve selections by ID when squad list order changes.
        reordered = viewer._state.model_copy(
            update={
                "world": viewer._state.world.model_copy(
                    update={"players": tuple(reversed(viewer._state.world.players))}
                )
            }
        )
        viewer._apply_state(reordered, interp_alpha=1.0)
        assert viewer.sub_out_combo.currentData() == target_out
        assert viewer.sub_in_combo.currentData() == target_in

        # Execute the substitution and verify the intended players were swapped and options refreshed.
        viewer.apply_manual_substitution()
        assert f"{target_out} -> {target_in}" in viewer.sub_status_label.text()
        assert viewer.sub_out_combo.findData(target_out) == -1
        assert viewer.sub_out_combo.findData(target_in) >= 0
        assert viewer.sub_in_combo.findData(target_in) == -1
        assert viewer.sub_in_combo.findData(extras[0].player_id) >= 0

        # Verify replay integrity after the substitution and further ticks.
        assert replay_recorded_match(bridge.get_match_replay(state.match_id)).matched is True
        viewer.step_ticks(3)
        assert replay_recorded_match(bridge.get_match_replay(state.match_id)).matched is True
    finally:
        viewer.close()
        bridge.close()
        app.processEvents()

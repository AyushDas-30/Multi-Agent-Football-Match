"""Step 62: Full desktop end-to-end, real-data smoke, offline cache, and replay regression test."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
import pytest

from backend.api.schemas.api_models import (
    MatchCreateRequest,
    PlayerSlotSelection,
    TeamLineupSelection,
)
from player_model.ingestion.sync import DataSnapshotSyncManager
from simulation.config import PHYSICS_VERSION_V1, PHYSICS_VERSION_V2
from simulation.player_state import PlayerRole
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import load_replay, save_replay
from tests.unit.test_snapshot_sync import _make_team_bundle
from visualization.desktop.client import BackendBridge
from visualization.desktop.main_window import FootballDesktopWindow


def test_step62_full_desktop_real_data_playback_sub_save_and_old_replay(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    bridge = BackendBridge(
        data_dir="data",
        results_dir="experiments/results",
        presets_path=tmp_path / "presets.json",
    )
    win = FootballDesktopWindow(bridge=bridge)
    try:
        # 1. Global accent-insensitive search & offline cached coverage notice (real StatsBomb smoke).
        real_search = bridge.search_players("hradecky", include_baseline=False, limit=10)
        if not real_search.results:
            pytest.skip("Real StatsBomb 9_281 profiles not present locally.")
        sb_gk = next((r for r in real_search.results if r.player_id == "8667"), None)
        assert sb_gk is not None
        offline_search = bridge.search_players("grimaldo", include_baseline=False, offline=True)
        assert offline_search.offline_mode is True and offline_search.limited_coverage is True

        # Lazy profile cache reuse.
        p1 = bridge.catalog.load_player_profile_on_demand("8667", competition=sb_gk.competition, season=sb_gk.season) if hasattr(bridge, "catalog") else None
        if p1 is not None:
            p2 = bridge.catalog.load_player_profile_on_demand("8667", competition=sb_gk.competition, season=sb_gk.season)
            assert p2 is not None and p2.from_cache is True

        # 2. Assemble real mixed-club XIs with bench substitute & launch through Screen 5 -> 6.
        all_real = [r for r in bridge.search_players("", include_baseline=False, limit=400).results if r.season == "2023/2024"]
        gks = [p for p in all_real if p.canonical_role == PlayerRole.GK]
        out = [p for p in all_real if p.canonical_role != PlayerRole.GK]
        assert len(gks) >= 2 and len(out) >= 21
        h_picks = [gks[0], *out[:10]]
        a_picks = [gks[1], *out[10:20]]
        sub_pick = out[20]
        assert len({p.team_name for p in h_picks}) >= 2

        state = bridge.create_match(
            MatchCreateRequest(
                seed=62,
                physics_config_version=PHYSICS_VERSION_V2,
                max_ticks=80,
                nominal_half_seconds=30.0,
                home_name="Regression Home",
                away_name="Regression Away",
                allow_mixed_clubs=True,
                home=TeamLineupSelection(
                    team_id="reg_h",
                    team_name="Regression Home",
                    slots=tuple(
                        PlayerSlotSelection(slot_index=i, player_id=p.player_id, source_team_id=p.team_id, competition=p.competition, season=p.season)
                        for i, p in enumerate(h_picks)
                    ),
                    substitutes=(PlayerSlotSelection(player_id=sub_pick.player_id, source_team_id=sub_pick.team_id, competition=sub_pick.competition, season=sub_pick.season),),
                    manual_mode=True,
                ),
                away=TeamLineupSelection(
                    team_id="reg_a",
                    team_name="Regression Away",
                    slots=tuple(
                        PlayerSlotSelection(slot_index=i, player_id=p.player_id, source_team_id=p.team_id, competition=p.competition, season=p.season)
                        for i, p in enumerate(a_picks)
                    ),
                    manual_mode=True,
                ),
            )
        )
        win.viewer_screen.bind_match(state, start_paused=True)
        win.stack.setCurrentIndex(4)

        # Select bench swap, run slow motion (0.25x) then fast (4.0x), pause, confirm selection preserved.
        out_id = h_picks[5].player_id
        win.viewer_screen.sub_out_combo.setCurrentIndex(win.viewer_screen.sub_out_combo.findData(out_id))
        win.viewer_screen.sub_in_combo.setCurrentIndex(win.viewer_screen.sub_in_combo.findData(sub_pick.player_id))

        win.viewer_screen.speed_combo.setCurrentIndex(win.viewer_screen.speed_combo.findData(0.25))
        win.viewer_screen.toggle_play_pause()
        for _ in range(15):
            win.viewer_screen._on_timer_tick(elapsed_override_s=0.016)
        win.viewer_screen.speed_combo.setCurrentIndex(win.viewer_screen.speed_combo.findData(4.0))
        for _ in range(4):
            win.viewer_screen._on_timer_tick(elapsed_override_s=0.025)
        win.viewer_screen.toggle_play_pause()
        assert win.viewer_screen.sub_out_combo.currentData() == out_id
        assert win.viewer_screen.sub_in_combo.currentData() == sub_pick.player_id

        # Execute manual sub, verify immediate replay AND post-step replay parity.
        win.viewer_screen.apply_manual_substitution()
        imm_replay = bridge.get_match_replay(state.match_id)
        assert replay_recorded_match(imm_replay).matched is True
        win.viewer_screen.step_ticks(4)
        final_replay = bridge.get_match_replay(state.match_id)
        assert final_replay.metadata.physics_config_version == PHYSICS_VERSION_V2
        assert len(final_replay.metadata.player_skills) == 23
        saved_path = save_replay(final_replay, tmp_path / "step62_saved.json.gz")
        reloaded = load_replay(saved_path)
        assert replay_recorded_match(reloaded).matched is True

        # Screen 6 report & replay scrubbing.
        win.viewer_screen.report_btn.click()
        assert win.stack.currentIndex() == 5
        assert win.report_screen.player_table.rowCount() == 22
        assert len(win.report_screen._frames) == final_replay.final_world.tick + 1
        win.report_screen.replay_slider.setValue(min(3, len(win.report_screen._frames) - 1))
        assert not win.report_screen.replay_pitch.grab().isNull()
    finally:
        win.close()
        bridge.close()
        app.processEvents()


def test_step62_source_outage_offline_fallback_and_v1_replay_compat(tmp_path: Path) -> None:
    # Source outage keeps previous cached snapshot intact and serves offline reads.
    smgr = DataSnapshotSyncManager(tmp_path)
    src = "outage_src"
    base = _make_team_bundle()
    assert smgr.refresh(src, lambda: base, snapshot_date="2026-12-19", require_real_data=False).status.last_attempt_status == "success"

    def _outage():
        raise ConnectionError("Simulated upstream outage")

    failed = smgr.refresh(src, _outage, snapshot_date="2026-12-20", require_real_data=False)
    assert failed.status.last_attempt_status == "failed" and failed.used_cache_fallback is True
    offline = smgr.refresh(src, None, offline=True)
    assert offline.status.last_attempt_status == "offline_cached" and offline.used_cache_fallback is True

    # Existing Step 35 v1 replay compatibility.
    v1_path = Path("experiments/results/step35_baseline_replay.json.gz")
    if not v1_path.is_file():
        pytest.skip("Step 35 v1 baseline replay fixture not present on disk.")
    v1_replay = load_replay(v1_path)
    assert v1_replay.metadata.physics_config_version == PHYSICS_VERSION_V1
    assert replay_recorded_match(v1_replay).matched is True

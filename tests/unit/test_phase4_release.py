"""Unit and integration tests for Phase 4: Steps 43-46 and Backlog items 2, 5, 6, 8."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from backend.api.schemas.api_models import MatchCreateRequest, PlayerSlotSelection, TeamLineupSelection
from scripts.evaluate_phase4_ai import (
    check_native_rl_adapter_without_optional_extras,
    evaluate_saved_xg_model,
    summarize_e1_to_e8_evidence,
)
from simulation.events.schemas import MatchEventType
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import load_replay
from visualization.desktop.client import BackendBridge
from visualization.desktop.screens.match_viewer_screen import MatchViewerScreen


def test_step43_xg_audit_e1_e8_and_native_rl_adapter() -> None:
    xg_rep = evaluate_saved_xg_model()
    assert xg_rep["model_version"] == "logistic_xg_v1"
    assert xg_rep["artifact_sha256"] is not None
    assert xg_rep["by_competition"]

    e_rep = summarize_e1_to_e8_evidence()
    assert e_rep["present"] is True
    assert e_rep["experiment_count"] == 8

    rl_rep = check_native_rl_adapter_without_optional_extras()
    assert rl_rep["native_adapter_ok"] is True
    assert rl_rep["agent_count"] == 20


def test_step45_backlog2_screen5_bench_panel_manual_sub_once_and_replay() -> None:
    app = QApplication.instance() or QApplication([])
    bridge = BackendBridge(data_dir="data")
    viewer = MatchViewerScreen(bridge)
    try:
        home_slots = tuple(
            PlayerSlotSelection(slot_index=i, player_id=f"home_{i:02d}") for i in range(11)
        )
        away_slots = tuple(
            PlayerSlotSelection(slot_index=i, player_id=f"away_{i:02d}") for i in range(11)
        )
        # Note: add a distinct substitute via an extra search player when present, else verify no-bench flow.
        search = bridge.search_players("", include_baseline=False, limit=30)
        extra_sub = next(
            (h for h in search.results if h.player_id not in {f"home_{i:02d}" for i in range(11)} | {f"away_{i:02d}" for i in range(11)}),
            None,
        )
        home_subs = (
            (PlayerSlotSelection(player_id=extra_sub.player_id, source_team_id=extra_sub.team_id, competition=extra_sub.competition, season=extra_sub.season),)
            if extra_sub is not None
            else ()
        )
        state = bridge.create_match(
            MatchCreateRequest(
                seed=45,
                max_ticks=60,
                nominal_half_seconds=30.0,
                home_name="Workflow Home",
                away_name="Workflow Away",
                allow_mixed_clubs=True,
                home=TeamLineupSelection(team_id="home", team_name="Workflow Home", slots=home_slots, substitutes=home_subs, manual_mode=True),
                away=TeamLineupSelection(team_id="away", team_name="Workflow Away", slots=away_slots, manual_mode=True),
            )
        )
        viewer.bind_match(state, start_paused=True)
        viewer.step_ticks(3)
        assert viewer.sub_team_combo.itemText(0) == "Workflow Home"

        if extra_sub is None:
            pytest.skip("No non-baseline substitute player available in local data/ directory.")
        viewer.sub_team_combo.setCurrentIndex(0)
        out_idx = viewer.sub_out_combo.findData("home_05")
        in_idx = viewer.sub_in_combo.findData(extra_sub.player_id)
        assert out_idx >= 0 and in_idx >= 0
        viewer.sub_out_combo.setCurrentIndex(out_idx)
        viewer.sub_in_combo.setCurrentIndex(in_idx)
        viewer.apply_manual_substitution()
        assert "Accepted at tick 3" in viewer.sub_status_label.text()

        viewer.step_ticks(3)
        sub_events = [e for e in viewer._events if e.event_type == MatchEventType.SUBSTITUTION]
        assert len(sub_events) == 1
        on_pitch = {p.player_id for p in viewer._state.world.players}  # type: ignore[union-attr]
        assert extra_sub.player_id in on_pitch and "home_05" not in on_pitch

        replay = bridge.get_match_replay(state.match_id)
        ver = replay_recorded_match(replay)
        assert ver.matched is True, ver.divergence_reason
        assert sum(len(t.substitutions) for t in replay.tick_inputs) == 1
    finally:
        viewer.close()
        bridge.close()
        app.processEvents()


def test_step46_old_step35_baseline_replay_remains_compatible() -> None:
    baseline = Path("experiments/results/step35_baseline_replay.json.gz")
    if not baseline.is_file():
        pytest.skip("Step 35 v1 baseline replay fixture not present on disk.")
    replay = load_replay(baseline)
    assert replay.metadata.physics_config_version == "1.0.0"
    ver = replay_recorded_match(replay)
    assert ver.matched is True, ver.divergence_reason

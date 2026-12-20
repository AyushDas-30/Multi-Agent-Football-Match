"""Regression tests for Step 48 (visual playback) and Step 49 (substitution replay)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from backend.api.schemas.api_models import (
    ManualSubstitutionRequest,
    MatchCreateRequest,
    MatchStreamMessage,
    PlayerSlotSelection,
    TeamLineupSelection,
)
from backend.services.catalog_service import CatalogService
from backend.services.match_manager import MatchSessionManager
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import hash_world_state
from simulation.world_state import MatchPeriod, MatchPlayPhase, WorldState
from visualization.desktop.client import BackendBridge
from visualization.desktop.screens.match_report_screen import MatchReportScreen
from visualization.desktop.screens.match_viewer_screen import MatchViewerScreen
from visualization.replay.playback import PLAYBACK_SPEED_FACTORS, build_replay_trace


def _qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _make_match_req(
    *,
    seed: int = 49,
    max_ticks: int = 60,
    home_subs: tuple[PlayerSlotSelection, ...] = (),
    away_subs: tuple[PlayerSlotSelection, ...] = (),
) -> MatchCreateRequest:
    return MatchCreateRequest(
        seed=seed,
        max_ticks=max_ticks,
        nominal_half_seconds=30.0,
        home_name="Home XI",
        away_name="Away XI",
        allow_mixed_clubs=True,
        home=TeamLineupSelection(
            team_id="home",
            team_name="Home XI",
            slots=tuple(PlayerSlotSelection(slot_index=i, player_id=f"home_{i:02d}") for i in range(11)),
            substitutes=home_subs,
            manual_mode=True,
        ),
        away=TeamLineupSelection(
            team_id="away",
            team_name="Away XI",
            slots=tuple(PlayerSlotSelection(slot_index=i, player_id=f"away_{i:02d}") for i in range(11)),
            substitutes=away_subs,
            manual_mode=True,
        ),
    )


def _find_extra_players(catalog: CatalogService, count: int) -> list[PlayerSlotSelection]:
    used = {f"home_{i:02d}" for i in range(11)} | {f"away_{i:02d}" for i in range(11)}
    search = catalog.search_players("", include_baseline=False, limit=40)
    extras = [h for h in search.results if h.player_id not in used]
    assert len(extras) >= count, f"Expected at least {count} extra catalog players, got {len(extras)}"
    return [
        PlayerSlotSelection(
            player_id=h.player_id,
            source_team_id=h.team_id,
            competition=h.competition,
            season=h.season,
        )
        for h in extras[:count]
    ]


def _projection_along_tick(prev_world: WorldState, next_world: WorldState, shown: WorldState) -> float:
    """Compute effective interpolation phase in [0, 1] along the dominant moving entity."""
    best_dist_sq = 0.0
    best_alpha = 1.0
    for pid in {p.player_id for p in prev_world.players}:
        p0 = prev_world.get_player(pid)
        p1 = next_world.get_player(pid)
        ps = shown.get_player(pid)
        if p0 is None or p1 is None or ps is None:
            continue
        dx = p1.x - p0.x
        dy = p1.y - p0.y
        d2 = dx * dx + dy * dy
        if d2 > best_dist_sq:
            best_dist_sq = d2
            best_alpha = ((ps.x - p0.x) * dx + (ps.y - p0.y) * dy) / d2
    bx0, by0 = prev_world.ball.x, prev_world.ball.y
    bx1, by1 = next_world.ball.x, next_world.ball.y
    bdx, bdy = bx1 - bx0, by1 - by0
    bd2 = bdx * bdx + bdy * bdy
    if bd2 > best_dist_sq:
        best_alpha = ((shown.ball.x - bx0) * bdx + (shown.ball.y - by0) * bdy) / bd2
    return best_alpha


@pytest.mark.parametrize("speed", PLAYBACK_SPEED_FACTORS)
def test_step48_monotonic_interpolation_at_all_playback_speeds(speed: float) -> None:
    app = _qt_app()
    bridge = BackendBridge(data_dir="data")
    viewer = MatchViewerScreen(bridge)
    try:
        state = bridge.create_match(_make_match_req(seed=48, max_ticks=80))
        viewer.bind_match(state, start_paused=True)
        speed_idx = viewer.speed_combo.findData(speed)
        assert speed_idx >= 0
        viewer.speed_combo.setCurrentIndex(speed_idx)
        viewer.toggle_play_pause()

        prev_effective_tick = 0.0
        for _ in range(40):
            viewer._on_timer_tick(elapsed_override_s=0.016)
            shown = viewer.pitch_canvas._world
            assert shown is not None
            assert viewer._state is not None
            if viewer._prev_world is not None:
                alpha = _projection_along_tick(viewer._prev_world, viewer._state.world, shown)
                assert -1e-6 <= alpha <= 1.0 + 1e-6
                effective = float(viewer._prev_world.tick) + alpha
                assert effective >= prev_effective_tick - 1e-6, (
                    f"Backward visual jump at speed={speed}: {prev_effective_tick:.4f} -> {effective:.4f}"
                )
                prev_effective_tick = effective
            else:
                prev_effective_tick = max(prev_effective_tick, float(shown.tick))
        assert viewer._state is not None
        assert viewer._state.tick >= 1
    finally:
        viewer.close()
        bridge.close()
        app.processEvents()


def test_step48_multistep_pause_manual_step_restart_and_authoritative_invariance() -> None:
    app = _qt_app()
    bridge = BackendBridge(data_dir="data")
    viewer = MatchViewerScreen(bridge)
    try:
        # 1. Multi-step catchup frame (4.0x, 0.032 s -> 2 ticks) in LIVE play keeps _prev_world at tick - 1.
        s_live = bridge.create_match(_make_match_req(seed=148, max_ticks=60))
        viewer.bind_match(s_live, start_paused=True)
        viewer.step_ticks(2)  # Advance past KICK_OFF -> LIVE restart boundary.
        viewer.speed_combo.setCurrentIndex(viewer.speed_combo.findData(4.0))
        viewer.toggle_play_pause()
        steps = viewer._on_timer_tick(elapsed_override_s=0.032)
        assert steps == 2
        assert viewer._state is not None and viewer._state.tick == 4
        assert viewer._prev_world is not None and viewer._prev_world.tick == 3

        # Speed change mid-tick must NOT snap forward to alpha=1.0.
        before_speed_change = viewer.pitch_canvas._world
        assert before_speed_change is not None
        viewer.speed_combo.setCurrentIndex(viewer.speed_combo.findData(0.25))
        after_speed_change = viewer.pitch_canvas._world
        assert after_speed_change is not None
        assert after_speed_change.ball.x == pytest.approx(before_speed_change.ball.x)
        assert after_speed_change.ball.y == pytest.approx(before_speed_change.ball.y)

        # Pause displays exact authoritative world and clears interpolation state.
        viewer.toggle_play_pause()
        assert viewer._prev_world is None
        assert viewer.pitch_canvas._world == viewer._state.world

        # Manual step shows exact authoritative world cleanly with no residual blend.
        viewer.step_ticks(1)
        assert viewer._prev_world is None
        assert viewer._state.tick == 5
        assert viewer.pitch_canvas._world == viewer._state.world

        # Discontinuous period transition renders new world immediately (never freezes on prev_world).
        viewer.toggle_play_pause()
        jumped_world = viewer._state.world.model_copy(
            update={
                "tick": 6,
                "play_phase": MatchPlayPhase.LIVE,
                "clock": viewer._state.world.clock.model_copy(
                    update={"period": MatchPeriod.SECOND_HALF}
                ),
                "home_attacks_positive_x": False,
            }
        )
        stream_msg = MatchStreamMessage(
            match_id=viewer._state.match_id,
            tick=6,
            sequence_number=viewer._state.sequence_number + 1,
            status=viewer._state.status,
            world=jumped_world,
            statistics=viewer._state.statistics,
            is_snapshot=False,
        )
        assert viewer.apply_stream_message(stream_msg) is True
        assert viewer._prev_world is None
        assert viewer.pitch_canvas._world == jumped_world

        # Authoritative simulation invariance: 0.25x playback vs 4.0x vs headless produce identical hash.
        req = _make_match_req(seed=248, max_ticks=30)
        s_ref = bridge.create_match(req)
        ref_end = bridge.step_match(s_ref.match_id, ticks=10)
        ref_hash = hash_world_state(ref_end.world)

        s_slow = bridge.create_match(req)
        viewer.bind_match(s_slow, start_paused=True)
        viewer.speed_combo.setCurrentIndex(viewer.speed_combo.findData(0.25))
        viewer.toggle_play_pause()
        while viewer._state.tick < 10:
            viewer._on_timer_tick(elapsed_override_s=0.016)
        assert viewer._state.tick == 10
        assert (
            hash_world_state(
                viewer._state.world.model_copy(update={"match_id": ref_end.world.match_id})
            )
            == ref_hash
        )
        assert replay_recorded_match(bridge.get_match_replay(s_slow.match_id)).matched is True

        # Screen 6 report replay seek & restart-from-end behave cleanly.
        report = MatchReportScreen(bridge)
        try:
            report.load_match_report(s_slow.match_id)
            report.replay_slider.setValue(4)
            assert report._frame_idx == 4
            assert report.replay_pitch._world == report._frames[4].world
            report.replay_slider.setValue(len(report._frames) - 1)
            report.toggle_replay()
            assert report._frame_idx == 0
            assert report.replay_pitch._world == report._frames[0].world
            report.toggle_replay()
        finally:
            report.close()
    finally:
        viewer.close()
        bridge.close()
        app.processEvents()


def test_step49_tick3_substitution_replay_and_repeated_finalization() -> None:
    cat = CatalogService("data")
    mgr = MatchSessionManager(cat)
    extras = _find_extra_players(cat, 3)

    # Scenario A: step(3) -> get_replay() -> sub1 -> get_replay() (previously final_world_mismatch).
    st_a = mgr.create_match(_make_match_req(seed=49, home_subs=tuple(extras[:2])))
    mgr.step_match(st_a.match_id, 3)
    r_before = mgr.get_replay(st_a.match_id)
    assert replay_recorded_match(r_before).matched is True
    session_a = mgr._require(st_a.match_id)
    saved_hashes = list(session_a.recorder._state_hashes)  # type: ignore[attr-defined]
    r_before_2 = mgr.get_replay(st_a.match_id)
    assert r_before.model_dump_json() == r_before_2.model_dump_json()
    assert list(session_a.recorder._state_hashes) == saved_hashes  # type: ignore[attr-defined]

    sub_a = mgr.apply_manual_substitution(
        st_a.match_id,
        ManualSubstitutionRequest(team_id="home", player_out_id="home_05", player_in_id=extras[0].player_id),
    )
    assert sub_a.accepted is True and sub_a.tick == 3
    r_imm_a = mgr.get_replay(st_a.match_id)
    assert len(r_imm_a.pending_substitutions) == 1
    ver_imm_a = replay_recorded_match(r_imm_a)
    assert ver_imm_a.matched is True, ver_imm_a.divergence_reason
    trace_a = build_replay_trace(r_imm_a)
    assert hash_world_state(trace_a[-1].world) == hash_world_state(r_imm_a.final_world)

    # Scenario B: step(3) -> sub1 -> get_replay() -> step(3) -> get_replay() -> stop() -> get_replay()
    # (previously permanent state_hash_mismatch at tick 2!).
    st_b = mgr.create_match(_make_match_req(seed=49, home_subs=tuple(extras[:2]), away_subs=(extras[2],)))
    mgr.step_match(st_b.match_id, 3)
    assert mgr.apply_manual_substitution(
        st_b.match_id,
        ManualSubstitutionRequest(team_id="home", player_out_id="home_05", player_in_id=extras[0].player_id),
    ).accepted is True
    r_b1 = mgr.get_replay(st_b.match_id)
    assert replay_recorded_match(r_b1).matched is True
    r_b1_repeat = mgr.get_replay(st_b.match_id)
    assert r_b1.model_dump_json() == r_b1_repeat.model_dump_json()

    # Multiple substitutions before the next tick (same team + away team).
    assert mgr.apply_manual_substitution(
        st_b.match_id,
        ManualSubstitutionRequest(team_id="home", player_out_id="home_06", player_in_id=extras[1].player_id),
    ).accepted is True
    assert mgr.apply_manual_substitution(
        st_b.match_id,
        ManualSubstitutionRequest(team_id="away", player_out_id="away_04", player_in_id=extras[2].player_id),
    ).accepted is True
    r_b_multi = mgr.get_replay(st_b.match_id)
    assert len(r_b_multi.pending_substitutions) == 3
    ver_b_multi = replay_recorded_match(r_b_multi)
    assert ver_b_multi.matched is True, ver_b_multi.divergence_reason

    mgr.step_match(st_b.match_id, 3)
    r_b2 = mgr.get_replay(st_b.match_id)
    assert r_b2.pending_substitutions == ()
    assert sum(len(t.substitutions) for t in r_b2.tick_inputs) == 3
    ver_b2 = replay_recorded_match(r_b2)
    assert ver_b2.matched is True, ver_b2.divergence_reason

    mgr.stop_match(st_b.match_id)
    r_b3 = mgr.get_replay(st_b.match_id)
    ver_b3 = replay_recorded_match(r_b3)
    assert ver_b3.matched is True, ver_b3.divergence_reason


def test_step49_substitution_at_tick_zero_and_hash_interval_boundary() -> None:
    cat = CatalogService("data")
    mgr = MatchSessionManager(cat)
    extras = _find_extra_players(cat, 2)

    # Tick 0 (no steps yet).
    st0 = mgr.create_match(_make_match_req(seed=149, home_subs=(extras[0],)))
    assert mgr.apply_manual_substitution(
        st0.match_id,
        ManualSubstitutionRequest(team_id="home", player_out_id="home_03", player_in_id=extras[0].player_id),
    ).accepted is True
    r0 = mgr.get_replay(st0.match_id)
    assert r0.tick_inputs == ()
    assert len(r0.pending_substitutions) == 1
    assert replay_recorded_match(r0).matched is True
    mgr.step_match(st0.match_id, 2)
    assert replay_recorded_match(mgr.get_replay(st0.match_id)).matched is True

    # Right after hash-interval tick 20 (step 21 -> world.tick == 21).
    st21 = mgr.create_match(_make_match_req(seed=249, home_subs=(extras[1],)))
    mgr.step_match(st21.match_id, 21)
    assert mgr.apply_manual_substitution(
        st21.match_id,
        ManualSubstitutionRequest(team_id="home", player_out_id="home_04", player_in_id=extras[1].player_id),
    ).accepted is True
    r21 = mgr.get_replay(st21.match_id)
    assert replay_recorded_match(r21).matched is True
    mgr.step_match(st21.match_id, 3)
    mgr.stop_match(st21.match_id)
    assert replay_recorded_match(mgr.get_replay(st21.match_id)).matched is True

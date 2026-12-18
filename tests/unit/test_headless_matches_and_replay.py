"""Unit and integration tests for Step 11 headless match execution and replay (§16.1, §18, §26)."""

from __future__ import annotations

from pathlib import Path

from simulation.events.schemas import MatchEventType
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import hash_world_state, load_replay, save_replay
from simulation.run_match import main, run_headless_match
from simulation.world_state import MatchPeriod, MatchPlayPhase


def test_short_headless_match_runs_both_halves_to_full_time_with_valid_invariants() -> None:
    result = run_headless_match(seed=7, nominal_half_seconds=5.0, hash_interval_ticks=20)
    summary = result.summary

    assert summary.final_period == MatchPeriod.FULL_TIME
    assert result.final_world.play_phase == MatchPlayPhase.FULL_TIME
    assert 200 <= summary.ticks_executed <= 202
    assert result.final_world.clock.period_elapsed_seconds >= 5.0
    assert summary.boundary_violations == 0
    assert summary.illegal_possession_states == 0
    assert summary.passes_attempted > 0
    assert summary.steps_per_second > 0.0
    assert result.final_world.home_attacks_positive_x is False

    period_starts = [e for e in result.events if e.event_type == MatchEventType.PERIOD_START]
    period_ends = [e for e in result.events if e.event_type == MatchEventType.PERIOD_END]
    assert len(period_starts) == 1
    assert period_starts[0].period == MatchPeriod.SECOND_HALF
    assert len(period_ends) == 2


def test_same_seed_and_config_reproduce_identical_headless_match() -> None:
    result_a = run_headless_match(seed=101, max_ticks=80, hash_interval_ticks=20)
    result_b = run_headless_match(seed=101, max_ticks=80, hash_interval_ticks=20)

    assert result_a.final_world == result_b.final_world
    assert result_a.events == result_b.events
    assert result_a.summary.final_state_hash == result_b.summary.final_state_hash

    assert result_a.replay is not None
    metadata = result_a.replay.metadata
    assert metadata.seed == 101
    assert metadata.dt_seconds > 0.0
    assert len(metadata.home_lineup) == 11
    assert len(metadata.away_lineup) == 11
    assert metadata.engine_version
    assert metadata.physics_config_version
    assert metadata.rule_config_version
    assert metadata.player_profile_versions
    assert metadata.policy_versions
    assert metadata.tactical_controller_versions
    assert metadata.dataset_provenance


def test_replay_roundtrip_and_verification_across_both_halves(tmp_path: Path) -> None:
    result = run_headless_match(seed=17, nominal_half_seconds=4.0, hash_interval_ticks=20)
    assert result.replay is not None

    replay_file = save_replay(result.replay, tmp_path / "match_17.json.gz")
    assert replay_file.exists()

    loaded = load_replay(replay_file)
    verification = replay_recorded_match(loaded)
    assert verification.matched is True
    assert verification.first_divergent_tick is None
    assert verification.verified_ticks == result.summary.ticks_executed


def test_replay_verifier_reports_first_divergent_tick_on_hash_or_event_mismatch() -> None:
    result = run_headless_match(seed=23, max_ticks=60, hash_interval_ticks=20)
    assert result.replay is not None
    replay = result.replay

    tampered_hashes = tuple(
        item.model_copy(update={"state_hash": "0" * 64}) if item.tick == 40 else item
        for item in replay.state_hashes
    )
    hash_result = replay_recorded_match(replay.model_copy(update={"state_hashes": tampered_hashes}))
    assert hash_result.matched is False
    assert hash_result.first_divergent_tick == 40
    assert hash_result.divergence_reason == "state_hash_mismatch"

    assert len(replay.events) > 0
    first_event_tick = replay.events[0].tick
    event_result = replay_recorded_match(replay.model_copy(update={"events": replay.events[1:]}))
    assert event_result.matched is False
    assert event_result.first_divergent_tick == first_event_tick
    assert event_result.divergence_reason == "events_mismatch"


def test_multi_seed_batch_maintains_zero_illegal_states_and_replay_parity() -> None:
    final_hashes: list[str] = []
    for seed in (1, 2, 3):
        result = run_headless_match(seed=seed, max_ticks=60, hash_interval_ticks=20)
        assert result.summary.boundary_violations == 0
        assert result.summary.illegal_possession_states == 0
        assert result.replay is not None
        assert replay_recorded_match(result.replay).matched is True
        assert result.summary.final_state_hash == hash_world_state(result.final_world)
        final_hashes.append(result.summary.final_state_hash)

    assert len(final_hashes) == 3


def test_cli_entrypoint_executes_and_verifies_replay(tmp_path: Path, capsys) -> None:
    replay_path = tmp_path / "cli_replay.json"
    exit_code = main(
        [
            "--seed",
            "11",
            "--ticks",
            "40",
            "--replay-out",
            str(replay_path),
            "--verify-replay",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert replay_path.exists()
    assert '"matched": true' in captured.out

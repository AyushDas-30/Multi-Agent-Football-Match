"""Tests for Step 53: multi-file snapshot recovery and non-blocking full-match analytics."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import tracemalloc

import pytest

from backend.api.schemas.api_models import MatchCreateRequest
from backend.services.catalog_service import CatalogService
from backend.services.match_manager import MatchSessionManager
from player_model.ingestion import sync as sync_mod
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.ingestion.storage import load_ingested_dataset
from player_model.ingestion.sync import DataSnapshotSyncManager, _backup_path_for
from player_model.profiles.storage import load_player_profiles
from tests.unit.test_snapshot_sync import _make_team_bundle


def _make_bundle(season_tag: str, goals: int) -> IngestedDatasetBundle:
    del season_tag
    return _make_team_bundle(home_extra_goal=(goals > 2), duration_seconds=5400.0 + goals)


@pytest.mark.parametrize(
    "fail_filename",
    [
        "dataset_bundle.json.gz",
        "provenance.json",
        "validation_report.json",
        "profiles.json.gz",
        "sync_status.json",
    ],
)
def test_step53_rollback_at_every_write_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_filename: str
) -> None:
    mgr = DataSnapshotSyncManager(tmp_path)
    src = "test_src"
    v1 = _make_bundle("2025/26", goals=2)
    r1 = mgr.refresh(src, lambda: v1, snapshot_date="2026-12-01", require_real_data=False)
    assert r1.status.last_attempt_status == "success"
    prev_sha = r1.status.active_snapshot_sha256

    orig_gz = sync_mod._atomic_write_gz
    orig_txt = sync_mod._atomic_write_text

    def _boom_gz(path: Path, content: str) -> None:
        if path.name == fail_filename:
            raise OSError(f"Simulated crash writing {fail_filename}")
        orig_gz(path, content)

    def _boom_txt(path: Path, content: str) -> None:
        if path.name == fail_filename:
            raise OSError(f"Simulated crash writing {fail_filename}")
        orig_txt(path, content)

    monkeypatch.setattr(sync_mod, "_atomic_write_gz", _boom_gz)
    monkeypatch.setattr(sync_mod, "_atomic_write_text", _boom_txt)

    v2 = _make_bundle("2025/26", goals=9)
    with pytest.raises(OSError, match=fail_filename):
        mgr.refresh(src, lambda: v2, snapshot_date="2026-12-02", require_real_data=False)

    monkeypatch.setattr(sync_mod, "_atomic_write_gz", orig_gz)
    monkeypatch.setattr(sync_mod, "_atomic_write_text", orig_txt)

    # All active files must match the previous usable v1 snapshot cleanly.
    status = mgr.get_sync_status(src)
    assert status is not None and status.active_snapshot_sha256 == prev_sha
    bundle = load_ingested_dataset(mgr._active_bundle_path(src))
    assert bundle.matches[0].duration_seconds == pytest.approx(5402.0)
    cohort = load_player_profiles(mgr._active_profiles_path(src))
    assert cohort.profiles[0].season == "2026/27"
    prov_on_disk = json.loads((mgr._active_bundle_path(src).parent / "provenance.json").read_text(encoding="utf-8"))
    assert prov_on_disk["provider"] == bundle.provenance.provider
    assert not mgr._journal_path(src).exists()


def test_step53_hard_crash_journal_recovery_and_nonblocking_analytics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Hard-crash recovery via lingering .activation_journal.json.
    smgr = DataSnapshotSyncManager(tmp_path)
    src = "crash_src"
    v1 = _make_bundle("2025/26", goals=3)
    r1 = smgr.refresh(src, lambda: v1, snapshot_date="2026-12-01", require_real_data=False)
    active_bundle = smgr._active_bundle_path(src)
    backup_bundle = _backup_path_for(active_bundle)
    backup_bundle.write_bytes(active_bundle.read_bytes())
    active_bundle.write_bytes(b"corrupted-partial-write")
    smgr._journal_path(src).write_text(
        json.dumps(
            {
                "source_key": src,
                "phase": "prepared",
                "targets": [{"target": str(active_bundle), "backup": str(backup_bundle), "existed": True}],
            }
        ),
        encoding="utf-8",
    )
    recovered = smgr.get_sync_status(src)
    assert recovered is not None and recovered.active_snapshot_sha256 == r1.status.active_snapshot_sha256
    assert not smgr._journal_path(src).exists()
    assert load_ingested_dataset(active_bundle).matches[0].duration_seconds == pytest.approx(5403.0)

    # 2. Full-match analytics (>512 ticks) runs OUTSIDE session.lock and covers early & late ticks.
    cat = CatalogService("data")
    mm = MatchSessionManager(cat)
    st = mm.create_match(MatchCreateRequest(seed=53, max_ticks=600, nominal_half_seconds=30.0))
    mm.step_match(st.match_id, 540)
    session = mm._require(st.match_id)

    lock_acquired_during_analytics: list[bool] = []
    import analytics.reports.match_analytics as ma_mod

    orig_from_replay = ma_mod.build_match_analytics_from_replay

    def _spy_from_replay(*args, **kwargs):
        def _probe() -> None:
            got = session.lock.acquire(blocking=False)
            lock_acquired_during_analytics.append(got)
            if got:
                session.lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=2.0)
        return orig_from_replay(*args, **kwargs)

    monkeypatch.setattr(ma_mod, "build_match_analytics_from_replay", _spy_from_replay)
    tracemalloc.start()
    t0 = time.perf_counter()
    report = mm.get_analytics(st.match_id)
    elapsed_s = time.perf_counter() - t0
    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert lock_acquired_during_analytics == [True], "session.lock was held during full replay analytics!"
    assert report.tick == 540
    assert report.home_heatmap.sample_count >= 540 * 11
    assert report.away_heatmap.sample_count >= 540 * 11
    assert elapsed_s < 60.0 and peak_bytes > 0

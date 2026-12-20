"""Tests for Step 64: installed library checks, kloppy/statsbombpy adapters, and cached offline fallback."""

from __future__ import annotations

from pathlib import Path

from player_model.ingestion.library_adapters import probe_installed_libraries
from player_model.ingestion.sync import DataSnapshotSyncManager
from tests.unit.test_snapshot_sync import _make_team_bundle


def test_step64_compatible_libraries_installed() -> None:
    statuses = {s.package: s for s in probe_installed_libraries()}
    assert statuses["statsbombpy"].installed is True
    assert statuses["kloppy"].installed is True
    assert statuses["statsbombpy"].version is not None
    assert statuses["kloppy"].version is not None


def test_step64_cached_operation_after_source_outage(tmp_path: Path) -> None:
    smgr = DataSnapshotSyncManager(tmp_path)
    src = "step64_statsbomb_cache"
    bundle = _make_team_bundle()
    first = smgr.refresh(src, lambda: bundle, snapshot_date="2026-12-20", require_real_data=False)
    assert first.status.last_attempt_status == "success"

    def _source_down():
        raise ConnectionError("Upstream source unavailable")

    failed = smgr.refresh(src, _source_down, snapshot_date="2026-12-21", require_real_data=False)
    assert failed.status.last_attempt_status == "failed"
    assert failed.used_cache_fallback is True
    offline = smgr.refresh(src, None, offline=True)
    assert offline.status.last_attempt_status == "offline_cached"
    assert offline.used_cache_fallback is True
    assert offline.snapshot_path is not None and Path(offline.snapshot_path).is_file()
    assert offline.status.active_snapshot_sha256 == first.status.active_snapshot_sha256

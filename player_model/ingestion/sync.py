"""Dated snapshot caching, incremental refresh, offline fallback, and sync status (Step 30)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date, datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from player_model.ingestion.schemas import IngestedDatasetBundle
from player_model.ingestion.storage import load_ingested_dataset
from player_model.profiles.generator import generate_player_profiles
from player_model.profiles.schemas import (
    PlayerProfile,
    PlayerProfileCohort,
    ProfileGenerationConfig,
)
from player_model.profiles.storage import load_player_profiles
from player_model.validation.coverage import validate_ingested_dataset

SyncAttemptStatus = Literal["success", "no_change", "failed", "offline_cached"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def _atomic_write_gz(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp, target)


def _backup_path_for(source: Path) -> Path:
    if source.name.endswith(".json.gz"):
        backup_name = source.name[: -len(".json.gz")] + ".prev.json.gz"
    elif source.name.endswith(".json"):
        backup_name = source.name[: -len(".json")] + ".prev.json"
    else:
        backup_name = source.name + ".prev"
    return source.with_name(backup_name)


def _backup_if_exists(source: Path) -> Path | None:
    if not source.is_file():
        return None
    target = _backup_path_for(source)
    tmp = target.with_name(target.name + ".tmp")
    shutil.copy2(source, tmp)
    os.replace(tmp, target)
    return target


class SnapshotSyncStatus(BaseModel):
    """Persisted sync state and last-successful-sync timestamp for one data source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_key: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    last_successful_sync_utc: str | None = None
    last_attempt_utc: str | None = None
    last_attempt_status: SyncAttemptStatus = "success"
    last_error: str | None = None
    active_snapshot_date: str | None = None
    active_snapshot_sha256: str | None = None
    active_snapshot_path: str | None = None
    offline_mode: bool = False
    fixture_count: int = Field(default=0, ge=0)
    player_count: int = Field(default=0, ge=0)


class SnapshotDiffSummary(BaseModel):
    """Fixture, squad, and affected-player changes detected between two snapshots."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    added_match_ids: tuple[str, ...] = ()
    changed_match_ids: tuple[str, ...] = ()
    unchanged_match_ids: tuple[str, ...] = ()
    added_player_keys: tuple[str, ...] = ()
    changed_player_keys: tuple[str, ...] = ()
    affected_player_ids: tuple[str, ...] = ()


class SyncRunResult(BaseModel):
    """Outcome returned by DataSnapshotSyncManager.refresh()."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: SnapshotSyncStatus
    diff: SnapshotDiffSummary | None = None
    regenerated_profile_count: int = Field(default=0, ge=0)
    used_cache_fallback: bool = False
    snapshot_path: str | None = None


def deduplicate_bundle(bundle: IngestedDatasetBundle) -> IngestedDatasetBundle:
    """Return a canonically sorted, duplicate-free bundle so repeated imports are idempotent."""
    matches = {m.match_id: m for m in bundle.matches}
    identities = {(i.player_id, i.team_id, i.season): i for i in bundle.identities}
    stats = {(s.player_id, s.team_id, s.season): s for s in bundle.season_stats}
    events = {e.event_id: e for e in bundle.events}
    return IngestedDatasetBundle(
        provenance=bundle.provenance,
        matches=tuple(matches[k] for k in sorted(matches)),
        identities=tuple(identities[k] for k in sorted(identities)),
        season_stats=tuple(stats[k] for k in sorted(stats)),
        events=tuple(events[k] for k in sorted(events)),
    )


def _canonical_content_hash(bundle: IngestedDatasetBundle) -> str:
    payload = {
        "matches": [m.model_dump(mode="json") for m in bundle.matches],
        "identities": [i.model_dump(mode="json") for i in bundle.identities],
        "season_stats": [s.model_dump(mode="json") for s in bundle.season_stats],
        "events": [e.model_dump(mode="json") for e in bundle.events],
    }
    return _sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _player_slice_hashes(bundle: IngestedDatasetBundle) -> dict[str, str]:
    events_by_key: dict[tuple[str, str], list[dict[str, object]]] = {}
    for ev in bundle.events:
        if ev.player_id is not None:
            events_by_key.setdefault((ev.player_id, ev.team_id), []).append(
                ev.model_dump(mode="json")
            )
    stats_by_key = {(s.player_id, s.team_id): s.model_dump(mode="json") for s in bundle.season_stats}
    hashes: dict[str, str] = {}
    for ident in bundle.identities:
        key = (ident.player_id, ident.team_id)
        label = f"{ident.player_id}:{ident.team_id}"
        slice_obj = {
            "identity": ident.model_dump(mode="json"),
            "stats": stats_by_key.get(key),
            "events": events_by_key.get(key, []),
        }
        hashes[label] = _sha256_text(json.dumps(slice_obj, sort_keys=True, separators=(",", ":")))
    return hashes


def compute_bundle_diff(
    previous: IngestedDatasetBundle | None, current: IngestedDatasetBundle
) -> SnapshotDiffSummary:
    """Identify added/changed fixtures, squad entries, and affected player IDs."""
    prev_matches = (
        {m.match_id: m.model_dump_json() for m in previous.matches} if previous else {}
    )
    added_m: list[str] = []
    changed_m: list[str] = []
    unchanged_m: list[str] = []
    for match in current.matches:
        cur_json = match.model_dump_json()
        if match.match_id not in prev_matches:
            added_m.append(match.match_id)
        elif prev_matches[match.match_id] != cur_json:
            changed_m.append(match.match_id)
        else:
            unchanged_m.append(match.match_id)

    prev_players = _player_slice_hashes(previous) if previous else {}
    curr_players = _player_slice_hashes(current)
    added_p = sorted(k for k in curr_players if k not in prev_players)
    changed_p = sorted(
        k for k in curr_players if k in prev_players and prev_players[k] != curr_players[k]
    )
    affected_ids = sorted({k.split(":", 1)[0] for k in added_p + changed_p})
    return SnapshotDiffSummary(
        added_match_ids=tuple(sorted(added_m)),
        changed_match_ids=tuple(sorted(changed_m)),
        unchanged_match_ids=tuple(sorted(unchanged_m)),
        added_player_keys=tuple(added_p),
        changed_player_keys=tuple(changed_p),
        affected_player_ids=tuple(affected_ids),
    )


def _merge_affected_profiles(
    previous_cohort: PlayerProfileCohort | None,
    fresh_cohort: PlayerProfileCohort,
    affected_player_ids: set[str],
) -> tuple[PlayerProfileCohort, int]:
    """Keep unchanged profiles verbatim and replace only profiles for affected players."""
    if previous_cohort is None:
        return fresh_cohort, len(fresh_cohort.profiles)
    prev_map = {(p.player_id, p.team_id, p.season): p for p in previous_cohort.profiles}
    merged: list[PlayerProfile] = []
    regenerated = 0
    for prof in fresh_cohort.profiles:
        key = (prof.player_id, prof.team_id, prof.season)
        if prof.player_id in affected_player_ids or key not in prev_map:
            merged.append(prof)
            regenerated += 1
        else:
            merged.append(prev_map[key])
    merged_cohort = PlayerProfileCohort(
        competition=fresh_cohort.competition,
        season=fresh_cohort.season,
        config=fresh_cohort.config,
        source_references=fresh_cohort.source_references,
        profiles=tuple(merged),
    )
    return merged_cohort, regenerated


class DataSnapshotSyncManager:
    """Manages dated snapshot caching, idempotent refreshes, failure safety, and offline reads."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.snapshots_root = self.data_dir / "snapshots"
        self.processed_root = self.data_dir / "processed"
        self.profiles_root = self.data_dir / "profiles"

    def _status_path(self, source_key: str) -> Path:
        return self.snapshots_root / source_key / "sync_status.json"

    def _journal_path(self, source_key: str) -> Path:
        return self.snapshots_root / source_key / ".activation_journal.json"

    def _active_bundle_path(self, source_key: str) -> Path:
        return self.processed_root / source_key / "dataset_bundle.json.gz"

    def _active_profiles_path(self, source_key: str) -> Path:
        return self.profiles_root / source_key / "profiles.json.gz"

    def recover_pending_activation(self, source_key: str) -> bool:
        """Restore previous active files if a prior multi-file activation was interrupted."""
        journal_path = self._journal_path(source_key)
        if not journal_path.is_file():
            return False
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        for entry in journal.get("targets", []):
            target = Path(entry["target"])
            backup = Path(entry["backup"])
            existed = bool(entry.get("existed", False))
            if existed and backup.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(backup, target)
            elif not existed and target.exists():
                target.unlink()
        journal_path.unlink(missing_ok=True)
        return True

    def _activate_snapshot_files(
        self,
        source_key: str,
        active_bundle_path: Path,
        active_profiles_path: Path,
        bundle_json: str,
        provenance_json: str,
        validation_json: str,
        profiles_json: str,
        status_json: str,
    ) -> None:
        """Atomically activate all snapshot files with rollback journal across write boundaries."""
        targets = (
            active_bundle_path,
            active_bundle_path.parent / "provenance.json",
            active_bundle_path.parent / "validation_report.json",
            active_profiles_path,
            self._status_path(source_key),
        )
        journal_entries: list[dict[str, object]] = []
        for target in targets:
            backup = _backup_path_for(target)
            existed = target.is_file()
            if existed:
                _backup_if_exists(target)
            journal_entries.append(
                {"target": str(target), "backup": str(backup), "existed": existed}
            )
        journal_path = self._journal_path(source_key)
        _atomic_write_text(
            journal_path,
            json.dumps({"source_key": source_key, "phase": "prepared", "targets": journal_entries}, indent=2),
        )
        try:
            _atomic_write_gz(active_bundle_path, bundle_json)
            _atomic_write_text(active_bundle_path.parent / "provenance.json", provenance_json)
            _atomic_write_text(active_bundle_path.parent / "validation_report.json", validation_json)
            _atomic_write_gz(active_profiles_path, profiles_json)
            _atomic_write_text(self._status_path(source_key), status_json)
        except Exception:
            self.recover_pending_activation(source_key)
            raise
        journal_path.unlink(missing_ok=True)

    def get_sync_status(self, source_key: str) -> SnapshotSyncStatus | None:
        self.recover_pending_activation(source_key)
        path = self._status_path(source_key)
        if not path.is_file():
            return None
        return SnapshotSyncStatus.model_validate_json(path.read_text(encoding="utf-8"))

    def list_sync_statuses(self) -> tuple[SnapshotSyncStatus, ...]:
        if not self.snapshots_root.exists():
            return ()
        items: list[SnapshotSyncStatus] = []
        for path in sorted(self.snapshots_root.glob("*/sync_status.json")):
            items.append(SnapshotSyncStatus.model_validate_json(path.read_text(encoding="utf-8")))
        return tuple(items)

    def _save_status(self, status: SnapshotSyncStatus) -> None:
        _atomic_write_text(self._status_path(status.source_key), status.model_dump_json(indent=2))

    def _handle_offline(self, source_key: str, existing: SnapshotSyncStatus | None, now: str) -> SyncRunResult:
        active_bundle = self._active_bundle_path(source_key)
        if existing is None or not active_bundle.is_file():
            raise FileNotFoundError(
                f"Offline mode requested for {source_key!r}, but no cached snapshot exists."
            )
        updated = existing.model_copy(
            update={
                "last_attempt_utc": now,
                "last_attempt_status": "offline_cached",
                "offline_mode": True,
            }
        )
        self._save_status(updated)
        return SyncRunResult(
            status=updated,
            diff=None,
            regenerated_profile_count=0,
            used_cache_fallback=True,
            snapshot_path=str(active_bundle),
        )

    def _handle_failure(
        self,
        source_key: str,
        existing: SnapshotSyncStatus | None,
        now: str,
        error_msg: str,
    ) -> SyncRunResult:
        if existing is not None:
            updated = existing.model_copy(
                update={
                    "last_attempt_utc": now,
                    "last_attempt_status": "failed",
                    "last_error": error_msg,
                    "offline_mode": False,
                }
            )
        else:
            updated = SnapshotSyncStatus(
                source_key=source_key,
                provider="unknown",
                competition="unknown",
                season="unknown",
                last_successful_sync_utc=None,
                last_attempt_utc=now,
                last_attempt_status="failed",
                last_error=error_msg,
                offline_mode=False,
            )
        self._save_status(updated)
        return SyncRunResult(
            status=updated,
            diff=None,
            regenerated_profile_count=0,
            used_cache_fallback=existing is not None,
            snapshot_path=existing.active_snapshot_path if existing else None,
        )

    def refresh(
        self,
        source_key: str,
        fetcher: Callable[[], IngestedDatasetBundle] | None = None,
        *,
        snapshot_date: date | str | None = None,
        offline: bool = False,
        require_real_data: bool = True,
        historical_profiles: Sequence[PlayerProfile] = (),
        profile_config: ProfileGenerationConfig | None = None,
    ) -> SyncRunResult:
        """Fetch, validate, deduplicate, cache dated snapshot, and update affected profiles."""
        now = _utc_now_iso()
        existing = self.get_sync_status(source_key)
        if offline or fetcher is None:
            return self._handle_offline(source_key, existing, now)

        try:
            raw_bundle = fetcher()
            bundle = deduplicate_bundle(raw_bundle)
            report = validate_ingested_dataset(bundle, require_real_data=require_real_data)
            if not report.valid:
                raise ValueError(f"Validation failed: {'; '.join(report.errors)}")
        except Exception as exc:
            return self._handle_failure(source_key, existing, now, str(exc))

        active_bundle_path = self._active_bundle_path(source_key)
        active_profiles_path = self._active_profiles_path(source_key)
        content_hash = _canonical_content_hash(bundle)
        if (
            existing is not None
            and existing.active_snapshot_sha256 == content_hash
            and active_bundle_path.is_file()
        ):
            no_change = existing.model_copy(
                update={
                    "last_attempt_utc": now,
                    "last_attempt_status": "no_change",
                    "last_error": None,
                    "offline_mode": False,
                }
            )
            self._save_status(no_change)
            return SyncRunResult(
                status=no_change,
                diff=compute_bundle_diff(bundle, bundle),
                regenerated_profile_count=0,
                used_cache_fallback=False,
                snapshot_path=existing.active_snapshot_path,
            )

        previous_bundle = (
            load_ingested_dataset(active_bundle_path) if active_bundle_path.is_file() else None
        )
        previous_cohort = (
            load_player_profiles(active_profiles_path) if active_profiles_path.is_file() else None
        )
        diff = compute_bundle_diff(previous_bundle, bundle)
        fresh_cohort = generate_player_profiles(
            bundle,
            config=profile_config,
            historical_profiles=historical_profiles,
            require_real_data=require_real_data,
        )
        merged_cohort, regenerated_count = _merge_affected_profiles(
            previous_cohort, fresh_cohort, set(diff.affected_player_ids)
        )

        snap_day = (
            snapshot_date.isoformat()
            if isinstance(snapshot_date, date)
            else (snapshot_date or date.today().isoformat())
        )
        snap_dir = self.snapshots_root / source_key / snap_day
        snap_bundle_path = snap_dir / "dataset_bundle.json.gz"
        bundle_json = bundle.model_dump_json(indent=2)
        _atomic_write_gz(snap_bundle_path, bundle_json)
        _atomic_write_text(
            snap_dir / "manifest.json",
            json.dumps(
                {
                    "source_key": source_key,
                    "snapshot_date": snap_day,
                    "synced_at_utc": now,
                    "sha256": content_hash,
                    "fixture_count": len(bundle.matches),
                    "player_count": len(bundle.identities),
                    "diff": diff.model_dump(mode="json"),
                },
                indent=2,
            ),
        )

        status = SnapshotSyncStatus(
            source_key=source_key,
            provider=bundle.provenance.provider,
            competition=bundle.provenance.competition,
            season=bundle.provenance.season,
            last_successful_sync_utc=now,
            last_attempt_utc=now,
            last_attempt_status="success",
            last_error=None,
            active_snapshot_date=snap_day,
            active_snapshot_sha256=content_hash,
            active_snapshot_path=str(snap_bundle_path),
            offline_mode=False,
            fixture_count=len(bundle.matches),
            player_count=len(bundle.identities),
        )
        self._activate_snapshot_files(
            source_key=source_key,
            active_bundle_path=active_bundle_path,
            active_profiles_path=active_profiles_path,
            bundle_json=bundle_json,
            provenance_json=bundle.provenance.model_dump_json(indent=2),
            validation_json=report.model_dump_json(indent=2),
            profiles_json=merged_cohort.model_dump_json(indent=2),
            status_json=status.model_dump_json(indent=2),
        )
        return SyncRunResult(
            status=status,
            diff=diff,
            regenerated_profile_count=regenerated_count,
            used_cache_fallback=False,
            snapshot_path=str(snap_bundle_path),
        )

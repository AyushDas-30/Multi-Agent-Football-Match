"""Stable internal IDs, provider mappings, and dated club memberships (Step 27)."""

from __future__ import annotations

from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from player_model.ingestion.schemas import IngestedDatasetBundle

EntityType = Literal["player", "club", "competition"]
MembershipType = Literal["permanent", "loan", "youth", "unknown"]


def _normalize_key(value: str) -> str:
    return value.strip().lower()


def _deterministic_id(prefix: str, provider: str, external_id: str) -> str:
    token = f"{_normalize_key(provider)}:{external_id.strip()}".encode("utf-8")
    digest = hashlib.sha256(token).hexdigest()[:12]
    return f"{prefix}_{digest}"


def make_internal_player_id(provider: str, external_id: str) -> str:
    """Return a deterministic internal player ID for a (provider, external_id) pair."""
    return _deterministic_id("ply", provider, external_id)


def make_internal_team_id(provider: str, external_id: str) -> str:
    """Return a deterministic internal club ID for a (provider, external_id) pair."""
    return _deterministic_id("clb", provider, external_id)


class ProviderIdMapping(BaseModel):
    """Cross-provider identifier mapping linking an external ID to one stable internal ID."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str = Field(min_length=1)
    external_id: str = Field(min_length=1)
    internal_id: str = Field(min_length=1)
    entity_type: EntityType = "player"
    season: str | None = None

    @model_validator(mode="after")
    def _normalize(self) -> ProviderIdMapping:
        object.__setattr__(self, "provider", _normalize_key(self.provider))
        object.__setattr__(self, "external_id", self.external_id.strip())
        object.__setattr__(self, "internal_id", self.internal_id.strip())
        return self


class ClubMembershipRecord(BaseModel):
    """Dated player-to-club membership supporting transfers, loans, and multi-season history."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    internal_player_id: str = Field(min_length=1)
    internal_team_id: str = Field(min_length=1)
    team_name: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    valid_from: date | None = None
    valid_to: date | None = None
    membership_type: MembershipType = "permanent"
    source_provider: str = "statsbomb"

    @model_validator(mode="after")
    def _validate_dates(self) -> ClubMembershipRecord:
        if self.valid_from is not None and self.valid_to is not None:
            if self.valid_to < self.valid_from:
                raise ValueError(
                    f"valid_to ({self.valid_to}) must be >= valid_from ({self.valid_from})."
                )
        object.__setattr__(self, "source_provider", _normalize_key(self.source_provider))
        return self

    def is_active_on(self, on_date: date) -> bool:
        """Return True if this membership covers the given calendar date."""
        if self.valid_from is not None and on_date < self.valid_from:
            return False
        if self.valid_to is not None and on_date > self.valid_to:
            return False
        return True

    def dedup_key(self) -> tuple[str, str, str, str, date | None, date | None]:
        return (
            self.internal_player_id,
            self.internal_team_id,
            self.competition,
            self.season,
            self.valid_from,
            self.valid_to,
        )


class RegistrySnapshot(BaseModel):
    """Serializable file snapshot of the player identity registry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    mappings: tuple[ProviderIdMapping, ...] = ()
    memberships: tuple[ClubMembershipRecord, ...] = ()


class PlayerIdentityRegistry:
    """In-memory indexed registry of internal IDs, provider aliases, and club memberships."""

    def __init__(self) -> None:
        self._map_by_ext: dict[tuple[EntityType, str, str], ProviderIdMapping] = {}
        self._maps_by_internal: dict[tuple[EntityType, str], list[ProviderIdMapping]] = {}
        self._ext_to_internals: dict[tuple[EntityType, str], set[str]] = {}
        self._internal_ids: dict[EntityType, set[str]] = {
            "player": set(),
            "club": set(),
            "competition": set(),
        }
        self._memberships_by_player: dict[str, dict[tuple[str, str, str, str, date | None, date | None], ClubMembershipRecord]] = {}

    def register_mapping(
        self,
        provider: str,
        external_id: str,
        internal_id: str | None = None,
        *,
        entity_type: EntityType = "player",
        season: str | None = None,
    ) -> str:
        """Register or link a provider external ID to a stable internal ID and return it."""
        norm_provider = _normalize_key(provider)
        norm_ext = external_id.strip()
        ext_key = (entity_type, norm_provider, norm_ext)
        existing = self._map_by_ext.get(ext_key)
        if existing is not None:
            if internal_id is not None and existing.internal_id != internal_id.strip():
                raise ValueError(
                    f"Mapping conflict for ({norm_provider}, {norm_ext}): "
                    f"already linked to {existing.internal_id!r}, not {internal_id!r}."
                )
            return existing.internal_id

        if internal_id is None:
            prefix = "ply" if entity_type == "player" else "clb" if entity_type == "club" else "cmp"
            resolved = _deterministic_id(prefix, norm_provider, norm_ext)
        else:
            resolved = internal_id.strip()

        mapping = ProviderIdMapping(
            provider=norm_provider,
            external_id=norm_ext,
            internal_id=resolved,
            entity_type=entity_type,
            season=season,
        )
        self._map_by_ext[ext_key] = mapping
        self._maps_by_internal.setdefault((entity_type, resolved), []).append(mapping)
        self._ext_to_internals.setdefault((entity_type, norm_ext), set()).add(resolved)
        self._internal_ids[entity_type].add(resolved)
        return resolved

    def resolve_internal_id(
        self,
        provider: str,
        external_id: str,
        *,
        entity_type: EntityType = "player",
    ) -> str | None:
        """Resolve an internal ID from an exact (provider, external_id) pair."""
        mapping = self._map_by_ext.get((entity_type, _normalize_key(provider), external_id.strip()))
        return mapping.internal_id if mapping is not None else None

    def resolve_by_any_id(
        self,
        identifier: str,
        *,
        provider: str | None = None,
        entity_type: EntityType = "player",
    ) -> str | None:
        """Resolve an internal ID given either an internal ID, provider+external, or unique alias."""
        clean = identifier.strip()
        if provider is not None:
            hit = self.resolve_internal_id(provider, clean, entity_type=entity_type)
            if hit is not None:
                return hit
        if clean in self._internal_ids[entity_type]:
            return clean
        matches = self._ext_to_internals.get((entity_type, clean))
        if matches and len(matches) == 1:
            return next(iter(matches))
        return None

    def get_provider_mappings(
        self, internal_id: str, *, entity_type: EntityType = "player"
    ) -> tuple[ProviderIdMapping, ...]:
        """Return all provider aliases mapped to the given internal ID."""
        items = self._maps_by_internal.get((entity_type, internal_id.strip()), ())
        return tuple(sorted(items, key=lambda m: (m.provider, m.external_id)))

    def record_membership(self, membership: ClubMembershipRecord) -> None:
        """Insert a dated club membership without creating duplicates."""
        bucket = self._memberships_by_player.setdefault(membership.internal_player_id, {})
        bucket[membership.dedup_key()] = membership
        self._internal_ids["player"].add(membership.internal_player_id)
        self._internal_ids["club"].add(membership.internal_team_id)

    def get_memberships(
        self,
        internal_player_id: str,
        *,
        season: str | None = None,
        competition: str | None = None,
        team_id: str | None = None,
        on_date: date | None = None,
    ) -> tuple[ClubMembershipRecord, ...]:
        """Return matching memberships sorted chronologically by season and start date."""
        bucket = self._memberships_by_player.get(internal_player_id.strip(), {})
        items = [
            m
            for m in bucket.values()
            if (season is None or m.season == season)
            and (competition is None or m.competition == competition)
            and (team_id is None or m.internal_team_id == team_id)
            and (on_date is None or m.is_active_on(on_date))
        ]
        items.sort(key=lambda m: (m.season, m.valid_from or date.min, m.internal_team_id))
        return tuple(items)

    def active_club_on(
        self,
        internal_player_id: str,
        on_date: date,
        *,
        competition: str | None = None,
    ) -> ClubMembershipRecord | None:
        """Return the active club membership for a player on a given date (latest start wins)."""
        matches = self.get_memberships(
            internal_player_id, competition=competition, on_date=on_date
        )
        if not matches:
            return None
        return max(matches, key=lambda m: (m.valid_from or date.min, m.season))

    def register_from_bundle(self, bundle: IngestedDatasetBundle) -> None:
        """Populate provider mappings and memberships from an existing IngestedDatasetBundle."""
        provider = bundle.provenance.provider
        for identity in bundle.identities:
            pid = self.register_mapping(
                provider,
                identity.player_id,
                internal_id=identity.player_id,
                entity_type="player",
                season=identity.season,
            )
            tid = self.register_mapping(
                provider,
                identity.team_id,
                internal_id=identity.team_id,
                entity_type="club",
                season=identity.season,
            )
            self.record_membership(
                ClubMembershipRecord(
                    internal_player_id=pid,
                    internal_team_id=tid,
                    team_name=identity.team_name,
                    competition=identity.competition,
                    season=identity.season,
                    source_provider=provider,
                )
            )

    def to_snapshot(self) -> RegistrySnapshot:
        """Export an immutable, sorted snapshot suitable for JSON/gzip persistence."""
        mappings = tuple(
            sorted(
                self._map_by_ext.values(),
                key=lambda m: (m.entity_type, m.internal_id, m.provider, m.external_id),
            )
        )
        memberships = tuple(
            sorted(
                (m for bucket in self._memberships_by_player.values() for m in bucket.values()),
                key=lambda m: (
                    m.internal_player_id,
                    m.season,
                    m.valid_from or date.min,
                    m.internal_team_id,
                ),
            )
        )
        return RegistrySnapshot(mappings=mappings, memberships=memberships)

    @classmethod
    def from_snapshot(cls, snapshot: RegistrySnapshot) -> PlayerIdentityRegistry:
        """Reconstruct an indexed registry from a validated RegistrySnapshot."""
        registry = cls()
        for mapping in snapshot.mappings:
            registry.register_mapping(
                mapping.provider,
                mapping.external_id,
                mapping.internal_id,
                entity_type=mapping.entity_type,
                season=mapping.season,
            )
        for membership in snapshot.memberships:
            registry.record_membership(membership)
        return registry

    def save(self, path: str | Path) -> Path:
        """Persist the registry snapshot to .json or .json.gz."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_snapshot().model_dump_json(indent=2)
        if target.suffix == ".gz":
            with gzip.open(target, "wt", encoding="utf-8") as handle:
                handle.write(payload)
        else:
            target.write_text(payload, encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> PlayerIdentityRegistry:
        """Load and validate a registry snapshot from .json or .json.gz."""
        source = Path(path)
        if source.suffix == ".gz":
            with gzip.open(source, "rt", encoding="utf-8") as handle:
                raw = handle.read()
        else:
            raw = source.read_text(encoding="utf-8")
        return cls.from_snapshot(RegistrySnapshot.model_validate_json(raw))


def save_identity_registry(registry: PlayerIdentityRegistry, path: str | Path) -> Path:
    """Convenience wrapper saving a PlayerIdentityRegistry snapshot to disk."""
    return registry.save(path)


def load_identity_registry(path: str | Path) -> PlayerIdentityRegistry:
    """Convenience wrapper loading a PlayerIdentityRegistry snapshot from disk."""
    return PlayerIdentityRegistry.load(path)

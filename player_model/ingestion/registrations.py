"""Squad registrations, transfers, loans, club status, and availability (Step 28)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
import gzip
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from player_model.ingestion.registry import ClubMembershipRecord, PlayerIdentityRegistry

ClubDivisionStatus = Literal["retained", "promoted", "relegated"]
RegistrationType = Literal["permanent", "loan", "youth", "unknown"]
TransferKind = Literal["permanent", "loan", "loan_return", "free_agent", "promotion"]
AvailabilityKind = Literal["injured", "suspended", "international_duty", "other"]


def _norm(value: str) -> str:
    return value.strip().lower()


def _date_in_window(on_date: date, start: date | None, end: date | None) -> bool:
    if start is not None and on_date < start:
        return False
    if end is not None and on_date > end:
        return False
    return True


def _check_window(start: date | None, end: date | None, label_start: str, label_end: str) -> None:
    if start is not None and end is not None and end < start:
        raise ValueError(f"{label_end} ({end}) must be >= {label_start} ({start}).")


class ClubRegistrationRecord(BaseModel):
    """Competition-season club registration tracking retained, promoted, and relegated clubs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    internal_team_id: str = Field(min_length=1)
    team_name: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    division_status: ClubDivisionStatus = "retained"
    registered_from: date | None = None
    registered_to: date | None = None
    previous_competition: str | None = None
    source_provider: str = "statsbomb"

    @model_validator(mode="after")
    def _validate(self) -> ClubRegistrationRecord:
        _check_window(self.registered_from, self.registered_to, "registered_from", "registered_to")
        object.__setattr__(self, "source_provider", _norm(self.source_provider))
        return self

    def is_active_on(self, on_date: date) -> bool:
        if self.division_status == "relegated":
            return False
        return _date_in_window(on_date, self.registered_from, self.registered_to)

    def dedup_key(self) -> tuple[str, str, str]:
        return (self.internal_team_id, self.competition, self.season)


class PlayerRegistrationRecord(BaseModel):
    """Dated registration linking a player to an eligible club squad for a competition-season."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    internal_player_id: str = Field(min_length=1)
    internal_team_id: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    registered_from: date
    registered_to: date | None = None
    registration_type: RegistrationType = "permanent"
    loan_from_team_id: str | None = None
    jersey_number: int | None = Field(default=None, ge=1, le=99)
    source_provider: str = "statsbomb"

    @model_validator(mode="after")
    def _validate(self) -> PlayerRegistrationRecord:
        _check_window(self.registered_from, self.registered_to, "registered_from", "registered_to")
        object.__setattr__(self, "source_provider", _norm(self.source_provider))
        return self

    def is_active_on(self, on_date: date) -> bool:
        return _date_in_window(on_date, self.registered_from, self.registered_to)

    def dedup_key(self) -> tuple[str, str, str, str, date]:
        return (
            self.internal_player_id,
            self.internal_team_id,
            self.competition,
            self.season,
            self.registered_from,
        )


class TransferRecord(BaseModel):
    """Immutable transfer or loan movement record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    internal_player_id: str = Field(min_length=1)
    from_team_id: str | None = None
    to_team_id: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    effective_date: date
    end_date: date | None = None
    transfer_kind: TransferKind = "permanent"
    source_provider: str = "statsbomb"

    @model_validator(mode="after")
    def _validate(self) -> TransferRecord:
        _check_window(self.effective_date, self.end_date, "effective_date", "end_date")
        object.__setattr__(self, "source_provider", _norm(self.source_provider))
        return self

    def dedup_key(self) -> tuple[str, str | None, str, str, str, date, str]:
        return (
            self.internal_player_id,
            self.from_team_id,
            self.to_team_id,
            self.competition,
            self.season,
            self.effective_date,
            self.transfer_kind,
        )


class PlayerAvailabilityRecord(BaseModel):
    """Injury, suspension, or temporary unavailability window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    internal_player_id: str = Field(min_length=1)
    internal_team_id: str | None = None
    status: AvailabilityKind
    reason: str = Field(min_length=1)
    unavailable_from: date
    unavailable_until: date | None = None
    matches_remaining: int | None = Field(default=None, ge=0)
    source_provider: str = "statsbomb"

    @model_validator(mode="after")
    def _validate(self) -> PlayerAvailabilityRecord:
        _check_window(
            self.unavailable_from, self.unavailable_until, "unavailable_from", "unavailable_until"
        )
        object.__setattr__(self, "source_provider", _norm(self.source_provider))
        return self

    def blocks_on(self, on_date: date) -> bool:
        if self.matches_remaining is not None and self.matches_remaining == 0:
            return False
        return _date_in_window(on_date, self.unavailable_from, self.unavailable_until)

    def dedup_key(self) -> tuple[str, str, date, str]:
        return (self.internal_player_id, self.status, self.unavailable_from, self.reason)


class SquadEligibilityReport(BaseModel):
    """Outcome of validating a team's matchday starters and substitutes on a given date."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: str
    competition: str
    season: str
    on_date: date
    division_status: ClubDivisionStatus | None = None
    valid: bool
    eligible_starters: tuple[str, ...] = ()
    eligible_substitutes: tuple[str, ...] = ()
    ineligible_players: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    errors: tuple[str, ...] = ()


class RegistrationsSnapshot(BaseModel):
    """Serializable file snapshot of clubs, player registrations, transfers, and availability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    clubs: tuple[ClubRegistrationRecord, ...] = ()
    player_registrations: tuple[PlayerRegistrationRecord, ...] = ()
    transfers: tuple[TransferRecord, ...] = ()
    availability: tuple[PlayerAvailabilityRecord, ...] = ()


class SquadRegistrationStore:
    """In-memory indexed store managing club status, squad registrations, transfers, and bans."""

    def __init__(self) -> None:
        self._clubs: dict[tuple[str, str, str], ClubRegistrationRecord] = {}
        self._player_regs: dict[tuple[str, str, str, str, date], PlayerRegistrationRecord] = {}
        self._transfers: dict[tuple[str, str | None, str, str, str, date, str], TransferRecord] = {}
        self._availability: dict[tuple[str, str, date, str], PlayerAvailabilityRecord] = {}

    def register_club(self, record: ClubRegistrationRecord) -> None:
        self._clubs[record.dedup_key()] = record

    def get_club_registration(
        self, team_id: str, competition: str, season: str
    ) -> ClubRegistrationRecord | None:
        return self._clubs.get((team_id, competition, season))

    def list_clubs(
        self,
        *,
        competition: str | None = None,
        season: str | None = None,
        division_status: ClubDivisionStatus | None = None,
    ) -> tuple[ClubRegistrationRecord, ...]:
        items = [
            rec
            for rec in self._clubs.values()
            if (competition is None or rec.competition == competition)
            and (season is None or rec.season == season)
            and (division_status is None or rec.division_status == division_status)
        ]
        items.sort(key=lambda r: (r.competition, r.season, r.team_name))
        return tuple(items)

    def has_club_records_for(self, competition: str, season: str) -> bool:
        return any(
            rec.competition == competition and rec.season == season for rec in self._clubs.values()
        )

    def is_club_eligible(
        self, team_id: str, competition: str, season: str, on_date: date
    ) -> tuple[bool, str | None]:
        rec = self.get_club_registration(team_id, competition, season)
        if rec is None:
            if self.has_club_records_for(competition, season):
                return False, f"Club {team_id!r} is not registered in {competition} {season}."
            return True, None
        if rec.division_status == "relegated":
            return False, f"Club {rec.team_name!r} is relegated from {competition} {season}."
        if not rec.is_active_on(on_date):
            return False, f"Club {rec.team_name!r} registration inactive on {on_date.isoformat()}."
        return True, None

    def register_player(self, record: PlayerRegistrationRecord) -> None:
        self._player_regs[record.dedup_key()] = record

    def get_player_registrations(
        self,
        internal_player_id: str,
        *,
        team_id: str | None = None,
        competition: str | None = None,
        season: str | None = None,
        on_date: date | None = None,
    ) -> tuple[PlayerRegistrationRecord, ...]:
        items = [
            rec
            for rec in self._player_regs.values()
            if rec.internal_player_id == internal_player_id
            and (team_id is None or rec.internal_team_id == team_id)
            and (competition is None or rec.competition == competition)
            and (season is None or rec.season == season)
            and (on_date is None or rec.is_active_on(on_date))
        ]
        items.sort(key=lambda r: (r.season, r.registered_from, r.internal_team_id))
        return tuple(items)

    def has_registrations_for(self, team_id: str, competition: str, season: str) -> bool:
        return any(
            r.internal_team_id == team_id and r.competition == competition and r.season == season
            for r in self._player_regs.values()
        )

    def apply_transfer(
        self,
        transfer: TransferRecord,
        *,
        registry: PlayerIdentityRegistry | None = None,
        to_team_name: str | None = None,
    ) -> None:
        """Apply a transfer or loan idempotently, closing the old window and opening the new one."""
        self._transfers[transfer.dedup_key()] = transfer
        close_date = transfer.effective_date - timedelta(days=1)

        if transfer.from_team_id is not None:
            for key, rec in list(self._player_regs.items()):
                same_stint = (
                    rec.internal_player_id == transfer.internal_player_id
                    and rec.internal_team_id == transfer.from_team_id
                    and rec.competition == transfer.competition
                    and rec.season == transfer.season
                    and (rec.registered_to is None or rec.registered_to >= transfer.effective_date)
                )
                if same_stint:
                    bounded_end = max(rec.registered_from, close_date)
                    self._player_regs[key] = rec.model_copy(update={"registered_to": bounded_end})

        reg_type: RegistrationType = "loan" if transfer.transfer_kind == "loan" else "permanent"
        loan_origin = transfer.from_team_id if reg_type == "loan" else None
        self.register_player(
            PlayerRegistrationRecord(
                internal_player_id=transfer.internal_player_id,
                internal_team_id=transfer.to_team_id,
                competition=transfer.competition,
                season=transfer.season,
                registered_from=transfer.effective_date,
                registered_to=transfer.end_date,
                registration_type=reg_type,
                loan_from_team_id=loan_origin,
                source_provider=transfer.source_provider,
            )
        )
        if registry is not None:
            club_rec = self.get_club_registration(
                transfer.to_team_id, transfer.competition, transfer.season
            )
            resolved_name = to_team_name or (club_rec.team_name if club_rec else transfer.to_team_id)
            registry.record_membership(
                ClubMembershipRecord(
                    internal_player_id=transfer.internal_player_id,
                    internal_team_id=transfer.to_team_id,
                    team_name=resolved_name,
                    competition=transfer.competition,
                    season=transfer.season,
                    valid_from=transfer.effective_date,
                    valid_to=transfer.end_date,
                    membership_type="loan" if reg_type == "loan" else "permanent",
                    source_provider=transfer.source_provider,
                )
            )

    def list_transfers(
        self,
        *,
        internal_player_id: str | None = None,
        season: str | None = None,
    ) -> tuple[TransferRecord, ...]:
        items = [
            rec
            for rec in self._transfers.values()
            if (internal_player_id is None or rec.internal_player_id == internal_player_id)
            and (season is None or rec.season == season)
        ]
        items.sort(key=lambda r: (r.effective_date, r.internal_player_id, r.to_team_id))
        return tuple(items)

    def record_availability(self, record: PlayerAvailabilityRecord) -> None:
        self._availability[record.dedup_key()] = record

    def active_unavailability(
        self, internal_player_id: str, on_date: date
    ) -> tuple[PlayerAvailabilityRecord, ...]:
        items = [
            rec
            for rec in self._availability.values()
            if rec.internal_player_id == internal_player_id and rec.blocks_on(on_date)
        ]
        items.sort(key=lambda r: (r.status, r.unavailable_from, r.reason))
        return tuple(items)

    def player_ineligibility_reasons(
        self,
        internal_player_id: str,
        team_id: str,
        competition: str,
        season: str,
        on_date: date,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        active_regs = self.get_player_registrations(
            internal_player_id,
            team_id=team_id,
            competition=competition,
            season=season,
            on_date=on_date,
        )
        if not active_regs and (
            self.has_registrations_for(team_id, competition, season)
            or self.get_player_registrations(internal_player_id, season=season)
        ):
            reasons.append(
                f"Not registered for {team_id!r} in {competition} {season} on {on_date.isoformat()}."
            )
        for block in self.active_unavailability(internal_player_id, on_date):
            reasons.append(f"{block.status}: {block.reason}")
        return tuple(reasons)

    def list_registered_players(
        self, team_id: str, competition: str, season: str, on_date: date
    ) -> tuple[str, ...]:
        ids = {
            rec.internal_player_id
            for rec in self._player_regs.values()
            if rec.internal_team_id == team_id
            and rec.competition == competition
            and rec.season == season
            and rec.is_active_on(on_date)
        }
        return tuple(sorted(ids))

    def validate_match_selection(
        self,
        team_id: str,
        competition: str,
        season: str,
        on_date: date,
        *,
        starters: Sequence[str],
        substitutes: Sequence[str] = (),
        max_substitutes: int = 7,
    ) -> SquadEligibilityReport:
        errors: list[str] = []
        ineligible: dict[str, tuple[str, ...]] = {}
        club_rec = self.get_club_registration(team_id, competition, season)

        club_ok, club_err = self.is_club_eligible(team_id, competition, season, on_date)
        if not club_ok and club_err is not None:
            errors.append(club_err)

        if len(set(starters)) != len(starters):
            errors.append(f"Team {team_id!r} contains duplicate starter IDs.")
        if len(set(substitutes)) != len(substitutes):
            errors.append(f"Team {team_id!r} contains duplicate substitute IDs.")
        overlap = sorted(set(starters) & set(substitutes))
        if overlap:
            errors.append(f"Team {team_id!r} lists player(s) as both starter and substitute: {overlap}.")
        if len(substitutes) > max_substitutes:
            errors.append(
                f"Team {team_id!r} exceeds substitute limit ({len(substitutes)} > {max_substitutes})."
            )

        eligible_starters: list[str] = []
        for pid in starters:
            reasons = self.player_ineligibility_reasons(pid, team_id, competition, season, on_date)
            if reasons:
                ineligible[pid] = reasons
                errors.append(f"Ineligible starter {pid!r}: {'; '.join(reasons)}")
            else:
                eligible_starters.append(pid)

        eligible_subs: list[str] = []
        for pid in substitutes:
            reasons = self.player_ineligibility_reasons(pid, team_id, competition, season, on_date)
            if reasons:
                ineligible[pid] = reasons
                errors.append(f"Ineligible substitute {pid!r}: {'; '.join(reasons)}")
            else:
                eligible_subs.append(pid)

        return SquadEligibilityReport(
            team_id=team_id,
            competition=competition,
            season=season,
            on_date=on_date,
            division_status=club_rec.division_status if club_rec else None,
            valid=len(errors) == 0,
            eligible_starters=tuple(eligible_starters),
            eligible_substitutes=tuple(eligible_subs),
            ineligible_players=ineligible,
            errors=tuple(errors),
        )

    def to_snapshot(self) -> RegistrationsSnapshot:
        return RegistrationsSnapshot(
            clubs=tuple(sorted(self._clubs.values(), key=lambda r: r.dedup_key())),
            player_registrations=tuple(
                sorted(self._player_regs.values(), key=lambda r: r.dedup_key())
            ),
            transfers=tuple(sorted(self._transfers.values(), key=lambda r: r.dedup_key())),
            availability=tuple(sorted(self._availability.values(), key=lambda r: r.dedup_key())),
        )

    @classmethod
    def from_snapshot(cls, snapshot: RegistrationsSnapshot) -> SquadRegistrationStore:
        store = cls()
        for club in snapshot.clubs:
            store.register_club(club)
        for reg in snapshot.player_registrations:
            store.register_player(reg)
        for tr in snapshot.transfers:
            store._transfers[tr.dedup_key()] = tr
        for av in snapshot.availability:
            store.record_availability(av)
        return store

    def save(self, path: str | Path) -> Path:
        """Persist snapshot atomically via temp file + replace."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_snapshot().model_dump_json(indent=2)
        tmp = target.with_suffix(target.suffix + ".tmp")
        if target.suffix == ".gz":
            with gzip.open(tmp, "wt", encoding="utf-8") as handle:
                handle.write(payload)
        else:
            tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> SquadRegistrationStore:
        source = Path(path)
        if source.suffix == ".gz":
            with gzip.open(source, "rt", encoding="utf-8") as handle:
                raw = handle.read()
        else:
            raw = source.read_text(encoding="utf-8")
        return cls.from_snapshot(RegistrationsSnapshot.model_validate_json(raw))


def save_squad_registrations(store: SquadRegistrationStore, path: str | Path) -> Path:
    return store.save(path)


def load_squad_registrations(path: str | Path) -> SquadRegistrationStore:
    return SquadRegistrationStore.load(path)

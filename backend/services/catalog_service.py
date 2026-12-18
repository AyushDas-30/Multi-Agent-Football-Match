"""Club, competition, season, and player profile catalog service for FastAPI & UI."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from backend.api.schemas.api_models import (
    CompetitionSummary,
    PlayerDetailResponse,
    PlayerSeasonSummary,
    PlayerSummary,
    SeasonSummary,
    TeamSummary,
)
from player_model.profiles.schemas import PlayerProfile, PlayerProfileCohort
from player_model.profiles.storage import load_player_profiles
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from tactics.formations import FORMATION_TEMPLATES, FormationName

_SYNTHETIC_CLUB_SPECS: tuple[tuple[str, str], ...] = (
    ("home", "Baseline Home FC"),
    ("away", "Baseline Away FC"),
)


def _baseline_team_players(team_id: str, team_name: str) -> tuple[PlayerSummary, ...]:
    template = FORMATION_TEMPLATES[FormationName.FOUR_THREE_THREE]
    out: list[PlayerSummary] = []
    for slot in template.slots:
        pid = f"{team_id}_{slot.slot_index:02d}"
        out.append(
            PlayerSummary(
                player_id=pid,
                player_name=f"{team_name.split()[1]} #{slot.slot_index + 1:02d} ({slot.role.value.upper()})",
                team_id=team_id,
                team_name=team_name,
                competition="Baseline Exhibition",
                season="Standard",
                position=slot.role.value.upper(),
                canonical_role=slot.role,
                minutes_played=900.0,
                sample_confidence=1.0,
                is_baseline=True,
            )
        )
    return tuple(out)


def _profile_to_summary(profile: PlayerProfile) -> PlayerSummary:
    return PlayerSummary(
        player_id=profile.player_id,
        player_name=profile.player_name,
        team_id=profile.team_id,
        team_name=profile.team_name,
        competition=profile.competition,
        season=profile.season,
        position=profile.position,
        canonical_role=profile.canonical_role,
        minutes_played=float(profile.minutes_played),
        sample_confidence=float(profile.data_quality.sample_confidence),
        is_baseline=False,
    )


class CatalogService:
    """In-memory query service over disk PlayerProfileCohorts and baseline clubs."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self._cohorts: list[PlayerProfileCohort] = []
        self._profiles_by_id: dict[str, list[PlayerProfile]] = {}
        self._baseline_players: dict[str, PlayerSummary] = {}
        self.reload()

    def reload(self) -> None:
        """Reload all profiles.json.gz cohorts under data/profiles and baseline fallbacks."""
        self._cohorts.clear()
        self._profiles_by_id.clear()
        self._baseline_players.clear()

        for team_id, team_name in _SYNTHETIC_CLUB_SPECS:
            for item in _baseline_team_players(team_id, team_name):
                self._baseline_players[item.player_id] = item

        profiles_root = self.data_dir / "profiles"
        if profiles_root.exists():
            for path in sorted(profiles_root.rglob("profiles.json*")):
                cohort = load_player_profiles(path)
                self._cohorts.append(cohort)
                for prof in cohort.profiles:
                    self._profiles_by_id.setdefault(prof.player_id, []).append(prof)

    def _all_summaries(self) -> list[PlayerSummary]:
        items = [_profile_to_summary(p) for plist in self._profiles_by_id.values() for p in plist]
        items.extend(self._baseline_players.values())
        return items

    def list_competitions(self) -> tuple[CompetitionSummary, ...]:
        grouped: dict[str, dict[str, set[str]]] = {}
        counts: dict[str, int] = {}
        for item in self._all_summaries():
            entry = grouped.setdefault(item.competition, {"seasons": set(), "teams": set()})
            entry["seasons"].add(item.season)
            entry["teams"].add(item.team_id)
            counts[item.competition] = counts.get(item.competition, 0) + 1
        return tuple(
            CompetitionSummary(
                competition=comp,
                seasons=tuple(sorted(info["seasons"])),
                team_count=len(info["teams"]),
                player_count=counts[comp],
            )
            for comp, info in sorted(grouped.items())
        )

    def list_seasons(self, competition: str | None = None) -> tuple[SeasonSummary, ...]:
        grouped: dict[tuple[str, str], set[str]] = {}
        counts: dict[tuple[str, str], int] = {}
        for item in self._all_summaries():
            if competition is not None and item.competition != competition:
                continue
            key = (item.competition, item.season)
            grouped.setdefault(key, set()).add(item.team_id)
            counts[key] = counts.get(key, 0) + 1
        return tuple(
            SeasonSummary(
                competition=comp,
                season=season,
                team_count=len(teams),
                player_count=counts[(comp, season)],
            )
            for (comp, season), teams in sorted(grouped.items())
        )

    def list_teams(
        self, competition: str | None = None, season: str | None = None
    ) -> tuple[TeamSummary, ...]:
        by_key: dict[tuple[str, str, str], TeamSummary] = {}
        counts: dict[tuple[str, str, str], int] = {}
        for item in self._all_summaries():
            if competition is not None and item.competition != competition:
                continue
            if season is not None and item.season != season:
                continue
            key = (item.team_id, item.competition, item.season)
            counts[key] = counts.get(key, 0) + 1
            if key not in by_key:
                by_key[key] = TeamSummary(
                    team_id=item.team_id,
                    team_name=item.team_name,
                    competition=item.competition,
                    season=item.season,
                    player_count=0,
                    source="baseline" if item.is_baseline else "profiles",
                )
        return tuple(
            team.model_copy(update={"player_count": counts[key]})
            for key, team in sorted(by_key.items(), key=lambda kv: (kv[1].source, kv[1].team_name))
        )

    def list_team_players(
        self,
        team_id: str,
        *,
        competition: str | None = None,
        season: str | None = None,
        position: str | None = None,
        search: str | None = None,
    ) -> tuple[PlayerSummary, ...]:
        query = search.strip().lower() if search else None
        pos_filter = position.strip().upper() if position and position.strip().upper() != "ALL" else None
        matches: list[PlayerSummary] = []
        for item in self._all_summaries():
            if item.team_id != team_id:
                continue
            if competition is not None and item.competition != competition:
                continue
            if season is not None and item.season != season:
                continue
            if pos_filter is not None and not _matches_position_filter(item.canonical_role, pos_filter):
                continue
            if query is not None and query not in item.player_name.lower() and query not in item.player_id.lower():
                continue
            matches.append(item)
        return tuple(
            sorted(matches, key=lambda p: (-p.minutes_played, p.player_name, p.player_id))
        )

    def get_player_summary(
        self, player_id: str, team_id: str | None = None
    ) -> PlayerSummary | None:
        prof = self.get_profile(player_id, team_id=team_id)
        if prof is not None:
            return _profile_to_summary(prof)
        return self._baseline_players.get(player_id)

    def get_profile(
        self, player_id: str, team_id: str | None = None
    ) -> PlayerProfile | None:
        candidates = self._profiles_by_id.get(player_id, ())
        for prof in candidates:
            if team_id is None or prof.team_id == team_id:
                return prof
        return None

    def get_player_detail(self, player_id: str) -> PlayerDetailResponse | None:
        prof = self.get_profile(player_id)
        if prof is not None:
            return PlayerDetailResponse(
                summary=_profile_to_summary(prof),
                technical=dict(prof.technical),
                physical=dict(prof.physical),
                tactical=dict(prof.tactical),
                behaviour=dict(prof.behaviour),
                attributes=dict(prof.attributes),
                missing_fields=prof.data_quality.missing_fields,
                proxy_fields=prof.data_quality.proxy_fields,
                data_provenance=prof.source_references,
            )
        base = self._baseline_players.get(player_id)
        if base is None:
            return None
        return PlayerDetailResponse(
            summary=base,
            attributes={"pace": 0.5, "stamina": 0.75, "passing": 0.5, "shooting": 0.5, "defending": 0.5},
        )

    def get_player_seasons(self, player_id: str) -> tuple[PlayerSeasonSummary, ...]:
        profs = self._profiles_by_id.get(player_id, ())
        if profs:
            return tuple(
                PlayerSeasonSummary(
                    player_id=p.player_id,
                    team_id=p.team_id,
                    team_name=p.team_name,
                    competition=p.competition,
                    season=p.season,
                    position=p.position,
                    canonical_role=p.canonical_role,
                    minutes_played=float(p.minutes_played),
                    sample_confidence=float(p.data_quality.sample_confidence),
                    raw_statistics=p.raw_statistics,
                )
                for p in profs
            )
        base = self._baseline_players.get(player_id)
        if base is None:
            return ()
        return (
            PlayerSeasonSummary(
                player_id=base.player_id,
                team_id=base.team_id,
                team_name=base.team_name,
                competition=base.competition,
                season=base.season,
                position=base.position,
                canonical_role=base.canonical_role,
                minutes_played=base.minutes_played,
                sample_confidence=base.sample_confidence,
            ),
        )

    def resolve_team_name(
        self, team_id: str, competition: str | None = None, season: str | None = None
    ) -> str:
        for t in self.list_teams(competition=competition, season=season):
            if t.team_id == team_id:
                return t.team_name
        return team_id

    def profiles_for_ids(self, player_ids: Iterable[str], team_id: str | None = None) -> dict[str, PlayerProfile]:
        result: dict[str, PlayerProfile] = {}
        for pid in player_ids:
            prof = self.get_profile(pid, team_id=team_id)
            if prof is not None:
                result[pid] = prof
        return result


def _matches_position_filter(role: PlayerRole, pos_filter: str) -> bool:
    if pos_filter == "GK":
        return role == PlayerRole.GK
    if pos_filter == "DEF":
        return role in {PlayerRole.CB, PlayerRole.LB, PlayerRole.RB, PlayerRole.LWB, PlayerRole.RWB}
    if pos_filter == "MID":
        return role in {PlayerRole.CDM, PlayerRole.CM, PlayerRole.CAM, PlayerRole.LM, PlayerRole.RM}
    if pos_filter == "FWD":
        return role in {PlayerRole.LW, PlayerRole.RW, PlayerRole.ST, PlayerRole.CF}
    return role.value.upper() == pos_filter

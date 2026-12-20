"""Season-aware club, competition, and player catalog service for FastAPI & UI (Step 27)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
import threading
import unicodedata

from backend.api.schemas.api_models import (
    ClubMembershipSummary,
    CompetitionSummary,
    GlobalPlayerSearchItem,
    GlobalPlayerSearchResponse,
    PlayerDetailResponse,
    PlayerSeasonSummary,
    PlayerSummary,
    ProviderMappingSummary,
    SeasonSummary,
    SquadEligibilityResponse,
    TeamSummary,
)
from player_model.ingestion.registrations import (
    SquadRegistrationStore,
    load_squad_registrations,
)
from player_model.ingestion.registry import (
    ClubMembershipRecord,
    PlayerIdentityRegistry,
    ProviderIdMapping,
    load_identity_registry,
)
from player_model.profiles.evidence import build_profile_with_evidence
from player_model.profiles.schemas import PlayerProfile, PlayerProfileCohort
from player_model.profiles.storage import load_player_profiles
from simulation.player_state import PlayerRole
from tactics.formations import FORMATION_TEMPLATES, FormationName

_SYNTHETIC_CLUB_SPECS: tuple[tuple[str, str], ...] = (
    ("home", "Baseline Home FC"),
    ("away", "Baseline Away FC"),
)
_PROFILE_KEY = tuple[str, str, str, str]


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


def _mapping_to_summary(mapping: ProviderIdMapping) -> ProviderMappingSummary:
    return ProviderMappingSummary(
        provider=mapping.provider,
        external_id=mapping.external_id,
        internal_id=mapping.internal_id,
        season=mapping.season,
    )


def _membership_to_summary(record: ClubMembershipRecord) -> ClubMembershipSummary:
    return ClubMembershipSummary(
        internal_team_id=record.internal_team_id,
        team_name=record.team_name,
        competition=record.competition,
        season=record.season,
        valid_from=record.valid_from.isoformat() if record.valid_from else None,
        valid_to=record.valid_to.isoformat() if record.valid_to else None,
        membership_type=record.membership_type,
        source_provider=record.source_provider,
    )


def _coerce_date(value: date | str | None) -> date | None:
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(value.strip())


def _fold_text(text: str) -> str:
    """Case- and accent-insensitive normalization for partial player search (Step 31)."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.casefold().strip()


def _load_optional_registry(profiles_root: Path) -> PlayerIdentityRegistry:
    for candidate in ("identity_registry.json.gz", "identity_registry.json"):
        path = profiles_root / candidate
        if path.is_file():
            return load_identity_registry(path)
    return PlayerIdentityRegistry()


def _load_optional_registrations(profiles_root: Path) -> SquadRegistrationStore:
    for candidate in ("squad_registrations.json.gz", "squad_registrations.json"):
        path = profiles_root / candidate
        if path.is_file():
            return load_squad_registrations(path)
    return SquadRegistrationStore()


class CatalogService:
    """Thread-safe indexed query service over disk cohorts, registry, and baseline clubs."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self._lock = threading.RLock()
        self._registry = PlayerIdentityRegistry()
        self._registrations = SquadRegistrationStore()
        self._cohorts: list[PlayerProfileCohort] = []
        self._profiles_by_exact: dict[_PROFILE_KEY, PlayerProfile] = {}
        self._profiles_by_internal_id: dict[str, list[PlayerProfile]] = {}
        self._profiles_by_raw_id: dict[str, list[PlayerProfile]] = {}
        self._summaries_by_team: dict[str, list[PlayerSummary]] = {}
        self._all_summaries_cache: tuple[PlayerSummary, ...] = ()
        self._baseline_players: dict[str, PlayerSummary] = {}
        self._detail_cache: dict[tuple[str, str | None, str | None, str | None, str | None], PlayerDetailResponse] = {}
        self._detail_fetch_count: int = 0
        self._extra_identities: dict[tuple[str, str, str, str], GlobalPlayerSearchItem] = {}
        self.reload()

    @property
    def detail_fetch_count(self) -> int:
        with self._lock:
            return self._detail_fetch_count

    @property
    def registry(self) -> PlayerIdentityRegistry:
        with self._lock:
            return self._registry

    @property
    def registrations(self) -> SquadRegistrationStore:
        with self._lock:
            return self._registrations

    def reload(self) -> None:
        """Atomically rebuild indices from disk cohorts, optional registry, and baselines."""
        profiles_root = self.data_dir / "profiles"
        registry = _load_optional_registry(profiles_root) if profiles_root.exists() else PlayerIdentityRegistry()
        registrations = (
            _load_optional_registrations(profiles_root)
            if profiles_root.exists()
            else SquadRegistrationStore()
        )
        cohorts: list[PlayerProfileCohort] = []
        by_exact: dict[_PROFILE_KEY, PlayerProfile] = {}
        by_internal: dict[str, list[PlayerProfile]] = {}
        by_raw: dict[str, list[PlayerProfile]] = {}
        by_team: dict[str, list[PlayerSummary]] = {}
        baselines: dict[str, PlayerSummary] = {}
        all_items: list[PlayerSummary] = []

        for team_id, team_name in _SYNTHETIC_CLUB_SPECS:
            for item in _baseline_team_players(team_id, team_name):
                baselines[item.player_id] = item
                by_team.setdefault(item.team_id, []).append(item)
                all_items.append(item)

        if profiles_root.exists():
            for path in sorted(profiles_root.rglob("profiles.json*")):
                if path.name not in {"profiles.json", "profiles.json.gz"}:
                    continue
                cohort = load_player_profiles(path)
                cohorts.append(cohort)
                for prof in cohort.profiles:
                    self._index_profile(
                        prof, registry, by_exact, by_internal, by_raw, by_team, all_items
                    )

        for plist in by_internal.values():
            plist.sort(key=lambda p: (p.season, p.competition, p.team_id))
        for plist in by_raw.values():
            plist.sort(key=lambda p: (p.season, p.competition, p.team_id))

        with self._lock:
            self._registry = registry
            self._registrations = registrations
            self._cohorts = cohorts
            self._profiles_by_exact = by_exact
            self._profiles_by_internal_id = by_internal
            self._profiles_by_raw_id = by_raw
            self._summaries_by_team = by_team
            self._all_summaries_cache = tuple(all_items)
            self._baseline_players = baselines
            self._detail_cache.clear()

    def _index_profile(
        self,
        prof: PlayerProfile,
        registry: PlayerIdentityRegistry,
        by_exact: dict[_PROFILE_KEY, PlayerProfile],
        by_internal: dict[str, list[PlayerProfile]],
        by_raw: dict[str, list[PlayerProfile]],
        by_team: dict[str, list[PlayerSummary]],
        all_items: list[PlayerSummary],
    ) -> None:
        provider = prof.source_references.provider
        mapped_pid = registry.resolve_by_any_id(prof.player_id, provider=provider, entity_type="player")
        internal_pid = registry.register_mapping(
            provider,
            prof.player_id,
            internal_id=mapped_pid or prof.player_id,
            entity_type="player",
            season=prof.season,
        )
        mapped_tid = registry.resolve_by_any_id(prof.team_id, provider=provider, entity_type="club")
        internal_tid = registry.register_mapping(
            provider,
            prof.team_id,
            internal_id=mapped_tid or prof.team_id,
            entity_type="club",
            season=prof.season,
        )
        if not registry.get_memberships(
            internal_pid,
            season=prof.season,
            competition=prof.competition,
            team_id=internal_tid,
        ):
            registry.record_membership(
                ClubMembershipRecord(
                    internal_player_id=internal_pid,
                    internal_team_id=internal_tid,
                    team_name=prof.team_name,
                    competition=prof.competition,
                    season=prof.season,
                    source_provider=provider,
                )
            )
        exact_key = (internal_pid, prof.team_id, prof.competition, prof.season)
        by_exact[exact_key] = prof
        by_exact[(internal_pid, internal_tid, prof.competition, prof.season)] = prof
        by_internal.setdefault(internal_pid, []).append(prof)
        if prof.player_id != internal_pid:
            by_raw.setdefault(prof.player_id, []).append(prof)
        summary = _profile_to_summary(prof)
        by_team.setdefault(prof.team_id, []).append(summary)
        if internal_tid != prof.team_id:
            by_team.setdefault(internal_tid, []).append(summary)
        all_items.append(summary)

    def resolve_player_id(self, player_id: str, *, provider: str | None = None) -> str:
        """Resolve an internal player ID from an internal ID or mapped provider external ID."""
        with self._lock:
            resolved = self._registry.resolve_by_any_id(
                player_id, provider=provider, entity_type="player"
            )
            return resolved if resolved is not None else player_id

    def list_competitions(self) -> tuple[CompetitionSummary, ...]:
        with self._lock:
            summaries = self._all_summaries_cache
        grouped: dict[str, dict[str, set[str]]] = {}
        counts: dict[str, int] = {}
        for item in summaries:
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
        with self._lock:
            summaries = self._all_summaries_cache
        grouped: dict[tuple[str, str], set[str]] = {}
        counts: dict[tuple[str, str], int] = {}
        for item in summaries:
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
        with self._lock:
            summaries = self._all_summaries_cache
        by_key: dict[tuple[str, str, str], TeamSummary] = {}
        counts: dict[tuple[str, str, str], int] = {}
        for item in summaries:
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
        with self._lock:
            team_items = tuple(self._summaries_by_team.get(team_id, ()))
        matches = [
            item
            for item in team_items
            if (competition is None or item.competition == competition)
            and (season is None or item.season == season)
            and (pos_filter is None or _matches_position_filter(item.canonical_role, pos_filter))
            and (
                query is None
                or query in item.player_name.lower()
                or query in item.player_id.lower()
            )
        ]
        return tuple(
            sorted(matches, key=lambda p: (-p.minutes_played, p.player_name, p.player_id))
        )

    def _lookup_candidates(
        self, player_id: str, provider: str | None
    ) -> tuple[str, list[PlayerProfile]]:
        resolved_id = self._registry.resolve_by_any_id(
            player_id, provider=provider, entity_type="player"
        )
        internal_id = resolved_id if resolved_id is not None else player_id
        candidates = self._profiles_by_internal_id.get(internal_id)
        if candidates:
            return internal_id, candidates
        return internal_id, self._profiles_by_raw_id.get(player_id, [])

    def get_profile(
        self,
        player_id: str,
        team_id: str | None = None,
        *,
        competition: str | None = None,
        season: str | None = None,
        provider: str | None = None,
        on_date: date | str | None = None,
    ) -> PlayerProfile | None:
        """Resolve a player profile by ID/alias, club, competition, season, or active date."""
        parsed_date = _coerce_date(on_date)
        with self._lock:
            internal_id, candidates = self._lookup_candidates(player_id, provider)
            if not candidates:
                return None

            target_team = team_id
            target_comp = competition
            target_season = season
            if parsed_date is not None and target_team is None:
                active = self._registry.active_club_on(
                    internal_id, parsed_date, competition=target_comp
                )
                if active is not None:
                    target_team = active.internal_team_id
                    target_comp = target_comp or active.competition
                    target_season = target_season or active.season

            if target_team and target_comp and target_season:
                exact = self._profiles_by_exact.get(
                    (internal_id, target_team, target_comp, target_season)
                )
                if exact is not None:
                    return exact

            team_aliases = {target_team} if target_team else set()
            if target_team:
                resolved_team = self._registry.resolve_by_any_id(
                    target_team, provider=provider, entity_type="club"
                )
                if resolved_team:
                    team_aliases.add(resolved_team)

            filtered = [
                prof
                for prof in candidates
                if (
                    not team_aliases
                    or prof.team_id in team_aliases
                    or self._registry.resolve_by_any_id(
                        prof.team_id, provider=prof.source_references.provider, entity_type="club"
                    )
                    in team_aliases
                )
                and (target_comp is None or prof.competition == target_comp)
                and (target_season is None or prof.season == target_season)
            ]
            if not filtered:
                return None
            return filtered[-1]

    def get_player_summary(
        self,
        player_id: str,
        team_id: str | None = None,
        *,
        competition: str | None = None,
        season: str | None = None,
        provider: str | None = None,
        on_date: date | str | None = None,
    ) -> PlayerSummary | None:
        prof = self.get_profile(
            player_id,
            team_id=team_id,
            competition=competition,
            season=season,
            provider=provider,
            on_date=on_date,
        )
        if prof is not None:
            return _profile_to_summary(prof)
        with self._lock:
            return self._baseline_players.get(player_id)

    def search_players(
        self,
        query: str = "",
        *,
        position: str | None = None,
        limit: int = 50,
        include_baseline: bool = True,
        offline: bool = False,
        provider_search: Callable[[str], Iterable[GlobalPlayerSearchItem]] | None = None,
    ) -> GlobalPlayerSearchResponse:
        """Search all available players globally with partial & accent-insensitive matching."""
        folded_q = _fold_text(query)
        pos_filter = position.strip().upper() if position and position.strip().upper() != "ALL" else None
        sources: list[str] = ["local_cache"]

        if not offline and provider_search is not None and folded_q:
            sources.append("provider_search")
            remote_hits = list(provider_search(query))
            with self._lock:
                for hit in remote_hits:
                    key = (hit.internal_player_id, hit.team_id, hit.competition, hit.season)
                    self._extra_identities[key] = hit
                    self._registry.register_mapping(
                        hit.source_provider,
                        hit.player_id,
                        internal_id=hit.internal_player_id,
                        entity_type="player",
                        season=hit.season,
                    )

        with self._lock:
            summaries = self._all_summaries_cache
            extra_items = tuple(self._extra_identities.values())
            cached_ids = {k[0] for k in self._detail_cache}
            hits: list[GlobalPlayerSearchItem] = []
            seen_keys: set[tuple[str, str, str, str]] = set()
            for item in summaries:
                if not include_baseline and item.is_baseline:
                    continue
                if pos_filter is not None and not _matches_position_filter(item.canonical_role, pos_filter):
                    continue
                haystack = _fold_text(f"{item.player_name} {item.player_id} {item.team_name} {item.competition} {item.season}")
                if folded_q and folded_q not in haystack:
                    continue
                internal_id = (
                    self._registry.resolve_by_any_id(item.player_id, entity_type="player")
                    or item.player_id
                )
                prof = self._profiles_by_exact.get((internal_id, item.team_id, item.competition, item.season))
                provider = prof.source_references.provider if prof is not None else "baseline"
                is_est = bool(prof.is_estimated_profile) if prof is not None else False
                dedup = (internal_id, item.team_id, item.competition, item.season)
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                hits.append(
                    GlobalPlayerSearchItem(
                        player_id=item.player_id,
                        internal_player_id=internal_id,
                        player_name=item.player_name,
                        team_id=item.team_id,
                        team_name=item.team_name,
                        competition=item.competition,
                        season=item.season,
                        position=item.position,
                        canonical_role=item.canonical_role,
                        minutes_played=item.minutes_played,
                        sample_confidence=item.sample_confidence,
                        is_baseline=item.is_baseline,
                        profile_loaded=internal_id in cached_ids,
                        is_estimated_profile=is_est,
                        source_provider=provider,
                    )
                )
            for extra in extra_items:
                dedup = (extra.internal_player_id, extra.team_id, extra.competition, extra.season)
                if dedup in seen_keys:
                    continue
                if pos_filter is not None and not _matches_position_filter(extra.canonical_role, pos_filter):
                    continue
                haystack = _fold_text(
                    f"{extra.player_name} {extra.player_id} {extra.team_name} {extra.competition} {extra.season}"
                )
                if folded_q and folded_q not in haystack:
                    continue
                seen_keys.add(dedup)
                hits.append(
                    extra.model_copy(
                        update={"profile_loaded": extra.internal_player_id in cached_ids}
                    )
                )

        hits.sort(
            key=lambda h: (
                h.is_baseline,
                0 if (folded_q and _fold_text(h.player_name).startswith(folded_q)) else 1,
                -h.minutes_played,
                h.player_name,
                h.team_name,
                h.season,
                h.player_id,
            )
        )
        limited = offline or provider_search is None
        note = (
            "Offline mode: showing cached local identities only; coverage is limited."
            if offline
            else (
                "Local catalog search only; no live provider configured."
                if provider_search is None
                else None
            )
        )
        return GlobalPlayerSearchResponse(
            query=query,
            results=tuple(hits[: max(1, limit)]),
            total_matches=len(hits),
            offline_mode=offline,
            limited_coverage=limited,
            coverage_note=note,
            sources_checked=tuple(sources),
        )

    def load_player_profile_on_demand(
        self,
        player_id: str,
        *,
        team_id: str | None = None,
        competition: str | None = None,
        season: str | None = None,
        provider: str | None = None,
        on_date: date | str | None = None,
        profile_fetcher: Callable[[str], PlayerProfile | None] | None = None,
        offline: bool = False,
    ) -> PlayerDetailResponse | None:
        """Return cached detail on repeat selections; fetch only when missing and online (Step 32)."""
        resolved_id = self.resolve_player_id(player_id, provider=provider)
        cache_key = (resolved_id, team_id, competition, season, str(on_date) if on_date else None)
        with self._lock:
            cached = self._detail_cache.get(cache_key)
            if cached is not None:
                return cached.model_copy(
                    update={"from_cache": True, "offline_limited_coverage": offline}
                )

        detail = self.get_player_detail(
            player_id,
            team_id=team_id,
            competition=competition,
            season=season,
            provider=provider,
            on_date=on_date,
        )
        if detail is None and not offline and profile_fetcher is not None:
            fetched = profile_fetcher(player_id)
            if fetched is not None:
                with self._lock:
                    updated_all = list(self._all_summaries_cache)
                    self._index_profile(
                        fetched,
                        self._registry,
                        self._profiles_by_exact,
                        self._profiles_by_internal_id,
                        self._profiles_by_raw_id,
                        self._summaries_by_team,
                        updated_all,
                    )
                    self._all_summaries_cache = tuple(updated_all)
                    self._profiles_by_internal_id[
                        self.resolve_player_id(fetched.player_id, provider=fetched.source_references.provider)
                    ].sort(key=lambda p: (p.season, p.competition, p.team_id))
                detail = self.get_player_detail(
                    fetched.player_id,
                    team_id=fetched.team_id,
                    competition=fetched.competition,
                    season=fetched.season,
                    provider=fetched.source_references.provider,
                )

        if detail is None:
            return None

        unavailable = tuple(sorted(set(detail.missing_fields) | set(detail.proxy_fields)))
        enriched = detail.model_copy(
            update={
                "from_cache": False,
                "unavailable_fields": unavailable,
                "offline_limited_coverage": offline,
            }
        )
        with self._lock:
            self._detail_fetch_count += 1
            self._detail_cache[cache_key] = enriched
        return enriched

    def get_player_detail(
        self,
        player_id: str,
        *,
        team_id: str | None = None,
        competition: str | None = None,
        season: str | None = None,
        provider: str | None = None,
        on_date: date | str | None = None,
    ) -> PlayerDetailResponse | None:
        prof = self.get_profile(
            player_id,
            team_id=team_id,
            competition=competition,
            season=season,
            provider=provider,
            on_date=on_date,
        )
        if prof is not None:
            internal_id = self.resolve_player_id(prof.player_id, provider=prof.source_references.provider)
            with self._lock:
                mappings = tuple(
                    _mapping_to_summary(m)
                    for m in self._registry.get_provider_mappings(internal_id, entity_type="player")
                )
                memberships = tuple(
                    _membership_to_summary(m)
                    for m in self._registry.get_memberships(internal_id)
                )
            enriched = prof if prof.rating_evidence else build_profile_with_evidence(prof)
            return PlayerDetailResponse(
                summary=_profile_to_summary(enriched),
                internal_player_id=internal_id,
                technical=dict(enriched.technical),
                physical=dict(enriched.physical),
                tactical=dict(enriched.tactical),
                behaviour=dict(enriched.behaviour),
                defensive=dict(enriched.defensive),
                mental=dict(enriched.mental),
                goalkeeping=dict(enriched.goalkeeping),
                attributes=dict(enriched.attributes),
                rating_evidence=dict(enriched.rating_evidence),
                is_estimated_profile=enriched.is_estimated_profile,
                missing_fields=enriched.data_quality.missing_fields,
                proxy_fields=enriched.data_quality.proxy_fields,
                provider_mappings=mappings,
                memberships=memberships,
                data_provenance=enriched.source_references,
            )
        with self._lock:
            base = self._baseline_players.get(player_id)
        if base is None:
            return None
        return PlayerDetailResponse(
            summary=base,
            internal_player_id=base.player_id,
            attributes={"pace": 0.5, "stamina": 0.75, "passing": 0.5, "shooting": 0.5, "defending": 0.5},
        )

    def get_player_seasons(
        self,
        player_id: str,
        *,
        provider: str | None = None,
        competition: str | None = None,
        season: str | None = None,
    ) -> tuple[PlayerSeasonSummary, ...]:
        with self._lock:
            _, candidates = self._lookup_candidates(player_id, provider)
            filtered = [
                p
                for p in candidates
                if (competition is None or p.competition == competition)
                and (season is None or p.season == season)
            ]
            if filtered:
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
                    for p in filtered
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

    def get_squad_eligibility(
        self,
        team_id: str,
        *,
        competition: str,
        season: str,
        on_date: date | str,
    ) -> SquadEligibilityResponse:
        """Return registered, eligible, and unavailable players for a club on a match date."""
        match_day = _coerce_date(on_date)
        assert match_day is not None
        roster = self.list_team_players(team_id, competition=competition, season=season)
        with self._lock:
            internal_team = self._registry.resolve_by_any_id(team_id, entity_type="club") or team_id
            candidates = {
                self._registry.resolve_by_any_id(p.player_id, entity_type="player") or p.player_id
                for p in roster
            }
            candidates.update(
                self._registrations.list_registered_players(
                    internal_team, competition, season, match_day
                )
            )
            club_rec = self._registrations.get_club_registration(internal_team, competition, season)
            club_ok, club_err = self._registrations.is_club_eligible(
                internal_team, competition, season, match_day
            )
            eligible: list[str] = []
            ineligible: dict[str, tuple[str, ...]] = {}
            for pid in sorted(candidates):
                reasons = self._registrations.player_ineligibility_reasons(
                    pid, internal_team, competition, season, match_day
                )
                if reasons:
                    ineligible[pid] = reasons
                else:
                    eligible.append(pid)
        errors = (club_err,) if not club_ok and club_err is not None else ()
        return SquadEligibilityResponse(
            team_id=team_id,
            competition=competition,
            season=season,
            on_date=match_day.isoformat(),
            division_status=club_rec.division_status if club_rec else None,
            valid=club_ok,
            eligible_player_ids=tuple(eligible),
            ineligible_players=ineligible,
            errors=errors,
        )

    def list_sync_statuses(self):
        """Return persisted snapshot sync statuses including last successful sync timestamps."""
        from player_model.ingestion.sync import DataSnapshotSyncManager

        return DataSnapshotSyncManager(self.data_dir).list_sync_statuses()

    def get_sync_status(self, source_key: str):
        """Return persisted sync status for one data source key, or None if missing."""
        from player_model.ingestion.sync import DataSnapshotSyncManager

        return DataSnapshotSyncManager(self.data_dir).get_sync_status(source_key)

    def profiles_for_ids(
        self,
        player_ids: Iterable[str],
        team_id: str | None = None,
        *,
        competition: str | None = None,
        season: str | None = None,
        on_date: date | str | None = None,
    ) -> dict[str, PlayerProfile]:
        result: dict[str, PlayerProfile] = {}
        for pid in player_ids:
            prof = self.get_profile(
                pid,
                team_id=team_id,
                competition=competition,
                season=season,
                on_date=on_date,
            )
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

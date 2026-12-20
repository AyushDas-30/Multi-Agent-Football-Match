"""Optional Python library adapters, event feature derivation, and coverage matrix (Step 52)."""

from __future__ import annotations

from collections import defaultdict
import importlib
import importlib.metadata
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from player_model.ingestion.schemas import IngestedDatasetBundle, IngestedEventRecord
from player_model.profiles.schemas import PlayerProfile

SUPPORTED_LIBRARIES: tuple[str, ...] = (
    "soccerdata",
    "statsbombpy",
    "socceraction",
    "kloppy",
    "databallpy",
)


class OptionalLibraryUnavailableError(RuntimeError):
    """Raised when an optional football-data library is not installed in the environment."""


class LibraryStatus(BaseModel):
    """Honest runtime availability report for an optional Python data library."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    package: str = Field(min_length=1)
    installed: bool
    version: str | None = None
    role: str = Field(min_length=1)


class FeatureCoverageEntry(BaseModel):
    """One row of the Step 52.2 player statistic and feature coverage matrix."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    area: str = Field(min_length=1)
    feature: str = Field(min_length=1)
    source: str = Field(min_length=1)
    formula_or_field: str = Field(min_length=1)
    units: str = Field(min_length=1)
    denominator: str = Field(min_length=1)
    measurement_kind: str = Field(min_length=1)  # direct | derived_event | game_rating | unavailable
    season_availability: str = Field(min_length=1)


class DerivedEventFeatures(BaseModel):
    """Event-derived per-player features preserving missing measurements as None."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    minutes_played: float = Field(ge=0.0)
    passes_total: int = Field(ge=0)
    passes_completed: int = Field(ge=0)
    forward_passes: int = Field(ge=0)
    lateral_passes: int = Field(ge=0)
    backward_passes: int = Field(ge=0)
    short_passes: int = Field(ge=0)
    long_passes: int = Field(ge=0)
    under_pressure_passes: int = Field(ge=0)
    under_pressure_pass_completion: float | None = None
    progressive_passes: int = Field(ge=0)
    final_third_passes: int = Field(ge=0)
    box_entries_pass: int = Field(ge=0)
    carries: int = Field(ge=0)
    progressive_carry_distance_m: float = Field(ge=0.0)
    take_ons: int = Field(ge=0)
    shots: int = Field(ge=0)
    xg_total: float | None = None
    xg_per_shot: float | None = None
    passes_per_90: float | None = None
    carries_per_90: float | None = None
    take_ons_per_90: float | None = None
    shots_per_90: float | None = None
    post_shot_xg: float | None = None
    sprint_speed_mps: float | None = None


class BundleCoverageReport(BaseModel):
    """Observed non-null feature coverage summary for one ingested dataset bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    competition: str
    season: str
    player_count: int = Field(ge=0)
    match_count: int = Field(ge=0)
    event_count: int = Field(ge=0)
    field_coverage_pct: dict[str, float]
    unavailable_metrics: tuple[str, ...]
    installed_libraries: tuple[LibraryStatus, ...]


_LIBRARY_ROLES: dict[str, str] = {
    "soccerdata": "Current/historical aggregates (Understat, FBref, WhoScored, SoFIFA)",
    "statsbombpy": "StatsBomb Open Data event and lineup loader",
    "socceraction": "SPADL standardization, xT, VAEP, and Atomic-VAEP",
    "kloppy": "Tracking data loader (Metrica, SkillCorner, Sportec)",
    "databallpy": "Combined event and tracking data loader",
}

DEFAULT_FEATURE_COVERAGE_MATRIX: tuple[FeatureCoverageEntry, ...] = (
    FeatureCoverageEntry(
        area="Passing",
        feature="forward_lateral_backward_splits",
        source="StatsBomb Open Data / WhoScored events",
        formula_or_field="dx = end_x_m - start_x_m; forward dx>2m, backward dx<-2m, else lateral",
        units="count / pct",
        denominator="minutes_played / 90 or passes_attempted",
        measurement_kind="derived_event",
        season_availability="historical_events",
    ),
    FeatureCoverageEntry(
        area="Passing",
        feature="short_long_and_under_pressure_completion",
        source="StatsBomb Open Data events",
        formula_or_field="length < 15m short, >= 30m long; under_pressure flag",
        units="pct",
        denominator="passes_attempted in bucket",
        measurement_kind="derived_event",
        season_availability="historical_events",
    ),
    FeatureCoverageEntry(
        area="Passing",
        feature="progressive_final_third_box_entries",
        source="StatsBomb Open Data events",
        formula_or_field="dx>=10m (or x>=70m entry / x>=88.5m & 13.84<=y<=54.16 box)",
        units="count",
        denominator="minutes_played / 90",
        measurement_kind="derived_event",
        season_availability="historical_events",
    ),
    FeatureCoverageEntry(
        area="Dribbling and carrying",
        feature="carries_and_progressive_carry_distance",
        source="StatsBomb Open Data events",
        formula_or_field="event_type=='Carry', sum(max(0, end_x_m - start_x_m))",
        units="count / metres",
        denominator="minutes_played / 90",
        measurement_kind="derived_event",
        season_availability="historical_events",
    ),
    FeatureCoverageEntry(
        area="Dribbling and carrying",
        feature="take_ons_attempted",
        source="StatsBomb Open Data events",
        formula_or_field="event_type=='Dribble' (separate from Carry)",
        units="count",
        denominator="minutes_played / 90",
        measurement_kind="derived_event",
        season_availability="historical_events",
    ),
    FeatureCoverageEntry(
        area="Shooting and finishing",
        feature="shots_xg_per_shot",
        source="StatsBomb Open Data / Understat",
        formula_or_field="sum(xg) / shots; preserved as None if xg missing",
        units="xG",
        denominator="shots",
        measurement_kind="direct",
        season_availability="current_or_historical",
    ),
    FeatureCoverageEntry(
        area="Defending",
        feature="tackles_interceptions_pressures_duels",
        source="StatsBomb Open Data / WhoScored events",
        formula_or_field="event counts per 90 (valid minutes > 0 only)",
        units="count / 90",
        denominator="minutes_played / 90",
        measurement_kind="direct",
        season_availability="historical_events",
    ),
    FeatureCoverageEntry(
        area="Goalkeeping",
        feature="post_shot_xg_saved_above_expected",
        source="Tracking / PSxG source (not in basic StatsBomb Open Data)",
        formula_or_field="PSxG - goals_conceded",
        units="goals",
        denominator="shots_on_target_faced",
        measurement_kind="unavailable",
        season_availability="requires_psxg_source",
    ),
    FeatureCoverageEntry(
        area="Movement and off-ball play",
        feature="continuous_sprint_speed_and_line_height",
        source="kloppy / DataBallPy tracking samples",
        formula_or_field="frame-to-frame speed percentiles",
        units="m/s",
        denominator="tracking_frames",
        measurement_kind="unavailable",
        season_availability="requires_tracking_data",
    ),
    FeatureCoverageEntry(
        area="Movement and off-ball play",
        feature="sofifa_pace_stamina_estimate",
        source="soccerdata (SoFIFA optional)",
        formula_or_field="EA game rating (explicitly marked estimate, not ground truth)",
        units="0-99 rating",
        denominator="player",
        measurement_kind="game_rating",
        season_availability="optional_external",
    ),
)


def probe_installed_libraries() -> tuple[LibraryStatus, ...]:
    """Report which optional football-data libraries are installed in this Python env."""
    statuses: list[LibraryStatus] = []
    for pkg in SUPPORTED_LIBRARIES:
        try:
            ver = importlib.metadata.version(pkg)
            statuses.append(
                LibraryStatus(
                    package=pkg,
                    installed=True,
                    version=ver,
                    role=_LIBRARY_ROLES[pkg],
                )
            )
        except importlib.metadata.PackageNotFoundError:
            statuses.append(
                LibraryStatus(
                    package=pkg,
                    installed=False,
                    version=None,
                    role=_LIBRARY_ROLES[pkg],
                )
            )
    return tuple(statuses)


def _require_optional_library(package: str) -> Any:
    try:
        return importlib.import_module(package)
    except ImportError as exc:
        raise OptionalLibraryUnavailableError(
            f"Optional library {package!r} is not installed. "
            f"Install it explicitly (e.g. `pip install {package}`) or continue using local StatsBomb Open Data."
        ) from exc


def load_soccerdata_reader(source_name: str, **kwargs: Any) -> Any:
    """Instantiate a `soccerdata` reader lazily when installed."""
    sd = _require_optional_library("soccerdata")
    reader_cls = getattr(sd, source_name, None)
    if reader_cls is None:
        raise ValueError(f"Unknown soccerdata reader {source_name!r}.")
    return reader_cls(**kwargs)


def load_statsbombpy_matches(competition_id: int, season_id: int) -> Any:
    """Load StatsBomb Open Data matches via `statsbombpy` when installed."""
    sb_mod = _require_optional_library("statsbombpy")
    return sb_mod.sb.matches(competition_id=competition_id, season_id=season_id)


def load_kloppy_dataset(loader_name: str, **kwargs: Any) -> Any:
    """Load tracking data via `kloppy` when installed."""
    kloppy = _require_optional_library("kloppy")
    loader = getattr(kloppy, loader_name, None)
    if loader is None:
        raise ValueError(f"Unknown kloppy loader {loader_name!r}.")
    return loader(**kwargs)


def _is_pass_completed(evt: IngestedEventRecord) -> bool:
    return evt.outcome is None or evt.outcome.lower() in {"complete", "completed", "success"}


def _per_90(value: float, minutes_played: float) -> float | None:
    if minutes_played <= 0.0:
        return None
    return round(value * 90.0 / minutes_played, 4)


def derive_event_features_from_bundle(
    bundle: IngestedDatasetBundle,
) -> dict[str, DerivedEventFeatures]:
    """Compute Step 52.2 event-derived features without inventing missing measurements."""
    minutes_by_pid = {row.player_id: float(row.minutes_played) for row in bundle.season_stats}
    events_by_pid: dict[str, list[IngestedEventRecord]] = defaultdict(list)
    for evt in bundle.events:
        if evt.player_id is not None:
            events_by_pid[evt.player_id].append(evt)

    result: dict[str, DerivedEventFeatures] = {}
    for pid in sorted(set(minutes_by_pid) | set(events_by_pid)):
        evts = events_by_pid.get(pid, [])
        mins = minutes_by_pid.get(pid, 0.0)
        p_tot = p_cmp = fwd = lat = bwd = short = lng = up_p = up_cmp = prog_p = f3_p = box_p = 0
        carries = take_ons = shots = 0
        prog_carry_m = 0.0
        xg_vals: list[float] = []

        for e in evts:
            etype = e.event_type.lower()
            has_coords = (
                e.start_x_m is not None
                and e.start_y_m is not None
                and e.end_x_m is not None
                and e.end_y_m is not None
            )
            if etype == "pass":
                p_tot += 1
                ok = _is_pass_completed(e)
                if ok:
                    p_cmp += 1
                if e.under_pressure:
                    up_p += 1
                    if ok:
                        up_cmp += 1
                if has_coords:
                    dx = float(e.end_x_m - e.start_x_m)  # type: ignore[operator]
                    dy = float(e.end_y_m - e.start_y_m)  # type: ignore[operator]
                    dist = math.hypot(dx, dy)
                    if dx > 2.0:
                        fwd += 1
                    elif dx < -2.0:
                        bwd += 1
                    else:
                        lat += 1
                    if dist < 15.0:
                        short += 1
                    elif dist >= 30.0:
                        lng += 1
                    if dx >= 10.0:
                        prog_p += 1
                    if ok and float(e.start_x_m) < 70.0 <= float(e.end_x_m):  # type: ignore[arg-type]
                        f3_p += 1
                    if (
                        ok
                        and float(e.end_x_m) >= 88.5  # type: ignore[arg-type]
                        and 13.84 <= float(e.end_y_m) <= 54.16  # type: ignore[arg-type]
                    ):
                        box_p += 1
            elif etype == "carry":
                carries += 1
                if has_coords and float(e.end_x_m) > float(e.start_x_m):  # type: ignore[arg-type]
                    prog_carry_m += float(e.end_x_m - e.start_x_m)  # type: ignore[operator]
            elif etype in {"dribble", "take_on"}:
                take_ons += 1
            elif etype == "shot":
                shots += 1
                if e.xg is not None:
                    xg_vals.append(float(e.xg))

        xg_total = round(sum(xg_vals), 4) if xg_vals else None
        xg_per_shot = round(sum(xg_vals) / shots, 4) if (shots > 0 and xg_vals) else None
        result[pid] = DerivedEventFeatures(
            player_id=pid,
            minutes_played=mins,
            passes_total=p_tot,
            passes_completed=p_cmp,
            forward_passes=fwd,
            lateral_passes=lat,
            backward_passes=bwd,
            short_passes=short,
            long_passes=lng,
            under_pressure_passes=up_p,
            under_pressure_pass_completion=round(up_cmp / up_p, 4) if up_p > 0 else None,
            progressive_passes=prog_p,
            final_third_passes=f3_p,
            box_entries_pass=box_p,
            carries=carries,
            progressive_carry_distance_m=round(prog_carry_m, 2),
            take_ons=take_ons,
            shots=shots,
            xg_total=xg_total,
            xg_per_shot=xg_per_shot,
            passes_per_90=_per_90(p_tot, mins),
            carries_per_90=_per_90(carries, mins),
            take_ons_per_90=_per_90(take_ons, mins),
            shots_per_90=_per_90(shots, mins),
            post_shot_xg=None,
            sprint_speed_mps=None,
        )
    return result


def build_bundle_coverage_report(
    bundle: IngestedDatasetBundle,
    profiles: tuple[PlayerProfile, ...] = (),
) -> BundleCoverageReport:
    """Measure observed non-null coverage across season stats and profiles."""
    stats_fields = (
        "goals",
        "assists",
        "shots",
        "xg",
        "xa",
        "passes_attempted",
        "passes_completed",
        "progressive_passes",
        "dribbles_attempted",
        "tackles",
        "interceptions",
        "pressures",
        "aerial_duels",
    )
    n_stats = max(1, len(bundle.season_stats))
    coverage = {
        field: round(
            100.0 * sum(1 for row in bundle.season_stats if getattr(row, field) is not None) / n_stats,
            1,
        )
        for field in stats_fields
    }
    if profiles:
        coverage["rating_evidence_present"] = round(
            100.0 * sum(1 for p in profiles if p.rating_evidence) / len(profiles),
            1,
        )
    return BundleCoverageReport(
        provider=bundle.provenance.provider,
        competition=bundle.provenance.competition,
        season=bundle.provenance.season,
        player_count=len(bundle.identities),
        match_count=len(bundle.matches),
        event_count=len(bundle.events),
        field_coverage_pct=coverage,
        unavailable_metrics=("post_shot_xg", "continuous_sprint_speed_mps", "defensive_line_height_tracking"),
        installed_libraries=probe_installed_libraries(),
    )

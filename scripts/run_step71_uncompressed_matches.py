"""Step 71: Run full uncompressed 90-minute matches (45'/half @ 20 Hz, ~108,000+ ticks)."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import time

from analytics.reports.match_analytics import build_match_analytics_report
from backend.api.schemas.api_models import (
    ManualSubstitutionRequest,
    MatchCreateRequest,
    PlayerSlotSelection,
    PolicyChoice,
    TeamLineupSelection,
)
from backend.services.catalog_service import CatalogService
from backend.services.match_manager import MatchSessionManager
from simulation.config import PHYSICS_VERSION_V2_1
from simulation.events.schemas import MatchEvent, MatchEventType
from simulation.player_state import PlayerAvailability, PlayerRole
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import hash_world_state
from simulation.run_match import count_boundary_violations, has_illegal_possession
from simulation.world_state import MatchPeriod, MatchPlayPhase
from tactics.formations import FormationName
from tactics.instructions import BuildUpStyle, TeamInstruction


def _process_peak_rss_mb() -> float:
    try:
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):  # type: ignore[attr-defined]
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def _estimate_pass_completion(events: list[MatchEvent]) -> float:
    pass_events = [e for e in events if e.event_type == MatchEventType.PASS]
    if not pass_events:
        return 0.0
    idx_by_id = {e.event_id: i for i, e in enumerate(events)}
    completed = 0
    for pe in pass_events:
        start = idx_by_id[pe.event_id]
        nxt = next(
            (
                ev
                for ev in events[start + 1 :]
                if ev.event_type
                in {
                    MatchEventType.PASS,
                    MatchEventType.SHOT,
                    MatchEventType.CLEARANCE,
                    MatchEventType.SAVE,
                    MatchEventType.GOAL,
                    MatchEventType.THROW_IN,
                    MatchEventType.GOAL_KICK,
                    MatchEventType.CORNER_KICK,
                    MatchEventType.STOPPAGE,
                    MatchEventType.INTERCEPTION,
                }
            ),
            None,
        )
        if nxt is not None and nxt.team_id == pe.team_id and nxt.event_type in {
            MatchEventType.PASS,
            MatchEventType.SHOT,
        }:
            completed += 1
    return round(100.0 * completed / len(pass_events), 1)


def _build_request(spec: dict[str, object], catalog: CatalogService) -> tuple[MatchCreateRequest, str | None, str | None]:
    nominal_half_s = 2700.0
    max_ticks = 120_000
    h_form: FormationName = spec["home_formation"]  # type: ignore[assignment]
    a_form: FormationName = spec["away_formation"]  # type: ignore[assignment]
    h_instr: TeamInstruction = spec["home_instruction"]  # type: ignore[assignment]
    a_instr: TeamInstruction = spec["away_instruction"]  # type: ignore[assignment]

    if not spec["use_real"]:
        req = MatchCreateRequest(
            seed=int(spec["seed"]),  # type: ignore[arg-type]
            physics_config_version=PHYSICS_VERSION_V2_1,
            nominal_half_seconds=nominal_half_s,
            max_ticks=max_ticks,
            policy_variant=PolicyChoice.BASELINE,
            home=TeamLineupSelection(team_id="home", formation=h_form),
            away=TeamLineupSelection(team_id="away", formation=a_form),
            home_tactics=h_instr,
            away_tactics=a_instr,
        )
        return req, None, None

    all_real = catalog.search_players("", include_baseline=False, limit=400, offline=True).results
    season = "2026/2027"
    pool = [p for p in all_real if p.season == season]
    gks = [p for p in pool if p.canonical_role == PlayerRole.GK]
    out = [p for p in pool if p.canonical_role != PlayerRole.GK]
    if len(gks) < 2 or len(out) < 22:
        season = "2023/2024"
        pool = [p for p in all_real if p.season == season]
        gks = [p for p in pool if p.canonical_role == PlayerRole.GK]
        out = [p for p in pool if p.canonical_role != PlayerRole.GK]

    def _slot(idx: int | None, p) -> PlayerSlotSelection:
        return PlayerSlotSelection(
            slot_index=idx,
            player_id=p.player_id,
            source_team_id=p.team_id,
            competition=p.competition,
            season=p.season,
        )

    h_picks = [gks[0], *out[:10]]
    a_picks = [gks[1], *out[10:20]]
    h_sub = out[20]
    a_sub = out[21]
    req = MatchCreateRequest(
        seed=int(spec["seed"]),  # type: ignore[arg-type]
        physics_config_version=PHYSICS_VERSION_V2_1,
        nominal_half_seconds=nominal_half_s,
        max_ticks=max_ticks,
        policy_variant=PolicyChoice.UTILITY,
        allow_mixed_clubs=True,
        season=season,
        home_name="Step71 Mixed XI A",
        away_name="Step71 Mixed XI B",
        home=TeamLineupSelection(
            team_id="home",
            team_name="Step71 Mixed XI A",
            formation=h_form,
            manual_mode=True,
            slots=tuple(_slot(i, p) for i, p in enumerate(h_picks)),
            substitutes=(_slot(None, h_sub),),
        ),
        away=TeamLineupSelection(
            team_id="away",
            team_name="Step71 Mixed XI B",
            formation=a_form,
            manual_mode=True,
            slots=tuple(_slot(i, p) for i, p in enumerate(a_picks)),
            substitutes=(_slot(None, a_sub),),
        ),
        home_tactics=h_instr,
        away_tactics=a_instr,
    )
    return req, h_sub.player_id, a_sub.player_id


def _run_one_match(spec: dict[str, object]) -> dict[str, object]:
    catalog = CatalogService(data_dir=Path("data"))
    manager = MatchSessionManager(catalog=catalog)
    req, h_sub_id, a_sub_id = _build_request(spec, catalog)
    created = manager.create_match(req)
    session = manager._require(created.match_id)  # noqa: SLF001

    t0 = time.perf_counter()
    sampled_snaps = [session.engine.world]
    all_events: list[MatchEvent] = []
    seen_event_ids: set[str] = set()
    invalid_poss = 0
    boundary_viol = 0
    max_clock_err_s = 0.0
    half_time_tick: int | None = None
    ht_analytics_ms: float | None = None
    sub_applied_ticks: list[int] = []
    h_sub_done = False
    a_sub_done = False
    pitch = session.pitch

    # Step in chunks of 20 ticks for low overhead while sampling 1 Hz snapshots and monitoring invariants.
    step_count = 0
    next_log = 20_000
    print(f"[{spec['label']}] start", flush=True)
    while session.engine.world.play_phase != MatchPlayPhase.FULL_TIME and step_count < 120_000:
        step_size = 20
        prev_period = session.engine.world.clock.period
        manager.step_match(created.match_id, ticks=step_size)
        step_count += step_size
        w = session.engine.world
        if step_count % 20 == 0:
            sampled_snaps.append(w)
        if step_count >= next_log:
            elapsed = time.perf_counter() - t0
            print(
                f"[{spec['label']}] tick={w.tick} phase={w.play_phase.value} "
                f"score={w.home_score}-{w.away_score} tps={w.tick/max(1e-6,elapsed):.1f} "
                f"rss={_process_peak_rss_mb():.1f}MB",
                flush=True,
            )
            next_log += 20_000
        if has_illegal_possession(w):
            invalid_poss += 1
        boundary_viol += count_boundary_violations(w, pitch)
        max_clock_err_s = max(max_clock_err_s, abs(w.clock.total_elapsed_seconds - w.simulation_time_seconds))
        if half_time_tick is None and prev_period == MatchPeriod.FIRST_HALF and w.clock.period != MatchPeriod.FIRST_HALF:
            half_time_tick = int(w.tick)
            t_ht = time.perf_counter()
            build_match_analytics_report(w, tuple(all_events), tuple(sampled_snaps), pitch=pitch)
            ht_analytics_ms = round((time.perf_counter() - t_ht) * 1000.0, 1)

        if spec["with_sub"] and not h_sub_done and w.tick >= 60_000 and h_sub_id and w.play_phase != MatchPlayPhase.FULL_TIME:
            out_id = next(p.player_id for p in w.players_for_team("home") if p.availability == PlayerAvailability.AVAILABLE and p.role != PlayerRole.GK)
            manager.apply_manual_substitution(
                created.match_id,
                ManualSubstitutionRequest(team_id="home", player_out_id=out_id, player_in_id=h_sub_id, reason="step71_50m"),
            )
            h_sub_done = True
            sub_applied_ticks.append(int(w.tick))
        if spec["with_sub"] and not a_sub_done and w.tick >= 84_000 and a_sub_id and w.play_phase != MatchPlayPhase.FULL_TIME:
            out_id = next(p.player_id for p in w.players_for_team("away") if p.availability == PlayerAvailability.AVAILABLE and p.role != PlayerRole.GK)
            manager.apply_manual_substitution(
                created.match_id,
                ManualSubstitutionRequest(team_id="away", player_out_id=out_id, player_in_id=a_sub_id, reason="step71_70m"),
            )
            a_sub_done = True
            sub_applied_ticks.append(int(w.tick))

    sim_s = time.perf_counter() - t0
    final_w = session.engine.world
    print(f"[{spec['label']}] FT tick={final_w.tick} sim_s={sim_s:.1f} verifying replay...", flush=True)
    replay = manager.get_replay(created.match_id)
    for ev in replay.events:
        if ev.event_id not in seen_event_ids:
            seen_event_ids.add(ev.event_id)
            all_events.append(ev)

    t_an = time.perf_counter()
    an_report = build_match_analytics_report(
        final_w, tuple(all_events), tuple(sampled_snaps), pitch=pitch
    )
    ft_analytics_ms = round((time.perf_counter() - t_an) * 1000.0, 1)

    t_rp = time.perf_counter()
    ver = replay_recorded_match(replay)
    replay_verify_s = round(time.perf_counter() - t_rp, 2)

    ec = Counter(e.event_type.value for e in all_events)
    active_stamina = [
        p.stamina for p in final_w.players if p.availability == PlayerAvailability.AVAILABLE
    ]
    ticks = int(final_w.tick)
    sim_min = max(1e-6, final_w.simulation_time_seconds / 60.0)
    return {
        "label": str(spec["label"]),
        "seed": int(spec["seed"]),  # type: ignore[arg-type]
        "physics_config_version": replay.metadata.physics_config_version,
        "home_formation": spec["home_formation"].value,  # type: ignore[attr-defined]
        "away_formation": spec["away_formation"].value,  # type: ignore[attr-defined]
        "real_players": bool(spec["use_real"]),
        "substitutions_applied_ticks": sub_applied_ticks,
        "final_period": final_w.clock.period.value,
        "final_phase": final_w.play_phase.value,
        "half_time_tick": half_time_tick,
        "ticks_executed": ticks,
        "simulation_time_s": round(final_w.simulation_time_seconds, 2),
        "clock_total_elapsed_s": round(final_w.clock.total_elapsed_seconds, 2),
        "max_clock_alignment_err_s": round(max_clock_err_s, 6),
        "wall_time_s": round(sim_s, 2),
        "ticks_per_second": round(ticks / max(1e-6, sim_s), 1),
        "peak_rss_mb": _process_peak_rss_mb(),
        "score": f"{final_w.home_score}-{final_w.away_score}",
        "passes": ec["pass"],
        "passes_per_min": round(ec["pass"] / sim_min, 2),
        "est_pass_completion_pct": _estimate_pass_completion(all_events),
        "shots": ec["shot"],
        "shots_per_min": round(ec["shot"] / sim_min, 2),
        "goals": ec["goal"],
        "saves": ec["save"],
        "fouls": ec["foul"],
        "cards": ec["card"],
        "offsides": ec["offside"],
        "throw_ins": ec["throw_in"],
        "goal_kicks": ec["goal_kick"],
        "corners": ec["corner_kick"],
        "substitutions_event_count": ec["substitution"],
        "action_rejected": ec["action_rejected"],
        "home_xg": round(an_report.home_analytics.xg, 3),
        "away_xg": round(an_report.away_analytics.xg, 3),
        "stamina_min": round(min(active_stamina), 1) if active_stamina else None,
        "stamina_mean": round(sum(active_stamina) / len(active_stamina), 1) if active_stamina else None,
        "stamina_max": round(max(active_stamina), 1) if active_stamina else None,
        "illegal_possession_samples": invalid_poss,
        "boundary_violation_samples": boundary_viol,
        "ht_analytics_ms": ht_analytics_ms,
        "ft_analytics_ms": ft_analytics_ms,
        "replay_matched": bool(ver.matched),
        "replay_verify_s": replay_verify_s,
        "final_state_hash": hash_world_state(final_w),
    }


def main() -> int:
    specs = [
        {
            "label": "baseline_433_short_vs_442_direct_seed711",
            "seed": 711,
            "home_formation": FormationName.FOUR_THREE_THREE,
            "away_formation": FormationName.FOUR_FOUR_TWO,
            "home_instruction": TeamInstruction(build_up=BuildUpStyle.SHORT, defensive_line=0.70),
            "away_instruction": TeamInstruction(build_up=BuildUpStyle.DIRECT, defensive_line=0.35),
            "use_real": False,
            "with_sub": False,
        },
        {
            "label": "real_2026_27_mixed_xi_442_vs_433_with_2subs_seed712",
            "seed": 712,
            "home_formation": FormationName.FOUR_FOUR_TWO,
            "away_formation": FormationName.FOUR_THREE_THREE,
            "home_instruction": TeamInstruction(build_up=BuildUpStyle.BALANCED, defensive_line=0.55),
            "away_instruction": TeamInstruction(build_up=BuildUpStyle.SHORT, defensive_line=0.65),
            "use_real": True,
            "with_sub": True,
        },
        {
            "label": "baseline_433_press_vs_433_lowblock_seed713",
            "seed": 713,
            "home_formation": FormationName.FOUR_THREE_THREE,
            "away_formation": FormationName.FOUR_THREE_THREE,
            "home_instruction": TeamInstruction(pressing_intensity=0.85, defensive_line=0.75),
            "away_instruction": TeamInstruction(pressing_intensity=0.25, defensive_line=0.25),
            "use_real": False,
            "with_sub": False,
        },
    ]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_run_one_match, specs))
    total_s = round(time.perf_counter() - t0, 2)
    report = {
        "total_wall_time_s": total_s,
        "all_full_time": all(r["final_phase"] == "full_time" for r in results),
        "all_replays_matched": all(r["replay_matched"] for r in results),
        "total_illegal_samples": sum(int(r["illegal_possession_samples"]) for r in results),  # type: ignore[arg-type]
        "total_boundary_samples": sum(int(r["boundary_violation_samples"]) for r in results),  # type: ignore[arg-type]
        "matches": results,
    }
    out = Path("experiments/results/step71_uncompressed_matches.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

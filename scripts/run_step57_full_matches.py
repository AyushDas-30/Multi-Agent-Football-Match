"""Step 57: Run complete 90-minute-clock matches across formations, seeds, and manual mixed XIs."""

from __future__ import annotations

import json
from pathlib import Path
import time
import tracemalloc

from backend.api.schemas.api_models import (
    ManualSubstitutionRequest,
    MatchCreateRequest,
    PlayerSlotSelection,
    TeamLineupSelection,
)
from backend.services.catalog_service import CatalogService
from backend.services.match_manager import MatchSessionManager
from simulation.config import PHYSICS_VERSION_V2
from simulation.events.schemas import MatchEventType
from simulation.player_state import PlayerRole
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import hash_world_state
from simulation.run_match import count_boundary_violations, has_illegal_possession
from simulation.world_state import MatchPeriod, MatchPlayPhase
from tactics.formations import FormationName


def _build_fixture_specs(catalog: CatalogService) -> list[dict[str, object]]:
    search = catalog.search_players("", include_baseline=False, limit=60)
    by_role_gk = [p for p in search.results if p.canonical_role == PlayerRole.GK]
    outfield = [p for p in search.results if p.canonical_role != PlayerRole.GK]
    has_real = len(by_role_gk) >= 2 and len(outfield) >= 22

    specs: list[dict[str, object]] = [
        {
            "label": "baseline_433_vs_442_seed101",
            "seed": 101,
            "home_formation": FormationName.FOUR_THREE_THREE,
            "away_formation": FormationName.FOUR_FOUR_TWO,
            "use_real": False,
            "with_sub": False,
        },
        {
            "label": "baseline_442_vs_433_seed202",
            "seed": 202,
            "home_formation": FormationName.FOUR_FOUR_TWO,
            "away_formation": FormationName.FOUR_THREE_THREE,
            "use_real": False,
            "with_sub": False,
        },
    ]
    if has_real:
        specs.append(
            {
                "label": "real_mixed_xi_433_vs_433_with_subs_seed303",
                "seed": 303,
                "home_formation": FormationName.FOUR_THREE_THREE,
                "away_formation": FormationName.FOUR_THREE_THREE,
                "use_real": True,
                "with_sub": True,
            }
        )
        specs.append(
            {
                "label": "real_mixed_xi_442_vs_442_with_subs_seed404",
                "seed": 404,
                "home_formation": FormationName.FOUR_FOUR_TWO,
                "away_formation": FormationName.FOUR_FOUR_TWO,
                "use_real": True,
                "with_sub": True,
            }
        )
    return specs


def _make_request(spec: dict[str, object], catalog: CatalogService, nominal_half_s: float) -> tuple[MatchCreateRequest, str | None, str | None]:
    max_ticks = int(nominal_half_s * 2 * 20) + 1200  # Allow full 90' + stoppage/restart buffer.
    if not spec["use_real"]:
        req = MatchCreateRequest(
            seed=int(spec["seed"]),  # type: ignore[arg-type]
            physics_config_version=PHYSICS_VERSION_V2,
            nominal_half_seconds=nominal_half_s,
            max_ticks=max_ticks,
            home=TeamLineupSelection(team_id="home", formation=spec["home_formation"]),  # type: ignore[arg-type]
            away=TeamLineupSelection(team_id="away", formation=spec["away_formation"]),  # type: ignore[arg-type]
        )
        return req, None, None

    search = catalog.search_players("", include_baseline=False, limit=60)
    gks = [p for p in search.results if p.canonical_role == PlayerRole.GK]
    out = [p for p in search.results if p.canonical_role != PlayerRole.GK]
    h_picks = [gks[0], *out[:10]]
    a_picks = [gks[1], *out[10:20]]
    h_sub = out[20] if spec["with_sub"] and len(out) > 20 else None
    a_sub = out[21] if spec["with_sub"] and len(out) > 21 else None
    req = MatchCreateRequest(
        seed=int(spec["seed"]),  # type: ignore[arg-type]
        physics_config_version=PHYSICS_VERSION_V2,
        nominal_half_seconds=nominal_half_s,
        max_ticks=max_ticks,
        home_name="Mixed Select A",
        away_name="Mixed Select B",
        allow_mixed_clubs=True,
        home=TeamLineupSelection(
            team_id="mix_a",
            team_name="Mixed Select A",
            formation=spec["home_formation"],  # type: ignore[arg-type]
            slots=tuple(
                PlayerSlotSelection(slot_index=i, player_id=p.player_id, source_team_id=p.team_id, competition=p.competition, season=p.season)
                for i, p in enumerate(h_picks)
            ),
            substitutes=(
                (PlayerSlotSelection(player_id=h_sub.player_id, source_team_id=h_sub.team_id, competition=h_sub.competition, season=h_sub.season),)
                if h_sub is not None
                else ()
            ),
            manual_mode=True,
        ),
        away=TeamLineupSelection(
            team_id="mix_b",
            team_name="Mixed Select B",
            formation=spec["away_formation"],  # type: ignore[arg-type]
            slots=tuple(
                PlayerSlotSelection(slot_index=i, player_id=p.player_id, source_team_id=p.team_id, competition=p.competition, season=p.season)
                for i, p in enumerate(a_picks)
            ),
            substitutes=(
                (PlayerSlotSelection(player_id=a_sub.player_id, source_team_id=a_sub.team_id, competition=a_sub.competition, season=a_sub.season),)
                if a_sub is not None
                else ()
            ),
            manual_mode=True,
        ),
    )
    return req, (h_sub.player_id if h_sub else None), (a_sub.player_id if a_sub else None)


def run_step57(nominal_half_s: float = 45.0) -> dict[str, object]:
    """Run complete 90-minute display-clock matches (both halves + HT + FT)."""
    cat = CatalogService("data")
    mgr = MatchSessionManager(cat)
    reports: list[dict[str, object]] = []
    for spec in _build_fixture_specs(cat):
        req, h_sub_id, a_sub_id = _make_request(spec, cat, nominal_half_s)
        tracemalloc.start()
        t0 = time.perf_counter()
        st = mgr.create_match(req)
        session = mgr._require(st.match_id)
        saw_ht = False
        saw_second = False
        boundary_violations = 0
        illegal_possession = 0
        did_sub = False
        half_tick_trigger = int(nominal_half_s * 20) + 100

        while True:
            cur = mgr.step_match(st.match_id, ticks=50)
            w = cur.world
            if w.clock.period == MatchPeriod.HALF_TIME:
                saw_ht = True
            if w.clock.period == MatchPeriod.SECOND_HALF:
                saw_second = True
            boundary_violations += count_boundary_violations(w, session.pitch)
            illegal_possession += int(has_illegal_possession(w))
            if not did_sub and h_sub_id is not None and w.tick >= half_tick_trigger:
                out_p = next(p.player_id for p in w.players if p.team_id == "mix_a" and p.role != PlayerRole.GK)
                mgr.apply_manual_substitution(
                    st.match_id,
                    ManualSubstitutionRequest(team_id="mix_a", player_out_id=out_p, player_in_id=h_sub_id, reason="step57_second_half"),
                )
                if a_sub_id is not None:
                    out_a = next(p.player_id for p in w.players if p.team_id == "mix_b" and p.role != PlayerRole.GK)
                    mgr.apply_manual_substitution(
                        st.match_id,
                        ManualSubstitutionRequest(team_id="mix_b", player_out_id=out_a, player_in_id=a_sub_id, reason="step57_second_half"),
                    )
                did_sub = True
            if w.play_phase == MatchPlayPhase.FULL_TIME or w.tick >= req.max_ticks:
                break

        wall_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        replay = mgr.get_replay(st.match_id)
        ver = replay_recorded_match(replay)
        events = mgr.get_events(st.match_id)
        saw_ht = saw_ht or any(e.event_type == MatchEventType.PERIOD_END and e.period == MatchPeriod.FIRST_HALF for e in events)
        saw_second = saw_second or any(e.event_type == MatchEventType.PERIOD_START and e.period == MatchPeriod.SECOND_HALF for e in events)
        restarts = sum(1 for e in events if e.event_type in {MatchEventType.THROW_IN, MatchEventType.GOAL_KICK, MatchEventType.CORNER_KICK, MatchEventType.FREE_KICK, MatchEventType.PENALTY_KICK})
        reports.append(
            {
                "label": spec["label"],
                "seed": spec["seed"],
                "physics_config_version": replay.metadata.physics_config_version,
                "home_formation": req.home.formation.value,
                "away_formation": req.away.formation.value,
                "ticks_executed": int(replay.final_world.tick),
                "display_minute_final": round(90.0 * (replay.final_world.clock.period_elapsed_seconds / max(1e-6, replay.final_world.clock.nominal_half_seconds * 2.0)), 2) if replay.final_world.play_phase != MatchPlayPhase.FULL_TIME else 90.0,
                "final_phase": replay.final_world.play_phase.value,
                "saw_half_time": saw_ht,
                "saw_second_half": saw_second,
                "wall_time_s": round(wall_s, 2),
                "ticks_per_second": round(replay.final_world.tick / wall_s, 1) if wall_s > 0 else 0.0,
                "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
                "score": f"{replay.final_world.home_score}-{replay.final_world.away_score}",
                "goals": sum(1 for e in events if e.event_type == MatchEventType.GOAL),
                "shots": sum(1 for e in events if e.event_type == MatchEventType.SHOT),
                "passes": sum(1 for e in events if e.event_type == MatchEventType.PASS),
                "fouls": sum(1 for e in events if e.event_type == MatchEventType.FOUL),
                "substitutions": sum(1 for e in events if e.event_type == MatchEventType.SUBSTITUTION),
                "restarts": restarts,
                "boundary_violations": boundary_violations,
                "illegal_possession_states": illegal_possession,
                "replay_matched": ver.matched,
                "replay_divergence": ver.divergence_reason,
                "final_hash": hash_world_state(replay.final_world),
            }
        )
    avg_tps = sum(float(r["ticks_per_second"]) for r in reports) / max(1, len(reports))
    summary = {
        "nominal_half_seconds": nominal_half_s,
        "uncompressed_90min_108000_ticks_est_minutes_per_match": round((108_000 / max(1.0, avg_tps)) / 60.0, 1),
        "match_count": len(reports),
        "all_reached_full_time": all(r["final_phase"] == "full_time" for r in reports),
        "all_replays_matched": all(bool(r["replay_matched"]) for r in reports),
        "total_invalid_states": sum(int(r["boundary_violations"]) + int(r["illegal_possession_states"]) for r in reports),
        "matches": reports,
    }
    out = Path("experiments/results/step57_full_matches.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_step57(), indent=2))

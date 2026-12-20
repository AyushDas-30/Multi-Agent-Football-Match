"""Step 61: Leakage-free held-out match validation, xG calibration, subgroup audit, and claim level."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path

from analytics.xg.model import LogisticXGModel, extract_shot_features
from player_model.behaviour.splits import split_behaviour_by_matches
from player_model.behaviour.storage import load_behavioural_dataset
from player_model.ingestion.schemas import IngestedDatasetBundle
from player_model.ingestion.storage import load_ingested_dataset
from player_model.profiles.generator import generate_player_profiles
from simulation.coordinates import Position2D
from simulation.pitch import Pitch
from training.imitation.storage import load_imitation_checkpoint
from training.imitation.trainer import build_imitation_tensors, evaluate_imitation_model


def _binomial_se(p: float, n: int) -> float:
    return math.sqrt(max(0.0, p * (1.0 - p)) / n) if n > 0 else 0.0


def _shot_examples_for_events(events, pitch: Pitch) -> list[tuple[object, int, object]]:
    rows = []
    for e in events:
        if e.event_type.lower() != "shot" or e.start_x_m is None or e.start_y_m is None:
            continue
        is_goal = 1 if (e.shot_outcome or e.outcome or "").lower() == "goal" else 0
        body = e.body_part or None
        pass_t = (e.pass_type or "").lower()
        assist_t = "set_piece" if ("penalty" in pass_t or "free" in pass_t) else "open_play"
        feats = extract_shot_features(
            shot_pos=Position2D(x=float(e.start_x_m), y=float(e.start_y_m)),
            attacks_positive_x=True,
            pitch=pitch,
            body_part=body,
            under_pressure=bool(e.under_pressure),
            assist_type=assist_t,
        )
        rows.append((feats, is_goal, e))
    return rows


def _eval_xg_subset(model: LogisticXGModel, rows: list[tuple[object, int, object]]) -> dict[str, object]:
    if not rows:
        return {"shots": 0, "goals": 0, "observed_goal_rate": None, "goal_rate_se": None, "mean_xg": None, "brier": None, "log_loss": None}
    preds = [max(1e-6, min(1.0 - 1e-6, model.predict(f).xg)) for f, _y, _e in rows]  # type: ignore[arg-type]
    ys = [y for _f, y, _e in rows]
    n = len(ys)
    obs_rate = sum(ys) / n
    mean_xg = sum(preds) / n
    brier = sum((p - y) ** 2 for p, y in zip(preds, ys)) / n
    logloss = -sum(y * math.log(p) + (1 - y) * math.log(1 - p) for p, y in zip(preds, ys)) / n
    return {
        "shots": n,
        "goals": sum(ys),
        "observed_goal_rate": round(obs_rate, 4),
        "goal_rate_se": round(_binomial_se(obs_rate, n), 4),
        "mean_xg": round(mean_xg, 4),
        "brier": round(brier, 4),
        "log_loss": round(logloss, 4),
    }


def _build_train_only_bundle(full: IngestedDatasetBundle, train_match_id: str) -> IngestedDatasetBundle:
    """Construct a match-isolated bundle containing zero events/stats from held-out matches."""
    train_matches = tuple(m for m in full.matches if m.match_id == train_match_id)
    train_events = tuple(e for e in full.events if e.match_id == train_match_id)
    train_players = {e.player_id for e in train_events if e.player_id is not None}
    for m in train_matches:
        train_players.update(m.home_starting_xi)
        train_players.update(m.away_starting_xi)
    train_ids = tuple(i for i in full.identities if i.player_id in train_players)
    # Recompute minimal season_stats strictly from train_match events to avoid leakage.
    from player_model.ingestion.schemas import RawSeasonStatsRecord

    counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    max_ts: dict[str, float] = defaultdict(float)
    for e in train_events:
        if e.player_id is None:
            continue
        max_ts[e.player_id] = max(max_ts[e.player_id], float(e.timestamp_seconds))
        et = e.event_type.lower()
        if et == "pass":
            counts[e.player_id]["passes_attempted"] += 1
            if e.outcome is None or e.outcome.lower() in {"complete", "completed", "success"}:
                counts[e.player_id]["passes_completed"] += 1
        elif et == "shot":
            counts[e.player_id]["shots"] += 1
            if (e.shot_outcome or e.outcome or "").lower() == "goal":
                counts[e.player_id]["goals"] += 1
            if e.xg is not None:
                counts[e.player_id]["xg"] += float(e.xg)
        elif et in {"dribble", "take_on"}:
            counts[e.player_id]["dribbles_attempted"] += 1
        elif et == "tackle":
            counts[e.player_id]["tackles"] += 1
        elif et == "interception":
            counts[e.player_id]["interceptions"] += 1
        elif et == "pressure":
            counts[e.player_id]["pressures"] += 1
    train_stats = tuple(
        RawSeasonStatsRecord(
            player_id=ident.player_id,
            team_id=ident.team_id,
            competition=ident.competition,
            season=ident.season,
            minutes_played=max(1.0, round(max_ts.get(ident.player_id, 0.0) / 60.0, 2)),
            appearances=1,
            starts=1 if any(ident.player_id in m.home_starting_xi or ident.player_id in m.away_starting_xi for m in train_matches) else 0,
            goals=int(counts[ident.player_id]["goals"]),
            shots=int(counts[ident.player_id]["shots"]),
            xg=round(counts[ident.player_id]["xg"], 4),
            passes_attempted=int(counts[ident.player_id]["passes_attempted"]),
            passes_completed=int(counts[ident.player_id]["passes_completed"]),
            dribbles_attempted=int(counts[ident.player_id]["dribbles_attempted"]),
            tackles=int(counts[ident.player_id]["tackles"]),
            interceptions=int(counts[ident.player_id]["interceptions"]),
            pressures=int(counts[ident.player_id]["pressures"]),
        )
        for ident in train_ids
    )
    return IngestedDatasetBundle(
        provenance=full.provenance,
        matches=train_matches,
        identities=train_ids,
        season_stats=train_stats,
        events=train_events,
    )


def main() -> int:
    bundle = load_ingested_dataset("data/processed/statsbomb_9_281/dataset_bundle.json.gz")
    beh = load_behavioural_dataset("data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz")
    il_bundle = load_imitation_checkpoint("experiments/results/step60_imitation_statsbomb_9_281")
    pitch = Pitch()

    train_match_id = "3895292"
    heldout_match_id = "3895320"
    train_bundle = _build_train_only_bundle(bundle, train_match_id)
    heldout_events = tuple(e for e in bundle.events if e.match_id == heldout_match_id)
    train_cohort = generate_player_profiles(train_bundle, require_real_data=True)
    train_profiles = {p.player_id: p for p in train_cohort.profiles}

    # 1. Leakage-free xG fit on match 3895292 ONLY, evaluated on unseen match 3895320.
    train_shots = _shot_examples_for_events(train_bundle.events, pitch)
    val_shots = _shot_examples_for_events(heldout_events, pitch)
    xg_model = LogisticXGModel.fit(
        [(f, y) for f, y, _e in train_shots],
        source=f"statsbomb_match_{train_match_id}_only",
        model_version="step61_xg_train_only",
        training_seasons=("1. Bundesliga 2023/2024 (match 3895292 only)",),
    )
    xg_by_pressure = {
        "under_pressure": _eval_xg_subset(xg_model, [r for r in val_shots if r[2].under_pressure]),  # type: ignore[attr-defined]
        "unpressured": _eval_xg_subset(xg_model, [r for r in val_shots if not r[2].under_pressure]),  # type: ignore[attr-defined]
    }
    xg_by_body = {
        "header": _eval_xg_subset(xg_model, [r for r in val_shots if "head" in (r[2].body_part or "").lower()]),  # type: ignore[attr-defined]
        "footed_or_other": _eval_xg_subset(xg_model, [r for r in val_shots if "head" not in (r[2].body_part or "").lower()]),  # type: ignore[attr-defined]
    }

    # 2. Leakage-free held-out match IL evaluation broken down by role group using TRAIN-ONLY profiles.
    split = split_behaviour_by_matches(beh, val_match_ids=(heldout_match_id,))
    val_ds = split.validation
    val_batch = build_imitation_tensors(
        val_ds,
        conditioning_source=split.train,
        stat_profiles=train_profiles,
        include_behaviour=il_bundle.metadata.config.include_behaviour_conditioning,
    )
    val_overall = evaluate_imitation_model(il_bundle.model, val_batch)
    by_role_group: dict[str, list] = defaultdict(list)
    for ex in val_ds.examples:
        role = str(ex.canonical_role.value).lower()
        grp = "GK" if role == "gk" else ("DEF" if role in {"cb", "lb", "rb", "lwb", "rwb"} else ("FWD" if role in {"st", "cf", "lw", "rw"} else "MID"))
        by_role_group[grp].append(ex)
    il_by_role: dict[str, dict[str, object]] = {}
    for grp, exs in sorted(by_role_group.items()):
        sub_ds = val_ds.model_copy(update={"examples": tuple(exs)})
        sub_batch = build_imitation_tensors(
            sub_ds,
            conditioning_source=split.train,
            stat_profiles=train_profiles,
            include_behaviour=il_bundle.metadata.config.include_behaviour_conditioning,
        )
        m = evaluate_imitation_model(il_bundle.model, sub_batch)
        il_by_role[grp] = {
            "sample_count": m.sample_count,
            "accuracy": round(m.action_accuracy, 4),
            "macro_f1": round(m.action_macro_f1, 4),
            "nll": round(m.action_nll, 4),
            "jsd": round(m.action_distribution_jsd, 5),
        }
    worst_role = max(il_by_role.items(), key=lambda kv: float(kv[1]["nll"]))[0] if il_by_role else None

    # 3. Real held-out match action distribution vs existing E1-E8 evidence.
    heldout_passes = [e for e in heldout_events if e.event_type.lower() == "pass"]
    heldout_pass_cmp = sum(1 for e in heldout_passes if e.outcome is None or e.outcome.lower() in {"complete", "completed", "success"})

    report = {
        "leakage_control": {
            "train_match_id": train_match_id,
            "heldout_match_id": heldout_match_id,
            "train_only_profile_count": len(train_profiles),
            "heldout_events_used_in_profile_norm_or_xg_fit": 0,
            "competitions_available_locally": 1,
            "seasons_available_locally": 1,
            "cross_competition_holdout_status": "UNVERIFIED (only 1. Bundesliga 2023/2024 locally ingested)",
            "cross_season_holdout_status": "UNVERIFIED (only 2023/2024 locally ingested)",
        },
        "xg_out_of_sample": {
            "in_sample_train_match": _eval_xg_subset(xg_model, train_shots),
            "out_of_sample_heldout_match": _eval_xg_subset(xg_model, val_shots),
            "by_pressure": xg_by_pressure,
            "by_body_part": xg_by_body,
        },
        "imitation_heldout_by_role_group": il_by_role,
        "imitation_heldout_overall_with_train_only_profiles": {
            "sample_count": val_overall.sample_count,
            "accuracy": round(val_overall.action_accuracy, 4),
            "nll": round(val_overall.action_nll, 4),
            "brier": round(val_overall.action_brier_score, 4),
            "ece": round(val_overall.action_ece, 4),
            "jsd": round(val_overall.action_distribution_jsd, 5),
            "worst_nll_role_group": worst_role,
        },
        "heldout_match_reference_stats": {
            "match_id": heldout_match_id,
            "passes_total": len(heldout_passes),
            "pass_completion_pct": round(100.0 * heldout_pass_cmp / max(1, len(heldout_passes)), 1),
            "shots_total": len(val_shots),
            "goals_total": sum(y for _f, y, _e in val_shots),
        },
        "research_validation_level": {
            "highest_supported_level": 3,
            "levels": {
                "level_1_stats_driven": "MET (real StatsBomb stats configure attributes & tendencies)",
                "level_2_player_conditioned": "MET (Step 59 + E1 prove profile-driven utility & execution shifts)",
                "level_3_data_trained_heldout": "MET (step60_il_v1 evaluated strictly on held-out match 3895320)",
                "level_4_coordinated_marl": "UNMET (MAPPO trains cleanly but Step 60 had behaviour_kl_coef=0.0 and 0 event lift vs baseline)",
                "level_5_validated_style_replication": "UNMET (only 2 matches / 1 competition / 1 season / 0 tracking samples available locally)",
            },
        },
    }
    out = Path("experiments/results/step61_heldout_validation.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Step 72: Retrain IL and MAPPO on calibrated v2.1.0 physics with active KL prior comparison."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

from agents.player_agent import (
    create_baseline_agents,
    create_imitation_agents,
    create_utility_agents,
)
from player_model.behaviour.splits import split_behaviour_by_matches
from player_model.behaviour.storage import load_behavioural_dataset
from player_model.profiles.storage import load_player_profiles
from simulation.ball_state import BallPossessionState
from simulation.config import PHYSICS_VERSION_V2_1, make_simulation_config_for_version
from simulation.engine import SimulationEngine
from simulation.events.schemas import MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.replay.period_transition import place_kickoff_taker_at_center
from simulation.world_state import create_kickoff_world_state
from tactics.formations import FormationName, create_twenty_two_players
from training.imitation import ImitationTrainingConfig, train_imitation_model
from training.imitation.storage import save_imitation_checkpoint
from training.mappo import MAPPOConfig, create_mappo_agents, save_mappo_checkpoint, train_mappo
from training.rewards.schemas import RewardWeightsConfig
from training.rollout.schemas import MultiAgentEnvConfig


def _eval_match(label: str, agents, *, seed: int, ticks: int = 1200) -> dict[str, object]:
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2_1, seed=seed)
    pitch = Pitch(config=cfg.pitch)
    players = create_twenty_two_players(
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
        home_formation=FormationName.FOUR_THREE_THREE,
        away_formation=FormationName.FOUR_FOUR_TWO,
    )
    players = place_kickoff_taker_at_center(players, "home_09", pitch)
    world = create_kickoff_world_state(
        match_id=f"s72_{label}_{seed}",
        home_team_id="home",
        away_team_id="away",
        players=players,
        pitch=pitch,
        taker_id="home_09",
        nominal_half_seconds=60.0,
    )
    engine = SimulationEngine(initial_world=world, agents=agents, config=cfg, pitch=pitch)
    ec: Counter[str] = Counter()
    controlled_ticks = 0
    for _ in range(ticks):
        res = engine.step()
        if res.world.ball.possession_state == BallPossessionState.CONTROLLED:
            controlled_ticks += 1
        for e in res.events:
            ec[e.event_type.value] += 1
    w = engine.world
    home_out = [p for p in w.players if p.team_id == "home" and p.role != PlayerRole.GK]
    away_out = [p for p in w.players if p.team_id == "away" and p.role != PlayerRole.GK]
    mean_width = 0.5 * (
        (max(p.y for p in home_out) - min(p.y for p in home_out))
        + (max(p.y for p in away_out) - min(p.y for p in away_out))
    )
    return {
        "policy": label,
        "seed": seed,
        "ticks": ticks,
        "score": f"{w.home_score}-{w.away_score}",
        "passes": ec["pass"],
        "shots": ec["shot"],
        "goals": ec["goal"],
        "saves": ec["save"],
        "restarts": ec["throw_in"] + ec["goal_kick"] + ec["corner_kick"],
        "action_rejected": ec["action_rejected"],
        "controlled_poss_pct": round(100.0 * controlled_ticks / ticks, 1),
        "mean_width_m": round(mean_width, 2),
    }


def _summarize_mappo(bundle, wall_s: float, kl_coef: float) -> dict[str, object]:
    hist = bundle.metadata.update_history
    return {
        "behaviour_kl_coef": kl_coef,
        "physics_config_version": bundle.metadata.config.env_config.physics_config_version,
        "updates": len(hist),
        "wall_time_s": round(wall_s, 2),
        "curve_mean_return": [round(u.mean_return, 4) for u in hist],
        "curve_mean_step_reward": [round(u.mean_step_reward, 4) for u in hist],
        "curve_policy_loss": [round(u.policy_loss, 4) for u in hist],
        "curve_approx_kl": [round(u.approx_kl, 4) for u in hist],
        "final_reward_components": (
            {k: round(v, 5) for k, v in hist[-1].reward_component_means.items()} if hist else {}
        ),
        "all_update_kl_components": [
            round(u.reward_component_means.get("behaviour_kl", 0.0), 5) for u in hist
        ],
    }


def main() -> int:
    beh_path = Path("data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz")
    prof_path = Path("data/profiles/statsbomb_9_281/profiles.json.gz")
    dataset = load_behavioural_dataset(beh_path)
    cohort = load_player_profiles(prof_path)
    stat_profiles = {p.player_id: p for p in cohort.profiles}

    match_ids = sorted(
        {m.match_id for m in dataset.matches}
        if hasattr(dataset, "matches")
        else set(getattr(dataset, "match_ids", ()))
    )
    if not match_ids:
        match_ids = sorted({e.match_id for e in dataset.examples})
    split = split_behaviour_by_matches(dataset, val_match_ids=(match_ids[-1],) if len(match_ids) >= 2 else ())

    t0 = time.perf_counter()
    il_cfg = ImitationTrainingConfig(
        epochs=12,
        seed=72,
        hidden_dim=64,
        batch_size=64,
        include_behaviour_conditioning=True,
        model_version="step72_il_v2_1",
    )
    il_bundle = train_imitation_model(split, config=il_cfg, stat_profiles=stat_profiles)
    il_s = time.perf_counter() - t0
    il_dir = Path("experiments/results/step72_imitation_statsbomb_9_281")
    save_imitation_checkpoint(il_bundle, il_dir)

    def _mappo_cfg(kl_coef: float) -> MAPPOConfig:
        env_cfg = MultiAgentEnvConfig(
            seed=72,
            physics_config_version=PHYSICS_VERSION_V2_1,
            max_ticks=256,
            nominal_half_seconds=45.0,
            reward_weights=RewardWeightsConfig(behaviour_kl_coef=kl_coef),
        )
        return MAPPOConfig(
            seed=72,
            conditioning_mode="shared_player",
            actor_hidden_dim=64,
            critic_hidden_dim=64,
            total_env_steps=512,
            rollout_steps=128,
            ppo_epochs=3,
            minibatch_size=32,
            device="cpu",
            env_config=env_cfg,
        )

    t1 = time.perf_counter()
    m_scratch = train_mappo(_mappo_cfg(0.0), stat_profiles=stat_profiles, dataset_version="step72_v2_1_scratch")
    s_scratch = time.perf_counter() - t1
    save_mappo_checkpoint(m_scratch, Path("experiments/results/step72_mappo_scratch_v2_1"))

    t2 = time.perf_counter()
    m_kl_off = train_mappo(
        _mappo_cfg(0.0),
        stat_profiles=stat_profiles,
        imitation_model=il_bundle.model,
        dataset_version="step72_v2_1_il_kl_0",
    )
    s_kl_off = time.perf_counter() - t2
    save_mappo_checkpoint(m_kl_off, Path("experiments/results/step72_mappo_il_kl_off_v2_1"))

    t3 = time.perf_counter()
    m_kl_on = train_mappo(
        _mappo_cfg(0.15),
        stat_profiles=stat_profiles,
        imitation_model=il_bundle.model,
        dataset_version="step72_v2_1_il_kl_0_15",
    )
    s_kl_on = time.perf_counter() - t3
    save_mappo_checkpoint(m_kl_on, Path("experiments/results/step72_mappo_il_kl_on_v2_1"))

    seeds = (721, 722, 723)
    eval_rows: list[dict[str, object]] = []
    for seed in seeds:
        cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2_1, seed=seed)
        pitch = Pitch(config=cfg.pitch)
        players = create_twenty_two_players(
            pitch=pitch,
            home_team_id="home",
            away_team_id="away",
            home_formation=FormationName.FOUR_THREE_THREE,
            away_formation=FormationName.FOUR_FOUR_TWO,
        )
        eval_rows.append(_eval_match("rule_based", create_baseline_agents(players, pitch, cfg.physics), seed=seed))
        eval_rows.append(_eval_match("utility", create_utility_agents(players, pitch, physics=cfg.physics), seed=seed))
        eval_rows.append(_eval_match("imitation", create_imitation_agents(players, pitch, il_bundle.model, physics=cfg.physics), seed=seed))
        eval_rows.append(_eval_match("mappo_scratch", create_mappo_agents(players, pitch, m_scratch.actor, physics=cfg.physics), seed=seed))
        eval_rows.append(_eval_match("mappo_il_kl_on", create_mappo_agents(players, pitch, m_kl_on.actor, physics=cfg.physics), seed=seed))

    agg_by_policy: dict[str, dict[str, float]] = {}
    for pol in ("rule_based", "utility", "imitation", "mappo_scratch", "mappo_il_kl_on"):
        rows = [r for r in eval_rows if r["policy"] == pol]
        n = len(rows)
        agg_by_policy[pol] = {
            "mean_passes": round(sum(int(r["passes"]) for r in rows) / n, 2),  # type: ignore[arg-type]
            "mean_shots": round(sum(int(r["shots"]) for r in rows) / n, 2),  # type: ignore[arg-type]
            "mean_saves": round(sum(int(r["saves"]) for r in rows) / n, 2),  # type: ignore[arg-type]
            "mean_controlled_poss_pct": round(sum(float(r["controlled_poss_pct"]) for r in rows) / n, 1),  # type: ignore[arg-type]
            "mean_rejected": round(sum(int(r["action_rejected"]) for r in rows) / n, 2),  # type: ignore[arg-type]
            "mean_width_m": round(sum(float(r["mean_width_m"]) for r in rows) / n, 2),  # type: ignore[arg-type]
        }

    il_meta = il_bundle.metadata
    report = {
        "physics_config_version": PHYSICS_VERSION_V2_1,
        "provenance": {
            "behaviour_dataset": str(beh_path),
            "provider": dataset.source_references.provider,
            "competition": dataset.source_references.competition,
            "season": dataset.source_references.season,
            "train_examples": len(split.train.examples),
            "val_examples": len(split.validation.examples),
        },
        "imitation": {
            "model_version": il_meta.model_version,
            "epochs": il_cfg.epochs,
            "best_epoch": il_meta.best_epoch,
            "wall_time_s": round(il_s, 2),
            "train_accuracy": round(il_meta.train_metrics.action_accuracy, 4),
            "val_accuracy": round(il_meta.val_metrics.action_accuracy, 4) if il_meta.val_metrics else None,
            "val_nll": round(il_meta.val_metrics.action_nll, 4) if il_meta.val_metrics else None,
            "val_jsd": round(il_meta.val_metrics.action_distribution_jsd, 6) if il_meta.val_metrics else None,
        },
        "mappo_scratch": _summarize_mappo(m_scratch, s_scratch, 0.0),
        "mappo_il_kl_off": _summarize_mappo(m_kl_off, s_kl_off, 0.0),
        "mappo_il_kl_on": _summarize_mappo(m_kl_on, s_kl_on, 0.15),
        "eval_summary_by_policy": agg_by_policy,
        "eval_runs": eval_rows,
    }
    out = Path("experiments/results/step72_retrain_v2_1.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "il": report["imitation"],
        "kl_off_comps": report["mappo_il_kl_off"]["final_reward_components"],  # type: ignore[index]
        "kl_on_comps": report["mappo_il_kl_on"]["final_reward_components"],  # type: ignore[index]
        "eval": agg_by_policy,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

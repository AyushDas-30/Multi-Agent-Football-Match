"""Step 60: Player-conditioned imitation learning + MAPPO prior vs scratch and baselines."""

from __future__ import annotations

import json
from pathlib import Path
import time

from agents.player_agent import create_baseline_agents, create_imitation_agents, create_utility_agents
from player_model.behaviour.splits import split_behaviour_by_matches
from player_model.behaviour.storage import load_behavioural_dataset
from player_model.profiles.storage import load_player_profiles
from simulation.config import PHYSICS_VERSION_V2, make_simulation_config_for_version
from simulation.engine import SimulationEngine
from simulation.events.schemas import MatchEventType
from simulation.pitch import Pitch
from simulation.world_state import create_kickoff_world_state
from tactics.formations import FormationName, create_twenty_two_players
from training.imitation import ImitationTrainingConfig, train_imitation_model
from training.imitation.storage import save_imitation_checkpoint
from training.mappo import MAPPOConfig, create_mappo_agents, save_mappo_checkpoint, train_mappo
from training.rollout.schemas import MultiAgentEnvConfig


def _eval_policy_match(label: str, agents, *, seed: int = 601, ticks: int = 200) -> dict[str, object]:
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2, seed=seed)
    pitch = Pitch(config=cfg.pitch)
    players = create_twenty_two_players(
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
        home_formation=FormationName.FOUR_THREE_THREE,
        away_formation=FormationName.FOUR_FOUR_TWO,
    )
    world = create_kickoff_world_state(
        match_id=f"s60_{label}",
        home_team_id="home",
        away_team_id="away",
        players=players,
        pitch=pitch,
        taker_id="home_09",
        nominal_half_seconds=30.0,
    )
    engine = SimulationEngine(initial_world=world, agents=agents, config=cfg, pitch=pitch)
    passes = shots = goals = restarts = 0
    for _ in range(ticks):
        res = engine.step()
        for e in res.events:
            if e.event_type == MatchEventType.PASS:
                passes += 1
            elif e.event_type == MatchEventType.SHOT:
                shots += 1
            elif e.event_type == MatchEventType.GOAL:
                goals += 1
            elif e.event_type in {MatchEventType.THROW_IN, MatchEventType.GOAL_KICK, MatchEventType.CORNER_KICK}:
                restarts += 1
    return {
        "policy": label,
        "seed": seed,
        "ticks": ticks,
        "score": f"{engine.world.home_score}-{engine.world.away_score}",
        "passes": passes,
        "shots": shots,
        "goals": goals,
        "restarts": restarts,
    }


def main() -> int:
    beh_path = Path("data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz")
    prof_path = Path("data/profiles/statsbomb_9_281/profiles.json.gz")
    dataset = load_behavioural_dataset(beh_path)
    cohort = load_player_profiles(prof_path)
    stat_profiles = {p.player_id: p for p in cohort.profiles}

    match_ids = sorted({m.match_id for m in dataset.matches} if hasattr(dataset, "matches") else set(getattr(dataset, "match_ids", ())))
    if not match_ids:
        match_ids = sorted({e.match_id for e in dataset.examples})
    val_ids = (match_ids[-1],) if len(match_ids) >= 2 else ()
    split = split_behaviour_by_matches(dataset, val_match_ids=val_ids)
    t0 = time.perf_counter()
    il_cfg = ImitationTrainingConfig(
        epochs=12,
        seed=60,
        hidden_dim=64,
        batch_size=64,
        include_behaviour_conditioning=True,
        model_version="step60_il_v1",
    )
    il_bundle = train_imitation_model(split, config=il_cfg, stat_profiles=stat_profiles)
    il_s = time.perf_counter() - t0
    il_dir = Path("experiments/results/step60_imitation_statsbomb_9_281")
    save_imitation_checkpoint(il_bundle, il_dir)

    env_cfg = MultiAgentEnvConfig(seed=60, max_ticks=64)
    mappo_scratch_cfg = MAPPOConfig(
        seed=60,
        conditioning_mode="shared_player",
        actor_hidden_dim=64,
        critic_hidden_dim=64,
        total_env_steps=256,
        rollout_steps=64,
        ppo_epochs=2,
        minibatch_size=32,
        device="cpu",
        env_config=env_cfg,
    )
    t1 = time.perf_counter()
    m_scratch = train_mappo(
        mappo_scratch_cfg,
        stat_profiles=stat_profiles,
        dataset_version="statsbomb_9_281_no_il",
    )
    ms_s = time.perf_counter() - t1
    save_mappo_checkpoint(m_scratch, Path("experiments/results/step60_mappo_scratch"))

    t2 = time.perf_counter()
    m_prior = train_mappo(
        mappo_scratch_cfg,
        stat_profiles=stat_profiles,
        imitation_model=il_bundle.model,
        dataset_version="statsbomb_9_281_with_il_prior",
    )
    mp_s = time.perf_counter() - t2
    save_mappo_checkpoint(m_prior, Path("experiments/results/step60_mappo_il_prior"))

    # Controlled 200-tick evaluation on identical world/seed/v2 physics.
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2, seed=601)
    pitch = Pitch(config=cfg.pitch)
    base_players = create_twenty_two_players(
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
        home_formation=FormationName.FOUR_THREE_THREE,
        away_formation=FormationName.FOUR_FOUR_TWO,
    )
    eval_rows = [
        _eval_policy_match("rule_based", create_baseline_agents(base_players, pitch, cfg.physics)),
        _eval_policy_match("utility", create_utility_agents(base_players, pitch, physics=cfg.physics)),
        _eval_policy_match("imitation", create_imitation_agents(base_players, pitch, il_bundle.model, physics=cfg.physics)),
        _eval_policy_match("mappo_il_prior", create_mappo_agents(base_players, pitch, m_prior.actor, physics=cfg.physics)),
    ]

    ms_hist = m_scratch.metadata.update_history
    mp_hist = m_prior.metadata.update_history
    il_meta = il_bundle.metadata
    report = {
        "provenance": {
            "behaviour_dataset": str(beh_path),
            "source_provider": dataset.source_references.provider,
            "competition": dataset.source_references.competition,
            "season": dataset.source_references.season,
            "license": dataset.source_references.license_reference,
            "matches_in_dataset": len(match_ids),
            "train_examples": len(split.train_examples),
            "val_examples": len(split.val_examples),
            "test_examples": len(split.test_examples),
        },
        "imitation_training": {
            "model_version": il_meta.model_version,
            "epochs": il_cfg.epochs,
            "best_epoch": il_meta.best_epoch,
            "wall_time_s": round(il_s, 2),
            "train_action_accuracy": round(il_meta.train_metrics.action_accuracy, 4),
            "val_action_accuracy": round(il_meta.val_metrics.action_accuracy, 4) if il_meta.val_metrics else None,
            "val_action_nll": round(il_meta.val_metrics.action_nll, 4) if il_meta.val_metrics else None,
            "val_action_jsd": round(il_meta.val_metrics.action_distribution_jsd, 6) if il_meta.val_metrics else None,
            "checkpoint_dir": str(il_dir),
        },
        "mappo_scratch": {
            "updates": len(ms_hist),
            "wall_time_s": round(ms_s, 2),
            "curve_mean_return": [round(u.mean_return, 4) for u in ms_hist],
            "curve_mean_step_reward": [round(u.mean_step_reward, 4) for u in ms_hist],
            "curve_policy_loss": [round(u.policy_loss, 4) for u in ms_hist],
            "curve_kl": [round(u.approx_kl, 4) for u in ms_hist],
            "final_reward_components": {k: round(v, 5) for k, v in ms_hist[-1].reward_component_means.items()} if ms_hist else {},
        },
        "mappo_il_prior": {
            "updates": len(mp_hist),
            "wall_time_s": round(mp_s, 2),
            "curve_mean_return": [round(u.mean_return, 4) for u in mp_hist],
            "curve_mean_step_reward": [round(u.mean_step_reward, 4) for u in mp_hist],
            "curve_policy_loss": [round(u.policy_loss, 4) for u in mp_hist],
            "curve_kl": [round(u.approx_kl, 4) for u in mp_hist],
            "final_reward_components": {k: round(v, 5) for k, v in mp_hist[-1].reward_component_means.items()} if mp_hist else {},
        },
        "policy_eval_200_ticks": eval_rows,
    }
    out = Path("experiments/results/step60_il_mappo_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

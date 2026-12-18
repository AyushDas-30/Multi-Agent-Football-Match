"""MAPPO checkpoint serialization, decentralized actor reload, and §24.4 model cards."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from training.mappo.networks import MAPPOActorNet, MAPPOCriticNet
from training.mappo.schemas import MAPPOArtifactMetadata


@dataclass
class TrainedMAPPOBundle:
    """Trained CTDE actor-critic networks paired with full §24.2 metadata."""

    actor: MAPPOActorNet
    critic: MAPPOCriticNet
    metadata: MAPPOArtifactMetadata


def _format_mappo_model_card(meta: MAPPOArtifactMetadata) -> str:
    fm = meta.final_metrics
    comp_lines = "\n".join(
        f"  - `{k}`: {v:+.5f}" for k, v in sorted(fm.reward_component_means.items())
    )
    return (
        f"# MAPPO Policy Model Card: `{meta.model_version}`\n\n"
        f"- **Paradigm**: Centralized Training, Decentralized Execution (CTDE MAPPO, §11.4)\n"
        f"- **Conditioning Mode**: `{meta.conditioning_mode.value}`\n"
        f"- **Observation / Critic / Action Dims**: `{meta.obs_dim}` / `{meta.critic_input_dim}` / `{meta.num_actions}`\n"
        f"- **Simulation Engine / Schema / Physics / Rules**: "
        f"`{meta.sim_engine_version}` / `{meta.sim_schema_version}` / "
        f"`{meta.physics_config_version}` / `{meta.rule_config_version}`\n"
        f"- **Dataset / Profile Versions**: `{meta.dataset_version}` / `{meta.profile_version}`\n"
        f"- **Seed**: `{meta.config.seed}` | Updates: `{meta.train_updates}` | Env Steps: `{meta.total_env_steps_executed}`\n"
        f"- **Stopped Early By Budget**: `{meta.stopped_early_by_budget}`\n\n"
        f"## Final Update Metrics\n"
        f"- Policy Loss: `{fm.policy_loss:.5f}` | Value Loss: `{fm.value_loss:.5f}`\n"
        f"- Masked Entropy: `{fm.entropy:.5f}` | Approx KL: `{fm.approx_kl:.5f}` | Clip Fraction: `{fm.clip_fraction:.4f}`\n"
        f"- Mean Step Reward: `{fm.mean_step_reward:+.5f}` | Mean GAE Return: `{fm.mean_return:+.5f}`\n\n"
        f"## Mean Reward Component Breakdown (§12.5)\n{comp_lines or '  - None recorded'}\n"
    )


def save_mappo_checkpoint(
    bundle: TrainedMAPPOBundle,
    output_dir: str | Path,
) -> Path:
    """Save MAPPO actor/critic weights, §24.2 JSON manifest, and §24.4 Markdown model card."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    actor_path = out / "mappo_actor.pt"
    critic_path = out / "mappo_critic.pt"
    meta_path = out / "mappo_metadata.json"
    card_path = out / "model_card.md"

    torch.save(bundle.actor.state_dict(), actor_path)
    torch.save(bundle.critic.state_dict(), critic_path)
    meta_path.write_text(bundle.metadata.model_dump_json(indent=2), encoding="utf-8")
    card_path.write_text(_format_mappo_model_card(bundle.metadata), encoding="utf-8")
    return actor_path


def load_mappo_actor(
    checkpoint_dir: str | Path,
) -> tuple[MAPPOActorNet, MAPPOArtifactMetadata]:
    """Load only the decentralized parameter-shared actor for execution (§11.4)."""
    root = Path(checkpoint_dir)
    meta = MAPPOArtifactMetadata.model_validate_json(
        (root / "mappo_metadata.json").read_text(encoding="utf-8")
    )
    actor = MAPPOActorNet(
        obs_dim=meta.obs_dim,
        hidden_dim=meta.config.actor_hidden_dim,
        num_actions=meta.num_actions,
        conditioning_mode=meta.conditioning_mode,
    )
    state = torch.load(root / "mappo_actor.pt", map_location="cpu", weights_only=True)
    actor.load_state_dict(state)
    actor.eval()
    return actor, meta


def load_mappo_checkpoint(checkpoint_dir: str | Path) -> TrainedMAPPOBundle:
    """Reload complete MAPPO actor, centralized critic, and artifact metadata."""
    root = Path(checkpoint_dir)
    actor, meta = load_mappo_actor(root)
    critic = MAPPOCriticNet(
        state_dim=meta.state_dim,
        obs_dim=meta.obs_dim,
        hidden_dim=meta.config.critic_hidden_dim,
    )
    critic_state = torch.load(root / "mappo_critic.pt", map_location="cpu", weights_only=True)
    critic.load_state_dict(critic_state)
    critic.eval()
    return TrainedMAPPOBundle(actor=actor, critic=critic, metadata=meta)

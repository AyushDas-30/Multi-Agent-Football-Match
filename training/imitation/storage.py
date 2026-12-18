"""Checkpoint serialization, metadata manifests, and policy model cards (§24.2, §24.4)."""

from __future__ import annotations

from pathlib import Path

import torch

from training.imitation.features import (
    ON_BALL_ACTION_CLASSES,
    PASS_DIRECTION_CLASSES,
    RISK_CLASSES,
)
from training.imitation.model import ActionImitationNet
from training.imitation.schemas import ImitationArtifactMetadata
from training.imitation.trainer import TrainedImitationBundle


def _format_model_card(meta: ImitationArtifactMetadata) -> str:
    test_block = "Not evaluated"
    if meta.test_metrics is not None:
        tm = meta.test_metrics
        test_block = (
            f"- Samples: {tm.sample_count}\n"
            f"- Action Accuracy: {tm.action_accuracy:.4f} | Macro-F1: {tm.action_macro_f1:.4f}\n"
            f"- Action NLL: {tm.action_nll:.4f} | ECE: {tm.action_ece:.4f}\n"
            f"- Global Distribution JSD: {tm.action_distribution_jsd:.4f}\n"
            f"- Mean Per-Player JSD: {f'{tm.per_player_jsd_mean:.4f}' if tm.per_player_jsd_mean is not None else 'n/a'}\n"
            f"- Conditioning Delta NLL (with z_i vs neutral): {f'{tm.conditioning_ablation_delta_nll:+.4f}' if tm.conditioning_ablation_delta_nll is not None else 'n/a'}\n"
            f"- Empirical vs Predicted Action Shares:\n"
            + "\n".join(
                f"  - `{k}`: empirical={tm.empirical_action_distribution.get(k, 0.0):.4f}, "
                f"predicted={tm.predicted_action_distribution.get(k, 0.0):.4f}"
                for k in meta.action_labels
            )
        )
    limitations = "\n".join(f"- {item}" for item in meta.source_references.known_coverage_limitations)
    return (
        f"# Model Card: `{meta.model_version}`\n\n"
        f"- **Competition / Season**: {meta.source_references.competition} ({meta.source_references.season})\n"
        f"- **Provider**: `{meta.source_references.provider}` (`{meta.source_references.data_version}`)\n"
        f"- **Synthetic Test Fixture**: {meta.source_references.is_synthetic_test_fixture}\n"
        f"- **Feature Schema**: `{meta.feature_schema_version}` ({len(meta.feature_names)} dims)\n"
        f"- **Behaviour Mode**: `{meta.behaviour_mode}` | Best Epoch: {meta.best_epoch}\n"
        f"- **Train Match IDs**: {', '.join(meta.train_match_ids) or 'none'}\n"
        f"- **Validation Match IDs**: {', '.join(meta.val_match_ids) or 'none'}\n"
        f"- **Test Match IDs**: {', '.join(meta.test_match_ids) or 'none'}\n\n"
        f"## Validation Metrics\n"
        f"- Samples: {meta.val_metrics.sample_count} | Acc: {meta.val_metrics.action_accuracy:.4f} | "
        f"NLL: {meta.val_metrics.action_nll:.4f} | JSD: {meta.val_metrics.action_distribution_jsd:.4f}\n\n"
        f"## Held-Out Test Metrics\n{test_block}\n\n"
        f"## Coverage Limitations (§6.3)\n{limitations or '- None noted'}\n"
    )


def save_imitation_checkpoint(
    bundle: TrainedImitationBundle,
    output_dir: str | Path,
) -> Path:
    """Persist PyTorch weights, JSON reproducibility metadata, and Markdown model card."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "imitation_model.pt"
    meta_path = out / "imitation_metadata.json"
    card_path = out / "model_card.md"

    torch.save(bundle.model.state_dict(), weights_path)
    meta_path.write_text(bundle.metadata.model_dump_json(indent=2), encoding="utf-8")
    card_path.write_text(_format_model_card(bundle.metadata), encoding="utf-8")
    return weights_path


def load_imitation_checkpoint(checkpoint_dir: str | Path) -> TrainedImitationBundle:
    """Reload trained PyTorch imitation model and metadata cleanly in eval mode."""
    root = Path(checkpoint_dir)
    meta = ImitationArtifactMetadata.model_validate_json(
        (root / "imitation_metadata.json").read_text(encoding="utf-8")
    )
    model = ActionImitationNet(
        input_dim=len(meta.feature_names),
        hidden_dim=meta.config.hidden_dim,
        dropout=meta.config.dropout,
        num_actions=len(ON_BALL_ACTION_CLASSES),
        num_pass_dirs=len(PASS_DIRECTION_CLASSES),
        num_risks=len(RISK_CLASSES),
    )
    state = torch.load(root / "imitation_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return TrainedImitationBundle(model=model, metadata=meta)

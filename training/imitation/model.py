"""Shared parameter-conditioned PyTorch action imitation network (§11.3, §2.11)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict
import torch
from torch import nn

from simulation.coordinates import FiniteFloat
from training.imitation.features import (
    IMITATION_FEATURE_NAMES,
    ON_BALL_ACTION_CLASSES,
    PASS_DIRECTION_CLASSES,
    RISK_CLASSES,
)


class ImitationPrediction(BaseModel):
    """Calibrated single-step action, pass-direction, and risk probability distributions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_probs: dict[str, FiniteFloat]
    pass_dir_probs: dict[str, FiniteFloat]
    risk_probs: dict[str, FiniteFloat]


class ActionImitationNet(nn.Module):
    """Player-conditioned MLP predicting P(a_t | o_t, z_i) and auxiliary behavioural targets."""

    def __init__(
        self,
        input_dim: int = len(IMITATION_FEATURE_NAMES),
        hidden_dim: int = 64,
        dropout: float = 0.10,
        num_actions: int = len(ON_BALL_ACTION_CLASSES),
        num_pass_dirs: int = len(PASS_DIRECTION_CLASSES),
        num_risks: int = len(RISK_CLASSES),
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(hidden_dim, num_actions)
        self.pass_dir_head = nn.Linear(hidden_dim, num_pass_dirs)
        self.risk_head = nn.Linear(hidden_dim, num_risks)

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute unnormalized logits for action, pass direction, and risk heads."""
        hidden = self.trunk(features)
        return (
            self.action_head(hidden),
            self.pass_dir_head(hidden),
            self.risk_head(hidden),
        )


def predict_from_features(
    model: ActionImitationNet,
    feature_vector: np.ndarray,
) -> ImitationPrediction:
    """Run deterministic inference on one feature vector returning normalized probability maps."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        tensor = torch.as_tensor(feature_vector, dtype=torch.float32).unsqueeze(0)
        act_logits, dir_logits, risk_logits = model(tensor)
        act_p = torch.softmax(act_logits, dim=-1).squeeze(0).cpu().numpy()
        dir_p = torch.softmax(dir_logits, dim=-1).squeeze(0).cpu().numpy()
        risk_p = torch.softmax(risk_logits, dim=-1).squeeze(0).cpu().numpy()
    if was_training:
        model.train()
    return ImitationPrediction(
        action_probs={
            label.value: float(act_p[idx]) for idx, label in enumerate(ON_BALL_ACTION_CLASSES)
        },
        pass_dir_probs={
            label.value: float(dir_p[idx]) for idx, label in enumerate(PASS_DIRECTION_CLASSES)
        },
        risk_probs={
            label.value: float(risk_p[idx]) for idx, label in enumerate(RISK_CLASSES)
        },
    )

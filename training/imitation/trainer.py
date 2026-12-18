"""Seeded PyTorch training, calibration metrics, and distribution evaluation (§11.3, §18)."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from player_model.behaviour.schemas import BehaviouralDataset
from player_model.behaviour.splits import BehaviouralSplitResult
from player_model.embeddings.conditioning import extract_conditioning_vector
from player_model.profiles.schemas import PlayerProfile
from training.imitation.features import (
    FEATURE_SCHEMA_VERSION,
    IMITATION_FEATURE_NAMES,
    ON_BALL_ACTION_CLASSES,
    PASS_DIRECTION_CLASSES,
    RISK_CLASSES,
    encode_example_features,
)
from training.imitation.model import ActionImitationNet
from training.imitation.schemas import (
    ImitationArtifactMetadata,
    ImitationEvalMetrics,
    ImitationTrainingConfig,
)

_ACTION_INDEX = {label: idx for idx, label in enumerate(ON_BALL_ACTION_CLASSES)}
_PASS_DIR_INDEX = {label: idx for idx, label in enumerate(PASS_DIRECTION_CLASSES)}
_RISK_INDEX = {label: idx for idx, label in enumerate(RISK_CLASSES)}


@dataclass(frozen=True)
class ImitationTensorBatch:
    """Vectorized tensor representation for one dataset split."""

    features: np.ndarray
    action_targets: np.ndarray
    pass_dir_targets: np.ndarray
    risk_targets: np.ndarray
    player_ids: tuple[str, ...]
    behaviour_mode: str
    profile_version: str


@dataclass
class TrainedImitationBundle:
    """Trained PyTorch model together with reproducibility metadata and metrics."""

    model: ActionImitationNet
    metadata: ImitationArtifactMetadata


def build_imitation_tensors(
    dataset: BehaviouralDataset,
    *,
    conditioning_source: BehaviouralDataset | None = None,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    include_behaviour: bool = True,
) -> ImitationTensorBatch:
    """Encode on-ball examples into tensors using strictly train-safe conditioning lookups."""
    beh_lookup = conditioning_source if conditioning_source is not None else dataset
    feats: list[np.ndarray] = []
    act_y: list[int] = []
    dir_y: list[int] = []
    risk_y: list[int] = []
    pids: list[str] = []
    modes: set[str] = set()
    prof_versions: set[str] = set()

    for ex in dataset.examples:
        act_idx = _ACTION_INDEX.get(ex.coarse_decision)
        if act_idx is None:
            continue
        stat_prof = stat_profiles.get(ex.player_id) if stat_profiles is not None else None
        beh_prof = beh_lookup.get_player_behaviour(ex.player_id, team_id=ex.team_id)
        cond = extract_conditioning_vector(
            stat_prof,
            ex.canonical_role,
            behaviour_profile=beh_prof,
            include_behaviour=include_behaviour,
        )
        modes.add(cond.behaviour_mode)
        prof_versions.add(cond.profile_version)
        feats.append(encode_example_features(ex, cond))
        act_y.append(act_idx)
        dir_y.append(_PASS_DIR_INDEX.get(ex.pass_direction_bin, -1) if ex.pass_direction_bin else -1)
        risk_y.append(_RISK_INDEX[ex.risk_tier])
        pids.append(ex.player_id)

    n_feat = len(IMITATION_FEATURE_NAMES)
    x_arr = np.stack(feats, axis=0) if feats else np.zeros((0, n_feat), dtype=np.float32)
    return ImitationTensorBatch(
        features=x_arr,
        action_targets=np.asarray(act_y, dtype=np.int64),
        pass_dir_targets=np.asarray(dir_y, dtype=np.int64),
        risk_targets=np.asarray(risk_y, dtype=np.int64),
        player_ids=tuple(pids),
        behaviour_mode=(next(iter(modes)) if len(modes) == 1 else ("mixed" if modes else "none")),
        profile_version=(next(iter(prof_versions)) if len(prof_versions) == 1 else ("mixed" if prof_versions else "none")),
    )


def _compute_class_weights(targets: np.ndarray, strategy: str) -> torch.Tensor:
    counts = np.bincount(targets, minlength=len(ON_BALL_ACTION_CLASSES)).astype(np.float64)
    if strategy == "none":
        return torch.ones(len(ON_BALL_ACTION_CLASSES), dtype=torch.float32)
    raw = np.ones_like(counts)
    nonzero = counts > 0
    if strategy == "inverse_sqrt":
        raw[nonzero] = 1.0 / np.sqrt(counts[nonzero])
    elif strategy == "balanced":
        raw[nonzero] = 1.0 / counts[nonzero]
    else:
        raise ValueError(f"Unsupported class_weighting: {strategy!r}")
    mean_val = float(raw[nonzero].mean()) if nonzero.any() else 1.0
    normalized = raw / max(1e-9, mean_val)
    return torch.as_tensor(normalized, dtype=torch.float32)


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute bounded base-2 Jensen-Shannon divergence in [0.0, 1.0]."""
    eps = 1e-12
    p_norm = np.clip(p.astype(np.float64), eps, None)
    q_norm = np.clip(q.astype(np.float64), eps, None)
    p_norm /= p_norm.sum()
    q_norm /= q_norm.sum()
    m = 0.5 * (p_norm + q_norm)
    kl_pm = float(np.sum(p_norm * np.log2(p_norm / m)))
    kl_qm = float(np.sum(q_norm * np.log2(q_norm / m)))
    return max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm)))


def _compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s: list[float] = []
    for cls_idx in range(num_classes):
        tp = int(np.sum((y_true == cls_idx) & (y_pred == cls_idx)))
        fp = int(np.sum((y_true != cls_idx) & (y_pred == cls_idx)))
        fn = int(np.sum((y_true == cls_idx) & (y_pred != cls_idx)))
        if tp + fp + fn == 0:
            continue
        denom = (2 * tp) + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(f1s)) if f1s else 0.0


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)
    ece = 0.0
    n_total = len(y_true)
    for bin_idx in range(n_bins):
        low = bin_idx / n_bins
        high = (bin_idx + 1) / n_bins
        mask = (conf >= low) & (conf <= high if bin_idx == n_bins - 1 else conf < high)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n_total) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return max(0.0, min(1.0, ece))


def _compute_per_player_jsd(
    y_true: np.ndarray,
    act_probs: np.ndarray,
    player_ids: tuple[str, ...],
    min_player_examples: int,
) -> float | None:
    player_jsds: list[float] = []
    for pid in sorted(set(player_ids)):
        idx = [i for i, p in enumerate(player_ids) if p == pid]
        if len(idx) < min_player_examples:
            continue
        p_emp = np.bincount(y_true[idx], minlength=len(ON_BALL_ACTION_CLASSES)).astype(np.float64)
        p_emp /= float(len(idx))
        p_pred = act_probs[idx].mean(axis=0).astype(np.float64)
        player_jsds.append(jensen_shannon_divergence(p_emp, p_pred))
    return (float(sum(player_jsds) / len(player_jsds)) if player_jsds else None)


def evaluate_imitation_model(
    model: ActionImitationNet,
    batch: ImitationTensorBatch,
    *,
    min_player_examples: int = 8,
) -> ImitationEvalMetrics:
    """Compute held-out prediction, calibration, and distribution JSD metrics."""
    n = len(batch.action_targets)
    if n == 0:
        empty_dist = {label.value: 0.0 for label in ON_BALL_ACTION_CLASSES}
        return ImitationEvalMetrics(
            sample_count=0,
            action_accuracy=0.0,
            action_macro_f1=0.0,
            action_nll=0.0,
            action_brier_score=0.0,
            action_ece=0.0,
            pass_dir_accuracy=None,
            risk_accuracy=0.0,
            empirical_action_distribution=empty_dist,
            predicted_action_distribution=empty_dist,
            action_distribution_jsd=0.0,
            per_player_jsd_mean=None,
            conditioning_ablation_delta_nll=None,
        )

    was_training = model.training
    model.eval()
    with torch.no_grad():
        x_t = torch.as_tensor(batch.features, dtype=torch.float32)
        y_act = torch.as_tensor(batch.action_targets, dtype=torch.long)
        act_logits, dir_logits, risk_logits = model(x_t)
        nll = float(F.cross_entropy(act_logits, y_act).item())
        act_probs = torch.softmax(act_logits, dim=-1).cpu().numpy()
        dir_preds = dir_logits.argmax(dim=-1).cpu().numpy()
        risk_preds = risk_logits.argmax(dim=-1).cpu().numpy()

        # Conditioning ablation: compare against replacing 20 conditioning features with neutral 0.5.
        z_offset = len(IMITATION_FEATURE_NAMES) - 20
        x_neutral = x_t.clone()
        x_neutral[:, z_offset:] = 0.5
        neutral_logits, _, _ = model(x_neutral)
        neutral_nll = float(F.cross_entropy(neutral_logits, y_act).item())
    if was_training:
        model.train()

    y_true = batch.action_targets
    act_preds = act_probs.argmax(axis=1)
    accuracy = float(np.mean(act_preds == y_true))
    macro_f1 = _compute_macro_f1(y_true, act_preds, len(ON_BALL_ACTION_CLASSES))
    one_hot = np.eye(len(ON_BALL_ACTION_CLASSES), dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((act_probs - one_hot) ** 2, axis=1)))
    ece = _compute_ece(act_probs, y_true)

    pass_mask = batch.pass_dir_targets >= 0
    pass_acc = (
        float(np.mean(dir_preds[pass_mask] == batch.pass_dir_targets[pass_mask]))
        if pass_mask.any()
        else None
    )
    risk_acc = float(np.mean(risk_preds == batch.risk_targets))

    emp_counts = np.bincount(y_true, minlength=len(ON_BALL_ACTION_CLASSES)).astype(np.float64)
    emp_dist = emp_counts / float(n)
    pred_dist = act_probs.mean(axis=0).astype(np.float64)
    global_jsd = jensen_shannon_divergence(emp_dist, pred_dist)
    per_player_mean = _compute_per_player_jsd(
        y_true, act_probs, batch.player_ids, min_player_examples
    )
    emp_dict = {label.value: float(emp_dist[idx]) for idx, label in enumerate(ON_BALL_ACTION_CLASSES)}
    pred_dict = {label.value: float(pred_dist[idx]) for idx, label in enumerate(ON_BALL_ACTION_CLASSES)}

    return ImitationEvalMetrics(
        sample_count=n,
        action_accuracy=accuracy,
        action_macro_f1=macro_f1,
        action_nll=max(0.0, nll),
        action_brier_score=max(0.0, brier),
        action_ece=ece,
        pass_dir_accuracy=pass_acc,
        risk_accuracy=risk_acc,
        empirical_action_distribution=emp_dict,
        predicted_action_distribution=pred_dict,
        action_distribution_jsd=global_jsd,
        per_player_jsd_mean=per_player_mean,
        conditioning_ablation_delta_nll=float(nll - neutral_nll),
    )


def _compute_batch_loss(
    model: ActionImitationNet,
    x_b: torch.Tensor,
    y_act_b: torch.Tensor,
    y_dir_b: torch.Tensor,
    y_risk_b: torch.Tensor,
    action_weights: torch.Tensor,
    config: ImitationTrainingConfig,
) -> torch.Tensor:
    act_logits, dir_logits, risk_logits = model(x_b)
    loss = F.cross_entropy(act_logits, y_act_b, weight=action_weights)
    dir_mask = y_dir_b >= 0
    if dir_mask.any() and config.pass_dir_loss_weight > 0.0:
        loss = loss + config.pass_dir_loss_weight * F.cross_entropy(
            dir_logits[dir_mask], y_dir_b[dir_mask]
        )
    if config.risk_loss_weight > 0.0:
        loss = loss + config.risk_loss_weight * F.cross_entropy(risk_logits, y_risk_b)
    return loss


def train_imitation_model(
    split_result: BehaviouralSplitResult,
    *,
    config: ImitationTrainingConfig | None = None,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
) -> TrainedImitationBundle:
    """Train shared player-conditioned imitation network strictly on train split (§2.8, §11.3)."""
    cfg = config or ImitationTrainingConfig()
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    train_data = build_imitation_tensors(
        split_result.train,
        conditioning_source=split_result.train,
        stat_profiles=stat_profiles,
        include_behaviour=cfg.include_behaviour_conditioning,
    )
    if len(train_data.action_targets) == 0:
        raise ValueError("Training split contains zero valid on-ball behavioural examples.")

    val_data = build_imitation_tensors(
        split_result.validation,
        conditioning_source=split_result.train,
        stat_profiles=stat_profiles,
        include_behaviour=cfg.include_behaviour_conditioning,
    )
    test_data = build_imitation_tensors(
        split_result.test,
        conditioning_source=split_result.train,
        stat_profiles=stat_profiles,
        include_behaviour=cfg.include_behaviour_conditioning,
    )

    model = ActionImitationNet(hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    class_weights = _compute_class_weights(train_data.action_targets, cfg.class_weighting)

    x_train = torch.as_tensor(train_data.features, dtype=torch.float32)
    y_act_t = torch.as_tensor(train_data.action_targets, dtype=torch.long)
    y_dir_t = torch.as_tensor(train_data.pass_dir_targets, dtype=torch.long)
    y_risk_t = torch.as_tensor(train_data.risk_targets, dtype=torch.long)

    best_state = copy.deepcopy(model.state_dict())
    best_score = math.inf
    best_epoch = 1
    eval_target = val_data if len(val_data.action_targets) > 0 else train_data

    n_train = len(train_data.action_targets)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, cfg.batch_size):
            batch_idx = perm[start : start + cfg.batch_size]
            optimizer.zero_grad()
            loss = _compute_batch_loss(
                model,
                x_train[batch_idx],
                y_act_t[batch_idx],
                y_dir_t[batch_idx],
                y_risk_t[batch_idx],
                class_weights,
                cfg,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        metrics = evaluate_imitation_model(
            model, eval_target, min_player_examples=cfg.min_player_eval_examples
        )
        if metrics.action_nll < best_score:
            best_score = metrics.action_nll
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    train_metrics = evaluate_imitation_model(
        model, train_data, min_player_examples=cfg.min_player_eval_examples
    )
    val_metrics = evaluate_imitation_model(
        model, val_data, min_player_examples=cfg.min_player_eval_examples
    )
    test_metrics = (
        evaluate_imitation_model(
            model, test_data, min_player_examples=cfg.min_player_eval_examples
        )
        if len(test_data.action_targets) > 0
        else None
    )

    metadata = ImitationArtifactMetadata(
        model_version=cfg.model_version,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        feature_names=IMITATION_FEATURE_NAMES,
        action_labels=tuple(c.value for c in ON_BALL_ACTION_CLASSES),
        pass_direction_labels=tuple(c.value for c in PASS_DIRECTION_CLASSES),
        risk_labels=tuple(c.value for c in RISK_CLASSES),
        config=cfg,
        behaviour_mode=train_data.behaviour_mode,
        transformation_version=split_result.train.transformation_version,
        profile_version=train_data.profile_version,
        train_match_ids=split_result.train.match_ids,
        val_match_ids=split_result.validation.match_ids,
        test_match_ids=split_result.test.match_ids,
        best_epoch=best_epoch,
        source_references=split_result.train.source_references,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
    return TrainedImitationBundle(model=model, metadata=metadata)

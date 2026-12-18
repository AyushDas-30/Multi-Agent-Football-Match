"""Calibrated logistic Expected Goals (xG) estimator and xA attribution (§15.1)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from analytics.xg.schemas import ShotFeatures, ShotXGResult, XGModelMetadata
from simulation.coordinates import Position2D, distance_2d
from simulation.pitch import Pitch

_DEFAULT_COEFFICIENTS: dict[str, float] = {
    "distance_m": -0.135,
    "goal_angle_rad": 1.85,
    "is_open_play": -0.25,
    "is_header": -0.65,
    "under_pressure": -0.45,
    "gk_close_bonus": 0.40,
}
_DEFAULT_INTERCEPT = -1.65


def _sigmoid(logit: float) -> float:
    clamped = max(-20.0, min(20.0, logit))
    return 1.0 / (1.0 + math.exp(-clamped))


def compute_shot_angle_rad(shot_pos: Position2D, goal_x_m: float, pitch: Pitch) -> float:
    """Compute visible horizontal goal mouth opening angle in radians."""
    half_width = pitch.config.goal_width_m / 2.0
    center_y = pitch.width_m / 2.0
    dx = goal_x_m - shot_pos.x
    v1x, v1y = dx, (center_y - half_width) - shot_pos.y
    v2x, v2y = dx, (center_y + half_width) - shot_pos.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return math.pi
    cos_val = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return float(math.acos(cos_val))


def extract_shot_features(
    shot_pos: Position2D,
    attacks_positive_x: bool,
    pitch: Pitch,
    *,
    shot_type: str = "standard",
    body_part: str | None = None,
    under_pressure: bool = False,
    gk_pos: Position2D | None = None,
    assist_type: str = "open_play",
) -> ShotFeatures:
    """Extract canonical geometry and context features for one shot."""
    goal_x = pitch.length_m if attacks_positive_x else 0.0
    goal_center = Position2D(x=goal_x, y=pitch.width_m / 2.0)
    dist = distance_2d(shot_pos, goal_center)
    angle = compute_shot_angle_rad(shot_pos, goal_x, pitch)
    gk_dist = distance_2d(shot_pos, gk_pos) if gk_pos is not None else None
    is_header = (body_part or "").lower() == "head"
    is_open_play = shot_type.lower() not in {"penalty", "free_kick"}
    return ShotFeatures(
        distance_m=dist,
        goal_angle_rad=angle,
        is_open_play=is_open_play,
        is_header=is_header,
        under_pressure=under_pressure,
        gk_distance_m=gk_dist,
        assist_type=assist_type,
    )


def _feature_vector(features: ShotFeatures) -> np.ndarray:
    gk_close = 1.0 if (features.gk_distance_m is not None and features.gk_distance_m > 12.0) else 0.0
    return np.array(
        [
            features.distance_m,
            features.goal_angle_rad,
            1.0 if features.is_open_play else 0.0,
            1.0 if features.is_header else 0.0,
            1.0 if features.under_pressure else 0.0,
            gk_close,
        ],
        dtype=np.float64,
    )


class LogisticXGModel:
    """Documented L2-regularized logistic xG model supporting calibration from real shot data."""

    def __init__(self, metadata: XGModelMetadata | None = None) -> None:
        self.metadata = metadata or XGModelMetadata(
            model_version="logistic_xg_prior_v1",
            source="physics_prior_logistic",
            sample_count=0,
            goal_rate=0.11,
            brier_score=None,
            mean_predicted_xg=None,
            l2_penalty=0.5,
            intercept=_DEFAULT_INTERCEPT,
            coefficients=dict(_DEFAULT_COEFFICIENTS),
        )
        self._keys = (
            "distance_m",
            "goal_angle_rad",
            "is_open_play",
            "is_header",
            "under_pressure",
            "gk_close_bonus",
        )
        self._weights = np.array([self.metadata.coefficients[k] for k in self._keys], dtype=np.float64)

    def predict(self, features: ShotFeatures) -> ShotXGResult:
        """Predict calibrated goal probability in (0, 1) from structured shot features."""
        logit = self.metadata.intercept + float(np.dot(self._weights, _feature_vector(features)))
        prob = max(0.005, min(0.96, _sigmoid(logit)))
        return ShotXGResult(xg=prob, features=features, model_version=self.metadata.model_version)

    @classmethod
    def fit(
        cls,
        examples: Sequence[tuple[ShotFeatures, int]],
        *,
        l2_penalty: float = 0.5,
        source: str = "statsbomb_open_data",
        model_version: str = "logistic_xg_calibrated_v1",
    ) -> "LogisticXGModel":
        """Fit L2-regularized logistic xG parameters via BFGS when enough labeled shots exist."""
        if len(examples) < 12:
            return cls()
        x_mat = np.vstack([_feature_vector(feat) for feat, _ in examples])
        y_vec = np.array([float(label) for _, label in examples], dtype=np.float64)
        init_params = np.array(
            [_DEFAULT_INTERCEPT] + [_DEFAULT_COEFFICIENTS[k] for k in _DEFAULT_COEFFICIENTS],
            dtype=np.float64,
        )

        def _nll(params: np.ndarray) -> float:
            intercept, w = params[0], params[1:]
            logits = np.clip(intercept + x_mat @ w, -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            eps = 1e-7
            bce = -np.mean(y_vec * np.log(probs + eps) + (1.0 - y_vec) * np.log(1.0 - probs + eps))
            reg = 0.5 * l2_penalty * float(np.dot(w - init_params[1:], w - init_params[1:])) / len(examples)
            return float(bce + reg)

        res = minimize(_nll, init_params, method="BFGS")
        best = res.x if res.success else init_params
        intercept, weights = float(best[0]), best[1:]
        preds = np.array([_sigmoid(intercept + float(np.dot(weights, row))) for row in x_mat])
        brier = float(np.mean((preds - y_vec) ** 2))
        keys = tuple(_DEFAULT_COEFFICIENTS.keys())
        meta = XGModelMetadata(
            model_version=model_version,
            source=source,
            sample_count=len(examples),
            goal_rate=float(np.mean(y_vec)),
            brier_score=round(brier, 4),
            mean_predicted_xg=round(float(np.mean(preds)), 4),
            l2_penalty=l2_penalty,
            intercept=round(intercept, 4),
            coefficients={k: round(float(weights[i]), 4) for i, k in enumerate(keys)},
        )
        return cls(metadata=meta)


def load_or_fit_default_xg_model(
    dataset_bundle_path: str | Path = "data/processed/statsbomb_9_281/dataset_bundle.json.gz",
    pitch: Pitch | None = None,
) -> LogisticXGModel:
    """Calibrate LogisticXGModel from processed StatsBomb shots when available, else prior."""
    path = Path(dataset_bundle_path)
    if not path.exists():
        return LogisticXGModel()
    try:
        from player_model.ingestion.storage import load_ingested_dataset

        bundle = load_ingested_dataset(path)
    except Exception:
        return LogisticXGModel()

    active_pitch = pitch or Pitch()
    examples: list[tuple[ShotFeatures, int]] = []
    for ev in bundle.events:
        if ev.event_type.lower() != "shot" or ev.start_x_m is None or ev.start_y_m is None:
            continue
        is_goal = 1 if (ev.shot_outcome or ev.outcome or "").lower() == "goal" else 0
        feat = extract_shot_features(
            Position2D(x=ev.start_x_m, y=ev.start_y_m),
            attacks_positive_x=True,
            pitch=active_pitch,
            shot_type=ev.pass_type or "standard",
            body_part=ev.body_part,
            under_pressure=ev.under_pressure,
        )
        examples.append((feat, is_goal))
    return LogisticXGModel.fit(
        examples,
        source=f"{bundle.provenance.provider}:{bundle.provenance.competition}_{bundle.provenance.season}",
    )

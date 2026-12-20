"""Calibrated logistic Expected Goals (xG) estimator, artifact IO, and model card (§15.1, Backlog item 5)."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from analytics.xg.schemas import ShotFeatures, ShotXGResult, XGModelMetadata
from simulation.coordinates import Position2D, distance_2d
from simulation.pitch import Pitch

DEFAULT_XG_ARTIFACT_PATH = Path("models/xg/logistic_xg_v1.json")
DEFAULT_XG_MODEL_CARD_PATH = Path("models/xg/model_card.md")

XG_FEATURE_DEFINITIONS: dict[str, str] = {
    "distance_m": "Euclidean distance from shot coordinates to center of target goal mouth (metres).",
    "goal_angle_rad": "Visible horizontal opening angle between the two goalposts from shot position (radians).",
    "is_open_play": "1.0 if shot occurs in open play; 0.0 for penalty or direct free kick.",
    "is_header": "1.0 if body_part is head; 0.0 otherwise.",
    "under_pressure": "1.0 if shot is taken under defender pressure; 0.0 otherwise.",
    "gk_close_bonus": "1.0 if goalkeeper distance exceeds 12 m (exposed goal heuristic); 0.0 otherwise.",
}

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


def _compute_calibration_bins(
    preds: np.ndarray, labels: np.ndarray, edges: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.60, 1.01)
) -> tuple[dict[str, float | int], ...]:
    bins: list[dict[str, float | int]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (preds >= lo) & (preds < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bins.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(min(1.0, hi), 2),
                "count": count,
                "mean_predicted_xg": round(float(np.mean(preds[mask])), 4),
                "observed_goal_rate": round(float(np.mean(labels[mask])), 4),
            }
        )
    return tuple(bins)


def format_xg_model_card(meta: XGModelMetadata) -> str:
    """Render a Markdown model card documenting training scope, features, and calibration."""
    seasons = ", ".join(meta.training_seasons) if meta.training_seasons else "none (prior)"
    lines = [
        f"# xG Model Card — `{meta.model_version}`",
        "",
        f"- **Source**: `{meta.source}`",
        f"- **Training seasons**: {seasons}",
        f"- **Data cutoff**: `{meta.data_cutoff or 'unspecified'}`",
        f"- **Sample count**: `{meta.sample_count}`",
        f"- **Observed goal rate**: `{meta.goal_rate:.4f}`",
        f"- **Mean predicted xG**: `{meta.mean_predicted_xg}`",
        f"- **Brier score**: `{meta.brier_score}`",
        f"- **Log loss**: `{meta.log_loss}`",
        f"- **L2 penalty**: `{meta.l2_penalty}`",
        f"- **Intercept**: `{meta.intercept}`",
        f"- **Artifact SHA-256**: `{meta.artifact_sha256 or 'computed-on-save'}`",
        "",
        "## Feature Definitions",
        "",
        "| Feature | Coefficient | Definition |",
        "|---|---:|---|",
    ]
    defs = meta.feature_definitions or XG_FEATURE_DEFINITIONS
    for name, coef in meta.coefficients.items():
        lines.append(f"| `{name}` | `{coef}` | {defs.get(name, '')} |")

    if meta.calibration_bins:
        lines.extend(
            [
                "",
                "## Reliability Calibration Bins",
                "",
                "| Bin Range | Shots | Mean Predicted xG | Observed Goal Rate |",
                "|---|---:|---:|---:|",
            ]
        )
        for item in meta.calibration_bins:
            lines.append(
                f"| `{item['bin_low']:.2f}–{item['bin_high']:.2f}` | `{item['count']}` "
                f"| `{item['mean_predicted_xg']:.4f}` | `{item['observed_goal_rate']:.4f}` |"
            )
    lines.append("")
    return "\n".join(lines)


class LogisticXGModel:
    """Documented L2-regularized logistic xG model supporting offline versioned artifacts."""

    def __init__(self, metadata: XGModelMetadata | None = None) -> None:
        self.metadata = metadata or XGModelMetadata(
            model_version="logistic_xg_prior_v1",
            source="physics_prior_logistic",
            sample_count=0,
            goal_rate=0.11,
            brier_score=None,
            log_loss=None,
            mean_predicted_xg=None,
            l2_penalty=0.5,
            feature_definitions=dict(XG_FEATURE_DEFINITIONS),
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

    def save(
        self,
        artifact_path: str | Path = DEFAULT_XG_ARTIFACT_PATH,
        model_card_path: str | Path | None = None,
    ) -> tuple[Path, Path | None]:
        """Persist model metadata/weights atomically and optionally write a Markdown model card."""
        target = Path(artifact_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        unsigned_payload = self.metadata.model_copy(update={"artifact_sha256": None}).model_dump_json(indent=2)
        digest = hashlib.sha256(unsigned_payload.encode("utf-8")).hexdigest()
        signed_meta = self.metadata.model_copy(update={"artifact_sha256": digest})
        self.metadata = signed_meta

        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(signed_meta.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, target)

        card_out: Path | None = None
        if model_card_path is not None:
            card_out = Path(model_card_path)
            card_out.parent.mkdir(parents=True, exist_ok=True)
            card_tmp = card_out.with_suffix(card_out.suffix + ".tmp")
            card_tmp.write_text(format_xg_model_card(signed_meta), encoding="utf-8")
            os.replace(card_tmp, card_out)
        return target, card_out

    @classmethod
    def load(cls, artifact_path: str | Path = DEFAULT_XG_ARTIFACT_PATH) -> LogisticXGModel:
        """Load a saved versioned xG artifact without retraining."""
        source = Path(artifact_path)
        meta = XGModelMetadata.model_validate_json(source.read_text(encoding="utf-8"))
        return cls(metadata=meta)

    @classmethod
    def fit(
        cls,
        examples: Sequence[tuple[ShotFeatures, int]],
        *,
        l2_penalty: float = 0.5,
        source: str = "statsbomb_open_data",
        model_version: str = "logistic_xg_calibrated_v1",
        training_seasons: Sequence[str] = (),
        data_cutoff: str | None = None,
    ) -> LogisticXGModel:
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
        eps = 1e-7
        brier = float(np.mean((preds - y_vec) ** 2))
        log_loss = float(-np.mean(y_vec * np.log(preds + eps) + (1.0 - y_vec) * np.log(1.0 - preds + eps)))
        keys = tuple(_DEFAULT_COEFFICIENTS.keys())
        meta = XGModelMetadata(
            model_version=model_version,
            source=source,
            sample_count=len(examples),
            goal_rate=float(np.mean(y_vec)),
            brier_score=round(brier, 4),
            log_loss=round(log_loss, 4),
            mean_predicted_xg=round(float(np.mean(preds)), 4),
            l2_penalty=l2_penalty,
            training_seasons=tuple(training_seasons),
            data_cutoff=data_cutoff,
            feature_definitions=dict(XG_FEATURE_DEFINITIONS),
            calibration_bins=_compute_calibration_bins(preds, y_vec),
            intercept=round(intercept, 4),
            coefficients={k: round(float(weights[i]), 4) for i, k in enumerate(keys)},
        )
        return cls(metadata=meta)


def extract_shot_examples_from_bundle(bundle_path: str | Path, pitch: Pitch | None = None) -> tuple[list[tuple[ShotFeatures, int]], str, tuple[str, ...], str]:
    """Load processed StatsBomb shots for offline xG fitting with provenance metadata."""
    from player_model.ingestion.storage import load_ingested_dataset

    bundle = load_ingested_dataset(bundle_path)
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
    source = f"{bundle.provenance.provider}:{bundle.provenance.competition}_{bundle.provenance.season}"
    seasons = (f"{bundle.provenance.competition} {bundle.provenance.season}",)
    return examples, source, seasons, bundle.provenance.retrieval_date


def load_or_fit_default_xg_model(
    dataset_bundle_path: str | Path = "data/processed/statsbomb_9_281/dataset_bundle.json.gz",
    pitch: Pitch | None = None,
    *,
    artifact_path: str | Path = DEFAULT_XG_ARTIFACT_PATH,
) -> LogisticXGModel:
    """Load pre-fitted versioned xG artifact when available; fit only as fallback."""
    art_path = Path(artifact_path)
    if art_path.is_file():
        return LogisticXGModel.load(art_path)
    bundle_path = Path(dataset_bundle_path)
    if not bundle_path.exists():
        return LogisticXGModel()
    try:
        examples, source, seasons, cutoff = extract_shot_examples_from_bundle(bundle_path, pitch=pitch)
    except Exception:
        return LogisticXGModel()
    return LogisticXGModel.fit(
        examples,
        source=source,
        training_seasons=seasons,
        data_cutoff=cutoff,
    )

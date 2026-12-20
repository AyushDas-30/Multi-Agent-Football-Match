"""Step 43 evaluation: saved xG audit (Backlog item 5), E1-E8 criteria (item 6), native RL (item 8)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from analytics.xg.model import (
    DEFAULT_XG_ARTIFACT_PATH,
    LogisticXGModel,
    extract_shot_examples_from_bundle,
)


def evaluate_saved_xg_model(
    artifact_path: Path = DEFAULT_XG_ARTIFACT_PATH,
    bundle_path: Path = Path("data/processed/statsbomb_9_281/dataset_bundle.json.gz"),
) -> dict[str, Any]:
    """Evaluate the saved offline xG artifact without retraining or touching future data."""
    model = LogisticXGModel.load(artifact_path)
    out: dict[str, Any] = {
        "model_version": model.metadata.model_version,
        "artifact_sha256": model.metadata.artifact_sha256,
        "training_seasons": list(model.metadata.training_seasons),
        "data_cutoff": model.metadata.data_cutoff,
        "by_competition": {},
    }
    if not bundle_path.is_file():
        return out

    examples, source, seasons, cutoff = extract_shot_examples_from_bundle(bundle_path)
    preds = np.array([model.predict(feat).xg for feat, _ in examples], dtype=np.float64)
    labels = np.array([float(y) for _, y in examples], dtype=np.float64)
    eps = 1e-7
    brier = float(np.mean((preds - labels) ** 2))
    log_loss = float(-np.mean(labels * np.log(preds + eps) + (1.0 - labels) * np.log(1.0 - preds + eps)))
    unseen_flag = not any(s in model.metadata.training_seasons for s in seasons)
    out["by_competition"][source] = {
        "seasons": list(seasons),
        "data_cutoff": cutoff,
        "is_unseen_competition_season": unseen_flag,
        "shot_count": len(examples),
        "observed_goal_rate": round(float(np.mean(labels)), 4),
        "mean_predicted_xg": round(float(np.mean(preds)), 4),
        "brier_score": round(brier, 4),
        "log_loss": round(log_loss, 4),
        "calibration_note": (
            "In-sample check only (no separate unseen league bundle ingested locally yet)."
            if not unseen_flag
            else "Out-of-sample evaluation."
        ),
    }
    return out


def summarize_e1_to_e8_evidence(suite_path: Path = Path("experiments/results/e1_to_e8_suite.json")) -> dict[str, Any]:
    if not suite_path.is_file():
        return {"present": False, "note": "No e1_to_e8_suite.json found."}
    payload = json.loads(suite_path.read_text(encoding="utf-8"))
    experiments = payload.get("experiments", {})
    exp_ids = (
        sorted(experiments.keys())
        if isinstance(experiments, dict)
        else [o.get("experiment_id") for o in experiments]
    )
    return {
        "present": True,
        "generated_at": payload.get("generated_at"),
        "dataset_competition": payload.get("dataset_competition"),
        "dataset_season": payload.get("dataset_season"),
        "seeds": payload.get("seeds", []),
        "highest_verified_claim_level": payload.get("highest_verified_claim_level"),
        "experiment_count": len(exp_ids),
        "experiment_ids": exp_ids,
        "level_4_5_gaps": [
            "Only 1. Bundesliga 2023/24 (2 matches) ingested locally; multi-league unseen-club holdout requires additional league bundles.",
            "E1-E8 runs used compact research budgets; extended multi-seed GPU budgets remain open.",
        ],
    }


def check_native_rl_adapter_without_optional_extras() -> dict[str, Any]:
    """Backlog item 8: verify FootballMultiAgentEnv imports and initializes without [rl] extras."""
    from training.rollout.env import FootballMultiAgentEnv
    from training.rollout.schemas import MultiAgentEnvConfig

    has_gym = importlib.util.find_spec("gymnasium") is not None
    has_pz = importlib.util.find_spec("pettingzoo") is not None
    env = FootballMultiAgentEnv(MultiAgentEnvConfig(max_ticks=20, seed=43))
    obs, _ = env.reset(seed=43)
    return {
        "native_adapter_ok": len(obs) > 0,
        "agent_count": len(obs),
        "gymnasium_installed": has_gym,
        "pettingzoo_installed": has_pz,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step 43 AI, xG, and native RL audit.")
    parser.add_argument("--json-out", default="experiments/results/step43_ai_evaluation.json")
    args = parser.parse_args(argv)
    report = {
        "xg_evaluation": evaluate_saved_xg_model(),
        "e1_to_e8_evidence": summarize_e1_to_e8_evidence(),
        "native_rl_adapter": check_native_rl_adapter_without_optional_extras(),
    }
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Typed research experiment suite configurations and E1-E8 outcome contracts (§20.4)."""

from __future__ import annotations

from enum import Enum
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
import yaml

from simulation.coordinates import FiniteFloat
from training.evaluation.schemas import RealismThresholdConfig


class ExperimentId(str, Enum):
    """Canonical Section 20.4 research experiments E1-E8."""

    E1 = "E1"
    E2 = "E2"
    E3 = "E3"
    E4 = "E4"
    E5 = "E5"
    E6 = "E6"
    E7 = "E7"
    E8 = "E8"


class ExperimentSuiteConfig(BaseModel):
    """Frozen pre-test configuration controlling multi-seed E1-E8 experiment runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seeds: tuple[int, ...] = Field(default=(11, 22, 33), min_length=2)
    max_ticks_per_match: int = Field(default=320, ge=40)
    nominal_half_seconds: FiniteFloat = Field(default=30.0, gt=5.0)
    mappo_train_steps: int = Field(default=48, ge=4)
    mappo_rollout_steps: int = Field(default=16, ge=2)
    mappo_epochs: int = Field(default=2, ge=1)
    imitation_epochs: int = Field(default=16, ge=1)
    behaviour_dataset_path: str = "data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz"
    profiles_path: str = "data/profiles/statsbomb_9_281/profiles.json.gz"
    imitation_ckpt_dir: str = "experiments/results/imitation_statsbomb_9_281"
    results_dir: str = "experiments/results"
    reports_dir: str = "experiments/reports"
    thresholds: RealismThresholdConfig = Field(default_factory=RealismThresholdConfig)


class SingleExperimentOutcome(BaseModel):
    """Structured result record answering one §20.4 E1-E8 research question."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: ExperimentId
    title: str = Field(min_length=1)
    question: str = Field(min_length=1)
    arms: dict[str, dict[str, Any]]
    key_metrics: dict[str, float | int | bool | str | None]
    validity_all_passed: bool
    conclusion: str = Field(min_length=1)


class ResearchSuiteReport(BaseModel):
    """Aggregated E1-E8 research benchmark manifest with §25 claim gating."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generated_at: str = Field(min_length=1)
    dataset_competition: str = Field(min_length=1)
    dataset_season: str = Field(min_length=1)
    reference_match_ids: tuple[str, ...]
    seeds: tuple[int, ...]
    thresholds: RealismThresholdConfig
    experiments: dict[str, SingleExperimentOutcome]
    highest_verified_claim_level: str


def load_experiment_suite_config(config_path: str | Path) -> ExperimentSuiteConfig:
    """Load frozen ExperimentSuiteConfig from YAML or JSON."""
    path = Path(config_path)
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(raw)
    elif path.suffix.lower() in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw)
    else:
        raise ValueError(f"Unsupported config extension {path.suffix!r}; expected .yaml, .yml, or .json.")
    return ExperimentSuiteConfig.model_validate(payload)

"""Controlled E1-E8 research experiment runner, tracking, and reporting (§20.4)."""

from training.experiments.report import (
    format_research_report_markdown,
    save_research_report_markdown,
)
from training.experiments.runner import run_experiment_suite
from training.experiments.schemas import (
    ExperimentId,
    ExperimentSuiteConfig,
    ResearchSuiteReport,
    SingleExperimentOutcome,
    load_experiment_suite_config,
)
from training.experiments.tracker import log_experiment_run

__all__ = [
    "ExperimentId",
    "ExperimentSuiteConfig",
    "ResearchSuiteReport",
    "SingleExperimentOutcome",
    "format_research_report_markdown",
    "load_experiment_suite_config",
    "log_experiment_run",
    "run_experiment_suite",
    "save_research_report_markdown",
]

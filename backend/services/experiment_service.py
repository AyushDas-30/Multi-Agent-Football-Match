"""Experiment metadata and results service for FastAPI routes (§17.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.api.schemas.api_models import (
    ExperimentResultsResponse,
    ExperimentStartRequest,
    ExperimentStatusResponse,
)


class ExperimentService:
    """Serves persisted or triggered E1-E8 suite experiment statuses and results."""

    def __init__(
        self,
        results_dir: str | Path = "experiments/results",
        reports_dir: str | Path = "experiments/reports",
    ) -> None:
        self.results_dir = Path(results_dir)
        self.reports_dir = Path(reports_dir)
        self._registered: dict[str, ExperimentResultsResponse] = {}

    def _suite_file(self) -> Path:
        return self.results_dir / "e1_to_e8_suite.json"

    def _report_file(self) -> Path:
        return self.reports_dir / "research_experiments_report.md"

    def _resolve_disk_payload(self, experiment_id: str) -> tuple[dict[str, Any], str | None] | None:
        suite_path = self._suite_file()
        report_text = (
            self._report_file().read_text(encoding="utf-8") if self._report_file().exists() else None
        )
        run_file = self.results_dir / "runs" / f"{experiment_id.lower()}.json"
        if run_file.exists():
            return json.loads(run_file.read_text(encoding="utf-8")), report_text

        if not suite_path.exists():
            return None
        suite_data = json.loads(suite_path.read_text(encoding="utf-8"))
        if experiment_id in {"suite", "suite_e1_to_e8", "e1_to_e8_suite"}:
            return suite_data, report_text
        key = experiment_id.upper()
        experiments = suite_data.get("experiments", {})
        if key in experiments:
            return {**experiments[key], "generated_at": suite_data.get("generated_at")}, report_text
        return None

    def start_or_load(self, req: ExperimentStartRequest) -> ExperimentStatusResponse:
        """Load saved experiment results or mark a custom tracked run ready."""
        payload = self._resolve_disk_payload(req.experiment_id)
        if payload is not None:
            data, report_md = payload
            self._registered[req.experiment_id] = ExperimentResultsResponse(
                experiment_id=req.experiment_id,
                status="completed",
                results=data,
                report_markdown=report_md,
            )
            return ExperimentStatusResponse(
                experiment_id=req.experiment_id,
                status="completed",
                generated_at=data.get("generated_at"),
                dataset_competition=data.get("dataset_competition"),
                dataset_season=data.get("dataset_season"),
                highest_verified_claim_level=data.get("highest_verified_claim_level"),
                report_path=str(self._report_file()) if self._report_file().exists() else None,
            )

        if not req.use_saved_results:
            from training.experiments.runner import run_experiment_suite
            from training.experiments.schemas import load_experiment_suite_config

            cfg = load_experiment_suite_config(req.config_path)
            report = run_experiment_suite(cfg)
            dumped = json.loads(report.model_dump_json())
            self._registered[req.experiment_id] = ExperimentResultsResponse(
                experiment_id=req.experiment_id,
                status="completed",
                results=dumped,
                report_markdown=self._report_file().read_text(encoding="utf-8")
                if self._report_file().exists()
                else None,
            )
            return ExperimentStatusResponse(
                experiment_id=req.experiment_id,
                status="completed",
                generated_at=report.generated_at,
                dataset_competition=report.dataset_competition,
                dataset_season=report.dataset_season,
                highest_verified_claim_level=report.highest_verified_claim_level,
                report_path=str(self._report_file()) if self._report_file().exists() else None,
            )

        raise KeyError(f"Experiment {req.experiment_id!r} results not found under {self.results_dir}.")

    def list_experiments(self) -> tuple[ExperimentStatusResponse, ...]:
        """List saved suite/run experiment records and any registered runs."""
        ids: list[str] = list(self._registered.keys())
        suite_path = self._suite_file()
        if suite_path.exists():
            if "suite_e1_to_e8" not in ids:
                ids.append("suite_e1_to_e8")
            suite_data = json.loads(suite_path.read_text(encoding="utf-8"))
            for key in sorted(suite_data.get("experiments", {}).keys()):
                if key not in ids:
                    ids.append(key)
        runs_dir = self.results_dir / "runs"
        if runs_dir.exists():
            for path in sorted(runs_dir.glob("*.json")):
                stem = path.stem.upper()
                if stem not in ids and path.stem not in ids:
                    ids.append(path.stem)
        statuses = [self.get_status(eid) for eid in ids]
        return tuple(s for s in statuses if s is not None)

    def get_status(self, experiment_id: str) -> ExperimentStatusResponse | None:
        results = self.get_results(experiment_id)
        if results is None:
            return None
        data = results.results
        return ExperimentStatusResponse(
            experiment_id=experiment_id,
            status=results.status,
            generated_at=data.get("generated_at"),
            dataset_competition=data.get("dataset_competition"),
            dataset_season=data.get("dataset_season"),
            highest_verified_claim_level=data.get("highest_verified_claim_level"),
            report_path=str(self._report_file()) if self._report_file().exists() else None,
        )

    def get_results(self, experiment_id: str) -> ExperimentResultsResponse | None:
        if experiment_id in self._registered:
            return self._registered[experiment_id]
        resolved = self._resolve_disk_payload(experiment_id)
        if resolved is None:
            return None
        data, report_md = resolved
        return ExperimentResultsResponse(
            experiment_id=experiment_id,
            status="completed",
            results=data,
            report_markdown=report_md,
        )

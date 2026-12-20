"""Unit and integration tests for Step 21 research experiment suite E1-E8 (§20.4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from player_model.behaviour import build_behavioural_dataset, split_behaviour_by_matches
from player_model.behaviour.schemas import BehaviouralConfig
from player_model.profiles.generator import generate_player_profiles
from player_model.profiles.schemas import ProfileGenerationConfig
from tests.unit.test_behavioural_fidelity_evaluation import _make_eval_bundle
from training.evaluation import FidelityEvaluationConfig
from training.experiments import (
    ExperimentId,
    ExperimentSuiteConfig,
    ResearchSuiteReport,
    format_research_report_markdown,
    load_experiment_suite_config,
    run_experiment_suite,
    save_research_report_markdown,
)
from training.experiments.__main__ import main as experiments_cli_main
from training.imitation import ImitationTrainingConfig, train_imitation_model


def test_experiment_suite_config_and_controller_flag() -> None:
    yaml_cfg = load_experiment_suite_config("experiments/configs/research_suite.yaml")
    assert yaml_cfg.seeds == (11, 22, 33)
    assert yaml_cfg.thresholds.max_action_jsd == 0.30

    eval_off = FidelityEvaluationConfig(seeds=(1, 2), use_tactical_controllers=False)
    assert eval_off.use_tactical_controllers is False


def test_run_full_e1_to_e8_suite_and_markdown_report(tmp_path: Path) -> None:
    bundle = _make_eval_bundle()
    cohort = generate_player_profiles(
        bundle,
        config=ProfileGenerationConfig(smoothing_k_minutes=450.0, min_cohort_size=1),
        require_real_data=False,
    )
    stat_profiles = {p.player_id: p for p in cohort.profiles}
    dataset = build_behavioural_dataset(
        bundle,
        config=BehaviouralConfig(smoothing_k_decisions=20.0, min_cohort_size=1),
        require_real_data=False,
    )
    split = split_behaviour_by_matches(dataset, val_match_ids=("m2",), test_match_ids=("m3",))
    trained_im = train_imitation_model(
        split, config=ImitationTrainingConfig(epochs=4, batch_size=32, seed=42)
    )

    cfg = ExperimentSuiteConfig(
        seeds=(3, 4),
        max_ticks_per_match=80,
        nominal_half_seconds=20.0,
        mappo_train_steps=8,
        mappo_rollout_steps=4,
        mappo_epochs=1,
        imitation_epochs=4,
        results_dir=str(tmp_path / "results"),
        reports_dir=str(tmp_path / "reports"),
    )
    report = run_experiment_suite(
        cfg,
        dataset=dataset,
        stat_profiles=stat_profiles,
        imitation_model=trained_im.model,
    )
    assert len(report.experiments) == 8
    for exp_id in ExperimentId:
        out = report.experiments[exp_id.value]
        assert out.validity_all_passed is True
        assert out.conclusion
        assert (tmp_path / "results" / "runs" / f"experiment_{exp_id.value.lower()}.json").exists()

    md = format_research_report_markdown(report)
    for exp_id in ExperimentId:
        assert f"## {exp_id.value}:" in md

    md_path = save_research_report_markdown(report, tmp_path / "reports" / "suite.md")
    assert md_path.exists()


def test_real_bundesliga_experiments_cli_subset(tmp_path: Path, capsys) -> None:
    beh_path = Path("data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz")
    if not beh_path.exists():
        pytest.skip("Local StatsBomb behaviour dataset not present on disk.")

    res_dir = tmp_path / "res"
    rep_dir = tmp_path / "rep"
    rc = experiments_cli_main(
        [
            "--experiments",
            "E2",
            "E4",
            "--seeds",
            "11",
            "22",
            "--max-ticks",
            "80",
            "--results-dir",
            str(res_dir),
            "--reports-dir",
            str(rep_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["experiments_completed"] == ["E2", "E4"]

    loaded = ResearchSuiteReport.model_validate_json(
        (res_dir / "e1_to_e8_suite.json").read_text(encoding="utf-8")
    )
    assert set(loaded.experiments.keys()) == {"E2", "E4"}
    assert (rep_dir / "research_experiments_report.md").exists()

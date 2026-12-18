"""Research Markdown report renderer for E1-E8 findings (§20.4, §24.4, §25)."""

from __future__ import annotations

from pathlib import Path

from training.experiments.schemas import ResearchSuiteReport, SingleExperimentOutcome


def _format_outcome_block(outcome: SingleExperimentOutcome) -> str:
    metrics_lines = "\n".join(
        f"  - `{k}`: `{v}`" for k, v in outcome.key_metrics.items()
    )
    arm_headers = "| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |"
    arm_sep = "|---|---|---|---|---|---|---|"
    arm_rows = [arm_headers, arm_sep]
    for arm_name, info in outcome.arms.items():
        if "action_jsd" in info:
            act_jsd = f"{info['action_jsd']:.4f}" if info.get("action_jsd") is not None else "n/a"
            pdir = f"{info['pass_direction_jsd']:.4f}" if info.get("pass_direction_jsd") is not None else "n/a"
            shots = f"{info['shots_per90_mean']:.2f}" if info.get("shots_per90_mean") is not None else "n/a"
            pcomp = f"{info['pass_completion_mean']:.3f}" if info.get("pass_completion_mean") is not None else "n/a"
            rpass = str(info.get("realism_checks_passed", "n/a"))
            zerr = str(info.get("validity_zero_errors", "n/a"))
            arm_rows.append(f"| `{arm_name}` | {act_jsd} | {pdir} | {shots} | {pcomp} | {rpass} | {zerr} |")
        else:
            compact = ", ".join(f"{k}={v}" for k, v in info.items())
            arm_rows.append(f"| `{arm_name}` | - | - | - | - | - | `{compact}` |")

    return (
        f"## {outcome.experiment_id.value}: {outcome.title}\n\n"
        f"- **Research Question**: {outcome.question}\n"
        f"- **All Validity Invariants Zero-Error**: `{outcome.validity_all_passed}`\n"
        f"- **Conclusion**: {outcome.conclusion}\n\n"
        + "\n".join(arm_rows)
        + f"\n\n### Key Metrics\n{metrics_lines}\n"
    )


def format_research_report_markdown(report: ResearchSuiteReport) -> str:
    """Format full E1-E8 ResearchSuiteReport into structured Markdown for §24.4."""
    blocks = "\n".join(_format_outcome_block(out) for out in report.experiments.values())
    th = report.thresholds
    return (
        f"# Research Experiments Report (E1–E8)\n\n"
        f"- **Generated (UTC)**: `{report.generated_at}`\n"
        f"- **Dataset**: {report.dataset_competition} ({report.dataset_season})\n"
        f"- **Held-Out Match IDs**: {', '.join(report.reference_match_ids) or 'none'}\n"
        f"- **Frozen Seeds**: `{list(report.seeds)}` (multi-seed CI protocol)\n"
        f"- **Frozen Thresholds**: shots `{th.shots_min}-{th.shots_max}`, "
        f"goals `{th.goals_min}-{th.goals_max}`, pass completion `{th.pass_completion_min}-{th.pass_completion_max}`, "
        f"`max_action_jsd={th.max_action_jsd}`\n"
        f"- **Highest Verified Claim Level (§25)**: `{report.highest_verified_claim_level}`\n\n"
        f"---\n\n"
        f"{blocks}"
    )


def save_research_report_markdown(report: ResearchSuiteReport, out_path: str | Path) -> Path:
    """Persist Markdown research experiment findings cleanly on disk."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_research_report_markdown(report), encoding="utf-8")
    return path

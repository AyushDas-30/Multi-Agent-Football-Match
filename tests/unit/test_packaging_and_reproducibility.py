"""Unit tests verifying Step 25 packaging, §24.4 docs, and reproducibility checks."""

from __future__ import annotations

from pathlib import Path
import tomllib

from scripts.verify_reproducibility import REQUIRED_DOCS, run_reproducibility_check


def test_pyproject_includes_analytics_and_cli_scripts() -> None:
    raw = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    includes = raw["tool"]["setuptools"]["packages"]["find"]["include"]
    assert "analytics*" in includes
    assert "backend*" in includes
    assert "scripts*" in includes
    scripts = raw["project"]["scripts"]
    assert {"football-match", "football-api", "football-desktop", "football-verify"}.issubset(
        scripts.keys()
    )


def test_required_docs_and_reproducibility_verifier() -> None:
    for rel in REQUIRED_DOCS:
        p = Path(rel)
        assert p.exists(), f"Missing doc: {rel}"
        assert p.stat().st_size > 0, f"Empty doc: {rel}"

    manifest = run_reproducibility_check(seed=42, ticks=40)
    assert manifest["all_checks_passed"] is True, manifest
    assert manifest["checks"]["simulation_config_yaml_parity"] is True
    assert manifest["checks"]["experiment_suite_config_valid"] is True
    assert manifest["checks"]["required_docs_present"] is True
    assert manifest["checks"]["seed_determinism_exact"] is True
    assert manifest["checks"]["replay_verification_passed"] is True
    assert manifest["checks"]["zero_illegal_states"] is True

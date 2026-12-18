"""Unit tests for SimulationConfig defaults and file loading."""

from pathlib import Path

from pydantic import ValidationError
import pytest

from simulation.actions import ActionType
from simulation.config import (
    ActionTimingConfig,
    PitchConfig,
    SimulationConfig,
    load_simulation_config,
)


def test_default_simulation_config_and_yaml_parity() -> None:
    default_cfg = SimulationConfig()
    assert default_cfg.timing.tick_rate_hz == 20
    assert default_cfg.timing.dt_seconds == pytest.approx(0.05)
    assert default_cfg.pitch.length_m == 105.0
    assert default_cfg.pitch.width_m == 68.0
    assert set(default_cfg.action_timings.keys()) == set(ActionType)

    yaml_path = Path("configs/simulation_default.yaml")
    loaded = load_simulation_config(yaml_path)
    assert loaded == default_cfg


def test_config_validation_and_json_loading(tmp_path: Path) -> None:
    json_path = tmp_path / "sim.json"
    json_path.write_text(SimulationConfig(seed=99).model_dump_json(), encoding="utf-8")
    loaded = load_simulation_config(json_path)
    assert loaded.seed == 99

    bad_path = tmp_path / "sim.txt"
    bad_path.write_text("seed: 1", encoding="utf-8")
    with pytest.raises(ValueError):
        load_simulation_config(bad_path)

    with pytest.raises(ValidationError):
        PitchConfig(width_m=68.0, goal_width_m=70.0)
    with pytest.raises(ValidationError):
        PitchConfig(goal_area_length_m=12.0, penalty_spot_distance_m=11.0)
    with pytest.raises(ValidationError):
        PitchConfig(center_circle_radius_m=40.0)

    with pytest.raises(ValidationError):
        SimulationConfig(action_timings={ActionType.MOVE: ActionTimingConfig()})

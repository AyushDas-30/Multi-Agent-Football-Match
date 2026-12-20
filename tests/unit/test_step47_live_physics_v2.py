"""Unit and integration tests for Step 47: live v2 physics integration and replay versioning."""

from __future__ import annotations

import math
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from agents.base import BasePlayerAgent
from backend.main import create_app
from simulation.actions.schemas import Action, DribbleAction, HoldAction, PassAction, PassType, ShootAction
from simulation.ball_state import ActionOrigin, BallPossessionState, BallState
from simulation.config import (
    PHYSICS_VERSION_V1,
    PHYSICS_VERSION_V2,
    SimulationConfig,
    make_simulation_config_for_version,
)
from simulation.coordinates import Position2D, distance_2d
from simulation.engine import SimulationEngine
from simulation.pitch import Pitch
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import load_replay
from simulation.rules.free_kicks import FREE_KICK_SETBACK_M
from simulation.world_state import (
    MatchPlayPhase,
    RestartState,
    RestartType,
    create_kickoff_world_state,
)
from tactics.formations import create_twenty_two_players


class _ScriptedAgent(BasePlayerAgent):
    """Minimal agent returning one fixed action per tick for deterministic engine tests."""

    def __init__(self, player_id: str, team_id: str, role: PlayerRole, pitch: Pitch, action: Action) -> None:
        self.player_id = player_id
        self.team_id = team_id
        self.role = role
        self.pitch = pitch
        self._action = action

    def observe(self, world):
        return world

    def decide(self, observation, instruction) -> Action:
        return self._action

    def update_memory(self, observation, action, outcome) -> None:
        return None


def _make_live_world(
    players: tuple[PlayerState, ...],
    ball: BallState,
    pitch: Pitch,
    *,
    play_phase: MatchPlayPhase = MatchPlayPhase.LIVE,
    restart: RestartState | None = None,
):
    base = create_kickoff_world_state(
        match_id="s47_test",
        home_team_id="home",
        away_team_id="away",
        players=create_twenty_two_players("home", "away", pitch=pitch),
        pitch=pitch,
        taker_id="home_10",
        nominal_half_seconds=30.0,
    )
    return base.model_copy(
        update={
            "players": players,
            "ball": ball,
            "play_phase": play_phase,
            "restart": restart,
        }
    )


def _agents_for(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    overrides: dict[str, Action] | None = None,
) -> list[_ScriptedAgent]:
    ov = overrides or {}
    return [
        _ScriptedAgent(p.player_id, p.team_id, p.role, pitch, ov.get(p.player_id, HoldAction()))
        for p in players
    ]


def test_versioned_physics_config_defaults_and_v2_factory() -> None:
    v1 = SimulationConfig()
    assert v1.physics_config_version == PHYSICS_VERSION_V1
    assert v1.physics.ball_substeps == 1
    assert v1.physics.use_controlled_touches is False
    assert v1.physics.use_led_pass_targeting is False
    assert v1.physics.use_arrival_speed_passes is False
    assert v1.physics.use_first_touch_error is False
    assert v1.physics.use_free_kick_setback is False

    v2 = make_simulation_config_for_version(PHYSICS_VERSION_V2, seed=7)
    assert v2.physics_config_version == PHYSICS_VERSION_V2
    assert v2.seed == 7
    assert v2.physics.ball_substeps >= 2
    assert v2.physics.use_controlled_touches is True
    assert v2.physics.use_led_pass_targeting is True
    assert v2.physics.use_arrival_speed_passes is True
    assert v2.physics.use_first_touch_error is True
    assert v2.physics.use_free_kick_setback is True

    with pytest.raises(ValueError, match="Unsupported physics_config_version"):
        make_simulation_config_for_version("9.9.9")


def test_live_engine_controlled_dribble_differs_between_v1_and_v2() -> None:
    pitch = Pitch()
    base_players = list(create_twenty_two_players("home", "away", pitch=pitch))
    # Clear space around home_10 and test a sharp 180-deg turn while dribbling.
    tweaked: list[PlayerState] = []
    for p in base_players:
        if p.player_id == "home_10":
            tweaked.append(p.model_copy(update={"x": 40.0, "y": 34.0, "vx": 0.0, "vy": 0.0, "facing_angle": 0.0}))
        elif p.team_id == "away":
            tweaked.append(p.model_copy(update={"x": 85.0, "y": p.y}))
        else:
            tweaked.append(p.model_copy(update={"x": 20.0, "y": p.y}))
    players = tuple(tweaked)
    ball = BallState(x=40.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="home_10")
    world = _make_live_world(players, ball, pitch)
    actions = {"home_10": DribbleAction(direction=math.pi, intensity=1.0)}

    eng_v1 = SimulationEngine(world, _agents_for(players, pitch, actions), make_simulation_config_for_version("1.0.0"), pitch)
    eng_v2 = SimulationEngine(world, _agents_for(players, pitch, actions), make_simulation_config_for_version("2.0.0"), pitch)

    r1 = eng_v1.step()
    r2 = eng_v2.step()
    owner_v2 = r2.world.get_player("home_10")
    assert owner_v2 is not None
    # v2 bounded touch angle keeps the ball in front of the player instead of snapping instantly to pi.
    assert r2.world.ball.x > owner_v2.x
    assert r1.world.ball.x != r2.world.ball.x


def test_live_engine_led_pass_and_arrival_speed_and_shot_substepping() -> None:
    pitch = Pitch()
    base_players = list(create_twenty_two_players("home", "away", pitch=pitch))
    tweaked: list[PlayerState] = []
    for p in base_players:
        if p.player_id == "home_10":
            tweaked.append(p.model_copy(update={"x": 30.0, "y": 34.0, "vx": 0.0, "vy": 0.0, "facing_angle": 0.0}))
        elif p.player_id == "home_09":
            # Moving receiver sprinting north (+y).
            tweaked.append(p.model_copy(update={"x": 46.0, "y": 34.0, "vx": 0.0, "vy": 6.0, "facing_angle": math.pi / 2.0}))
        elif p.team_id == "away":
            tweaked.append(p.model_copy(update={"x": 92.0, "y": p.y}))
        else:
            tweaked.append(p.model_copy(update={"x": 15.0, "y": p.y}))
    players = tuple(tweaked)
    ball = BallState(x=30.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="home_10")
    world = _make_live_world(players, ball, pitch)
    pass_act = PassAction(
        target_position=Position2D(x=46.0, y=34.0),
        target_player_id="home_09",
        power=0.5,
        pass_type=PassType.THROUGH,
    )
    eng_v1 = SimulationEngine(world, _agents_for(players, pitch, {"home_10": pass_act}), make_simulation_config_for_version("1.0.0"), pitch)
    eng_v2 = SimulationEngine(world, _agents_for(players, pitch, {"home_10": pass_act}), make_simulation_config_for_version("2.0.0"), pitch)
    for _ in range(3):
        r1 = eng_v1.step()
        r2 = eng_v2.step()
    # v2 leads the northbound moving receiver (+y velocity > v1's flat aim).
    assert r2.world.ball.vy > r1.world.ball.vy + 1.0

    # Shot substepping runs cleanly under v2 (2 prep ticks + flight).
    shot_act = ShootAction(direction=0.0, power=0.8)
    eng_shot = SimulationEngine(world, _agents_for(players, pitch, {"home_10": shot_act}), make_simulation_config_for_version("2.0.0"), pitch)
    for _ in range(8):
        sr = eng_shot.step()
    assert sr.world.ball.x > 38.0
    assert sr.world.ball.height > 0.0


def test_live_engine_first_touch_error_under_pressure_and_free_kick_setback() -> None:
    pitch = Pitch()
    base_players = list(create_twenty_two_players("home", "away", pitch=pitch))
    tweaked: list[PlayerState] = []
    for p in base_players:
        if p.player_id == "home_10":
            # Low stamina receiver receiving a fast ball.
            tweaked.append(p.model_copy(update={"x": 40.0, "y": 34.0, "vx": 0.0, "vy": 0.0, "stamina": 15.0}))
        elif p.player_id == "away_05":
            # Close defender applying heavy pressure.
            tweaked.append(p.model_copy(update={"x": 41.2, "y": 34.0, "vx": 0.0, "vy": 0.0}))
        elif p.team_id == "away":
            tweaked.append(p.model_copy(update={"x": 90.0, "y": p.y}))
        else:
            tweaked.append(p.model_copy(update={"x": 15.0, "y": p.y}))
    players = tuple(tweaked)
    fast_ball = BallState(
        x=39.6,
        y=34.0,
        vx=16.5,
        vy=0.0,
        possession_state=BallPossessionState.IN_FLIGHT,
        action_origin=ActionOrigin(
            action_id="pass_0",
            action_type="pass",
            player_id="home_06",
            team_id="home",
            origin_x=20.0,
            origin_y=34.0,
            origin_tick=0,
        ),
    )
    world_ft = _make_live_world(players, fast_ball, pitch)
    eng_v1 = SimulationEngine(world_ft, _agents_for(players, pitch), make_simulation_config_for_version("1.0.0"), pitch)
    eng_v2 = SimulationEngine(world_ft, _agents_for(players, pitch), make_simulation_config_for_version("2.0.0"), pitch)
    eng_v2._player_skills["home_10"] = 0.15  # Poor first-touch skill
    res_v1 = eng_v1.step()
    res_v2 = eng_v2.step()
    assert res_v1.world.ball.possession_state == BallPossessionState.CONTROLLED
    # v2 produces a loose deflected touch rather than instant magnetic control.
    assert res_v2.world.ball.possession_state == BallPossessionState.FREE

    # Free-kick 9.15 m setback enforced on STOPPAGE -> RESTART transition.
    spot = Position2D(x=50.0, y=34.0)
    fk_players = tuple(
        p.model_copy(update={"x": 52.0, "y": 34.0}) if p.player_id == "away_05" else p
        for p in players
    )
    fk_world = _make_live_world(
        fk_players,
        BallState(x=50.0, y=34.0, possession_state=BallPossessionState.DEAD),
        pitch,
        play_phase=MatchPlayPhase.STOPPAGE,
        restart=RestartState(restart_type=RestartType.FREE_KICK, team_id="home", taker_id="home_10", spot=spot),
    )
    eng_fk = SimulationEngine(fk_world, _agents_for(fk_players, pitch), make_simulation_config_for_version("2.0.0"), pitch)
    fk_res = eng_fk.step()
    moved_def = fk_res.world.get_player("away_05")
    assert moved_def is not None
    assert distance_2d(moved_def.position, spot) >= FREE_KICK_SETBACK_M - 1e-3


def test_new_matches_record_v2_and_both_old_and_new_replays_verify() -> None:
    app = create_app(data_dir="data")
    with TestClient(app) as client:
        created = client.post(
            "/matches",
            json={"seed": 47, "max_ticks": 60, "nominal_half_seconds": 30.0},
        )
        assert created.status_code == 200
        body = created.json()
        assert body["physics_config_version"] == PHYSICS_VERSION_V2
        match_id = body["match_id"]

        assert client.post(f"/matches/{match_id}/step", json={"ticks": 25}).status_code == 200
        from simulation.replay.schemas import MatchReplay

        new_replay = MatchReplay.model_validate(client.get(f"/matches/{match_id}/replay").json())
        assert new_replay.metadata.physics_config_version == PHYSICS_VERSION_V2
        assert new_replay.metadata.config.physics.use_controlled_touches is True
        new_ver = replay_recorded_match(new_replay)
        assert new_ver.matched is True, new_ver.divergence_reason

        # Explicit v1 match still supported and records 1.0.0.
        v1_created = client.post(
            "/matches",
            json={"seed": 47, "physics_config_version": PHYSICS_VERSION_V1, "max_ticks": 40, "nominal_half_seconds": 30.0},
        )
        assert v1_created.status_code == 200
        assert v1_created.json()["physics_config_version"] == PHYSICS_VERSION_V1

    # Old Step 35 v1 replay remains bit-for-bit verifiable.
    old_path = Path("experiments/results/step35_baseline_replay.json.gz")
    if not old_path.is_file():
        pytest.skip("Step 35 v1 baseline replay fixture not present on disk.")
    old_replay = load_replay(old_path)
    assert old_replay.metadata.physics_config_version == PHYSICS_VERSION_V1
    old_ver = replay_recorded_match(old_replay)
    assert old_ver.matched is True, old_ver.divergence_reason

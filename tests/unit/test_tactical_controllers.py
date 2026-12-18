"""Unit tests for Step 10 team-level tactical controllers, roles, and hysteresis."""

from __future__ import annotations

from itertools import combinations

from pydantic import ValidationError
import pytest

from agents.player_agent import create_baseline_agents
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import SimulationConfig
from simulation.coordinates import Position2D, distance_2d
from simulation.engine import SimulationEngine
from simulation.pitch import Pitch
from simulation.player_state import (
    MovementConstraints,
    PlayerAvailability,
    PlayerRole,
    PlayerState,
)
from simulation.world_state import (
    MatchClockState,
    MatchPeriod,
    MatchPlayPhase,
    WorldState,
    create_kickoff_world_state,
)
from tactics.adaptation import (
    AdaptationConfig,
    TacticalAdaptationState,
    apply_mode_to_instruction,
    compute_tactical_urgency,
    step_tactical_adaptation,
)
from tactics.controller import (
    BasicTacticalController,
    create_team_controllers,
    is_tactical_review_due,
)
from tactics.formations import FormationName, create_twenty_two_players
from tactics.instructions import TacticalMode, TeamInstruction
from tactics.roles import (
    RoleAssignmentKind,
    assign_team_role_instructions,
    enforce_minimum_anchor_spacing,
    select_presser_by_arrival_time,
)


def _make_live_world(
    *,
    home_score: int = 0,
    away_score: int = 0,
    total_elapsed_seconds: float = 0.0,
    home_stamina: float = 100.0,
    away_stamina: float = 100.0,
    ball_owner_index: int = 9,
    ball_x: float = 52.5,
    tick: int = 0,
) -> tuple[Pitch, WorldState]:
    pitch = Pitch()
    base_players = create_twenty_two_players(
        home_team_id="home",
        away_team_id="away",
        pitch=pitch,
        home_formation=FormationName.FOUR_THREE_THREE,
        away_formation=FormationName.FOUR_FOUR_TWO,
    )
    players = tuple(
        player.model_copy(
            update={"stamina": home_stamina if player.team_id == "home" else away_stamina}
        )
        for player in base_players
    )
    owner = players[ball_owner_index]
    ball = BallState(
        x=ball_x,
        y=pitch.width_m / 2.0,
        height=0.0,
        possession_state=BallPossessionState.CONTROLLED,
        owner_id=owner.player_id,
        last_touch_player_id=owner.player_id,
        last_touch_team_id=owner.team_id,
    )
    world = WorldState(
        match_id="test_match",
        tick=tick,
        simulation_time_seconds=total_elapsed_seconds,
        clock=MatchClockState(
            period=MatchPeriod.FIRST_HALF,
            period_elapsed_seconds=min(2700.0, total_elapsed_seconds),
            total_elapsed_seconds=total_elapsed_seconds,
            nominal_half_seconds=2700.0,
        ),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        home_attacks_positive_x=True,
        home_score=home_score,
        away_score=away_score,
        players=players,
        ball=ball,
    )
    return pitch, world


def test_select_presser_by_arrival_time_prefers_fastest_eligible_outfielder() -> None:
    target = Position2D(x=60.0, y=34.0)
    gk_nearest = PlayerState(
        player_id="h_gk",
        team_id="home",
        role=PlayerRole.GK,
        x=59.0,
        y=34.0,
    )
    tired_slow = PlayerState(
        player_id="h_slow",
        team_id="home",
        role=PlayerRole.CM,
        x=50.0,
        y=34.0,
        stamina=10.0,
        movement_constraints=MovementConstraints(max_speed_mps=5.5),
    )
    fresh_fast = PlayerState(
        player_id="h_fast",
        team_id="home",
        role=PlayerRole.CM,
        x=49.0,
        y=34.0,
        stamina=100.0,
        movement_constraints=MovementConstraints(max_speed_mps=8.5),
    )
    sent_off = PlayerState(
        player_id="h_off",
        team_id="home",
        role=PlayerRole.ST,
        x=59.5,
        y=34.0,
        availability=PlayerAvailability.SENT_OFF,
    )

    selected = select_presser_by_arrival_time(
        (gk_nearest, tired_slow, fresh_fast, sent_off),
        target,
    )
    assert selected is not None
    assert selected.player_id == "h_fast"


def test_enforce_minimum_anchor_spacing_separates_stacked_players() -> None:
    pitch = Pitch()
    stacked = {
        "p1": Position2D(x=52.5, y=34.0),
        "p2": Position2D(x=52.6, y=34.0),
        "p3": Position2D(x=52.5, y=34.2),
    }

    spaced = enforce_minimum_anchor_spacing(stacked, pitch, min_spacing_m=7.0)
    for first_id, second_id in combinations(sorted(spaced), 2):
        assert distance_2d(spaced[first_id], spaced[second_id]) >= 6.99
        assert pitch.contains(spaced[first_id])


def test_assign_team_role_instructions_single_presser_and_spaced_outfield() -> None:
    pitch, world = _make_live_world(ball_owner_index=9, ball_x=52.5)

    defending_roles = assign_team_role_instructions(
        world=world,
        team_id="away",
        formation=FormationName.FOUR_FOUR_TWO,
        defensive_line=0.45,
        attacking_width=0.60,
        defensive_compactness=0.65,
        pitch=pitch,
        min_spacing_m=7.0,
    )
    attacking_roles = assign_team_role_instructions(
        world=world,
        team_id="home",
        formation=FormationName.FOUR_THREE_THREE,
        defensive_line=0.55,
        attacking_width=0.70,
        defensive_compactness=0.55,
        pitch=pitch,
        min_spacing_m=7.0,
    )

    away_pressers = [
        r for r in defending_roles.values() if r.assignment == RoleAssignmentKind.PRESSER
    ]
    home_pressers = [
        r for r in attacking_roles.values() if r.assignment == RoleAssignmentKind.PRESSER
    ]
    assert len(away_pressers) == 1
    assert away_pressers[0].target_player_id == world.ball.owner_id
    assert len(home_pressers) == 0

    for role_map in (defending_roles, attacking_roles):
        outfield_anchors = [
            item.anchor_position
            for item in role_map.values()
            if item.assignment != RoleAssignmentKind.GOALKEEPER
        ]
        for first, second in combinations(outfield_anchors, 2):
            assert distance_2d(first, second) >= 6.99


def test_adaptation_config_rejects_inverted_hysteresis_bands() -> None:
    with pytest.raises(ValidationError):
        AdaptationConfig(high_press_enter_threshold=0.50, high_press_exit_threshold=0.50)
    with pytest.raises(ValidationError):
        AdaptationConfig(low_block_enter_threshold=-0.50, low_block_exit_threshold=-0.55)


def test_tactical_adaptation_hysteresis_blocks_jitter_and_enforces_hold_time() -> None:
    config = AdaptationConfig(
        high_press_enter_threshold=0.55,
        high_press_exit_threshold=0.35,
        low_block_enter_threshold=-0.55,
        low_block_exit_threshold=-0.35,
        min_hold_ticks=60,
    )
    state = TacticalAdaptationState(mode=TacticalMode.BALANCED, last_switch_tick=0)

    # Hold time prevents switching before tick 60 even with strong urgency spikes.
    state = step_tactical_adaptation(state, urgency_score=0.90, current_tick=20, config=config)
    state = step_tactical_adaptation(state, urgency_score=0.95, current_tick=40, config=config)
    assert state.mode == TacticalMode.BALANCED

    # Once hold time is met and entry threshold is crossed, switch to HIGH_PRESS.
    state = step_tactical_adaptation(state, urgency_score=0.58, current_tick=60, config=config)
    assert state.mode == TacticalMode.HIGH_PRESS
    assert state.last_switch_tick == 60

    # Small fluctuations inside (0.35, 0.58) after hold expiry must NOT cause switching.
    for tick, noisy_signal in ((120, 0.52), (140, 0.40), (160, 0.48), (180, 0.36)):
        state = step_tactical_adaptation(
            state, urgency_score=noisy_signal, current_tick=tick, config=config
        )
        assert state.mode == TacticalMode.HIGH_PRESS

    # Crossing the lower exit threshold cleanly returns to BALANCED.
    state = step_tactical_adaptation(state, urgency_score=0.34, current_tick=200, config=config)
    assert state.mode == TacticalMode.BALANCED
    assert state.last_switch_tick == 200


def test_urgency_and_mode_instruction_shifts_stay_bounded_and_reversible() -> None:
    _, chasing_world = _make_live_world(
        home_score=0,
        away_score=1,
        total_elapsed_seconds=4500.0,
        home_stamina=90.0,
        ball_x=82.0,
    )
    _, defending_lead_world = _make_live_world(
        home_score=1,
        away_score=0,
        total_elapsed_seconds=4500.0,
        home_stamina=40.0,
        ball_x=22.0,
    )
    assert compute_tactical_urgency(chasing_world, "home") >= 0.55
    assert compute_tactical_urgency(defending_lead_world, "home") <= -0.55

    baseline = TeamInstruction()
    pressed = apply_mode_to_instruction(baseline, TacticalMode.HIGH_PRESS)
    low_block = apply_mode_to_instruction(baseline, TacticalMode.LOW_BLOCK)
    restored = apply_mode_to_instruction(baseline, TacticalMode.BALANCED)

    assert pressed.defensive_line > baseline.defensive_line
    assert pressed.pressing_intensity > baseline.pressing_intensity
    assert low_block.defensive_line < baseline.defensive_line
    assert low_block.defensive_compactness > baseline.defensive_compactness
    assert restored == baseline


def test_controller_reuses_last_instruction_between_twenty_tick_reviews() -> None:
    assert is_tactical_review_due(0, 20) is True
    assert is_tactical_review_due(19, 20) is False
    assert is_tactical_review_due(20, 20) is True

    _, world_t0 = _make_live_world(tick=0, ball_x=52.5)
    controller = BasicTacticalController(team_id="home")

    instr_t0 = controller.review_if_due(world_t0)
    assert controller.last_review_tick == 0
    assert len(instr_t0.role_assignments) == 11

    _, world_t10 = _make_live_world(tick=10, ball_x=85.0)
    instr_t10 = controller.review_if_due(world_t10)
    assert instr_t10 is instr_t0
    assert controller.last_review_tick == 0

    _, world_t20 = _make_live_world(tick=20, ball_x=85.0)
    instr_t20 = controller.review_if_due(world_t20)
    assert controller.last_review_tick == 20
    assert instr_t20 is not instr_t0
    assert instr_t20.role_assignments != instr_t0.role_assignments


def test_simulation_engine_with_two_controllers_is_order_independent() -> None:
    config = SimulationConfig()
    pitch = Pitch(config=config.pitch)
    players = create_twenty_two_players("home", "away", pitch=pitch)
    initial_world = create_kickoff_world_state(
        match_id="test_engine_match",
        players=players,
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
    )

    agents_forward = create_baseline_agents(players, pitch=pitch, physics=config.physics)
    controllers_forward = create_team_controllers("home", "away", config=config, pitch=pitch)
    engine_forward = SimulationEngine(
        initial_world=initial_world,
        agents=agents_forward,
        config=config,
        pitch=pitch,
        controllers=controllers_forward,
    )

    agents_reversed = create_baseline_agents(
        tuple(reversed(players)), pitch=pitch, physics=config.physics
    )
    controllers_reversed = create_team_controllers("home", "away", config=config, pitch=pitch)
    engine_reversed = SimulationEngine(
        initial_world=initial_world,
        agents=agents_reversed,
        config=config,
        pitch=pitch,
        controllers=controllers_reversed,
    )

    home_history: list[TeamInstruction] = []
    forward_results = []
    reversed_results = []
    for _ in range(25):
        forward_results.append(engine_forward.step())
        home_history.append(controllers_forward["home"].last_instruction)
        reversed_results.append(engine_reversed.step())

    assert home_history[0] is home_history[19]
    assert home_history[20] is not home_history[19]
    assert controllers_forward["home"].last_review_tick == 20
    assert len(controllers_forward["away"].last_instruction.role_assignments) == 11
    assert forward_results[-1].world == reversed_results[-1].world
    assert (
        controllers_forward["home"].last_instruction
        == controllers_reversed["home"].last_instruction
    )

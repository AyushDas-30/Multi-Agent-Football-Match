"""Unit tests for 22 baseline PlayerAgent instances and RuleBasedPolicy decisions."""

from agents.memory import ActionOutcomeSummary
from agents.observations import ObservationConfig
from agents.player_agent import create_baseline_agents
from simulation.actions import (
    ActionType,
    DribbleAction,
    GoalkeeperAction,
    HoldAction,
    InterceptAction,
    MoveAction,
    PassAction,
    PressAction,
    ShootAction,
    validate_actions,
)
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import SimulationConfig
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.world_state import (
    MatchClockState,
    MatchPeriod,
    MatchPlayPhase,
    WorldState,
    create_kickoff_world_state,
)
from tactics.formations import FormationName, create_twenty_two_players
from tactics.instructions import BuildUpStyle, TeamInstruction


def test_twenty_two_baseline_agents_observe_and_decide_valid_kickoff_actions() -> None:
    pitch = Pitch()
    config = SimulationConfig()
    players = create_twenty_two_players("home", "away", pitch, FormationName.FOUR_THREE_THREE)
    world = create_kickoff_world_state(
        "m_22", "home", "away", players, pitch, taker_id="home_09"
    )
    # Place kickoff taker inside reach of center spot
    updated_players = tuple(
        p.model_copy(update={"x": 52.3, "y": 34.0}) if p.player_id == "home_09" else p
        for p in world.players
    )
    world = world.model_copy(update={"players": updated_players})

    agents = create_baseline_agents(world.players, pitch, config.physics)
    assert len(agents) == 22

    home_instr = TeamInstruction(formation=FormationName.FOUR_THREE_THREE)
    away_instr = TeamInstruction(formation=FormationName.FOUR_THREE_THREE)
    proposed = {}
    for player in world.players:
        agent = agents[player.player_id]
        obs = agent.observe(world)
        instr = home_instr if player.team_id == "home" else away_instr
        action = agent.decide(obs, instr)
        proposed[player.player_id] = action
        agent.update_memory(
            obs,
            action,
            ActionOutcomeSummary(tick=world.tick, action_type=action.action_type),
        )

    assert isinstance(proposed["home_00"], GoalkeeperAction)
    assert isinstance(proposed["away_00"], GoalkeeperAction)
    # Taker initially facing east turns toward own half to spot teammates (Step 67), or passes if visible.
    assert isinstance(proposed["home_09"], (HoldAction, PassAction))
    if isinstance(proposed["home_09"], HoldAction):
        turned_world = world.model_copy(
            update={
                "players": tuple(
                    p.model_copy(update={"facing_angle": proposed["home_09"].facing_direction})
                    if p.player_id == "home_09"
                    else p
                    for p in world.players
                )
            }
        )
        taker_obs = agents["home_09"].observe(turned_world)
        follow_up = agents["home_09"].decide(taker_obs, home_instr)
        assert isinstance(follow_up, PassAction)
        assert follow_up.target_player_id is not None

    validation = validate_actions(proposed, world, pitch, config.physics)
    assert validation.rejected_events == ()
    assert len(validation.accepted_actions) == 22


def test_rule_based_policy_shooting_passing_dribbling_and_pressing() -> None:
    pitch = Pitch()
    config = SimulationConfig()
    obs_cfg = ObservationConfig(full_information=True)

    # 1. Striker within range shoots
    striker = PlayerState(player_id="home_9", team_id="home", role=PlayerRole.ST, x=88.0, y=34.0)
    teammate = PlayerState(player_id="home_7", team_id="home", role=PlayerRole.RW, x=75.0, y=15.0)
    defender = PlayerState(player_id="away_4", team_id="away", role=PlayerRole.CB, x=98.0, y=42.0)
    agents = create_baseline_agents((striker, teammate, defender), pitch, config.physics, obs_cfg)
    world_shoot = WorldState(
        match_id="m_live",
        tick=5,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        ball=BallState(
            x=88.4,
            y=34.0,
            possession_state=BallPossessionState.CONTROLLED,
            owner_id="home_9",
            last_touch_player_id="home_9",
            last_touch_team_id="home",
        ),
        players=(striker, teammate, defender),
    )
    instr = TeamInstruction(build_up=BuildUpStyle.DIRECT)
    shoot_act = agents["home_9"].decide(agents["home_9"].observe(world_shoot), instr)
    assert isinstance(shoot_act, ShootAction)

    # 2. Pressed midfield carrier passes to open forward teammate
    carrier = PlayerState(player_id="home_6", team_id="home", role=PlayerRole.CM, x=45.0, y=34.0)
    open_fwd = PlayerState(player_id="home_11", team_id="home", role=PlayerRole.LW, x=65.0, y=50.0)
    presser = PlayerState(player_id="away_8", team_id="away", role=PlayerRole.CM, x=47.0, y=34.0)
    agents_pass = create_baseline_agents((carrier, open_fwd, presser), pitch, config.physics, obs_cfg)
    world_pass = world_shoot.model_copy(
        update={
            "ball": BallState(
                x=45.4,
                y=34.0,
                possession_state=BallPossessionState.CONTROLLED,
                owner_id="home_6",
                last_touch_player_id="home_6",
                last_touch_team_id="home",
            ),
            "players": (carrier, open_fwd, presser),
        }
    )
    pass_act = agents_pass["home_6"].decide(agents_pass["home_6"].observe(world_pass), instr)
    assert isinstance(pass_act, PassAction)
    assert pass_act.target_player_id == "home_11"

    # 3. Defender closest to opponent carrier presses; loose ball triggers intercept
    press_act = agents_pass["away_8"].decide(agents_pass["away_8"].observe(world_pass), instr)
    assert isinstance(press_act, PressAction)
    assert press_act.target_player_id == "home_6"

    world_free = world_pass.model_copy(
        update={"ball": BallState(x=52.0, y=34.0, possession_state=BallPossessionState.FREE)}
    )
    int_act = agents_pass["away_8"].decide(agents_pass["away_8"].observe(world_free), instr)
    assert isinstance(int_act, InterceptAction)

    # 4. Unpressed carrier far from goal with no forward options dribbles
    solo_carrier = PlayerState(player_id="home_9", team_id="home", role=PlayerRole.ST, x=50.0, y=34.0)
    far_opp = PlayerState(player_id="away_4", team_id="away", role=PlayerRole.CB, x=90.0, y=34.0)
    agents_drib = create_baseline_agents((solo_carrier, far_opp), pitch, config.physics, obs_cfg)
    world_drib = world_shoot.model_copy(
        update={
            "ball": BallState(
                x=50.4,
                y=34.0,
                possession_state=BallPossessionState.CONTROLLED,
                owner_id="home_9",
                last_touch_player_id="home_9",
                last_touch_team_id="home",
            ),
            "players": (solo_carrier, far_opp),
        }
    )
    drib_act = agents_drib["home_9"].decide(agents_drib["home_9"].observe(world_drib), instr)
    assert isinstance(drib_act, DribbleAction)

    # 5. Distant off-ball player moves toward formation anchor guided by TeamInstruction
    closer_opp = PlayerState(player_id="away_4", team_id="away", role=PlayerRole.CB, x=60.0, y=34.0)
    wing_back = PlayerState(player_id="away_2", team_id="away", role=PlayerRole.RB, x=95.0, y=10.0)
    world_anchor = world_drib.model_copy(update={"players": (solo_carrier, closer_opp, wing_back)})
    agents_anchor = create_baseline_agents(world_anchor.players, pitch, config.physics, obs_cfg)
    anchor_act = agents_anchor["away_2"].decide(agents_anchor["away_2"].observe(world_anchor), instr)
    assert isinstance(anchor_act, MoveAction)
    assert anchor_act.action_type == ActionType.MOVE

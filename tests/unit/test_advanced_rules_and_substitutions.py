"""Unit and simulation regression tests for Step 22 offside, fouls, cards, penalties, and substitutions."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError
import pytest

from agents.player_agent import PlayerAgent, create_baseline_agents, create_utility_agents
from agents.policies.rule_based import RuleBasedPolicy
from simulation.actions.schemas import ActionPhase, ActionType, PassAction, TackleAction
from simulation.ball_state import BallPossessionState
from simulation.config import PhysicsConfig, RulesConfig, SimulationConfig, load_simulation_config
from simulation.coordinates import Position2D
from simulation.engine import SimulationEngine
from simulation.events.schemas import MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.replay import ReplayRecorder, ReproducibilityMetadata, replay_recorded_match
from simulation.rules import (
    CardType,
    apply_substitution,
    can_substitute,
    check_fouls_and_cards,
    check_offside,
    compute_offside_line_x,
    evaluate_pass_offside_candidates,
    is_player_in_offside_position,
)
from simulation.world_state import (
    MatchPeriod,
    MatchPlayPhase,
    RestartState,
    RestartType,
    create_kickoff_world_state,
)
from tactics.formations import FormationName, create_twenty_two_players


def test_rules_config_yaml_parity_and_threshold_validation() -> None:
    assert load_simulation_config(Path("configs/simulation_default.yaml")) == SimulationConfig()
    with pytest.raises(ValidationError):
        RulesConfig(yellow_card_severity_threshold=0.95, red_card_severity_threshold=0.80)


def test_offside_geometry_active_involvement_and_restart_exclusions() -> None:
    pitch = Pitch()
    players = list(create_twenty_two_players("home", "away", pitch=pitch))
    # Position away GK near x=102 and one away CB near x=78; place home ST past offside line at x=82.
    repositioned: list[PlayerState] = []
    w_kick = create_kickoff_world_state("offside_test", "home", "away", tuple(players), pitch)
    for p in players:
        if p.player_id == "home_06":
            repositioned.append(p.model_copy(update={"x": 65.0, "y": 34.0}))
        elif p.player_id == "home_10":
            repositioned.append(p.model_copy(update={"x": 82.0, "y": 34.0}))
        elif p.player_id == "away_00":
            repositioned.append(p.model_copy(update={"x": 102.0, "y": 34.0}))
        elif p.player_id == "away_01":
            repositioned.append(p.model_copy(update={"x": 78.0, "y": 16.0}))
        elif p.team_id == "away":
            repositioned.append(p.model_copy(update={"x": 72.0, "y": 12.0}))
        else:
            repositioned.append(p)

    live = w_kick.model_copy(
        update={
            "players": tuple(repositioned),
            "play_phase": MatchPlayPhase.LIVE,
            "restart": None,
            "ball": w_kick.ball.model_copy(
                update={"x": 65.0, "y": 34.0, "possession_state": BallPossessionState.CONTROLLED, "owner_id": "home_06"}
            ),
        }
    )

    line_x = compute_offside_line_x("home", live, pitch)
    assert line_x == pytest.approx(78.0)
    st = live.get_player("home_10")
    assert st is not None
    assert is_player_in_offside_position(st, line_x, True, pitch) is True

    # Corner kick / throw-in / goal kick restarts cannot create offside candidates.
    corner_world = live.model_copy(
        update={
            "play_phase": MatchPlayPhase.RESTART,
            "restart": RestartState(
                restart_type=RestartType.CORNER_KICK,
                team_id="home",
                spot=Position2D(x=105.0, y=68.0),
                taker_id="home_06",
            ),
        }
    )
    from simulation.events.schemas import MatchEvent

    pass_evt = MatchEvent(
        event_id="evt_pass_1",
        tick=1,
        match_time_seconds=0.05,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.PASS,
        team_id="home",
        player_id="home_06",
    )
    assert evaluate_pass_offside_candidates(corner_world, pass_evt, pitch) is None

    # In open play, home_06 passes toward offside home_10; engine triggers OFFSIDE on contact.
    pending = evaluate_pass_offside_candidates(live, pass_evt, pitch)
    assert pending is not None and "home_10" in pending.offside_candidate_ids

    class _ScriptedAgent:
        def __init__(self, pid: str, tid: str, act) -> None:
            self.player_id = pid
            self.team_id = tid
            self._act = act

        def observe(self, world_state):
            return None

        def decide(self, observation, team_instruction):
            return self._act

        def update_memory(self, observation, action, outcome) -> None:
            pass

    agents = create_baseline_agents(tuple(repositioned), pitch)
    agents["home_06"] = _ScriptedAgent(  # type: ignore[assignment]
        "home_06",
        "home",
        PassAction(target_position=Position2D(x=82.0, y=34.0), target_player_id="home_10", power=0.65),
    )
    cfg = SimulationConfig(rules=RulesConfig(enable_fouls_and_cards=False, enable_offside=True))
    engine = SimulationEngine(initial_world=live, agents=agents, config=cfg, pitch=pitch)

    offside_events = []
    for _ in range(30):
        step_res = engine.step()
        offside_events.extend(ev for ev in step_res.events if ev.event_type == MatchEventType.OFFSIDE)
        if offside_events:
            break

    assert len(offside_events) == 1
    assert offside_events[0].player_id == "home_10"
    assert engine.world.play_phase in {MatchPlayPhase.STOPPAGE, MatchPlayPhase.RESTART}
    assert engine.world.restart is not None
    assert engine.world.restart.restart_type == RestartType.FREE_KICK
    assert engine.world.restart.team_id == "away"


def test_fouls_yellow_second_yellow_red_cards_and_penalties() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    players = list(create_twenty_two_players("home", "away", pitch=pitch))

    # Place away_02 inside away's own defending box fouling home_10 (Penalty!) while home_10 owns ball.
    # Find deterministic seed where foul and card both trigger cleanly.
    chosen_seed = None
    from simulation.actions.schemas import ActionLifecycleState

    w_kick_base = create_kickoff_world_state("foul_pen", "home", "away", tuple(players), pitch)
    for candidate_seed in range(200):
        mod_players = tuple(
            p.model_copy(
                update={
                    "x": 96.0,
                    "y": 34.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "action_state": ActionLifecycleState(
                        action_id="tkl_1",
                        phase=ActionPhase.EXECUTING,
                        phase_ticks_remaining=1,
                        action=TackleAction(target_player_id="home_10", timing_tick=1),
                    ),
                }
            )
            if p.player_id == "away_02"
            else (
                p.model_copy(update={"x": 95.2, "y": 34.0, "vx": 0.0, "vy": 0.0})
                if p.player_id == "home_10"
                else p
            )
            for p in players
        )
        live = w_kick_base.model_copy(
            update={
                "tick": 1,
                "players": mod_players,
                "play_phase": MatchPlayPhase.LIVE,
                "restart": None,
                "ball": w_kick_base.ball.model_copy(
                    update={"x": 95.0, "y": 34.0, "possession_state": BallPossessionState.CONTROLLED, "owner_id": "home_10"}
                ),
            }
        )
        rules = RulesConfig(
            tackle_foul_base_prob=1.0,
            tackle_from_behind_foul_prob=1.0,
            tackle_miss_ball_foul_prob=1.0,
            yellow_card_severity_threshold=0.0,
            red_card_severity_threshold=0.99,
        )
        res = check_fouls_and_cards(live, live, pitch, physics, rules, candidate_seed)
        if res.foul_committed and res.card_issued == CardType.YELLOW:
            chosen_seed = candidate_seed
            assert res.is_penalty is True
            assert res.world.restart is not None
            assert res.world.restart.restart_type == RestartType.PENALTY
            assert res.world.restart.team_id == "home"
            assert res.world.restart.spot == pitch.east_penalty_spot
            assert any(ev.event_type == MatchEventType.FOUL for ev in res.events)
            assert any(ev.event_type == MatchEventType.CARD for ev in res.events)
            assert any(ev.event_type == MatchEventType.PENALTY_KICK for ev in res.events)

            # Second cautionable foul by the same defender issues SECOND_YELLOW_RED and SENT_OFF.
            re_live = res.world.model_copy(
                update={
                    "tick": 2,
                    "play_phase": MatchPlayPhase.LIVE,
                    "restart": None,
                    "ball": live.ball,
                    "players": tuple(
                        p.model_copy(
                            update={
                                "action_state": ActionLifecycleState(
                                    action_id="tkl_2",
                                    phase=ActionPhase.EXECUTING,
                                    phase_ticks_remaining=1,
                                    action=TackleAction(target_player_id="home_10", timing_tick=2),
                                )
                            }
                        )
                        if p.player_id == "away_02"
                        else p
                        for p in res.world.players
                    ),
                }
            )
            res2 = check_fouls_and_cards(re_live, re_live, pitch, physics, rules, candidate_seed)
            assert res2.foul_committed is True
            assert res2.card_issued == CardType.SECOND_YELLOW_RED
            sent_off = res2.world.get_player("away_02")
            assert sent_off is not None and sent_off.availability == PlayerAvailability.SENT_OFF
            assert sent_off.red_card is True and sent_off.yellow_cards == 2
            break
    assert chosen_seed is not None

    # Penalty taker shoots at goal under RuleBasedPolicy when RESTART activates on the penalty spot.
    from agents.observations import ObservationConfig, build_agent_observation
    from agents.memory import AgentMemory
    from tactics.instructions import TeamInstruction

    pen_world = res.world.model_copy(update={"play_phase": MatchPlayPhase.RESTART})
    taker = pen_world.get_player(pen_world.restart.taker_id)  # type: ignore[union-attr]
    assert taker is not None
    placed_taker = taker.model_copy(update={"x": pitch.east_penalty_spot.x, "y": pitch.east_penalty_spot.y})
    pen_obs = build_agent_observation(placed_taker, pen_world, AgentMemory(), pitch, ObservationConfig())
    shot = RuleBasedPolicy(pitch, physics).select_action(pen_obs, TeamInstruction(), AgentMemory())
    assert shot.action_type == ActionType.SHOOT


def test_manual_and_automatic_substitutions_with_replay_parity() -> None:
    pitch = Pitch()
    players = create_twenty_two_players("home", "away", pitch=pitch)
    # Give home_06 low stamina (< 32.0) and a bench midfielder home_bench_1.
    tired_players = tuple(
        p.model_copy(update={"stamina": 24.0}) if p.player_id == "home_06" else p
        for p in players
    )
    bench_sub = PlayerState(
        player_id="home_sub_1",
        team_id="home",
        role=PlayerRole.CM,
        x=0.0,
        y=0.0,
        stamina=100.0,
    )
    base_world = create_kickoff_world_state("sub_match", "home", "away", tired_players, pitch).model_copy(
        update={
            "bench_players": {"home": (bench_sub,)},
            "substitutions_used": {"home": 0, "away": 0},
        }
    )

    # Disallow substitution of sent-off player or exhausted quota.
    assert can_substitute(base_world, "home", "home_06", "home_sub_1", max_substitutions=0) == "substitution_quota_exhausted"
    sub_res = apply_substitution(base_world, "home", "home_06", "home_sub_1", reason="tactical")
    assert sub_res.substituted is True
    assert sub_res.world.get_player("home_06") is None
    assert sub_res.world.get_player("home_sub_1") is not None
    assert sub_res.world.substitutions_used["home"] == 1
    assert len(sub_res.world.players) == 22
    assert sub_res.world.substituted_players["home"][0].availability == PlayerAvailability.SUBSTITUTED
    assert any(ev.event_type == MatchEventType.SUBSTITUTION for ev in sub_res.events)

    # Stoppage triggers automatic stamina substitution with lossless replay verification!
    stoppage_world = base_world.model_copy(
        update={
            "play_phase": MatchPlayPhase.STOPPAGE,
            "restart": RestartState(
                restart_type=RestartType.THROW_IN,
                team_id="home",
                spot=Position2D(x=52.5, y=0.0),
                taker_id="home_06",
            ),
        }
    )
    cfg = SimulationConfig(seed=31)
    agents = create_utility_agents(tired_players, pitch=pitch, physics=cfg.physics)
    bench_agent = PlayerAgent(
        player_id=bench_sub.player_id,
        team_id=bench_sub.team_id,
        role=bench_sub.role,
        policy=RuleBasedPolicy(pitch=pitch, physics=cfg.physics),
        pitch=pitch,
    )
    engine = SimulationEngine(
        initial_world=stoppage_world,
        agents=agents,
        config=cfg,
        pitch=pitch,
        bench_agents={bench_sub.player_id: bench_agent},
    )
    meta = ReproducibilityMetadata(
        match_id="sub_match",
        seed=31,
        engine_version=cfg.engine_version,
        physics_config_version=cfg.physics_config_version,
        rule_config_version=cfg.rule_config_version,
        dt_seconds=cfg.timing.dt_seconds,
        config=cfg,
        home_team_id="home",
        away_team_id="away",
        home_formation=FormationName.FOUR_THREE_THREE,
        away_formation=FormationName.FOUR_THREE_THREE,
        home_lineup=tuple(p.player_id for p in tired_players if p.team_id == "home"),
        away_lineup=tuple(p.player_id for p in tired_players if p.team_id == "away"),
    )
    recorder = ReplayRecorder(meta, stoppage_world, hash_interval_ticks=10)
    sub_events = []
    for tick in range(25):
        snap_before_instr = engine.active_instructions
        res = engine.step()
        recorder.record_tick(tick, res, snap_before_instr)
        sub_events.extend(ev for ev in res.events if ev.event_type == MatchEventType.SUBSTITUTION)

    assert len(sub_events) == 1
    assert sub_events[0].player_id == "home_06"
    assert sub_events[0].target_player_id == "home_sub_1"
    assert engine.world.get_player("home_sub_1") is not None

    replay = recorder.finalize(engine.world)
    verify = replay_recorded_match(replay)
    assert verify.matched is True, verify.divergence_reason

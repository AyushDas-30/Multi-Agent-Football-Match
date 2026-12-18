"""Authoritative match simulation engine with simultaneous snapshot observation."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from agents.base import BasePlayerAgent
from agents.memory import ActionOutcomeSummary
from agents.observations import AgentObservation
from simulation.actions.execution import KICK_ACTION_TYPES, resolve_actions
from simulation.actions.schemas import Action, GoalkeeperAction, GoalkeeperActionKind
from simulation.actions.validation import validate_actions
from simulation.ball_state import BallPossessionState
from simulation.config import SimulationConfig
from simulation.events.schemas import MatchEvent, MatchEventType
from simulation.physics.ball import step_ball_physics, sync_controlled_ball
from simulation.physics.collisions import resolve_player_collisions
from simulation.physics.movement import (
    MovementCommand,
    step_player_movement,
    step_player_stamina,
)
from simulation.physics.possession import BallContactRecord, resolve_possession
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerState
from simulation.rules.boundaries import activate_pending_restart, check_pitch_boundaries
from simulation.rules.fouls import check_fouls_and_cards
from simulation.rules.goals import check_goal_scored
from simulation.rules.offside import check_offside, evaluate_pass_offside_candidates
from simulation.rules.periods import update_match_clock
from simulation.rules.substitutions import check_automatic_substitutions
from simulation.world_state import MatchPeriod, MatchPlayPhase, WorldState
from tactics.instructions import TeamInstruction


class TacticalControllerProtocol(Protocol):
    """Protocol for team-level tactical controllers reviewed on schedule."""

    def review_if_due(self, snapshot: WorldState) -> TeamInstruction:
        """Return active TeamInstruction for this team at snapshot."""


class TickResult(BaseModel):
    """Observable outcome of advancing the simulation engine by one physics tick."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    world: WorldState
    events: tuple[MatchEvent, ...] = ()
    proposed_actions: dict[str, Action] = {}
    decision_player_ids: tuple[str, ...] = ()
    contacts: tuple[BallContactRecord, ...] = ()


def _is_kick_like(action: Action) -> bool:
    if action.action_type in KICK_ACTION_TYPES:
        return True
    return (
        isinstance(action, GoalkeeperAction)
        and action.kind == GoalkeeperActionKind.DISTRIBUTION
    )


def is_player_decision_due(
    player: PlayerState, world: WorldState, config: SimulationConfig
) -> bool:
    """Return True when player is active, eligible under §9.4, and due to decide."""
    if player.availability != PlayerAvailability.AVAILABLE:
        return False
    if not player.action_state.can_voluntarily_cancel:
        return False
    return (world.tick % config.timing.player_decision_interval_ticks) == 0


def _index_agents(
    agents: Sequence[BasePlayerAgent] | Mapping[str, BasePlayerAgent],
) -> dict[str, BasePlayerAgent]:
    if isinstance(agents, Mapping):
        return {agent.player_id: agent for agent in agents.values()}
    return {agent.player_id: agent for agent in agents}


class SimulationEngine:
    """Authoritative tick-by-tick match simulator preserving snapshot consistency."""

    def __init__(
        self,
        initial_world: WorldState,
        agents: Sequence[BasePlayerAgent] | Mapping[str, BasePlayerAgent],
        config: SimulationConfig | None = None,
        pitch: Pitch | None = None,
        controllers: Mapping[str, TacticalControllerProtocol] | None = None,
        team_instructions: Mapping[str, TeamInstruction] | None = None,
        auto_activate_restarts: bool = True,
        bench_agents: Sequence[BasePlayerAgent] | Mapping[str, BasePlayerAgent] | None = None,
    ) -> None:
        self.world = initial_world
        self._agents = _index_agents(agents)
        self._bench_agents = _index_agents(bench_agents) if bench_agents is not None else {}
        self._agents.update(self._bench_agents)
        self._sorted_agent_ids = tuple(sorted(self._agents.keys()))
        self.config = config or SimulationConfig()
        self.pitch = pitch or Pitch(config=self.config.pitch)
        self._controllers = dict(controllers) if controllers else {}
        self._instructions = {
            initial_world.home_team_id: TeamInstruction(),
            initial_world.away_team_id: TeamInstruction(),
        }
        if team_instructions:
            self._instructions.update(team_instructions)
        self.auto_activate_restarts = auto_activate_restarts
        self._continuous_actions: dict[str, Action] = {}
        self._recent_events: list[MatchEvent] = []

    @property
    def active_instructions(self) -> dict[str, TeamInstruction]:
        """Return a shallow copy of the current team tactical instructions."""
        return dict(self._instructions)

    def apply_external_world_update(self, world: WorldState) -> None:
        """Apply an external period/restart state transition and clear continuous cache."""
        self.world = world
        self._continuous_actions.clear()

    def create_snapshot(self) -> WorldState:
        """Return the immutable authoritative WorldState snapshot for this tick."""
        return self.world

    def _resolve_instructions(self, snapshot: WorldState) -> dict[str, TeamInstruction]:
        resolved = dict(self._instructions)
        for team_id in sorted(self._controllers.keys()):
            resolved[team_id] = self._controllers[team_id].review_if_due(snapshot)
        self._instructions = resolved
        return resolved

    def schedule_or_continue(
        self,
        player: PlayerState,
        observation: AgentObservation,
        instruction: TeamInstruction,
        snapshot: WorldState,
    ) -> tuple[Action | None, bool]:
        """Run decide() if due & eligible, else continue non-kick movement."""
        agent = self._agents[player.player_id]
        if is_player_decision_due(player, snapshot, self.config):
            action = agent.decide(observation, instruction)
            if _is_kick_like(action) or not player.action_state.can_voluntarily_cancel:
                self._continuous_actions.pop(player.player_id, None)
            else:
                self._continuous_actions[player.player_id] = action
            return (action, True)

        if player.action_state.is_busy:
            return (None, False)
        continued = self._continuous_actions.get(player.player_id)
        return (continued, False)

    def collect_simultaneous_actions(
        self, snapshot: WorldState, instructions: dict[str, TeamInstruction]
    ) -> tuple[dict[str, Action], dict[str, AgentObservation], tuple[str, ...]]:
        """Observe consistent snapshot across all agents before collecting actions."""
        observations: dict[str, AgentObservation] = {}
        recent = tuple(self._recent_events[-10:])
        for player_id in self._sorted_agent_ids:
            player = snapshot.get_player(player_id)
            if player is None or player.availability != PlayerAvailability.AVAILABLE:
                continue
            observations[player_id] = self._agents[player_id].observe(snapshot)
            if recent and hasattr(observations[player_id], "recent_events"):
                observations[player_id] = observations[player_id].model_copy(
                    update={"recent_events": recent[-5:]}
                )

        proposed: dict[str, Action] = {}
        decided_ids: list[str] = []
        for player_id in sorted(observations.keys()):
            player = snapshot.get_player(player_id)
            assert player is not None
            action, decided = self.schedule_or_continue(
                player, observations[player_id], instructions[player.team_id], snapshot
            )
            if action is not None:
                proposed[player_id] = action
            if decided:
                decided_ids.append(player_id)
        return (proposed, observations, tuple(decided_ids))

    def _step_players_physics(
        self,
        players: tuple[PlayerState, ...],
        commands: dict[str, MovementCommand],
        dt: float,
    ) -> tuple[PlayerState, ...]:
        moved: list[PlayerState] = []
        for player in players:
            stepped = step_player_movement(
                player, commands.get(player.player_id), self.pitch, self.config.physics, dt
            )
            moved.append(step_player_stamina(stepped, self.config.physics, dt))
        return resolve_player_collisions(
            tuple(moved), self.pitch, self.config.physics.player_radius_m
        )

    def _step_ball(
        self, world: WorldState, updated_players: tuple[PlayerState, ...], dt: float
    ):
        ball = world.ball
        if ball.possession_state == BallPossessionState.CONTROLLED and ball.owner_id is not None:
            owner = next((p for p in updated_players if p.player_id == ball.owner_id), None)
            if owner is not None:
                return sync_controlled_ball(
                    ball, owner, self.config.physics.ball_carry_offset_m
                )
        return step_ball_physics(ball, self.config.physics, dt)

    def _update_agent_memories(
        self,
        observations: dict[str, AgentObservation],
        proposed: dict[str, Action],
        rejected_ids: set[str],
        tick: int,
    ) -> None:
        for player_id in sorted(proposed.keys()):
            agent = self._agents.get(player_id)
            obs = observations.get(player_id)
            if agent is None or obs is None:
                continue
            action = proposed[player_id]
            summary = ActionOutcomeSummary(
                tick=tick,
                action_type=action.action_type,
                succeeded=player_id not in rejected_ids,
            )
            agent.update_memory(obs, action, summary)

    def _run_physics_and_possession(
        self,
        snapshot: WorldState,
        exec_world: WorldState,
        commands: dict[str, MovementCommand],
        dt: float,
    ) -> tuple[WorldState, tuple[BallContactRecord, ...]]:
        pre_physics_ball = exec_world.ball
        moved_players = self._step_players_physics(exec_world.players, commands, dt)
        stepped_ball = self._step_ball(exec_world, moved_players, dt)
        poss_res = resolve_possession(
            ball=stepped_ball,
            players=moved_players,
            physics=self.config.physics,
            dt=dt,
            seed=self.config.seed,
            tick=snapshot.tick,
            pre_step_ball=pre_physics_ball,
            pre_step_players=snapshot.players,
        )
        post_phys_world = exec_world.model_copy(
            update={"players": moved_players, "ball": poss_res.ball}
        )
        return (post_phys_world, poss_res.contacts)

    def _ensure_substitute_agent(self, incoming_id: str, world: WorldState) -> None:
        if incoming_id in self._agents:
            return
        from agents.player_agent import PlayerAgent
        from agents.policies.rule_based import RuleBasedPolicy

        player = world.get_player(incoming_id)
        if player is None:
            return
        self._agents[incoming_id] = PlayerAgent(
            player_id=player.player_id,
            team_id=player.team_id,
            role=player.role,
            policy=RuleBasedPolicy(pitch=self.pitch, physics=self.config.physics),
            pitch=self.pitch,
        )
        self._sorted_agent_ids = tuple(sorted(self._agents.keys()))

    def _run_rules_and_clock(
        self,
        pre_physics_ball,
        post_phys_world: WorldState,
        snapshot: WorldState,
        contacts: tuple[BallContactRecord, ...],
        exec_events: tuple[MatchEvent, ...],
    ) -> tuple[WorldState, tuple[MatchEvent, ...]]:
        rules_cfg = self.config.rules
        events: list[MatchEvent] = []
        working = post_phys_world

        if rules_cfg.enable_offside:
            off_res = check_offside(working, contacts, self.pitch)
            working = off_res.world
            events.extend(off_res.events)

        goal_res = check_goal_scored(
            pre_physics_ball, working, self.pitch, self.config.physics
        )
        working = goal_res.world
        events.extend(goal_res.events)

        bnd_res = check_pitch_boundaries(
            pre_physics_ball, working, self.pitch, self.config.physics
        )
        working = bnd_res.world
        events.extend(bnd_res.events)

        if rules_cfg.enable_fouls_and_cards and working.play_phase == MatchPlayPhase.LIVE:
            foul_res = check_fouls_and_cards(
                working, snapshot, self.pitch, self.config.physics, rules_cfg, self.config.seed
            )
            working = foul_res.world
            events.extend(foul_res.events)

        if rules_cfg.enable_offside and working.play_phase == MatchPlayPhase.LIVE:
            kick_evt = next(
                (
                    ev
                    for ev in exec_events
                    if ev.event_type in {MatchEventType.PASS, MatchEventType.CLEARANCE, MatchEventType.SHOT}
                ),
                None,
            )
            if kick_evt is not None:
                pending_off = evaluate_pass_offside_candidates(
                    snapshot, kick_evt, self.pitch, margin_m=rules_cfg.offside_margin_m
                )
                working = working.model_copy(update={"pending_offside": pending_off})

        if rules_cfg.enable_substitutions:
            sub_res = check_automatic_substitutions(working, rules_cfg)
            working = sub_res.world
            events.extend(sub_res.events)
            for _, in_id in sub_res.swapped_pairs:
                self._ensure_substitute_agent(in_id, working)

        clock_res = update_match_clock(working, self.config.timing, self.pitch)
        next_world = clock_res.world.model_copy(
            update={
                "tick": snapshot.tick + 1,
                "sequence_number": snapshot.sequence_number + 1,
            }
        )
        return (next_world, tuple(events) + clock_res.events)

    def step(self) -> TickResult:
        """Advance the entire simulation deterministically by one fixed tick."""
        if self.world.play_phase == MatchPlayPhase.FULL_TIME:
            return TickResult(world=self.world)
        if (
            self.auto_activate_restarts
            and self.world.play_phase == MatchPlayPhase.STOPPAGE
            and self.world.clock.period in {MatchPeriod.FIRST_HALF, MatchPeriod.SECOND_HALF}
        ):
            self.world = activate_pending_restart(self.world, place_taker=True)
            self._continuous_actions.clear()

        snapshot = self.create_snapshot()
        dt = self.config.timing.dt_seconds
        instructions = self._resolve_instructions(snapshot)
        proposed, observations, decided_ids = self.collect_simultaneous_actions(
            snapshot, instructions
        )
        validation = validate_actions(proposed, snapshot, self.pitch, self.config.physics)
        exec_res = resolve_actions(
            validation.accepted_actions, snapshot, self.config, self.pitch
        )
        post_phys_world, contacts = self._run_physics_and_possession(
            snapshot, exec_res.world, exec_res.movement_commands, dt
        )
        next_world, rule_events = self._run_rules_and_clock(
            exec_res.world.ball, post_phys_world, snapshot, contacts, exec_res.events
        )
        if next_world.play_phase in {MatchPlayPhase.STOPPAGE, MatchPlayPhase.FULL_TIME}:
            self._continuous_actions.clear()

        all_events = validation.rejected_events + exec_res.events + rule_events
        self._recent_events = (self._recent_events + list(all_events))[-50:]
        rejected_ids = {
            evt.player_id for evt in validation.rejected_events if evt.player_id is not None
        }
        self._update_agent_memories(observations, proposed, rejected_ids, snapshot.tick)
        self.world = next_world
        return TickResult(
            world=next_world,
            events=all_events,
            proposed_actions=proposed,
            decision_player_ids=decided_ids,
            contacts=contacts,
        )

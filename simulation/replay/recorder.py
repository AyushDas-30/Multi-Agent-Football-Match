"""Deterministic state hashing, replay recording, and file persistence (§16.1)."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from simulation.actions.schemas import Action
from simulation.engine import TickResult
from simulation.events.schemas import MatchEvent
from simulation.replay.schemas import (
    ManualSubstitutionInput,
    MatchReplay,
    RecordedTickInputs,
    ReproducibilityMetadata,
    StateHashRecord,
)
from simulation.world_state import WorldState
from tactics.instructions import TeamInstruction


def hash_world_state(world: WorldState) -> str:
    """Compute canonical SHA-256 hex digest of an authoritative WorldState."""
    payload = json.dumps(
        world.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ReplayRecorder:
    """Records tick-indexed actions, instructions, events, and periodic state hashes."""

    def __init__(
        self,
        metadata: ReproducibilityMetadata,
        initial_world: WorldState,
        hash_interval_ticks: int = 20,
    ) -> None:
        if hash_interval_ticks < 1:
            raise ValueError("hash_interval_ticks must be at least 1.")
        self.metadata = metadata
        self.initial_world = initial_world
        self.hash_interval_ticks = hash_interval_ticks
        self._tick_inputs: list[RecordedTickInputs] = []
        self._state_hashes: list[StateHashRecord] = []
        self._events: list[MatchEvent] = []
        self._last_instructions: dict[str, TeamInstruction] | None = None

    def record_tick(
        self,
        tick: int,
        result: TickResult,
        active_instructions: dict[str, TeamInstruction],
        pre_step_events: tuple[MatchEvent, ...] = (),
        second_half_started: bool = False,
        manual_substitutions: tuple[ManualSubstitutionInput, ...] = (),
    ) -> None:
        """Record one completed tick's decided inputs, emitted events, and optional hash."""
        decided_actions: dict[str, Action] = {
            player_id: result.proposed_actions[player_id]
            for player_id in result.decision_player_ids
            if player_id in result.proposed_actions
        }
        changed_instructions = (
            dict(active_instructions)
            if self._last_instructions is None or active_instructions != self._last_instructions
            else {}
        )
        if changed_instructions:
            self._last_instructions = dict(active_instructions)

        self._tick_inputs.append(
            RecordedTickInputs(
                tick=tick,
                actions=decided_actions,
                instructions=changed_instructions,
                substitutions=manual_substitutions,
                second_half_started=second_half_started,
            )
        )
        self._events.extend(pre_step_events)
        self._events.extend(result.events)

        if tick % self.hash_interval_ticks == 0:
            self._state_hashes.append(
                StateHashRecord(tick=tick, state_hash=hash_world_state(result.world))
            )

    def finalize(
        self,
        final_world: WorldState,
        *,
        pending_substitutions: tuple[ManualSubstitutionInput, ...] = (),
        pending_events: tuple[MatchEvent, ...] = (),
    ) -> MatchReplay:
        """Assemble immutable MatchReplay safely without mutating recorder state."""
        hashes = list(self._state_hashes)
        if self._tick_inputs and not pending_substitutions:
            last_tick = self._tick_inputs[-1].tick
            if not hashes or hashes[-1].tick != last_tick:
                hashes.append(
                    StateHashRecord(tick=last_tick, state_hash=hash_world_state(final_world))
                )
        return MatchReplay(
            metadata=self.metadata,
            initial_world=self.initial_world,
            tick_inputs=tuple(self._tick_inputs),
            state_hashes=tuple(hashes),
            events=tuple(self._events) + tuple(pending_events),
            pending_substitutions=tuple(pending_substitutions),
            final_world=final_world,
        )


def save_replay(replay: MatchReplay, path: str | Path) -> Path:
    """Serialize MatchReplay to JSON (or gzipped JSON when ending in .gz)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = replay.model_dump_json(indent=2)
    if target.suffix == ".gz":
        with gzip.open(target, "wt", encoding="utf-8") as handle:
            handle.write(serialized)
    else:
        target.write_text(serialized, encoding="utf-8")
    return target


def load_replay(path: str | Path) -> MatchReplay:
    """Load and validate a serialized MatchReplay from .json or .json.gz."""
    source = Path(path)
    if source.suffix == ".gz":
        with gzip.open(source, "rt", encoding="utf-8") as handle:
            raw = handle.read()
    else:
        raw = source.read_text(encoding="utf-8")
    return MatchReplay.model_validate_json(raw)

"""Formation templates and 22-player kick-off placement."""

from enum import Enum
import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simulation.coordinates import (
    FiniteFloat,
    Position2D,
    TeamSide,
    attacking_frame_to_world,
    team_attacks_positive_x,
)
from simulation.pitch import Pitch
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState


class FormationName(str, Enum):
    """Supported baseline team formations."""

    FOUR_THREE_THREE = "4-3-3"
    FOUR_FOUR_TWO = "4-4-2"


class FormationSlot(BaseModel):
    """Single positional slot in an attacking-right normalized half-pitch frame."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot_index: int = Field(ge=0, le=10)
    role: PlayerRole
    x_ratio: FiniteFloat = Field(gt=0.0, lt=0.5)
    y_ratio: FiniteFloat = Field(gt=0.0, lt=1.0)


class FormationTemplate(BaseModel):
    """Validated 11-player formation template."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: FormationName
    slots: tuple[FormationSlot, ...]

    @model_validator(mode="after")
    def _validate_eleven_slots(self) -> "FormationTemplate":
        if len(self.slots) != 11:
            raise ValueError("FormationTemplate must contain exactly 11 slots.")
        indices = [slot.slot_index for slot in self.slots]
        if set(indices) != set(range(11)):
            raise ValueError("FormationTemplate slot_index values must span 0..10.")
        gk_slots = [slot for slot in self.slots if slot.role == PlayerRole.GK]
        if len(gk_slots) != 1 or gk_slots[0].slot_index != 0:
            raise ValueError("FormationTemplate requires exactly one GK at slot_index 0.")
        return self


FORMATION_TEMPLATES: dict[FormationName, FormationTemplate] = {
    FormationName.FOUR_THREE_THREE: FormationTemplate(
        name=FormationName.FOUR_THREE_THREE,
        slots=(
            FormationSlot(slot_index=0, role=PlayerRole.GK, x_ratio=0.04, y_ratio=0.50),
            FormationSlot(slot_index=1, role=PlayerRole.LB, x_ratio=0.18, y_ratio=0.82),
            FormationSlot(slot_index=2, role=PlayerRole.CB, x_ratio=0.16, y_ratio=0.62),
            FormationSlot(slot_index=3, role=PlayerRole.CB, x_ratio=0.16, y_ratio=0.38),
            FormationSlot(slot_index=4, role=PlayerRole.RB, x_ratio=0.18, y_ratio=0.18),
            FormationSlot(slot_index=5, role=PlayerRole.CDM, x_ratio=0.27, y_ratio=0.50),
            FormationSlot(slot_index=6, role=PlayerRole.CM, x_ratio=0.31, y_ratio=0.68),
            FormationSlot(slot_index=7, role=PlayerRole.CM, x_ratio=0.31, y_ratio=0.32),
            FormationSlot(slot_index=8, role=PlayerRole.LW, x_ratio=0.40, y_ratio=0.78),
            FormationSlot(slot_index=9, role=PlayerRole.ST, x_ratio=0.40, y_ratio=0.50),
            FormationSlot(slot_index=10, role=PlayerRole.RW, x_ratio=0.40, y_ratio=0.22),
        ),
    ),
    FormationName.FOUR_FOUR_TWO: FormationTemplate(
        name=FormationName.FOUR_FOUR_TWO,
        slots=(
            FormationSlot(slot_index=0, role=PlayerRole.GK, x_ratio=0.04, y_ratio=0.50),
            FormationSlot(slot_index=1, role=PlayerRole.LB, x_ratio=0.18, y_ratio=0.82),
            FormationSlot(slot_index=2, role=PlayerRole.CB, x_ratio=0.16, y_ratio=0.62),
            FormationSlot(slot_index=3, role=PlayerRole.CB, x_ratio=0.16, y_ratio=0.38),
            FormationSlot(slot_index=4, role=PlayerRole.RB, x_ratio=0.18, y_ratio=0.18),
            FormationSlot(slot_index=5, role=PlayerRole.LM, x_ratio=0.30, y_ratio=0.82),
            FormationSlot(slot_index=6, role=PlayerRole.CM, x_ratio=0.29, y_ratio=0.60),
            FormationSlot(slot_index=7, role=PlayerRole.CM, x_ratio=0.29, y_ratio=0.40),
            FormationSlot(slot_index=8, role=PlayerRole.RM, x_ratio=0.30, y_ratio=0.18),
            FormationSlot(slot_index=9, role=PlayerRole.ST, x_ratio=0.40, y_ratio=0.60),
            FormationSlot(slot_index=10, role=PlayerRole.ST, x_ratio=0.40, y_ratio=0.40),
        ),
    ),
}


def get_formation_template(formation: FormationName | str) -> FormationTemplate:
    """Look up a validated formation template by enum or formation string."""
    key = FormationName(formation)
    return FORMATION_TEMPLATES[key]


def resolve_slot_position(
    slot: FormationSlot,
    pitch: Pitch,
    side: TeamSide,
    home_attacks_positive_x: bool,
) -> Position2D:
    """Convert a normalized attacking-frame formation slot into world coordinates."""
    attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
    attack_frame_pos = Position2D(
        x=slot.x_ratio * pitch.length_m,
        y=slot.y_ratio * pitch.width_m,
    )
    return attacking_frame_to_world(
        attack_frame_pos,
        attacks_positive_x=attacks_pos,
        length_m=pitch.length_m,
        width_m=pitch.width_m,
    )


def create_team_players(
    team_id: str,
    formation: FormationName | str,
    pitch: Pitch,
    side: TeamSide,
    home_attacks_positive_x: bool = True,
    constraints: MovementConstraints | None = None,
) -> tuple[PlayerState, ...]:
    """Initialize 11 PlayerState records in formation for one team."""
    template = get_formation_template(formation)
    attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
    facing = 0.0 if attacks_pos else math.pi
    active_constraints = constraints or MovementConstraints()
    players: list[PlayerState] = []
    for slot in template.slots:
        pos = resolve_slot_position(slot, pitch, side, home_attacks_positive_x)
        players.append(
            PlayerState(
                player_id=f"{team_id}_{slot.slot_index:02d}",
                team_id=team_id,
                role=slot.role,
                x=pos.x,
                y=pos.y,
                facing_angle=facing,
                movement_constraints=active_constraints,
            )
        )
    return tuple(players)


def create_twenty_two_players(
    home_team_id: str,
    away_team_id: str,
    pitch: Pitch,
    home_formation: FormationName | str = FormationName.FOUR_THREE_THREE,
    away_formation: FormationName | str = FormationName.FOUR_THREE_THREE,
    home_attacks_positive_x: bool = True,
    constraints: MovementConstraints | None = None,
) -> tuple[PlayerState, ...]:
    """Initialize all 22 players (11 Home + 11 Away) in formation."""
    home_players = create_team_players(
        team_id=home_team_id,
        formation=home_formation,
        pitch=pitch,
        side=TeamSide.HOME,
        home_attacks_positive_x=home_attacks_positive_x,
        constraints=constraints,
    )
    away_players = create_team_players(
        team_id=away_team_id,
        formation=away_formation,
        pitch=pitch,
        side=TeamSide.AWAY,
        home_attacks_positive_x=home_attacks_positive_x,
        constraints=constraints,
    )
    return home_players + away_players

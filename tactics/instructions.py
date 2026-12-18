"""Team-level tactical instruction contracts (Section 10.2)."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat
from tactics.formations import FormationName
from tactics.roles import PlayerRoleInstruction


class TacticalMode(str, Enum):
    """High-level team tactical posture adapted with hysteresis."""

    BALANCED = "balanced"
    HIGH_PRESS = "high_press"
    LOW_BLOCK = "low_block"


class BuildUpStyle(str, Enum):
    """Team build-up tempo and passing directness."""

    SHORT = "short"
    BALANCED = "balanced"
    DIRECT = "direct"


class TransitionStyle(str, Enum):
    """Post-turnover tactical transition directive."""

    COUNTER_PRESS = "counter_press"
    REGROUP = "regroup"
    COUNTER_ATTACK = "counter_attack"


class TeamInstruction(BaseModel):
    """Normalized team-level tactical parameters passed to player agents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    formation: FormationName = FormationName.FOUR_THREE_THREE
    mode: TacticalMode = TacticalMode.BALANCED
    defensive_line: FiniteFloat = Field(default=0.50, ge=0.0, le=1.0)
    pressing_intensity: FiniteFloat = Field(default=0.55, ge=0.0, le=1.0)
    build_up: BuildUpStyle = BuildUpStyle.BALANCED
    attacking_width: FiniteFloat = Field(default=0.65, ge=0.0, le=1.0)
    transition: TransitionStyle = TransitionStyle.COUNTER_PRESS
    defensive_compactness: FiniteFloat = Field(default=0.60, ge=0.0, le=1.0)
    role_assignments: dict[str, PlayerRoleInstruction] = Field(default_factory=dict)

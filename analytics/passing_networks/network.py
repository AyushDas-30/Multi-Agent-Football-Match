"""Team passing network graph construction from authoritative MatchEvents (§15)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType


class PassNetworkNode(BaseModel):
    """Single player node positioned at average pass/action coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    mean_x_m: FiniteFloat
    mean_y_m: FiniteFloat
    passes_sent: int = Field(ge=0)
    passes_received: int = Field(ge=0)


class PassNetworkEdge(BaseModel):
    """Directed completed-pass link between two teammates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_player_id: str = Field(min_length=1)
    target_player_id: str = Field(min_length=1)
    pass_count: int = Field(ge=1)


class TeamPassingNetwork(BaseModel):
    """Directed passing network summary for one team."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: str = Field(min_length=1)
    total_completed_links: int = Field(ge=0)
    nodes: tuple[PassNetworkNode, ...] = ()
    edges: tuple[PassNetworkEdge, ...] = ()


def build_passing_network(
    events: Sequence[MatchEvent],
    team_id: str,
    player_names: Mapping[str, str] | None = None,
    *,
    min_edge_passes: int = 1,
) -> TeamPassingNetwork:
    """Build directed passing network from completed/targeted PASS events."""
    names = player_names or {}
    coords: dict[str, list[tuple[float, float]]] = defaultdict(list)
    sent: dict[str, int] = defaultdict(int)
    recv: dict[str, int] = defaultdict(int)
    links: dict[tuple[str, str], int] = defaultdict(int)

    for evt in events:
        if evt.team_id != team_id or evt.event_type != MatchEventType.PASS:
            continue
        src = evt.player_id
        dst = evt.target_player_id
        if src is None:
            continue
        if evt.start_position is not None:
            coords[src].append((evt.start_position.x, evt.start_position.y))
        sent[src] += 1
        if dst is not None and dst != src and evt.outcome != EventOutcome.FAILED:
            recv[dst] += 1
            links[(src, dst)] += 1
            if evt.end_position is not None:
                coords[dst].append((evt.end_position.x, evt.end_position.y))

    nodes: list[PassNetworkNode] = []
    for pid in sorted(set(coords.keys()) | set(sent.keys()) | set(recv.keys())):
        pts = coords.get(pid, [(52.5, 34.0)])
        mx = sum(x for x, _ in pts) / len(pts)
        my = sum(y for _, y in pts) / len(pts)
        nodes.append(
            PassNetworkNode(
                player_id=pid,
                player_name=names.get(pid, pid),
                mean_x_m=round(mx, 2),
                mean_y_m=round(my, 2),
                passes_sent=sent[pid],
                passes_received=recv[pid],
            )
        )

    edges = tuple(
        PassNetworkEdge(
            source_player_id=src,
            target_player_id=dst,
            pass_count=count,
        )
        for (src, dst), count in sorted(links.items(), key=lambda kv: (-kv[1], kv[0]))
        if count >= min_edge_passes
    )
    return TeamPassingNetwork(
        team_id=team_id,
        total_completed_links=sum(edge.pass_count for edge in edges),
        nodes=tuple(nodes),
        edges=edges,
    )

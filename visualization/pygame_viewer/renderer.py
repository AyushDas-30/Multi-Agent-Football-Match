"""Pygame 2D renderer consuming authoritative snapshots and events (§17.3, §18)."""

from __future__ import annotations

from collections.abc import Sequence
import math

import pygame

from simulation.ball_state import BallPossessionState
from simulation.coordinates import Position2D
from simulation.events.schemas import MatchEvent
from simulation.pitch import GoalMouth, Pitch, PitchBox
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.world_state import WorldState
from visualization.pygame_viewer.hud import HudSnapshot, build_hud_snapshot
from visualization.pygame_viewer.projection import PitchTransform, ViewportConfig

_BG_COLOR = (18, 24, 30)
_HUD_BG = (24, 32, 42)
_PANEL_BG = (22, 29, 38)
_BORDER_COLOR = (55, 70, 88)
_TURF_DARK = (33, 108, 56)
_TURF_LIGHT = (39, 120, 63)
_LINE_COLOR = (238, 244, 240)
_GOAL_FRAME_COLOR = (245, 248, 250)
_GOAL_NET_COLOR = (170, 190, 185)
_HOME_OUTFIELD = (52, 136, 238)
_HOME_GK = (235, 188, 54)
_AWAY_OUTFIELD = (222, 68, 72)
_AWAY_GK = (236, 122, 42)
_POSSESSION_RING = (255, 224, 72)
_TEXT_PRIMARY = (240, 244, 248)
_TEXT_MUTED = (166, 180, 194)
_GOAL_HIGHLIGHT = (98, 224, 132)


class PygameMatchRenderer:
    """Stateless 2D pitch renderer displaying authoritative WorldState snapshots."""

    def __init__(
        self,
        pitch: Pitch | None = None,
        viewport: ViewportConfig | None = None,
    ) -> None:
        pygame.font.init()
        self.pitch = pitch or Pitch()
        self.viewport = viewport or ViewportConfig()
        self.transform = PitchTransform(self.pitch, self.viewport)
        self._font_title = pygame.font.SysFont("sans", 22, bold=True)
        self._font_body = pygame.font.SysFont("sans", 16)
        self._font_small = pygame.font.SysFont("monospace", 13)

    def render_frame(
        self,
        surface: pygame.Surface,
        world: WorldState,
        recent_events: Sequence[MatchEvent] = (),
        *,
        paused: bool = False,
        speed: float = 1.0,
    ) -> HudSnapshot:
        """Render complete 2D pitch, goals, players, ball, HUD, and event feed."""
        surface.fill(_BG_COLOR)
        hud = build_hud_snapshot(world, recent_events, paused=paused, speed=speed)
        self._draw_pitch_and_markings(surface)
        self._draw_goals(surface)
        self._draw_players(surface, world)
        self._draw_ball(surface, world)
        self._draw_hud(surface, hud)
        self._draw_event_panel(surface, hud)
        return hud

    def _draw_pitch_and_markings(self, surface: pygame.Surface) -> None:
        pitch_rect = pygame.Rect(
            self.transform.origin_x,
            self.transform.origin_y,
            self.transform.pitch_pixel_width,
            self.transform.pitch_pixel_height,
        )
        pygame.draw.rect(surface, _TURF_DARK, pitch_rect)
        stripe_count = 10
        stripe_w = self.pitch.length_m / stripe_count
        for idx in range(0, stripe_count, 2):
            sx, sy, sw, sh = self.transform.box_to_screen_rect(
                idx * stripe_w, (idx + 1) * stripe_w, 0.0, self.pitch.width_m
            )
            pygame.draw.rect(surface, _TURF_LIGHT, (sx, sy, sw, sh))

        pygame.draw.rect(surface, _LINE_COLOR, pitch_rect, width=2)
        top_mid = self.transform.world_to_screen(Position2D(x=self.pitch.halfway_x, y=self.pitch.width_m))
        bot_mid = self.transform.world_to_screen(Position2D(x=self.pitch.halfway_x, y=0.0))
        pygame.draw.line(surface, _LINE_COLOR, top_mid, bot_mid, width=2)

        center_px = self.transform.world_to_screen(self.pitch.center)
        circle_r = self.transform.meters_to_pixels(self.pitch.config.center_circle_radius_m)
        pygame.draw.circle(surface, _LINE_COLOR, center_px, circle_r, width=2)
        pygame.draw.circle(surface, _LINE_COLOR, center_px, 4)
        self._draw_penalty_markings(surface)

    def _draw_box(self, surface: pygame.Surface, box: PitchBox) -> None:
        rect = self.transform.box_to_screen_rect(box.x_min, box.x_max, box.y_min, box.y_max)
        pygame.draw.rect(surface, _LINE_COLOR, rect, width=2)

    def _draw_penalty_markings(self, surface: pygame.Surface) -> None:
        self._draw_box(surface, self.pitch.west_penalty_area)
        self._draw_box(surface, self.pitch.east_penalty_area)
        self._draw_box(surface, self.pitch.west_goal_area)
        self._draw_box(surface, self.pitch.east_goal_area)
        for spot in (self.pitch.west_penalty_spot, self.pitch.east_penalty_spot):
            pygame.draw.circle(surface, _LINE_COLOR, self.transform.world_to_screen(spot), 3)

    def _draw_goal_mouth(self, surface: pygame.Surface, goal: GoalMouth, is_east: bool) -> None:
        depth_px = max(8, self.transform.meters_to_pixels(2.0))
        post_top = self.transform.world_to_screen(Position2D(x=goal.goal_line_x, y=goal.y_max))
        post_bot = self.transform.world_to_screen(Position2D(x=goal.goal_line_x, y=goal.y_min))
        rect_x = post_top[0] if is_east else post_top[0] - depth_px
        goal_rect = pygame.Rect(rect_x, post_top[1], depth_px, max(4, post_bot[1] - post_top[1]))
        pygame.draw.rect(surface, _GOAL_NET_COLOR, goal_rect, width=1)
        pygame.draw.rect(surface, _GOAL_FRAME_COLOR, goal_rect, width=2)
        pygame.draw.circle(surface, _GOAL_FRAME_COLOR, post_top, 3)
        pygame.draw.circle(surface, _GOAL_FRAME_COLOR, post_bot, 3)

    def _draw_goals(self, surface: pygame.Surface) -> None:
        self._draw_goal_mouth(surface, self.pitch.west_goal, is_east=False)
        self._draw_goal_mouth(surface, self.pitch.east_goal, is_east=True)

    def _player_color(self, player: PlayerState, world: WorldState) -> tuple[int, int, int]:
        is_home = player.team_id == world.home_team_id
        if player.role == PlayerRole.GK:
            return _HOME_GK if is_home else _AWAY_GK
        return _HOME_OUTFIELD if is_home else _AWAY_OUTFIELD

    def _draw_players(self, surface: pygame.Surface, world: WorldState) -> None:
        owner_id = world.ball_owner_id
        radius = self.viewport.player_radius_px
        for player in world.players:
            if player.availability != PlayerAvailability.AVAILABLE:
                continue
            center = self.transform.world_to_screen(player.position)
            if player.player_id == owner_id:
                pygame.draw.circle(
                    surface, _POSSESSION_RING, center, self.viewport.possession_ring_radius_px, width=3
                )
            color = self._player_color(player, world)
            pygame.draw.circle(surface, color, center, radius)
            pygame.draw.circle(surface, _TEXT_PRIMARY, center, radius, width=1)
            nose = (
                center[0] + int(round(math.cos(player.facing_angle) * (radius + 3))),
                center[1] - int(round(math.sin(player.facing_angle) * (radius + 3))),
            )
            pygame.draw.line(surface, _TEXT_PRIMARY, center, nose, width=2)
            label_num = player.player_id.rsplit("_", 1)[-1]
            txt = self._font_small.render(label_num, True, _TEXT_PRIMARY)
            surface.blit(txt, (center[0] - txt.get_width() // 2, center[1] - radius - 13))

    def _draw_ball(self, surface: pygame.Surface, world: WorldState) -> None:
        ball = world.ball
        cx, cy = self.transform.world_to_screen(ball.position)
        radius = self.transform.ball_radius_px(ball.height)
        pygame.draw.circle(surface, (15, 30, 18), (cx + 2, cy + 3), radius)
        ring_color = _POSSESSION_RING if ball.possession_state == BallPossessionState.CONTROLLED else (20, 20, 20)
        pygame.draw.circle(surface, (250, 250, 250), (cx, cy), radius)
        pygame.draw.circle(surface, ring_color, (cx, cy), radius, width=2)

    def _draw_hud(self, surface: pygame.Surface, hud: HudSnapshot) -> None:
        hud_rect = pygame.Rect(0, 0, self.viewport.window_width, self.viewport.hud_height_px)
        pygame.draw.rect(surface, _HUD_BG, hud_rect)
        pygame.draw.line(
            surface,
            _BORDER_COLOR,
            (0, self.viewport.hud_height_px),
            (self.viewport.window_width, self.viewport.hud_height_px),
            width=2,
        )
        score_surf = self._font_title.render(hud.score_text, True, _TEXT_PRIMARY)
        clock_surf = self._font_title.render(hud.clock_text, True, _POSSESSION_RING)
        poss_surf = self._font_body.render(hud.possession_text, True, _TEXT_PRIMARY)
        play_surf = self._font_body.render(hud.playback_text, True, _GOAL_HIGHLIGHT)
        hint_surf = self._font_small.render(
            "Space: Pause/Resume | +/-: Speed | Left/Right: Step Replay | R: Reset | Q: Quit",
            True,
            _TEXT_MUTED,
        )
        surface.blit(score_surf, (24, 12))
        surface.blit(clock_surf, (300, 12))
        surface.blit(poss_surf, (480, 15))
        surface.blit(play_surf, (self.viewport.window_width - play_surf.get_width() - 24, 15))
        surface.blit(hint_surf, (24, 52))

    def _draw_event_panel(self, surface: pygame.Surface, hud: HudSnapshot) -> None:
        panel_x = self.viewport.window_width - self.viewport.event_panel_width_px
        panel_rect = pygame.Rect(
            panel_x,
            self.viewport.hud_height_px,
            self.viewport.event_panel_width_px,
            self.viewport.window_height - self.viewport.hud_height_px,
        )
        pygame.draw.rect(surface, _PANEL_BG, panel_rect)
        pygame.draw.line(
            surface,
            _BORDER_COLOR,
            (panel_x, self.viewport.hud_height_px),
            (panel_x, self.viewport.window_height),
            width=2,
        )
        header = self._font_body.render("Match Events", True, _TEXT_PRIMARY)
        surface.blit(header, (panel_x + 14, self.viewport.hud_height_px + 14))
        for idx, line in enumerate(reversed(hud.event_lines)):
            color = _GOAL_HIGHLIGHT if "GOAL " in line else _TEXT_MUTED
            item = self._font_small.render(line, True, color)
            surface.blit(item, (panel_x + 14, self.viewport.hud_height_px + 46 + idx * 22))

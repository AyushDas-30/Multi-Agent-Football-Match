"""Screen 3: Lineup builder, player search/filters, validation, and profile preview (§17.2)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from backend.api.schemas.api_models import (
    MatchPreviewRequest,
    MatchPreviewResponse,
    PlayerSummary,
    TeamLineupSelection,
)
from tactics.formations import FormationName
from tactics.instructions import TeamInstruction
from visualization.desktop.client import BackendBridge, SavedLineupPreset
from visualization.desktop.screens.team_selection_screen import TeamSelectionConfig


class LineupBuilderScreen(QWidget):
    """Screen 3 interactive Starting XI builder with duplicate validation and profile view."""

    lineupsConfirmed = Signal(object, object)  # home TeamLineupSelection, away TeamLineupSelection

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._config: TeamSelectionConfig | None = None
        self._home_formation = FormationName.FOUR_THREE_THREE
        self._away_formation = FormationName.FOUR_THREE_THREE
        self._home_ids: list[str] = []
        self._away_ids: list[str] = []
        self._squad_cache: list[PlayerSummary] = []
        self._last_preview: MatchPreviewResponse | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        heading = QLabel("Starting XI & Player Detail Builder")
        heading.setStyleSheet("font-size: 18px; font-weight: bold;")
        root.addWidget(heading)

        top_bar = QHBoxLayout()
        self.side_combo = QComboBox()
        self.side_combo.addItem("Editing: Home XI", "home")
        self.side_combo.addItem("Editing: Away XI", "away")
        self.formation_combo = QComboBox()
        for form in FormationName:
            self.formation_combo.addItem(f"Formation {form.value}", form)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search player name or ID...")
        self.pos_combo = QComboBox()
        for pos in ("ALL", "GK", "DEF", "MID", "FWD"):
            self.pos_combo.addItem(pos, pos)

        top_bar.addWidget(self.side_combo)
        top_bar.addWidget(self.formation_combo)
        top_bar.addWidget(self.search_edit, stretch=1)
        top_bar.addWidget(self.pos_combo)
        root.addLayout(top_bar)

        mid_row = QHBoxLayout()
        squad_col = QVBoxLayout()
        squad_col.addWidget(QLabel("Available Club Players"))
        self.squad_list = QListWidget()
        self.assign_btn = QPushButton("Assign to Selected XI Slot")
        self.assign_btn.clicked.connect(self._assign_to_slot)
        squad_col.addWidget(self.squad_list)
        squad_col.addWidget(self.assign_btn)

        xi_col = QVBoxLayout()
        xi_col.addWidget(QLabel("Starting XI Slots (00-10)"))
        self.xi_list = QListWidget()
        xi_btns = QHBoxLayout()
        self.autofill_btn = QPushButton("Auto-Fill Best XI")
        self.autofill_btn.clicked.connect(self._autofill_current_team)
        self.save_preset_btn = QPushButton("Save Lineup Preset")
        self.save_preset_btn.clicked.connect(self._save_preset)
        xi_btns.addWidget(self.autofill_btn)
        xi_btns.addWidget(self.save_preset_btn)
        xi_col.addWidget(self.xi_list)
        xi_col.addLayout(xi_btns)

        detail_col = QVBoxLayout()
        detail_col.addWidget(QLabel("Player Profile & Season Preview"))
        self.detail_box = QTextEdit()
        self.detail_box.setReadOnly(True)
        detail_col.addWidget(self.detail_box)

        mid_row.addLayout(squad_col, stretch=1)
        mid_row.addLayout(xi_col, stretch=1)
        mid_row.addLayout(detail_col, stretch=1)
        root.addLayout(mid_row, stretch=1)

        footer = QHBoxLayout()
        self.validation_label = QLabel("Select teams to inspect lineup validity.")
        self.validation_label.setWordWrap(True)
        self.next_btn = QPushButton("Next: Tactical Setup")
        self.next_btn.setMinimumHeight(34)
        self.next_btn.clicked.connect(self._confirm)
        footer.addWidget(self.validation_label, stretch=1)
        footer.addWidget(self.next_btn)
        root.addLayout(footer)

        self.side_combo.currentIndexChanged.connect(self._on_side_changed)
        self.formation_combo.currentIndexChanged.connect(self._on_formation_changed)
        self.search_edit.textChanged.connect(self._refresh_squad)
        self.pos_combo.currentIndexChanged.connect(self._refresh_squad)
        self.squad_list.currentItemChanged.connect(self._on_squad_player_selected)
        self.xi_list.currentItemChanged.connect(self._on_xi_slot_selected)

    def load_fixture(
        self,
        config: TeamSelectionConfig,
        *,
        home_lineup: TeamLineupSelection | None = None,
        away_lineup: TeamLineupSelection | None = None,
    ) -> None:
        """Bind teams and auto-fill valid Starting XIs (or apply loaded preset)."""
        self._config = config
        self._home_formation = home_lineup.formation if home_lineup else FormationName.FOUR_THREE_THREE
        self._away_formation = away_lineup.formation if away_lineup else FormationName.FOUR_THREE_THREE
        self._home_ids = list(home_lineup.player_ids) if home_lineup and home_lineup.player_ids else []
        self._away_ids = list(away_lineup.player_ids) if away_lineup and away_lineup.player_ids else []

        if not self._home_ids or not self._away_ids:
            preview = self.bridge.preview_match(
                MatchPreviewRequest(
                    competition=config.competition or None,
                    season=config.season or None,
                    home=TeamLineupSelection(team_id=config.home_team_id, formation=self._home_formation),
                    away=TeamLineupSelection(team_id=config.away_team_id, formation=self._away_formation),
                )
            )
            if not self._home_ids:
                self._home_ids = [s.player_id for s in preview.home_slots]
            if not self._away_ids:
                self._away_ids = [s.player_id for s in preview.away_slots]

        self._sync_side_controls()
        self._refresh_squad()
        self._run_preview_validation()

    def _active_side(self) -> str:
        return str(self.side_combo.currentData() or "home")

    def _sync_side_controls(self) -> None:
        form = self._home_formation if self._active_side() == "home" else self._away_formation
        idx = self.formation_combo.findData(form)
        self.formation_combo.blockSignals(True)
        if idx >= 0:
            self.formation_combo.setCurrentIndex(idx)
        self.formation_combo.blockSignals(False)

    def _on_side_changed(self) -> None:
        self._sync_side_controls()
        self._refresh_squad()
        self._refresh_xi_list()

    def _on_formation_changed(self) -> None:
        chosen = self.formation_combo.currentData()
        if chosen is None:
            return
        form = FormationName(chosen)
        if self._active_side() == "home":
            self._home_formation = form
        else:
            self._away_formation = form
        self._run_preview_validation()

    def _refresh_squad(self) -> None:
        if self._config is None:
            return
        team_id = (
            self._config.home_team_id if self._active_side() == "home" else self._config.away_team_id
        )
        players = self.bridge.list_team_players(
            team_id,
            competition=self._config.competition or None,
            season=self._config.season or None,
            position=self.pos_combo.currentData(),
            search=self.search_edit.text(),
        )
        self._squad_cache = list(players)
        self.squad_list.clear()
        for p in players:
            item = QListWidgetItem(
                f"{p.player_name} | {p.canonical_role.value.upper()} | {p.minutes_played:.0f}m (conf {p.sample_confidence:.2f})"
            )
            item.setData(256, p.player_id)
            self.squad_list.addItem(item)

    def _refresh_xi_list(self) -> None:
        if self._last_preview is None:
            return
        slots = (
            self._last_preview.home_slots if self._active_side() == "home" else self._last_preview.away_slots
        )
        self.xi_list.clear()
        for slot in slots:
            item = QListWidgetItem(
                f"Slot {slot.slot_index:02d} [{slot.role.value.upper()}]: {slot.player_name}"
            )
            item.setData(256, slot.player_id)
            self.xi_list.addItem(item)

    def _run_preview_validation(self) -> MatchPreviewResponse | None:
        if self._config is None:
            return None
        home_sel, away_sel = self.current_selections()
        resp = self.bridge.preview_match(
            MatchPreviewRequest(
                competition=self._config.competition or None,
                season=self._config.season or None,
                home=home_sel,
                away=away_sel,
            )
        )
        self._last_preview = resp
        self._refresh_xi_list()
        if resp.valid:
            self.validation_label.setStyleSheet("color: #9be0aa;")
            self.validation_label.setText(
                f"Valid 22-player setup: {resp.home_team_name} ({home_sel.formation.value}) vs {resp.away_team_name} ({away_sel.formation.value})."
            )
            self.next_btn.setEnabled(True)
        else:
            self.validation_label.setStyleSheet("color: #f07878;")
            self.validation_label.setText("Invalid lineup: " + " | ".join(resp.errors))
            self.next_btn.setEnabled(False)
        return resp

    def _assign_to_slot(self) -> None:
        squad_item = self.squad_list.currentItem()
        if squad_item is None:
            return
        pid = str(squad_item.data(256))
        slot_idx = max(0, self.xi_list.currentRow())
        target = self._home_ids if self._active_side() == "home" else self._away_ids
        if slot_idx < len(target):
            target[slot_idx] = pid
        self._run_preview_validation()

    def _autofill_current_team(self) -> None:
        if self._config is None:
            return
        side = self._active_side()
        team_id = self._config.home_team_id if side == "home" else self._config.away_team_id
        form = self._home_formation if side == "home" else self._away_formation
        resp = self.bridge.preview_match(
            MatchPreviewRequest(
                competition=self._config.competition or None,
                season=self._config.season or None,
                home=TeamLineupSelection(team_id=team_id, formation=form),
                away=TeamLineupSelection(
                    team_id=self._config.away_team_id if side == "home" else self._config.home_team_id,
                    formation=self._away_formation if side == "home" else self._home_formation,
                ),
            )
        )
        if side == "home":
            self._home_ids = [s.player_id for s in resp.home_slots]
        else:
            self._away_ids = [s.player_id for s in resp.home_slots]
        self._run_preview_validation()

    def _show_player_detail(self, player_id: str) -> None:
        try:
            detail = self.bridge.get_player_detail(player_id)
            seasons = self.bridge.get_player_seasons(player_id)
        except Exception:
            self.detail_box.setPlainText(f"Reserve slot player: {player_id}")
            return
        s = detail.summary
        lines = [
            f"{s.player_name} ({s.player_id})",
            f"Club: {s.team_name} | {s.competition} {s.season}",
            f"Role: {s.canonical_role.value.upper()} ({s.position}) | Minutes: {s.minutes_played:.1f}",
            f"Sample Confidence: {s.sample_confidence:.3f}",
            "",
            "Attributes:",
            *(f"  - {k}: {v:.3f}" for k, v in sorted(detail.attributes.items())),
            "",
            f"Seasons on file ({len(seasons)}):",
        ]
        for sea in seasons:
            raw = sea.raw_statistics
            goals_str = f"G:{raw.goals} A:{raw.assists}" if raw is not None else "Exhibition"
            lines.append(f"  - {sea.season} ({sea.team_name}): {sea.minutes_played:.0f}m {goals_str}")
        self.detail_box.setPlainText("\n".join(lines))

    def _on_squad_player_selected(self, current: QListWidgetItem | None) -> None:
        if current is not None:
            self._show_player_detail(str(current.data(256)))

    def _on_xi_slot_selected(self, current: QListWidgetItem | None) -> None:
        if current is not None:
            self._show_player_detail(str(current.data(256)))

    def current_selections(self) -> tuple[TeamLineupSelection, TeamLineupSelection]:
        assert self._config is not None
        return (
            TeamLineupSelection(
                team_id=self._config.home_team_id,
                formation=self._home_formation,
                player_ids=tuple(self._home_ids),
            ),
            TeamLineupSelection(
                team_id=self._config.away_team_id,
                formation=self._away_formation,
                player_ids=tuple(self._away_ids),
            ),
        )

    def _save_preset(self) -> None:
        if self._config is None:
            return
        name, ok = QInputDialog.getText(
            self, "Save Lineup Preset", "Preset name:", text=f"{self._config.home_team_id}_vs_{self._config.away_team_id}"
        )
        if not ok or not name.strip():
            return
        home_sel, away_sel = self.current_selections()
        self.bridge.save_lineup_preset(
            SavedLineupPreset(
                preset_name=name.strip(),
                competition=self._config.competition or None,
                season=self._config.season or None,
                home=home_sel,
                away=away_sel,
                home_tactics=TeamInstruction(formation=home_sel.formation),
                away_tactics=TeamInstruction(formation=away_sel.formation),
            )
        )
        self.validation_label.setText(f"Saved lineup preset '{name.strip()}'.")

    def _confirm(self) -> None:
        home_sel, away_sel = self.current_selections()
        self.lineupsConfirmed.emit(home_sel, away_sel)

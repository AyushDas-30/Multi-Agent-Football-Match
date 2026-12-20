"""Screen 3: Global player search and manual mixed-club XI builder (Steps 31-34)."""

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
    GlobalPlayerSearchItem,
    MatchPreviewRequest,
    MatchPreviewResponse,
    PlayerSlotSelection,
    TeamLineupSelection,
)
from tactics.formations import FormationName, get_formation_template
from tactics.instructions import TeamInstruction
from visualization.desktop.client import BackendBridge, SavedLineupPreset
from visualization.desktop.screens.team_selection_screen import TeamSelectionConfig

_ROLE_ITEM_DATA = 256


class LineupBuilderScreen(QWidget):
    """Screen 3 global search & manual 11-slot Starting XI + optional substitutes builder."""

    lineupsConfirmed = Signal(object, object)  # home TeamLineupSelection, away TeamLineupSelection

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._config: TeamSelectionConfig | None = None
        self._home_formation = FormationName.FOUR_THREE_THREE
        self._away_formation = FormationName.FOUR_THREE_THREE
        self._home_slots: list[PlayerSlotSelection | None] = [None] * 11
        self._away_slots: list[PlayerSlotSelection | None] = [None] * 11
        self._home_subs: list[PlayerSlotSelection] = []
        self._away_subs: list[PlayerSlotSelection] = []
        self._labels: dict[tuple[str, str | None, str | None, str | None], str] = {}
        self._search_cache: list[GlobalPlayerSearchItem] = []
        self._last_preview: MatchPreviewResponse | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        heading = QLabel("Global Player Search & Manual XI Builder")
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
        self.search_edit.setPlaceholderText("Global search (name, accent-insensitive, club, ID)...")
        self.pos_combo = QComboBox()
        for pos in ("ALL", "GK", "DEF", "MID", "FWD"):
            self.pos_combo.addItem(pos, pos)

        top_bar.addWidget(self.side_combo)
        top_bar.addWidget(self.formation_combo)
        top_bar.addWidget(self.search_edit, stretch=1)
        top_bar.addWidget(self.pos_combo)
        root.addLayout(top_bar)

        self.coverage_label = QLabel("")
        self.coverage_label.setStyleSheet("color: #9bb1c9;")
        root.addWidget(self.coverage_label)

        mid_row = QHBoxLayout()
        squad_col = QVBoxLayout()
        squad_col.addWidget(QLabel("Global Player Results (all clubs & seasons)"))
        self.squad_list = QListWidget()
        search_btns = QHBoxLayout()
        self.assign_btn = QPushButton("Assign to Selected Slot")
        self.assign_btn.clicked.connect(self._assign_to_slot)
        self.add_sub_btn = QPushButton("Add Optional Sub")
        self.add_sub_btn.clicked.connect(self._add_substitute)
        search_btns.addWidget(self.assign_btn)
        search_btns.addWidget(self.add_sub_btn)
        squad_col.addWidget(self.squad_list)
        squad_col.addLayout(search_btns)

        xi_col = QVBoxLayout()
        xi_col.addWidget(QLabel("Starting XI Slots (00-10) — starts empty"))
        self.xi_list = QListWidget()
        xi_btns = QHBoxLayout()
        self.remove_slot_btn = QPushButton("Clear Slot")
        self.remove_slot_btn.clicked.connect(self._clear_selected_slot)
        self.save_preset_btn = QPushButton("Save Lineup Preset")
        self.save_preset_btn.clicked.connect(self._save_preset)
        xi_btns.addWidget(self.remove_slot_btn)
        xi_btns.addWidget(self.save_preset_btn)
        xi_col.addWidget(self.xi_list)
        xi_col.addLayout(xi_btns)

        xi_col.addWidget(QLabel("Optional Substitutes"))
        self.subs_list = QListWidget()
        self.remove_sub_btn = QPushButton("Remove Selected Sub")
        self.remove_sub_btn.clicked.connect(self._remove_selected_sub)
        xi_col.addWidget(self.subs_list)
        xi_col.addWidget(self.remove_sub_btn)

        detail_col = QVBoxLayout()
        detail_col.addWidget(QLabel("Player Profile, Ratings & Provenance"))
        self.detail_box = QTextEdit()
        self.detail_box.setReadOnly(True)
        detail_col.addWidget(self.detail_box)

        mid_row.addLayout(squad_col, stretch=1)
        mid_row.addLayout(xi_col, stretch=1)
        mid_row.addLayout(detail_col, stretch=1)
        root.addLayout(mid_row, stretch=1)

        footer = QHBoxLayout()
        self.validation_label = QLabel("Assign 11 players per side (1 GK in Slot 00) to continue.")
        self.validation_label.setWordWrap(True)
        self.next_btn = QPushButton("Next: Tactical Setup")
        self.next_btn.setMinimumHeight(34)
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self._confirm)
        footer.addWidget(self.validation_label, stretch=1)
        footer.addWidget(self.next_btn)
        root.addLayout(footer)

        self.side_combo.currentIndexChanged.connect(self._on_side_changed)
        self.formation_combo.currentIndexChanged.connect(self._on_formation_changed)
        self.search_edit.textChanged.connect(self._refresh_search)
        self.pos_combo.currentIndexChanged.connect(self._refresh_search)
        self.squad_list.currentItemChanged.connect(self._on_search_item_selected)
        self.xi_list.currentItemChanged.connect(self._on_slot_item_selected)
        self.subs_list.currentItemChanged.connect(self._on_slot_item_selected)

    def load_fixture(
        self,
        config: TeamSelectionConfig,
        *,
        home_lineup: TeamLineupSelection | None = None,
        away_lineup: TeamLineupSelection | None = None,
    ) -> None:
        """Start with 11 empty slots per side (never auto-fills), or load a saved preset."""
        self._config = config
        self._home_formation = home_lineup.formation if home_lineup else config.home_formation
        self._away_formation = away_lineup.formation if away_lineup else config.away_formation
        self._home_slots = [None] * 11
        self._away_slots = [None] * 11
        self._home_subs = []
        self._away_subs = []

        if home_lineup is not None:
            self._hydrate_side_from_selection(home_lineup, self._home_slots, self._home_subs)
        if away_lineup is not None:
            self._hydrate_side_from_selection(away_lineup, self._away_slots, self._away_subs)

        self.side_combo.setItemText(0, f"Editing: {config.home_name}")
        self.side_combo.setItemText(1, f"Editing: {config.away_name}")
        self._sync_side_controls()
        self._refresh_search()
        self._refresh_xi_list()
        self._run_preview_validation()

    def _hydrate_side_from_selection(
        self,
        lineup: TeamLineupSelection,
        slots_out: list[PlayerSlotSelection | None],
        subs_out: list[PlayerSlotSelection],
    ) -> None:
        if lineup.slots:
            for idx, ref in enumerate(lineup.slots[:11]):
                pos = ref.slot_index if ref.slot_index is not None else idx
                if 0 <= pos < 11:
                    slots_out[pos] = ref
        else:
            for idx, pid in enumerate(lineup.player_ids[:11]):
                slots_out[idx] = PlayerSlotSelection(slot_index=idx, player_id=pid)
        subs_out.extend(lineup.substitutes)
        if not subs_out and lineup.substitute_ids:
            subs_out.extend(PlayerSlotSelection(player_id=pid) for pid in lineup.substitute_ids)

    def _active_side(self) -> str:
        return str(self.side_combo.currentData() or "home")

    def _active_slots(self) -> list[PlayerSlotSelection | None]:
        return self._home_slots if self._active_side() == "home" else self._away_slots

    def _active_subs(self) -> list[PlayerSlotSelection]:
        return self._home_subs if self._active_side() == "home" else self._away_subs

    def _sync_side_controls(self) -> None:
        form = self._home_formation if self._active_side() == "home" else self._away_formation
        idx = self.formation_combo.findData(form)
        self.formation_combo.blockSignals(True)
        if idx >= 0:
            self.formation_combo.setCurrentIndex(idx)
        self.formation_combo.blockSignals(False)

    def _on_side_changed(self) -> None:
        self._sync_side_controls()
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
        self._refresh_xi_list()
        self._run_preview_validation()

    def _selection_key(self, ref: PlayerSlotSelection) -> tuple[str, str | None, str | None, str | None]:
        return (ref.player_id, ref.source_team_id, ref.competition, ref.season)

    def _refresh_search(self) -> None:
        resp = self.bridge.search_players(
            self.search_edit.text(),
            position=self.pos_combo.currentData(),
            limit=50,
            include_baseline=True,
        )
        self._search_cache = list(resp.results)
        self.coverage_label.setText(resp.coverage_note or f"Found {resp.total_matches} matches.")
        self.squad_list.clear()
        for hit in resp.results:
            ref = PlayerSlotSelection(
                player_id=hit.player_id,
                source_team_id=hit.team_id,
                competition=hit.competition,
                season=hit.season,
                provider=hit.source_provider,
            )
            label = (
                f"{hit.player_name} | {hit.canonical_role.value.upper()} | "
                f"{hit.team_name} | {hit.season} | {hit.minutes_played:.0f}m [{hit.player_id}]"
            )
            self._labels[self._selection_key(ref)] = label
            item = QListWidgetItem(label)
            item.setData(_ROLE_ITEM_DATA, ref)
            self.squad_list.addItem(item)

    def _refresh_xi_list(self) -> None:
        form = self._home_formation if self._active_side() == "home" else self._away_formation
        template = get_formation_template(form)
        slots = self._active_slots()
        cur_row = max(0, self.xi_list.currentRow())
        self.xi_list.clear()
        for idx in range(11):
            role = template.slots[idx].role.value.upper()
            ref = slots[idx]
            if ref is None:
                text = f"Slot {idx:02d} [{role}]: (empty)"
            else:
                desc = self._labels.get(self._selection_key(ref), ref.player_id)
                text = f"Slot {idx:02d} [{role}]: {desc}"
            item = QListWidgetItem(text)
            item.setData(_ROLE_ITEM_DATA, ref)
            self.xi_list.addItem(item)
        if cur_row < 11:
            self.xi_list.setCurrentRow(cur_row)

        self.subs_list.clear()
        for sub_idx, ref in enumerate(self._active_subs()):
            desc = self._labels.get(self._selection_key(ref), ref.player_id)
            item = QListWidgetItem(f"Sub {sub_idx:02d}: {desc}")
            item.setData(_ROLE_ITEM_DATA, ref)
            self.subs_list.addItem(item)

    def _assign_to_slot(self) -> None:
        current = self.squad_list.currentItem()
        if current is None:
            return
        ref: PlayerSlotSelection = current.data(_ROLE_ITEM_DATA)
        slot_idx = max(0, self.xi_list.currentRow())
        slots = self._active_slots()
        if 0 <= slot_idx < 11:
            slots[slot_idx] = ref.model_copy(update={"slot_index": slot_idx})
        self._refresh_xi_list()
        self._run_preview_validation()

    def _clear_selected_slot(self) -> None:
        slot_idx = self.xi_list.currentRow()
        if 0 <= slot_idx < 11:
            self._active_slots()[slot_idx] = None
            self._refresh_xi_list()
            self._run_preview_validation()

    def _add_substitute(self) -> None:
        current = self.squad_list.currentItem()
        if current is None:
            return
        ref: PlayerSlotSelection = current.data(_ROLE_ITEM_DATA)
        self._active_subs().append(ref.model_copy(update={"slot_index": None}))
        self._refresh_xi_list()
        self._run_preview_validation()

    def _remove_selected_sub(self) -> None:
        row = self.subs_list.currentRow()
        subs = self._active_subs()
        if 0 <= row < len(subs):
            subs.pop(row)
            self._refresh_xi_list()
            self._run_preview_validation()

    def _run_preview_validation(self) -> MatchPreviewResponse | None:
        if self._config is None:
            return None
        home_empty = sum(1 for s in self._home_slots if s is None)
        away_empty = sum(1 for s in self._away_slots if s is None)
        if home_empty or away_empty:
            self.validation_label.setStyleSheet("color: #f0c36d;")
            self.validation_label.setText(
                f"Incomplete manual XIs: {self._config.home_name} needs {home_empty} more player(s), "
                f"{self._config.away_name} needs {away_empty} more player(s)."
            )
            self.next_btn.setEnabled(False)
            return None

        home_sel, away_sel = self.current_selections()
        resp = self.bridge.preview_match(
            MatchPreviewRequest(
                home_name=self._config.home_name,
                away_name=self._config.away_name,
                allow_mixed_clubs=True,
                home=home_sel,
                away=away_sel,
            )
        )
        self._last_preview = resp
        if resp.valid:
            self.validation_label.setStyleSheet("color: #9be0aa;")
            self.validation_label.setText(
                f"Valid 22-player setup: {resp.home_team_name} ({home_sel.formation.value}) vs "
                f"{resp.away_team_name} ({away_sel.formation.value})."
            )
            self.next_btn.setEnabled(True)
        else:
            self.validation_label.setStyleSheet("color: #f07878;")
            self.validation_label.setText("Invalid lineup: " + " | ".join(resp.errors))
            self.next_btn.setEnabled(False)
        return resp

    def _show_player_detail(self, ref: PlayerSlotSelection) -> None:
        try:
            detail = self.bridge.get_player_detail(
                ref.player_id,
                team_id=ref.source_team_id,
                competition=ref.competition,
                season=ref.season,
                provider=ref.provider,
            )
        except Exception:
            self.detail_box.setPlainText(f"Unavailable profile data for {ref.player_id}.")
            return
        s = detail.summary
        est_tag = "ESTIMATED" if detail.is_estimated_profile else "OBSERVED"
        cache_tag = "cached" if detail.from_cache else "loaded"
        lines = [
            f"{s.player_name} [{s.player_id}] ({est_tag}, {cache_tag})",
            f"Source Club: {s.team_name} | {s.competition} {s.season}",
            f"Role: {s.canonical_role.value.upper()} ({s.position}) | Minutes: {s.minutes_played:.1f}",
            f"Sample Confidence: {s.sample_confidence:.3f}",
        ]
        if detail.unavailable_fields:
            lines.append(f"Unavailable/Proxy: {', '.join(detail.unavailable_fields)}")
        if detail.offline_limited_coverage:
            lines.append("Coverage: Offline cached profile only.")
        lines.append("")
        lines.append("Attributes:")
        lines.extend(f"  - {k}: {v:.3f}" for k, v in sorted(detail.attributes.items()))
        if detail.rating_evidence:
            lines.append("")
            lines.append("Rating Evidence:")
            for cat, ev in sorted(detail.rating_evidence.items()):
                r_txt = f"{ev.rating:.2f}" if ev.rating is not None else "n/a"
                lines.append(f"  - {cat}: {r_txt} ({ev.source}, conf {ev.confidence:.2f})")
        self.detail_box.setPlainText("\n".join(lines))

    def _on_search_item_selected(self, current: QListWidgetItem | None) -> None:
        if current is not None:
            ref: PlayerSlotSelection = current.data(_ROLE_ITEM_DATA)
            self._show_player_detail(ref)

    def _on_slot_item_selected(self, current: QListWidgetItem | None) -> None:
        if current is not None:
            ref: PlayerSlotSelection | None = current.data(_ROLE_ITEM_DATA)
            if ref is not None:
                self._show_player_detail(ref)

    def current_selections(self) -> tuple[TeamLineupSelection, TeamLineupSelection]:
        assert self._config is not None
        h_slots = tuple(s for s in self._home_slots if s is not None)
        a_slots = tuple(s for s in self._away_slots if s is not None)
        return (
            TeamLineupSelection(
                team_id=self._config.home_team_id,
                team_name=self._config.home_name,
                formation=self._home_formation,
                player_ids=tuple(s.player_id for s in h_slots),
                slots=h_slots,
                substitutes=tuple(self._home_subs),
                manual_mode=True,
            ),
            TeamLineupSelection(
                team_id=self._config.away_team_id,
                team_name=self._config.away_name,
                formation=self._away_formation,
                player_ids=tuple(s.player_id for s in a_slots),
                slots=a_slots,
                substitutes=tuple(self._away_subs),
                manual_mode=True,
            ),
        )

    def _save_preset(self) -> None:
        if self._config is None:
            return
        name, ok = QInputDialog.getText(
            self,
            "Save Lineup Preset",
            "Preset name:",
            text=f"{self._config.home_name}_vs_{self._config.away_name}",
        )
        if not ok or not name.strip():
            return
        home_sel, away_sel = self.current_selections()
        self.bridge.save_lineup_preset(
            SavedLineupPreset(
                preset_name=name.strip(),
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

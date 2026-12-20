"""Screen 4: Home/Away tactical setup, sliders, formation preview, and match launch (§17.2)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from backend.api.schemas.api_models import (
    MatchCreateRequest,
    MatchPreviewRequest,
    TeamLineupSelection,
)
from tactics.formations import FormationName
from tactics.instructions import BuildUpStyle, TacticalMode, TeamInstruction, TransitionStyle
from visualization.desktop.client import BackendBridge
from visualization.desktop.pitch_widget import PitchCanvasWidget
from visualization.desktop.screens.team_selection_screen import TeamSelectionConfig


class _TeamTacticsPanel(QGroupBox):
    """Reusable Home/Away tactical control group avoiding duplicate form setup."""

    changed = Signal()

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        form = QFormLayout(self)
        self.formation_combo = QComboBox()
        for f in FormationName:
            self.formation_combo.addItem(f.value, f)
        self.mode_combo = QComboBox()
        for m in TacticalMode:
            self.mode_combo.addItem(m.value, m)
        self.buildup_combo = QComboBox()
        for b in BuildUpStyle:
            self.buildup_combo.addItem(b.value, b)
        self.transition_combo = QComboBox()
        for t in TransitionStyle:
            self.transition_combo.addItem(t.value, t)

        self.pressing_slider = self._make_slider(55)
        self.line_slider = self._make_slider(50)
        self.width_slider = self._make_slider(65)
        self.compact_slider = self._make_slider(60)

        form.addRow("Formation:", self.formation_combo)
        form.addRow("Mode:", self.mode_combo)
        form.addRow("Build-Up Style:", self.buildup_combo)
        form.addRow("Transition:", self.transition_combo)
        form.addRow("Pressing Intensity:", self.pressing_slider)
        form.addRow("Defensive Line:", self.line_slider)
        form.addRow("Attacking Width:", self.width_slider)
        form.addRow("Compactness:", self.compact_slider)

        for combo in (self.formation_combo, self.mode_combo, self.buildup_combo, self.transition_combo):
            combo.currentIndexChanged.connect(lambda _idx=0: self.changed.emit())
        for slider in (self.pressing_slider, self.line_slider, self.width_slider, self.compact_slider):
            slider.valueChanged.connect(lambda _val=0: self.changed.emit())

    @staticmethod
    def _make_slider(default_pct: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(default_pct)
        return slider

    def apply_instruction(self, inst: TeamInstruction) -> None:
        self.blockSignals(True)
        for combo, val in (
            (self.formation_combo, inst.formation),
            (self.mode_combo, inst.mode),
            (self.buildup_combo, inst.build_up),
            (self.transition_combo, inst.transition),
        ):
            idx = combo.findData(val)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        self.pressing_slider.setValue(int(round(inst.pressing_intensity * 100)))
        self.line_slider.setValue(int(round(inst.defensive_line * 100)))
        self.width_slider.setValue(int(round(inst.attacking_width * 100)))
        self.compact_slider.setValue(int(round(inst.defensive_compactness * 100)))
        self.blockSignals(False)

    def to_instruction(self) -> TeamInstruction:
        return TeamInstruction(
            formation=FormationName(self.formation_combo.currentData()),
            mode=TacticalMode(self.mode_combo.currentData()),
            defensive_line=self.line_slider.value() / 100.0,
            pressing_intensity=self.pressing_slider.value() / 100.0,
            build_up=BuildUpStyle(self.buildup_combo.currentData()),
            attacking_width=self.width_slider.value() / 100.0,
            transition=TransitionStyle(self.transition_combo.currentData()),
            defensive_compactness=self.compact_slider.value() / 100.0,
        )


class TacticalSetupScreen(QWidget):
    """Screen 4 formation/tactics configurator launching FastAPI match sessions."""

    matchLaunched = Signal(object)  # MatchStateResponse

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._config: TeamSelectionConfig | None = None
        self._home_sel: TeamLineupSelection | None = None
        self._away_sel: TeamLineupSelection | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        heading = QLabel("Tactical Setup & Formation Preview")
        heading.setStyleSheet("font-size: 18px; font-weight: bold;")
        root.addWidget(heading)

        panels_row = QHBoxLayout()
        self.home_panel = _TeamTacticsPanel("Home Tactics")
        self.away_panel = _TeamTacticsPanel("Away Tactics")
        self.preview_pitch = PitchCanvasWidget()
        panels_row.addWidget(self.home_panel, stretch=1)
        panels_row.addWidget(self.away_panel, stretch=1)
        panels_row.addWidget(self.preview_pitch, stretch=2)
        root.addLayout(panels_row, stretch=1)

        footer = QHBoxLayout()
        self.status_label = QLabel("Ready to configure tactics and kick off.")
        self.launch_btn = QPushButton("Kick Off Match")
        self.launch_btn.setMinimumHeight(36)
        self.launch_btn.clicked.connect(self._launch_match)
        footer.addWidget(self.status_label, stretch=1)
        footer.addWidget(self.launch_btn)
        root.addLayout(footer)

        self.home_panel.changed.connect(self._refresh_preview)
        self.away_panel.changed.connect(self._refresh_preview)

    def load_setup(
        self,
        config: TeamSelectionConfig,
        home_sel: TeamLineupSelection,
        away_sel: TeamLineupSelection,
        *,
        home_tactics: TeamInstruction | None = None,
        away_tactics: TeamInstruction | None = None,
    ) -> None:
        self._config = config
        self._home_sel = home_sel
        self._away_sel = away_sel
        self.home_panel.apply_instruction(
            (home_tactics or TeamInstruction()).model_copy(update={"formation": home_sel.formation})
        )
        self.away_panel.apply_instruction(
            (away_tactics or TeamInstruction()).model_copy(update={"formation": away_sel.formation})
        )
        self._refresh_preview()

    def _effective_lineups(self) -> tuple[TeamLineupSelection, TeamLineupSelection]:
        assert self._home_sel is not None and self._away_sel is not None
        h_inst = self.home_panel.to_instruction()
        a_inst = self.away_panel.to_instruction()
        return (
            self._home_sel.model_copy(update={"formation": h_inst.formation}),
            self._away_sel.model_copy(update={"formation": a_inst.formation}),
        )

    def _refresh_preview(self) -> None:
        if self._config is None or self._home_sel is None or self._away_sel is None:
            return
        home_sel, away_sel = self._effective_lineups()
        preview = self.bridge.preview_match(
            MatchPreviewRequest(
                competition=self._config.competition or None,
                season=self._config.season or None,
                home_name=self._config.home_name,
                away_name=self._config.away_name,
                allow_mixed_clubs=True,
                home=home_sel,
                away=away_sel,
                home_tactics=self.home_panel.to_instruction(),
                away_tactics=self.away_panel.to_instruction(),
            )
        )
        self.preview_pitch.set_preview_slots(preview.home_slots, preview.away_slots)
        self.launch_btn.setEnabled(preview.valid)
        self.status_label.setText(
            f"{preview.home_team_name} ({home_sel.formation.value}) vs "
            f"{preview.away_team_name} ({away_sel.formation.value})"
            if preview.valid
            else "; ".join(preview.errors)
        )

    def _launch_match(self) -> None:
        if self._config is None:
            return
        home_sel, away_sel = self._effective_lineups()
        state = self.bridge.create_match(
            MatchCreateRequest(
                seed=self._config.seed,
                nominal_half_seconds=self._config.nominal_half_seconds,
                max_ticks=self._config.max_ticks,
                policy_variant=self._config.policy_variant,
                use_tactical_controllers=self._config.use_tactical_controllers,
                competition=self._config.competition or None,
                season=self._config.season or None,
                home_name=self._config.home_name,
                away_name=self._config.away_name,
                allow_mixed_clubs=True,
                home=home_sel,
                away=away_sel,
                home_tactics=self.home_panel.to_instruction(),
                away_tactics=self.away_panel.to_instruction(),
                auto_start=False,
            )
        )
        self.matchLaunched.emit(state)

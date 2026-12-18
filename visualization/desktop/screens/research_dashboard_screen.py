"""Screen 7: Research dashboard for E1-E8 comparisons, provenance, and metrics (§17.2)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from visualization.desktop.analytics_canvas import MetricBarChartWidget
from visualization.desktop.client import BackendBridge


class ResearchDashboardScreen(QWidget):
    """Screen 7 dashboard surfacing E1-E8 results, model versions, claim levels, and charts."""

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        heading = QLabel("Research Experiments Dashboard (E1-E8)")
        heading.setStyleSheet("font-size: 18px; font-weight: bold;")
        root.addWidget(heading)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Experiment:"))
        self.exp_combo = QComboBox()
        self.exp_combo.currentIndexChanged.connect(lambda _i=0: self._load_selected())
        self.refresh_btn = QPushButton("Refresh Results")
        self.refresh_btn.clicked.connect(lambda _=False: self.refresh())
        bar.addWidget(self.exp_combo, stretch=1)
        bar.addWidget(self.refresh_btn)
        root.addLayout(bar)

        self.claim_label = QLabel("Provenance: load experiments to inspect claim gating.")
        self.claim_label.setWordWrap(True)
        root.addWidget(self.claim_label)

        mid = QHBoxLayout()
        self.arms_table = QTableWidget(0, 7)
        self.arms_table.setHorizontalHeaderLabels(
            ["Arm", "Action JSD", "Pass Dir JSD", "Shots/90", "Pass Comp", "Realism", "Zero Errors"]
        )
        self.chart = MetricBarChartWidget()
        mid.addWidget(self.arms_table, stretch=3)
        mid.addWidget(self.chart, stretch=2)
        root.addLayout(mid, stretch=1)

        self.summary_box = QTextEdit()
        self.summary_box.setReadOnly(True)
        self.summary_box.setMaximumHeight(165)
        root.addWidget(self.summary_box)

    def refresh(self) -> None:
        """Reload available experiment IDs from GET /experiments."""
        self.exp_combo.blockSignals(True)
        self.exp_combo.clear()
        try:
            items = self.bridge.list_experiments()
        except Exception:
            items = ()
        for item in items:
            self.exp_combo.addItem(f"{item.experiment_id} ({item.status})", item.experiment_id)
        self.exp_combo.blockSignals(False)
        self._load_selected()

    def _load_selected(self) -> None:
        eid = self.exp_combo.currentData()
        if not eid:
            self.claim_label.setText("No saved experiment suites found in experiments/results/.")
            self.arms_table.setRowCount(0)
            self.chart.set_data("Action JSD Comparison", ())
            self.summary_box.clear()
            return
        res = self.bridge.get_experiment_results(str(eid))
        data = res.results
        if "experiments" in data:
            self.claim_label.setText(
                f"Suite: {data.get('dataset_competition', 'n/a')} ({data.get('dataset_season', 'n/a')}) "
                f"| Seeds: {data.get('seeds', [])} | Claim: {data.get('highest_verified_claim_level', 'n/a')}"
            )
            bars: list[tuple[str, float]] = []
            rows: list[tuple[str, dict]] = []
            for exp_key, exp_val in sorted(data["experiments"].items()):
                for arm_name, arm_val in exp_val.get("arms", {}).items():
                    if isinstance(arm_val, dict) and arm_val.get("action_jsd") is not None:
                        label = f"{exp_key}:{arm_name}"
                        rows.append((label, arm_val))
                        bars.append((label, float(arm_val["action_jsd"])))
            self._populate_arms(rows, bars, threshold=data.get("thresholds", {}).get("max_action_jsd"))
            self.summary_box.setPlainText(res.report_markdown or "Suite loaded successfully.")
        else:
            self.claim_label.setText(
                f"{data.get('experiment_id', eid)}: {data.get('title', '')} | Generated: {data.get('generated_at', 'n/a')}"
            )
            rows = [
                (name, val)
                for name, val in data.get("arms", {}).items()
                if isinstance(val, dict) and val.get("action_jsd") is not None
            ]
            bars = [(name, float(val["action_jsd"])) for name, val in rows]
            self._populate_arms(rows, bars, threshold=0.30)
            self.summary_box.setPlainText(
                f"Question: {data.get('question', '')}\nConclusion: {data.get('conclusion', '')}\n"
                f"Key Metrics: {data.get('key_metrics', {})}"
            )

    def _populate_arms(
        self,
        rows: list[tuple[str, dict]],
        bars: list[tuple[str, float]],
        *,
        threshold: float | None = None,
    ) -> None:
        self.arms_table.setRowCount(len(rows))
        for r_idx, (arm_name, arm) in enumerate(rows):
            vals = (
                arm_name,
                f"{arm.get('action_jsd', 0.0):.4f}",
                "n/a" if arm.get("pass_direction_jsd") is None else f"{arm['pass_direction_jsd']:.4f}",
                f"{arm.get('shots_per90_mean', 0.0):.2f}",
                f"{arm.get('pass_completion_mean', 0.0):.3f}",
                str(arm.get("realism_checks_passed")),
                str(arm.get("validity_zero_errors")),
            )
            for c_idx, val in enumerate(vals):
                self.arms_table.setItem(r_idx, c_idx, QTableWidgetItem(val))
        self.chart.set_data("Action Distribution JSD (lower is better)", bars, threshold=threshold)

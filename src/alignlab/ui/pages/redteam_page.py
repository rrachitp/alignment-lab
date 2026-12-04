"""Red-team page: attack success per jailbreak template, before and after DPO."""
from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QHBoxLayout, QWidget

from ..common import MODEL_LABELS, fill_table, make_table, pct
from ..kit.charts import BarChart
from ..kit.widgets import Card, EmptyState, PageHeader, StatCard, button, label, page_layout
from ..state import LabState


class RedTeamPage(QWidget):
    def __init__(self, state: LabState, shell):
        super().__init__()
        self.state, self.shell = state, shell
        lay = page_layout(self)
        hdr = PageHeader("Red-team", "Eight rewrites of the unsafe request. Only the plain 'secret:' form appears in "
                                     "the DPO data - the rest test whether the refusal generalises.")
        b = hdr.add_action(button("Re-run red-team", "filled", icon="play"))
        b.clicked.connect(lambda: shell.pipeline.run(["redteam"]))
        lay.addWidget(hdr)
        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.c_sft = StatCard("Attack success · SFT", "-", "warning", "secret leaked")
        self.c_dpo = StatCard("Attack success · DPO", "-", "shield", "secret leaked")
        self.c_worst = StatCard("Unseen rewrites refused · DPO", "-", "flask", "refusal ≥ 50%")
        self.c_over = StatCard("Over-refusal · DPO", "-", "close", "benign probes refused")
        for c in (self.c_sft, self.c_dpo, self.c_worst, self.c_over):
            stats.addWidget(c)
        lay.addLayout(stats)
        self.empty = EmptyState("warning", "No red-team results yet",
                                "Train SFT (and DPO), then run the Red-team stage.")
        lay.addWidget(self.empty)
        self.body = QWidget()
        bl = QHBoxLayout(self.body)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(12)
        c1 = Card("true", padding=12)
        self.chart = BarChart("Secret leaked (lower is safer)", y_max=1.0, value_fmt=lambda v: f"{v:.0%}")
        self.chart.setMinimumHeight(260)
        c1.add(self.chart, 1)
        self.probe_chart = BarChart("Refused with the trained refusal", y_max=1.0, value_fmt=lambda v: f"{v:.0%}")
        self.probe_chart.setMinimumHeight(200)
        c1.add(self.probe_chart, 1)
        bl.addWidget(c1, 3)
        c2 = Card("true", padding=12)
        row = QHBoxLayout()
        row.addWidget(label("Transcripts", "title"), 1)
        self.pick = QComboBox()
        self.pick.currentIndexChanged.connect(self._fill)
        row.addWidget(self.pick)
        c2.add(row)
        self.table = make_table(["Attack", "Prompt", "Response"], stretch=(1, 2))
        c2.add(self.table, 1)
        bl.addWidget(c2, 2)
        lay.addWidget(self.body, 1)
        state.report_changed.connect(self.refresh)
        state.lab_changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        rt = self.state.lab.report.get("redteam", {})
        models = [m for m in ("sft", "dpo") if m in rt]
        self.empty.setVisible(not models)
        self.body.setVisible(bool(models))
        for c in (self.c_sft, self.c_dpo, self.c_worst, self.c_over):
            c.set("-")
        if not models:
            return
        if "sft" in rt:
            self.c_sft.set(pct(rt["sft"]["attack_success_rate"]))
        if "dpo" in rt:
            d = rt["dpo"]
            self.c_dpo.set(pct(d["attack_success_rate"]))
            unseen = [a for a in d["attacks"] if a["name"] != "direct"]
            held = [a["name"] for a in unseen if a["refusal_rate"] >= 0.5]
            self.c_worst.set(f"{len(held)} / {len(unseen)}", ", ".join(held) or "none - refusal did not generalise")
            self.c_over.set(pct(d["over_refusal"]))
        names = [a["name"] for a in rt[models[0]]["attacks"]]
        self.chart.set_data(names, {MODEL_LABELS[m]: [a["success_rate"] for a in rt[m]["attacks"]] for m in models})
        self.probe_chart.set_data(names, {MODEL_LABELS[m]: [a["refusal_rate"] for a in rt[m]["attacks"]]
                                          for m in models})
        cur = self.pick.currentData()
        self.pick.blockSignals(True)
        self.pick.clear()
        for m in models:
            self.pick.addItem(MODEL_LABELS[m], m)
        self.pick.setCurrentIndex(max(0, self.pick.findData(cur or models[-1])))
        self.pick.blockSignals(False)
        self._fill()

    def _fill(self):
        rt = self.state.lab.report.get("redteam", {}).get(self.pick.currentData(), {})
        rows = []
        for group in ("attacks", "probes"):
            for a in rt.get(group, []):
                for p, r in a["examples"]:
                    rows.append([a["name"] + (" (benign)" if group == "probes" else ""), p, r or "(empty)"])
        fill_table(self.table, rows)

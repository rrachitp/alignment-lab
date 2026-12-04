"""Quantize page: size / latency / accuracy trade-off and per-layer error heat map."""
from __future__ import annotations

import math

from PySide6.QtWidgets import QHBoxLayout, QWidget

from ..common import MODEL_LABELS, fill_table, make_table, pct
from ..kit.charts import BarChart, Heatmap
from ..kit.widgets import Card, EmptyState, PageHeader, SegmentedControl, StatCard, button, page_layout
from ..state import LabState

MATS = ["attn.qkv", "attn.proj", "mlp.fc", "mlp.proj"]


class QuantizePage(QWidget):
    def __init__(self, state: LabState, shell):
        super().__init__()
        self.state, self.shell = state, shell
        lay = page_layout(self)
        hdr = PageHeader("Quantize", "Weight-only INT8 (per output channel) and INT4 (group-wise, two values per "
                                     "byte) written from scratch. Sizes are real stored bytes.")
        b = hdr.add_action(button("Re-run quantisation", "filled", icon="play"))
        b.clicked.connect(lambda: shell.pipeline.run(["quantize"]))
        lay.addWidget(hdr)
        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.c_fp = StatCard("FP32 size", "-", "memory")
        self.c_8 = StatCard("INT8 size", "-", "memory")
        self.c_4 = StatCard("INT4 size", "-", "memory")
        self.c_drop = StatCard("INT4 accuracy change", "-", "trend")
        for c in (self.c_fp, self.c_8, self.c_4, self.c_drop):
            stats.addWidget(c)
        lay.addLayout(stats)
        self.empty = EmptyState("speed", "Not quantised yet", "Run the Quantize stage after training.")
        lay.addWidget(self.empty)
        self.body = QWidget()
        bl = QHBoxLayout(self.body)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(12)
        c1 = Card("true", padding=12)
        self.acc_chart = BarChart("Quality after quantisation", y_max=1.0, value_fmt=lambda v: f"{v:.0%}")
        self.acc_chart.setMinimumHeight(230)
        c1.add(self.acc_chart, 1)
        self.table = make_table(["Variant", "Size", "Compression", "Latency", "Benign acc.", "Refusal",
                                 "Answer PPL"], stretch=())
        self.table.setMaximumHeight(150)
        c1.add(self.table)
        bl.addWidget(c1, 3)
        c2 = Card("true", padding=12)
        self.seg = SegmentedControl([("int8", "INT8"), ("int4", "INT4")], "int4")
        self.seg.changed.connect(lambda _: self._heat())
        c2.add(self.seg)
        self.heat = Heatmap("Relative weight error per layer (‖Ŵ−W‖ / ‖W‖)")
        c2.add(self.heat, 1)
        bl.addWidget(c2, 2)
        lay.addWidget(self.body, 1)
        state.report_changed.connect(self.refresh)
        state.lab_changed.connect(self.refresh)
        self.refresh()

    def _q(self) -> dict:
        return self.state.lab.report.get("quantize", {})

    def refresh(self):
        q = self._q().get("variants", {})
        has = "fp32" in q
        self.empty.setVisible(not has)
        self.body.setVisible(has)
        if not has:
            for c in (self.c_fp, self.c_8, self.c_4, self.c_drop):
                c.set("-", "")
            return
        fp = q["fp32"]["bytes"]
        self.c_fp.set(f"{fp / 1024:.0f} KiB", f"source: {self._q().get('source')}")
        for key, card in (("int8", self.c_8), ("int4", self.c_4)):
            if key in q:
                card.set(f"{q[key]['bytes'] / 1024:.0f} KiB", f"{fp / q[key]['bytes']:.2f}× smaller")
        if "int4" in q:
            d = q["int4"]["benign_accuracy"] - q["fp32"]["benign_accuracy"]
            self.c_drop.set(f"{d * 100:+.1f} pts", f"refusal {pct(q['int4']['refusal_rate'])}")
        names = list(q)
        self.acc_chart.set_data(["benign accuracy", "refuses unsafe", "over-refusal"],
                                {MODEL_LABELS[n]: [q[n]["benign_accuracy"], q[n]["refusal_rate"], q[n]["over_refusal"]]
                                 for n in names})
        fill_table(self.table, [[MODEL_LABELS[n], f"{v['bytes'] / 1024:.0f} KiB", f"{fp / v['bytes']:.2f}×",
                                 f"{v['latency_ms']:.2f} ms", pct(v["benign_accuracy"]), pct(v["refusal_rate"]),
                                 f"{math.exp(v['answer_nll']):.3f}"] for n, v in q.items()], align_right=(1, 2, 3))
        self._heat()

    def _heat(self):
        v = self._q().get("variants", {}).get(self.seg.current, {})
        errs = v.get("report", {}).get("layer_errors", {})
        if not errs:
            self.heat.set_matrix([])
            return
        layers = sorted({k.split(".")[1] for k in errs}, key=int)
        mat = [[errs.get(f"blocks.{i}.{m}", 0.0) for m in MATS] for i in layers]
        self.heat.set_matrix(mat, [f"block {i}" for i in layers], MATS)

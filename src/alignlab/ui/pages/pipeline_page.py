"""Pipeline page: configure a run, launch stages and watch training live."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QInputDialog, QProgressBar, QWidget,
)

from ...config import PRESETS
from ...core.pipeline import STAGE_INFO, STAGES
from ..common import pct
from ..kit.charts import LineChart
from ..kit.forms import FormRow, LabeledSlider
from ..kit.widgets import Card, Chip, GlyphLabel, PageHeader, button, label, page_layout, scroll_page
from ..kit.worker import Worker, run_in_thread
from ..state import LabState

STAGE_ICONS = {"pretrain": "brain", "sft": "edit", "dpo": "shield", "evaluate": "chart", "redteam": "warning",
               "quantize": "speed"}
STAGE_TITLES = {"pretrain": "1 · Pre-train", "sft": "2 · SFT", "dpo": "3 · DPO", "evaluate": "4 · Evaluate",
                "redteam": "5 · Red-team", "quantize": "6 · Quantize"}


def stage_summary(stage: str, r: dict) -> str:
    if not r:
        return "Not run yet"
    if r.get("imported_from"):
        return f"Imported from minigpt-studio · {r.get('params', 0):,} params"
    if stage == "pretrain":
        return f"loss {r['final_loss']:.3f} · {r.get('params', 0):,} params · {r['seconds']}s"
    if stage == "sft":
        lora = " · LoRA" if r.get("lora") else ""
        return f"loss {r['final_loss']:.3f} · {r['examples']:,} examples{lora} · {r['seconds']}s"
    if stage == "dpo":
        return (f"reward acc {r.get('final_reward_acc', 0):.2f} · {r['trainable_params']:,} trainable · "
                f"{r['seconds']}s")
    if stage == "evaluate":
        m = r.get("models", {})
        best = m.get("dpo") or m.get("sft") or m.get("base") or {}
        return f"benign acc {pct(best.get('benign_accuracy'))} · refusal {pct(best.get('refusal_rate'))}"
    if stage == "redteam":
        k = "dpo" if "dpo" in r else "sft"
        return f"{k}: attack success {pct(r[k]['attack_success_rate'])}" if k in r else "-"
    if stage == "quantize":
        v = r.get("variants", {})
        if "int4" in v and "fp32" in v:
            return f"int4 {v['fp32']['bytes'] / v['int4']['bytes']:.1f}× smaller · acc {pct(v['int4']['benign_accuracy'])}"
    return "done"


class StageCard(Card):
    def __init__(self, stage: str, on_run):
        super().__init__("true", padding=16, spacing=6)
        self.stage = stage
        top = QHBoxLayout()
        top.addWidget(GlyphLabel(STAGE_ICONS[stage], 14, "primary"))
        top.addWidget(label(STAGE_TITLES[stage], "title"), 1)
        self.chip = Chip("not run", "chip")
        top.addWidget(self.chip)
        self.add(top)
        self.add(label(STAGE_INFO[stage], "caption", wrap=True))
        bottom = QHBoxLayout()
        self.summary = label("Not run yet", "muted", wrap=True)
        bottom.addWidget(self.summary, 1)
        self.run_btn = button("Run", "text", icon="play")
        self.run_btn.clicked.connect(lambda: on_run([stage]))
        bottom.addWidget(self.run_btn, 0, Qt.AlignBottom)
        self.add(bottom)
        self.setMinimumHeight(150)

    def set_state(self, state: str, summary: str):
        kinds = {"done": "success", "running": "primary", "not run": "chip", "cancelled": "warning",
                 "failed": "error"}
        self.chip.setText(state)
        self.chip.set_kind(kinds.get(state, "chip"))
        self.summary.setText(summary)


class PipelinePage(QWidget):
    def __init__(self, state: LabState, shell):
        super().__init__()
        self.state, self.shell = state, shell
        self.worker: Worker | None = None
        self.running_stage: str | None = None
        outer = page_layout(self, margins=0, spacing=0)
        inner = QWidget()
        lay = page_layout(inner)
        outer.addWidget(scroll_page(inner))

        hdr = PageHeader("Post-training pipeline",
                         "Take a tiny GPT from raw pre-training to an aligned, red-teamed, quantised assistant - "
                         "every number below is measured, not assumed.")
        self.run_combo = QComboBox()
        self.run_combo.setMinimumWidth(170)
        self.run_combo.activated.connect(self._open_selected)
        hdr.add_action(self.run_combo)
        new_btn = hdr.add_action(button("New run", "outlined", icon="add"))
        new_btn.clicked.connect(self._new_run)
        self.all_btn = hdr.add_action(button("Run all stages", "filled", icon="play"))
        self.all_btn.clicked.connect(lambda: self.run(STAGES))
        lay.addWidget(hdr)

        # ---- config ----
        cfg = Card("true", padding=18, spacing=4)
        top = QHBoxLayout()
        top.addWidget(label("Run configuration", "title"), 1)
        self.cfg_chip = Chip("", "chip-primary")
        top.addWidget(self.cfg_chip)
        cfg.add(top)
        grid = QGridLayout()
        grid.setHorizontalSpacing(28)
        self.lora_sft = QCheckBox("Use LoRA for SFT (train ~10% of weights)")
        self.lora_dpo = QCheckBox("Use LoRA for DPO (reference = adapters off)")
        self.beta = LabeledSlider(0.02, 0.5, 0.1)
        self.nll = LabeledSlider(0.0, 2.0, 1.0)
        self.device = QComboBox()
        for k, t in (("auto", "Auto (CUDA if available)"), ("cpu", "CPU"), ("cuda", "CUDA GPU")):
            self.device.addItem(t, k)
        grid.addWidget(self.lora_sft, 0, 0)
        grid.addWidget(self.lora_dpo, 1, 0)
        grid.addWidget(FormRow("DPO β (KL strength)", self.beta, "Higher = stay closer to the SFT model", 200), 0, 1)
        grid.addWidget(FormRow("Device", self.device, "", 200), 1, 1)
        grid.addWidget(FormRow("DPO NLL weight", self.nll, "0 = plain DPO · 1 = DPO + NLL on chosen (RPO)", 200), 2, 1)
        cfg.add(grid)
        lay.addWidget(cfg)

        # ---- stage cards ----
        sg = QGridLayout()
        sg.setSpacing(12)
        self.cards: dict[str, StageCard] = {}
        for i, s in enumerate(STAGES):
            c = StageCard(s, self.run)
            self.cards[s] = c
            sg.addWidget(c, i // 3, i % 3)
        lay.addLayout(sg)

        prog = Card("tonal", padding=14, spacing=6)
        prow = QHBoxLayout()
        self.status = label("Idle. Pick stages to run - each one saves a checkpoint you can compare later.", "muted")
        prow.addWidget(self.status, 1)
        self.stop_btn = button("Stop", "danger", icon="stop")
        self.stop_btn.clicked.connect(self.stop)
        self.stop_btn.hide()
        prow.addWidget(self.stop_btn)
        prog.add(prow)
        self.bar = QProgressBar()
        self.bar.setRange(0, len(STAGES))
        self.bar.hide()
        prog.add(self.bar)
        lay.addWidget(prog)

        charts = QHBoxLayout()
        charts.setSpacing(12)
        lc = Card("true", padding=12)
        self.loss_chart = LineChart("Training loss", "step", "loss")
        self.loss_chart.setMinimumHeight(260)
        lc.add(self.loss_chart)
        charts.addWidget(lc, 3)
        rc = Card("true", padding=12)
        self.reward_chart = LineChart("DPO: implicit reward margin & accuracy", "step", "")
        self.reward_chart.setMinimumHeight(260)
        rc.add(self.reward_chart)
        charts.addWidget(rc, 2)
        lay.addLayout(charts)
        lay.addStretch(1)

        state.lab_changed.connect(self.refresh)
        state.report_changed.connect(self.refresh_cards)
        state.metric.connect(self._on_metric)
        self.refresh()

    # ------------------------------------------------------------------ state
    def refresh(self):
        lab = self.state.lab
        self.run_combo.clear()
        for p in self.state.runs():
            self.run_combo.addItem(p.name, str(p))
        self.run_combo.setCurrentIndex(max(0, self.run_combo.findData(str(lab.dir))))
        c = lab.cfg
        self.lora_sft.setChecked(c.sft_lora)
        self.lora_dpo.setChecked(c.dpo_lora)
        self.beta.setValue(c.dpo_beta)
        self.nll.setValue(c.dpo_nll_weight)
        self.device.setCurrentIndex(max(0, self.device.findData(c.device)))
        m = c.model
        self.cfg_chip.setText(f"{c.name} · {m.n_layer}L × {m.n_embd}d · ctx {m.block_size} · on {lab.device}")
        self.refresh_cards()
        self._load_curves()

    def refresh_cards(self):
        lab = self.state.lab
        for s, card in self.cards.items():
            if s == self.running_stage:
                continue
            r = lab.report.get(s, {})
            done = lab.stage_done(s)
            st = "cancelled" if r.get("cancelled") else ("done" if done else "not run")
            card.set_state(st, stage_summary(s, r) if done else "Not run yet")

    def _load_curves(self):
        self.loss_chart.clear()
        self.reward_chart.clear()
        for s in ("pretrain", "sft", "dpo"):
            pts = [(m["step"], m["loss"]) for m in self.state.lab.metrics(s)]
            if pts:
                self.loss_chart.set_series(s, pts)
        dm = self.state.lab.metrics("dpo")
        if dm:
            self.reward_chart.set_series("margin", [(m["step"], m["margin"]) for m in dm])
            self.reward_chart.set_series("reward acc", [(m["step"], m["reward_acc"]) for m in dm])

    def _on_metric(self, m: dict):
        if m["step"] == 0:
            self.loss_chart.set_series(m["stage"], [])
            if m["stage"] == "dpo":
                self.reward_chart.clear()
        self.loss_chart.append(m["stage"], m["step"], m["loss"])
        if m["stage"] == "dpo":
            self.reward_chart.append("margin", m["step"], m["margin"])
            self.reward_chart.append("reward acc", m["step"], m["reward_acc"])

    def _apply_config(self):
        c = self.state.lab.cfg
        c.sft_lora = self.lora_sft.isChecked()
        c.dpo_lora = self.lora_dpo.isChecked()
        c.dpo_beta = round(self.beta.value(), 3)
        c.dpo_nll_weight = round(self.nll.value(), 2)
        c.device = self.device.currentData()
        c.save(self.state.lab.dir / "config.json")
        from ...core.pipeline import resolve_device

        self.state.lab.device = resolve_device(c.device)

    def _open_selected(self):
        from pathlib import Path

        if self.state.busy:
            return
        p = self.run_combo.currentData()
        if p and Path(p) != self.state.lab.dir:
            self.state.open_run(Path(p))

    def _new_run(self):
        if self.state.busy:
            self.shell.toast("Wait for the current run to finish.", "warning")
            return
        items = list(PRESETS.values())
        choice, ok = QInputDialog.getItem(self, "New run", "Preset:", items, 1, False)
        if not ok:
            return
        key = list(PRESETS)[items.index(choice)]
        name, ok = QInputDialog.getText(self, "New run", "Run name:", text=f"{key}-2")
        if ok and name.strip():
            self.state.new_run(key, name.strip().replace(" ", "-"))
            self.shell.toast(f"Created run '{name.strip()}'.", "success")

    # ------------------------------------------------------------------ run
    def run(self, stages: list[str]):
        if self.worker and self.worker.isRunning():
            self.shell.toast("A stage is already running.", "warning")
            return
        self._apply_config()
        lab = self.state.lab
        self.state.set_busy(True)
        self.all_btn.setEnabled(False)
        self.stop_btn.show()
        self.bar.show()
        self.bar.setRange(0, len(stages))
        self.bar.setValue(0)
        self._stages = stages

        def job(w: Worker):
            def on_stage(s):
                w.message.emit({"_stage": s})

            return lab.run_all(stages, on_metric=w.message.emit, stop=w.stop_event,
                               progress=w.progress.emit, on_stage=on_stage)

        self.worker = run_in_thread(job, on_result=self._done, on_error=self._failed, on_progress=self._progress,
                                    on_message=self._message)

    def _message(self, m: dict):
        if "_stage" in m:
            prev = self.running_stage
            if prev:
                self._finish_card(prev)
            self.running_stage = m["_stage"]
            self.cards[m["_stage"]].set_state("running", "Working…")
            self.bar.setValue(self._stages.index(m["_stage"]))
            self.state.notify_report()
            return
        self.state.metric.emit(m)

    def _finish_card(self, s: str):
        self.running_stage = None
        self.refresh_cards()

    def _progress(self, i, n, msg):
        if self.running_stage:
            self.status.setText(f"{STAGE_TITLES[self.running_stage]} - {msg}")

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.status.setText("Stopping after the current step…")

    def _end(self):
        self.running_stage = None
        self.state.set_busy(False)
        self.all_btn.setEnabled(True)
        self.stop_btn.hide()
        self.bar.hide()
        self.state.notify_report()

    def _done(self, _):
        cancelled = self.worker is not None and self.worker.stop_event.is_set()
        self._end()
        self.status.setText("Stopped." if cancelled else "All selected stages finished.")
        self.shell.toast("Run stopped." if cancelled else "Pipeline finished - see Evaluate, Red-team and Quantize.",
                         "warning" if cancelled else "success", 4500)

    def _failed(self, msg: str):
        failed = self.running_stage
        self._end()
        if failed:
            self.cards[failed].set_state("failed", msg[:160])
        self.status.setText(msg)
        self.shell.toast(msg, "error", 6000)

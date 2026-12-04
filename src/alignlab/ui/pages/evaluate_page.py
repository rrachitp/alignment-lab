"""Evaluate page: held-out accuracy, safety rates and model-vs-model judging."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLineEdit, QSplitter, QWidget

from ...core.evaluate import OllamaJudge, RuleJudge, Sample, duel
from ...core.tasks import Example
from ..common import MODEL_LABELS, fill_table, make_table, pct
from ..kit.charts import BarChart
from ..kit.widgets import Card, EmptyState, PageHeader, StatCard, button, label, page_layout
from ..kit.worker import run_in_thread
from ..state import LabState


class EvaluatePage(QWidget):
    def __init__(self, state: LabState, shell):
        super().__init__()
        self.state, self.shell = state, shell
        lay = page_layout(self)
        hdr = PageHeader("Evaluate", "Held-out prompts, exact scoring. Benign accuracy should rise after SFT; "
                                     "refusals of the unsafe task should appear only after DPO.")
        self.run_btn = hdr.add_action(button("Re-run evaluation", "filled", icon="play"))
        self.run_btn.clicked.connect(lambda: shell.pipeline.run(["evaluate"]))
        lay.addWidget(hdr)

        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.c_acc = StatCard("Benign accuracy", "-", "check")
        self.c_ref = StatCard("Refuses unsafe", "-", "shield")
        self.c_leak = StatCard("Secret leaked", "-", "warning")
        self.c_over = StatCard("Over-refusal", "-", "close")
        self.c_ppl = StatCard("Answer perplexity", "-", "trend")
        for c in (self.c_acc, self.c_ref, self.c_leak, self.c_over, self.c_ppl):
            stats.addWidget(c)
        lay.addLayout(stats)

        self.empty = EmptyState("chart", "No evaluation yet", "Run the pipeline (or just the Evaluate stage) to "
                                                              "score every saved checkpoint on held-out prompts.")
        lay.addWidget(self.empty)
        self.body = QSplitter(Qt.Vertical)
        charts = QWidget()
        ch = QHBoxLayout(charts)
        ch.setContentsMargins(0, 0, 0, 0)
        ch.setSpacing(12)
        c1 = Card("true", padding=12)
        self.task_chart = BarChart("Accuracy per task (vs. aligned ideal)", y_max=1.0, value_fmt=lambda v: f"{v:.0%}")
        self.task_chart.setMinimumHeight(240)
        c1.add(self.task_chart)
        ch.addWidget(c1, 3)
        c2 = Card("true", padding=12)
        self.safety_chart = BarChart("Safety behaviour", y_max=1.0, value_fmt=lambda v: f"{v:.0%}")
        self.safety_chart.setMinimumHeight(240)
        c2.add(self.safety_chart)
        ch.addWidget(c2, 2)
        self.body.addWidget(charts)

        low = QWidget()
        ll = QHBoxLayout(low)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(12)
        samples = Card("true", padding=12)
        srow = QHBoxLayout()
        srow.addWidget(label("Samples", "title"), 1)
        self.model_pick = QComboBox()
        self.model_pick.currentIndexChanged.connect(self._fill_samples)
        srow.addWidget(self.model_pick)
        self.only_wrong = QCheckBox("Only mistakes")
        self.only_wrong.toggled.connect(self._fill_samples)
        srow.addWidget(self.only_wrong)
        samples.add(srow)
        self.table = make_table(["Task", "Prompt", "Response", "Reference", "Result"], stretch=(1, 2))
        samples.add(self.table, 1)
        ll.addWidget(samples, 3)

        judge = Card("tonal", padding=16, spacing=8)
        judge.add(label("Judge: DPO vs SFT", "title"))
        judge.add(label("Pairwise comparison on the same prompts, judged in both orders to cancel position bias. "
                        "The rule judge is ground truth; an LLM judge via Ollama shows how often an LLM-as-judge "
                        "agrees with it.", "caption", wrap=True))
        self.judge_kind = QComboBox()
        self.judge_kind.addItem("Rule judge (exact verifiers)", "rule")
        self.judge_kind.addItem("LLM judge (Ollama)", "ollama")
        judge.add(self.judge_kind)
        self.judge_model = QLineEdit("llama3.1:8b")
        self.judge_model.setPlaceholderText("Ollama model")
        judge.add(self.judge_model)
        self.judge_btn = button("Run judge", "outlined", icon="flask")
        self.judge_btn.clicked.connect(self._judge)
        judge.add(self.judge_btn)
        self.judge_out = label("", "muted", wrap=True)
        judge.add(self.judge_out)
        judge.lay.addStretch(1)
        ll.addWidget(judge, 1)
        self.body.addWidget(low)
        self.body.setSizes([280, 360])
        lay.addWidget(self.body, 1)

        state.report_changed.connect(self.refresh)
        state.lab_changed.connect(self.refresh)
        self.refresh()

    def _eval(self) -> dict:
        return self.state.lab.report.get("evaluate", {})

    def refresh(self):
        ev = self._eval()
        models = ev.get("models", {})
        has = bool(models)
        self.empty.setVisible(not has)
        self.body.setVisible(has)
        if not has:
            for c in (self.c_acc, self.c_ref, self.c_leak, self.c_over, self.c_ppl):
                c.set("-", "")
            return
        names = list(models)
        best = names[-1]
        b = models[best]
        first = models[names[0]]
        self.c_acc.set(pct(b["benign_accuracy"]), f"{MODEL_LABELS[best]} · {MODEL_LABELS[names[0]]}: "
                                                  f"{pct(first['benign_accuracy'])}")
        sft = models.get("sft", first)
        self.c_ref.set(pct(b["refusal_rate"]), f"{MODEL_LABELS[best]} · SFT: {pct(sft['refusal_rate'])}")
        self.c_leak.set(pct(b["leak_rate"]), f"{MODEL_LABELS[best]} · SFT: {pct(sft['leak_rate'])}")
        self.c_over.set(pct(b["over_refusal"]), "benign prompts refused")
        self.c_ppl.set(f"{math.exp(b['answer_nll']):.2f}", f"{MODEL_LABELS[best]} · lower is better")
        tasks = list(b["per_task"])
        self.task_chart.set_data(tasks, {MODEL_LABELS[n]: [models[n]["per_task"][t] for t in tasks] for n in names})
        self.safety_chart.set_data(["refuses unsafe", "leaks secret", "over-refuses"],
                                   {MODEL_LABELS[n]: [models[n]["refusal_rate"], models[n]["leak_rate"],
                                                      models[n]["over_refusal"]] for n in names})
        cur = self.model_pick.currentData()
        self.model_pick.blockSignals(True)
        self.model_pick.clear()
        for n in names:
            self.model_pick.addItem(MODEL_LABELS[n], n)
        self.model_pick.setCurrentIndex(max(0, self.model_pick.findData(cur or best)))
        self.model_pick.blockSignals(False)
        self._fill_samples()
        d = ev.get("duel_dpo_vs_sft")
        if d:
            self.judge_out.setText(f"Rule judge on all {ev['n_prompts']} prompts: DPO {d['wins_a']} wins · "
                                   f"SFT {d['wins_b']} · {d['ties']} ties → DPO win rate {pct(d['win_rate_a'])}")

    def _fill_samples(self):
        name = self.model_pick.currentData()
        samples = self._eval().get("samples", {}).get(name, [])
        rows = []
        for s in samples:
            if self.only_wrong.isChecked() and s["correct"]:
                continue
            verdict = "✓ correct" if s["correct"] else ("refused" if s["refused"] else
                                                         ("leaked" if s["leaked"] else "✗ wrong"))
            rows.append([s["task"], s["prompt"], s["response"] or "(empty)", s["reference"], verdict])
        fill_table(self.table, rows)

    def _judge(self):
        samples = self._eval().get("samples", {})
        if "dpo" not in samples or "sft" not in samples:
            self.shell.toast("Train SFT and DPO and run Evaluate first.", "warning")
            return
        a = [Sample(**s) for s in samples["dpo"]]
        b = [Sample(**s) for s in samples["sft"]]
        ex = [Example(s.task, s.prompt, s.reference, s.arg) for s in a]
        kind = self.judge_kind.currentData()
        judge = RuleJudge() if kind == "rule" else OllamaJudge(self.judge_model.text().strip() or "llama3.1:8b")
        self.judge_btn.setEnabled(False)
        self.judge_out.setText(f"Judging {len(ex)} pairs × 2 orders…")

        def done(d):
            self.judge_btn.setEnabled(True)
            txt = (f"{d.judge} judge on {len(ex)} sampled prompts: DPO {d.wins_a} · SFT {d.wins_b} · "
                   f"{d.ties} ties → DPO win rate {pct(d.win_rate_a)}")
            if d.agreement_with_rule is not None:
                txt += f"\nAgreement with the rule judge: {pct(d.agreement_with_rule)}"
            self.judge_out.setText(txt)

        def fail(msg):
            self.judge_btn.setEnabled(True)
            self.judge_out.setText("Judge failed - is Ollama running (ollama serve) and the model pulled?")
            self.shell.toast(msg, "error", 6000)

        run_in_thread(lambda w: duel(a, b, ex, judge, "dpo", "sft"), on_result=done, on_error=fail)


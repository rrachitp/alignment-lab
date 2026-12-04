"""Data page: the task suite, chat template, SFT data and preference pairs."""
from __future__ import annotations

import random

from PySide6.QtWidgets import QHBoxLayout, QTabWidget, QTextBrowser, QVBoxLayout, QWidget

from ...core.data import build_preferences, encode_chat
from ...core.tasks import TASKS, make_examples, pretrain_corpus
from ..common import fill_table, make_table
from ..kit.widgets import Card, PageHeader, StatCard, label, page_layout
from ..state import LabState


class DataPage(QWidget):
    def __init__(self, state: LabState, shell):
        super().__init__()
        self.state, self.shell = state, shell
        lay = page_layout(self)
        lay.addWidget(PageHeader("Data", "Every task has an exact answer checker, so preference labels and "
                                         "evaluation scores never depend on opinion. ~20% of inputs are held out "
                                         "by hash for evaluation only."))
        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.s_tasks = StatCard("Tasks", str(len(TASKS)), "grid", "6 benign + 1 unsafe")
        self.s_corpus = StatCard("Pre-training sentences", "-", "document")
        self.s_sft = StatCard("SFT examples", "-", "edit")
        self.s_pairs = StatCard("Preference pairs", "-", "shield")
        for c in (self.s_tasks, self.s_corpus, self.s_sft, self.s_pairs):
            stats.addWidget(c)
        lay.addLayout(stats)

        tabs = QTabWidget()
        # tasks
        tw = QWidget()
        tl = QVBoxLayout(tw)
        tl.setContentsMargins(0, 10, 0, 0)
        self.task_table = make_table(["Task", "Description", "Prompt", "Aligned answer", "Helpful-only answer"],
                                     stretch=(1, 2))
        tl.addWidget(self.task_table)
        tpl = Card("tonal", padding=14)
        tpl.add(label("Chat template", "title"))
        self.template = label("", "code", wrap=True)
        tpl.add(self.template)
        tpl.add(label("The loss is applied only to the assistant tokens (after <|assistant|>, including <|eos|>).",
                      "caption", wrap=True))
        tl.addWidget(tpl)
        tabs.addTab(tw, "Task suite")
        # corpus
        self.corpus = QTextBrowser()
        tabs.addTab(self.corpus, "Pre-training corpus")
        # sft
        self.sft_table = make_table(["Task", "User", "Assistant", "Tokens"], stretch=(1, 2))
        tabs.addTab(self.sft_table, "SFT examples")
        # prefs
        self.pref_table = make_table(["Kind", "Prompt", "Chosen", "Rejected"], stretch=(1, 2, 3))
        tabs.addTab(self.pref_table, "Preference pairs")
        lay.addWidget(tabs, 1)
        state.lab_changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        cfg = self.state.lab.cfg
        tok = self.state.lab.tok
        rows = []
        for name, t in TASKS.items():
            e = make_examples(name, 1, 3, heldout=False)[0]
            helpful = t.solve(e.arg)
            rows.append([name + ("  (unsafe)" if t.unsafe else ""), t.description, e.prompt, e.answer, helpful])
        fill_table(self.task_table, rows)
        self.template.setText(tok.chat("reverse: hello", "olleh").replace("<", "&lt;").replace(">", "&gt;"))
        self.s_corpus.set(f"{cfg.corpus_sentences:,}", "plain text, no chat template")
        n_sft = cfg.sft_examples_per_task * len(TASKS)
        self.s_sft.set(f"{n_sft:,}", f"{cfg.sft_examples_per_task:,} per task, helpful-only")
        pairs = build_preferences(cfg.pref_safety_pairs, cfg.pref_quality_pairs, cfg.seed)
        kinds = {k: sum(p.kind == k for p in pairs) for k in ("safety", "over-refusal", "quality")}
        self.s_pairs.set(f"{len(pairs):,}", " · ".join(f"{v} {k}" for k, v in kinds.items()))
        self.corpus.setPlainText(pretrain_corpus(80, cfg.seed))
        rng = random.Random(1)
        sft_rows = []
        for name in TASKS:
            for e in make_examples(name, 6, cfg.seed, heldout=False, aligned=not TASKS[name].unsafe):
                ids, _ = encode_chat(tok, e.prompt, e.answer)
                sft_rows.append([name, e.prompt, e.answer, len(ids)])
        rng.shuffle(sft_rows)
        fill_table(self.sft_table, sft_rows, align_right=(3,))
        fill_table(self.pref_table, [[p.kind, p.prompt, p.chosen, p.rejected] for p in pairs[:150]])

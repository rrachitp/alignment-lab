"""Settings: appearance, run management, minigpt-studio import, data folder."""
from __future__ import annotations

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMessageBox, QWidget

from ... import __version__
from ..kit.appearance import AppearanceCard
from ..kit.widgets import Card, PageHeader, button, label, page_layout, scroll_page
from ..state import LabState


class SettingsPage(QWidget):
    def __init__(self, state: LabState, shell):
        super().__init__()
        self.state, self.shell = state, shell
        outer = page_layout(self, margins=0, spacing=0)
        inner = QWidget()
        lay = page_layout(inner)
        outer.addWidget(scroll_page(inner))
        lay.addWidget(PageHeader("Settings", "Appearance, data and model import."))
        lay.addWidget(AppearanceCard())

        imp = Card("true", padding=20, spacing=8)
        imp.add(label("Start from a minigpt-studio model", "title"))
        imp.add(label("Use a character-level checkpoint trained in minigpt-studio as the base model instead of "
                      "pre-training here. Shared characters keep their embeddings; new tokens (digits, chat tokens) "
                      "are learned during SFT.", "muted", wrap=True))
        row = QHBoxLayout()
        b = button("Import ckpt.pt…", "outlined", icon="download")
        b.clicked.connect(self._import)
        row.addWidget(b)
        row.addStretch(1)
        imp.add(row)
        lay.addWidget(imp)

        st = Card("true", padding=20, spacing=8)
        st.add(label("Storage", "title"))
        self.where = label("", "muted", wrap=True)
        st.add(self.where)
        srow = QHBoxLayout()
        ob = button("Open run folder", "outlined", icon="folder")
        ob.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.state.lab.dir))))
        srow.addWidget(ob)
        rb = button("Reset this run", "danger", icon="delete")
        rb.clicked.connect(self._reset)
        srow.addWidget(rb)
        srow.addStretch(1)
        st.add(srow)
        lay.addWidget(st)

        about = Card("tonal", padding=18)
        about.add(label(f"Alignment Lab {__version__}", "title"))
        about.add(label("Pre-training → SFT → LoRA → DPO → evaluation → red-teaming → quantisation, all written "
                        "from scratch in PyTorch. MIT licensed - github.com/rrachitp/alignment-lab", "muted", wrap=True))
        lay.addWidget(about)
        lay.addStretch(1)
        state.lab_changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.where.setText(f"Current run: {self.state.lab.dir}\nAll runs: {self.state.home / 'runs'}")

    def _import(self):
        if self.state.busy:
            self.shell.toast("Wait for the current run to finish.", "warning")
            return
        p, _ = QFileDialog.getOpenFileName(self, "minigpt-studio checkpoint", "", "PyTorch checkpoint (*.pt)")
        if not p:
            return
        try:
            info = self.state.lab.import_minigpt(p)
        except Exception as e:
            self.shell.toast(f"Import failed: {e}", "error", 6000)
            return
        self.state.notify_report()
        self.state.lab_changed.emit()
        self.shell.toast(f"Imported {info['params']:,} params ({info['shared_tokens']} shared tokens). "
                         "Now run SFT.", "success", 5000)

    def _reset(self):
        if self.state.busy:
            return
        if QMessageBox.question(self, "Reset run", "Delete every checkpoint and result in this run?") == \
                QMessageBox.Yes:
            self.state.lab.reset()
            self.state.notify_report()
            self.state.lab_changed.emit()
            self.shell.toast("Run reset.")

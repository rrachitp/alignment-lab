"""Alignment Lab desktop application."""
from __future__ import annotations

import sys

from .kit.shell import AppShell, create_app
from .pages.data_page import DataPage
from .pages.evaluate_page import EvaluatePage
from .pages.pipeline_page import PipelinePage
from .pages.playground_page import PlaygroundPage
from .pages.quantize_page import QuantizePage
from .pages.redteam_page import RedTeamPage
from .pages.settings_page import SettingsPage
from .state import LabState


class MainWindow(AppShell):
    def __init__(self, state: LabState):
        super().__init__("Alignment Lab - LLM post-training, end to end", "Align\nLab", "A")
        self.state = state
        self.pipeline = PipelinePage(state, self)
        self.data = DataPage(state, self)
        self.evaluate = EvaluatePage(state, self)
        self.redteam = RedTeamPage(state, self)
        self.quantize = QuantizePage(state, self)
        self.playground = PlaygroundPage(state, self)
        self.settings_page = SettingsPage(state, self)
        self.add_page("pipeline", "flask", "Pipeline", self.pipeline)
        self.add_page("data", "library", "Data", self.data)
        self.add_page("evaluate", "chart", "Evaluate", self.evaluate)
        self.add_page("redteam", "shield", "Red-team", self.redteam)
        self.add_page("quantize", "speed", "Quantize", self.quantize)
        self.add_page("playground", "chat", "Playground", self.playground)
        self.add_page("settings", "settings", "Settings", self.settings_page, bottom=True)


def main() -> int:
    app, _ = create_app("rrachitp", "AlignmentLab")
    win = MainWindow(LabState())
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

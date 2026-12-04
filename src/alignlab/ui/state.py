"""Shared application state: the open Lab run plus signals the pages listen to."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..config import app_home, preset
from ..core.pipeline import Lab


class LabState(QObject):
    lab_changed = Signal()          # a different run was opened
    report_changed = Signal()       # a stage finished
    metric = Signal(object)         # live training metric dict
    busy_changed = Signal(bool)

    def __init__(self, home: Path | None = None, lab: Lab | None = None):
        super().__init__()
        self.home = Path(home) if home else app_home()
        self.lab = lab or self._open_default()
        self.busy = False
        self._quant_cache: dict = {}

    def _open_default(self) -> Lab:
        runs = self.runs()
        if runs:
            return Lab(None, runs[0])
        return Lab(preset("quick"), self.home / "runs" / "quick")

    def runs(self) -> list[Path]:
        root = self.home / "runs"
        if not root.exists():
            return []
        return sorted((p for p in root.iterdir() if (p / "config.json").exists()),
                      key=lambda p: (p / "config.json").stat().st_mtime, reverse=True)

    def open_run(self, path: Path) -> None:
        self.lab = Lab(None, path)
        self._quant_cache.clear()
        self.lab_changed.emit()

    def new_run(self, preset_name: str, name: str | None = None) -> None:
        cfg = preset(preset_name)
        if name:
            cfg.name = name
        self.lab = Lab(cfg, self.home / "runs" / cfg.name)
        self._quant_cache.clear()
        self.lab_changed.emit()

    def set_busy(self, on: bool) -> None:
        self.busy = on
        self.busy_changed.emit(on)

    def notify_report(self) -> None:
        self._quant_cache.clear()
        self.report_changed.emit()

    def model(self, name: str):
        """Load ``base``/``sft``/``dpo`` or a quantised ``dpo-int8``/``dpo-int4`` variant (cached)."""
        if name in self._quant_cache:
            return self._quant_cache[name]
        if "-int" in name:
            from ..core.quant import quantize_model

            src, bits = name.split("-int")
            m, _ = quantize_model(self.lab.load_model(src), int(bits), self.lab.cfg.int4_group_size)
        else:
            m = self.lab.load_model(name)
        self._quant_cache[name] = m
        return m

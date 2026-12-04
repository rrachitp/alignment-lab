"""Small helpers for building settings-style forms."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QSlider, QVBoxLayout, QWidget

from .widgets import label


class FormRow(QWidget):
    """Label (+ optional help text) on the left, control on the right."""

    def __init__(self, title: str, control: QWidget, help_text: str = "", control_width: int = 300):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(16)
        col = QVBoxLayout()
        col.setSpacing(1)
        col.addWidget(label(title))
        if help_text:
            col.addWidget(label(help_text, "caption", wrap=True))
        lay.addLayout(col, 1)
        if control_width:
            control.setFixedWidth(control_width)
        lay.addWidget(control, 0, Qt.AlignVCenter)
        self.control = control


class LabeledSlider(QWidget):
    """Slider with a live value read-out; works with floats via ``scale``."""

    def __init__(self, lo: float, hi: float, value: float, scale: int = 100, fmt: str = "{:.2f}"):
        super().__init__()
        self.scale, self.fmt = scale, fmt
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(lo * scale), int(hi * scale))
        self.slider.setValue(int(round(value * scale)))
        self.read = label(fmt.format(value), "muted")
        self.read.setFixedWidth(46)
        self.read.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.slider.valueChanged.connect(lambda v: self.read.setText(self.fmt.format(v / self.scale)))
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.read)

    def value(self) -> float:
        return self.slider.value() / self.scale

    def setValue(self, v: float) -> None:
        self.slider.setValue(int(round(v * self.scale)))

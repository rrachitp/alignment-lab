"""'Appearance' settings card: theme mode + dynamic accent colour picker."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QButtonGroup, QCheckBox, QColorDialog, QGridLayout, QHBoxLayout, QWidget, QFrame

from .theme import ACCENT_PRESETS, ThemeManager, windows_accent_color
from .widgets import Card, ColorSwatch, SegmentedControl, button, label


class PalettePreview(QWidget):
    """Row of rounded tiles showing the generated scheme roles."""

    ROLES = [
        ("primary", "Primary"), ("primary_container", "Container"), ("tertiary", "Tertiary"),
        ("secondary_container", "Secondary"), ("surface_container", "Surface"), ("outline", "Outline"),
    ]

    def __init__(self):
        super().__init__()
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(8)
        self.tiles = []
        for role, name in self.ROLES:
            t = QFrame()
            t.setObjectName("tile")
            t.setFixedHeight(54)
            t.setMinimumWidth(70)
            inner = QHBoxLayout(t)
            inner.setContentsMargins(8, 4, 8, 4)
            lab = label(name)
            lab.setAlignment(Qt.AlignBottom | Qt.AlignLeft)
            inner.addWidget(lab)
            self.tiles.append((t, lab, role))
            self.lay.addWidget(t, 1)
        ThemeManager.instance().changed.connect(self.refresh)
        self.refresh(ThemeManager.instance().scheme)

    def refresh(self, s):
        for t, lab, role in self.tiles:
            bg = QColor(getattr(s, role))
            fg = "#000000" if bg.lightnessF() > 0.55 else "#ffffff"
            t.setStyleSheet(f"QFrame#tile {{ background: {bg.name()}; border-radius: 12px; border: 1px solid {s.outline_variant}; }}")
            lab.setStyleSheet(f"color: {fg}; font-size: 8pt; font-weight: 600;")


class AppearanceCard(Card):
    def __init__(self):
        super().__init__("true", padding=20, spacing=14)
        tm = ThemeManager.instance()
        self.add(label("Appearance", "title"))
        self.add(label("Pick a theme and an accent. The whole interface is regenerated from one colour, "
                       "like Material You on Android.", "muted", wrap=True))

        row = QHBoxLayout()
        row.addWidget(label("Theme"), 0)
        row.addStretch(1)
        self.mode = SegmentedControl([("light", "Light"), ("dark", "Dark"), ("system", "System")], tm.mode)
        self.mode.setFixedWidth(330)
        self.mode.changed.connect(tm.set_mode)
        row.addWidget(self.mode)
        self.add(row)

        self.add(label("Accent colour", "subtitle"))
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.swatches: list[ColorSwatch] = []
        for i, (name, hexc) in enumerate(ACCENT_PRESETS.items()):
            sw = ColorSwatch(hexc, name)
            sw.clicked.connect(lambda _=False, c=hexc: tm.set_accent(c))
            self.group.addButton(sw)
            self.swatches.append(sw)
            grid.addWidget(sw, i // 12, i % 12)
        self.custom_btn = button("Custom…", "outlined", icon="palette")
        self.custom_btn.clicked.connect(self._pick_custom)
        grid.addWidget(self.custom_btn, 0, 12, Qt.AlignVCenter)
        grid.setColumnStretch(13, 1)
        self.add(grid_host)

        self.win_accent = QCheckBox("Use my Windows accent colour")
        wa = windows_accent_color()
        if wa is None:
            self.win_accent.setEnabled(False)
            self.win_accent.setToolTip("Only available on Windows")
        self.win_accent.setChecked(tm.use_windows_accent)
        self.win_accent.toggled.connect(tm.set_use_windows_accent)
        self.add(self.win_accent)

        self.add(label("Generated palette", "subtitle"))
        self.add(PalettePreview())
        tm.changed.connect(self._sync)
        self._sync(tm.scheme)

    def _pick_custom(self):
        tm = ThemeManager.instance()
        c = QColorDialog.getColor(QColor(tm.accent), self, "Pick an accent colour")
        if c.isValid():
            tm.set_accent(c.name())

    def _sync(self, s):
        tm = ThemeManager.instance()
        self.mode.set_current(tm.mode)
        current = tm.accent.lower()
        matched = False
        for sw in self.swatches:
            on = (not tm.use_windows_accent) and sw.color.lower() == current
            sw.setChecked(on)
            matched |= on
            sw.update()
        if not matched:
            self.group.setExclusive(False)
            for sw in self.swatches:
                sw.setChecked(False)
            self.group.setExclusive(True)
        self.win_accent.blockSignals(True)
        self.win_accent.setChecked(tm.use_windows_accent)
        self.win_accent.blockSignals(False)

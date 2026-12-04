"""Application shell: navigation rail + page stack + toasts + theme wiring."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QIcon, QKeySequence, QPainter, QPixmap, QColor, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFrame, QHBoxLayout, QMainWindow, QStackedWidget, QVBoxLayout, QWidget,
)

from .icons import refresh_all_icons, set_icon
from .theme import ThemeManager, style_native_titlebar
from .widgets import NavButton, Toast, button, label


def create_app(org: str, app_name: str, argv=None) -> tuple[QApplication, ThemeManager]:
    """Create the QApplication with high-DPI + theming configured."""
    if sys.platform == "win32":
        try:  # separate taskbar icon from python.exe
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{org}.{app_name}")
        except Exception:
            pass
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName(app_name)
    app.setOrganizationName(org)
    app.setStyle("Fusion")
    f = QFont("Segoe UI Variable Text")
    if not f.exactMatch():
        f = QFont("Segoe UI")
    f.setPointSizeF(10)
    app.setFont(f)
    tm = ThemeManager.init(org, app_name)
    tm.changed.connect(refresh_all_icons)
    tm.apply()
    return app, tm


def brand_icon(letter: str, color: str, size: int = 64) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(0, 0, size, size, size * 0.28, size * 0.28)
    p.setPen(QColor("white"))
    f = QFont("Segoe UI", int(size * 0.42))
    f.setBold(True)
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignCenter, letter)
    p.end()
    return QIcon(pm)


class AppShell(QMainWindow):
    def __init__(self, app_title: str, brand: str, brand_letter: str = "A"):
        super().__init__()
        self.setWindowTitle(app_title)
        self.resize(1320, 840)
        self.setMinimumSize(980, 640)
        self._brand_letter = brand_letter
        tm = ThemeManager.instance()

        root = QWidget()
        root.setObjectName("Root")
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        # ---- navigation rail ----
        self.rail = QFrame()
        self.rail.setObjectName("NavRail")
        self.rail.setFixedWidth(92)
        rv = QVBoxLayout(self.rail)
        rv.setContentsMargins(6, 16, 6, 14)
        rv.setSpacing(4)
        self.brand = label(brand, "brand")
        self.brand.setAlignment(Qt.AlignCenter)
        self.brand.setWordWrap(True)
        rv.addWidget(self.brand)
        rv.addSpacing(14)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_box = QVBoxLayout()
        self.nav_box.setSpacing(6)
        rv.addLayout(self.nav_box)
        rv.addStretch(1)
        self.bottom_box = QVBoxLayout()
        self.bottom_box.setSpacing(6)
        rv.addLayout(self.bottom_box)
        self.theme_btn = button("", "icon", tooltip="Toggle light / dark  (Ctrl+T)")
        self.theme_btn.setFixedSize(44, 44)
        self.theme_btn.clicked.connect(tm.toggle_dark)
        rv.addWidget(self.theme_btn, 0, Qt.AlignHCenter)
        h.addWidget(self.rail)

        # ---- content ----
        self.content = QWidget()
        self.content.setObjectName("Content")
        cv = QVBoxLayout(self.content)
        cv.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        cv.addWidget(self.stack)
        h.addWidget(self.content, 1)
        self.setCentralWidget(root)

        self.pages: dict[str, QWidget] = {}
        self._nav_buttons: dict[str, NavButton] = {}
        tm.changed.connect(self._on_theme)
        self._on_theme(tm.scheme)
        QShortcut(QKeySequence("Ctrl+T"), self, activated=tm.toggle_dark)

    # ------------------------------------------------------------------
    def add_page(self, key: str, icon: str, text: str, widget: QWidget, bottom: bool = False) -> QWidget:
        idx = self.stack.addWidget(widget)
        btn = NavButton(icon, text)
        btn.clicked.connect(lambda: self.stack.setCurrentIndex(idx))
        self.nav_group.addButton(btn)
        (self.bottom_box if bottom else self.nav_box).addWidget(btn, 0, Qt.AlignHCenter)
        self.pages[key] = widget
        self._nav_buttons[key] = btn
        n = len(self._nav_buttons)
        if n <= 9:
            QShortcut(QKeySequence(f"Ctrl+{n}"), self, activated=lambda k=key: self.go(k))
        if n == 1:
            btn.setChecked(True)
        return widget

    def go(self, key: str):
        btn = self._nav_buttons[key]
        btn.setChecked(True)
        self.stack.setCurrentWidget(self.pages[key])

    def toast(self, text: str, kind: str = "info", ms: int = 3200):
        Toast(self.content, text, kind, ms)

    # ------------------------------------------------------------------
    def _on_theme(self, scheme):
        set_icon(self.theme_btn, "brightness" if scheme.dark else "moon", "on_surface_variant", 18)
        self.setWindowIcon(brand_icon(self._brand_letter, scheme.primary))
        style_native_titlebar(self, scheme)
        for b in self._nav_buttons.values():
            b.update()

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, lambda: style_native_titlebar(self, ThemeManager.instance().scheme))

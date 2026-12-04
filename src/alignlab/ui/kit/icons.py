"""Icon helper built on the Windows *Segoe Fluent Icons* / *Segoe MDL2 Assets* fonts.

Both fonts ship with Windows 10/11, so the app needs no icon files.
On other platforms a Unicode fallback glyph is used.
Icons are re-coloured automatically when the theme changes.
"""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QAbstractButton, QApplication

# name: (segoe codepoint, unicode fallback)
GLYPHS: dict[str, tuple[str, str]] = {
    "home": ("", "⌂"),
    "chat": ("", "✉"),
    "document": ("", "▤"),
    "library": ("", "▥"),
    "settings": ("", "⚙"),
    "search": ("", "⌕"),
    "folder": ("", "▭"),
    "add": ("", "+"),
    "delete": ("", "✕"),
    "play": ("", "▶"),
    "stop": ("", "■"),
    "refresh": ("", "↻"),
    "send": ("", "➤"),
    "robot": ("", "◉"),
    "chart": ("", "▲"),
    "calculator": ("", "∑"),
    "code": ("", "</>"),
    "brightness": ("", "☀"),
    "moon": ("", "☾"),
    "palette": ("", "◐"),
    "upload": ("", "↑"),
    "download": ("", "↓"),
    "info": ("", "i"),
    "warning": ("", "!"),
    "check": ("", "✓"),
    "close": ("", "✕"),
    "copy": ("", "⎘"),
    "save": ("", "💾"),
    "globe": ("", "◍"),
    "clock": ("", "◷"),
    "speed": ("", "◔"),
    "network": ("", "⇄"),
    "cloud": ("", "☁"),
    "history": ("", "↺"),
    "edit": ("", "✎"),
    "flask": ("", "⚗"),
    "brain": ("", "✦"),
    "tools": ("", "⚒"),
    "memory": ("", "▦"),
    "eye": ("", "◉"),
    "grid": ("", "▦"),
    "server": ("", "▣"),
    "pulse": ("", "∿"),
    "shield": ("", "◈"),
    "link": ("", "⛓"),
    "sparkle": ("", "✦"),
    "trend": ("", "↗"),
    "filter": ("", "⧩"),
    "open": ("", "↗"),
    "chevron_right": ("", "›"),
    "more": ("", "⋯"),
}


@lru_cache(maxsize=1)
def icon_font_family() -> str | None:
    families = set(QFontDatabase.families())
    for fam in ("Segoe Fluent Icons", "Segoe MDL2 Assets"):
        if fam in families:
            return fam
    return None


def glyph(name: str) -> str:
    code, fallback = GLYPHS.get(name, ("", "•"))
    return code if icon_font_family() else fallback


def icon_font(pt: float = 12) -> QFont:
    fam = icon_font_family()
    f = QFont(fam) if fam else QFont()
    f.setPointSizeF(pt)
    return f


def make_icon(name: str, color: str | QColor, size: int = 20) -> QIcon:
    dpr = QApplication.instance().devicePixelRatio() if QApplication.instance() else 1.0
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    p.setPen(QColor(color))
    f = icon_font(size * 0.62)
    if not icon_font_family():
        f.setPixelSize(int(size * 0.8))
    p.setFont(f)
    p.drawText(QRectF(0, 0, size, size), Qt.AlignCenter, glyph(name))
    p.end()
    return QIcon(pm)


def set_icon(button: QAbstractButton, name: str, role: str = "on_surface_variant", size: int = 18) -> None:
    """Attach a theme-aware icon to a button (re-coloured on theme change)."""
    from .theme import ThemeManager

    button.setProperty("glyph", name)
    button.setProperty("glyph_role", role)
    button.setProperty("glyph_size", size)
    scheme = ThemeManager.instance().scheme
    button.setIcon(make_icon(name, getattr(scheme, role), size))
    button.setIconSize(QSize(size, size))


def refresh_all_icons(scheme) -> None:
    app = QApplication.instance()
    if not app:
        return
    for w in app.allWidgets():
        name = w.property("glyph")
        if name and isinstance(w, QAbstractButton):
            role = w.property("glyph_role") or "on_surface_variant"
            size = int(w.property("glyph_size") or 18)
            w.setIcon(make_icon(name, getattr(scheme, role), size))

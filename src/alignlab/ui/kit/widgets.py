"""Reusable themed widgets (cards, chips, stat tiles, segmented controls...)."""
from __future__ import annotations

from PySide6.QtCore import (
    Property, QEasingCurve, QPoint, QPropertyAnimation, QRectF, QSize, Qt, QTimer, Signal,
)
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from .icons import glyph, icon_font, icon_font_family, set_icon
from .theme import ThemeManager, apply_role


def label(text: str = "", role: str | None = None, wrap: bool = False) -> QLabel:
    lbl = QLabel(text)
    if role:
        lbl.setProperty("role", role)
    lbl.setWordWrap(wrap)
    return lbl


def button(text: str = "", variant: str | None = None, icon: str | None = None,
           icon_role: str | None = None, tooltip: str | None = None) -> QPushButton:
    btn = QPushButton(text)
    btn.setCursor(Qt.PointingHandCursor)
    if variant:
        btn.setProperty("variant", variant)
    if icon:
        role = icon_role or {
            "filled": "on_primary", "outlined": "primary", "text": "primary",
            "danger": "on_error_container", "fab": "on_primary",
        }.get(variant or "", "on_secondary_container" if variant != "icon" else "on_surface_variant")
        set_icon(btn, icon, role)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


class Divider(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("Divider")
        self.setFrameShape(QFrame.NoFrame)


class Card(QFrame):
    """Rounded surface. ``kind`` = "true" (outlined) | "tonal" | "primary"."""

    def __init__(self, kind: str = "true", padding: int = 18, spacing: int = 10):
        super().__init__()
        self.setProperty("card", kind)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(padding, padding, padding, padding)
        self.lay.setSpacing(spacing)

    def add(self, w, stretch: int = 0):
        if isinstance(w, QWidget):
            self.lay.addWidget(w, stretch)
        else:
            self.lay.addLayout(w, stretch)
        return w


class Chip(QLabel):
    def __init__(self, text: str, kind: str = "chip"):
        super().__init__(text)
        self.setProperty("role", kind if kind.startswith("chip") else f"chip-{kind}")
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)

    def set_kind(self, kind: str):
        apply_role(self, "role", kind if kind.startswith("chip") else f"chip-{kind}")


class GlyphLabel(QLabel):
    """A label that renders an icon glyph in the theme colour of ``role``."""

    def __init__(self, name: str, size: float = 14, role: str = "primary"):
        super().__init__(glyph(name))
        self._role = role
        self.setFont(icon_font(size))
        if not icon_font_family():
            f = QFont()
            f.setPointSizeF(size)
            self.setFont(f)
        self.setAlignment(Qt.AlignCenter)
        ThemeManager.instance().changed.connect(self._restyle)
        self._restyle(ThemeManager.instance().scheme)

    def set_role(self, role: str):
        self._role = role
        self._restyle(ThemeManager.instance().scheme)

    def _restyle(self, s):
        self.setStyleSheet(f"color: {getattr(s, self._role)}; background: transparent;")


class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str = ""):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 4)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.title = label(title, "headline")
        col.addWidget(self.title)
        self.subtitle = label(subtitle, "subtitle", wrap=True)
        if subtitle:
            col.addWidget(self.subtitle)
        lay.addLayout(col, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        lay.addLayout(self.actions)

    def add_action(self, w: QWidget):
        self.actions.addWidget(w)
        return w


class StatCard(Card):
    def __init__(self, title: str, value: str = "-", icon: str = "chart", caption: str = ""):
        super().__init__("tonal", padding=16, spacing=4)
        top = QHBoxLayout()
        self.icon = GlyphLabel(icon, 13, "primary")
        top.addWidget(self.icon)
        top.addWidget(label(title, "muted"), 1)
        self.lay.addLayout(top)
        self.value = label(value, "stat")
        self.lay.addWidget(self.value)
        self.caption = label(caption, "caption")
        self.lay.addWidget(self.caption)
        self.setMinimumWidth(150)

    def set(self, value: str, caption: str | None = None):
        self.value.setText(value)
        if caption is not None:
            self.caption.setText(caption)


class EmptyState(QWidget):
    def __init__(self, icon: str, title: str, text: str = ""):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(8)
        g = GlyphLabel(icon, 30, "primary")
        lay.addWidget(g, 0, Qt.AlignCenter)
        t = label(title, "title")
        t.setAlignment(Qt.AlignCenter)
        lay.addWidget(t)
        if text:
            d = label(text, "muted", wrap=True)
            d.setAlignment(Qt.AlignCenter)
            d.setMaximumWidth(420)
            lay.addWidget(d, 0, Qt.AlignCenter)


class SegmentedControl(QWidget):
    """Material 3 segmented button, painted manually so it always matches the theme."""

    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], current: str | None = None):
        """``options`` = list of (key, label)."""
        super().__init__()
        self.options = options
        self.current = current or options[0][0]
        self.setMinimumHeight(38)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        ThemeManager.instance().changed.connect(lambda *_: self.update())

    def sizeHint(self):
        fm = self.fontMetrics()
        w = sum(fm.horizontalAdvance(t) + 48 for _, t in self.options)
        return QSize(w, 38)

    def set_current(self, key: str, emit: bool = False):
        self.current = key
        self.update()
        if emit:
            self.changed.emit(key)

    def _segments(self):
        n = len(self.options)
        w = (self.width() - 1) / n
        return [QRectF(i * w + 0.5, 0.5, w, self.height() - 1) for i in range(n)]

    def mousePressEvent(self, e):
        for (key, _), r in zip(self.options, self._segments()):
            if r.contains(e.position()):
                if key != self.current:
                    self.set_current(key, emit=True)
                break

    def paintEvent(self, _):
        s = ThemeManager.instance().scheme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        segs = self._segments()
        outer = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        radius = outer.height() / 2
        path = QPainterPath()
        path.addRoundedRect(outer, radius, radius)
        p.setClipPath(path)
        for i, ((key, text), r) in enumerate(zip(self.options, segs)):
            active = key == self.current
            if active:
                p.fillRect(r, QColor(s.secondary_container))
            p.setPen(QColor(s.on_secondary_container if active else s.on_surface))
            f = self.font()
            f.setBold(active)
            p.setFont(f)
            txt = ("✓  " if active else "") + text
            p.drawText(r, Qt.AlignCenter, txt)
            if i:
                p.setPen(QPen(QColor(s.outline), 1))
                p.drawLine(r.topLeft(), r.bottomLeft())
        p.setClipping(False)
        p.setPen(QPen(QColor(s.outline), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(outer, radius, radius)


class ColorSwatch(QAbstractButton):
    """Circular colour chip like Android's wallpaper colour picker."""

    def __init__(self, color: str, name: str = ""):
        super().__init__()
        self.color = color
        self.setToolTip(name or color)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(46, 46)
        self._hover = False

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def paintEvent(self, _):
        from .theme import build_scheme

        s = ThemeManager.instance().scheme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(3, 3, self.width() - 6, self.height() - 6)
        preview = build_scheme(self.color, s.dark)
        # background ring
        if self.isChecked() or self._hover:
            p.setPen(QPen(QColor(s.primary if self.isChecked() else s.outline), 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(r.adjusted(-1, -1, 1, 1))
        inner = r.adjusted(4, 4, -4, -4)
        # Android-style split swatch: primary top half, container / tertiary bottom
        path = QPainterPath()
        path.addEllipse(inner)
        p.setClipPath(path)
        p.fillRect(QRectF(inner.left(), inner.top(), inner.width(), inner.height() / 2), QColor(preview.primary))
        p.fillRect(QRectF(inner.left(), inner.center().y(), inner.width() / 2, inner.height() / 2), QColor(preview.primary_container))
        p.fillRect(QRectF(inner.center().x(), inner.center().y(), inner.width() / 2, inner.height() / 2), QColor(preview.tertiary))
        p.setClipping(False)
        if self.isChecked():
            p.setBrush(QColor(preview.primary_container))
            p.setPen(Qt.NoPen)
            c = inner.center()
            p.drawEllipse(c, 9, 9)
            pen = QPen(QColor(preview.on_primary_container), 2)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawLine(c + QPoint(-4, 0), c + QPoint(-1, 3))
            p.drawLine(c + QPoint(-1, 3), c + QPoint(4, -3))


class NavButton(QAbstractButton):
    """Material 3 navigation-rail destination (pill indicator + icon + label)."""

    def __init__(self, icon: str, text: str):
        super().__init__()
        self.icon_name = icon
        self.setText(text)
        self.setCheckable(True)
        self.setAutoExclusive(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(80, 62)
        self._hover = False
        self._anim_value = 0.0
        self._anim = QPropertyAnimation(self, b"indicator")
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._animate)

    def _get(self):
        return self._anim_value

    def _set(self, v):
        self._anim_value = v
        self.update()

    indicator = Property(float, _get, _set)

    def _animate(self, on: bool):
        self._anim.stop()
        self._anim.setStartValue(self._anim_value)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def paintEvent(self, _):
        s = ThemeManager.instance().scheme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pill_w, pill_h = 56, 32
        cx = self.width() / 2
        pill = QRectF(cx - pill_w / 2, 6, pill_w, pill_h)
        if self._hover and not self.isChecked():
            p.setBrush(QColor(s.on_surface).lighter(100))
            c = QColor(s.on_surface)
            c.setAlphaF(0.08)
            p.setBrush(c)
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(pill, 16, 16)
        if self._anim_value > 0:
            w = pill_w * (0.4 + 0.6 * self._anim_value)
            r = QRectF(cx - w / 2, pill.top(), w, pill_h)
            c = QColor(s.secondary_container)
            c.setAlphaF(min(1.0, self._anim_value * 1.2))
            p.setBrush(c)
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(r, 16, 16)
        active = self.isChecked()
        p.setPen(QColor(s.on_secondary_container if active else s.on_surface_variant))
        f = icon_font(13)
        if not icon_font_family():
            f = QFont()
            f.setPointSizeF(13)
        p.setFont(f)
        p.drawText(pill, Qt.AlignCenter, glyph(self.icon_name))
        tf = self.font()
        tf.setPointSizeF(8.5)
        tf.setBold(active)
        p.setFont(tf)
        p.setPen(QColor(s.on_surface if active else s.on_surface_variant))
        p.drawText(QRectF(0, pill.bottom() + 2, self.width(), 18), Qt.AlignCenter, self.text())


class Toast(QFrame):
    """Snackbar that slides in at the bottom of a parent widget."""

    def __init__(self, parent: QWidget, text: str, kind: str = "info", ms: int = 3200):
        super().__init__(parent)
        s = ThemeManager.instance().scheme
        bg, fg = {
            "info": (s.inverse_surface, s.inverse_on_surface),
            "success": (s.success_container, s.success),
            "error": (s.error_container, s.on_error_container),
            "warning": (s.warning_container, s.warning),
        }.get(kind, (s.inverse_surface, s.inverse_on_surface))
        self.setStyleSheet(f"QFrame {{ background: {bg}; border-radius: 12px; }} QLabel {{ color: {fg}; }}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        icon = {"info": "info", "success": "check", "error": "warning", "warning": "warning"}.get(kind, "info")
        gl = QLabel(glyph(icon))
        gl.setFont(icon_font(11))
        lay.addWidget(gl)
        msg = QLabel(text)
        msg.setWordWrap(True)
        msg.setMaximumWidth(520)
        lay.addWidget(msg)
        self.adjustSize()
        eff = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(eff)
        self._fade = QPropertyAnimation(eff, b"opacity", self)
        self._fade.setDuration(180)
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self._place()
        self.show()
        self.raise_()
        self._fade.start()
        QTimer.singleShot(ms, self._close)

    def _place(self):
        pw = self.parentWidget()
        self.move((pw.width() - self.width()) // 2, pw.height() - self.height() - 28)

    def _close(self):
        self._fade.setDirection(QPropertyAnimation.Backward)
        self._fade.finished.connect(self.deleteLater)
        self._fade.start()


class DropZone(QFrame):
    """Dashed drag & drop target for files."""

    files_dropped = Signal(list)

    def __init__(self, title: str = "Drop files here", subtitle: str = "", exts: tuple[str, ...] = ()):
        super().__init__()
        self.exts = tuple(e.lower() for e in exts)
        self.setAcceptDrops(True)
        self._active = False
        self.setMinimumHeight(120)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.addWidget(GlyphLabel("upload", 22, "primary"), 0, Qt.AlignCenter)
        t = label(title, "title")
        t.setAlignment(Qt.AlignCenter)
        lay.addWidget(t)
        if subtitle:
            st = label(subtitle, "muted")
            st.setAlignment(Qt.AlignCenter)
            lay.addWidget(st)
        ThemeManager.instance().changed.connect(lambda *_: self.update())

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._active = True
            self.update()

    def dragLeaveEvent(self, e):
        self._active = False
        self.update()

    def dropEvent(self, e):
        self._active = False
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if self.exts:
            import os
            paths = [p for p in paths if os.path.isdir(p) or p.lower().endswith(self.exts)]
        if paths:
            self.files_dropped.emit(paths)
        self.update()

    def paintEvent(self, e):
        s = ThemeManager.instance().scheme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        bg = QColor(s.primary if self._active else s.surface_container)
        bg.setAlphaF(0.12 if self._active else 1.0)
        p.setBrush(bg)
        pen = QPen(QColor(s.primary if self._active else s.outline), 1.5, Qt.DashLine)
        p.setPen(pen)
        p.drawRoundedRect(r, 16, 16)


def scroll_page(inner: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setWidget(inner)
    return sa


def page_layout(widget: QWidget, margins: int = 28, spacing: int = 16) -> QVBoxLayout:
    lay = QVBoxLayout(widget)
    lay.setContentsMargins(margins, margins - 6, margins, margins - 6)
    lay.setSpacing(spacing)
    return lay

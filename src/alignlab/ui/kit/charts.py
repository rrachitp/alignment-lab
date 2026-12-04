"""Lightweight, theme-aware charts painted with QPainter (no matplotlib needed)."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .theme import ThemeManager


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi):
        return [0.0, 1.0]
    if hi == lo:
        hi = lo + 1
    span = hi - lo
    raw = span / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=mag * 10)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + step * 0.5 and len(ticks) < 20:
        ticks.append(round(v, 10))
        v += step
    return ticks


def fmt_num(v: float) -> str:
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e4:
        return f"{v / 1e3:.0f}k"
    if a >= 1e3:
        return f"{v / 1e3:.1f}k"
    if a >= 100 or v == int(v):
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{v:.3f}".rstrip("0").rstrip(".")


class _ChartBase(QWidget):
    def __init__(self, title: str = ""):
        super().__init__()
        self.title = title
        self.setMinimumHeight(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        ThemeManager.instance().changed.connect(lambda *_: self.update())

    @property
    def s(self):
        return ThemeManager.instance().scheme

    def _small_font(self, pt=8.5, bold=False):
        f = QFont(self.font())
        f.setPointSizeF(pt)
        f.setBold(bold)
        return f


class LineChart(_ChartBase):
    """Multi-series line chart with hover crosshair.

    ``chart.set_series("train", [(x, y), ...])`` or ``chart.append("train", x, y)``.
    """

    def __init__(self, title: str = "", x_label: str = "", y_label: str = "",
                 fill: bool = True, max_points: int = 5000):
        super().__init__(title)
        self.x_label, self.y_label = x_label, y_label
        self.fill = fill
        self.max_points = max_points
        self.series: dict[str, list[tuple[float, float]]] = {}
        self.colors: dict[str, str] = {}
        self.hover_x: float | None = None
        self.y_min_fixed: float | None = None
        self.setMouseTracking(True)

    def clear(self):
        self.series.clear()
        self.update()

    def set_series(self, name: str, points, color: str | None = None):
        self.series[name] = list(points)[-self.max_points:]
        if color:
            self.colors[name] = color
        self.update()

    def append(self, name: str, x: float, y: float):
        pts = self.series.setdefault(name, [])
        pts.append((float(x), float(y)))
        if len(pts) > self.max_points:
            del pts[: len(pts) - self.max_points]
        self.update()

    def _color(self, i: int, name: str) -> QColor:
        if name in self.colors:
            return QColor(self.colors[name])
        pal = self.s.series
        return QColor(pal[i % len(pal)])

    def _bounds(self):
        xs = [p[0] for pts in self.series.values() for p in pts]
        ys = [p[1] for pts in self.series.values() for p in pts if math.isfinite(p[1])]
        if not xs or not ys:
            return 0, 1, 0, 1
        y0, y1 = min(ys), max(ys)
        if self.y_min_fixed is not None:
            y0 = self.y_min_fixed
        pad = (y1 - y0) * 0.08 or 1
        return min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1, y0 - (pad if self.y_min_fixed is None else 0), y1 + pad

    def _plot_rect(self) -> QRectF:
        top = 34 if self.title else 14
        legend = 22 if len(self.series) > 1 else 0
        return QRectF(52, top + legend, self.width() - 68, self.height() - top - legend - (40 if self.x_label else 28))

    def mouseMoveEvent(self, e):
        r = self._plot_rect()
        if r.contains(e.position()):
            x0, x1, *_ = self._bounds()
            self.hover_x = x0 + (e.position().x() - r.left()) / r.width() * (x1 - x0)
        else:
            self.hover_x = None
        self.update()

    def leaveEvent(self, e):
        self.hover_x = None
        self.update()

    def paintEvent(self, _):
        s = self.s
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.title:
            p.setFont(self._small_font(10, True))
            p.setPen(QColor(s.on_surface))
            p.drawText(QRectF(4, 4, self.width(), 22), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        r = self._plot_rect()
        if r.width() < 20 or r.height() < 20:
            return
        # legend
        if len(self.series) > 1:
            p.setFont(self._small_font())
            x = r.left()
            ly = (34 if self.title else 14) - 2
            for i, name in enumerate(self.series):
                c = self._color(i, name)
                p.setBrush(c)
                p.setPen(Qt.NoPen)
                p.drawRoundedRect(QRectF(x, ly + 6, 12, 4), 2, 2)
                p.setPen(QColor(s.on_surface_variant))
                p.drawText(QPointF(x + 17, ly + 12), name)
                x += 30 + p.fontMetrics().horizontalAdvance(name)
        x0, x1, y0, y1 = self._bounds()
        sx = lambda v: r.left() + (v - x0) / (x1 - x0) * r.width()
        sy = lambda v: r.bottom() - (v - y0) / (y1 - y0) * r.height()
        # grid
        p.setFont(self._small_font(8))
        grid = QColor(s.outline_variant)
        for t in nice_ticks(y0, y1, 4):
            if y0 <= t <= y1:
                y = sy(t)
                p.setPen(QPen(grid, 1, Qt.DashLine))
                p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
                p.setPen(QColor(s.on_surface_variant))
                p.drawText(QRectF(0, y - 8, r.left() - 8, 16), Qt.AlignRight | Qt.AlignVCenter, fmt_num(t))
        for t in nice_ticks(x0, x1, 5):
            if x0 <= t <= x1:
                p.setPen(QColor(s.on_surface_variant))
                p.drawText(QRectF(sx(t) - 30, r.bottom() + 4, 60, 16), Qt.AlignCenter, fmt_num(t))
        if self.x_label:
            p.drawText(QRectF(r.left(), r.bottom() + 20, r.width(), 16), Qt.AlignCenter, self.x_label)
        if self.y_label:
            p.save()
            p.translate(10, r.center().y())
            p.rotate(-90)
            p.drawText(QRectF(-r.height() / 2, -8, r.height(), 16), Qt.AlignCenter, self.y_label)
            p.restore()
        p.setPen(QPen(QColor(s.outline_variant), 1))
        p.drawLine(r.bottomLeft(), r.bottomRight())
        if not any(self.series.values()):
            p.setPen(QColor(s.on_surface_variant))
            p.drawText(r, Qt.AlignCenter, "No data yet")
            return
        # series
        p.setClipRect(r.adjusted(-2, -2, 2, 2))
        for i, (name, pts) in enumerate(self.series.items()):
            if not pts:
                continue
            c = self._color(i, name)
            path = QPainterPath(QPointF(sx(pts[0][0]), sy(pts[0][1])))
            step = max(1, len(pts) // int(max(r.width(), 1)))
            for x, y in pts[::step][1:] + [pts[-1]]:
                if math.isfinite(y):
                    path.lineTo(sx(x), sy(y))
            if self.fill and i == 0 and len(pts) > 1:
                area = QPainterPath(path)
                area.lineTo(sx(pts[-1][0]), r.bottom())
                area.lineTo(sx(pts[0][0]), r.bottom())
                area.closeSubpath()
                g = QLinearGradient(0, r.top(), 0, r.bottom())
                top = QColor(c)
                top.setAlphaF(0.28)
                bot = QColor(c)
                bot.setAlphaF(0.0)
                g.setColorAt(0, top)
                g.setColorAt(1, bot)
                p.fillPath(area, g)
            pen = QPen(c, 2.2)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.strokePath(path, pen)
            if len(pts) == 1:
                p.setBrush(c)
                p.drawEllipse(QPointF(sx(pts[0][0]), sy(pts[0][1])), 3, 3)
        p.setClipping(False)
        # hover
        if self.hover_x is not None:
            hx = sx(self.hover_x)
            p.setPen(QPen(QColor(s.outline), 1, Qt.DashLine))
            p.drawLine(QPointF(hx, r.top()), QPointF(hx, r.bottom()))
            lines = []
            for i, (name, pts) in enumerate(self.series.items()):
                if not pts:
                    continue
                near = min(pts, key=lambda q: abs(q[0] - self.hover_x))
                c = self._color(i, name)
                p.setBrush(c)
                p.setPen(QPen(QColor(s.surface), 2))
                p.drawEllipse(QPointF(sx(near[0]), sy(near[1])), 4.5, 4.5)
                lines.append(f"{name}: {fmt_num(near[1])}  @ {fmt_num(near[0])}")
            if lines:
                p.setFont(self._small_font(8.5))
                fm = p.fontMetrics()
                w = max(fm.horizontalAdvance(t) for t in lines) + 16
                h = len(lines) * 16 + 10
                bx = hx + 10 if hx + 10 + w < r.right() else hx - 10 - w
                box = QRectF(bx, r.top() + 4, w, h)
                p.setBrush(QColor(s.inverse_surface))
                p.setPen(Qt.NoPen)
                p.drawRoundedRect(box, 8, 8)
                p.setPen(QColor(s.inverse_on_surface))
                for k, t in enumerate(lines):
                    p.drawText(QPointF(box.left() + 8, box.top() + 18 + k * 16), t)


class BarChart(_ChartBase):
    """Vertical bar chart. ``set_data(["a","b"], {"series": [1,2]})``."""

    def __init__(self, title: str = "", y_max: float | None = None, value_fmt=fmt_num):
        super().__init__(title)
        self.categories: list[str] = []
        self.data: dict[str, list[float]] = {}
        self.y_max = y_max
        self.value_fmt = value_fmt
        self.highlight: set[int] = set()

    def set_data(self, categories: list[str], data: dict[str, list[float]] | list[float]):
        self.categories = list(categories)
        self.data = {"value": list(data)} if isinstance(data, list) else {k: list(v) for k, v in data.items()}
        self.update()

    def paintEvent(self, _):
        s = self.s
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        top = 30 if self.title else 10
        if self.title:
            p.setFont(self._small_font(10, True))
            p.setPen(QColor(s.on_surface))
            p.drawText(QRectF(4, 4, self.width(), 22), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        legend = 20 if len(self.data) > 1 else 0
        r = QRectF(44, top + legend + 8, self.width() - 56, self.height() - top - legend - 46)
        if not self.categories or r.height() < 10:
            p.setPen(QColor(s.on_surface_variant))
            p.drawText(self.rect(), Qt.AlignCenter, "No data yet")
            return
        if len(self.data) > 1:
            p.setFont(self._small_font())
            x = r.left()
            for i, name in enumerate(self.data):
                p.setBrush(QColor(s.series[i % len(s.series)]))
                p.setPen(Qt.NoPen)
                p.drawRoundedRect(QRectF(x, top + 4, 10, 10), 3, 3)
                p.setPen(QColor(s.on_surface_variant))
                p.drawText(QPointF(x + 15, top + 13), name)
                x += 28 + p.fontMetrics().horizontalAdvance(name)
        vals = [v for vs in self.data.values() for v in vs if math.isfinite(v)]
        ymax = self.y_max if self.y_max is not None else (max(vals) * 1.15 if vals and max(vals) > 0 else 1)
        p.setFont(self._small_font(8))
        for t in nice_ticks(0, ymax, 4):
            if t <= ymax:
                y = r.bottom() - t / ymax * r.height()
                p.setPen(QPen(QColor(s.outline_variant), 1, Qt.DashLine))
                p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
                p.setPen(QColor(s.on_surface_variant))
                p.drawText(QRectF(0, y - 8, r.left() - 6, 16), Qt.AlignRight | Qt.AlignVCenter, fmt_num(t))
        n = len(self.categories)
        k = max(len(self.data), 1)
        slot = r.width() / n
        bw = min(48, slot * 0.7 / k)
        for ci, cat in enumerate(self.categories):
            gx = r.left() + ci * slot + (slot - bw * k) / 2
            for si, vs in enumerate(self.data.values()):
                v = vs[ci] if ci < len(vs) else 0
                v = v if math.isfinite(v) else 0
                h = max(0.0, min(v, ymax)) / ymax * r.height()
                rect = QRectF(gx + si * bw + 1, r.bottom() - h, bw - 2, h)
                col = QColor(s.series[si % len(s.series)])
                if self.highlight and ci not in self.highlight:
                    col.setAlphaF(0.45)
                p.setBrush(col)
                p.setPen(Qt.NoPen)
                path = QPainterPath()
                rad = min(6, bw / 3)
                path.addRoundedRect(rect, rad, rad)
                p.drawPath(path)
                if k == 1 and bw > 22:
                    p.setPen(QColor(s.on_surface_variant))
                    p.drawText(QRectF(rect.left() - 10, rect.top() - 16, rect.width() + 20, 14), Qt.AlignCenter, self.value_fmt(v))
            p.setPen(QColor(s.on_surface_variant))
            fm = p.fontMetrics()
            txt = fm.elidedText(cat, Qt.ElideRight, int(slot - 4))
            p.drawText(QRectF(r.left() + ci * slot, r.bottom() + 6, slot, 16), Qt.AlignCenter, txt)


class Heatmap(_ChartBase):
    """Square heat map (e.g. attention weights) with row/column labels."""

    def __init__(self, title: str = ""):
        super().__init__(title)
        self.matrix: list[list[float]] = []
        self.row_labels: list[str] = []
        self.col_labels: list[str] = []
        self.hover: tuple[int, int] | None = None
        self.setMouseTracking(True)
        self.setMinimumHeight(320)

    def set_matrix(self, matrix, row_labels=None, col_labels=None):
        self.matrix = [list(map(float, row)) for row in matrix]
        self.row_labels = list(row_labels or [])
        self.col_labels = list(col_labels or self.row_labels)
        self.update()

    def _geom(self):
        n_r = len(self.matrix)
        n_c = len(self.matrix[0]) if n_r else 0
        left, top = 90, 80 + (24 if self.title else 0)
        avail_w = self.width() - left - 16
        avail_h = self.height() - top - 16
        cell = max(2.0, min(avail_w / max(n_c, 1), avail_h / max(n_r, 1)))
        return left, top, cell, n_r, n_c

    def mouseMoveEvent(self, e):
        if not self.matrix:
            return
        left, top, cell, n_r, n_c = self._geom()
        c = int((e.position().x() - left) // cell)
        r = int((e.position().y() - top) // cell)
        self.hover = (r, c) if 0 <= r < n_r and 0 <= c < n_c else None
        self.update()

    def leaveEvent(self, e):
        self.hover = None
        self.update()

    def paintEvent(self, _):
        s = self.s
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.title:
            p.setFont(self._small_font(10, True))
            p.setPen(QColor(s.on_surface))
            p.drawText(QRectF(4, 4, self.width(), 22), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        if not self.matrix:
            p.setPen(QColor(s.on_surface_variant))
            p.drawText(self.rect(), Qt.AlignCenter, "Run the model to see attention")
            return
        left, top, cell, n_r, n_c = self._geom()
        lo = QColor(s.surface_container)
        hi = QColor(s.primary)
        mx = max((v for row in self.matrix for v in row), default=1) or 1
        for i, row in enumerate(self.matrix):
            for j, v in enumerate(row):
                t = max(0.0, min(1.0, v / mx)) ** 0.6
                c = QColor(
                    int(lo.red() + (hi.red() - lo.red()) * t),
                    int(lo.green() + (hi.green() - lo.green()) * t),
                    int(lo.blue() + (hi.blue() - lo.blue()) * t),
                )
                p.fillRect(QRectF(left + j * cell, top + i * cell, cell + 0.5, cell + 0.5), c)
        p.setFont(self._small_font(max(6.0, min(9.0, cell * 0.55))))
        p.setPen(QColor(s.on_surface_variant))
        if cell >= 7:
            for i, lab in enumerate(self.row_labels[:n_r]):
                p.drawText(QRectF(0, top + i * cell, left - 6, cell), Qt.AlignRight | Qt.AlignVCenter, lab[:12])
            for j, lab in enumerate(self.col_labels[:n_c]):
                p.save()
                p.translate(left + j * cell + cell / 2, top - 6)
                p.rotate(-60)
                p.drawText(QPointF(0, 3), lab[:12])
                p.restore()
        if self.hover:
            r, c = self.hover
            p.setPen(QPen(QColor(s.on_surface), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(left + c * cell, top + r * cell, cell, cell))
            rl = self.row_labels[r] if r < len(self.row_labels) else str(r)
            cl = self.col_labels[c] if c < len(self.col_labels) else str(c)
            txt = f"{rl!r} → {cl!r}: {self.matrix[r][c]:.3f}"
            p.setFont(self._small_font(9))
            w = p.fontMetrics().horizontalAdvance(txt) + 16
            box = QRectF(self.width() - w - 8, 6, w, 22)
            p.setBrush(QColor(s.inverse_surface))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(box, 6, 6)
            p.setPen(QColor(s.inverse_on_surface))
            p.drawText(box, Qt.AlignCenter, txt)

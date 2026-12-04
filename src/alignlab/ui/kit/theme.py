"""Material-You style dynamic theming for PySide6 desktop apps.

A single *seed* colour is turned into full tonal palettes using the
OKLCH colour space (perceptually uniform), and from those palettes a
light or dark colour *scheme* is derived - exactly the idea behind
Android 12+ dynamic colour. The scheme is then compiled into a Qt
stylesheet and applied application-wide.

Usage::

    tm = ThemeManager.instance()
    tm.set_mode("dark")          # "light" | "dark" | "system"
    tm.set_accent("#8B5CF6")     # any hex colour
    tm.set_use_windows_accent(True)
    tm.changed.connect(lambda scheme: ...)
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from dataclasses import dataclass, field, fields

from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication, QWidget

# --------------------------------------------------------------------------
# Accent presets (like the colour chips in Android's "Wallpaper & style")
# --------------------------------------------------------------------------
ACCENT_PRESETS: dict[str, str] = {
    "Ocean": "#2563EB",
    "Sky": "#0EA5E9",
    "Teal": "#0D9488",
    "Forest": "#16A34A",
    "Lime": "#65A30D",
    "Amber": "#D97706",
    "Coral": "#EA580C",
    "Crimson": "#DC2626",
    "Rose": "#DB2777",
    "Violet": "#7C3AED",
    "Indigo": "#4F46E5",
    "Graphite": "#64748B",
}
DEFAULT_ACCENT = "#7C3AED"


# --------------------------------------------------------------------------
# OKLab / OKLCH colour maths
# --------------------------------------------------------------------------
def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c: float) -> float:
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def hex_to_oklch(hex_color: str) -> tuple[float, float, float]:
    """Convert ``#rrggbb`` to (L, C, h) in OKLCH."""
    c = QColor(hex_color)
    r, g, b = (_srgb_to_linear(x) for x in (c.redF(), c.greenF(), c.blueF()))
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = (math.copysign(abs(v) ** (1 / 3), v) for v in (l, m, s))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    bb = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return L, math.hypot(a, bb), math.degrees(math.atan2(bb, a)) % 360


def _oklch_to_linear_rgb(L: float, C: float, h: float) -> tuple[float, float, float]:
    a = C * math.cos(math.radians(h))
    b = C * math.sin(math.radians(h))
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return (
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    )


def _in_gamut(rgb: tuple[float, float, float]) -> bool:
    return all(-1e-4 <= v <= 1 + 1e-4 for v in rgb)


def oklch_to_hex(L: float, C: float, h: float) -> str:
    """OKLCH -> ``#rrggbb`` with chroma reduction for out-of-gamut colours."""
    rgb = _oklch_to_linear_rgb(L, C, h)
    if not _in_gamut(rgb):
        lo, hi = 0.0, C
        for _ in range(22):
            mid = (lo + hi) / 2
            if _in_gamut(_oklch_to_linear_rgb(L, mid, h)):
                lo = mid
            else:
                hi = mid
        rgb = _oklch_to_linear_rgb(L, lo, h)
    out = [round(max(0.0, min(1.0, _linear_to_srgb(max(0.0, min(1.0, v))))) * 255) for v in rgb]
    return "#{:02x}{:02x}{:02x}".format(*out)


def tone_to_l(tone: float) -> float:
    """Map a Material 'tone' (CIELAB L*, 0-100) to OKLab L."""
    if tone <= 0:
        return 0.0
    if tone >= 100:
        return 1.0
    if tone > 8:
        return (tone + 16) / 116
    return tone * (24 / 116) / 8


@dataclass(frozen=True)
class TonalPalette:
    hue: float
    chroma: float

    def tone(self, t: float) -> str:
        # Very light / very dark tones can't hold much chroma - taper it.
        taper = 1.0 if 20 <= t <= 85 else 0.65
        return oklch_to_hex(tone_to_l(t), self.chroma * taper, self.hue)


# --------------------------------------------------------------------------
# Colour scheme (Material 3 roles)
# --------------------------------------------------------------------------
@dataclass
class Scheme:
    dark: bool
    seed: str
    primary: str
    on_primary: str
    primary_container: str
    on_primary_container: str
    secondary_container: str
    on_secondary_container: str
    tertiary: str
    tertiary_container: str
    on_tertiary_container: str
    surface: str
    surface_lowest: str
    surface_low: str
    surface_container: str
    surface_high: str
    surface_highest: str
    on_surface: str
    on_surface_variant: str
    outline: str
    outline_variant: str
    error: str
    error_container: str
    on_error_container: str
    success: str
    success_container: str
    warning: str
    warning_container: str
    inverse_surface: str
    inverse_on_surface: str
    scrim: str
    series: list[str] = field(default_factory=list)

    def color(self, role: str) -> QColor:
        return QColor(getattr(self, role))

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def build_scheme(seed: str, dark: bool) -> Scheme:
    L, C, h = hex_to_oklch(seed)
    c_primary = min(max(C, 0.10), 0.20)
    if C < 0.03:  # greyish seed -> keep it calm
        c_primary = 0.045
    P = TonalPalette(h, c_primary)
    S = TonalPalette(h, c_primary * 0.33)
    T = TonalPalette((h + 60) % 360, c_primary * 0.8)
    N = TonalPalette(h, min(0.012, c_primary * 0.1))
    NV = TonalPalette(h, min(0.025, c_primary * 0.2))
    E = TonalPalette(25, 0.19)
    G = TonalPalette(150, 0.14)
    W = TonalPalette(75, 0.15)

    series_tone = 72 if dark else 52
    series = [P.tone(series_tone)] + [
        TonalPalette((h + d) % 360, 0.15).tone(series_tone) for d in (150, 60, 210, 285, 105)
    ]

    if dark:
        return Scheme(
            dark=True, seed=seed,
            primary=P.tone(80), on_primary=P.tone(20),
            primary_container=P.tone(30), on_primary_container=P.tone(90),
            secondary_container=S.tone(30), on_secondary_container=S.tone(90),
            tertiary=T.tone(80), tertiary_container=T.tone(30), on_tertiary_container=T.tone(90),
            surface=N.tone(6), surface_lowest=N.tone(4), surface_low=N.tone(10),
            surface_container=N.tone(12), surface_high=N.tone(17), surface_highest=N.tone(22),
            on_surface=N.tone(90), on_surface_variant=NV.tone(80),
            outline=NV.tone(60), outline_variant=NV.tone(30),
            error=E.tone(80), error_container=E.tone(30), on_error_container=E.tone(90),
            success=G.tone(80), success_container=G.tone(30),
            warning=W.tone(80), warning_container=W.tone(30),
            inverse_surface=N.tone(90), inverse_on_surface=N.tone(20),
            scrim="#000000", series=series,
        )
    return Scheme(
        dark=False, seed=seed,
        primary=P.tone(40), on_primary="#ffffff",
        primary_container=P.tone(90), on_primary_container=P.tone(10),
        secondary_container=S.tone(90), on_secondary_container=S.tone(10),
        tertiary=T.tone(40), tertiary_container=T.tone(90), on_tertiary_container=T.tone(10),
        surface=N.tone(98), surface_lowest="#ffffff", surface_low=N.tone(96),
        surface_container=N.tone(94), surface_high=N.tone(92), surface_highest=N.tone(90),
        on_surface=N.tone(10), on_surface_variant=NV.tone(30),
        outline=NV.tone(50), outline_variant=NV.tone(80),
        error=E.tone(40), error_container=E.tone(90), on_error_container=E.tone(10),
        success=G.tone(40), success_container=G.tone(90),
        warning=W.tone(40), warning_container=W.tone(90),
        inverse_surface=N.tone(20), inverse_on_surface=N.tone(95),
        scrim="#000000", series=series,
    )


def with_alpha(hex_color: str, alpha: float) -> str:
    c = QColor(hex_color)
    return f"rgba({c.red()},{c.green()},{c.blue()},{int(alpha * 255)})"


# --------------------------------------------------------------------------
# Windows integration
# --------------------------------------------------------------------------
def windows_accent_color() -> str | None:
    """Read the user's Windows accent colour from the registry (Windows only)."""
    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\DWM") as key:
            value, _ = winreg.QueryValueEx(key, "AccentColor")  # 0xAABBGGRR
        r, g, b = value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return None


def style_native_titlebar(widget: QWidget, scheme: Scheme) -> None:
    """Make the Windows 10/11 title bar follow the app theme."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(widget.winId()))
        dwm = ctypes.windll.dwmapi
        dark = ctypes.c_int(1 if scheme.dark else 0)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))  # immersive dark
        def colorref(hex_color: str) -> ctypes.c_int:
            c = QColor(hex_color)
            return ctypes.c_int(c.red() | (c.green() << 8) | (c.blue() << 16))
        cap = colorref(scheme.surface_low)
        txt = colorref(scheme.on_surface)
        border = colorref(scheme.surface_low)
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(cap), 4)    # caption colour (Win11)
        dwm.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(txt), 4)    # caption text
        dwm.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(border), 4)  # border
    except Exception:
        pass


# --------------------------------------------------------------------------
# Stylesheet
# --------------------------------------------------------------------------
def _write_svg_assets(s: Scheme) -> dict[str, str]:
    folder = os.path.join(tempfile.gettempdir(), "rrachitp_theme_assets")
    os.makedirs(folder, exist_ok=True)
    stroke = s.on_surface_variant
    tag = s.primary.strip("#") + ("d" if s.dark else "l")
    assets = {
        "down": f'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12"><path d="M2.5 4.5 6 8l3.5-3.5" fill="none" stroke="{stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        "up": f'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12"><path d="M2.5 7.5 6 4l3.5 3.5" fill="none" stroke="{stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        "check": f'<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14"><path d="M3 7.2 5.8 10 11 4" fill="none" stroke="{s.on_primary}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    }
    paths = {}
    for name, svg in assets.items():
        p = os.path.join(folder, f"{name}_{tag}.svg")
        if not os.path.exists(p):
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(svg)
        paths[name] = p.replace("\\", "/")
    return paths


def build_stylesheet(s: Scheme) -> str:
    a = _write_svg_assets(s)
    hover = with_alpha(s.on_surface, 0.08)
    sel = with_alpha(s.primary, 0.18)
    return f"""
* {{ font-family: "Segoe UI Variable Text", "Segoe UI", "Inter", "Noto Sans", sans-serif; font-size: 10pt; }}
QWidget {{ color: {s.on_surface}; background: transparent; selection-background-color: {s.primary_container}; selection-color: {s.on_primary_container}; }}
QMainWindow, QDialog, QWidget#Root {{ background: {s.surface_low}; }}
QWidget#Content {{ background: {s.surface}; border-top-left-radius: 22px; }}
QFrame#NavRail {{ background: {s.surface_low}; }}
QLabel {{ background: transparent; }}
QLabel[role="display"] {{ font-size: 22pt; font-weight: 600; }}
QLabel[role="headline"] {{ font-size: 17pt; font-weight: 600; }}
QLabel[role="title"] {{ font-size: 12.5pt; font-weight: 600; }}
QLabel[role="subtitle"] {{ font-size: 10.5pt; color: {s.on_surface_variant}; }}
QLabel[role="muted"] {{ color: {s.on_surface_variant}; }}
QLabel[role="caption"] {{ font-size: 8.5pt; color: {s.on_surface_variant}; }}
QLabel[role="brand"] {{ font-size: 11pt; font-weight: 700; color: {s.primary}; }}
QLabel[role="stat"] {{ font-size: 20pt; font-weight: 600; }}
QLabel[role="chip"] {{ background: {s.secondary_container}; color: {s.on_secondary_container}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; }}
QLabel[role="chip-primary"] {{ background: {s.primary_container}; color: {s.on_primary_container}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600; }}
QLabel[role="chip-success"] {{ background: {s.success_container}; color: {s.success}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600; }}
QLabel[role="chip-warning"] {{ background: {s.warning_container}; color: {s.warning}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600; }}
QLabel[role="chip-error"] {{ background: {s.error_container}; color: {s.on_error_container}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600; }}
QLabel[role="code"] {{ font-family: "Cascadia Code", "Consolas", monospace; background: {s.surface_container}; border-radius: 8px; padding: 8px; }}

QFrame[card="true"] {{ background: {s.surface_container if s.dark else s.surface_lowest}; border: 1px solid {s.outline_variant}; border-radius: 16px; }}
QFrame[card="tonal"] {{ background: {s.surface_container}; border: none; border-radius: 16px; }}
QFrame[card="primary"] {{ background: {s.primary_container}; border: none; border-radius: 16px; }}
QFrame[card="primary"] QLabel {{ color: {s.on_primary_container}; }}
QFrame[card="primary"] QLabel[role="chip"] {{ background: {s.surface}; color: {s.on_surface}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; }}
QFrame[card="primary"] QLabel[role="chip-success"] {{ background: {s.success_container}; color: {s.success}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600; }}
QFrame[card="primary"] QLabel[role="chip-warning"] {{ background: {s.warning_container}; color: {s.warning}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600; }}
QFrame[card="primary"] QLabel[role="chip-error"] {{ background: {s.error_container}; color: {s.on_error_container}; border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600; }}
QFrame[bubble="user"] {{ background: {s.primary_container}; border-radius: 18px; border-bottom-right-radius: 6px; }}
QFrame[bubble="user"] QLabel {{ color: {s.on_primary_container}; }}
QFrame[bubble="assistant"] {{ background: {s.surface_container}; border-radius: 18px; border-bottom-left-radius: 6px; }}
QFrame#Divider {{ background: {s.outline_variant}; max-height: 1px; min-height: 1px; border: none; }}

QPushButton {{ background: {s.secondary_container}; color: {s.on_secondary_container}; border: none; border-radius: 18px; padding: 8px 18px; min-height: 20px; font-weight: 600; }}
QPushButton:hover {{ background: {s.surface_highest}; }}
QPushButton:pressed {{ background: {s.outline_variant}; }}
QPushButton:disabled {{ background: {with_alpha(s.on_surface, 0.10)}; color: {with_alpha(s.on_surface, 0.38)}; }}
QPushButton[variant="filled"] {{ background: {s.primary}; color: {s.on_primary}; }}
QPushButton[variant="filled"]:hover {{ background: {QColor(s.primary).lighter(110).name() if s.dark else QColor(s.primary).darker(112).name()}; }}
QPushButton[variant="filled"]:disabled {{ background: {with_alpha(s.on_surface, 0.10)}; color: {with_alpha(s.on_surface, 0.38)}; }}
QPushButton[variant="outlined"] {{ background: transparent; color: {s.primary}; border: 1px solid {s.outline}; }}
QPushButton[variant="outlined"]:hover {{ background: {sel}; }}
QPushButton[variant="text"] {{ background: transparent; color: {s.primary}; padding: 8px 12px; }}
QPushButton[variant="text"]:hover {{ background: {sel}; }}
QPushButton[variant="danger"] {{ background: {s.error_container}; color: {s.on_error_container}; }}
QPushButton[variant="danger"]:hover {{ background: {s.error}; color: {s.surface}; }}
QPushButton[variant="fab"] {{ background: {s.primary}; color: {s.on_primary}; border-radius: 26px; padding: 0; min-width: 52px; min-height: 52px; max-width: 52px; max-height: 52px; }}
QPushButton[variant="fab"]:hover {{ background: {QColor(s.primary).lighter(110).name() if s.dark else QColor(s.primary).darker(112).name()}; }}
QPushButton[variant="icon"] {{ background: transparent; border-radius: 16px; padding: 6px; min-width: 20px; }}
QPushButton[variant="icon"]:hover {{ background: {hover}; }}
QPushButton[variant="icon"]:checked {{ background: {s.secondary_container}; }}
QToolButton {{ background: transparent; border: none; border-radius: 14px; padding: 6px; }}
QToolButton:hover {{ background: {hover}; }}

QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {s.surface_highest if not s.dark else s.surface_high}; color: {s.on_surface};
    border: 1px solid transparent; border-bottom: 1px solid {s.outline_variant};
    border-radius: 10px; padding: 7px 10px; selection-background-color: {s.primary}; selection-color: {s.on_primary};
}}
QLineEdit:hover, QTextEdit:hover, QPlainTextEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-bottom: 1px solid {s.outline}; }}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {s.primary}; border-bottom: 2px solid {s.primary}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{ color: {with_alpha(s.on_surface, 0.38)}; }}
QLineEdit[search="true"] {{ border-radius: 20px; padding: 8px 16px; border: none; background: {s.surface_high}; }}
QTextEdit[composer="true"], QPlainTextEdit[composer="true"] {{ border-radius: 22px; padding: 10px 16px; border: 1px solid {s.outline_variant}; background: {s.surface_container}; }}
QTextEdit[composer="true"]:focus, QPlainTextEdit[composer="true"]:focus {{ border: 1px solid {s.primary}; }}
QPlainTextEdit[mono="true"], QTextEdit[mono="true"] {{ font-family: "Cascadia Code", "Consolas", monospace; font-size: 9.5pt; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url({a['down']}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {s.surface_container}; border: 1px solid {s.outline_variant}; border-radius: 10px; padding: 4px; outline: none; selection-background-color: {s.secondary_container}; selection-color: {s.on_secondary_container}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 22px; border: none; background: transparent; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 22px; border: none; background: transparent; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({a['up']}); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({a['down']}); width: 10px; height: 10px; }}

QCheckBox, QRadioButton {{ spacing: 10px; background: transparent; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 2px solid {s.on_surface_variant}; background: transparent; }}
QCheckBox::indicator:hover {{ border-color: {s.primary}; }}
QCheckBox::indicator:checked {{ background: {s.primary}; border-color: {s.primary}; image: url({a['check']}); }}
QRadioButton::indicator {{ width: 16px; height: 16px; border-radius: 10px; border: 2px solid {s.on_surface_variant}; }}
QRadioButton::indicator:checked {{ border: 5px solid {s.primary}; }}

QSlider::groove:horizontal {{ height: 4px; background: {s.secondary_container}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {s.primary}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {s.primary}; width: 18px; height: 18px; margin: -7px 0; border-radius: 9px; }}
QSlider::handle:horizontal:hover {{ border: 4px solid {sel}; }}

QProgressBar {{ background: {s.secondary_container}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {s.primary}; border-radius: 3px; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {s.on_surface_variant}; padding: 8px 16px; margin-right: 4px; border-radius: 16px; font-weight: 600; }}
QTabBar::tab:hover {{ background: {hover}; }}
QTabBar::tab:selected {{ background: {s.secondary_container}; color: {s.on_secondary_container}; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {with_alpha(s.on_surface_variant, 0.35)}; border-radius: 3px; min-height: 30px; margin: 0 2px; }}
QScrollBar::handle:vertical:hover {{ background: {with_alpha(s.on_surface_variant, 0.6)}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {with_alpha(s.on_surface_variant, 0.35)}; border-radius: 3px; min-width: 30px; margin: 2px 0; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QListWidget, QListView, QTreeWidget, QTreeView, QTableWidget, QTableView {{
    background: transparent; border: none; outline: none; alternate-background-color: {with_alpha(s.on_surface, 0.03)};
}}
QListWidget::item, QListView::item {{ padding: 8px 10px; border-radius: 10px; margin: 1px 0; }}
QListWidget::item:hover, QListView::item:hover, QTreeView::item:hover, QTableView::item:hover {{ background: {hover}; }}
QListWidget::item:selected, QListView::item:selected, QTreeView::item:selected, QTableView::item:selected {{ background: {s.secondary_container}; color: {s.on_secondary_container}; }}
QTreeView::item, QTableView::item {{ padding: 6px 6px; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: transparent; color: {s.on_surface_variant}; border: none; border-bottom: 1px solid {s.outline_variant}; padding: 8px 6px; font-weight: 600; }}
QTableCornerButton::section {{ background: transparent; border: none; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {s.outline_variant}; }}
QToolTip {{ background: {s.inverse_surface}; color: {s.inverse_on_surface}; border: none; border-radius: 6px; padding: 5px 8px; }}
QMenu {{ background: {s.surface_container}; border: 1px solid {s.outline_variant}; border-radius: 12px; padding: 6px; }}
QMenu::item {{ padding: 7px 24px 7px 12px; border-radius: 8px; }}
QMenu::item:selected {{ background: {s.secondary_container}; color: {s.on_secondary_container}; }}
QMenu::separator {{ height: 1px; background: {s.outline_variant}; margin: 4px 8px; }}
QGroupBox {{ border: 1px solid {s.outline_variant}; border-radius: 14px; margin-top: 14px; padding: 14px 12px 12px 12px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 14px; padding: 0 6px; color: {s.primary}; }}
QMessageBox QLabel {{ color: {s.on_surface}; }}
QTextBrowser {{ background: transparent; border: none; }}
"""


# --------------------------------------------------------------------------
# Theme manager (singleton)
# --------------------------------------------------------------------------
class ThemeManager(QObject):
    """Holds the current theme, persists it and re-skins the app on change."""

    changed = Signal(object)  # emits Scheme
    _instance: ThemeManager | None = None

    def __init__(self, org: str = "rrachitp", app: str = "App"):
        super().__init__()
        self._settings = QSettings(org, app)
        self.mode: str = str(self._settings.value("theme/mode", "system"))
        self.accent: str = str(self._settings.value("theme/accent", DEFAULT_ACCENT))
        self.use_windows_accent: bool = self._settings.value("theme/windows_accent", False, type=bool)
        self.scheme: Scheme = build_scheme(self.accent, False)
        hints = QGuiApplication.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(lambda *_: self.mode == "system" and self.apply())

    # -- singleton -------------------------------------------------------
    @classmethod
    def init(cls, org: str, app: str) -> ThemeManager:
        cls._instance = cls(org, app)
        return cls._instance

    @classmethod
    def instance(cls) -> ThemeManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # -- state -----------------------------------------------------------
    def system_is_dark(self) -> bool:
        hints = QGuiApplication.styleHints()
        if hasattr(hints, "colorScheme"):
            return hints.colorScheme() == Qt.ColorScheme.Dark
        return False

    def is_dark(self) -> bool:
        if self.mode == "system":
            return self.system_is_dark()
        return self.mode == "dark"

    def effective_accent(self) -> str:
        if self.use_windows_accent:
            return windows_accent_color() or self.accent
        return self.accent

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._settings.setValue("theme/mode", mode)
        self.apply()

    def toggle_dark(self) -> None:
        self.set_mode("light" if self.is_dark() else "dark")

    def set_accent(self, hex_color: str) -> None:
        self.accent = QColor(hex_color).name()
        self.use_windows_accent = False
        self._settings.setValue("theme/accent", self.accent)
        self._settings.setValue("theme/windows_accent", False)
        self.apply()

    def set_use_windows_accent(self, on: bool) -> None:
        self.use_windows_accent = on
        self._settings.setValue("theme/windows_accent", on)
        self.apply()

    # -- apply -----------------------------------------------------------
    def apply(self) -> None:
        app = QApplication.instance()
        self.scheme = s = build_scheme(self.effective_accent(), self.is_dark())
        if app is None:
            return
        pal = QPalette()
        pal.setColor(QPalette.Window, QColor(s.surface_low))
        pal.setColor(QPalette.WindowText, QColor(s.on_surface))
        pal.setColor(QPalette.Base, QColor(s.surface))
        pal.setColor(QPalette.AlternateBase, QColor(s.surface_container))
        pal.setColor(QPalette.Text, QColor(s.on_surface))
        pal.setColor(QPalette.Button, QColor(s.secondary_container))
        pal.setColor(QPalette.ButtonText, QColor(s.on_secondary_container))
        pal.setColor(QPalette.Highlight, QColor(s.primary))
        pal.setColor(QPalette.HighlightedText, QColor(s.on_primary))
        pal.setColor(QPalette.ToolTipBase, QColor(s.inverse_surface))
        pal.setColor(QPalette.ToolTipText, QColor(s.inverse_on_surface))
        pal.setColor(QPalette.PlaceholderText, QColor(s.on_surface_variant))
        pal.setColor(QPalette.Link, QColor(s.primary))
        app.setPalette(pal)
        app.setStyleSheet(build_stylesheet(s))
        for w in app.topLevelWidgets():
            if w.isWindow() and w.isVisible():
                style_native_titlebar(w, s)
        self.changed.emit(s)


def apply_role(widget: QWidget, prop: str, value: str) -> None:
    """Set a dynamic stylesheet property and force a re-polish."""
    widget.setProperty(prop, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)

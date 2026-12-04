"""Shared Material-You style UI kit (theme engine, shell, widgets, charts)."""
from .theme import ACCENT_PRESETS, Scheme, ThemeManager, build_scheme
from .shell import AppShell, create_app
from .appearance import AppearanceCard

__all__ = ["ACCENT_PRESETS", "Scheme", "ThemeManager", "build_scheme", "AppShell", "create_app", "AppearanceCard"]

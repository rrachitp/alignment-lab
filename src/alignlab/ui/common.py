"""Small UI helpers shared by the pages."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem

MODEL_LABELS = {"base": "Base", "sft": "SFT", "dpo": "DPO", "fp32": "FP32", "int8": "INT8", "int4": "INT4"}


def pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def make_table(headers: list[str], stretch: tuple[int, ...] = (1,)) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().hide()
    t.setShowGrid(False)
    t.setWordWrap(False)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    hh = t.horizontalHeader()
    for i in range(len(headers)):
        hh.setSectionResizeMode(i, QHeaderView.Stretch if i in stretch else QHeaderView.ResizeToContents)
    return t


def fill_table(t: QTableWidget, rows: list[list], align_right: tuple[int, ...] = ()) -> None:
    t.setRowCount(0)
    for r in rows:
        i = t.rowCount()
        t.insertRow(i)
        for j, v in enumerate(r):
            it = QTableWidgetItem("" if v is None else str(v))
            if j in align_right:
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            t.setItem(i, j, it)

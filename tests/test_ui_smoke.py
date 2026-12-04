"""Opens the real window off-screen on a finished tiny run and exercises every page."""
import time

import pytest

pytest.importorskip("PySide6")


def test_main_window_pages(tiny_lab):
    from alignlab.ui.app import MainWindow
    from alignlab.ui.kit.shell import create_app
    from alignlab.ui.state import LabState

    app, tm = create_app("rrachitp", "AlignmentLabTest")
    state = LabState(home=tiny_lab.dir.parent.parent, lab=tiny_lab)
    win = MainWindow(state)
    win.show()
    for key in ("pipeline", "data", "evaluate", "redteam", "quantize", "playground", "settings"):
        win.go(key)
        app.processEvents()
    assert win.evaluate.body.isVisible() or not win.evaluate.empty.isVisible()
    assert win.evaluate.table.rowCount() > 0
    assert win.pipeline.cards["dpo"].chip.text() == "done"
    win.playground.prompt.setText("reverse: abc")
    win.playground.go()
    deadline = time.time() + 30
    while not win.playground.go_btn.isEnabled() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert win.playground.cards["dpo"].text.text() not in ("-", "…")
    for mode in ("dark", "light"):
        tm.set_mode(mode)
        app.processEvents()
    win.close()

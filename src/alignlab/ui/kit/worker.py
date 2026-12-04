"""Background worker thread with progress/token/result signals."""
from __future__ import annotations

import threading
import traceback
from typing import Any
from collections.abc import Callable

from PySide6.QtCore import QThread, Signal


class Worker(QThread):
    """Run ``fn(worker)`` in a background thread.

    Inside ``fn`` use ``worker.progress.emit(i, n, msg)``, ``worker.token.emit(text)``
    and check ``worker.stop_event`` for cancellation. The return value is
    delivered through :attr:`result`, exceptions through :attr:`failed`.
    """

    progress = Signal(int, int, str)
    token = Signal(str)
    message = Signal(object)
    result = Signal(object)
    failed = Signal(str)

    _alive: set[Worker] = set()  # keep references until finished

    def __init__(self, fn: Callable[[Worker], Any], parent=None):
        super().__init__(parent)
        self.fn = fn
        self.stop_event = threading.Event()
        Worker._alive.add(self)
        self.finished.connect(lambda: Worker._alive.discard(self))

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        try:
            self.result.emit(self.fn(self))
        except Exception as e:  # pragma: no cover - surfaced in UI
            traceback.print_exc()
            self.failed.emit(f"{type(e).__name__}: {e}")


def run_in_thread(fn: Callable[[Worker], Any], on_result=None, on_error=None, on_progress=None,
                  on_token=None, on_message=None) -> Worker:
    w = Worker(fn)
    if on_result:
        w.result.connect(on_result)
    if on_error:
        w.failed.connect(on_error)
    if on_progress:
        w.progress.connect(on_progress)
    if on_token:
        w.token.connect(on_token)
    if on_message:
        w.message.connect(on_message)
    w.start()
    return w

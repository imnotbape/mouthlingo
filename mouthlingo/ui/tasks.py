"""느린 작업(TTS, Gemini 호출)을 스레드 풀에서 돌리고 결과를 UI 스레드로 돌려준다."""
from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

log = logging.getLogger(__name__)
_alive: set = set()  # 작업이 끝날 때까지 신호 객체가 사라지지 않게 잡아 둔다


class _Signals(QObject):
    done = Signal(object)


class _Task(QRunnable):
    def __init__(self, fn, args, kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()

    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as e:  # 작업 실패는 결과로 넘긴다
            log.warning("백그라운드 작업 실패: %s", e)
            result = e
        self.signals.done.emit(result)


def run_async(fn, *args, callback=None, **kwargs) -> None:
    """fn(*args, **kwargs) 를 백그라운드에서 실행. callback(결과) 는 UI 스레드에서 불린다."""
    task = _Task(fn, args, kwargs)
    _alive.add(task.signals)
    if callback is not None:
        task.signals.done.connect(callback)
    task.signals.done.connect(lambda _r, s=task.signals: _alive.discard(s))
    QThreadPool.globalInstance().start(task)


_speak_lock = threading.Lock()


def speak_async(text: str, lang: str, on_done=None) -> bool:
    """TTS 로 읽어 준다. 이미 읽는 중이면 건너뛰고 False.

    on_done(결과) 는 재생이 끝나면 UI 스레드에서 불린다 (실패해도 불림).
    """
    if not _speak_lock.acquire(blocking=False):
        return False

    def job():
        try:
            try:  # pyttsx3(SAPI5)는 스레드마다 COM 초기화가 필요
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass
            from mouthlingo.services import tts
            return tts.speak(text, lang)
        finally:
            _speak_lock.release()

    run_async(job, callback=on_done)
    return True

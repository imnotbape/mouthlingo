"""UI 스모크 테스트: 화면 없이(offscreen) 메인 창을 만들고 가짜 프레임을 넣는다."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtGui import QImage  # noqa: E402

from mouthlingo.ui.context import AppContext, load_config  # noqa: E402
from mouthlingo.vision.analysis import LipAnalyzer  # noqa: E402
from mouthlingo.vision.pipeline import Pipeline  # noqa: E402
from tests.test_analysis import FakeLandmarker, _mouth_frame, make_landmarks  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_main_window_runs_lesson(app, tmp_path, monkeypatch):
    from mouthlingo.ui import lesson_page
    from mouthlingo.ui.main_window import MainWindow

    monkeypatch.setattr(lesson_page, "speak_async", lambda *a, **k: True)
    monkeypatch.setattr(lesson_page.gemini, "is_available", lambda: False)
    ctx = AppContext(load_config(), db_path=":memory:", settings_path=tmp_path / "s.json")
    pts = make_landmarks(open_px=5, inner_width_px=120)  # 다문 입 → 무표정 보정 통과
    pipe = Pipeline(ctx.config, analyzer=LipAnalyzer(landmarker=FakeLandmarker(pts)))
    win = MainWindow(ctx, start_camera=False, pipeline=pipe)
    assert win.nav.count() == 4

    page = win.lesson
    page.start_lesson()
    page.runner.calibration.seconds = 0.0
    page.runner.calibration.min_samples = 1
    frame = _mouth_frame(pts, teeth_rows=15)
    img = QImage(8, 8, QImage.Format.Format_RGB888)
    for k in range(5):
        res = pipe.process(frame, timestamp_ms=k * 33)
        page.on_frame(img, res, 30.0)
    assert ctx.neutral_width() is not None
    assert page.runner.current is not None

    win.report.refresh()
    win.settings_page.refresh()
    win.profile.refresh()
    page.stop_lesson()
    win.close()

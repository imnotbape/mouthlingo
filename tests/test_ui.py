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


def test_dev_panel_sliders_change_pipeline_and_lesson(app, tmp_path, monkeypatch):
    from mouthlingo.ui import lesson_page
    from mouthlingo.ui.main_window import MainWindow
    from mouthlingo.vision import tuning

    monkeypatch.setattr(lesson_page, "speak_async", lambda *a, **k: True)
    monkeypatch.setattr(lesson_page.gemini, "is_available", lambda: False)
    ctx = AppContext(load_config(), db_path=":memory:", settings_path=tmp_path / "s.json")
    pts = make_landmarks(open_px=5, inner_width_px=120)
    pipe = Pipeline(ctx.config, analyzer=LipAnalyzer(landmarker=FakeLandmarker(pts)))
    win = MainWindow(ctx, start_camera=False, pipeline=pipe, dev=True)
    panel = win.dev_panel
    assert not win.dev_dock.isHidden()

    clip = tuning.get_tunable("clahe_clip")
    panel.sliders["clahe_clip"].setValue(clip.to_tick(3.5))
    assert pipe.clahe_clip == pytest.approx(3.5)
    win.settings_page.refresh()
    assert win.settings_page.clip.value() == pytest.approx(3.5)

    win.lesson.start_lesson()
    panel.set_value("hold_seconds", 0.4)
    panel.set_value("judge_exit", 99)  # 진입 점수(70) 위로는 못 감
    assert win.lesson.runner.hold_seconds == pytest.approx(0.4) and ctx.lesson_params.hold_seconds == pytest.approx(0.4)
    assert win.lesson.runner.judge_exit == 70
    win.lesson.stop_lesson()
    win.lesson.start_lesson()  # 새 레슨도 같은 값
    assert win.lesson.runner.hold_seconds == pytest.approx(0.4)

    res = pipe.process(_mouth_frame(pts, teeth_rows=15), timestamp_ms=0)
    panel.on_frame(res, 30.0)
    assert "FPS" in panel.readout.text()
    out = panel.save(tmp_path / "dev.yaml", quiet=True)
    assert "hold_seconds: 0.4" in out.read_text(encoding="utf-8")
    panel.reset()
    assert pipe.clahe_clip == pytest.approx(clip.default)

    win.set_dev_mode(False)
    assert win.dev_dock.isHidden() and not win.settings_page.dev.isChecked()
    win.lesson.stop_lesson()
    win.close()


def test_report_shows_rhythm(app, tmp_path):
    from mouthlingo import storage
    from mouthlingo.ui.pages import ReportPage, rhythm_of

    ctx = AppContext(load_config(), db_path=":memory:", settings_path=tmp_path / "s.json")
    storage.record_attempt(ctx.conn, ctx.user.id, "ko", 3, "ko-t-oi", 80.0,
                           features={"rhythm": {"score": 77.0, "user_hz": 1.2, "ref_hz": 1.1}})
    storage.record_attempt(ctx.conn, ctx.user.id, "ko", 1, "ko-s-a", 90.0)
    a = storage.get_attempts(ctx.conn, ctx.user.id)
    assert [rhythm_of(x) for x in a] == [77.0, None]
    page = ReportPage(ctx)
    page.refresh()
    assert "리듬 평균 77점" in page.summary.text()
    col = [page.recent.horizontalHeaderItem(c).text() for c in range(page.recent.columnCount())].index("리듬")
    assert {page.recent.item(r, col).text() for r in range(2)} == {"77", ""}

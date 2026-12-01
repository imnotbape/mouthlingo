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

    from mouthlingo.learning import personal
    monkeypatch.setattr(personal, "MIN_FRAMES", 1)
    page = win.lesson
    page.start_lesson()  # 이 프로필은 입모양 등록 전 → 등록부터
    assert page.reg is not None and page.runner is None
    page.reg.ready_seconds = page.reg.record_seconds = 0.0
    frame = _mouth_frame(pts, teeth_rows=15)
    img = QImage(8, 8, QImage.Format.Format_RGB888)
    k = 0
    while page.reg is not None and k < 50:
        page.on_frame(img, pipe.process(frame, timestamp_ms=k * 33), 30.0)
        k += 1
    assert page.reg is None and len(ctx.mouth_shapes()) == len(personal.SHAPES)
    assert ctx.targets["ko:a"].mean.tolist() == ctx.mouth_shapes()["a"]["mean"]
    assert ctx.neutral_width() is not None  # 다문 입 단계에서 무표정 입 폭도 잼
    assert page.runner is not None and page.runner.current is not None  # 등록 끝나면 바로 레슨
    page.stop_lesson()
    page.start_registration()
    page.stop_lesson()  # 건너뛰기 → 기존 등록값 유지
    assert page.reg is None and ctx.has_mouth_shapes()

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
    ctx.set_mouth_shapes({"a": {"mean": [0.3, 1.0, 0.3, 0.1], "std": [0.02] * 4}})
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


def test_attempt_starts_after_audio_ends(app, tmp_path, monkeypatch):
    from mouthlingo.ui import lesson_page
    from mouthlingo.ui.main_window import MainWindow
    from mouthlingo.learning.lesson import Phase

    finish = []
    monkeypatch.setattr(lesson_page, "speak_async", lambda *a, on_done=None, **k: finish.append(on_done) or True)
    monkeypatch.setattr(lesson_page.gemini, "is_available", lambda: False)
    ctx = AppContext(load_config(), db_path=":memory:", settings_path=tmp_path / "s.json")
    ctx.set_neutral_width(0.55)
    ctx.set_mouth_shapes({"a": {"mean": [0.3, 1.0, 0.3, 0.1], "std": [0.02] * 4}})
    pts = make_landmarks(open_px=5, inner_width_px=120)
    pipe = Pipeline(ctx.config, analyzer=LipAnalyzer(landmarker=FakeLandmarker(pts)))
    win = MainWindow(ctx, start_camera=False, pipeline=pipe)
    page = win.lesson
    page.start_lesson()
    r = page.runner
    assert r.phase == Phase.PROMPT and r.hold_prompt and finish  # 소리 나오는 중 → 대기
    r._t0 -= 10  # 듣기 시간이 한참 지나도
    page.on_frame(QImage(8, 8, QImage.Format.Format_RGB888), pipe.process(_mouth_frame(pts), timestamp_ms=0), 30.0)
    assert r.phase == Phase.PROMPT
    finish[-1]("gemini")  # 재생 끝
    assert not r.hold_prompt
    r._t0 -= r.after_audio_seconds
    page.on_frame(QImage(8, 8, QImage.Format.Format_RGB888), pipe.process(_mouth_frame(pts), timestamp_ms=33), 30.0)
    assert r.phase == Phase.ATTEMPT
    page.stop_lesson()
    win.close()

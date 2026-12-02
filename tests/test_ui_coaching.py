"""UI 스모크 테스트: 레슨 화면의 실시간 코칭 힌트와 끝난 뒤 소리별 고칠 점."""
import os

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


def test_lesson_shows_live_hint_and_sound_coaching(app, tmp_path, monkeypatch):
    """다문 입으로 '아'를 하면 연습 중엔 실시간 힌트, 끝나면 '더 크게 벌려요' 코칭이 나온다."""
    from mouthlingo.ui import lesson_page
    from mouthlingo.ui.main_window import MainWindow

    monkeypatch.setattr(lesson_page, "speak_async", lambda *a, **k: False)  # 소리 없음 → 바로 시작
    monkeypatch.setattr(lesson_page.gemini, "is_available", lambda: False)
    clock = {"t": 0.0}
    monkeypatch.setattr(lesson_page.time, "perf_counter", lambda: clock["t"])
    ctx = AppContext(load_config(), db_path=":memory:", settings_path=tmp_path / "s.json")
    ctx.settings.update(language="ko", level=1)
    pts = make_landmarks(open_px=5, inner_width_px=120)  # 다문 입
    pipe = Pipeline(ctx.config, analyzer=LipAnalyzer(landmarker=FakeLandmarker(pts)))
    win = MainWindow(ctx, start_camera=False, pipeline=pipe)
    page = win.lesson
    page.lang_box.setCurrentIndex(page.lang_box.findData("ko"))
    page.level_box.setCurrentIndex(0)
    assert page.reg is not None  # 등록 전 프로필 → 레슨 화면에서 등록이 먼저 시작됨
    page.stop_lesson()  # 테스트에서는 등록을 취소하고
    page._start_lesson_now()  # 기본 목표로 레슨을 직접 시작
    page.runner.sound_timeout = 2.0
    frame = _mouth_frame(pts, teeth_rows=0)
    img = QImage(8, 8, QImage.Format.Format_RGB888)
    from mouthlingo.learning.lesson import Phase
    hints = set()
    for k in range(600):
        clock["t"] = k / 30
        page.on_frame(img, pipe.process(frame, timestamp_ms=k * 33), 30.0)
        if page.runner.phase == Phase.ATTEMPT and page.coach_label.text():
            hints.add(page.coach_label.text())
        if page.runner.phase == Phase.RESULT:
            break
    assert page.runner.phase == Phase.RESULT
    r = page.runner.last_result
    assert r.coaching is not None and r.coaching.tips
    assert hints  # 연습 중 한 줄 힌트가 보였음
    assert "•" in page.feedback_label.text()
    page.stop_lesson()
    win.close()

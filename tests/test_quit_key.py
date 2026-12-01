"""종료 키: Q 로 앱이 닫히고(웹캠·모델 정리), 이름 입력 칸에서는 글자로 들어간다."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from mouthlingo.ui.context import AppContext, load_config  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    from mouthlingo.ui.main_window import MainWindow
    ctx = AppContext(load_config(), db_path=":memory:", settings_path=tmp_path / "s.json")
    w = MainWindow(ctx, start_camera=False)
    closed = []
    monkeypatch.setattr(w.ctx.pipeline, "close", lambda: closed.append(True))
    w.closed = closed
    w.show()
    yield w
    w.close()


def test_q_quits_and_releases_pipeline(win):
    win.nav.setFocus()
    win.quit_by_key()
    assert not win.isVisible()
    assert win.closed  # closeEvent 가 모델·카메라 정리를 함


def test_q_in_text_field_types_letter(win, monkeypatch):
    from mouthlingo.ui import main_window
    edit = win.profile.name_edit
    edit.setText("")
    # offscreen 에서는 포커스를 줄 수 없어서 포커스 위젯을 바꿔 끼운다
    monkeypatch.setattr(main_window.QApplication, "focusWidget", staticmethod(lambda: edit))
    win.quit_by_key()
    assert win.isVisible() and edit.text() == "q"

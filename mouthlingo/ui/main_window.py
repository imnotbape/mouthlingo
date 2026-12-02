"""메인 창: 왼쪽 메뉴(프로필, 레슨, 리포트, 설정) + 가운데 화면."""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QComboBox, QDockWidget, QHBoxLayout, QLineEdit, QListWidget,
    QMainWindow, QMessageBox, QPlainTextEdit, QScrollArea, QStackedWidget, QTextEdit, QWidget,
)

from mouthlingo.ui.context import AppContext
from mouthlingo.ui.dev_panel import DevPanel
from mouthlingo.ui.lesson_page import LessonPage
from mouthlingo.ui.pages import ProfilePage, ReportPage, SettingsPage
from mouthlingo.ui.worker import CameraWorker
from mouthlingo.vision.features import DEFAULT_NEUTRAL_WIDTH
from mouthlingo.vision.pipeline import Pipeline

log = logging.getLogger(__name__)

NAV = ["👤 프로필", "🎯 레슨", "📊 리포트", "⚙ 설정"]
PROFILE_TAB = 0
LESSON_TAB = 1


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext | None = None, start_camera: bool = True, pipeline=None,
                 dev: bool = False):
        super().__init__()
        self.ctx = ctx or AppContext()
        self.setWindowTitle("마우스링고 · Mouthlingo")
        self.resize(1360, 820)

        self.ctx.pipeline = pipeline or Pipeline(self.ctx.config, lazy=True)
        if self.ctx.neutral_width():
            self.ctx.pipeline.neutral_width = self.ctx.neutral_width()
        self.ctx.pipeline.show_landmarks = bool(self.ctx.settings.get("show_landmarks", True))

        self.profile = ProfilePage(self.ctx)
        self.lesson = LessonPage(self.ctx)
        self.report = ReportPage(self.ctx)
        self.settings_page = SettingsPage(self.ctx)

        self.nav = QListWidget()
        self.nav.addItems(NAV)
        self.nav.setFixedWidth(150)
        self.nav.setStyleSheet("QListWidget{font-size:15px;} QListWidget::item{padding:12px;}")
        self.stack = QStackedWidget()
        for page in (self.profile, self.lesson, self.report, self.settings_page):
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self._on_nav)
        self.nav.setCurrentRow(LESSON_TAB)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.addWidget(self.nav)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.profile.user_changed.connect(self._on_user_changed)
        self.lesson.progress_changed.connect(self.profile.refresh)
        self.settings_page.camera_restart.connect(self.restart_camera)
        self.settings_page.recalibrate.connect(self._recalibrate)
        self.settings_page.register_shapes.connect(self._register_shapes)
        self.profile.face_logged_in.connect(self._go_lesson)
        self.profile.faces_changed.connect(self.settings_page.refresh)
        self.settings_page.faces_changed.connect(self.profile.refresh)
        if self.ctx.face_login_ready():
            # 얼굴이 등록된 프로필이 있으면 얼굴로 먼저 골라 본다 (못 알아보면 이름으로)
            self.nav.setCurrentRow(PROFILE_TAB)
            self.profile.start_login(auto=True)

        # 개발 모드: 오른쪽 도킹 창 (F12 또는 설정 화면에서 켜고 끔)
        self.dev_panel = DevPanel(self.ctx, self.lesson)
        scroll = QScrollArea()
        scroll.setWidget(self.dev_panel)
        scroll.setWidgetResizable(True)
        self.dev_dock = QDockWidget("개발 모드", self)
        self.dev_dock.setWidget(scroll)
        self.dev_dock.setMinimumWidth(380)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dev_dock)
        self.dev_dock.visibilityChanged.connect(self._on_dev_visibility)
        self.settings_page.dev_mode.connect(self.set_dev_mode)
        QShortcut(QKeySequence("F12"), self, activated=lambda: self.set_dev_mode(
            not self.dev_dock.isVisible()))
        self.set_dev_mode(dev)
        # 종료 키: Q (글자 입력 칸에서는 글자로 들어감), Ctrl+Q 는 어디서나
        QShortcut(QKeySequence("Q"), self, activated=self.quit_by_key)
        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.close)

        self.worker: CameraWorker | None = None
        self._pending_camera: int | None = None
        if start_camera:
            self.restart_camera(int(self.ctx.config["camera"]["index"]))

    # ------------------------------------------------------------
    def set_dev_mode(self, on: bool):
        self.dev_dock.setVisible(bool(on))
        self.dev_panel.active = bool(on)

    def _on_dev_visibility(self, visible: bool):
        # 창을 최소화해도 visibilityChanged 가 오므로, 닫기(X)만 꺼짐으로 본다
        on = not self.dev_dock.isHidden()
        self.dev_panel.active = on
        self.settings_page.set_dev_checked(on)

    def _on_nav(self, row: int):
        if row != PROFILE_TAB and self.profile.face_active:
            self.profile.cancel_face(quiet=True)  # 다른 화면으로 가면 얼굴 촬영·인식을 멈춘다
        self.stack.setCurrentIndex(row)
        page = self.stack.currentWidget()
        if hasattr(page, "refresh"):
            page.refresh()
        if row == LESSON_TAB:
            self.lesson.require_registration()  # 입모양 등록 전이면 레슨 대신 등록부터

    def _go_lesson(self):
        if self.nav.currentRow() == LESSON_TAB:
            self.lesson.require_registration()
        else:
            self.nav.setCurrentRow(LESSON_TAB)

    def _on_user_changed(self):
        self.lesson.stop_lesson()
        nw = self.ctx.neutral_width()
        self.ctx.pipeline.neutral_width = nw or DEFAULT_NEUTRAL_WIDTH
        self.lesson.refresh_progress()
        self.statusBar().showMessage(f"{self.ctx.user.name} 님으로 바꿨어요", 3000)
        if self.nav.currentRow() == LESSON_TAB:
            self.lesson.require_registration()
        self.lesson._update_buttons()

    def _register_shapes(self):
        self.nav.setCurrentRow(LESSON_TAB)
        self.lesson.start_registration(then_lesson=False)

    def _recalibrate(self):
        self.lesson.recalibrate()
        self.settings_page.refresh()
        self.nav.setCurrentRow(LESSON_TAB)

    def restart_camera(self, index: int):
        self.ctx.config["camera"]["index"] = index
        self._pending_camera = index
        old = self.worker
        if old is not None and old.isRunning():
            # UI 스레드에서 기다리지 않는다: 이전 스레드가 끝나면 그때 새로 연다.
            # 두 스레드가 동시에 웹캠과 분석기를 건드리면 힙 손상(0xC0000374)으로 죽는다.
            old.stop(wait_ms=0)
            if not getattr(old, "_restart_hooked", False):
                old._restart_hooked = True
                old.finished.connect(self._start_pending_camera)
            self.statusBar().showMessage("이전 카메라를 닫는 중이에요…", 3000)
            return
        self._start_pending_camera()

    def _start_pending_camera(self):
        index = self._pending_camera
        if index is None:
            return
        self._pending_camera = None
        self.lesson.video.setText("카메라를 여는 중이에요…")
        cam = self.ctx.config["camera"]
        self.worker = CameraWorker(self.ctx.pipeline, index, cam["width"], cam["height"],
                                   cam.get("backend", "auto"), cam.get("mirror", True))
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.failed.connect(self._on_camera_failed)
        self.worker.start()
        self.statusBar().showMessage(f"웹캠 {index}번 연결 중…", 3000)

    def _on_frame(self, img, res):
        try:
            fps = self.worker.fps if self.worker else 0.0
            if self.stack.currentIndex() == PROFILE_TAB:
                self.profile.on_frame(img, res)
            self.lesson.on_frame(img, res, fps)
            self.dev_panel.on_frame(res, fps)
        except Exception:
            log.exception("프레임 처리 중 오류")
        finally:
            if self.worker is not None:
                self.worker.consumed()

    def _on_camera_failed(self, msg: str):
        self.statusBar().showMessage(msg)
        self.lesson.video.setText(f"{msg}\n설정에서 카메라 번호를 바꿔 다시 연결해 보세요.")

    def quit_by_key(self):
        """Q 를 눌렀을 때. 이름 입력 칸 등에 쓰는 중이면 종료하지 않고 글자 q 를 넣는다."""
        w = QApplication.focusWidget()
        if isinstance(w, QComboBox) and w.isEditable():
            w = w.lineEdit()
        if isinstance(w, (QLineEdit, QTextEdit, QPlainTextEdit)) and not w.isReadOnly():
            if isinstance(w, QLineEdit):
                w.insert("q")
            else:
                w.insertPlainText("q")
            return
        if isinstance(w, QAbstractSpinBox):
            return
        self.close()  # closeEvent 에서 레슨 기록 저장, 웹캠·모델 정리

    def closeEvent(self, event):
        try:
            self.lesson.stop_lesson_quiet()
            self._pending_camera = None  # 닫는 중에는 카메라를 다시 열지 않는다
            if self.worker is not None:
                self.worker.stop()
            if self.worker is None or not self.worker.isRunning():
                self.ctx.pipeline.close()
        finally:
            super().closeEvent(event)


def run(argv=None) -> int:
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("Mouthlingo")
    try:
        win = MainWindow(dev="--dev" in (argv or sys.argv))
    except Exception as e:  # 시작 실패는 창으로 알려 준다
        log.exception("시작 실패")
        QMessageBox.critical(None, "마우스링고", f"시작하지 못했어요:\n{e}")
        return 1
    win.show()
    return app.exec()

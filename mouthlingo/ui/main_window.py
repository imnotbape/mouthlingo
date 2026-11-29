"""메인 창: 왼쪽 메뉴(프로필, 레슨, 리포트, 설정) + 가운데 화면."""
from __future__ import annotations

import logging

from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QListWidget, QMainWindow, QMessageBox, QStackedWidget, QWidget,
)

from mouthlingo.ui.context import AppContext
from mouthlingo.ui.lesson_page import LessonPage
from mouthlingo.ui.pages import ProfilePage, ReportPage, SettingsPage
from mouthlingo.ui.worker import CameraWorker
from mouthlingo.vision.features import DEFAULT_NEUTRAL_WIDTH
from mouthlingo.vision.pipeline import Pipeline

log = logging.getLogger(__name__)

NAV = ["👤 프로필", "🎯 레슨", "📊 리포트", "⚙ 설정"]
LESSON_TAB = 1


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext | None = None, start_camera: bool = True, pipeline=None):
        super().__init__()
        self.ctx = ctx or AppContext()
        self.setWindowTitle("마우스링고 · Mouthlingo")
        self.resize(1360, 820)

        self.ctx.pipeline = pipeline or Pipeline(self.ctx.config)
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

        if self.ctx.pipeline.error:
            self.statusBar().showMessage("입술 분석 모델을 불러오지 못했어요: models/face_landmarker.task 확인")
        self.worker: CameraWorker | None = None
        if start_camera:
            self.restart_camera(int(self.ctx.config["camera"]["index"]))

    # ------------------------------------------------------------
    def _on_nav(self, row: int):
        self.stack.setCurrentIndex(row)
        page = self.stack.currentWidget()
        if hasattr(page, "refresh"):
            page.refresh()

    def _on_user_changed(self):
        self.lesson.stop_lesson()
        nw = self.ctx.neutral_width()
        self.ctx.pipeline.neutral_width = nw or DEFAULT_NEUTRAL_WIDTH
        self.lesson.refresh_progress()
        self.statusBar().showMessage(f"{self.ctx.user.name} 님으로 바꿨어요", 3000)

    def _recalibrate(self):
        self.lesson.recalibrate()
        self.settings_page.refresh()
        self.nav.setCurrentRow(LESSON_TAB)

    def restart_camera(self, index: int):
        if self.worker is not None:
            self.worker.stop()
        cam = self.ctx.config["camera"]
        self.ctx.config["camera"]["index"] = index
        self.worker = CameraWorker(self.ctx.pipeline, index, cam["width"], cam["height"])
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.failed.connect(self._on_camera_failed)
        self.worker.start()
        self.statusBar().showMessage(f"웹캠 {index}번 연결 중…", 3000)

    def _on_frame(self, img, res):
        try:
            self.lesson.on_frame(img, res, self.worker.fps if self.worker else 0.0)
        except Exception:
            log.exception("프레임 처리 중 오류")
        finally:
            if self.worker is not None:
                self.worker.consumed()

    def _on_camera_failed(self, msg: str):
        self.statusBar().showMessage(msg)
        self.lesson.video.setText(f"{msg}\n설정에서 카메라 번호를 바꿔 다시 연결해 보세요.")

    def closeEvent(self, event):
        try:
            self.lesson.stop_lesson_quiet()
            if self.worker is not None:
                self.worker.stop()
            self.ctx.pipeline.close()
        finally:
            super().closeEvent(event)


def run(argv=None) -> int:
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("Mouthlingo")
    try:
        win = MainWindow()
    except Exception as e:  # 시작 실패는 창으로 알려 준다
        log.exception("시작 실패")
        QMessageBox.critical(None, "마우스링고", f"시작하지 못했어요:\n{e}")
        return 1
    win.show()
    return app.exec()

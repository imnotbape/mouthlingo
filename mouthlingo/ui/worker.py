"""웹캠 캡처 + 영상처리 파이프라인을 별도 QThread 에서 돌린다.

UI 스레드는 frame_ready 신호로 (QImage, FrameResult) 를 받는다.
UI가 이전 프레임을 아직 처리하지 못했으면 새 프레임은 버려서 지연이 쌓이지 않게 한다.
"""
from __future__ import annotations

import time

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from mouthlingo.vision.input import Camera
from mouthlingo.vision.pipeline import Pipeline


class CameraWorker(QThread):
    frame_ready = Signal(QImage, object)
    failed = Signal(str)

    def __init__(self, pipeline: Pipeline, index: int = 0, width: int = 1280,
                 height: int = 720, backend: str = "auto", mirror: bool = True,
                 parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self.index, self.width, self.height = index, width, height
        self.backend, self.mirror = backend, mirror
        self._stop = False  # 카메라를 여는 중에 stop() 이 와도 잊지 않도록 따로 둔다
        self._busy = False
        self.fps = 0.0

    def consumed(self) -> None:
        """UI가 프레임을 다 그렸다고 알린다."""
        self._busy = False

    def run(self):
        try:
            cam = Camera(self.index, self.width, self.height, self.backend)
        except RuntimeError as e:
            self.failed.emit(str(e))
            return
        if self._stop:
            cam.release()
            return
        self.pipeline.ensure_analyzer()  # MediaPipe 는 이 스레드에서 만들고 이 스레드에서만 쓴다
        if self.pipeline.error:
            self.failed.emit("입술 분석 모델을 불러오지 못했어요: models/face_landmarker.task 확인")
        prev, misses = time.perf_counter(), 0
        try:
            while not self._stop:
                ok, frame = cam.read()
                if not ok or frame is None:
                    misses += 1
                    if misses > 50:
                        self.failed.emit("웹캠에서 프레임을 읽지 못했습니다.")
                        break
                    self.msleep(20)
                    continue
                misses = 0
                if self.mirror:
                    frame = cv2.flip(frame, 1)  # 셀카(거울) 모드: 분석도 뒤집힌 영상으로 해서 좌우가 화면과 맞는다
                now = time.perf_counter()
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(now - prev, 1e-6))
                prev = now
                res = self.pipeline.process(frame, fps=self.fps)
                if self._busy:
                    continue
                rgb = cv2.cvtColor(res.image, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                res.image = None  # 큰 배열은 넘기지 않음
                self._busy = True
                self.frame_ready.emit(img, res)
        finally:
            cam.release()
            self.pipeline.close()

    def stop(self, wait_ms: int = 3000) -> None:
        """멈추라고 알린다. wait_ms=0 이면 기다리지 않는다(UI 가 멈추지 않게)."""
        self._stop = True
        if wait_ms:
            self.wait(wait_ms)

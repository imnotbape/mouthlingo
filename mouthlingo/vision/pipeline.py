"""1~5단계를 연결하는 파이프라인.

입력(프레임) → 전처리(조명 보정, FFT 흐림 감지, 어두움 감지) → 분석(입술 랜드마크 특징, 치아 노출)
→ 판정용 특징 변환(MouthFeatures) → 출력(입술 윤곽, 목표 입모양, FPS 오버레이).

채점(decision) 자체는 레슨 진행기(learning.lesson.LessonRunner)가 MouthFeatures 시계열로 한다.
파이프라인은 프레임마다 결과(FrameResult)만 돌려주므로 UI 없이도 테스트할 수 있다.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from mouthlingo.vision import output, preprocess
from mouthlingo.vision.face_id import crop_face
from mouthlingo.vision.analysis import LipAnalyzer, LipFeatures, ModelNotFoundError, is_frontal
from mouthlingo.vision.decision import MouthFeatures
from mouthlingo.vision.features import DEFAULT_NEUTRAL_WIDTH, to_mouth_features

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
BLUR_EVERY = 10          # 흐림 검사는 10프레임마다 (FFT 비용 절약)
BLUR_SIZE = (320, 180)   # 흐림 검사용 축소 크기
DEFAULT_DARK_THRESHOLD = 60.0  # 보정 전 평균 밝기(0~255)가 이보다 낮으면 어두움 경고


@dataclass
class FrameResult:
    """프레임 한 장의 처리 결과."""

    image: np.ndarray                      # 오버레이를 그린 BGR 영상
    lip: LipFeatures | None = None         # analysis 결과 (얼굴 없으면 None)
    mouth: MouthFeatures | None = None     # decision 규약 특징
    landmarks: np.ndarray | None = field(default=None, repr=False)
    blurry: bool = False
    blur_score: float = 0.0
    brightness: float = 0.0
    timestamp_ms: int = 0
    face_turned: bool = False              # 고개를 옆으로 돌려 입모양을 믿을 수 없음 (lip·mouth 는 None)
    face: np.ndarray | None = field(default=None, repr=False)  # 얼굴 등록·로그인용 200x200 흑백 (collect_face 일 때만)
    dark: bool = False                     # 화면이 너무 어두움 (보정 전 평균 밝기 < dark_threshold)


class Pipeline:
    """프레임 한 장을 받아 FrameResult 를 반환.

    설정값(조명 보정, 흐림 임계값, 무표정 입 폭, 목표 입모양)은 속성이라
    UI 스레드에서 바꿔도 다음 프레임부터 반영된다.
    """

    def __init__(self, config: dict | None = None, analyzer=None, lazy: bool = False):
        cfg = config or {}
        pre = cfg.get("preprocess", {})
        self.lighting = pre.get("method", "none")        # none | clahe | global (밝은 방은 none 이 빠름)
        self.clahe_clip = float(pre.get("clahe_clip", preprocess.DEFAULT_CLAHE_CLIP))
        self.clahe_tile = int(pre.get("clahe_tile", preprocess.DEFAULT_CLAHE_TILE[0]))
        self.gamma = float(pre.get("gamma", 1.0))         # 1.0 이면 감마 보정 안 함
        self.blur_threshold = float(pre.get("blur_threshold", preprocess.DEFAULT_BLUR_THRESHOLD))
        self.dark_threshold = float(pre.get("dark_threshold", DEFAULT_DARK_THRESHOLD))
        self.neutral_width = DEFAULT_NEUTRAL_WIDTH
        self.target_mean: np.ndarray | None = None       # 목표 입모양 [opening, width, ...]
        self.show_landmarks = True
        self.collect_face = False   # True 면 정면 얼굴을 잘라 FrameResult.face 로 넘긴다 (얼굴 등록·로그인 중에만)
        self.error: str | None = None

        model = cfg.get("model", {}).get("face_landmarker", "models/face_landmarker.task")
        self.model_path = Path(model) if Path(model).is_absolute() else ROOT / model
        self.analyzer = analyzer
        # lazy=True 면 분석기(MediaPipe)를 처음 process() 를 부르는 스레드에서 만든다.
        # MediaPipe 그래프를 만들고 쓰는 스레드를 하나로 맞추기 위함 (웹캠 QThread).
        self._need_analyzer = analyzer is None
        self._owns_analyzer = False
        if self._need_analyzer and not lazy:
            self.ensure_analyzer()

        self._count = 0
        self._blurry, self._blur_score = False, 0.0
        self._t0 = time.perf_counter()

    # ------------------------------------------------------------------
    def ensure_analyzer(self) -> None:
        """분석기가 아직 없으면 만든다 (모델이 없으면 error 에 이유를 남김)."""
        if not self._need_analyzer:
            return
        self._need_analyzer = False
        try:
            self.analyzer = LipAnalyzer(str(self.model_path))
            self._owns_analyzer = True
        except (ModelNotFoundError, ImportError) as e:
            self.error = str(e)
            log.warning("입술 분석기를 만들 수 없음: %s", e)
            self.analyzer = None

    def check_blur(self, frame: np.ndarray) -> tuple[bool, float]:
        """축소한 흑백 영상으로 FFT 흐림 판정."""
        small = cv2.resize(preprocess.to_gray(frame), BLUR_SIZE, interpolation=cv2.INTER_AREA)
        return preprocess.is_blurry(small, self.blur_threshold)

    def process(self, frame: np.ndarray, timestamp_ms: int | None = None,
                fps: float = 0.0) -> FrameResult:
        self.ensure_analyzer()
        if timestamp_ms is None:
            timestamp_ms = int((time.perf_counter() - self._t0) * 1000)

        # 2단계 전처리
        gamma = None if abs(self.gamma - 1.0) < 1e-6 else self.gamma
        if self.lighting == "none" and gamma is None:
            pre = frame.copy()
        else:
            tile = max(1, int(self.clahe_tile))
            pre = preprocess.correct_lighting(frame, self.lighting, clip_limit=self.clahe_clip,
                                              tile_grid_size=(tile, tile), gamma=gamma)
        if self._count % BLUR_EVERY == 0:
            self._blurry, self._blur_score = self.check_blur(pre)
        self._count += 1
        brightness = preprocess.brightness_stats(cv2.resize(frame, BLUR_SIZE))["mean"]  # 보정 전 원본 밝기
        dark = brightness < self.dark_threshold

        # 3단계 분석 → 판정용 특징
        lip = mouth = landmarks = None
        face_turned = False
        if self.analyzer is not None:
            lip = self.analyzer.extract(pre, timestamp_ms)
            landmarks = self.analyzer.last_landmarks
            if lip is not None and landmarks is not None and not is_frontal(landmarks):
                lip = None  # 옆얼굴에서는 입술 점이 볼 쪽으로 무너져서 채점·보정에서 뺀다
                face_turned = True
            if lip is not None:
                mouth = to_mouth_features(lip, self.neutral_width)

        # 얼굴 등록·로그인: 오버레이를 그리기 전 원본에서, 정면일 때만 자른다
        face = None
        if self.collect_face and landmarks is not None and not face_turned:
            face = crop_face(frame, landmarks)

        # 5단계 출력
        out = pre
        if landmarks is not None and not face_turned:
            if self.target_mean is not None:
                output.draw_target(out, landmarks, self.target_mean, self.neutral_width)
            if self.show_landmarks:
                output.draw_lips(out, landmarks)
            if self.target_mean is not None:
                output.draw_legend(out, show_guide=True, show_live=self.show_landmarks)
        output.draw_fps(out, fps)
        row = 1
        if self.analyzer is None:
            output.draw_status(out, "NO MODEL", output.RED, row)
            row += 1
        elif landmarks is None:
            output.draw_status(out, "NO FACE", output.RED, row)
            row += 1
        elif face_turned:
            output.draw_status(out, "LOOK AT CAMERA", output.RED, row)
            row += 1
        if self._blurry:
            output.draw_status(out, f"BLUR {self._blur_score:.1f}", output.YELLOW, row)
            row += 1
        if dark:
            output.draw_status(out, f"DARK {brightness:.0f}", output.YELLOW, row)

        return FrameResult(out, lip, mouth, landmarks, self._blurry, self._blur_score,
                           brightness, timestamp_ms, face_turned, face, dark)

    def close(self) -> None:
        if self.analyzer is not None:
            self.analyzer.close()
            if self._owns_analyzer:  # 직접 만든 분석기는 다음 스레드에서 다시 만든다
                self.analyzer, self._need_analyzer = None, True

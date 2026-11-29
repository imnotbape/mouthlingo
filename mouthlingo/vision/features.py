"""분석(analysis) 특징 → 판정(decision) 특징 변환과 무표정 기준 보정.

analysis.LipFeatures 는 거리를 눈 사이 거리(IOD)로 나눈 값이고,
decision.MouthFeatures 는 [opening, width, roundness, teeth] 규약을 쓴다.

변환 규칙
    opening   = 안쪽 입술 세로 간격 / 입 폭          (LipFeatures.opening / LipFeatures.width)
    width     = 현재 입 폭 / 무표정 입 폭            (둘 다 IOD 정규화 값이라 거리와 무관)
    roundness = 입 안쪽 세로 / 안쪽 가로 (0~1로 자름) (이·으 ≈ 0.1, 아 ≈ 0.7, 오·우 ≈ 0.9)
    teeth     = max(치아 노출 비율 / TEETH_FULL, 윗니-아랫입술 근접도)  (0~1)

무표정 입 폭은 레슨 시작 때 NeutralCalibration 으로 1~2초 동안 모은 값의 중앙값을 쓴다.
보정 전에는 DEFAULT_NEUTRAL_WIDTH(성인 평균 입 폭 / 눈 바깥 꼬리 거리)를 쓴다.
"""
from __future__ import annotations

import numpy as np

from mouthlingo.vision.analysis import LipFeatures
from mouthlingo.vision.decision import MouthFeatures

DEFAULT_NEUTRAL_WIDTH = 0.58  # 입 폭 / 눈 바깥 꼬리 사이 거리 (MediaPipe 기준 얼굴 근사)
TEETH_FULL = 0.5              # 입 안쪽의 절반이 치아면 치아 노출 1.0 으로 본다


def to_mouth_features(lip: LipFeatures, neutral_width: float = DEFAULT_NEUTRAL_WIDTH,
                      eps: float = 1e-6) -> MouthFeatures:
    """LipFeatures 한 프레임을 decision 단계의 MouthFeatures 로 바꾼다."""
    if neutral_width <= eps:
        raise ValueError("무표정 입 폭은 0보다 커야 합니다")
    opening = lip.opening / max(lip.width, eps)
    width = lip.width / neutral_width
    roundness = float(np.clip(lip.roundness, 0.0, 1.0))
    teeth = float(np.clip(max(lip.teeth_ratio / TEETH_FULL, lip.teeth_lip_proximity), 0.0, 1.0))
    return MouthFeatures(float(opening), float(width), roundness, teeth)


class NeutralCalibration:
    """레슨 시작 때 무표정(입에 힘 뺀 상태) 입 폭을 모아 기준값을 정한다.

    add() 로 LipFeatures 를 넣고, seconds 가 지나고 min_samples 개 이상 모이면 done 이 된다.
    입을 벌린 프레임(opening/width > max_open)은 무표정이 아니라서 버린다.
    """

    def __init__(self, seconds: float = 1.5, min_samples: int = 10, max_open: float = 0.25):
        self.seconds = seconds
        self.min_samples = min_samples
        self.max_open = max_open
        self.reset()

    def reset(self) -> None:
        self.start_t: float | None = None
        self.samples: list[float] = []
        self.value: float | None = None

    def add(self, lip: LipFeatures | None, now: float) -> bool:
        """샘플 하나를 넣는다. 보정이 끝났으면 True."""
        if self.value is not None:
            return True
        if self.start_t is None:
            self.start_t = now
        if lip is not None and lip.width > 0 and lip.opening / lip.width <= self.max_open:
            self.samples.append(float(lip.width))
        if now - self.start_t >= self.seconds and len(self.samples) >= self.min_samples:
            self.value = float(np.median(self.samples))
            return True
        return False

    @property
    def done(self) -> bool:
        return self.value is not None

    def progress(self, now: float) -> float:
        """0~1 진행도 (시간 기준)."""
        if self.value is not None:
            return 1.0
        if self.start_t is None:
            return 0.0
        return float(min(1.0, (now - self.start_t) / max(self.seconds, 1e-6)))

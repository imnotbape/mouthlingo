"""합성 실험 데이터.

실험을 다시 돌려도 같은 결과가 나오도록 모든 함수는 seed 또는 rng 를 받는다.
합성 영상은 정답(조명 왜곡 전 원본, 흐림 정도)을 알고 있어서 정량 비교가 가능하다.
"""
from __future__ import annotations

import cv2
import numpy as np

from mouthlingo.vision.analysis import (
    EYE_LEFT_OUTER,
    FACE_LEFT_EDGE,
    FACE_RIGHT_EDGE,
    NOSE_TIP,
    EYE_RIGHT_OUTER,
    INNER_LEFT,
    INNER_LIP_CONTOUR,
    INNER_RIGHT,
    LOWER_LIP_INNER,
    LOWER_LIP_OUTER,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NUM_LANDMARKS,
    UPPER_LIP_INNER,
    UPPER_LIP_OUTER,
)
from mouthlingo.vision.decision import SCORE_SLOPE, SoundTarget


# ---------------------------------------------------------------------------
# 영상
# ---------------------------------------------------------------------------
def textured_scene(h: int = 360, w: int = 480, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """경계·질감·평평한 영역이 섞인 흑백 장면과 평평한 영역 마스크를 만든다.

    반환: (장면 uint8 (h, w), 평평한 영역 마스크 bool (h, w))
    왼쪽 위 1/4 영역은 일정한 회색으로 남겨 두어 잡음 증폭을 재는 데 쓴다.
    """
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 110, np.float32)

    # 큰 도형 (경계)
    for _ in range(14):
        color = float(rng.integers(40, 220))
        if rng.random() < 0.5:
            x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
            lo = max(4, min(h, w) // 12)
            x1 = x0 + int(rng.integers(lo, max(lo + 1, w // 3)))
            y1 = y0 + int(rng.integers(lo, max(lo + 1, h // 3)))
            cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
        else:
            c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.circle(img, c, int(rng.integers(4, max(5, min(h, w) // 5))), color, -1)

    # 얼굴 비슷한 타원과 입 (중앙)
    cx, cy = w // 2, h // 2
    cv2.ellipse(img, (cx, cy), (w // 7, h // 4), 0, 0, 360, 170, -1)
    cv2.ellipse(img, (cx, cy + h // 9), (w // 18, h // 30), 0, 0, 360, 60, -1)
    cv2.circle(img, (cx - w // 18, cy - h // 14), 6, 40, -1)
    cv2.circle(img, (cx + w // 18, cy - h // 14), 6, 40, -1)

    # 고운 질감 (사인파 + 점 무늬)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    img += 12 * np.sin(xx / 3.1 + seed) * np.sin(yy / 4.3)
    dots = rng.random((h, w)) < 0.01
    img[dots] += 50

    flat = np.zeros((h, w), bool)
    flat[: h // 4, : w // 4] = True
    img[flat] = 128.0
    return np.clip(img, 0, 255).astype(np.uint8), flat


def illumination_field(h: int, w: int, strength: float) -> np.ndarray:
    """왼쪽은 밝고 오른쪽으로 갈수록 어두워지는 조명 배율 (0~1].

    strength=0 이면 균일 조명, 0.8 이면 오른쪽 끝 밝기가 원래의 20%.
    창문 옆에 앉은 사용자처럼 얼굴 한쪽만 어두운 상황을 흉내 낸다.
    """
    if not 0.0 <= strength < 1.0:
        raise ValueError("strength 는 0 이상 1 미만")
    ramp = np.linspace(1.0, 1.0 - strength, w, dtype=np.float32)
    field = np.tile(ramp, (h, 1))
    # 가벼운 비네팅
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r2 = ((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2
    return field * (1.0 - 0.3 * strength * r2)


def apply_illumination(
    img: np.ndarray, strength: float, noise_sigma: float = 3.0, seed: int = 0
) -> np.ndarray:
    """조명 왜곡 후 센서 잡음을 더한다 (잡음은 조명 뒤에 들어가므로 어두운 쪽 SNR 이 낮다)."""
    h, w = img.shape[:2]
    field = illumination_field(h, w, strength)
    if img.ndim == 3:
        field = field[..., None]
    out = img.astype(np.float32) * field
    if noise_sigma > 0:
        out += np.random.default_rng(seed).normal(0.0, noise_sigma, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """sigma=0 이면 원본 복사."""
    if sigma <= 0:
        return img.copy()
    return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma))


def scale_brightness(img: np.ndarray, gain: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def add_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    if sigma <= 0:
        return img.copy()
    noisy = img.astype(np.float32) + np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# 랜드마크 (지연 측정에서 얼굴이 검출되지 않았을 때 채점 단계를 돌리기 위한 대용)
# ---------------------------------------------------------------------------
def synthetic_landmarks(w: int = 1280, h: int = 720, opening: float = 0.25, seed: int = 0) -> np.ndarray:
    """입술 관련 점만 그럴듯하게 놓은 (478, 3) 픽셀 좌표 랜드마크.

    opening: 눈 사이 거리 대비 입 벌림.
    """
    rng = np.random.default_rng(seed)
    cx, cy = w / 2, h / 2
    iod = 0.18 * w
    pts = np.zeros((NUM_LANDMARKS, 3), np.float32)
    pts[:, 0] = cx + rng.normal(0, iod * 0.6, NUM_LANDMARKS)
    pts[:, 1] = cy + rng.normal(0, iod * 0.6, NUM_LANDMARKS)

    my = cy + 0.9 * iod
    mw = 0.55 * iod
    gap = opening * iod
    pts[EYE_LEFT_OUTER, :2] = (cx - iod / 2, cy - 0.3 * iod)
    pts[EYE_RIGHT_OUTER, :2] = (cx + iod / 2, cy - 0.3 * iod)
    pts[FACE_LEFT_EDGE, :2] = (cx - 0.8 * iod, cy + 0.3 * iod)   # 정면 얼굴
    pts[FACE_RIGHT_EDGE, :2] = (cx + 0.8 * iod, cy + 0.3 * iod)
    pts[NOSE_TIP, :2] = (cx, cy + 0.3 * iod)
    pts[MOUTH_LEFT, :2] = (cx - mw, my)
    pts[MOUTH_RIGHT, :2] = (cx + mw, my)
    pts[INNER_LEFT, :2] = (cx - 0.85 * mw, my)
    pts[INNER_RIGHT, :2] = (cx + 0.85 * mw, my)
    pts[UPPER_LIP_INNER, :2] = (cx, my - gap / 2)
    pts[LOWER_LIP_INNER, :2] = (cx, my + gap / 2)
    pts[UPPER_LIP_OUTER, :2] = (cx, my - gap / 2 - 0.08 * iod)
    pts[LOWER_LIP_OUTER, :2] = (cx, my + gap / 2 + 0.1 * iod)

    # 입 안쪽 윤곽은 타원 위에 순서대로 놓는다 (fillPoly 가 정상 다각형을 그리도록)
    n = len(INNER_LIP_CONTOUR)
    ang = np.linspace(np.pi, -np.pi, n, endpoint=False)
    for k, idx in enumerate(INNER_LIP_CONTOUR):
        if idx in (UPPER_LIP_INNER, LOWER_LIP_INNER, INNER_LEFT, INNER_RIGHT):
            continue
        pts[idx, 0] = cx + 0.85 * mw * np.cos(ang[k])
        pts[idx, 1] = my - (gap / 2 + 1) * np.sin(ang[k])
    return pts


# ---------------------------------------------------------------------------
# 특징 (판정 실험용)
# ---------------------------------------------------------------------------
def features_for_score(target: SoundTarget, score: float) -> np.ndarray:
    """score_sound 결과가 정확히 score 가 되는 특징 벡터.

    모든 차원의 z 를 같은 값 r 로 두면 RMS 도 r 이므로 score = 100(1 - 0.3 r).
    """
    s = float(np.clip(score, 0.0, 100.0))
    r = (100.0 - s) / (100.0 * SCORE_SLOPE)
    return target.mean + target.tol * r


def score_stream(
    n: int, level: float, noise_sd: float, rng: np.random.Generator, ar: float = 0.5
) -> np.ndarray:
    """평균 level 주변을 흔들리는 프레임 점수열. 잡음은 AR(1) 로 프레임 사이 상관을 준다.

    웹캠 랜드마크 떨림은 프레임마다 독립이 아니라 몇 프레임씩 이어지므로 AR(1) 을 쓴다.
    정상 분산이 noise_sd^2 가 되도록 혁신 분산을 맞춘다.
    """
    e = rng.normal(0.0, noise_sd * np.sqrt(1 - ar**2), n)
    x = np.empty(n)
    prev = rng.normal(0.0, noise_sd)
    for i in range(n):
        prev = ar * prev + e[i]
        x[i] = prev
    return np.clip(level + x, 0.0, 100.0)


def simulate_attempt(
    visemes: list[str],
    targets: dict[str, SoundTarget],
    rng: np.random.Generator,
    noise: float = 0.4,
    hold_range: tuple[int, int] = (4, 14),
    transition: int = 3,
) -> np.ndarray:
    """viseme 목록을 발음하는 사용자의 특징 시퀀스 (T, 4).

    * 소리마다 유지 길이를 무작위로 정해 말 빠르기 차이를 흉내 낸다 (DTW 가 맞춰야 할 부분).
    * 소리 사이에는 transition 프레임 동안 선형으로 옮겨 간다.
    * 잡음은 허용오차 단위 (noise=1 이면 표준편차가 허용오차와 같음).
    """
    seq = []
    prev = None
    for vid in visemes:
        t = targets[vid]
        if prev is not None and transition > 0:
            for a in np.linspace(0, 1, transition + 2)[1:-1]:
                seq.append((1 - a) * prev + a * t.mean)
        hold = int(rng.integers(hold_range[0], hold_range[1] + 1))
        seq.extend([t.mean] * hold)
        prev = t.mean
    x = np.asarray(seq, dtype=float)
    tol = np.mean([targets[v].tol for v in visemes], axis=0)
    return x + rng.normal(0.0, 1.0, x.shape) * tol * noise

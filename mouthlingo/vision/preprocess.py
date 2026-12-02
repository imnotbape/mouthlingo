"""2단계 전처리: 조명 보정(CLAHE · 전역 평활화 · 감마), 흐림 감지(FFT · 라플라시안), 밝기 통계.

모든 함수는 입력 배열을 수정하지 않는 순수 함수이다.
- 컬러 입력: BGR uint8 (H, W, 3)
- 흑백 입력: uint8 (H, W)
"""
from __future__ import annotations

import cv2
import numpy as np

# 기본값 (configs/default.yaml 의 preprocess 항목과 맞춤)
DEFAULT_CLAHE_CLIP = 2.0
DEFAULT_CLAHE_TILE = (8, 8)
DEFAULT_FFT_RADIUS_RATIO = 0.1
DEFAULT_BLUR_THRESHOLD = 5.0  # configs/default.yaml 근거 참고 (웹캠 선명 프레임 최솟값 5.3)


# ---------------------------------------------------------------------------
# 공통 도우미
# ---------------------------------------------------------------------------
def to_gray(image: np.ndarray) -> np.ndarray:
    """BGR 컬러 영상이면 흑백으로 바꾸고, 이미 흑백이면 그대로 복사해 반환한다."""
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"지원하지 않는 영상 형태: {image.shape}")


# ---------------------------------------------------------------------------
# 1. 조명 보정
# ---------------------------------------------------------------------------
def apply_clahe(
    image: np.ndarray,
    clip_limit: float = DEFAULT_CLAHE_CLIP,
    tile_grid_size: tuple[int, int] = DEFAULT_CLAHE_TILE,
) -> np.ndarray:
    """CLAHE(대비 제한 적응형 히스토그램 평활화)로 조명을 보정한다.

    영상을 타일로 나눠 타일마다 평활화하므로 얼굴 한쪽만 어두워도 그쪽을 살릴 수 있다.
    clip_limit 로 히스토그램 높이를 잘라 잡음이 지나치게 커지지 않게 한다.

    컬러 영상은 LAB 색공간으로 바꾼 뒤 밝기 채널(L)에만 CLAHE 를 적용하고
    a, b 채널은 그대로 두어 색감(입술 색 등)이 변하지 않게 한다.
    흑백 영상은 그대로 CLAHE 를 적용한다.

    Args:
        image: BGR 또는 흑백 uint8 영상
        clip_limit: 대비 제한 값. 클수록 대비가 강해지고 잡음도 커진다.
        tile_grid_size: 영상을 나누는 타일 개수 (가로, 세로)
    """
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def apply_global_equalize(image: np.ndarray) -> np.ndarray:
    """전역 히스토그램 평활화(cv2.equalizeHist). CLAHE 와 비교 실험용.

    영상 전체의 히스토그램 하나로 평활화하므로, 얼굴 한쪽만 어두운 경우
    밝은 쪽이 과하게 밝아지거나 잡음이 커지는 한계가 있다.
    컬러 영상은 CLAHE 와 같은 조건으로 비교하기 위해 LAB 의 L 채널에만 적용한다.
    """
    if image.ndim == 2:
        return cv2.equalizeHist(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.equalizeHist(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def apply_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """감마 보정. 룩업 테이블(cv2.LUT)로 화소값을 변환한다.

    출력 = 255 * (입력 / 255) ** (1 / gamma)
    gamma > 1 이면 밝아지고, gamma < 1 이면 어두워진다. gamma == 1 이면 변화 없음.
    """
    if gamma <= 0:
        raise ValueError("gamma 는 0 보다 커야 한다.")
    if gamma == 1.0:
        return image.copy()
    table = (255.0 * (np.arange(256) / 255.0) ** (1.0 / gamma)).clip(0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


def correct_lighting(
    frame: np.ndarray,
    method: str = "clahe",
    clip_limit: float = DEFAULT_CLAHE_CLIP,
    tile_grid_size: tuple[int, int] = DEFAULT_CLAHE_TILE,
    gamma: float | None = None,
) -> np.ndarray:
    """조명 보정 진입 함수. 파이프라인에서 프레임마다 호출한다.

    Args:
        frame: BGR 또는 흑백 uint8 영상
        method: "clahe" · "global"(전역 평활화) · "none"(보정 안 함).
            앱 설정 기본값은 "none" (밝은 방에서는 인식률이 같고 더 빠름, configs/default.yaml).
        clip_limit, tile_grid_size: CLAHE 설정
        gamma: 지정하면 평활화 전에 감마 보정을 먼저 적용한다. None 이면 생략.
    """
    out = frame if gamma is None else apply_gamma(frame, gamma)
    if method == "clahe":
        return apply_clahe(out, clip_limit, tile_grid_size)
    if method == "global":
        return apply_global_equalize(out)
    if method == "none":
        return out.copy()
    raise ValueError(f"알 수 없는 조명 보정 방법: {method}")


# ---------------------------------------------------------------------------
# 2. 흐림(초점) 감지
# ---------------------------------------------------------------------------
def low_freq_mask(shape: tuple[int, int], radius_ratio: float = DEFAULT_FFT_RADIUS_RATIO) -> np.ndarray:
    """주파수 영상 중심(저주파)에 원형으로 True 인 마스크를 만든다.

    반지름 = radius_ratio * min(H, W)
    """
    h, w = shape
    cy, cx = h // 2, w // 2
    radius = radius_ratio * min(h, w)
    yy, xx = np.ogrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2


def high_freq_ratio(
    gray: np.ndarray,
    radius_ratio: float = DEFAULT_FFT_RADIUS_RATIO,
    use_window: bool = True,
) -> float:
    """FFT 고주파 에너지 비율(0~1)을 계산한다.

    흐린 영상은 경계가 뭉개져 고주파(빠르게 바뀌는 성분)가 줄어든다는 점을 이용한다.
    1) np.fft.fft2 로 2차원 푸리에 변환
    2) np.fft.fftshift 로 저주파를 중심으로 이동
    3) 중심 원(저주파) 바깥의 에너지 |F|^2 합 / 전체 에너지 합
    직류 성분(평균 밝기)은 밝기에 따라 값이 크게 변하므로 계산 전에 평균을 빼서 제거한다.
    use_window 가 True 이면 해닝 창(cv2.createHanningWindow)을 곱해 영상 가장자리가
    끊기면서 생기는 가짜 고주파(스펙트럼 누설)를 줄인다.
    선명한 영상일수록 경계·질감이 많아 고주파 비율이 커진다.
    """
    g = to_gray(gray).astype(np.float64)
    g -= g.mean()
    if use_window:
        g *= cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_64F)
    spectrum = np.fft.fftshift(np.fft.fft2(g))
    energy = np.abs(spectrum) ** 2
    total = energy.sum()
    if total <= 0:  # 완전히 평평한 영상
        return 0.0
    high = energy[~low_freq_mask(g.shape, radius_ratio)].sum()
    return float(high / total)


def blur_score(
    gray: np.ndarray,
    radius_ratio: float = DEFAULT_FFT_RADIUS_RATIO,
    use_window: bool = True,
) -> float:
    """FFT 기반 선명도 점수(0~100). 고주파 에너지 비율을 백분율로 나타낸 값.

    값이 낮을수록 흐린 영상이다. configs/default.yaml 의 blur_threshold(기본 5.0)와 비교한다.
    """
    return 100.0 * high_freq_ratio(gray, radius_ratio, use_window)


def laplacian_variance(gray: np.ndarray) -> float:
    """라플라시안 분산으로 선명도를 계산한다. FFT 방식과 비교 실험용.

    cv2.Laplacian(2차 미분) 결과의 분산. 경계가 많을수록(선명할수록) 값이 크다.
    값의 범위가 영상 내용·크기에 따라 크게 달라 임계값 설정이 FFT 비율보다 어렵다.
    """
    lap = cv2.Laplacian(to_gray(gray), cv2.CV_64F)
    return float(lap.var())


def is_blurry(
    gray: np.ndarray,
    threshold: float = DEFAULT_BLUR_THRESHOLD,
    radius_ratio: float = DEFAULT_FFT_RADIUS_RATIO,
) -> tuple[bool, float]:
    """흐림 여부를 판정한다. (흐림 여부, FFT 점수)를 반환한다."""
    score = blur_score(gray, radius_ratio)
    return score < threshold, score


# ---------------------------------------------------------------------------
# 3. 밝기 통계
# ---------------------------------------------------------------------------
def brightness_stats(image: np.ndarray) -> dict[str, float]:
    """밝기 평균과 표준편차(cv2.meanStdDev)를 계산한다.

    mean 은 전체 밝기(너무 어두운지/밝은지), std 는 대비(평평한지)를 판단하는 데 쓴다.
    """
    mean, std = cv2.meanStdDev(to_gray(image))
    return {"mean": float(mean[0][0]), "std": float(std[0][0])}

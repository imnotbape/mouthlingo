"""2단계 전처리: 조명 보정(CLAHE 등), FFT 기반 흐림 감지."""
import numpy as np


def correct_lighting(frame: np.ndarray) -> np.ndarray:
    """조명 보정. TODO: LAB 공간 CLAHE 적용."""
    return frame


def blur_score(gray: np.ndarray) -> float:
    """FFT 고주파 성분으로 흐림 정도 계산. TODO: 구현."""
    return 0.0

"""4단계 판정: 소리별 입모양 채점, DTW로 시계열 비교."""
import numpy as np


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """두 특징 시계열 사이의 DTW 거리 (직접 구현)."""
    n, m = len(a), len(b)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = np.linalg.norm(np.atleast_1d(a[i - 1] - b[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m])


def score_sound(features, target) -> float:
    """목표 입모양과 비교해 0~100점 반환. TODO."""
    return 0.0

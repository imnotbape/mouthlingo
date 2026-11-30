"""5단계 출력: 화면 오버레이(입술 윤곽, 목표 입모양, FPS, 흐림 경고).

cv2.putText 는 한글을 못 그리므로 영상 위 글자는 영어/숫자만 쓰고,
한글 안내는 UI(Qt) 라벨에 표시한다.
"""
from __future__ import annotations

import cv2
import numpy as np

from mouthlingo.vision.analysis import (
    EYE_LEFT_OUTER, EYE_RIGHT_OUTER, INNER_LIP_CONTOUR, LOWER_LIP_INNER,
    LOWER_LIP_OUTER, MOUTH_LEFT, MOUTH_RIGHT, UPPER_LIP_INNER, UPPER_LIP_OUTER,
)

# 바깥 입술 윤곽 (61 → 윗입술 → 291 → 아랫입술)
OUTER_LIP_CONTOUR = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]

GREEN = (0, 220, 0)
YELLOW = (0, 220, 255)
RED = (0, 0, 255)
CYAN = (255, 220, 0)
MAGENTA = (255, 0, 255)

# 지금 내 입모양 = 초록 실선, 목표(가이드) 입모양 = 분홍 점선 + 옅은 채움. 한눈에 구분되게 색과 선 모양을 둘 다 다르게 한다.
LIVE_COLOR = GREEN
GUIDE_COLOR = MAGENTA


def draw_fps(frame, fps: float):
    """좌상단에 FPS 표시."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)
    return frame


def draw_lips(frame, landmarks: np.ndarray, color=LIVE_COLOR):
    """사용자 입술 바깥·안쪽 윤곽을 선으로 그린다."""
    pts = np.round(np.asarray(landmarks)[:, :2]).astype(np.int32)
    cv2.polylines(frame, [pts[OUTER_LIP_CONTOUR]], True, color, 2, cv2.LINE_AA)
    cv2.polylines(frame, [pts[INNER_LIP_CONTOUR]], True, color, 1, cv2.LINE_AA)
    return frame


def target_ellipse(landmarks: np.ndarray, target_mean, neutral_width: float):
    """목표 입모양을 바깥 입술 타원으로 근사한다.

    반환: (중심 (x, y), (가로 반지름, 세로 반지름), 기울기 각도[도])
    가로 = 목표 width × 무표정 입 폭(IOD 비율) × IOD 픽셀
    세로 = 목표 opening × 입 폭 + 현재 입술 두께
    """
    p = np.asarray(landmarks, dtype=np.float32)[:, :2]
    iod = float(np.linalg.norm(p[EYE_RIGHT_OUTER] - p[EYE_LEFT_OUTER]))
    opening, width = float(target_mean[0]), float(target_mean[1])
    w_px = width * neutral_width * iod
    lips = (np.linalg.norm(p[UPPER_LIP_OUTER] - p[UPPER_LIP_INNER])
            + np.linalg.norm(p[LOWER_LIP_OUTER] - p[LOWER_LIP_INNER]))
    h_px = opening * w_px + float(lips)
    center = (p[MOUTH_LEFT] + p[MOUTH_RIGHT]) / 2
    center[1] = (p[UPPER_LIP_OUTER][1] + p[LOWER_LIP_OUTER][1]) / 2
    d = p[MOUTH_RIGHT] - p[MOUTH_LEFT]
    angle = float(np.degrees(np.arctan2(d[1], d[0])))
    return (float(center[0]), float(center[1])), (w_px / 2, max(h_px / 2, 2.0)), angle


def draw_target(frame, landmarks: np.ndarray, target_mean, neutral_width: float,
                color=GUIDE_COLOR, fill_alpha: float = 0.18):
    """목표 입모양 타원을 옅게 채우고 굵은 점선으로 겹쳐 그린다."""
    (cx, cy), (ax, ay), ang = target_ellipse(landmarks, target_mean, neutral_width)
    center, axes = (int(cx), int(cy)), (int(ax), int(ay))
    if fill_alpha > 0:
        x0, y0 = max(center[0] - axes[0] - 2, 0), max(center[1] - axes[1] - 2, 0)
        x1 = min(center[0] + axes[0] + 3, frame.shape[1])
        y1 = min(center[1] + axes[1] + 3, frame.shape[0])
        if x1 > x0 and y1 > y0:
            roi = frame[y0:y1, x0:x1]
            layer = roi.copy()
            cv2.ellipse(layer, (center[0] - x0, center[1] - y0), axes, ang, 0, 360, color, -1, cv2.LINE_AA)
            cv2.addWeighted(layer, fill_alpha, roi, 1 - fill_alpha, 0, dst=roi)
    for start in range(0, 360, 20):  # 12도 그리고 8도 비우기 → 점선
        cv2.ellipse(frame, center, axes, ang, start, start + 12, color, 3, cv2.LINE_AA)
    return frame


def draw_legend(frame, show_guide: bool = True, show_live: bool = True):
    """왼쪽 아래에 색 범례 (GUIDE = 목표, YOU = 지금 내 입모양)."""
    h = frame.shape[0]
    rows = [(t, c, d) for t, c, d, on in (("GUIDE", GUIDE_COLOR, True, show_guide),
                                          ("YOU", LIVE_COLOR, False, show_live)) if on]
    for k, (text, color, dashed) in enumerate(reversed(rows)):
        y = h - 18 - 28 * k
        if dashed:
            for x in range(12, 44, 10):
                cv2.line(frame, (x, y), (x + 6, y), color, 3, cv2.LINE_AA)
        else:
            cv2.line(frame, (12, y), (44, y), color, 3, cv2.LINE_AA)
        cv2.putText(frame, text, (52, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(frame, text, (52, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return frame


def draw_status(frame, text: str, color=YELLOW, row: int = 1):
    """좌상단 FPS 아래에 짧은 영어 상태 문구."""
    cv2.putText(frame, text, (10, 30 + 32 * row),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame

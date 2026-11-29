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


def draw_fps(frame, fps: float):
    """좌상단에 FPS 표시."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)
    return frame


def draw_lips(frame, landmarks: np.ndarray, color=GREEN):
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
                color=CYAN):
    """목표 입모양 타원을 점선 느낌으로 겹쳐 그린다."""
    (cx, cy), (ax, ay), ang = target_ellipse(landmarks, target_mean, neutral_width)
    center, axes = (int(cx), int(cy)), (int(ax), int(ay))
    for start in range(0, 360, 20):  # 10도 그리고 10도 비우기 → 점선
        cv2.ellipse(frame, center, axes, ang, start, start + 10, color, 2, cv2.LINE_AA)
    return frame


def draw_status(frame, text: str, color=YELLOW, row: int = 1):
    """좌상단 FPS 아래에 짧은 영어 상태 문구."""
    cv2.putText(frame, text, (10, 30 + 32 * row),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame

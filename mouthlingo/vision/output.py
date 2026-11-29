"""5단계 출력: 화면 오버레이(랜드마크, 점수, FPS)."""
import cv2


def draw_fps(frame, fps: float):
    """좌상단에 FPS 표시."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame

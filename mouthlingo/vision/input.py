"""1단계 입력: 웹캠 프레임 획득."""
import cv2


class Camera:
    """OpenCV 웹캠 래퍼."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"웹캠 {index}번을 열 수 없습니다.")

    def read(self):
        """프레임 하나를 읽어 (성공 여부, BGR 이미지)를 반환."""
        return self.cap.read()

    def release(self):
        self.cap.release()

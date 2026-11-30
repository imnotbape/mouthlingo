"""1단계 입력: 웹캠 프레임 획득.

Windows 에서는 같은 카메라라도 백엔드에 따라 결과가 다르다.
DirectShow(CAP_DSHOW)로 열면 실제 영상 대신 '카메라 차단' 아이콘 화면만 오는 기기가 있어서
Media Foundation(CAP_MSMF)을 먼저 시도하고, 안 되면 DirectShow 로 넘어간다.
"""
import cv2

BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "any": cv2.CAP_ANY}
AUTO_ORDER = ("msmf", "dshow", "any")


def _first_frame(cap, tries: int = 10):
    """처음 몇 프레임은 비어 있거나 검을 수 있어 몇 번 읽어 본다."""
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
    return None


class Camera:
    """OpenCV 웹캠 래퍼. backend: auto | msmf | dshow | any"""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 backend: str = "auto"):
        names = AUTO_ORDER if backend == "auto" else (backend,)
        self.cap = None
        self.backend = None
        for name in names:
            cap = cv2.VideoCapture(index, BACKENDS[name])
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if _first_frame(cap) is None:
                cap.release()
                continue
            self.cap, self.backend = cap, name
            break
        if self.cap is None:
            raise RuntimeError(f"웹캠 {index}번을 열 수 없습니다.")

    def read(self):
        """프레임 하나를 읽어 (성공 여부, BGR 이미지)를 반환."""
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

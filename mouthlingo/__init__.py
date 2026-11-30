"""마우스링고(Mouthlingo): 웹캠 기반 발음 입모양 코치."""

__version__ = "0.1.0"

import os as _os

# Windows Media Foundation(MSMF) 웹캠은 하드웨어 변환이 켜져 있으면 여는 데 10초 넘게 걸리기도 한다.
# OpenCV 가 이 값을 처음 import 될 때 읽으므로, 어떤 모듈이 cv2 를 불러오기 전에 여기서 꺼 둔다.
_os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

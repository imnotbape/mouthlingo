"""3단계 분석: MediaPipe 입술 랜드마크 → 입모양 특징(벌림, 폭, 둥글기 등)."""


class LipAnalyzer:
    """face_landmarker.task 모델로 입술 랜드마크를 추출. TODO: 구현."""

    def __init__(self, model_path: str = "models/face_landmarker.task"):
        self.model_path = model_path

    def extract(self, frame):
        """프레임에서 입모양 특징 벡터 반환. TODO."""
        return None

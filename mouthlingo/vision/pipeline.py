"""1~5단계를 연결하는 파이프라인."""
from . import preprocess, output


class Pipeline:
    """프레임 한 장을 받아 처리 결과 프레임을 반환."""

    def __init__(self, config: dict):
        self.config = config

    def process(self, frame, fps: float = 0.0):
        frame = preprocess.correct_lighting(frame)
        # TODO: analysis → decision
        return output.draw_fps(frame, fps)

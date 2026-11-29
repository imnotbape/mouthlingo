"""마우스링고 실행 진입점: 웹캠을 열고 FPS와 함께 화면 표시 (q로 종료)."""
import time
from pathlib import Path

import cv2
import yaml

from mouthlingo.vision.input import Camera
from mouthlingo.vision.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent


def load_config(path: Path = ROOT / "configs" / "default.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()
    cam_cfg = cfg["camera"]
    cam = Camera(cam_cfg["index"], cam_cfg["width"], cam_cfg["height"])
    pipeline = Pipeline(cfg)

    prev, fps = time.perf_counter(), 0.0
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("프레임을 읽지 못했습니다.")
                break
            frame = cv2.flip(frame, 1)  # 거울 모드
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now
            cv2.imshow("Mouthlingo", pipeline.process(frame, fps))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

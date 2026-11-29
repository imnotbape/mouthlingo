"""마우스링고 실행 진입점: PySide6 데스크톱 앱을 연다.

    python main.py        앱 실행 (프로필 · 레슨 · 리포트 · 설정)
    python main.py --cv   예전 OpenCV 창으로 파이프라인만 확인 (q로 종료)
"""
import sys
import time

from mouthlingo.ui.context import load_config


def run_cv():
    import cv2

    from mouthlingo.vision.input import Camera
    from mouthlingo.vision.pipeline import Pipeline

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
            cv2.imshow("Mouthlingo", pipeline.process(frame, fps=fps).image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.release()
        pipeline.close()
        cv2.destroyAllWindows()


def main():
    if "--cv" in sys.argv:
        run_cv()
        return 0
    from mouthlingo.ui.main_window import run
    return run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())

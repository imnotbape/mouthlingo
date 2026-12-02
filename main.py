"""마우스링고 실행 진입점: PySide6 데스크톱 앱을 연다.

    python main.py        앱 실행 (프로필 · 레슨 · 리포트 · 설정)
    python main.py --dev  앱 + 개발 모드 슬라이더 창 (설정 화면에서도 켤 수 있음)
    python main.py --cv   예전 OpenCV 창으로 파이프라인만 확인 (q로 종료)
    python main.py --cv --dev   OpenCV 창 + 트랙바로 CLAHE·감마·흐림 기준 실시간 조정
                                (s: results/dev/dev_params.yaml 저장, q: 종료)
"""
import faulthandler
import sys
import time
from pathlib import Path

from mouthlingo.ui.context import load_config


def draw_dev_overlay(image, panel, res) -> None:
    """트랙바 값과 측정값(흐림 점수, 밝기, 입모양 특징)을 영상 오른쪽 위에 찍는다."""
    import cv2

    lines = panel.lines() + [f"blur={res.blur_score:.1f}", f"bright={res.brightness:.0f}"]
    if res.mouth is not None:
        m = res.mouth
        lines.append(f"open={m.opening:.2f} w={m.width:.2f} r={m.roundness:.2f} t={m.teeth:.2f}")
    x = max(10, image.shape[1] - 430)
    for k, text in enumerate(lines):
        cv2.putText(image, text, (x, 30 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(image, text, (x, 30 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def run_cv(dev: bool = False):
    import cv2

    from mouthlingo.vision import tuning
    from mouthlingo.vision.input import Camera
    from mouthlingo.vision.pipeline import Pipeline

    cfg = load_config()
    cam_cfg = cfg["camera"]
    cam = Camera(cam_cfg["index"], cam_cfg["width"], cam_cfg["height"],
                 cam_cfg.get("backend", "auto"))
    pipeline = Pipeline(cfg)
    panel = tuning.TrackbarPanel(pipeline) if dev else None
    prev, fps = time.perf_counter(), 0.0
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("프레임을 읽지 못했습니다.")
                break
            if cam_cfg.get("mirror", True):
                frame = cv2.flip(frame, 1)  # 셀카(거울) 모드
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now
            if panel is not None:
                panel.poll()
            res = pipeline.process(frame, fps=fps)
            if panel is not None:
                draw_dev_overlay(res.image, panel, res)
            cv2.imshow("Mouthlingo", res.image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and panel is not None:
                out = tuning.save_yaml(panel.values, Path(__file__).resolve().parent / "results" / "dev" / "dev_params.yaml")
                print(f"저장: {out}")
    finally:
        cam.release()
        pipeline.close()
        cv2.destroyAllWindows()


CRASH_LOG = Path(__file__).resolve().parent / "results" / "logs" / "crash.log"


def enable_crash_log(path: Path = CRASH_LOG):
    """네이티브 크래시(0xC0000409 등) 때 파이썬 위치를 crash.log(기본 results/logs/)에 남긴다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a", encoding="utf-8")
    f.write(f"{chr(10)}=== {time.strftime('%Y-%m-%d %H:%M:%S')} 실행 ==={chr(10)}")
    f.flush()
    faulthandler.enable(file=f, all_threads=True)
    return f


def main():
    _crash_log = enable_crash_log()  # noqa: F841  (파일을 열어 둔 채 유지)
    if "--cv" in sys.argv:
        run_cv(dev="--dev" in sys.argv)
        return 0
    from mouthlingo.ui.main_window import run
    return run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())

"""FPS 와 단계별 지연 측정.

프레임 한 장의 처리를 세 단계로 나눠 time.perf_counter 로 잰다.

    preprocess : 조명 보정 + FFT 흐림 점수 + 밝기 통계
    landmark   : MediaPipe FaceLandmarker 추론 (모델이 없으면 건너뜀)
    scoring    : 입모양 특징 + 치아 노출 감지 + 소리 채점(score_sound)

얼굴이 검출되지 않은 프레임은 채점 단계를 합성 랜드마크로 대신 돌려서
채점 지연은 항상 측정되게 한다 (face 열로 구분).
FPS = 1000 / (세 단계 합 평균) 이며, 카메라 입력일 때는 읽기(capture) 시간을 뺀 처리 FPS 와
읽기를 포함한 실측 FPS 를 모두 남긴다.

전처리 방식 (mode)
    full : 개선 전. 매 프레임 원본 해상도(1280×720)에 CLAHE 와 FFT 흐림 검사.
    fast : 개선 후 = 앱(vision.pipeline)과 같은 방식. 조명 보정은 설정값(기본 none),
           FFT 흐림 검사는 320×180 으로 줄인 흑백 영상에서 10 프레임마다, 밝기 통계도 줄인 영상에서.
           흐림 임계값(blur_threshold 10)은 원래 320×180 기준이라 판정은 앱과 같다.
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mouthlingo.vision import preprocess
from mouthlingo.vision.analysis import compute_lip_features, detect_teeth
from mouthlingo.vision.decision import MouthFeatures, load_targets, score_sound
from mouthlingo.vision.pipeline import BLUR_EVERY, BLUR_SIZE

from . import synth

MODES = ("fast", "full")
STAGES = ("preprocess", "landmark", "scoring")
PRE_SUBSTAGES = ("pre_lighting", "pre_blur_fft", "pre_stats")  # preprocess 안의 세부 시간
STAGE_LABELS = {"capture": "카메라 읽기", "preprocess": "전처리", "landmark": "랜드마크",
                "scoring": "특징·채점"}


# ---------------------------------------------------------------------------
# 프레임 공급원
# ---------------------------------------------------------------------------
def synthetic_frames(n: int, size: tuple[int, int] = (720, 1280), seed: int = 0) -> Iterator[np.ndarray]:
    """합성 장면 몇 장을 돌려 가며 n 프레임 (BGR). 장면 생성 시간은 측정에 들어가지 않는다."""
    h, w = size
    scenes = [synth.to_bgr(synth.apply_illumination(synth.textured_scene(h, w, seed + k)[0],
                                                    0.5, 3.0, k)) for k in range(4)]
    for i in range(n):
        yield scenes[i % len(scenes)]


def video_frames(path: str | Path, n: int) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {path}")
    try:
        for _ in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def image_frames(folder: str | Path, n: int) -> Iterator[np.ndarray]:
    files = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        raise RuntimeError(f"이미지가 없습니다: {folder}")
    imgs = [cv2.imread(str(p)) for p in files]
    for i in range(n):
        yield imgs[i % len(imgs)]


class CameraFrames:
    """카메라 읽기 시간도 재기 위해 (프레임, 읽기 ms) 를 내보낸다.

    앱과 똑같이 vision.input.Camera 로 연다 (backend auto: MSMF 먼저, 안 되면 DirectShow).
    mirror 면 앱처럼 좌우 반전한다.
    """

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 backend: str = "auto", mirror: bool = True):
        from mouthlingo.vision.input import Camera
        self.cam = Camera(index, width, height, backend)
        self.backend = self.cam.backend
        self.mirror = mirror

    def frames(self, n: int | None = None):
        """n 장 (None 이면 멈출 때까지) 읽는다."""
        try:
            k = 0
            while n is None or k < n:
                t0 = time.perf_counter()
                ok, frame = self.cam.read()
                ms = (time.perf_counter() - t0) * 1000
                if not ok or frame is None:
                    break
                k += 1
                yield (cv2.flip(frame, 1) if self.mirror else frame), ms
        finally:
            self.cam.release()


def is_blank(frame: np.ndarray) -> bool:
    """거의 검거나 한 가지 색뿐인 프레임 (카메라 차단·다른 앱이 사용 중일 때)."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return float(gray.mean()) < 8.0 or float(gray.std()) < 3.0


class BlankCameraError(RuntimeError):
    """카메라가 계속 빈 화면만 줄 때."""


# ---------------------------------------------------------------------------
# 측정
# ---------------------------------------------------------------------------
def to_mouth_features(lip, teeth_ratio: float) -> MouthFeatures:
    """analysis.LipFeatures → decision.MouthFeatures (채점 단계 시간 측정용 근사 변환)."""
    return MouthFeatures(
        opening=lip.opening,
        width=lip.width,
        roundness=lip.roundness,
        teeth=max(lip.teeth_lip_proximity, teeth_ratio),
    )


class LatencyProbe:
    """프레임 한 장을 단계별로 처리하며 시간을 잰다."""

    def __init__(self, landmarker=None, target_id: str = "ko:a", clip_limit: float = 2.0,
                 mode: str = "full", lighting: str = "none"):
        if mode not in MODES:
            raise ValueError(f"mode 는 {MODES} 중 하나: {mode}")
        self.landmarker = landmarker
        self.target = load_targets()[target_id]
        self.clip_limit = clip_limit
        self.mode = mode
        self.lighting = lighting  # fast 모드의 조명 보정 (앱 설정 preprocess.method)
        self._fallback = None
        self._ts = 0
        self._count = 0
        self._blur = 0.0

    def _preprocess(self, frame: np.ndarray, row: dict) -> np.ndarray:
        t0 = time.perf_counter()
        if self.mode == "full":
            corrected = preprocess.correct_lighting(frame, "clahe", clip_limit=self.clip_limit)
            ta = time.perf_counter()
            gray = preprocess.to_gray(corrected)
            row["blur_score"] = preprocess.blur_score(gray)
            tb = time.perf_counter()
            preprocess.brightness_stats(gray)
        else:
            corrected = (frame.copy() if self.lighting == "none" else
                         preprocess.correct_lighting(frame, self.lighting, clip_limit=self.clip_limit))
            ta = time.perf_counter()
            if self._count % BLUR_EVERY == 0:
                small = cv2.resize(preprocess.to_gray(corrected), BLUR_SIZE, interpolation=cv2.INTER_AREA)
                self._blur = preprocess.blur_score(small)
            self._count += 1
            row["blur_score"] = self._blur
            tb = time.perf_counter()
            preprocess.brightness_stats(cv2.resize(frame, BLUR_SIZE))
        t1 = time.perf_counter()
        row["preprocess"] = (t1 - t0) * 1000
        # 전처리 세부 (preprocess 에 포함된 값)
        row["pre_lighting"] = (ta - t0) * 1000
        row["pre_blur_fft"] = (tb - ta) * 1000
        row["pre_stats"] = (t1 - tb) * 1000
        return corrected

    def _fallback_landmarks(self, w: int, h: int) -> np.ndarray:
        if self._fallback is None or self._fallback[0] != (w, h):
            self._fallback = ((w, h), synth.synthetic_landmarks(w, h))
        return self._fallback[1]

    def process(self, frame: np.ndarray) -> dict:
        row: dict = {}
        h, w = frame.shape[:2]

        corrected = self._preprocess(frame, row)
        t1 = time.perf_counter()

        pts = None
        if self.landmarker is not None:
            self._ts += 33
            pts = self.landmarker.detect(corrected, self._ts)
            t2 = time.perf_counter()
            row["landmark"] = (t2 - t1) * 1000
        else:
            t2 = t1
            row["landmark"] = np.nan
        row["face"] = pts is not None

        use = pts if pts is not None else self._fallback_landmarks(w, h)
        t2 = time.perf_counter()
        lip = compute_lip_features(use)
        teeth = detect_teeth(corrected, use)
        res = score_sound(to_mouth_features(lip, teeth.ratio), self.target)
        row["scoring"] = (time.perf_counter() - t2) * 1000
        row["score"] = res.score
        return row


def run_latency(
    frames,
    landmarker=None,
    warmup: int = 5,
    source: str = "synthetic",
    limit: int | None = None,
    wait_face: float = 0.0,
    on_frame=None,
    blank_abort: int = 0,
    mode: str = "full",
    lighting: str = "none",
) -> pd.DataFrame:
    """frames: 프레임 iterator, 또는 (프레임, 읽기 ms) iterator (카메라).

    앞의 warmup 프레임(모델 초기화·캐시)은 결과에서 뺀다.
    limit: 잴 프레임 수 (얼굴 기다리는 프레임은 세지 않음). None 이면 frames 가 끝날 때까지.
    wait_face: 0 보다 크면 얼굴이 처음 잡힐 때까지(최대 그 초) 측정을 시작하지 않는다.
    on_frame(frame, row, info) -> bool: 미리보기용. False 를 돌려주면 멈춘다.
        이 함수가 쓴 시간은 실측 FPS(wall_ms)에서 뺀다.
    blank_abort: 처음부터 이만큼 연속으로 빈 화면이면 BlankCameraError.
    mode: "full"(개선 전) | "fast"(앱과 같은 방식), lighting: fast 모드의 조명 보정.
    """
    probe = LatencyProbe(landmarker, mode=mode, lighting=lighting)
    rows = []
    t_prev = None
    started = wait_face <= 0
    t_wait = time.perf_counter()
    blanks = 0
    seen_image = False
    for i, item in enumerate(frames):
        if isinstance(item, tuple):
            frame, cap_ms = item
        else:
            frame, cap_ms = item, np.nan
        if blank_abort:
            if is_blank(frame):
                blanks += 1
                if not seen_image and blanks >= blank_abort:
                    raise BlankCameraError(
                        f"카메라에서 빈(검은) 화면만 {blanks}장 왔어요. 앱이나 다른 카메라 프로그램을 닫고, "
                        "Windows 설정 › 개인 정보 › 카메라 허용과 렌즈 가림막을 확인하세요. "
                        "그래도 안 되면 --backend dshow 로 해 보세요.")
            else:
                seen_image = True
        row = probe.process(frame)
        if not started and (row["face"] or time.perf_counter() - t_wait >= wait_face):
            started = True
            if not row["face"]:
                print(f"[latency] {wait_face:.0f}초 동안 얼굴을 못 찾았어요. 그대로 잽니다.", flush=True)
        now = time.perf_counter()
        row["wall_ms"] = (now - t_prev) * 1000 if (t_prev is not None and started) else np.nan
        row.update({"frame": len(rows), "capture": cap_ms, "source": source,
                    "width": frame.shape[1], "height": frame.shape[0]})
        if started:
            rows.append(row)
        pause = 0.0
        if on_frame is not None:
            t_cb = time.perf_counter()
            info = {"measured": len(rows), "limit": limit, "waiting": not started,
                    "face_rate": float(np.mean([r["face"] for r in rows])) if rows else 0.0,
                    "blank": blank_abort and is_blank(frame)}
            keep = on_frame(frame, row, info)
            pause = time.perf_counter() - t_cb
            if keep is False:
                break
        t_prev = now + pause
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise RuntimeError("측정한 프레임이 없습니다.")
    df = pd.DataFrame(rows)
    df["total"] = df[list(STAGES)].fillna(0).sum(axis=1)
    return df[df.frame >= warmup].reset_index(drop=True)


def summarize_latency(df: pd.DataFrame) -> pd.DataFrame:
    """단계별 평균 · 중앙값 · p95 · 최대 (ms) 와 FPS."""
    rows = []
    for (src, w, h), d in df.groupby(["source", "width", "height"], sort=False):
        for st in ("capture",) + STAGES + PRE_SUBSTAGES + ("total",):
            v = d[st].dropna()
            if v.empty:
                continue
            rows.append({"source": src, "resolution": f"{w}x{h}", "stage": st,
                         "mean_ms": v.mean(), "median_ms": v.median(),
                         "p95_ms": v.quantile(0.95), "max_ms": v.max(),
                         "share": (v.mean() / d["total"].mean()
                                   if st in STAGES + PRE_SUBSTAGES else np.nan)})
        fps = 1000.0 / d["total"].mean()
        rows.append({"source": src, "resolution": f"{w}x{h}", "stage": "fps(처리)",
                     "mean_ms": fps, "median_ms": 1000.0 / d["total"].median(),
                     "p95_ms": 1000.0 / d["total"].quantile(0.95), "max_ms": np.nan,
                     "share": np.nan})
        wall = d["wall_ms"].dropna()
        if not wall.empty:
            rows.append({"source": src, "resolution": f"{w}x{h}", "stage": "fps(실측)",
                         "mean_ms": 1000.0 / wall.mean(), "median_ms": 1000.0 / wall.median(),
                         "p95_ms": 1000.0 / wall.quantile(0.95), "max_ms": np.nan,
                         "share": np.nan})
        rows.append({"source": src, "resolution": f"{w}x{h}", "stage": "face_rate",
                     "mean_ms": d["face"].mean(), "median_ms": np.nan, "p95_ms": np.nan,
                     "max_ms": np.nan, "share": np.nan})
    return pd.DataFrame(rows)


def load_landmarker(model_path: str | Path | None):
    """모델 파일이 있으면 FaceLandmarkerWrapper, 없으면 None (랜드마크 단계 생략)."""
    from mouthlingo.vision.analysis import FaceLandmarkerWrapper, ModelNotFoundError
    if model_path is None:
        return None
    try:
        return FaceLandmarkerWrapper(str(model_path))
    except (ModelNotFoundError, ImportError) as e:
        print(f"[latency] 랜드마크 단계 생략: {e}".splitlines()[0])
        return None

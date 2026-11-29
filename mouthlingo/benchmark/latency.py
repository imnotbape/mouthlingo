"""FPS 와 단계별 지연 측정.

프레임 한 장의 처리를 세 단계로 나눠 time.perf_counter 로 잰다.

    preprocess : 조명 보정(CLAHE) + FFT 흐림 점수 + 밝기 통계
    landmark   : MediaPipe FaceLandmarker 추론 (모델이 없으면 건너뜀)
    scoring    : 입모양 특징 + 치아 노출 감지 + 소리 채점(score_sound)

얼굴이 검출되지 않은 프레임은 채점 단계를 합성 랜드마크로 대신 돌려서
채점 지연은 항상 측정되게 한다 (face 열로 구분).
FPS = 1000 / (세 단계 합 평균) 이며, 카메라 입력일 때는 읽기(capture) 시간을 뺀 처리 FPS 와
읽기를 포함한 실측 FPS 를 모두 남긴다.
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

from . import synth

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
    """카메라 읽기 시간도 재기 위해 (프레임, 읽기 ms) 를 내보낸다."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        from mouthlingo.vision.input import Camera
        self.cam = Camera(index, width, height)

    def frames(self, n: int):
        try:
            for _ in range(n):
                t0 = time.perf_counter()
                ok, frame = self.cam.read()
                ms = (time.perf_counter() - t0) * 1000
                if not ok:
                    break
                yield cv2.flip(frame, 1), ms
        finally:
            self.cam.release()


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

    def __init__(self, landmarker=None, target_id: str = "ko:a", clip_limit: float = 2.0):
        self.landmarker = landmarker
        self.target = load_targets()[target_id]
        self.clip_limit = clip_limit
        self._fallback = None
        self._ts = 0

    def _fallback_landmarks(self, w: int, h: int) -> np.ndarray:
        if self._fallback is None or self._fallback[0] != (w, h):
            self._fallback = ((w, h), synth.synthetic_landmarks(w, h))
        return self._fallback[1]

    def process(self, frame: np.ndarray) -> dict:
        row: dict = {}
        h, w = frame.shape[:2]

        t0 = time.perf_counter()
        corrected = preprocess.correct_lighting(frame, "clahe", clip_limit=self.clip_limit)
        ta = time.perf_counter()
        gray = preprocess.to_gray(corrected)
        row["blur_score"] = preprocess.blur_score(gray)
        tb = time.perf_counter()
        preprocess.brightness_stats(gray)
        t1 = time.perf_counter()
        row["preprocess"] = (t1 - t0) * 1000
        # 전처리 세부 (preprocess 에 포함된 값)
        row["pre_lighting"] = (ta - t0) * 1000
        row["pre_blur_fft"] = (tb - ta) * 1000
        row["pre_stats"] = (t1 - tb) * 1000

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
) -> pd.DataFrame:
    """frames: 프레임 iterator, 또는 (프레임, 읽기 ms) iterator (카메라).

    앞의 warmup 프레임(모델 초기화·캐시)은 결과에서 뺀다.
    """
    probe = LatencyProbe(landmarker)
    rows = []
    t_prev = None
    for i, item in enumerate(frames):
        if isinstance(item, tuple):
            frame, cap_ms = item
        else:
            frame, cap_ms = item, np.nan
        row = probe.process(frame)
        now = time.perf_counter()
        row["wall_ms"] = (now - t_prev) * 1000 if t_prev is not None else np.nan
        t_prev = now
        row.update({"frame": i, "capture": cap_ms, "source": source,
                    "width": frame.shape[1], "height": frame.shape[0]})
        rows.append(row)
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

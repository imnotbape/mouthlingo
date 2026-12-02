"""정면 발음 레슨 영상 → 프레임별 입모양 특징 CSV + 소리별 요약(평균·표준편차).

사용 예
    python scripts/extract_video_features.py lesson.mp4 lesson_segments.csv
    python scripts/extract_video_features.py lesson.mp4 seg.json --lighting global --name lesson01

구간 주석(annotation) 형식
    CSV  : start,end,language,sound   (헤더 필수, 초 단위)
           0.0,1.2,ko,a
           1.5,2.4,ko,o
    JSON : [{"start": 0.0, "end": 1.2, "language": "ko", "sound": "a"}, ...]
           또는 {"segments": [...]}
    language 대신 lang 도 된다. sound 가 이미 "ko:a" 처럼 ':' 를 포함하면 그대로 쓴다.
    sound 가 neutral / rest 인 구간은 무표정 기준 입 폭(width 정규화 기준)으로만 쓰고
    요약에는 넣지 않는다.

처리 순서 (프레임마다)
    1. preprocess.correct_lighting  : 조명 보정 (기본 CLAHE)
    2. preprocess.blur_score        : FFT 선명도 점수, 밝기 통계
    3. analysis.LipAnalyzer.extract : MediaPipe 랜드마크 → LipFeatures (+치아 노출)
    4. decision 규약 특징으로 변환  : [opening, width, roundness, teeth]

결과 (results/video/ 아래, git 에 올리지 않음)
    <name>_frames.csv   : 프레임별 숫자 특징
    <name>_summary.csv  : 소리별 프레임 수 · 평균 · 표준편차
    <name>_summary.json : 같은 내용 (update_targets.py 입력)

영상 프레임이나 이미지는 저장하지 않는다. 숫자만 남긴다.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mouthlingo.vision import analysis as A  # noqa: E402
from mouthlingo.vision import preprocess as P  # noqa: E402
from mouthlingo.vision.features import TEETH_FULL  # noqa: E402

# decision.py 의 특징 순서와 같아야 한다 (data/targets.json "features")
TARGET_FEATURES = ("opening", "width", "roundness", "teeth")
NEUTRAL_SOUNDS = {"neutral", "rest"}

# MediaPipe 바깥 입술 윤곽 (61 → 윗입술 → 291 → 아랫입술)
OUTER_LIP_CONTOUR = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]

RAW_KEYS = (
    "opening", "width", "roundness", "outer_opening", "lower_lip_thickness",
    "upper_lip_thickness", "teeth_lip_proximity", "teeth_ratio", "face_size",
)


# ---------------------------------------------------------------------------
# 구간 주석
# ---------------------------------------------------------------------------
@dataclass
class Segment:
    start: float
    end: float
    sound_id: str   # "ko:a" 형식, 또는 "neutral"

    @property
    def is_neutral(self) -> bool:
        return self.sound_id in NEUTRAL_SOUNDS


def _make_segment(d: dict) -> Segment:
    try:
        start, end = float(d["start"]), float(d["end"])
        sound = str(d["sound"]).strip()
    except KeyError as e:
        raise ValueError(f"구간 주석에 {e} 항목이 없습니다: {d}") from None
    if end <= start:
        raise ValueError(f"end 가 start 보다 커야 합니다: {d}")
    lang = str(d.get("language") or d.get("lang") or "").strip()
    if sound.lower() in NEUTRAL_SOUNDS:
        sid = sound.lower()
    elif ":" in sound:
        sid = sound
    elif lang:
        sid = f"{lang}:{sound}"
    else:
        raise ValueError(f"language 가 없습니다 (또는 sound 를 'ko:a' 형식으로): {d}")
    return Segment(start, end, sid)


def load_segments(path: str | Path) -> list[Segment]:
    """CSV 또는 JSON 구간 주석을 읽어 시작 시간 순으로 반환."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc["segments"] if isinstance(doc, dict) else doc
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]
    segs = sorted((_make_segment(r) for r in rows), key=lambda s: s.start)
    for a, b in zip(segs, segs[1:]):
        if b.start < a.end:
            raise ValueError(f"구간이 겹칩니다: {a} / {b}")
    return segs


def segment_at(segments: list[Segment], t: float) -> Segment | None:
    for s in segments:
        if s.start <= t < s.end:
            return s
    return None


# ---------------------------------------------------------------------------
# analysis 특징 → decision 규약 특징
# ---------------------------------------------------------------------------
def polygon_circularity(poly: np.ndarray) -> float:
    """다각형 원형도 4πA/P² (0~1). 원이면 1."""
    poly = np.asarray(poly, dtype=np.float64)[:, :2]
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perim = float(np.linalg.norm(poly - np.roll(poly, -1, axis=0), axis=1).sum())
    if perim <= 0:
        return 0.0
    return float(np.clip(4 * np.pi * area / perim ** 2, 0.0, 1.0))


def outer_lip_circularity(landmarks: np.ndarray) -> float:
    return polygon_circularity(np.asarray(landmarks)[OUTER_LIP_CONTOUR])


def to_target_features(raw: dict, neutral_width: float) -> dict:
    """LipFeatures(IOD 정규화) → decision.py 규약 [opening, width, roundness, teeth].

    앱(vision.features.to_mouth_features)과 같은 식을 써서, 영상에서 뽑은 값을
    그대로 targets.json 수정안에 쓸 수 있게 한다.
    opening   : 안쪽 입술 세로 간격 / 입 폭
    width     : 입 폭 / 무표정 기준 입 폭
    roundness : 입 안쪽 세로 / 안쪽 가로 (0~1로 자름)
    teeth     : max(치아 노출 비율 / TEETH_FULL, 윗니-아랫입술 근접도), 0~1
    바깥 윤곽 원형도(circularity)는 프레임 CSV 에 참고용으로만 남긴다.
    """
    w = max(raw["width"], 1e-6)
    teeth = max(raw["teeth_ratio"] / TEETH_FULL, raw["teeth_lip_proximity"])
    return {
        "opening": raw["opening"] / w,
        "width": raw["width"] / max(neutral_width, 1e-6),
        "roundness": float(np.clip(raw["roundness"], 0.0, 1.0)),
        "teeth": float(np.clip(teeth, 0.0, 1.0)),
    }


# ---------------------------------------------------------------------------
# 영상 처리
# ---------------------------------------------------------------------------
def process_video(
    video_path: str | Path,
    segments: list[Segment],
    analyzer,
    lighting: str = "clahe",
    blur_threshold: float = P.DEFAULT_BLUR_THRESHOLD,
    stride: int = 1,
    neutral_width: float | None = None,
) -> tuple[list[dict], float]:
    """영상을 프레임 단위로 처리해 (프레임 행 목록, 사용한 무표정 입 폭)을 반환.

    analyzer 는 extract(frame, timestamp_ms) -> LipFeatures | None 과
    last_landmarks 속성을 가진 객체 (보통 analysis.LipAnalyzer).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    rows: list[dict] = []
    idx = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % max(stride, 1):
                continue
            t = idx / fps
            seg = segment_at(segments, t)
            frame = P.correct_lighting(frame, method=lighting)
            gray = P.to_gray(frame)
            blur = P.blur_score(gray)
            bright = P.brightness_stats(gray)
            feats = analyzer.extract(frame, int(round(t * 1000)))

            row = {
                "frame": idx,
                "time_s": round(t, 4),
                "sound": seg.sound_id if seg else "",
                "face": int(feats is not None),
                "blur_score": blur,
                "blurry": int(blur < blur_threshold),
                "brightness_mean": bright["mean"],
                "brightness_std": bright["std"],
            }
            if feats is not None:
                raw = feats.to_dict()
                row.update({f"raw_{k}": raw[k] for k in RAW_KEYS})
                row["circularity"] = outer_lip_circularity(analyzer.last_landmarks)
            rows.append(row)
            # 프레임은 여기서 버려진다 (저장하지 않음)
    finally:
        cap.release()

    if neutral_width is None:
        neutral_width = estimate_neutral_width(rows)
    for row in rows:
        if row["face"]:
            raw = {k: row[f"raw_{k}"] for k in RAW_KEYS}
            row.update(to_target_features(raw, neutral_width))
    return rows, neutral_width


def estimate_neutral_width(rows: list[dict]) -> float:
    """무표정 기준 입 폭(IOD 정규화). neutral/rest 구간 → 주석 없는 구간 → 전체 순으로 중앙값."""
    face = [r for r in rows if r["face"]]
    for pick in (
        lambda r: r["sound"] in NEUTRAL_SOUNDS,
        lambda r: r["sound"] == "",
        lambda r: True,
    ):
        widths = [r["raw_width"] for r in face if pick(r)]
        if widths:
            return float(np.median(widths))
    return 1.0


def summarize(rows: list[dict], include_blurry: bool = False) -> dict[str, dict]:
    """소리별 요약 {sound_id: {n_frames, mean[4], std[4]}}. 얼굴 없음·흐린 프레임 제외."""
    groups: dict[str, list[list[float]]] = {}
    for r in rows:
        sid = r["sound"]
        if not sid or sid in NEUTRAL_SOUNDS or not r["face"]:
            continue
        if r["blurry"] and not include_blurry:
            continue
        groups.setdefault(sid, []).append([r[k] for k in TARGET_FEATURES])
    out = {}
    for sid, vals in groups.items():
        arr = np.asarray(vals, dtype=float)
        out[sid] = {
            "n_frames": int(len(arr)),
            "mean": [round(float(v), 4) for v in arr.mean(axis=0)],
            "std": [round(float(v), 4) for v in arr.std(axis=0)],
        }
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# 저장
# ---------------------------------------------------------------------------
FRAME_COLUMNS = (
    ["frame", "time_s", "sound", "face", "blur_score", "blurry",
     "brightness_mean", "brightness_std"]
    + list(TARGET_FEATURES)
    + ["circularity"]
    + [f"raw_{k}" for k in RAW_KEYS]
)


def write_frames_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FRAME_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def write_summary(summary: dict, meta: dict, csv_path: Path, json_path: Path) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sound", "n_frames"]
                   + [f"{k}_mean" for k in TARGET_FEATURES]
                   + [f"{k}_std" for k in TARGET_FEATURES])
        for sid, s in summary.items():
            w.writerow([sid, s["n_frames"], *s["mean"], *s["std"]])
    doc = {"features": list(TARGET_FEATURES), **meta, "sounds": summary}
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def run(
    video: str | Path,
    annotation: str | Path,
    out_dir: str | Path = ROOT / "results" / "video",
    name: str | None = None,
    analyzer=None,
    model_path: str = A.DEFAULT_MODEL_PATH,
    lighting: str = "clahe",
    blur_threshold: float = P.DEFAULT_BLUR_THRESHOLD,
    stride: int = 1,
    neutral_width: float | None = None,
    include_blurry: bool = False,
) -> dict[str, Path]:
    """전체 실행. 만든 파일 경로 {frames, summary_csv, summary_json} 반환."""
    video = Path(video)
    segments = load_segments(annotation)
    own = analyzer is None
    if own:
        analyzer = A.LipAnalyzer(model_path=str(model_path))
    try:
        rows, nw = process_video(video, segments, analyzer, lighting, blur_threshold,
                                 stride, neutral_width)
    finally:
        if own:
            analyzer.close()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or video.stem
    paths = {
        "frames": out_dir / f"{name}_frames.csv",
        "summary_csv": out_dir / f"{name}_summary.csv",
        "summary_json": out_dir / f"{name}_summary.json",
    }
    summary = summarize(rows, include_blurry)
    meta = {
        "source_video": video.name,
        "lighting": lighting,
        "neutral_width": round(nw, 4),
        "frames_total": len(rows),
        "frames_with_face": sum(r["face"] for r in rows),
        "frames_blurry": sum(r["blurry"] for r in rows),
    }
    write_frames_csv(rows, paths["frames"])
    write_summary(summary, meta, paths["summary_csv"], paths["summary_json"])
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="레슨 영상에서 소리별 입모양 특징 추출")
    ap.add_argument("video", help="정면 발음 레슨 영상 파일")
    ap.add_argument("annotation", help="구간 주석 CSV/JSON (start,end,language,sound)")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "video"))
    ap.add_argument("--name", help="결과 파일 이름 앞부분 (기본: 영상 파일 이름)")
    ap.add_argument("--model", default=str(ROOT / A.DEFAULT_MODEL_PATH))
    ap.add_argument("--lighting", choices=["clahe", "global", "none"], default="clahe")
    ap.add_argument("--blur-threshold", type=float, default=P.DEFAULT_BLUR_THRESHOLD)
    ap.add_argument("--stride", type=int, default=1, help="N 프레임마다 하나씩 처리")
    ap.add_argument("--neutral-width", type=float,
                    help="무표정 입 폭(눈 사이 거리 대비). 없으면 영상에서 추정")
    ap.add_argument("--include-blurry", action="store_true", help="흐린 프레임도 요약에 포함")
    args = ap.parse_args(argv)

    paths = run(args.video, args.annotation, args.out_dir, args.name,
                model_path=args.model, lighting=args.lighting,
                blur_threshold=args.blur_threshold, stride=args.stride,
                neutral_width=args.neutral_width, include_blurry=args.include_blurry)
    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    print(f"프레임 {summary['frames_total']}장, 얼굴 {summary['frames_with_face']}장, "
          f"흐림 {summary['frames_blurry']}장")
    for sid, s in summary["sounds"].items():
        print(f"  {sid:8s} n={s['n_frames']:4d} mean={s['mean']} std={s['std']}")
    for p in paths.values():
        print(f"저장: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

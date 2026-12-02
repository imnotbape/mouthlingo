"""scripts/extract_video_features.py · scripts/update_targets.py 테스트.

테스트 안에서 짧은 합성 영상을 만들고, 랜드마크는 가짜 검출기로 넣는다
(카메라·모델 파일 불필요). 영상 프레임은 tmp_path 에만 생기고 결과에는 숫자만 남는다.
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from mouthlingo.vision import analysis as A
from tests.test_analysis import make_landmarks

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclass 가 모듈을 찾을 수 있게
    spec.loader.exec_module(mod)
    return mod


EV = _load("extract_video_features")
UT = _load("update_targets")

FPS = 30
W, H = 320, 240


# ---------------------------------------------------------------- 합성 데이터
def lips(open_px, width_px):
    """입 중심 (160, 150), 눈 사이 100px. 바깥 입술 윤곽도 타원으로 채운다."""
    pts = make_landmarks(open_px=open_px, width_px=width_px, inner_width_px=width_px * 0.8,
                         iod=100, cx=160, cy=150)
    n = len(EV.OUTER_LIP_CONTOUR)
    a, b = width_px / 2, open_px / 2 + 10
    for k, idx in enumerate(EV.OUTER_LIP_CONTOUR):
        th = np.pi + 2 * np.pi * k / n
        pts[idx, :2] = (160 + a * np.cos(th), 150 + b * np.sin(th))
    return pts


# 시간(초) → 입모양 (open_px, width_px). None 은 얼굴 없음
def shape_at(t):
    if t < 0.5:
        return 6, 50          # 무표정
    if t < 1.5:
        return 40, 50         # 아: 크게 벌림
    if t < 2.0:
        return 6, 65          # 이: 옆으로
    if t < 2.5:
        return None           # 얼굴 놓침
    return 6, 50


class FakeLandmarker:
    def detect(self, frame, timestamp_ms):
        s = shape_at(timestamp_ms / 1000.0)
        return None if s is None else lips(*s)

    def close(self):
        pass


def make_video(path, seconds=3.0):
    """질감 있는 합성 영상 (흐림 판정에 걸리지 않게 무작위 패턴 + 이동하는 사각형)."""
    rng = np.random.default_rng(0)
    base = rng.integers(60, 200, (H, W, 3), dtype=np.uint8)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    assert vw.isOpened()
    for i in range(int(seconds * FPS)):
        f = base.copy()
        cv2.rectangle(f, (10 + i, 10), (40 + i, 40), (255, 255, 255), -1)
        vw.write(f)
    vw.release()
    return path


SEGMENTS_CSV = "start,end,language,sound\n0.0,0.5,,neutral\n0.5,1.5,ko,a\n1.5,2.5,ko,i\n"


@pytest.fixture
def video_and_ann(tmp_path):
    v = make_video(tmp_path / "lesson.avi")
    ann = tmp_path / "seg.csv"
    ann.write_text(SEGMENTS_CSV, encoding="utf-8")
    return v, ann


def analyzer():
    return A.LipAnalyzer(landmarker=FakeLandmarker())


# ---------------------------------------------------------------- 구간 주석
def test_load_segments_csv_and_json(tmp_path):
    c = tmp_path / "s.csv"
    c.write_text(SEGMENTS_CSV, encoding="utf-8")
    j = tmp_path / "s.json"
    j.write_text(json.dumps({"segments": [
        {"start": 0.5, "end": 1.5, "lang": "ko", "sound": "a"},
        {"start": 0.0, "end": 0.5, "sound": "Neutral"},
        {"start": 1.5, "end": 2.5, "sound": "ko:i"},
    ]}), encoding="utf-8")
    for p in (c, j):
        segs = EV.load_segments(p)
        assert [s.sound_id for s in segs] == ["neutral", "ko:a", "ko:i"]
    assert EV.segment_at(segs, 1.0).sound_id == "ko:a"
    assert EV.segment_at(segs, 2.5) is None


@pytest.mark.parametrize("bad", [
    "start,end,language,sound\n1,0,ko,a\n",            # end < start
    "start,end,language,sound\n0,1,,a\n",              # language 없음
    "start,end,language,sound\n0,1,ko,a\n0.5,2,ko,o\n",  # 겹침
])
def test_load_segments_rejects_bad(tmp_path, bad):
    p = tmp_path / "bad.csv"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        EV.load_segments(p)


# ---------------------------------------------------------------- 특징 변환
def test_circularity():
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    circle = np.c_[np.cos(th), np.sin(th)]
    flat = np.c_[5 * np.cos(th), 0.5 * np.sin(th)]
    assert EV.polygon_circularity(circle) == pytest.approx(1.0, abs=0.01)
    assert EV.polygon_circularity(flat) < 0.5


def test_to_target_features():
    raw = {"width": 0.5, "opening": 0.2, "roundness": 0.6, "teeth_ratio": 0.1,
           "teeth_lip_proximity": 0.7}
    f = EV.to_target_features(raw, neutral_width=0.4)
    assert f == pytest.approx({"opening": 0.4, "width": 1.25, "roundness": 0.6, "teeth": 0.7})
    # 치아 비율은 앱처럼 TEETH_FULL(0.5)로 나눈다: 0.4 / 0.5 = 0.8 > 근접도 0.1
    raw.update(teeth_ratio=0.4, teeth_lip_proximity=0.1, roundness=1.4)
    f = EV.to_target_features(raw, neutral_width=0.4)
    assert f["teeth"] == pytest.approx(0.8)
    assert f["roundness"] == 1.0                                  # 0~1 로 자름


def test_target_features_match_app():
    """같은 LipFeatures 면 앱(vision.features)과 똑같은 값이 나와야 한다."""
    from mouthlingo.vision.features import to_mouth_features
    lip = A.LipFeatures(opening=0.12, width=0.55, roundness=0.4, outer_opening=0.3,
                        lip_gap=0.1, lower_lip_thickness=0.1, upper_lip_thickness=0.1,
                        teeth_lip_proximity=0.35, teeth_ratio=0.3, face_size=1.0)
    f = EV.to_target_features(lip.to_dict(), neutral_width=0.5)
    m = to_mouth_features(lip, neutral_width=0.5)
    assert [f[k] for k in EV.TARGET_FEATURES] == pytest.approx(
        [m.opening, m.width, m.roundness, m.teeth])


# ---------------------------------------------------------------- 전체 실행
def test_run_on_synthetic_video(video_and_ann, tmp_path):
    v, ann = video_and_ann
    out = tmp_path / "results"
    paths = EV.run(v, ann, out_dir=out, name="t", analyzer=analyzer())

    # 숫자 파일만 생긴다 (이미지 없음)
    assert sorted(p.name for p in out.iterdir()) == ["t_frames.csv", "t_summary.csv", "t_summary.json"]

    with paths["frames"].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 90
    lost = [r for r in rows if 2.0 <= float(r["time_s"]) < 2.5]
    assert lost and all(r["face"] == "0" and r["opening"] == "" for r in lost)
    assert all(r["blurry"] == "0" for r in rows)

    doc = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert doc["features"] == ["opening", "width", "roundness", "teeth"]
    assert doc["neutral_width"] == pytest.approx(0.5, abs=1e-3)   # 50px / 100px
    assert set(doc["sounds"]) == {"ko:a", "ko:i"}                 # neutral 은 요약 제외

    a, i = doc["sounds"]["ko:a"], doc["sounds"]["ko:i"]
    assert a["n_frames"] == 30
    assert i["n_frames"] == 15                                    # 얼굴 놓친 15장 제외
    assert a["mean"][0] == pytest.approx(40 / 50, abs=1e-3)       # opening = 벌림 / 폭
    assert a["mean"][1] == pytest.approx(1.0, abs=1e-3)
    assert i["mean"][1] == pytest.approx(65 / 50, abs=1e-3)       # width = 폭 / 무표정 폭
    assert a["mean"][2] > i["mean"][2]                            # 아가 더 둥글다
    assert a["std"] == pytest.approx([0, 0, 0, 0], abs=1e-3)      # 구간 안에서 일정


def test_neutral_width_override(video_and_ann, tmp_path):
    v, ann = video_and_ann
    paths = EV.run(v, ann, out_dir=tmp_path, name="t", analyzer=analyzer(), neutral_width=1.0)
    doc = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert doc["sounds"]["ko:a"]["mean"][1] == pytest.approx(0.5, abs=1e-3)


def test_real_model_on_faceless_video(video_and_ann, tmp_path):
    """실제 MediaPipe 모델이 있으면: 얼굴 없는 영상에서도 죽지 않고 face=0 만 기록."""
    model = ROOT / A.DEFAULT_MODEL_PATH
    if not model.is_file():
        pytest.skip("models/face_landmarker.task 없음")
    pytest.importorskip("mediapipe")
    v, ann = video_and_ann
    paths = EV.run(v, ann, out_dir=tmp_path, name="real", model_path=str(model), stride=10)
    doc = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert doc["frames_total"] == 9
    assert doc["frames_with_face"] == 0
    assert doc["sounds"] == {}


# ---------------------------------------------------------------- update_targets
def _summary(tmp_path, name, sounds):
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({"features": list(UT.FEATURES), "sounds": sounds}), encoding="utf-8")
    return p


TARGETS = {
    "features": ["opening", "width", "roundness", "teeth"],
    "sounds": {"ko:a": {"lang": "ko", "label": "아", "mean": [0.75, 1.0, 0.65, 0.2],
                        "tol": [0.12, 0.1, 0.15, 0.2], "key": ["opening"], "note": ""}},
}


def test_load_summaries_pools(tmp_path):
    a = _summary(tmp_path, "a", {"ko:a": {"n_frames": 10, "mean": [1, 1, 1, 0], "std": [0, 0, 0, 0]}})
    b = _summary(tmp_path, "b", {"ko:a": {"n_frames": 30, "mean": [3, 1, 1, 0], "std": [0, 0, 0, 0]}})
    s = UT.load_summaries([a, b])["ko:a"]
    assert s["n_frames"] == 40
    assert s["mean"][0] == pytest.approx(2.5)
    assert s["std"][0] == pytest.approx(np.sqrt(0.75))  # 두 평균의 흩어짐


def test_propose_blends_and_keeps_input():
    summ = {"ko:a": {"n_frames": 30, "mean": np.array([0.85, 1.0, 0.65, 0.2]),
                     "std": np.array([0.02, 0.05, 0.1, 0.0])},
            "ko:x": {"n_frames": 2, "mean": np.zeros(4), "std": np.zeros(4)},
            "ja:a": {"n_frames": 20, "mean": np.ones(4), "std": np.zeros(4)}}
    original = json.dumps(TARGETS)
    new, changes = UT.propose(TARGETS, summ, k=2.0, min_tol=0.05, prior_frames=30)
    assert json.dumps(TARGETS) == original                     # 입력은 그대로
    a = new["sounds"]["ko:a"]
    assert a["mean"][0] == pytest.approx(0.80)                 # w = 0.5
    assert a["tol"][0] == pytest.approx((0.12 + 0.05) / 2)     # 2σ=0.04 → min_tol 0.05
    assert a["key"] == ["opening"]                             # 다른 항목 유지
    status = {c["sound"]: c["status"] for c in changes}
    assert status == {"ko:a": "update", "ko:x": "skip", "ja:a": "skip"}

    new2, _ = UT.propose(TARGETS, summ, prior_frames=0, add_new=True)
    assert new2["sounds"]["ko:a"]["mean"][0] == pytest.approx(0.85)
    assert new2["sounds"]["ja:a"]["mean"] == [1.0] * 4
    assert new2["sounds"]["ja:a"]["lang"] == "ja"


def test_update_targets_cli_never_overwrites(tmp_path, capsys):
    t = tmp_path / "targets.json"
    t.write_text(json.dumps(TARGETS, ensure_ascii=False), encoding="utf-8")
    before = t.read_text(encoding="utf-8")
    s = _summary(tmp_path, "s", {"ko:a": {"n_frames": 30, "mean": [0.85, 1, 0.65, 0.2],
                                          "std": [0.02, 0.05, 0.1, 0]}})
    out = tmp_path / "proposed.json"
    assert UT.main([str(s), "--targets", str(t), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "--- " in printed and "+++ " in printed               # diff 출력
    assert t.read_text(encoding="utf-8") == before              # 원본 그대로
    assert json.loads(out.read_text(encoding="utf-8"))["sounds"]["ko:a"]["mean"][0] == 0.8

    assert UT.main([str(s), "--targets", str(t), "--out", str(t)]) == 2
    assert t.read_text(encoding="utf-8") == before


def test_pipeline_to_targets(video_and_ann, tmp_path):
    """영상 → 요약 → 수정안 까지 한 번에."""
    v, ann = video_and_ann
    paths = EV.run(v, ann, out_dir=tmp_path, name="t", analyzer=analyzer())
    t = tmp_path / "targets.json"
    t.write_text(json.dumps(TARGETS, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "proposed.json"
    assert UT.main([str(paths["summary_json"]), "--targets", str(t), "--out", str(out),
                    "--prior-frames", "0"]) == 0
    new = json.loads(out.read_text(encoding="utf-8"))
    assert new["sounds"]["ko:a"]["mean"][0] == pytest.approx(0.8, abs=1e-3)
    assert "ko:i" not in new["sounds"]

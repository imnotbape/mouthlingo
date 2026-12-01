"""vision/analysis.py 테스트 — 합성 랜드마크 사용 (카메라·모델 불필요)."""
import numpy as np
import pytest

from mouthlingo.vision import analysis as A


def make_landmarks(open_px=20.0, width_px=100.0, inner_width_px=80.0,
                   upper_t=10.0, lower_t=12.0, iod=200.0, cx=320.0, cy=300.0,
                   scale=1.0):
    """입 중심 (cx, cy) 기준 합성 랜드마크 (478, 3)."""
    s = scale
    pts = np.zeros((A.NUM_LANDMARKS, 3), np.float32)
    pts[:, 0], pts[:, 1] = cx, cy
    pts[A.EYE_LEFT_OUTER, :2] = (cx - iod * s / 2, cy - 120 * s)
    pts[A.EYE_RIGHT_OUTER, :2] = (cx + iod * s / 2, cy - 120 * s)
    pts[A.FACE_LEFT_EDGE, :2] = (cx - iod * s * 0.8, cy - 60 * s)   # 정면 얼굴
    pts[A.FACE_RIGHT_EDGE, :2] = (cx + iod * s * 0.8, cy - 60 * s)
    pts[A.NOSE_TIP, :2] = (cx, cy - 60 * s)
    pts[A.MOUTH_LEFT, :2] = (cx - width_px * s / 2, cy)
    pts[A.MOUTH_RIGHT, :2] = (cx + width_px * s / 2, cy)
    pts[A.INNER_LEFT, :2] = (cx - inner_width_px * s / 2, cy)
    pts[A.INNER_RIGHT, :2] = (cx + inner_width_px * s / 2, cy)
    up_in, lo_in = cy - open_px * s / 2, cy + open_px * s / 2
    pts[A.UPPER_LIP_INNER, :2] = (cx, up_in)
    pts[A.LOWER_LIP_INNER, :2] = (cx, lo_in)
    pts[A.UPPER_LIP_OUTER, :2] = (cx, up_in - upper_t * s)
    pts[A.LOWER_LIP_OUTER, :2] = (cx, lo_in + lower_t * s)
    # 입 안쪽 윤곽: 안쪽 입꼬리와 위/아래 중앙을 지나는 타원
    n = len(A.INNER_LIP_CONTOUR)
    a, b = inner_width_px * s / 2, open_px * s / 2
    for k, idx in enumerate(A.INNER_LIP_CONTOUR):
        th = np.pi + 2 * np.pi * k / n   # 78(왼쪽)부터 위쪽을 지나 시계방향
        pts[idx, :2] = (cx + a * np.cos(th), cy + b * np.sin(th))
    pts[A.UPPER_LIP_INNER, :2] = (cx, up_in)
    pts[A.LOWER_LIP_INNER, :2] = (cx, lo_in)
    return pts


# --- 특징 -----------------------------------------------------------------
def test_features_normalized_by_iod():
    f = A.compute_lip_features(make_landmarks())
    assert f.opening == pytest.approx(20 / 200)
    assert f.width == pytest.approx(100 / 200)
    assert f.roundness == pytest.approx(20 / 80)
    assert f.face_size == pytest.approx(200)


def test_features_scale_invariant():
    f1 = A.compute_lip_features(make_landmarks(scale=1.0))
    f2 = A.compute_lip_features(make_landmarks(scale=2.5))
    np.testing.assert_allclose(f1.vector(), f2.vector(), rtol=1e-5)


def test_roundness_o_vs_i():
    o = A.compute_lip_features(make_landmarks(open_px=40, width_px=60, inner_width_px=45))
    i = A.compute_lip_features(make_landmarks(open_px=8, width_px=130, inner_width_px=110))
    assert o.roundness > i.roundness
    assert i.width > o.width


def test_teeth_lip_proximity_fv():
    fv = A.compute_lip_features(make_landmarks(open_px=2, lower_t=4, upper_t=10))
    ah = A.compute_lip_features(make_landmarks(open_px=60, lower_t=12, upper_t=10))
    assert fv.teeth_lip_proximity > 0.5
    assert ah.teeth_lip_proximity == pytest.approx(0.0)
    assert 0.0 <= fv.teeth_lip_proximity <= 1.0


def test_invalid_landmarks():
    with pytest.raises(ValueError):
        A.compute_lip_features(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        A.compute_lip_features(np.zeros((478, 3)))  # IOD = 0


# --- 치아 노출 --------------------------------------------------------------
def _mouth_frame(pts, teeth_rows=0):
    """어두운 붉은 입 안 + 위쪽 teeth_rows 줄은 흰색 치아."""
    frame = np.full((480, 640, 3), (150, 170, 200), np.uint8)  # 피부색 배경
    mask = A.inner_mouth_mask(frame.shape, pts)
    frame[mask > 0] = (40, 30, 120)  # 어두운 붉은 구강
    if teeth_rows:
        top = int(pts[A.UPPER_LIP_INNER, 1])
        band = np.zeros_like(mask)
        band[top:top + teeth_rows] = 255
        frame[(mask > 0) & (band > 0)] = (235, 240, 245)
    return frame


def test_teeth_detected_when_visible():
    pts = make_landmarks(open_px=40, inner_width_px=120)
    r = A.detect_teeth(_mouth_frame(pts, teeth_rows=15), pts)
    assert r.mouth_area > 0
    assert 0.2 < r.ratio < 0.7
    assert r.upper_ratio > r.ratio  # 윗니라서 위쪽 절반에 몰림
    assert r.mask.shape == (r.roi_box[3], r.roi_box[2])


def test_no_teeth_dark_mouth():
    pts = make_landmarks(open_px=40, inner_width_px=120)
    r = A.detect_teeth(_mouth_frame(pts), pts)
    assert r.ratio == pytest.approx(0.0)


def test_closed_mouth_returns_zero():
    pts = make_landmarks(open_px=0.5)
    r = A.detect_teeth(_mouth_frame(pts), pts)
    assert r.ratio == 0.0


# --- 시계열 버퍼 ------------------------------------------------------------
def test_buffer_series_and_resample():
    buf = A.FeatureBuffer(maxlen=5)
    for k in range(7):
        buf.append(k * 0.1, {"opening": float(k), "width": 1.0})
    assert len(buf) == 5
    np.testing.assert_allclose(buf.series("opening"), [2, 3, 4, 5, 6])
    t, v = buf.resample("opening", rate_hz=20)
    assert t[0] == pytest.approx(0.2) and len(t) == 9
    np.testing.assert_allclose(v, np.linspace(2, 6, 9))
    with pytest.raises(ValueError):
        buf.append(0.0, {"opening": 0.0, "width": 0.0})


def test_buffer_fft_finds_rhythm():
    buf = A.FeatureBuffer(maxlen=400)
    for k in range(300):
        t = k / 30
        buf.append(t, {"opening": 0.1 + 0.05 * np.sin(2 * np.pi * 3 * t)})
    _, v = buf.resample("opening", 30)
    spec = np.abs(np.fft.rfft(v - v.mean()))
    freqs = np.fft.rfftfreq(len(v), 1 / 30)
    assert freqs[np.argmax(spec)] == pytest.approx(3.0, abs=0.1)


# --- 래퍼 / 분석기 ----------------------------------------------------------
def test_missing_model_clear_error(tmp_path):
    with pytest.raises(A.ModelNotFoundError, match="face_landmarker"):
        A.FaceLandmarkerWrapper(str(tmp_path / "face_landmarker.task"))


class FakeLandmarker:
    def __init__(self, pts):
        self.pts = pts

    def detect(self, frame, ts):
        return self.pts


def test_analyzer_with_fake_landmarker():
    pts = make_landmarks(open_px=40, inner_width_px=120)
    an = A.LipAnalyzer(landmarker=FakeLandmarker(pts))
    frame = _mouth_frame(pts, teeth_rows=15)
    f = an.extract(frame, 0)
    an.extract(frame, 33)
    assert f is not None and f.teeth_ratio > 0.2
    assert len(an.buffer) == 2
    assert an.buffer.matrix().shape == (2, len(A.FEATURE_KEYS))

    none = A.LipAnalyzer(landmarker=FakeLandmarker(None))
    assert none.extract(frame, 0) is None


def test_head_yaw_offset_flags_turned_face():
    pts = make_landmarks()
    assert A.head_yaw_offset(pts) == pytest.approx(0.0, abs=1e-6) and A.is_frontal(pts)
    turned = pts.copy()
    turned[A.NOSE_TIP, 0] += 0.3 * (turned[A.FACE_RIGHT_EDGE, 0] - turned[A.FACE_LEFT_EDGE, 0])
    assert not A.is_frontal(turned)


def test_pipeline_drops_turned_face():
    from mouthlingo.vision.pipeline import Pipeline
    pts = make_landmarks(open_px=40, inner_width_px=120)
    pts[A.NOSE_TIP, 0] = pts[A.FACE_RIGHT_EDGE, 0]  # 옆얼굴
    p = Pipeline({}, analyzer=A.LipAnalyzer(landmarker=FakeLandmarker(pts)))
    res = p.process(_mouth_frame(pts, teeth_rows=15), timestamp_ms=0)
    assert res.face_turned and res.lip is None and res.mouth is None

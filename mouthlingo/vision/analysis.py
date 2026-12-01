"""3단계 분석: MediaPipe 입술 랜드마크 → 입모양 특징(벌림, 폭, 둥글기 등).

구성
    1. FaceLandmarkerWrapper : MediaPipe Tasks FaceLandmarker(VIDEO 모드) 래퍼
    2. compute_lip_features  : 랜드마크(478점) → 얼굴 크기로 정규화한 입모양 특징
    3. detect_teeth          : 입 안쪽 ROI → 밝기 임계값 + 모폴로지 → 치아 노출 비율
    4. FeatureBuffer         : 특징 시계열 버퍼 (이후 FFT 리듬 분석용)
    5. LipAnalyzer           : 위 기능을 묶어 프레임 한 장 → LipFeatures 반환

랜드마크와 특징 계산은 numpy/OpenCV만 사용하므로 카메라나 모델 없이도
합성 랜드마크로 테스트할 수 있다. mediapipe는 래퍼를 실제로 쓸 때만 import 한다.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh 랜드마크 인덱스 (478점 모델 기준)
# ---------------------------------------------------------------------------
MOUTH_LEFT = 61          # 바깥 입꼬리 (영상 기준 왼쪽)
MOUTH_RIGHT = 291        # 바깥 입꼬리 (영상 기준 오른쪽)
UPPER_LIP_OUTER = 0      # 윗입술 바깥 중앙
LOWER_LIP_OUTER = 17     # 아랫입술 바깥 중앙
UPPER_LIP_INNER = 13     # 윗입술 안쪽 중앙
LOWER_LIP_INNER = 14     # 아랫입술 안쪽 중앙
INNER_LEFT = 78          # 안쪽 입꼬리
INNER_RIGHT = 308
EYE_LEFT_OUTER = 33      # 눈 바깥 꼬리. 두 점 사이 거리(IOD)를 얼굴 크기 기준으로 쓴다
EYE_RIGHT_OUTER = 263

# 입 안쪽 윤곽(입술 안쪽 경계) — 치아 노출 ROI 다각형
INNER_LIP_CONTOUR = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]

NUM_LANDMARKS = 478
DEFAULT_MODEL_PATH = "models/face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


# ---------------------------------------------------------------------------
# 1. FaceLandmarker 래퍼
# ---------------------------------------------------------------------------
class ModelNotFoundError(FileNotFoundError):
    """face_landmarker.task 모델 파일이 없을 때 발생."""


class FaceLandmarkerWrapper:
    """MediaPipe Tasks FaceLandmarker를 VIDEO 모드로 감싼 클래스.

    detect(frame_bgr, timestamp_ms) 는 픽셀 좌표 (478, 3) 배열을 반환하고,
    얼굴이 없으면 None 을 반환한다. z 는 MediaPipe 정규화 값 × 영상 폭.
    """

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, num_faces: int = 1):
        if not os.path.isfile(model_path):
            raise ModelNotFoundError(
                f"FaceLandmarker 모델 파일이 없습니다: {model_path}\n"
                f"아래 주소에서 내려받아 {model_path} 에 저장하세요 "
                f"(models/*.task 는 git에 올리지 않음).\n{MODEL_URL}"
            )
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as e:  # pragma: no cover - 환경 의존
            raise ImportError(
                "mediapipe 가 설치되어 있지 않습니다. pip install mediapipe"
            ) from e

        self._mp = mp
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=num_faces,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        """BGR 프레임에서 첫 번째 얼굴의 랜드마크(픽셀 좌표)를 반환."""
        # VIDEO 모드는 이전 프레임 결과로 추적하므로 타임스탬프가 계속 커져야 한다
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = timestamp_ms

        # OpenCV 는 BGR, MediaPipe 는 RGB 순서라 바꿔서 넣는다
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        pts = np.array(
            [(lm.x * w, lm.y * h, lm.z * w) for lm in result.face_landmarks[0]],
            dtype=np.float32,
        )
        return pts

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


NOSE_TIP = 1
FACE_LEFT_EDGE = 234    # 화면 왼쪽 광대 끝
FACE_RIGHT_EDGE = 454   # 화면 오른쪽 광대 끝
MAX_YAW_OFFSET = 0.15   # 코끝이 얼굴 가운데에서 얼굴 폭의 15% 넘게 벗어나면 고개를 돌린 것으로 본다 (약 25~30도)


def head_yaw_offset(landmarks: np.ndarray) -> float:
    """고개 좌우 회전 정도: 코끝이 양 광대 끝의 가운데에서 얼마나 벗어났는지 (얼굴 폭 비율, 정면 ≈ 0).

    고개를 옆으로 돌리면 입술 랜드마크가 볼 쪽으로 무너져서 입모양 특징을 믿을 수 없다.
    """
    p = np.asarray(landmarks, dtype=np.float32)
    left, right, nose = p[FACE_LEFT_EDGE, 0], p[FACE_RIGHT_EDGE, 0], p[NOSE_TIP, 0]
    span = abs(right - left)
    if span < 1e-6:
        return 1.0
    return float(abs(nose - (left + right) / 2) / span)


def is_frontal(landmarks: np.ndarray, max_offset: float = MAX_YAW_OFFSET) -> bool:
    return head_yaw_offset(landmarks) <= max_offset


# ---------------------------------------------------------------------------
# 2. 입모양 특징
# ---------------------------------------------------------------------------
@dataclass
class LipFeatures:
    """한 프레임의 입모양 특징. 거리 값은 모두 IOD(눈 바깥 꼬리 사이 거리)로 나눈 값.

    opening       : 입 벌림 (윗입술 안쪽 ↔ 아랫입술 안쪽 세로 거리)
    width         : 입 폭 (바깥 입꼬리 사이 거리)
    roundness     : 둥글기 = 입 안쪽 세로 / 안쪽 가로 (오·우 처럼 둥글면 커짐)
    outer_opening : 바깥 입술 세로 거리 (입술 두께 포함)
    lip_gap       : 윗입술 안쪽 ↔ 아랫입술 안쪽 간격 (opening 과 같은 값, 근접도 계산용)
    lower_lip_thickness : 아랫입술 두께 (안쪽 ↔ 바깥 중앙)
    upper_lip_thickness : 윗입술 두께
    teeth_lip_proximity : 윗니-아랫입술 근접도 근사 (0~1, 클수록 f/v 입모양에 가까움)
    teeth_ratio   : 입 안쪽 ROI 중 치아로 판정된 비율 (detect_teeth 결과, 없으면 0)
    face_size     : 정규화 기준 IOD (픽셀)
    """

    opening: float
    width: float
    roundness: float
    outer_opening: float
    lip_gap: float
    lower_lip_thickness: float
    upper_lip_thickness: float
    teeth_lip_proximity: float
    teeth_ratio: float = 0.0
    face_size: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def vector(self, keys: tuple[str, ...] | None = None) -> np.ndarray:
        """채점·DTW 용 특징 벡터."""
        keys = keys or FEATURE_KEYS
        d = self.to_dict()
        return np.array([d[k] for k in keys], dtype=np.float32)


FEATURE_KEYS = (
    "opening", "width", "roundness", "teeth_lip_proximity", "teeth_ratio",
)


def _dist(pts: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(pts[i, :2] - pts[j, :2]))


def compute_lip_features(
    landmarks: np.ndarray,
    gap_ref: float = 0.08,
    eps: float = 1e-6,
) -> LipFeatures:
    """랜드마크 (N≥468, 2 또는 3) 픽셀 좌표 → LipFeatures.

    IOD(눈 바깥 꼬리 사이 거리)로 나눠서 카메라와 멀든 가깝든 같은 값이 나오게 한다.
    거리는 2D 유클리드 거리라서 고개를 옆으로 갸웃해도(roll) 크게 변하지 않는다.

    teeth_lip_proximity (윗니-아랫입술 근접도 근사)
        치아 랜드마크가 없으므로 다음 두 단서를 곱해 근사한다.
        ① 입술 간격이 작다  : 1 - clip(lip_gap / gap_ref, 0, 1)
        ② 아랫입술이 말려 들어가 얇아 보인다 : clip(1 - 아랫/윗입술 두께비 / 2, 0, 1)
        f/v 는 아랫입술을 윗니에 대면서 아랫입술이 안으로 말려 얇아지는 점을 이용.
        최종 판정은 detect_teeth 의 치아 노출 비율과 함께 쓴다.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 468 or pts.shape[1] < 2:
        raise ValueError(f"랜드마크 배열 모양이 잘못되었습니다: {pts.shape}")

    iod = _dist(pts, EYE_LEFT_OUTER, EYE_RIGHT_OUTER)
    if iod < eps:
        raise ValueError("눈 사이 거리가 0 입니다 (랜드마크 오류).")

    width_px = _dist(pts, MOUTH_LEFT, MOUTH_RIGHT)
    inner_width_px = _dist(pts, INNER_LEFT, INNER_RIGHT)
    opening_px = _dist(pts, UPPER_LIP_INNER, LOWER_LIP_INNER)
    outer_open_px = _dist(pts, UPPER_LIP_OUTER, LOWER_LIP_OUTER)
    lower_thick_px = _dist(pts, LOWER_LIP_INNER, LOWER_LIP_OUTER)
    upper_thick_px = _dist(pts, UPPER_LIP_OUTER, UPPER_LIP_INNER)

    opening = opening_px / iod
    width = width_px / iod
    roundness = opening_px / max(inner_width_px, eps)
    lower_t = lower_thick_px / iod
    upper_t = upper_thick_px / iod

    gap_term = 1.0 - float(np.clip(opening / gap_ref, 0.0, 1.0))
    thick_ratio = lower_t / max(upper_t, eps)
    tuck_term = float(np.clip(1.0 - thick_ratio / 2.0, 0.0, 1.0))
    proximity = gap_term * tuck_term

    return LipFeatures(
        opening=opening,
        width=width,
        roundness=roundness,
        outer_opening=outer_open_px / iod,
        lip_gap=opening,
        lower_lip_thickness=lower_t,
        upper_lip_thickness=upper_t,
        teeth_lip_proximity=proximity,
        face_size=iod,
    )


# ---------------------------------------------------------------------------
# 3. 치아 노출 감지 (7장 회선/모폴로지 응용)
# ---------------------------------------------------------------------------
@dataclass
class TeethResult:
    """치아 노출 감지 결과.

    ratio      : 입 안쪽 영역 중 치아 픽셀 비율 (0~1)
    upper_ratio: 입 안쪽 위쪽 절반에서의 치아 비율 (윗니 노출, f/v/th 판정용)
    mouth_area : 입 안쪽 다각형 픽셀 수
    mask       : ROI 크기의 치아 마스크 (uint8, 0/255)
    roi_box    : (x, y, w, h) 원본 프레임에서 ROI 위치
    """

    ratio: float
    upper_ratio: float
    mouth_area: int
    mask: np.ndarray = field(repr=False)
    roi_box: tuple[int, int, int, int] = (0, 0, 0, 0)


def inner_mouth_mask(shape: tuple[int, int], landmarks: np.ndarray) -> np.ndarray:
    """프레임 크기(h, w)의 입 안쪽 다각형 마스크 (uint8, 0/255)."""
    h, w = shape[:2]
    poly = np.asarray(landmarks, dtype=np.float32)[INNER_LIP_CONTOUR, :2]
    poly = np.round(poly).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask


def detect_teeth(
    frame_bgr: np.ndarray,
    landmarks: np.ndarray,
    v_thresh: int | None = None,
    s_max: int = 90,
    kernel_size: int = 3,
    min_mouth_area: int = 30,
) -> TeethResult:
    """입 안쪽 ROI에서 밝고 채도가 낮은 픽셀(치아)을 찾아 노출 비율을 계산.

    치아는 희고(밝고 채도 낮음) 입술·혀는 붉고 어둡다는 색 차이를 이용한다.

    처리 순서
        ① 입 안쪽 랜드마크 다각형으로 마스크 → bounding box 로 ROI 자르기
        ② HSV 변환. 치아 = 밝기(V) 높고 채도(S) 낮음 (입술·혀·구강은 붉고 어두움)
        ③ v_thresh 가 None 이면 입 안 V 값에 Otsu 이진화로 자동 임계값
        ④ 열림(open: 침식→팽창)으로 작은 점 잡음 제거 → 닫힘(close: 팽창→침식)으로 치아 사이 틈 메우기
        ⑤ 치아 픽셀 수 / 입 안쪽 픽셀 수
    """
    h, w = frame_bgr.shape[:2]
    full_mask = inner_mouth_mask((h, w), landmarks)
    x, y, bw, bh = cv2.boundingRect(full_mask)
    empty = TeethResult(0.0, 0.0, 0, np.zeros((max(bh, 1), max(bw, 1)), np.uint8),
                        (x, y, bw, bh))
    if bw == 0 or bh == 0:
        return empty

    mouth = full_mask[y:y + bh, x:x + bw]
    area = int(cv2.countNonZero(mouth))
    if area < min_mouth_area:  # 입을 다물었거나 너무 작음
        empty.mouth_area = area
        return empty

    roi = frame_bgr[y:y + bh, x:x + bw]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]

    if v_thresh is None:
        vals = v[mouth > 0].reshape(-1, 1)
        otsu, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # 입 안이 균일(치아 없음)하면 Otsu 가 낮게 잡히므로 하한을 둔다
        v_thresh = max(int(otsu), 120)

    bright = (v >= v_thresh) & (s <= s_max) & (mouth > 0)
    teeth = bright.astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    teeth = cv2.morphologyEx(teeth, cv2.MORPH_OPEN, k)
    teeth = cv2.morphologyEx(teeth, cv2.MORPH_CLOSE, k)
    teeth = cv2.bitwise_and(teeth, mouth)

    ratio = cv2.countNonZero(teeth) / area

    # 윗니: 입 안쪽 세로 중앙선 위쪽
    mid = int(round((landmarks[UPPER_LIP_INNER][1] + landmarks[LOWER_LIP_INNER][1]) / 2 - y))
    mid = int(np.clip(mid, 0, bh))
    upper_area = cv2.countNonZero(mouth[:mid])
    upper_ratio = cv2.countNonZero(teeth[:mid]) / upper_area if upper_area else 0.0

    return TeethResult(float(ratio), float(upper_ratio), area, teeth, (x, y, bw, bh))


# ---------------------------------------------------------------------------
# 4. 특징 시계열 버퍼 (9장 FFT 리듬 분석 준비)
# ---------------------------------------------------------------------------
class FeatureBuffer:
    """(timestamp, 특징) 을 최근 maxlen 개까지 저장하는 링 버퍼.

    웹캠 FPS 가 일정하지 않으므로 FFT 전에 resample() 로 등간격 샘플을 만든다.
    """

    def __init__(self, maxlen: int = 300):
        self.maxlen = maxlen
        self._t: deque[float] = deque(maxlen=maxlen)
        self._f: deque[dict] = deque(maxlen=maxlen)

    def __len__(self) -> int:
        return len(self._t)

    def append(self, timestamp_s: float, features: LipFeatures | dict) -> None:
        if self._t and timestamp_s <= self._t[-1]:
            raise ValueError("timestamp 는 증가해야 합니다.")
        d = features.to_dict() if isinstance(features, LipFeatures) else dict(features)
        self._t.append(float(timestamp_s))
        self._f.append(d)

    def clear(self) -> None:
        self._t.clear()
        self._f.clear()

    def timestamps(self) -> np.ndarray:
        return np.array(self._t, dtype=np.float64)

    def series(self, key: str) -> np.ndarray:
        """특정 특징의 시계열 (원래 샘플 간격)."""
        return np.array([f[key] for f in self._f], dtype=np.float64)

    def matrix(self, keys: tuple[str, ...] = FEATURE_KEYS) -> np.ndarray:
        """(T, len(keys)) 특징 행렬 — DTW 입력용."""
        return np.array([[f[k] for k in keys] for f in self._f], dtype=np.float64)

    def resample(self, key: str, rate_hz: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
        """선형 보간으로 등간격 샘플 생성. (t_uniform, values) 반환."""
        t = self.timestamps()
        if len(t) < 2:
            return t, self.series(key)
        tu = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate_hz)
        return tu, np.interp(tu, t, self.series(key))


# ---------------------------------------------------------------------------
# 5. 묶음 분석기
# ---------------------------------------------------------------------------
class LipAnalyzer:
    """프레임 → 랜드마크 → 입모양 특징 + 치아 노출. 결과는 버퍼에도 쌓인다."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH,
                 buffer_len: int = 300, landmarker=None):
        self.model_path = model_path
        # landmarker 를 주입하면(테스트 등) 모델 파일 없이도 동작
        self.landmarker = landmarker or FaceLandmarkerWrapper(model_path)
        self.buffer = FeatureBuffer(buffer_len)
        self.last_landmarks: np.ndarray | None = None
        self.last_teeth: TeethResult | None = None

    def extract(self, frame: np.ndarray, timestamp_ms: int) -> LipFeatures | None:
        """프레임에서 입모양 특징 반환. 얼굴이 없으면 None."""
        pts = self.landmarker.detect(frame, timestamp_ms)
        self.last_landmarks = pts
        if pts is None:
            self.last_teeth = None
            return None
        feats = compute_lip_features(pts)
        self.last_teeth = detect_teeth(frame, pts)
        feats.teeth_ratio = self.last_teeth.ratio
        try:
            self.buffer.append(timestamp_ms / 1000.0, feats)
        except ValueError:
            pass  # 같은 타임스탬프 중복 프레임은 버퍼에 넣지 않음
        return feats

    def close(self) -> None:
        if hasattr(self.landmarker, "close"):
            self.landmarker.close()

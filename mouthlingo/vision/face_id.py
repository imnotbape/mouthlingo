"""얼굴 등록 · 얼굴 로그인 (OpenCV LBPH 얼굴 인식).

수업 예제 opencv_camera_lab/05_face_recognition 의 흐름을 앱에 맞게 옮긴 것.
    05a 얼굴 촬영  → FaceCapture: 정면 얼굴을 잘라 프로필마다 30장 저장
    05b 학습       → FaceStore.train(): cv2.face.LBPHFaceRecognizer (radius 1, neighbors 8, grid 8x8)
    05c 인식       → FaceLogin: 최근 12프레임 중 8번 이상 같은 프로필로 나오면 로그인 (다수결)

예제와 다른 점
    - 얼굴 위치는 Haar 대신 이미 돌리고 있는 MediaPipe 얼굴 랜드마크의 외곽 상자로 자른다
      (입모양 분석과 같은 얼굴을 쓰고, 고개를 돌린 프레임은 빼기 쉽다).
    - 라벨은 프로필(DB 사용자) id. 학습 모델·사진은 이 PC 의 cache/faces 에만 저장한다.
    - 거리(confidence)가 임계값(기본 75)보다 크거나 얼굴이 없으면 이름으로 고르게 한다.

개인정보: 얼굴 사진은 외부(Gemini 등)로 보내지 않는다. 설정 화면에서 프로필마다 지울 수 있다.
한계: LBPH 는 사진·화면 속 얼굴이나 닮은 사람에게 속을 수 있다 (생체 감지 없음).
    그래서 편의용 프로필 선택이지, 보안 로그인이 아니다.
"""
from __future__ import annotations

import json
import logging
import shutil
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

FACE_SIZE = (200, 200)      # 예제와 같은 크기 (가로, 세로)
LBPH_PARAMS = dict(radius=1, neighbors=8, grid_x=8, grid_y=8)
DEFAULT_THRESHOLD = 75.0    # LBPH 거리. 작을수록 비슷함. 이보다 크면 "모르는 얼굴"
DEFAULT_SAMPLES = 30        # 프로필마다 찍는 얼굴 수
MARGIN = 0.10               # 랜드마크 상자를 위아래·좌우로 넓히는 비율


def has_lbph() -> bool:
    """opencv-contrib-python 이 깔려 있어 cv2.face 를 쓸 수 있는지."""
    return hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create")


def crop_face(frame_bgr: np.ndarray, landmarks: np.ndarray, margin: float = MARGIN) -> np.ndarray | None:
    """랜드마크 외곽 상자로 얼굴을 잘라 흑백 + 히스토그램 평활화 + 200x200 으로 맞춘다.

    평활화로 조명 밝기 차이를 줄여야 LBPH 가 같은 사람을 같은 얼굴로 본다.
    """
    if landmarks is None or len(landmarks) == 0:
        return None
    h, w = frame_bgr.shape[:2]
    x0, y0 = np.min(landmarks[:, :2], axis=0)
    x1, y1 = np.max(landmarks[:, :2], axis=0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    x1, y1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    roi = frame_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    gray = cv2.resize(gray, FACE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(gray)


class FaceStore:
    """프로필별 얼굴 사진과 LBPH 모델을 폴더 하나에 둔다.

        <root>/<user_id>/000.png ...   얼굴 사진 (200x200 흑백)
        <root>/lbph.yml                학습한 모델
        <root>/labels.json             모델에 들어간 프로필 id 목록
    """

    def __init__(self, root: Path | str, threshold: float = DEFAULT_THRESHOLD):
        self.root = Path(root)
        self.threshold = float(threshold)
        self._model = None
        self._labels: list[int] = []

    @property
    def model_path(self) -> Path:
        return self.root / "lbph.yml"

    def _user_dir(self, user_id: int) -> Path:
        return self.root / str(int(user_id))

    # ---------------- 사진
    def count(self, user_id: int) -> int:
        d = self._user_dir(user_id)
        return len(list(d.glob("*.png"))) if d.exists() else 0

    def registered_users(self) -> list[int]:
        if not self.root.exists():
            return []
        return sorted(int(d.name) for d in self.root.iterdir()
                      if d.is_dir() and d.name.isdigit() and any(d.glob("*.png")))

    def save_samples(self, user_id: int, faces: list[np.ndarray]) -> int:
        """이 프로필의 예전 사진을 지우고 새로 저장한 뒤 다시 학습한다."""
        d = self._user_dir(user_id)
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        for k, face in enumerate(faces):
            ok, buf = cv2.imencode(".png", face)  # 한글 경로에서도 되도록 imwrite 대신
            if ok:
                (d / f"{k:03d}.png").write_bytes(buf.tobytes())
        self.train()
        return self.count(user_id)

    def delete(self, user_id: int) -> None:
        """이 프로필의 얼굴 사진을 지우고 남은 사람들로 다시 학습한다."""
        d = self._user_dir(user_id)
        if d.exists():
            shutil.rmtree(d)
        self.train()

    def _load_faces(self) -> tuple[list[np.ndarray], list[int]]:
        faces, labels = [], []
        for uid in self.registered_users():
            for p in sorted(self._user_dir(uid).glob("*.png")):
                img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    faces.append(cv2.resize(img, FACE_SIZE))
                    labels.append(uid)
        return faces, labels

    # ---------------- 학습 · 인식
    def train(self) -> bool:
        """저장된 사진으로 LBPH 모델을 만든다. 사진이 없으면 모델 파일도 지운다."""
        faces, labels = self._load_faces()
        self._model, self._labels = None, []
        if not faces:
            self.model_path.unlink(missing_ok=True)
            (self.root / "labels.json").unlink(missing_ok=True)
            return False
        if not has_lbph():
            log.warning("cv2.face 가 없어 얼굴 인식을 못 해요 (opencv-contrib-python 필요)")
            return False
        model = cv2.face.LBPHFaceRecognizer_create(**LBPH_PARAMS)
        model.train(faces, np.array(labels, dtype=np.int32))
        self._model, self._labels = model, sorted(set(labels))
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            model.write(str(self.model_path))
            (self.root / "labels.json").write_text(json.dumps(self._labels), encoding="utf-8")
        except (OSError, cv2.error) as e:  # 모델 파일은 캐시일 뿐: 다음에 사진으로 다시 학습
            log.warning("얼굴 모델 저장 실패: %s", e)
        return True

    def load(self) -> bool:
        """모델 파일을 읽는다. 없거나 망가졌으면 사진으로 다시 학습."""
        if self._model is not None:
            return True
        if not has_lbph():
            return False
        labels_path = self.root / "labels.json"
        if self.model_path.exists() and labels_path.exists():
            try:
                model = cv2.face.LBPHFaceRecognizer_create(**LBPH_PARAMS)
                model.read(str(self.model_path))
                labels = [int(x) for x in json.loads(labels_path.read_text(encoding="utf-8"))]
                if labels == self.registered_users():
                    self._model, self._labels = model, labels
                    return True
            except (OSError, ValueError, cv2.error) as e:
                log.warning("얼굴 모델을 읽지 못해 다시 학습: %s", e)
        return self.train()

    @property
    def ready(self) -> bool:
        return bool(self.registered_users()) and self.load()

    def predict(self, face: np.ndarray) -> tuple[int | None, float]:
        """(프로필 id 또는 None, LBPH 거리). 거리가 임계값보다 크면 None."""
        if face is None or not self.load():
            return None, float("inf")
        label, dist = self._model.predict(face)
        if dist > self.threshold or int(label) not in self._labels:
            return None, float(dist)
        return int(label), float(dist)


# ---------------------------------------------------------------- 05a 촬영
class FaceCapture:
    """정면 얼굴을 interval 초마다 한 장씩 n 장 모은다."""

    def __init__(self, n: int = DEFAULT_SAMPLES, interval: float = 0.15):
        self.n, self.interval = int(n), float(interval)
        self.faces: list[np.ndarray] = []
        self._last = -1e9

    @property
    def done(self) -> bool:
        return len(self.faces) >= self.n

    @property
    def progress(self) -> float:
        return min(1.0, len(self.faces) / max(self.n, 1))

    def feed(self, face: np.ndarray | None, now: float) -> bool:
        """한 장을 저장했으면 True."""
        if face is None or self.done or now - self._last < self.interval:
            return False
        self.faces.append(face.copy())
        self._last = now
        return True


# ---------------------------------------------------------------- 05c 인식
@dataclass
class LoginResult:
    user_id: int | None       # None 이면 못 알아봄 → 이름으로 고르기
    distance: float = float("inf")
    reason: str = ""          # "ok" | "unknown" | "no_face"


class FaceLogin:
    """프레임마다 인식해서 최근 window 개 중 need 개 이상이 같은 프로필이면 로그인.

    timeout 초 안에 정해지지 않으면 실패 (모르는 얼굴이거나 얼굴이 안 보임).
    한 프레임만 보고 정하면 표정·조명에 흔들려서 다수결로 정한다.
    """

    def __init__(self, store: FaceStore, need: int = 8, window: int = 12, timeout: float = 8.0):
        self.store = store
        self.need, self.timeout = int(need), float(timeout)
        self.recent: deque[int | None] = deque(maxlen=int(window))
        self.distances: dict[int, list[float]] = {}
        self.seen_face = False
        self.start: float | None = None
        self.result: LoginResult | None = None
        self.last_distance = float("inf")

    def progress(self, now: float) -> float:
        if self.start is None:
            return 0.0
        return min(1.0, (now - self.start) / self.timeout)

    def feed(self, face: np.ndarray | None, now: float) -> LoginResult | None:
        if self.result is not None:
            return self.result
        if self.start is None:
            self.start = now
        if face is not None:
            self.seen_face = True
            uid, dist = self.store.predict(face)
            self.last_distance = dist
            self.recent.append(uid)
            if uid is not None:
                self.distances.setdefault(uid, []).append(dist)
            votes = Counter(u for u in self.recent if u is not None)
            if votes:
                best, n = votes.most_common(1)[0]
                if n >= self.need:
                    d = float(np.mean(self.distances[best]))
                    self.result = LoginResult(best, d, "ok")
                    return self.result
        if now - self.start >= self.timeout:
            self.result = LoginResult(None, self.last_distance,
                                      "unknown" if self.seen_face else "no_face")
        return self.result

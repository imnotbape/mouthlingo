"""4단계 판정: 소리별 입모양 채점, DTW로 시계열 비교.

특징 벡터 규약 (vision.features.to_mouth_features 가 이 순서로 만들어 넘긴다)
--------------------------------------------------------
``MouthFeatures`` 한 개가 프레임 한 장이고, 배열로는 ``[opening, width, roundness, teeth]`` 순서다.

1. opening   : 입 벌림. 안쪽 입술 세로 간격 / 입 폭. 다문 입 0, 크게 벌린 아 약 0.75.
2. width     : 입 폭. 현재 입꼬리 사이 거리 / 무표정 기준 입 폭. 기준 1.0, 이 약 1.15, 우 약 0.7.
3. roundness : 둥글기. 입 안쪽 세로 / 안쪽 가로 (0~1). 이 약 0.15, 아 약 0.65, 오·우 약 0.9.
4. teeth     : 치아 노출·근접도 (0~1). 윗니가 보이고 아랫입술에 가까울수록 1. f·v 약 0.9.

채점 규칙
---------
* 프레임 점수: 차원별 z = |x - 목표 평균| / 허용오차, z의 RMS를 r이라 할 때
  ``score = 100 × max(0, 1 - 0.3 r)``. 모든 차원이 허용오차 경계에 있으면 70점(통과선),
  r ≈ 1.67이면 50점이다.
* 등급: 70 이상 통과(pass), 50~70 아쉬움(close), 50 미만 다시(retry).
* 핵심 viseme 검사: 소리마다 ``key`` 차원이 있고, 하나라도 허용오차를 벗어나면 점수가 높아도
  통과가 아니다 (등급은 최대 아쉬움).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FEATURE_NAMES = ("opening", "width", "roundness", "teeth")
PASS_SCORE = 70.0
CLOSE_SCORE = 50.0
SCORE_SLOPE = 0.3  # 허용오차 1배(r=1) → 70점이 되도록 정한 기울기

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


# ---------------------------------------------------------------- 자료형
@dataclass
class MouthFeatures:
    """프레임 한 장의 입모양 특징. analysis 단계와 decision 단계의 약속."""

    opening: float
    width: float
    roundness: float
    teeth: float

    def to_array(self) -> np.ndarray:
        return np.array([self.opening, self.width, self.roundness, self.teeth], dtype=float)

    @classmethod
    def from_array(cls, arr) -> "MouthFeatures":
        a = np.asarray(arr, dtype=float)
        return cls(*a[: len(FEATURE_NAMES)])


@dataclass
class SoundTarget:
    """한 소리(viseme)의 목표 입모양: 평균, 허용오차, 핵심 차원."""

    sound_id: str
    label: str
    mean: np.ndarray
    tol: np.ndarray
    key: tuple[str, ...] = ()
    note: str = ""

    @property
    def key_index(self) -> list[int]:
        return [FEATURE_NAMES.index(k) for k in self.key]


@dataclass
class SoundScore:
    """단일 프레임(또는 구간) 채점 결과."""

    score: float
    grade: str
    key_ok: bool
    z: np.ndarray  # 차원별 정규화 거리
    worst_feature: str

    @property
    def passed(self) -> bool:
        return self.grade == "pass"


@dataclass
class SegmentResult:
    """단어 모드에서 viseme 한 구간의 결과."""

    sound_id: str
    label: str
    frames: tuple[int, int]  # 사용자 시퀀스의 [시작, 끝] 프레임 (끝 포함)
    distance: float  # 구간 평균 정규화 거리 r
    score: float
    key: bool  # 이 구간이 핵심 viseme인가
    key_ok: bool


@dataclass
class WordScore:
    """단어 모드 채점 결과."""

    word: str
    score: float
    grade: str
    key_ok: bool
    segments: list[SegmentResult] = field(default_factory=list)
    path: list[tuple[int, int]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.grade == "pass"

    @property
    def worst_segment(self) -> SegmentResult | None:
        """가장 틀린 소리. 핵심 viseme 실패가 있으면 그것을 먼저 고른다."""
        if not self.segments:
            return None
        failed = [s for s in self.segments if s.key and not s.key_ok]
        pool = failed or self.segments
        return max(pool, key=lambda s: s.distance)


# ---------------------------------------------------------------- 데이터 읽기
def load_targets(path: str | Path | None = None) -> dict[str, SoundTarget]:
    """data/targets.json을 읽어 {소리 id: SoundTarget}로 반환."""
    path = Path(path) if path else DATA_DIR / "targets.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if tuple(doc.get("features", FEATURE_NAMES)) != FEATURE_NAMES:
        raise ValueError(f"특징 순서가 다름: {doc.get('features')}")
    out = {}
    for sid, t in doc["sounds"].items():
        out[sid] = SoundTarget(
            sound_id=sid,
            label=t.get("label", sid),
            mean=np.asarray(t["mean"], dtype=float),
            tol=np.asarray(t["tol"], dtype=float),
            key=tuple(t.get("key", ())),
            note=t.get("note", ""),
        )
    return out


def load_words(path: str | Path | None = None) -> dict[str, dict]:
    """data/words.json을 읽어 {단어 id: {"visemes": [...], "key": [...]}}로 반환."""
    path = Path(path) if path else DATA_DIR / "words.json"
    return json.loads(path.read_text(encoding="utf-8"))["words"]


# ---------------------------------------------------------------- 점수 공통
def _as_array(features) -> np.ndarray:
    if isinstance(features, MouthFeatures):
        return features.to_array()
    return np.asarray(features, dtype=float)


def distance_to_score(r) -> float:
    """정규화 거리 r → 0~100점."""
    return float(np.clip(100.0 * (1.0 - SCORE_SLOPE * np.asarray(r)), 0.0, 100.0))


def grade_of(score: float, key_ok: bool = True) -> str:
    """점수 → 등급. 핵심 viseme가 틀리면 통과 대신 아쉬움."""
    if score >= PASS_SCORE:
        return "pass" if key_ok else "close"
    if score >= CLOSE_SCORE:
        return "close"
    return "retry"


# ---------------------------------------------------------------- 단일 소리
def score_sound(features, target: SoundTarget) -> SoundScore:
    """한 프레임(또는 여러 프레임 평균)을 목표 입모양과 비교해 채점.

    features가 (T, 4) 시퀀스면 프레임별 z의 평균으로 채점한다.
    """
    x = _as_array(features)
    z = np.abs(x - target.mean) / target.tol
    if z.ndim == 2:
        z = z.mean(axis=0)
    r = float(np.sqrt(np.mean(z**2)))
    score = distance_to_score(r)
    key_ok = bool(np.all(z[target.key_index] <= 1.0)) if target.key else True
    return SoundScore(
        score=score,
        grade=grade_of(score, key_ok),
        key_ok=key_ok,
        z=z,
        worst_feature=FEATURE_NAMES[int(np.argmax(z))],
    )


@dataclass
class JudgeState:
    """SoundJudge가 프레임마다 돌려주는 상태."""

    state: str  # "searching" | "holding" | "passed"
    score: float  # EMA로 부드럽게 한 점수
    raw: SoundScore
    hold: int  # 연속으로 모양을 유지한 프레임 수
    hold_needed: int

    @property
    def progress(self) -> float:
        return min(1.0, self.hold / self.hold_needed)


class SoundJudge:
    """단일 소리 실시간 판정기 (히스테리시스 + N프레임 유지).

    * 점수는 EMA(alpha)로 부드럽게 만든다.
    * enter 이상이면 "holding"에 들어가고, exit 미만으로 떨어질 때만 빠진다
      (enter > exit 이라서 경계 근처에서 깜빡이지 않는다).
    * holding 중 핵심 viseme가 맞는 프레임이 hold_frames개 연속이면 "passed"로 고정된다.
    """

    def __init__(
        self,
        target: SoundTarget,
        enter: float = PASS_SCORE,
        exit: float = 60.0,
        hold_frames: int = 10,
        alpha: float = 0.4,
    ):
        if exit > enter:
            raise ValueError("exit는 enter보다 작거나 같아야 함")
        self.target = target
        self.enter, self.exit = enter, exit
        self.hold_frames = hold_frames
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self.state = "searching"
        self.smoothed: float | None = None
        self.hold = 0

    def update(self, features) -> JudgeState:
        """새 프레임 특징을 넣고 현재 상태를 받는다. features가 None이면 얼굴 없음으로 본다."""
        if features is None:
            if self.state != "passed":
                self.state, self.hold = "searching", 0
            raw = SoundScore(0.0, "retry", False, np.full(len(FEATURE_NAMES), np.inf), "opening")
            return JudgeState(self.state, self.smoothed or 0.0, raw, self.hold, self.hold_frames)

        raw = score_sound(features, self.target)
        # EMA: 새 점수를 alpha 만큼만 반영해 프레임마다 튀는 점수를 부드럽게 만든다
        if self.smoothed is None:
            self.smoothed = raw.score
        else:
            self.smoothed = self.alpha * raw.score + (1 - self.alpha) * self.smoothed

        if self.state == "searching" and self.smoothed >= self.enter:
            self.state = "holding"
        elif self.state == "holding" and self.smoothed < self.exit:
            self.state, self.hold = "searching", 0

        if self.state == "holding":
            self.hold = self.hold + 1 if raw.key_ok else 0
            if self.hold >= self.hold_frames:
                self.state = "passed"
        return JudgeState(self.state, self.smoothed, raw, self.hold, self.hold_frames)


# ---------------------------------------------------------------- DTW
def dtw(
    cost: np.ndarray, window: int | None = None
) -> tuple[float, list[tuple[int, int]], np.ndarray]:
    """지역 비용 행렬 cost (n×m)로 DTW를 직접 계산.

    반환: (누적 비용, 최적 경로 [(i, j), ...], 누적 비용 행렬 (n+1)×(m+1)).
    window를 주면 Sakoe-Chiba 띠(|i - j·n/m| ≤ window) 밖은 계산하지 않는다.
    """
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    # acc[i, j] = 앞 i 프레임과 j 프레임을 맞췄을 때의 최소 누적 비용
    for i in range(1, n + 1):
        if window is None:
            lo, hi = 1, m
        else:
            center = i * m / n
            lo = max(1, int(np.floor(center - window)))
            hi = min(m, int(np.ceil(center + window)))
        for j in range(lo, hi + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])

    if not np.isfinite(acc[n, m]):
        raise ValueError("DTW 창이 너무 좁아 경로가 없음")

    # 역추적
    i, j = n, m
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):
        steps = [(i - 1, j - 1), (i - 1, j), (i, j - 1)]
        i, j = min(steps, key=lambda p: acc[p] if p[0] >= 1 and p[1] >= 1 else np.inf)
        path.append((i - 1, j - 1))
    path.reverse()
    return float(acc[n, m]), path, acc


def dtw_distance(a: np.ndarray, b: np.ndarray, window: int | None = None) -> float:
    """두 특징 시계열 사이의 DTW 거리 (유클리드 지역 비용)."""
    a2 = np.asarray(a, dtype=float).reshape(len(a), -1)
    b2 = np.asarray(b, dtype=float).reshape(len(b), -1)
    cost = np.linalg.norm(a2[:, None, :] - b2[None, :, :], axis=2)
    return dtw(cost, window)[0]


# ---------------------------------------------------------------- 단어 모드
def build_reference(
    visemes: list[str], targets: dict[str, SoundTarget], frames_per_viseme: int = 6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """viseme 목록 → 기준 시퀀스.

    반환: (평균 시퀀스 (M×4), 허용오차 시퀀스 (M×4), 각 프레임의 viseme 번호 (M,)).
    """
    means, tols, seg = [], [], []
    for k, vid in enumerate(visemes):
        t = targets[vid]
        means += [t.mean] * frames_per_viseme
        tols += [t.tol] * frames_per_viseme
        seg += [k] * frames_per_viseme
    return np.array(means), np.array(tols), np.array(seg)


def score_word(
    user_seq,
    visemes: list[str],
    targets: dict[str, SoundTarget],
    key: list[int] | None = None,
    word: str = "",
    frames_per_viseme: int = 6,
    window: int | None = None,
) -> WordScore:
    """사용자 특징 시퀀스(T×4)를 단어의 viseme 시퀀스와 DTW로 맞춰 채점.

    * 지역 비용 = 기준 프레임의 허용오차로 나눈 z의 RMS (단일 소리 채점과 같은 척도).
    * 전체 점수 = 경로 위 평균 비용 r → distance_to_score(r).
    * 구간 결과 = 경로를 viseme별로 묶어 평균 r과 점수, 사용자 프레임 범위를 낸다.
    * 핵심 viseme(key 위치)는 그 구간에서 가장 잘 맞은 프레임의 핵심 차원이
      허용오차 안이어야 통과. 하나라도 틀리면 단어 전체가 통과하지 못한다.
    """
    x = np.asarray([_as_array(f) for f in user_seq], dtype=float)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("user_seq는 (T, 4) 시퀀스여야 함")
    key = list(key or [])
    ref_mean, ref_tol, ref_seg = build_reference(visemes, targets, frames_per_viseme)

    z = np.abs(x[:, None, :] - ref_mean[None, :, :]) / ref_tol[None, :, :]  # T×M×4
    cost = np.sqrt(np.mean(z**2, axis=2))  # T×M
    _, path, _ = dtw(cost, window)

    path_cost = np.array([cost[i, j] for i, j in path])
    total = distance_to_score(path_cost.mean())

    segments = []
    for k, vid in enumerate(visemes):
        idx = [p for p, (_, j) in enumerate(path) if ref_seg[j] == k]
        users = [path[p][0] for p in idx]
        r = float(path_cost[idx].mean())
        t = targets[vid]
        is_key = k in key
        key_ok = True
        if is_key and t.key:
            zk = np.abs(x[users] - t.mean) / t.tol  # 이 구간 사용자 프레임
            key_ok = bool(np.any(np.all(zk[:, t.key_index] <= 1.0, axis=1)))
        segments.append(
            SegmentResult(
                sound_id=vid,
                label=t.label,
                frames=(min(users), max(users)),
                distance=r,
                score=distance_to_score(r),
                key=is_key,
                key_ok=key_ok,
            )
        )

    all_key_ok = all(s.key_ok for s in segments)
    return WordScore(
        word=word,
        score=total,
        grade=grade_of(total, all_key_ok),
        key_ok=all_key_ok,
        segments=segments,
        path=path,
    )


def score_word_by_id(
    user_seq, word_id: str, targets=None, words=None, **kwargs
) -> WordScore:
    """data/words.json의 단어 id(예: "en:five")로 바로 채점."""
    targets = targets or load_targets()
    words = words or load_words()
    w = words[word_id]
    return score_word(user_seq, w["visemes"], targets, key=w.get("key"), word=word_id, **kwargs)

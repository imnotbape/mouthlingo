"""말 리듬 점수 (9장 FFT): 입 벌림 시계열의 주파수 성분을 기준 리듬과 비교한다.

말할 때 입은 음절마다 열렸다 닫히므로, 입 벌림(opening) 시계열을 푸리에 변환하면
음절 속도(초당 몇 번 여닫는지)가 0.2~8 Hz 대역의 봉우리로 나타난다.

순서
----
1. 웹캠 FPS 가 일정하지 않으므로 선형 보간으로 등간격(rate_hz) 샘플을 만든다.
2. 평균(직류 성분)을 빼고 해닝 창을 곱해 가장자리 누설을 줄인 뒤 np.fft.rfft (0 채움 nfft).
3. 0.2~8 Hz 대역의 크기 스펙트럼을 단위 길이로 맞춰 기준과 내적 → 스펙트럼 유사도 (0~1).
4. 대역 안 가장 큰 봉우리 주파수(주 리듬)를 기준과 비교 → 속도 일치도 (0~1).
5. 점수 = 100 × (0.6 × 유사도 + 0.4 × 속도 일치도) × 움직임 계수.
   움직임 계수는 입을 거의 안 움직였을 때(표준편차가 기준의 30% 미만) 점수를 깎는다.

기준 리듬은 문항의 viseme 목록과 레슨 시간표(앞 0.4초, viseme 당 seconds_per_viseme 초)로
목표 입 벌림을 이어 붙여 만든다. 레슨 진행기(LessonRunner)가 쓰는 시간표와 같다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mouthlingo.vision.decision import FEATURE_NAMES, SoundTarget

RATE_HZ = 30.0          # 등간격 재표본화 주파수
BAND = (0.2, 8.0)       # 음절 리듬 대역 (Hz). 음절당 3초처럼 천천히 따라 해도 잡히게 0.2 Hz 부터
NFFT_MIN = 256          # 0 채움 길이 (짧은 단어도 주파수 해상도를 확보)
LEAD_SECONDS = 0.4      # 시도 시작 후 첫 viseme 까지 (LessonRunner.current_index 와 같음)
SIM_WEIGHT = 0.6
RATE_WEIGHT = 0.4
MIN_MOTION = 0.3        # 사용자 표준편차 / 기준 표준편차 가 이보다 작으면 감점
OPENING = FEATURE_NAMES.index("opening")


@dataclass
class RhythmScore:
    """리듬 비교 결과."""

    score: float            # 0~100
    similarity: float       # 대역 스펙트럼 코사인 유사도 0~1
    rate_match: float       # 주 리듬 주파수 일치도 0~1
    motion: float           # 움직임 계수 0~1
    user_hz: float          # 사용자 주 리듬 (Hz)
    ref_hz: float           # 기준 주 리듬 (Hz)
    freqs: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    user_spectrum: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    ref_spectrum: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    def to_dict(self) -> dict:
        """DB 저장용 숫자 몇 개 (스펙트럼은 저장하지 않음)."""
        return {"score": round(self.score, 1), "similarity": round(self.similarity, 3),
                "rate_match": round(self.rate_match, 3), "motion": round(self.motion, 3),
                "user_hz": round(self.user_hz, 2), "ref_hz": round(self.ref_hz, 2)}

    def summary(self) -> str:
        return f"리듬 {self.score:.0f}점 (나 {self.user_hz:.1f}Hz · 기준 {self.ref_hz:.1f}Hz)"


# ---------------------------------------------------------------- 신호 준비
def resample_uniform(t, x, rate_hz: float = RATE_HZ, duration: float | None = None
                     ) -> np.ndarray:
    """불규칙 시각 t(초)의 값 x 를 0초부터 등간격으로 선형 보간한다.

    duration 을 주면 [0, duration] 구간으로 맞춘다 (범위 밖은 양 끝 값 유지).
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(t) != len(x) or len(t) == 0:
        raise ValueError("t 와 x 길이가 같고 비어 있지 않아야 함")
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    end = float(duration) if duration is not None else float(t[-1])
    tu = np.arange(0.0, end + 1e-9, 1.0 / rate_hz)
    return np.interp(tu, t, x)


def reference_opening(sounds: list[str], targets: dict[str, SoundTarget],
                      seconds_per_viseme: float, duration: float | None = None,
                      rate_hz: float = RATE_HZ, rest: float | None = None,
                      smooth_seconds: float = 0.12) -> np.ndarray:
    """viseme 목록 → 레슨 시간표에 맞춘 기준 입 벌림 시계열 (등간격).

    앞 LEAD_SECONDS 와 끝 여유 시간은 쉬는 입(rest, 기본은 목표들 중 가장 작은 벌림)이고,
    viseme 사이는 smooth_seconds 길이 이동 평균으로 부드럽게 잇는다.
    """
    if not sounds:
        raise ValueError("소리 목록이 비어 있음")
    values = [float(targets[s].mean[OPENING]) for s in sounds]
    rest = min(values) if rest is None else float(rest)
    if duration is None:
        duration = seconds_per_viseme * len(sounds) + 2 * LEAD_SECONDS
    tu = np.arange(0.0, duration + 1e-9, 1.0 / rate_hz)
    k = np.floor((tu - LEAD_SECONDS) / seconds_per_viseme).astype(int)
    ref = np.where((k >= 0) & (k < len(values)), np.take(values, np.clip(k, 0, len(values) - 1)),
                   rest)
    win = max(1, int(round(smooth_seconds * rate_hz)))
    if win > 1:
        pad = np.pad(ref, (win // 2, win - 1 - win // 2), mode="edge")
        ref = np.convolve(pad, np.ones(win) / win, mode="valid")
    return ref


def band_spectrum(x, rate_hz: float = RATE_HZ, band: tuple[float, float] = BAND,
                  nfft: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """평균 제거 + 해닝 창 + rfft → 대역 안의 (주파수, 크기 스펙트럼)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 4:
        raise ValueError("FFT 에 샘플이 너무 적음")
    nfft = nfft or max(NFFT_MIN, 1 << int(np.ceil(np.log2(len(x)))))
    y = (x - x.mean()) * np.hanning(len(x))
    mag = np.abs(np.fft.rfft(y, n=nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / rate_hz)
    keep = (freqs >= band[0]) & (freqs <= band[1])
    return freqs[keep], mag[keep]


def dominant_frequency(freqs: np.ndarray, mag: np.ndarray) -> float:
    """대역 안 가장 큰 봉우리의 주파수 (Hz). 에너지가 없으면 0."""
    if len(mag) == 0 or not np.any(mag > 0):
        return 0.0
    return float(freqs[int(np.argmax(mag))])


# ---------------------------------------------------------------- 채점
def compare_rhythm(user, ref, rate_hz: float = RATE_HZ) -> RhythmScore | None:
    """같은 표본화 주파수의 두 입 벌림 시계열을 비교한다.

    기준이 거의 움직이지 않으면(대역 에너지 없음) 리듬을 비교할 수 없어 None.
    """
    user = np.asarray(user, dtype=float)
    ref = np.asarray(ref, dtype=float)
    n = max(len(user), len(ref))
    nfft = max(NFFT_MIN, 1 << int(np.ceil(np.log2(n))))
    fr, mr = band_spectrum(ref, rate_hz, nfft=nfft)
    fu, mu = band_spectrum(user, rate_hz, nfft=nfft)
    ref_norm = np.linalg.norm(mr)
    if ref.std() < 1e-3 or ref_norm < 1e-9:
        return None
    user_norm = np.linalg.norm(mu)
    sim = float(np.dot(mu, mr) / (user_norm * ref_norm)) if user_norm > 1e-12 else 0.0
    ref_hz = dominant_frequency(fr, mr)
    user_hz = dominant_frequency(fu, mu)
    rate_match = max(0.0, 1.0 - abs(user_hz - ref_hz) / ref_hz) if ref_hz > 0 else 0.0
    motion = float(min(1.0, (user.std() / ref.std()) / MIN_MOTION))
    score = 100.0 * (SIM_WEIGHT * sim + RATE_WEIGHT * rate_match) * motion
    return RhythmScore(float(np.clip(score, 0, 100)), sim, rate_match, motion, user_hz, ref_hz,
                       fr, mu, mr)


def score_rhythm(times, openings, sounds: list[str], targets: dict[str, SoundTarget],
                 seconds_per_viseme: float, duration: float | None = None,
                 rate_hz: float = RATE_HZ) -> RhythmScore | None:
    """레슨 시도 한 번의 리듬 점수.

    times: 시도 시작부터의 초 (프레임마다), openings: 그 프레임의 입 벌림.
    샘플이 너무 적거나 기준에 리듬이 없으면 None.
    """
    times = np.asarray(times, dtype=float)
    if len(times) < 5:
        return None
    if duration is None:
        duration = seconds_per_viseme * len(sounds) + 2 * LEAD_SECONDS
    user = resample_uniform(times, openings, rate_hz, duration)
    ref = reference_opening(sounds, targets, seconds_per_viseme, duration, rate_hz)
    m = min(len(user), len(ref))
    return compare_rhythm(user[:m], ref[:m], rate_hz)


__all__ = ["BAND", "RATE_HZ", "RhythmScore", "band_spectrum", "compare_rhythm",
           "dominant_frequency", "reference_opening", "resample_uniform", "score_rhythm"]

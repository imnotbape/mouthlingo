"""개발 모드(4장 트랙바)에서 실시간으로 바꿀 수 있는 임계값·전처리 값 목록.

OpenCV 트랙바(cv2.createTrackbar)와 Qt 슬라이더(QSlider)는 둘 다 정수 위치만 다루므로,
값 ↔ 눈금 변환(to_tick / from_tick)을 여기 한 곳에 두고 두 화면이 같이 쓴다.

owner
    "pipeline" : vision.pipeline.Pipeline 속성 (다음 프레임부터 반영)
    "lesson"   : learning.lesson.LessonRunner 속성 (다음 시도부터 반영)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Tunable:
    key: str          # 속성 이름 (트랙바 이름으로도 씀, ASCII)
    label: str        # 화면 표시 이름
    lo: float
    hi: float
    step: float
    default: float
    owner: str = "pipeline"
    integer: bool = False

    @property
    def ticks(self) -> int:
        """트랙바 최대 눈금 (0 ~ ticks)."""
        return int(round((self.hi - self.lo) / self.step))

    def clamp(self, value: float) -> float:
        v = min(self.hi, max(self.lo, float(value)))
        return float(int(round(v))) if self.integer else v

    def to_tick(self, value: float) -> int:
        return int(round((self.clamp(value) - self.lo) / self.step))

    def from_tick(self, tick: int) -> float:
        tick = min(self.ticks, max(0, int(tick)))
        return self.clamp(round(self.lo + tick * self.step, 6))

    def fmt(self, value: float) -> str:
        if self.integer:
            return str(int(value))
        step = f"{self.step:g}"
        digits = len(step.split(".")[1]) if "." in step else 0
        return f"{value:.{digits}f}"


TUNABLES: tuple[Tunable, ...] = (
    Tunable("clahe_clip", "CLAHE clip", 0.5, 8.0, 0.1, 2.0),
    Tunable("clahe_tile", "CLAHE 타일 수", 2, 16, 1, 8, integer=True),
    Tunable("gamma", "감마 (1 = 끔)", 0.3, 3.0, 0.05, 1.0),
    Tunable("blur_threshold", "흐림 기준 (FFT %)", 0.0, 50.0, 0.5, 10.0),
    Tunable("dark_threshold", "어두움 기준 (밝기)", 0, 150, 1, 60, integer=True),
    Tunable("judge_enter", "판정 진입 점수", 50, 95, 1, 70, owner="lesson", integer=True),
    Tunable("judge_exit", "판정 이탈 점수", 30, 90, 1, 60, owner="lesson", integer=True),
    Tunable("judge_alpha", "점수 EMA α", 0.05, 1.0, 0.05, 0.4, owner="lesson"),
    Tunable("hold_seconds", "목표 입모양 유지 (초)", 0.05, 1.0, 0.05, 0.2, owner="lesson"),
    Tunable("sound_timeout", "개별 소리 최대 시간 (초)", 3.0, 20.0, 0.5, 10.0, owner="lesson"),
    Tunable("seconds_per_syllable", "음절당 시간 (초)", 0.5, 5.0, 0.1, 3.0, owner="lesson"),
)
BY_KEY = {t.key: t for t in TUNABLES}


def get_tunable(key: str) -> Tunable:
    return BY_KEY[key]


def read_value(obj, t: Tunable) -> float:
    """obj 의 현재 값 (속성이 없으면 기본값)."""
    return float(getattr(obj, t.key, t.default)) if obj is not None else t.default


def write_value(obj, t: Tunable, value: float) -> float:
    """obj 에 값을 쓴다 (범위 제한). 실제로 쓴 값을 돌려준다.

    판정 이탈 점수는 진입 점수보다 클 수 없으므로(SoundJudge 규칙) 여기서도 맞춘다.
    """
    v = t.clamp(value)
    if obj is None:
        return v
    if t.key == "judge_exit":
        v = min(v, float(getattr(obj, "judge_enter", v)))
    if t.key == "judge_enter" and getattr(obj, "judge_exit", v) > v:
        obj.judge_exit = v
    setattr(obj, t.key, int(v) if t.integer else v)
    return v


def snapshot(pipeline=None, lesson_params: dict | None = None) -> dict:
    """현재 값 전체 {key: value}. lesson 값은 lesson_params(dict) 에서 읽는다."""
    out = {}
    lp = lesson_params or {}
    for t in TUNABLES:
        if t.owner == "pipeline":
            out[t.key] = read_value(pipeline, t)
        else:
            out[t.key] = float(lp.get(t.key, t.default))
    return out


def to_config(values: dict) -> dict:
    """configs/default.yaml 에 옮겨 적을 모양으로 나눈다."""
    pre = {k: values[k] for k in ("clahe_clip", "clahe_tile", "gamma", "blur_threshold", "dark_threshold") if k in values}
    lesson = {k: values[k] for k, t in BY_KEY.items() if t.owner == "lesson" and k in values}
    for k in list(pre) + list(lesson):
        if BY_KEY[k].integer:
            (pre if k in pre else lesson)[k] = int(values[k])
    return {"preprocess": pre, "lesson": lesson}


def save_yaml(values: dict, path: str | Path) -> Path:
    """조정한 값을 YAML 로 저장 (원본 설정은 덮어쓰지 않음)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "# 개발 모드에서 조정한 값 (configs/default.yaml 로 직접 옮겨 적으세요)\n"
    text += yaml.safe_dump(to_config(values), allow_unicode=True, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path


class TrackbarPanel:
    """OpenCV 트랙바 창 (python main.py --cv --dev).

    cv 인자로 cv2 와 같은 함수(namedWindow, createTrackbar, getTrackbarPos)를 가진 객체를
    넣을 수 있어 화면 없이도 테스트할 수 있다.
    """

    WINDOW = "Mouthlingo dev"

    def __init__(self, pipeline, lesson=None, cv=None, tunables=TUNABLES):
        if cv is None:
            import cv2 as cv
        self.cv = cv
        self.pipeline = pipeline
        self.lesson = lesson  # LessonRunner 또는 속성을 가진 아무 객체 (없으면 lesson 값은 기록만)
        self.tunables = [t for t in tunables if t.owner == "pipeline" or lesson is not None]
        self.values: dict[str, float] = {}
        cv.namedWindow(self.WINDOW)
        for t in self.tunables:
            v = read_value(self._owner(t), t)
            self.values[t.key] = v
            cv.createTrackbar(t.key, self.WINDOW, t.to_tick(v), t.ticks, lambda _p: None)

    def _owner(self, t: Tunable):
        return self.pipeline if t.owner == "pipeline" else self.lesson

    def poll(self) -> dict[str, float]:
        """트랙바 위치를 읽어 바뀐 값만 반영하고, 바뀐 {key: value} 를 돌려준다."""
        changed = {}
        for t in self.tunables:
            v = t.from_tick(self.cv.getTrackbarPos(t.key, self.WINDOW))
            if v != self.values.get(t.key):
                v = write_value(self._owner(t), t, v)
                self.values[t.key] = v
                changed[t.key] = v
                if t.to_tick(v) != self.cv.getTrackbarPos(t.key, self.WINDOW) and hasattr(self.cv, "setTrackbarPos"):
                    self.cv.setTrackbarPos(t.key, self.WINDOW, t.to_tick(v))  # 제한된 값으로 되돌림
        return changed

    def lines(self) -> list[str]:
        """영상 위에 찍을 현재 값 (ASCII)."""
        return [f"{t.key}={t.fmt(self.values[t.key])}" for t in self.tunables]


__all__ = ["BY_KEY", "TUNABLES", "TrackbarPanel", "Tunable", "get_tunable", "read_value",
           "save_yaml", "snapshot", "to_config", "write_value"]

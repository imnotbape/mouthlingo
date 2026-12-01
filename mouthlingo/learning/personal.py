"""내 입모양 등록: 기본 입모양 몇 개를 사용자 얼굴로 직접 재서 목표값으로 쓴다.

data/targets.json 의 기본 목표값은 평균적인 얼굴 기준이라 사람마다 입 크기·모양이 달라
입모양을 제대로 해도 점수가 낮게 나올 수 있다. 프로필마다 한 번 소리별로 2초씩 재 두면
그 소리들은 내 입모양 평균을 목표로 채점한다. 등록하지 않은 소리는 기본값을 쓴다.

등록 순서 (7가지, 첫 단계는 무표정 입 폭도 같이 잰다)
    다문 입 → 아 → 이 → 우 → 오 → 에 → 으
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from mouthlingo.vision.decision import SoundTarget
from mouthlingo.vision.features import to_mouth_features


@dataclass(frozen=True)
class Shape:
    key: str
    label: str          # 화면에 크게 보여 줄 글자
    hint: str
    sounds: tuple[str, ...]  # 이 측정값을 목표로 쓸 소리 id들 (세 언어 공통)


SHAPES: tuple[Shape, ...] = (
    Shape("closed", "음", "입에 힘을 빼고 가볍게 다물어요", ("ko:m", "ja:m", "en:p", "en:b")),
    Shape("a", "아", "입을 위아래로 크게 벌려요", ("ko:a", "ja:a", "en:aa")),
    Shape("i", "이", "입꼬리를 옆으로 당겨요", ("ko:i", "ja:i", "en:i")),
    Shape("u", "우", "입술을 동그랗게 앞으로 내밀어요", ("ko:u", "en:uw", "en:w")),
    Shape("o", "오", "입술을 둥글게 하고 '우'보다 조금 더 벌려요", ("ko:o", "ja:o")),
    Shape("e", "에", "입을 반쯤 벌리고 입꼬리를 살짝 당겨요", ("ja:e", "en:e")),
    Shape("eu", "으", "입술을 내밀지 말고 옆으로 살짝 당겨요", ("ko:eu", "ja:u")),
)
BY_KEY = {s.key: s for s in SHAPES}
MIN_FRAMES = 10


def personal_targets(base: dict[str, SoundTarget], shapes: dict | None,
                     tol_k: float = 2.5) -> dict[str, SoundTarget]:
    """기본 목표값에 등록한 입모양을 덮어쓴 새 dict.

    shapes: {"a": {"mean": [4개], "std": [4개]}, ...}
    허용오차는 기본 tol 과 tol_k × 내 흔들림(std) 중 큰 값 (너무 빡빡해지지 않게).
    """
    out = dict(base)
    for key, m in (shapes or {}).items():
        shape = BY_KEY.get(key)
        if shape is None or "mean" not in m:
            continue
        mean = np.asarray(m["mean"], dtype=float)
        std = np.asarray(m.get("std", [0, 0, 0, 0]), dtype=float)
        if mean.shape != (4,) or not np.all(np.isfinite(mean)):
            continue
        for sid in shape.sounds:
            if sid in base:
                t = base[sid]
                out[sid] = replace(t, mean=mean.copy(), tol=np.maximum(t.tol, tol_k * std),
                                   note=(t.note + " (내 입모양)").strip())
    return out


class RegPhase(str, Enum):
    READY = "ready"      # 입모양 보여 주고 준비
    RECORD = "record"    # 재는 중
    DONE = "done"


class ShapeRegistration:
    """입모양 등록 상태 기계. UI 는 프레임마다 feed(lip, now) 를 부른다.

    첫 단계(다문 입)의 입 폭 중앙값이 무표정 입 폭이 되고, 그 값으로 나머지 입모양의 width 를 계산한다.
    얼굴이 안 보이거나 옆얼굴인 프레임(lip=None)은 건너뛰고, 모자라면 그 단계를 다시 잰다.
    """

    def __init__(self, ready_seconds: float = 1.5, record_seconds: float = 2.0,
                 neutral_width: float | None = None):
        self.ready_seconds = ready_seconds
        self.record_seconds = record_seconds
        self.neutral_width = neutral_width
        self.index = 0
        self.phase = RegPhase.READY
        self.results: dict[str, dict] = {}
        self._t0: float | None = None
        self._lips: list = []
        self.retries = 0

    @property
    def shape(self) -> Shape | None:
        return SHAPES[self.index] if self.index < len(SHAPES) else None

    @property
    def done(self) -> bool:
        return self.phase == RegPhase.DONE

    def progress(self, now: float) -> float:
        """현재 단계 안에서 0~1."""
        if self._t0 is None or self.done:
            return 0.0
        span = self.ready_seconds if self.phase == RegPhase.READY else self.record_seconds
        return float(np.clip((now - self._t0) / span, 0, 1)) if span > 0 else 1.0

    def feed(self, lip, now: float) -> str | None:
        """이벤트: "record"(재기 시작), "saved"(한 입모양 끝), "retry", "done"."""
        if self.done:
            return None
        if self._t0 is None:
            self._t0 = now
        if self.phase == RegPhase.READY:
            if now - self._t0 >= self.ready_seconds:
                self.phase, self._t0, self._lips = RegPhase.RECORD, now, []
                return "record"
            return None
        if lip is not None:
            self._lips.append(lip)
        if now - self._t0 < self.record_seconds:
            return None
        if len(self._lips) < MIN_FRAMES:
            self.retries += 1
            self.phase, self._t0 = RegPhase.READY, now
            return "retry"
        self._save()
        self.index += 1
        self.retries = 0
        self.phase, self._t0 = (RegPhase.DONE if self.index >= len(SHAPES) else RegPhase.READY), now
        return "done" if self.done else "saved"

    def _save(self) -> None:
        shape = self.shape
        if shape.key == "closed":
            self.neutral_width = float(np.median([lp.width for lp in self._lips]))
        nw = self.neutral_width
        if not nw:
            from mouthlingo.vision.features import DEFAULT_NEUTRAL_WIDTH
            nw = DEFAULT_NEUTRAL_WIDTH
        x = np.array([to_mouth_features(lp, nw).to_array() for lp in self._lips])
        # 앞뒤 흔들림을 줄이려고 가운데 80% 프레임만 쓴다
        k = max(1, len(x) // 10)
        core = x[k:-k] if len(x) > 2 * k + 3 else x
        self.results[shape.key] = {"mean": np.round(core.mean(axis=0), 4).tolist(),
                                   "std": np.round(core.std(axis=0), 4).tolist(),
                                   "frames": int(len(x))}

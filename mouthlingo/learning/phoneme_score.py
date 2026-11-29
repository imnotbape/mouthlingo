"""Lv2 영어 단어 채점 + 음소 구간 피드백.

CMU 사전으로 단어를 음소로 나누고(lexicon.plan_word), 음소별 입모양을
decision.score_word(DTW)로 맞춘 뒤, 틀린 구간을 "어느 음소의 어떤 입모양이
어느 쪽으로 틀렸는지"로 알려 준다.

    result = score_phonemes(user_seq, "fan")
    result.passed            # 통과?
    result.worst.message     # "/f/ (F) 구간: 윗니를 아랫입술에 살짝 대요. 윗니를 아랫입술에 더 가까이 대요"
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mouthlingo.learning.lexicon import Lexicon, PhonemePlan, VisemeUnit, plan_word
from mouthlingo.vision.decision import (
    FEATURE_NAMES, PASS_SCORE, MouthFeatures, SegmentResult, SoundTarget, WordScore,
    load_targets, score_word,
)

# 특징별로 "목표보다 크다/작다"일 때 고칠 방향
_DIRECTION = {
    "opening": ("입을 덜 벌려요", "입을 더 벌려요"),
    "width": ("입꼬리를 덜 당겨요", "입꼬리를 옆으로 더 당겨요"),
    "roundness": ("입술을 덜 둥글게 해요", "입술을 더 둥글게 모아요"),
    "teeth": ("윗니를 덜 드러내요", "윗니를 아랫입술에 더 가까이 대요"),
}


@dataclass
class PhonemeFeedback:
    """viseme 칸 하나(= 음소 한두 개)의 결과와 고칠 점."""

    unit: VisemeUnit
    segment: SegmentResult
    label: str              # "/f/ (F)"
    worst_feature: str      # 가장 많이 벗어난 특징 이름
    direction: str          # "윗니를 아랫입술에 더 가까이 대요"

    @property
    def ok(self) -> bool:
        return self.segment.key_ok and self.segment.score >= PASS_SCORE

    @property
    def message(self) -> str:
        if self.ok:
            return f"{self.label} 구간: 좋아요"
        return f"{self.label} 구간: {self.unit.hint}. {self.direction}"


@dataclass
class PhonemeWordScore:
    """음소 단위로 풀어 쓴 단어 채점 결과."""

    plan: PhonemePlan
    word_score: WordScore
    feedback: list[PhonemeFeedback] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.word_score.score

    @property
    def grade(self) -> str:
        return self.word_score.grade

    @property
    def passed(self) -> bool:
        return self.word_score.passed

    @property
    def mistakes(self) -> list[PhonemeFeedback]:
        """틀린 칸. 핵심 입모양 실패 먼저, 그다음 많이 벗어난 순서."""
        bad = [f for f in self.feedback if not f.ok]
        return sorted(bad, key=lambda f: (f.segment.key_ok, -f.segment.distance))

    @property
    def worst(self) -> PhonemeFeedback | None:
        """가장 먼저 고칠 음소 구간. 다 맞았으면 None."""
        bad = self.mistakes
        return bad[0] if bad else None

    def summary(self) -> str:
        """화면에 보여 줄 한 줄 요약."""
        if self.worst is None:
            return f"{self.plan.word} {self.plan.ipa}: 모든 음소의 입모양이 좋아요"
        return f"{self.plan.word} {self.plan.ipa}: {self.worst.message}"


def _direction(frames: np.ndarray, target: SoundTarget) -> tuple[str, str]:
    """구간 프레임과 목표를 비교해 가장 벗어난 특징과 고칠 방향."""
    z = (frames - target.mean) / target.tol
    mean_z = z.mean(axis=0)
    dims = target.key_index or range(len(FEATURE_NAMES))
    k = max(dims, key=lambda d: abs(mean_z[d]))
    name = FEATURE_NAMES[k]
    too_big, too_small = _DIRECTION[name]
    return name, (too_big if mean_z[k] > 0 else too_small)


def score_phonemes(
    user_seq,
    word: str,
    targets: dict[str, SoundTarget] | None = None,
    lexicon: Lexicon | None = None,
    variant: int = 0,
    **kwargs,
) -> PhonemeWordScore:
    """사용자 특징 시퀀스(T×4)를 영어 단어 발음과 비교해 음소 구간별로 채점.

    kwargs는 score_word로 넘어간다 (frames_per_viseme, window).
    채점할 viseme 칸이 하나도 없으면(예: 목표가 없는 음소뿐) ValueError.
    """
    if targets is None:
        targets = load_targets()
    plan = plan_word(word, lexicon, available=targets.keys(), variant=variant)
    if not plan.units:
        raise ValueError(f"채점할 입모양이 없는 단어입니다: {word}")

    ws = score_word(user_seq, plan.visemes, targets, key=plan.key, word=plan.word, **kwargs)
    x = np.asarray([f.to_array() if isinstance(f, MouthFeatures) else f for f in user_seq],
                   dtype=float)

    feedback = []
    for unit, seg in zip(plan.units, ws.segments):
        start, end = seg.frames
        name, direction = _direction(x[start:end + 1], targets[unit.sound_id])
        feedback.append(PhonemeFeedback(unit, seg, plan.phoneme_label(unit), name, direction))
    return PhonemeWordScore(plan, ws, feedback)

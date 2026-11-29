"""레벨 정의와 점수 구간 판정.

레벨: Lv1 개별 소리 → Lv2 단어(DTW 비교, 핵심) → Lv3 짧은 문장.
점수 구간: 70점 이상 통과, 50~70점 아쉬움, 50점 미만 재시도.
"""
from enum import Enum, IntEnum

LANGUAGES = ("ko", "ja", "en")

PASS_SCORE = 70.0
ALMOST_SCORE = 50.0


class Level(IntEnum):
    """학습 레벨."""

    SOUND = 1
    WORD = 2
    SENTENCE = 3

    @property
    def label(self) -> str:
        """화면에 보여 줄 한국어 이름."""
        return LEVEL_LABELS[self]


LEVEL_LABELS = {
    Level.SOUND: "개별 소리",
    Level.WORD: "단어",
    Level.SENTENCE: "짧은 문장",
}


class Grade(str, Enum):
    """점수 구간별 판정 결과."""

    PASS = "pass"      # 70점 이상
    ALMOST = "almost"  # 50~70점
    RETRY = "retry"    # 50점 미만


def check_score(score: float) -> float:
    """점수가 0~100 범위의 숫자인지 확인하고 float로 돌려준다."""
    value = float(score)
    if not 0.0 <= value <= 100.0:
        raise ValueError(f"점수는 0~100 사이여야 합니다: {score}")
    return value


def grade_score(score: float, pass_score: float = PASS_SCORE,
                almost_score: float = ALMOST_SCORE) -> Grade:
    """점수를 통과/아쉬움/재시도 구간으로 나눈다."""
    value = check_score(score)
    if value >= pass_score:
        return Grade.PASS
    if value >= almost_score:
        return Grade.ALMOST
    return Grade.RETRY


def check_language(language: str) -> str:
    """지원 언어 코드(ko/ja/en)인지 확인한다."""
    if language not in LANGUAGES:
        raise ValueError(f"지원하지 않는 언어입니다: {language} (가능: {LANGUAGES})")
    return language

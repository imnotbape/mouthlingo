"""XP와 연속 학습(streak) 규칙.

XP:
  통과(70점 이상) 10 XP, 90점 이상이면 +5
  아쉬움(50~70점) 3 XP
  재시도(50점 미만) 1 XP (시도 자체를 격려)
  복습 문항을 통과해 오답 큐에서 빼면 +5
  레벨 배수: Lv1 ×1, Lv2 ×1.5, Lv3 ×2 (반올림)

연속 학습: 하루에 한 번 이상 연습한 날이 이어진 일수.
  같은 날 다시 하면 그대로, 바로 다음 날이면 +1, 하루 이상 빠지면 1로 다시 시작.
"""
from datetime import date

from mouthlingo.learning.levels import Grade, Level, grade_score

BASE_XP = {Grade.PASS: 10, Grade.ALMOST: 3, Grade.RETRY: 1}
HIGH_SCORE = 90.0
HIGH_SCORE_BONUS = 5
REVIEW_CLEAR_BONUS = 5
LEVEL_MULTIPLIER = {Level.SOUND: 1.0, Level.WORD: 1.5, Level.SENTENCE: 2.0}


def xp_for_attempt(score: float, level: int | Level = Level.SOUND,
                   review_cleared: bool = False) -> int:
    """시도 한 번으로 얻는 XP."""
    grade = grade_score(score)
    xp = BASE_XP[grade]
    if grade is Grade.PASS and score >= HIGH_SCORE:
        xp += HIGH_SCORE_BONUS
    if review_cleared:
        xp += REVIEW_CLEAR_BONUS
    return int(round(xp * LEVEL_MULTIPLIER[Level(level)]))


def next_streak(streak: int, last_day: date | None, today: date) -> int:
    """오늘 연습했을 때의 새 연속 학습 일수."""
    if last_day is None or streak <= 0:
        return 1
    gap = (today - last_day).days
    if gap < 0:
        raise ValueError("오늘 날짜가 마지막 연습일보다 이릅니다")
    if gap == 0:
        return streak
    if gap == 1:
        return streak + 1
    return 1


def current_streak(streak: int, last_day: date | None, today: date) -> int:
    """오늘 아직 연습하지 않았을 때 화면에 보여 줄 연속 일수 (이틀 이상 비면 0)."""
    if last_day is None:
        return 0
    return streak if (today - last_day).days <= 1 else 0

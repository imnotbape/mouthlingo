"""learning 패키지 테스트: 레벨 판정, 문항 목록, 오답 큐, XP·연속 학습."""
from datetime import date

import pytest

from mouthlingo.learning import (
    Grade, Level, ReviewQueue, get_item, get_items, grade_score, minimal_pairs,
    next_streak, xp_for_attempt,
)
from mouthlingo.learning.items import all_items
from mouthlingo.learning.rewards import current_streak


@pytest.mark.parametrize("score, grade", [
    (100, Grade.PASS), (70, Grade.PASS), (69.9, Grade.ALMOST),
    (50, Grade.ALMOST), (49.9, Grade.RETRY), (0, Grade.RETRY),
])
def test_grade_bands(score, grade):
    assert grade_score(score) is grade


@pytest.mark.parametrize("bad", [-1, 100.1, "abc"])
def test_grade_rejects_bad_score(bad):
    with pytest.raises(ValueError):
        grade_score(bad)


def test_level_labels():
    assert [lv.label for lv in Level] == ["개별 소리", "단어", "짧은 문장"]


def test_every_language_has_every_level():
    for lang in ("ko", "ja", "en"):
        for lv in Level:
            assert get_items(lang, lv), (lang, lv)


def test_required_items_exist():
    texts = {it.text for it in all_items()}
    for t in ["fan", "pan", "think", "sink", "light", "right", "very", "berry",
              "오이", "어이", "あおい"]:
        assert t in texts


def test_item_ids_and_pairs_are_valid():
    ids = [it.id for it in all_items()]
    assert len(ids) == len(set(ids))
    for it in all_items():
        assert it.key_visemes, it.id
        assert it.id.startswith(it.language + "-")
        if it.pair:
            get_item(it.pair)  # 존재해야 함


def test_minimal_pairs_english_words():
    pairs = {frozenset((a.text, b.text)) for a, b in minimal_pairs("en", Level.WORD)}
    assert frozenset(("fan", "pan")) in pairs
    assert frozenset(("light", "right")) in pairs
    assert frozenset(("bat", "bet")) in pairs
    assert len(pairs) == 5


def test_minimal_pairs_skip_cross_language():
    for a, b in minimal_pairs("ja"):
        assert a.language == b.language == "ja"


def test_unknown_language_and_item():
    with pytest.raises(ValueError):
        get_items("fr")
    with pytest.raises(KeyError):
        get_item("nope")


def test_review_queue_brings_wrong_item_back_after_gap():
    q = ReviewQueue(gap=2)
    q.record("a", 40)                    # 틀림 → 2문항 뒤에 다시
    assert "a" in q and q.next_item(["b", "c", "d"]) == "b"
    q.record("b", 90)
    assert q.next_item(["c", "d"]) == "c"
    q.record("c", 90)
    assert q.due() == ["a"]
    assert q.next_item(["d"]) == "a"     # 복습 차례가 새 문항보다 먼저
    cleared = q.record("a", 80)
    assert cleared and len(q) == 0


def test_review_queue_wrong_again_resets_and_counts():
    q = ReviewQueue(gap=1, clear_after=2)
    q.record("x", 30)
    q.record("x", 60)
    [entry] = q.entries()
    assert entry.wrong_count == 2 and entry.pass_streak == 0
    assert not q.record("x", 80)         # 1번 통과로는 아직 남음
    assert q.record("x", 85)             # 2번 연속 통과 → 빠짐


def test_review_queue_passing_new_item_is_not_queued():
    q = ReviewQueue()
    assert q.record("a", 95) is False
    assert len(q) == 0


def test_review_queue_falls_back_to_pending_when_all_done():
    q = ReviewQueue(gap=5)
    q.record("a", 10)
    assert q.next_item(["a"]) == "a"     # 새 문항이 없으면 기다리는 오답이라도
    assert ReviewQueue().next_item([]) is None


def test_review_queue_roundtrip():
    q = ReviewQueue(gap=2)
    q.record("a", 20)
    q.record("b", 20)
    r = ReviewQueue(gap=2)
    r.load(q.entries(), turn=q.turn)
    assert r.entries() == q.entries() and r.turn == q.turn


def test_xp_rules():
    assert xp_for_attempt(75) == 10
    assert xp_for_attempt(95) == 15
    assert xp_for_attempt(60) == 3
    assert xp_for_attempt(10) == 1
    assert xp_for_attempt(75, Level.WORD) == 15
    assert xp_for_attempt(95, Level.SENTENCE) == 30
    assert xp_for_attempt(80, review_cleared=True) == 15


def test_streak_rules():
    d = date(2026, 11, 29)
    assert next_streak(0, None, d) == 1
    assert next_streak(3, d, d) == 3
    assert next_streak(3, date(2026, 11, 28), d) == 4
    assert next_streak(3, date(2026, 11, 26), d) == 1
    with pytest.raises(ValueError):
        next_streak(3, date(2026, 11, 30), d)


def test_current_streak_display():
    d = date(2026, 11, 29)
    assert current_streak(4, date(2026, 11, 28), d) == 4
    assert current_streak(4, date(2026, 11, 27), d) == 0
    assert current_streak(0, None, d) == 0

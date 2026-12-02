"""레벨 진행: 2문항 통과 → 레벨 완료, 더 풀기, 건너뛰기, 다른 레벨 오답이 있어도 레슨 시작."""
from mouthlingo.learning import ReviewQueue, get_item, get_items
from mouthlingo.learning.lesson import LessonRunner, Phase
from mouthlingo.learning.levels import Grade
from mouthlingo.vision.decision import MouthFeatures, load_targets
from tests.test_integration import _run_until, _target_mouth

TARGETS = load_targets()
KO1 = ["ko-s-a", "ko-s-i", "ko-s-u"]


def _runner(ids=KO1, review=None, **kw):
    r = LessonRunner([get_item(i) for i in ids], TARGETS, review or ReviewQueue(gap=0),
                     neutral_width=0.55, prompt_seconds=0.1, sound_timeout=1.0,
                     hold_seconds=0.2, **kw)
    r.start(0.0)
    return r


def _pass_current(r, t):
    sid = r.sounds[0]
    return _run_until(r, lambda rr, _t: _target_mouth(sid), t)


def _fail_current(r, t):
    wrong = MouthFeatures(0.0, 0.3, 0.0, 1.0)  # 어느 소리와도 거리가 먼 입모양
    return _run_until(r, lambda rr, _t: wrong, t)


def test_two_passes_clear_level_once():
    r = _runner()
    t = _pass_current(r, 0.0)
    assert r.last_result.grade == Grade.PASS and not r.level_cleared
    assert r.next(t) == Phase.PROMPT
    t = _pass_current(r, t)
    assert r.level_cleared and r.passed_count == 2
    assert r.next(t) == Phase.LEVEL_CLEAR              # 결과 다음에 레벨 완료
    assert r.continue_level(t) == Phase.PROMPT          # 이 레벨 더 풀기 → 안 푼 문항
    assert r.current.id == "ko-s-u"
    t = _pass_current(r, t)
    assert r.next(t) == Phase.DONE                       # 레벨 완료는 한 번만, 문항이 없으면 끝


def test_skip_after_clear_on_retry_shows_level_clear():
    # 2문제 통과 뒤 결과 화면에서 '다시 하기' → 건너뛰기 해도 레벨 완료 화면은 나온다
    r = _runner()
    t = _pass_current(r, 0.0)
    r.next(t)
    t = _pass_current(r, t)
    assert r.level_cleared
    r.retry(t)
    assert r.phase == Phase.PROMPT
    assert r.skip(t) == Phase.LEVEL_CLEAR
    assert r.next(t) != Phase.LEVEL_CLEAR                # 한 번만


def test_pass_to_clear_setting():
    r = _runner(pass_to_clear=1)
    t = _pass_current(r, 0.0)
    assert r.next(t) == Phase.LEVEL_CLEAR


def test_failed_item_returns_in_same_level_after_clear():
    r = _runner()
    t = _fail_current(r, 0.0)
    assert r.last_result.grade != Grade.PASS and "ko-s-a" in r.review
    for _ in range(2):  # 다른 두 문항 통과 (실패한 문항이 먼저 다시 나오면 그것도 통과)
        r.next(t)
        t = _pass_current(r, t)
    assert r.level_cleared
    phase = r.next(t)
    if phase == Phase.LEVEL_CLEAR:
        phase = r.continue_level(t)
    ids = []
    while phase == Phase.PROMPT:
        ids.append(r.current.id)
        t = _pass_current(r, t)
        phase = r.next(t)
    assert phase == Phase.DONE
    assert "ko-s-a" not in r.review                      # 복습으로 다시 나와 통과했다
    assert {res.item.id for res in r.results} == set(KO1)


def test_skip_records_nothing_and_requeues():
    r = _runner()
    assert r.phase == Phase.PROMPT and r.current.id == "ko-s-a"
    assert r.skip(0.05) == Phase.PROMPT
    assert r.current.id == "ko-s-i"
    assert r.results == [] and r.last_result is None    # 점수·DB 기록 없음
    assert "ko-s-a" in r.review and r.skipped == ["ko-s-a"]
    assert r.progress > 0
    # 시도 중에도 건너뛸 수 있다
    t = 0.05
    while r.phase != Phase.ATTEMPT:
        r.feed(None, None, t)
        t += 1 / 30
    assert r.skip(t) == Phase.PROMPT and r.results == []


def test_review_from_other_level_does_not_end_lesson():
    q = ReviewQueue(gap=0)
    q.record("en-s-f", 30)                      # Lv1 오답이 언어별 큐에 남아 있음
    r = LessonRunner(get_items("en", 3), TARGETS, q, neutral_width=0.55)
    assert r.start(0.0) == Phase.PROMPT
    assert r.current.id != "en-s-f" and r.current.level == 3
    assert "en-s-f" in r.review                 # 다른 레벨 오답은 그대로 둔다


def test_review_queue_next_item_allowed():
    q = ReviewQueue(gap=0)
    q.record("x", 10)
    assert q.next_item(["a"]) == "x"
    assert q.next_item(["a"], allowed={"a"}) == "a"
    assert q.next_item([], allowed={"a"}) is None
    assert q.count_in({"a"}) == 0 and q.count_in({"x"}) == 1

"""통합 테스트: 특징 변환, 무표정 보정, 파이프라인, 레슨 진행기 (카메라·모델 불필요)."""
from pathlib import Path

import numpy as np
import pytest

from mouthlingo.learning import ReviewQueue, get_item, get_items
from mouthlingo.learning.items import all_items
from mouthlingo.learning.lesson import LessonRunner, Phase, item_sounds
from mouthlingo.learning.levels import Grade
from mouthlingo.vision.analysis import LipAnalyzer, LipFeatures
from mouthlingo.learning.lexicon import Lexicon, plan_word
from mouthlingo.vision.decision import MouthFeatures, load_targets, load_words
from mouthlingo.vision.features import NeutralCalibration, to_mouth_features
from mouthlingo.vision.pipeline import Pipeline
from tests.test_analysis import FakeLandmarker, _mouth_frame, make_landmarks

TARGETS = load_targets()


def lip(opening=0.05, width=0.6, roundness=0.1, prox=0.0, teeth=0.0):
    return LipFeatures(opening=opening, width=width, roundness=roundness, outer_opening=0.1,
                       lip_gap=opening, lower_lip_thickness=0.05, upper_lip_thickness=0.04,
                       teeth_lip_proximity=prox, teeth_ratio=teeth, face_size=200.0)


# ---------------------------------------------------------------- 변환
def test_to_mouth_features_conventions():
    m = to_mouth_features(lip(opening=0.3, width=0.6, roundness=1.4, prox=0.2, teeth=0.4),
                          neutral_width=0.5)
    assert m.opening == pytest.approx(0.5)      # 0.3 / 0.6
    assert m.width == pytest.approx(1.2)        # 0.6 / 0.5
    assert m.roundness == 1.0                   # 0~1 로 자름
    assert m.teeth == pytest.approx(0.8)        # 0.4 / 0.5
    with pytest.raises(ValueError):
        to_mouth_features(lip(), neutral_width=0)


def test_neutral_calibration_median_and_rejects_open_mouth():
    c = NeutralCalibration(seconds=1.0, min_samples=3)
    widths = [0.50, 0.52, 0.90, 0.51]
    for k, w in enumerate(widths):
        open_ = 0.3 if w == 0.90 else 0.02  # 입을 벌린 프레임은 버림
        c.add(lip(opening=open_, width=w), now=k * 0.2)
    assert not c.done
    assert c.add(None, now=1.2)
    assert c.value == pytest.approx(0.51)


# ---------------------------------------------------------------- 파이프라인
def test_pipeline_with_fake_landmarker():
    pts = make_landmarks(open_px=40, inner_width_px=120)
    p = Pipeline({}, analyzer=LipAnalyzer(landmarker=FakeLandmarker(pts)))
    p.target_mean = TARGETS["ko:a"].mean
    frame = _mouth_frame(pts, teeth_rows=15)
    res = p.process(frame, timestamp_ms=0, fps=30)
    assert res.image.shape == frame.shape
    assert res.lip is not None and isinstance(res.mouth, MouthFeatures)
    assert res.mouth.opening == pytest.approx(res.lip.opening / res.lip.width)
    assert not np.array_equal(res.image, frame)  # 오버레이가 그려짐

    none = Pipeline({}, analyzer=LipAnalyzer(landmarker=FakeLandmarker(None)))
    r2 = none.process(frame, timestamp_ms=0)
    assert r2.lip is None and r2.mouth is None


def test_pipeline_without_model_still_runs(tmp_path):
    p = Pipeline({"model": {"face_landmarker": str(tmp_path / "x.task")}})
    assert p.analyzer is None and p.error
    res = p.process(np.zeros((120, 160, 3), np.uint8))
    assert res.mouth is None and res.blurry  # 평평한 영상은 흐림으로 판정


# ---------------------------------------------------------------- 레슨
def test_every_item_has_targets():
    for it in all_items():
        assert item_sounds(it, TARGETS)


def _target_mouth(sound_id):
    return MouthFeatures.from_array(TARGETS[sound_id].mean)


def _run_until(runner, mouth_fn, t, dt=1 / 30, limit=20.0, stop=Phase.RESULT):
    end = t + limit
    while runner.phase != stop and t < end:
        runner.feed(lip(), mouth_fn(runner, t), t)
        t += dt
    return t


def test_lesson_calibrates_then_passes_sound():
    items = [get_item("ko-s-a"), get_item("ko-s-i")]
    r = LessonRunner(items, TARGETS, ReviewQueue(), calib_seconds=0.5, prompt_seconds=0.2)
    assert r.start(0.0) == Phase.CALIBRATING
    t = 0.0
    while r.phase == Phase.CALIBRATING:
        r.feed(lip(width=0.55), None, t)
        t += 1 / 30
    assert r.neutral_width == pytest.approx(0.55)
    assert r.phase == Phase.PROMPT and r.current.id == "ko-s-a"
    assert r.current_target(t) is not None

    t = _run_until(r, lambda rr, _t: _target_mouth("ko:a"), t)
    res = r.last_result
    assert res.grade == Grade.PASS and res.score >= 70 and res.wrong_segment is None
    assert r.progress == pytest.approx(0.5)

    r.next(t)
    assert r.current.id == "ko-s-i"


def test_lesson_sound_timeout_fails_and_requeues():
    items = [get_item("ko-s-u"), get_item("ko-s-i")]
    r = LessonRunner(items, TARGETS, ReviewQueue(gap=0), neutral_width=0.55,
                     prompt_seconds=0.1, sound_timeout=1.0)
    r.start(0.0)
    t = _run_until(r, lambda rr, _t: _target_mouth("ko:i"), 0.0)  # 우 대신 이
    res = r.last_result
    assert res.grade != Grade.PASS and res.wrong_segment
    assert "ko-s-u" in r.review


def _sound_runner(item_id, timeout=1.0):
    r = LessonRunner([get_item(item_id)], TARGETS, ReviewQueue(gap=0), neutral_width=0.55,
                     prompt_seconds=0.1, sound_timeout=timeout, hold_seconds=0.2)
    r.start(0.0)
    return r


def test_lesson_sound_key_miss_never_passes_on_timeout():
    # f 에서 치아만 빼고 나머지는 딱 맞음 → 점수는 80점이지만 핵심 입모양을 놓쳤으니 통과가 아님
    x = TARGETS["en:f"].mean.copy()
    x[3] -= 1.33 * TARGETS["en:f"].tol[3]
    r = _sound_runner("en-s-f")
    _run_until(r, lambda rr, _t: MouthFeatures.from_array(x), 0.0)
    res = r.last_result
    assert res.score < 70 and res.grade == Grade.ALMOST
    assert res.wrong_segment == "치아·아랫입술"
    assert "핵심 입모양을 놓쳤어요" in res.detail
    assert "en-s-f" in r.review  # 통과로 치지 않으니 복습에 다시 나온다


def test_lesson_sound_key_ok_still_passes():
    r = _sound_runner("en-s-f")
    _run_until(r, lambda rr, _t: _target_mouth("en:f"), 0.0)
    assert r.last_result.grade == Grade.PASS and "놓쳤어요" not in r.last_result.detail


def _run_blurry(runner, mouth_fn, t, blurry_fn, dt=1 / 30, limit=20.0):
    end = t + limit
    while runner.phase != Phase.RESULT and t < end:
        runner.feed(lip(), mouth_fn(runner, t), t, blurry=blurry_fn(t))
        t += dt
    return t


def test_blurry_frames_are_not_scored_sound():
    # 입모양은 정답이어도 화면이 계속 흐리면 채점하지 않는다
    r = _sound_runner("ko-s-a")
    _run_blurry(r, lambda rr, _t: _target_mouth("ko:a"), 0.0, lambda _t: True)
    res = r.last_result
    assert res.grade != Grade.PASS and res.score < 70
    assert res.wrong_segment == "화면이 흐려요"  # 얼굴 없음과 구분


def test_blurry_frames_are_skipped_then_scoring_resumes():
    # 처음 0.5초만 흐리고 그 뒤 선명해지면 정상적으로 통과
    r = _sound_runner("ko-s-a", timeout=3.0)
    _run_blurry(r, lambda rr, _t: _target_mouth("ko:a"), 0.0, lambda t: t < 0.6)
    assert r.last_result.grade == Grade.PASS


def test_blurry_frames_do_not_reset_hold():
    # 흐림 판정이 한 프레임 걸러 깜빡여도 선명한 프레임만으로 유지 시간이 쌓여 통과한다
    r = _sound_runner("ko-s-a", timeout=3.0)
    _run_blurry(r, lambda rr, _t: _target_mouth("ko:a"), 0.0, lambda t: int(t * 30) % 2 == 0)
    assert r.last_result.grade == Grade.PASS


def test_blur_threshold_fits_webcam():
    # 노트북 웹캠의 선명한 프레임 흐림 점수가 5.3~11.1 이라 기준은 그보다 낮아야 한다
    import yaml
    from mouthlingo.vision.preprocess import DEFAULT_BLUR_THRESHOLD
    from mouthlingo.vision.tuning import get_tunable
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "default.yaml", encoding="utf-8"))
    assert cfg["preprocess"]["blur_threshold"] == DEFAULT_BLUR_THRESHOLD == get_tunable("blur_threshold").default
    assert DEFAULT_BLUR_THRESHOLD < 5.3
    assert Pipeline({}, analyzer=LipAnalyzer(landmarker=FakeLandmarker(None))).blur_threshold == DEFAULT_BLUR_THRESHOLD


def test_blurry_frames_are_not_collected_for_words():
    r = _word_runner("en-w-fan")
    _run_blurry(r, _follow(), 0.0, lambda _t: True)
    res = r.last_result
    assert res.score == 0 and res.wrong_segment == "화면이 흐려요"


def test_lesson_word_dtw():
    item = get_item("ko-w-oi")  # round → spread
    r = LessonRunner([item], TARGETS, neutral_width=0.55, prompt_seconds=0.1,
                     seconds_per_viseme=0.6)
    r.start(0.0)

    def mouth(rr, t):
        if rr.phase != Phase.ATTEMPT:
            return None
        return _target_mouth(rr.sounds[rr.current_index(t)])

    t = _run_until(r, mouth, 0.0)
    assert r.last_result.score >= 70
    assert r.next(t) == Phase.DONE


def _word_runner(item_id):
    r = LessonRunner([get_item(item_id)], TARGETS, neutral_width=0.55, prompt_seconds=0.1,
                     seconds_per_viseme=0.6)
    r.start(0.0)
    return r


def _follow(break_sound=None):
    """화면 가이드를 그대로 따라 하되, break_sound 구간에서는 핵심 차원만 틀리게."""
    def mouth(rr, t):
        if rr.phase != Phase.ATTEMPT:
            return None
        sid = rr.sounds[rr.current_index(t)]
        x = TARGETS[sid].mean.copy()
        if sid == break_sound:
            k = TARGETS[sid].key_index
            x[k] = TARGETS[sid].mean[k] - 3 * TARGETS[sid].tol[k]
        return MouthFeatures.from_array(x)
    return mouth


def test_lesson_word_key_miss_caps_at_almost():
    # fan 에서 f 의 치아만 빼고 나머지는 그대로 → 고치기 전에는 90점대 "통과"
    r = _word_runner("en-w-fan")
    _run_until(r, _follow(break_sound="en:f"), 0.0)
    res = r.last_result
    assert res.score < 70 and res.grade != Grade.PASS
    assert res.wrong_segment == "/f/ (F)"  # 영어 단어는 CMU 음소 구간으로 알려 준다
    assert "핵심 입모양" in res.detail
    assert "en-w-fan" in r.review  # 통과로 치지 않으니 복습에 다시 나온다


def test_lesson_sentence_key_miss_caps_at_almost():
    r = _word_runner("en-t-thankyou")
    _run_until(r, _follow(break_sound="en:f"), 0.0, limit=60.0)
    assert r.last_result.score < 70 and r.last_result.grade != Grade.PASS


def test_lesson_word_key_ok_still_passes():
    r = _word_runner("en-w-fan")
    _run_until(r, _follow(), 0.0)
    assert r.last_result.grade == Grade.PASS and "핵심 입모양" not in r.last_result.detail


def test_word_items_come_from_words_json():
    words = load_words()
    ids = {w["id"] for w in words.values()}
    for lang in ("ko", "ja", "en"):
        for it in get_items(lang, 2):
            assert it.id in ids and it.sounds and it.key is not None
    assert {it.id for lang in ("ko", "ja", "en") for it in get_items(lang, 2)} == ids


def test_english_words_use_cmu_dictionary():
    lex = Lexicon.default()
    for it in get_items("en", 2):
        plan = plan_word(it.text, lex, available=TARGETS.keys())
        assert list(it.sounds) == plan.visemes and list(it.key) == plan.key
        assert it.reading == plan.ipa
    assert get_item("en-w-fan").sounds == ("en:f", "en:ae")  # F AE N, n 은 채점 안 함


def test_english_word_result_names_phoneme_segment():
    r = _word_runner("en-w-very")
    _run_until(r, _follow(break_sound="en:r"), 0.0)
    res = r.last_result
    assert res.grade != Grade.PASS and res.wrong_segment == "/ɹ/ (R)"
    assert "/ɹ/ (R) 구간:" in res.detail and "/v/ (V)" in res.detail


def test_non_key_sound_in_word_uses_words_json_key():
    # 오이 는 '오'만 핵심. '이'를 틀려도 핵심 입모양 실패로 69점 제한을 받지 않는다
    assert get_item("ko-w-oi").key == (0,)
    r = _word_runner("ko-w-oi")
    _run_until(r, _follow(break_sound="ko:i"), 0.0)
    assert "핵심 입모양" not in r.last_result.detail


def test_lesson_word_without_face():
    r = LessonRunner([get_item("en-w-fan")], TARGETS, neutral_width=0.55, prompt_seconds=0.1)
    r.start(0.0)
    _run_until(r, lambda rr, t: None, 0.0)
    assert r.last_result.score == 0 and r.last_result.wrong_segment == "얼굴 인식"


def test_lesson_all_levels_have_items():
    for lang in ("ko", "ja", "en"):
        for lv in (1, 2, 3):
            assert get_items(lang, lv)


def test_count_syllables_per_language():
    from mouthlingo.learning.items import Item
    from mouthlingo.learning.levels import Level
    from mouthlingo.learning.lesson import count_syllables

    def it(lang, text):
        return Item(id="x", language=lang, level=Level(2), text=text)
    assert count_syllables(it("ko", "바나나")) == 3
    assert count_syllables(it("ja", "きょう")) == 2  # 작은 ょ 는 박자에 안 셈
    assert count_syllables(it("en", "fan")) == 1
    assert count_syllables(it("en", "Don't slam the door.")) == 4
    assert count_syllables(it("en", ""), n_visemes=6) == 3


def test_word_time_follows_syllables():
    item = get_item("en-w-fan")  # 1음절, viseme 2개
    r = LessonRunner([item], TARGETS, neutral_width=0.55, prompt_seconds=0.1,
                     seconds_per_syllable=3.0)
    r.start(0.0)
    r.feed(None, None, 0.2)
    assert r.attempt_duration() == pytest.approx(3.0 + 0.8)
    assert r.viseme_seconds == pytest.approx(1.5)


def test_hold_seconds_uses_measured_fps():
    r = LessonRunner([get_item("ko-s-a")], TARGETS, neutral_width=0.55, prompt_seconds=0.0,
                     hold_seconds=0.2)
    r.start(0.0)
    t = 0.0
    for _ in range(80):  # 15 FPS 로 들어오는 프레임
        t += 1 / 15
        r.feed(None, None, t)
    assert r.hold_frames_now() == 3  # 0.2초 × 15 FPS


def test_prompt_waits_for_audio_then_starts():
    r = LessonRunner([get_item("ko-s-a")], TARGETS, neutral_width=0.55, prompt_seconds=2.5)
    r.start(0.0)
    r.hold_prompt = True  # 예시 음성 재생 중
    assert r.feed(None, None, 5.0) is None and r.phase == Phase.PROMPT
    assert r.time_left(5.0) == pytest.approx(2.5)
    r.release_prompt(6.0)  # 재생 끝
    assert r.feed(None, None, 6.3) is None
    assert r.feed(None, None, 6.0 + r.after_audio_seconds + 0.01) == "attempt"


def test_prompt_hold_has_safety_limit():
    r = LessonRunner([get_item("ko-s-a")], TARGETS, neutral_width=0.55, prompt_seconds=2.5)
    r.start(0.0)
    r.hold_prompt = True
    assert r.feed(None, None, r.max_listen_seconds + 0.1) == "attempt"

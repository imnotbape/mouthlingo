"""FFT 말 리듬 점수 (vision.rhythm) 와 레슨 연결 테스트."""
import numpy as np
import pytest

from mouthlingo.learning import get_item
from mouthlingo.learning.lesson import LessonRunner, Phase
from mouthlingo.vision import rhythm as R
from mouthlingo.vision.decision import MouthFeatures, load_targets
from tests.test_integration import _run_until

TARGETS = load_targets()
SOUNDS = ["ko:a", "ko:m", "ko:a", "ko:m", "ko:a", "ko:m"]  # 아-음 반복 → 뚜렷한 리듬
SPV = 0.5


def test_dominant_frequency_of_sine():
    t = np.arange(0, 4, 1 / 30)
    f, m = R.band_spectrum(0.3 + 0.2 * np.sin(2 * np.pi * 2.0 * t))
    assert R.dominant_frequency(f, m) == pytest.approx(2.0, abs=0.15)
    assert f.min() >= R.BAND[0] and f.max() <= R.BAND[1]


def test_resample_uniform_irregular_times():
    t = [0.0, 0.05, 0.2, 0.3]
    x = [0.0, 0.5, 2.0, 3.0]
    u = R.resample_uniform(t, x, rate_hz=10, duration=0.5)
    np.testing.assert_allclose(u, [0.0, 1.0, 2.0, 3.0, 3.0, 3.0])
    with pytest.raises(ValueError):
        R.resample_uniform([], [])


def test_reference_follows_lesson_timetable():
    ref = R.reference_opening(SOUNDS, TARGETS, SPV, smooth_seconds=0)
    rate = R.RATE_HZ
    assert ref[0] == pytest.approx(TARGETS["ko:m"].mean[0])          # 앞 0.4초는 쉬는 입
    mid_first = int((R.LEAD_SECONDS + SPV / 2) * rate)
    assert ref[mid_first] == pytest.approx(TARGETS["ko:a"].mean[0])
    mid_second = int((R.LEAD_SECONDS + 1.5 * SPV) * rate)
    assert ref[mid_second] == pytest.approx(TARGETS["ko:m"].mean[0])
    assert len(ref) == int(round((SPV * len(SOUNDS) + 2 * R.LEAD_SECONDS) * rate)) + 1


def test_same_rhythm_scores_high():
    ref = R.reference_opening(SOUNDS, TARGETS, SPV)
    rs = R.compare_rhythm(ref, ref)
    assert rs.score == pytest.approx(100.0, abs=0.5)
    assert rs.user_hz == pytest.approx(rs.ref_hz)
    # 아-음 한 쌍이 1초 → 주 리듬 약 1 Hz
    assert rs.ref_hz == pytest.approx(1.0 / (2 * SPV), abs=0.2)


def test_wrong_speed_and_no_motion_score_lower():
    ref = R.reference_opening(SOUNDS, TARGETS, SPV)
    same = R.compare_rhythm(ref, ref).score
    fast = R.reference_opening(SOUNDS * 2, TARGETS, SPV / 2, duration=(len(ref) - 1) / R.RATE_HZ)
    rs_fast = R.compare_rhythm(fast[: len(ref)], ref)
    assert rs_fast.user_hz > rs_fast.ref_hz * 1.5
    assert rs_fast.score < same - 25
    still = np.full_like(ref, 0.3) + np.random.default_rng(0).normal(0, 0.002, len(ref))
    rs_still = R.compare_rhythm(still, ref)
    assert rs_still.motion < 0.2 and rs_still.score < 20


def test_flat_reference_has_no_rhythm():
    ref = R.reference_opening(["ko:a", "ko:a"], TARGETS, SPV, rest=TARGETS["ko:a"].mean[0])
    assert R.compare_rhythm(ref, ref) is None


def test_score_rhythm_with_jittered_webcam_times():
    rng = np.random.default_rng(1)
    dur = SPV * len(SOUNDS) + 2 * R.LEAD_SECONDS
    t = np.cumsum(rng.uniform(1 / 40, 1 / 20, 200))
    t = t[t <= dur]
    ref = R.reference_opening(SOUNDS, TARGETS, SPV)
    tu = np.arange(len(ref)) / R.RATE_HZ
    openings = np.interp(t, tu, ref)
    rs = R.score_rhythm(t, openings, SOUNDS, TARGETS, SPV, dur)
    assert rs is not None and rs.score > 90
    d = rs.to_dict()
    assert set(d) == {"score", "similarity", "rate_match", "motion", "user_hz", "ref_hz"}
    assert "리듬" in rs.summary()
    assert R.score_rhythm(t[:3], openings[:3], SOUNDS, TARGETS, SPV) is None


def test_lesson_sentence_records_rhythm():
    item = get_item("ko-t-oi")  # 오 → 이 → 음 → 아 (벌림이 오르내림)
    r = LessonRunner([item], TARGETS, neutral_width=0.55, prompt_seconds=0.1,
                     seconds_per_viseme=0.6)
    r.start(0.0)

    def mouth(rr, t):
        if rr.phase != Phase.ATTEMPT:
            return None
        return MouthFeatures.from_array(TARGETS[rr.sounds[rr.current_index(t)]].mean)

    _run_until(r, mouth, 0.0)
    res = r.last_result
    assert res.rhythm is not None and res.rhythm.score > 60
    assert res.features["rhythm"]["score"] == pytest.approx(round(res.rhythm.score, 1))
    assert "리듬" in res.detail


def test_lesson_sound_level_has_no_rhythm():
    from tests.test_integration import lip  # noqa: F401  (같은 헬퍼 사용)
    r = LessonRunner([get_item("ko-s-a")], TARGETS, neutral_width=0.55, prompt_seconds=0.1,
                     sound_timeout=0.5)
    r.start(0.0)
    _run_until(r, lambda rr, t: None, 0.0)
    assert r.last_result.rhythm is None and "rhythm" not in r.last_result.features

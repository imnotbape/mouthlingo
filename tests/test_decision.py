"""decision 모듈 테스트. 실제 카메라 없이 합성 특징 시퀀스로 확인한다."""
import numpy as np
import pytest

from mouthlingo.vision.decision import (
    FEATURE_NAMES,
    MouthFeatures,
    SoundJudge,
    distance_to_score,
    dtw,
    dtw_distance,
    grade_of,
    load_targets,
    load_words,
    score_sound,
    score_word,
    score_word_by_id,
)

rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def targets():
    return load_targets()


def hold(vec, n):
    return np.tile(np.asarray(vec, dtype=float), (n, 1))


def noisy(seq, scale=0.02):
    return seq + rng.normal(0, scale, seq.shape)


# ---------------------------------------------------------------- 데이터
def test_targets_cover_all_languages(targets):
    need = (
        [f"ko:{s}" for s in ("a", "eo", "o", "u", "eu", "i")]
        + [f"ja:{s}" for s in ("a", "i", "u", "e", "o")]
        + [f"en:{s}" for s in ("f", "v", "th", "r", "l", "w", "i", "ih", "ae", "e")]
    )
    for sid in need:
        t = targets[sid]
        assert t.mean.shape == (4,) and t.tol.shape == (4,)
        assert np.all(t.tol > 0)
        assert all(k in FEATURE_NAMES for k in t.key)


def test_words_use_known_visemes(targets):
    for wid, w in load_words().items():
        assert all(v in targets for v in w["visemes"]), wid
        assert all(0 <= k < len(w["visemes"]) for k in w["key"]), wid


def test_features_dataclass_roundtrip():
    f = MouthFeatures(0.1, 1.0, 0.5, 0.3)
    assert MouthFeatures.from_array(f.to_array()) == f


# ---------------------------------------------------------------- 점수
def test_score_thresholds():
    assert distance_to_score(0) == 100
    assert distance_to_score(1.0) == pytest.approx(70)
    assert distance_to_score(10) == 0
    assert grade_of(85) == "pass"
    assert grade_of(60) == "close"
    assert grade_of(30) == "retry"
    assert grade_of(85, key_ok=False) == "close"


def test_exact_target_scores_100(targets):
    t = targets["ko:a"]
    r = score_sound(t.mean, t)
    assert r.score == 100 and r.passed


def test_wrong_vowel_scores_low(targets):
    r = score_sound(targets["ko:i"].mean, targets["ko:u"])
    assert r.grade == "retry"
    assert not r.key_ok


def test_key_feature_failure_blocks_pass(targets):
    t = targets["en:f"]
    x = t.mean.copy()
    x[3] -= 1.3 * t.tol[3]  # 치아만 조금 벗어남 (핵심 차원)
    r = score_sound(x, t)
    assert r.score >= 70
    assert not r.key_ok and r.grade == "close"
    assert r.worst_feature == "teeth"


# ---------------------------------------------------------------- 실시간 판정
def test_judge_passes_after_hold_frames(targets):
    t = targets["ko:o"]
    judge = SoundJudge(t, hold_frames=8)
    states = [judge.update(f).state for f in noisy(hold(t.mean, 12), 0.01)]
    assert states[0] == "holding"
    assert states[-1] == "passed"
    assert states.index("passed") == 7


def test_judge_hysteresis_no_flicker(targets):
    """점수가 65점 근처(enter 70과 exit 60 사이)에서 흔들려도 holding이 유지된다."""
    t = targets["ko:a"]
    judge = SoundJudge(t, hold_frames=1000, alpha=1.0)
    judge.update(t.mean)  # 100점으로 진입
    off = t.mean + t.tol * 1.17  # r≈1.17 → 약 65점
    states = []
    for k in range(20):
        x = off if k % 2 else off * 0.99
        states.append(judge.update(x).state)
    assert set(states) == {"holding"}
    assert judge.update(targets["ko:u"].mean).state == "searching"


def test_judge_resets_when_face_lost(targets):
    t = targets["ko:i"]
    judge = SoundJudge(t, hold_frames=5)
    for f in hold(t.mean, 3):
        judge.update(f)
    s = judge.update(None)
    assert s.state == "searching" and s.hold == 0


# ---------------------------------------------------------------- DTW
def test_dtw_identical_is_zero():
    a = np.array([0.0, 1.0, 2.0])
    assert dtw_distance(a, a) == 0.0


def test_dtw_time_stretch_invariant():
    a = np.array([0.0, 1.0, 2.0, 1.0])
    b = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0])
    assert dtw_distance(a, b) == 0.0
    assert dtw_distance(a, b[::-1]) > 0


def test_dtw_path_is_monotonic_and_complete():
    cost = rng.random((7, 5))
    total, path, _ = dtw(cost)
    assert path[0] == (0, 0) and path[-1] == (6, 4)
    for (i0, j0), (i1, j1) in zip(path, path[1:]):
        assert 0 <= i1 - i0 <= 1 and 0 <= j1 - j0 <= 1
    assert total == pytest.approx(sum(cost[i, j] for i, j in path))


def test_dtw_window_matches_full_on_diagonal():
    a = np.linspace(0, 1, 10)
    assert dtw_distance(a, a, window=2) == 0.0


# ---------------------------------------------------------------- 단어 모드
def make_word(targets, visemes, lengths, scale=0.015):
    seq = np.vstack([hold(targets[v].mean, n) for v, n in zip(visemes, lengths)])
    return noisy(seq, scale)


def test_word_correct_passes_any_speed(targets):
    vis = ["en:f", "en:aa", "en:i", "en:v"]
    for lengths in ([5, 5, 5, 5], [3, 12, 4, 9]):  # 빠르게, 느리고 고르지 않게
        r = score_word_by_id(make_word(targets, vis, lengths), "en:five", targets=targets)
        assert r.passed, (lengths, r.score)
        assert [s.sound_id for s in r.segments] == vis


def test_word_finds_wrong_sound(targets):
    """five를 f 대신 p처럼(입술 닫고 치아 없음) 발음하면 첫 구간이 틀린 소리로 나온다."""
    p_like = [0.0, 1.0, 0.30, 0.05]
    seq = np.vstack(
        [hold(p_like, 6), hold(targets["en:aa"].mean, 6), hold(targets["en:i"].mean, 6),
         hold(targets["en:v"].mean, 6)]
    )
    r = score_word_by_id(noisy(seq), "en:five", targets=targets)
    worst = r.worst_segment
    assert worst.sound_id == "en:f"
    assert not worst.key_ok and not r.key_ok
    assert not r.passed
    assert worst.score < min(s.score for s in r.segments[1:])


def test_word_segment_frames_follow_user_timing(targets):
    vis = ["ko:a", "ko:i"]
    r = score_word(make_word(targets, vis, [4, 10], 0.0), vis, targets, key=[0, 1])
    assert r.segments[0].frames == (0, 3)
    assert r.segments[1].frames == (4, 13)


def test_word_totally_wrong_is_retry(targets):
    seq = hold(targets["ko:u"].mean, 12)
    r = score_word_by_id(seq, "ko:아이", targets=targets)
    assert r.grade == "retry"

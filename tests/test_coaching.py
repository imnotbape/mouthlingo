"""소리별 코칭: 어떤 특징이 어느 쪽으로 틀렸는지 → 소리에 맞는 고칠 말."""
import numpy as np
import pytest

from mouthlingo.learning import get_item
from mouthlingo.learning.coaching import (
    GENERIC, HintTracker, SOUND_TIPS, coach_sound, coach_word, diagnose, tip_text,
)
from mouthlingo.learning.lesson import LessonRunner, Phase
from mouthlingo.learning.personal import personal_targets
from mouthlingo.services import gemini
from mouthlingo.vision.decision import FEATURE_NAMES, MouthFeatures, load_targets, score_word

TARGETS = load_targets()


def shifted(sound_id, **delta):
    """목표 평균에서 특징 일부를 허용오차의 몇 배만큼 옮긴 입모양."""
    t = TARGETS[sound_id]
    x = t.mean.copy()
    for name, k in delta.items():
        i = FEATURE_NAMES.index(name)
        x[i] += k * t.tol[i]
    return MouthFeatures.from_array(x)


def test_every_target_sound_has_some_specific_tip():
    for sid in TARGETS:
        assert sid in SOUND_TIPS, sid


@pytest.mark.parametrize("sid, feature, k, expect", [
    ("ko:a", "opening", -2.5, "더 크게 벌려요"),
    ("ko:u", "roundness", -2.5, "동그랗게 모아"),
    ("ko:o", "roundness", -2.5, "동그랗게 모아요"),
    ("ko:i", "width", -2.5, "옆으로 더 당겨요"),
    ("ko:eu", "roundness", 2.5, "평평하게"),
    ("ja:u", "roundness", 2.5, "내밀지 말고"),
    ("en:f", "teeth", -2.5, "윗니를 아랫입술에 살짝 대요"),
    ("en:v", "teeth", -2.5, "윗니를 아랫입술에 살짝 대요"),
    ("en:th", "teeth", -2.5, "혀끝을 윗니와 아랫니 사이로"),
    ("en:p", "opening", 2.5, "두 입술을 꼭 붙여요"),
])
def test_diagnose_gives_sound_specific_tip(sid, feature, k, expect):
    tips = diagnose(shifted(sid, **{feature: k}), TARGETS[sid])
    assert tips and tips[0].feature == feature
    assert expect in tips[0].text
    assert tips[0].too_big == (k > 0)


def test_on_target_has_no_tips():
    for sid, t in TARGETS.items():
        assert diagnose(MouthFeatures.from_array(t.mean), t) == []


def test_key_feature_comes_first():
    # 우: roundness(핵심)는 조금, teeth(핵심 아님)는 많이 틀림 → 핵심 먼저
    tips = diagnose(shifted("ko:u", roundness=-1.5, teeth=3.0), TARGETS["ko:u"])
    assert [t.feature for t in tips] == ["roundness", "teeth"]


def test_generic_fallback():
    assert tip_text("xx:none", "opening", too_big=False) == GENERIC["opening"][1]


def test_coach_sound_uses_best_frames():
    t = TARGETS["en:f"]
    # 대부분은 엉망이고, 가장 잘 한 순간에도 윗니가 모자람
    frames = [shifted("en:f", opening=4, teeth=-3)] * 20 + [shifted("en:f", teeth=-2)] * 10
    c = coach_sound(frames, t, passed=False)
    assert c.tips and c.tips[0].feature == "teeth"
    assert "윗니를 아랫입술에" in c.text()


def test_coach_sound_passed_is_praise_or_polish():
    t = TARGETS["ko:a"]
    good = coach_sound([MouthFeatures.from_array(t.mean)] * 10, t, passed=True)
    assert good.ok and "잘 맞았어요" in good.lines()[0]
    polish = coach_sound([shifted("ko:a", opening=-0.8)] * 10, t, passed=True)
    assert polish.tips and polish.tips[0].text.startswith("더 좋아지려면")


def test_coach_sound_not_held_long_enough():
    t = TARGETS["ko:a"]
    c = coach_sound([MouthFeatures.from_array(t.mean)] * 10, t, passed=False)
    assert c.ok and "유지" in c.lines()[0]


def test_coach_word_names_the_wrong_sound():
    sounds = ["ko:o", "ko:i"]  # 오이
    seq = [shifted("ko:o", roundness=-3, width=2.5)] * 12 + [MouthFeatures.from_array(TARGETS["ko:i"].mean)] * 12
    x = np.array([f.to_array() for f in seq])
    ws = score_word(x, sounds, TARGETS, key=[0, 1])
    c = coach_word(x, ws, TARGETS)
    assert c.tips and c.tips[0].sound_id == "ko:o"
    assert c.lines()[0].startswith("‘오’ 부분:")


def test_personal_targets_are_used():
    mine = personal_targets(TARGETS, {"a": {"mean": [0.5, 1.0, 0.6, 0.2], "std": [0, 0, 0, 0]}})
    t = mine["ko:a"]
    # 기본 목표(0.75)보다 작게 벌려도 내 입모양(0.5) 기준이면 문제없음
    c = coach_sound([MouthFeatures(0.5, 1.0, 0.6, 0.2)] * 10, t, passed=True)
    assert c.ok and c.personal
    c2 = coach_sound([MouthFeatures(0.2, 1.0, 0.6, 0.2)] * 10, t, passed=False)
    assert c2.tips[0].feature == "opening" and "(등록한 내 입모양 기준)" in c2.text()


def test_hint_tracker_is_stable():
    t = TARGETS["ko:a"]
    h = HintTracker(stable=4)
    bad = shifted("ko:a", opening=-3)
    texts = [h.update(bad, t) for _ in range(10)]
    assert texts[0] == ""  # 바로 바꾸지 않음
    assert "더 크게 벌려요" in texts[-1]
    # 한 프레임 튀어도 그대로
    assert "더 크게 벌려요" in h.update(MouthFeatures.from_array(t.mean), t)
    for _ in range(30):
        last = h.update(MouthFeatures.from_array(t.mean), t)
    assert last == HintTracker.GOOD
    # 목표 소리가 바뀌면 새로 시작
    assert h.update(bad, TARGETS["ko:i"]) == ""


def test_lesson_runner_gives_live_hint_and_coaching():
    r = LessonRunner([get_item("ko-s-u")], TARGETS, neutral_width=0.55,
                     prompt_seconds=0.0, sound_timeout=1.5)
    r.start(0.0)
    t, hints = 0.0, set()
    wrong = shifted("ko:u", roundness=-3)  # 입술을 안 모음
    while r.phase != Phase.RESULT and t < 5:
        r.feed(None, wrong, t)
        if r.phase == Phase.ATTEMPT and r.live_hint:
            hints.add(r.live_hint)
        t += 1 / 30
    assert any("동그랗게" in h for h in hints)
    res = r.last_result
    assert res.coaching is not None and res.coaching.tips[0].feature == "roundness"
    assert res.coaching.tips[0].code == "ko:u roundness-"


def test_lesson_word_result_has_coaching():
    r = LessonRunner([get_item("ko-w-oi")], TARGETS, neutral_width=0.55, prompt_seconds=0.1,
                     seconds_per_viseme=0.6)
    r.start(0.0)
    t = 0.0
    while r.phase != Phase.RESULT and t < 10:
        m = None
        if r.phase == Phase.ATTEMPT:
            m = MouthFeatures.from_array(TARGETS[r.sounds[r.current_index(t)]].mean)
        r.feed(None, m, t)
        t += 1 / 30
    assert r.last_result.coaching is not None and r.last_result.coaching.word


def test_offline_feedback_uses_tips():
    msg = gemini.offline_feedback("우", 45, "입술 둥글기", tips=["입술을 더 동그랗게 모아 앞으로 내밀어요"])
    assert "• 입술을 더 동그랗게 모아 앞으로 내밀어요" in msg
    assert gemini.offline_feedback("apple", 90) == gemini.offline_feedback("apple", 90, tips=None)


def test_gemini_prompt_carries_tips():
    sent = {}

    class Resp:
        text = "입술을 빨대 물듯 모아 보세요."

    class Models:
        def generate_content(self, model, contents, config=None):
            sent["prompt"] = contents[0]
            return Resp()

    class Client:
        models = Models()

    out = gemini.feedback_text("f", 40, "f", tips=["윗니를 아랫입술에 살짝 대요"], client=Client())
    assert out == Resp.text
    assert "윗니를 아랫입술에 살짝 대요" in sent["prompt"]

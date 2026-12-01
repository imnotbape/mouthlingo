import numpy as np
import pytest

from mouthlingo.learning import personal
from mouthlingo.vision.analysis import compute_lip_features
from mouthlingo.vision.decision import load_targets, score_sound
from tests.test_analysis import make_landmarks

TARGETS = load_targets()


def test_every_shape_sound_exists():
    for s in personal.SHAPES:
        for sid in s.sounds:
            assert sid in TARGETS, sid


def test_personal_targets_override_mean_and_keep_others():
    shapes = {"a": {"mean": [0.3, 1.0, 0.3, 0.1], "std": [0.1, 0.0, 0.0, 0.0]}}
    t = personal.personal_targets(TARGETS, shapes)
    assert t["ko:a"].mean.tolist() == [0.3, 1.0, 0.3, 0.1] and t["ja:a"].mean[0] == 0.3
    assert t["ko:a"].tol[0] == pytest.approx(max(TARGETS["ko:a"].tol[0], 0.25))
    assert t["ko:a"].key == TARGETS["ko:a"].key
    assert t["en:f"] is TARGETS["en:f"]  # 등록 안 한 소리는 기본값
    assert TARGETS["ko:a"].mean[0] == 0.75  # 원본은 그대로
    assert score_sound([0.3, 1.0, 0.3, 0.1], t["ko:a"]).score > 95


def test_registration_runs_all_shapes_and_sets_neutral(monkeypatch):
    monkeypatch.setattr(personal, "MIN_FRAMES", 3)
    reg = personal.ShapeRegistration(ready_seconds=0.5, record_seconds=1.0)
    closed = compute_lip_features(make_landmarks(open_px=4, width_px=110))
    t, events = 0.0, []
    while not reg.done and t < 60:
        lip = None if 2.05 < t < 2.95 else closed  # 두 번째 입모양 재는 중 얼굴이 사라짐 → 다시
        e = reg.feed(lip, t)
        if e:
            events.append(e)
        t += 0.1
    assert reg.done and set(reg.results) == {s.key for s in personal.SHAPES}
    assert "retry" in events and events[-1] == "done"
    assert reg.neutral_width == pytest.approx(closed.width)
    assert reg.results["closed"]["mean"][1] == pytest.approx(1.0, abs=1e-3)  # 무표정 입 폭 기준 width = 1

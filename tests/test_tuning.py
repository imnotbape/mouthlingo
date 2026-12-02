"""개발 모드 값 목록(vision.tuning), OpenCV 트랙바 패널, 레슨 판정 값 반영 테스트."""
import types

import numpy as np
import pytest
import yaml

from mouthlingo.learning import get_item
from mouthlingo.learning.lesson import LessonRunner
from mouthlingo.vision import tuning
from mouthlingo.vision.decision import load_targets
from mouthlingo.vision.pipeline import Pipeline


class FakeCV:
    """cv2 트랙바 함수 흉내 (화면 없이)."""

    def __init__(self):
        self.windows, self.bars = [], {}

    def namedWindow(self, name):
        self.windows.append(name)

    def createTrackbar(self, name, window, value, count, onchange):
        self.bars[name] = {"pos": value, "max": count}

    def getTrackbarPos(self, name, window):
        return self.bars[name]["pos"]

    def setTrackbarPos(self, name, window, pos):
        self.bars[name]["pos"] = pos


def test_tick_roundtrip_and_clamp():
    for t in tuning.TUNABLES:
        assert t.lo <= t.default <= t.hi
        for tick in (0, t.ticks // 2, t.ticks):
            assert t.to_tick(t.from_tick(tick)) == tick
        assert t.from_tick(-5) == t.lo and t.from_tick(10**6) == t.hi
    clip = tuning.get_tunable("clahe_clip")
    assert clip.from_tick(clip.to_tick(2.0)) == pytest.approx(2.0)
    assert clip.fmt(2.0) == "2.0" and tuning.get_tunable("clahe_tile").fmt(8) == "8"


def test_judge_exit_never_above_enter():
    obj = types.SimpleNamespace(judge_enter=70, judge_exit=60)
    assert tuning.write_value(obj, tuning.get_tunable("judge_exit"), 85) == 70
    assert obj.judge_exit == 70
    tuning.write_value(obj, tuning.get_tunable("judge_enter"), 55)
    assert obj.judge_enter == 55 and obj.judge_exit == 55


def test_trackbar_panel_changes_pipeline():
    pipe = Pipeline({}, analyzer=None, lazy=True)
    cv = FakeCV()
    panel = tuning.TrackbarPanel(pipe, cv=cv)
    assert cv.windows == [panel.WINDOW]
    assert set(cv.bars) == {"clahe_clip", "clahe_tile", "gamma", "blur_threshold",
                            "dark_threshold"}  # 레슨 없음
    clip = tuning.get_tunable("clahe_clip")
    assert cv.bars["clahe_clip"]["pos"] == clip.to_tick(pipe.clahe_clip)
    assert panel.poll() == {}

    cv.bars["clahe_clip"]["pos"] = clip.to_tick(4.0)
    cv.bars["clahe_tile"]["pos"] = tuning.get_tunable("clahe_tile").to_tick(4)
    changed = panel.poll()
    assert changed == {"clahe_clip": pytest.approx(4.0), "clahe_tile": 4}
    assert pipe.clahe_clip == pytest.approx(4.0) and pipe.clahe_tile == 4
    assert any(line.startswith("clahe_clip=4.0") for line in panel.lines())


def test_trackbar_panel_with_lesson_clamps_exit():
    lesson = types.SimpleNamespace(judge_enter=70, judge_exit=60, judge_alpha=0.4,
                                   hold_seconds=0.2, sound_timeout=10.0,
                                   seconds_per_syllable=3.0)
    cv = FakeCV()
    panel = tuning.TrackbarPanel(Pipeline({}, lazy=True), lesson=lesson, cv=cv)
    ex = tuning.get_tunable("judge_exit")
    cv.bars["judge_exit"]["pos"] = ex.to_tick(80)
    panel.poll()
    assert lesson.judge_exit == 70
    assert cv.bars["judge_exit"]["pos"] == ex.to_tick(70)  # 트랙바도 되돌림


def test_pipeline_uses_tile_and_gamma():
    pipe = Pipeline({"preprocess": {"clahe_tile": 4, "gamma": 1.5}}, lazy=True)
    pipe._need_analyzer = False  # 모델 없이 전처리만
    frame = np.full((48, 64, 3), 60, np.uint8)
    frame[:, 32:] = 120
    dark = pipe.process(frame, timestamp_ms=0).image
    pipe.gamma = 1.0
    pipe.lighting = "none"
    plain = pipe.process(frame, timestamp_ms=33).image
    assert dark.mean() > plain.mean()  # 감마 1.5 → 밝아짐


def _plain_pipeline(cfg=None):
    pipe = Pipeline(cfg or {}, lazy=True)
    pipe._need_analyzer = False  # 모델 없이 전처리만
    return pipe


def test_dark_frame_warning():
    pipe = _plain_pipeline()
    assert pipe.dark_threshold == 60
    dark = pipe.process(np.full((180, 320, 3), 20, np.uint8), timestamp_ms=0)
    bright = pipe.process(np.full((180, 320, 3), 150, np.uint8), timestamp_ms=33)
    assert dark.dark and dark.brightness == pytest.approx(20, abs=1)
    assert not bright.dark


def test_dark_threshold_from_config_and_trackbar():
    pipe = _plain_pipeline({"preprocess": {"dark_threshold": 10}})
    frame = np.full((180, 320, 3), 20, np.uint8)
    assert not pipe.process(frame, timestamp_ms=0).dark       # 기준 10 → 밝기 20 은 괜찮음
    cv = FakeCV()
    panel = tuning.TrackbarPanel(pipe, cv=cv)
    t = tuning.get_tunable("dark_threshold")
    cv.bars["dark_threshold"]["pos"] = t.to_tick(30)
    assert panel.poll() == {"dark_threshold": 30}
    assert pipe.process(frame, timestamp_ms=33).dark          # 기준 30 → 어두움


def test_save_yaml_splits_sections(tmp_path):
    values = tuning.snapshot(Pipeline({}, lazy=True), {"hold_seconds": 0.3})
    out = tuning.save_yaml(values, tmp_path / "dev.yaml")
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["preprocess"]["clahe_tile"] == 8 and isinstance(doc["preprocess"]["clahe_tile"], int)
    assert doc["preprocess"]["dark_threshold"] == 60
    assert doc["lesson"]["hold_seconds"] == pytest.approx(0.3) and doc["lesson"]["judge_enter"] == 70


def test_lesson_runner_uses_judge_params():
    targets = load_targets()
    r = LessonRunner([get_item("ko-s-a")], targets, neutral_width=0.55, prompt_seconds=0.0,
                     judge_enter=80, judge_exit=90, judge_alpha=0.2, hold_frames=3)
    r.start(0.0)
    r.feed(None, None, 0.01)  # 듣기 → 시도
    j = r._judge
    assert (j.enter, j.exit, j.alpha, j.hold_frames) == (80, 80, 0.2, 3)  # exit 는 enter 이하로

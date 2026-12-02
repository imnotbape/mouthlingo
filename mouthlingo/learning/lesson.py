"""레슨 진행기: 무표정 보정 → 문항 제시(예시 음성이 끝난 뒤 시작) → 시도 → 결과.

UI(Qt)와 분리된 순수 파이썬 상태 기계라서 합성 특징으로 테스트할 수 있다.
UI는 프레임마다 feed() 를 부르고, phase 와 반환된 이벤트를 보고 화면을 바꾼다.

레벨별 채점
    Lv1 개별 소리 : SoundJudge(히스테리시스 + hold_seconds 초 유지)로 실시간 판정.
                    유지 시간은 실제 FPS 로 프레임 수로 바꿔 쓴다 (FPS 가 낮아도 같은 0.2초).
                    통과하면 바로 끝. sound_timeout 초가 지나면 그동안 최고 점수로 끝내되,
                    핵심 입모양까지 맞춰 유지하지 못한 것이므로 최대 69점(아쉬움)으로 제한한다.
    Lv2 단어 / Lv3 문장 : 음절 수 × seconds_per_syllable 초 동안 특징을 모은 뒤 score_word(DTW).
                    핵심 입모양(예: f 의 치아)을 하나라도 놓치면 점수가 높아도 최대 69점(아쉬움).
                    그 시간을 viseme 수로 나눠 화면 가이드가 차례로 넘어간다.
                    Lv2 단어는 data/words.json 의 핵심 위치만 핵심으로 본다 (문장은 모든 위치).
                    영어 단어는 CMU 사전 음소 단위로 채점해(phoneme_score) "/f/ (F) 구간: ..."처럼
                    어느 음소 구간을 어떻게 고칠지 알려 준다.
                    같은 시계열의 입 벌림으로 FFT 리듬 점수(vision.rhythm)도 따로 낸다.
    흐린 프레임(blurry=True) : 채점하지 않고 건너뛴다. Lv1 유지 시간은 끊지도 늘리지도 않는다.
                    흐려서 쓸 프레임이 없었으면 결과를 "화면이 흐려요"로 남긴다 (얼굴 없음과 구분).

레벨 진행
    한 레슨에서 pass_to_clear(기본 2)개 문항을 통과하면 결과 다음에 LEVEL_CLEAR 가 된다 (한 번만).
    UI 는 "다음 레벨로" 또는 "이 레벨 더 풀기"(continue_level)를 고른다.
    통과 못 한 문항은 복습 큐에 들어가 같은 레벨 안에서 다시 나온다 (다른 레벨 오답은 끼지 않음).
    skip() 은 PROMPT·ATTEMPT 중에 문항을 건너뛴다: 점수 기록 없이 복습 큐에만 오답으로 넣는다.

문항의 입모양 이름(open, spread, round ...)은 VISEME_SOUNDS 로 data/targets.json 의
소리 id(ko:a, en:f ...)에 대응시킨다. Lv1 문항은 ITEM_SOUNDS 로 더 정확한 소리를 고르고,
Lv2 단어는 문항에 담긴 소리 순서(Item.sounds, words.json · 영어는 CMU 사전)를 그대로 쓴다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from mouthlingo.learning.coaching import Coaching, HintTracker, coach_sound, coach_word
from mouthlingo.learning.items import Item
from mouthlingo.learning.levels import Grade, Level, grade_score
from mouthlingo.learning.phoneme_score import PhonemeWordScore, score_phonemes
from mouthlingo.learning.review import ReviewQueue
from mouthlingo.vision.decision import (
    FEATURE_NAMES, MouthFeatures, SoundJudge, SoundScore, SoundTarget, score_sound, score_word,
)
from mouthlingo.vision.features import NeutralCalibration
from mouthlingo.vision.rhythm import RhythmScore, score_rhythm

FEATURE_LABELS = {"opening": "입 벌림", "width": "입 폭", "roundness": "입술 둥글기",
                  "teeth": "치아·아랫입술"}

# 입모양 이름 → 언어별 목표 소리 id
VISEME_SOUNDS = {
    "ko": {"open": "ko:a", "spread": "ko:i", "round": "ko:o", "neutral": "ko:eo",
           "closed": "ko:m"},
    "ja": {"open": "ja:a", "spread": "ja:i", "round": "ja:o", "neutral": "ja:u",
           "closed": "ja:m"},
    "en": {"open": "en:aa", "spread": "en:i", "round": "en:uw", "neutral": "en:ih",
           "closed": "en:p", "teeth_on_lip": "en:f", "tongue_teeth": "en:th",
           "teeth_close": "en:s", "lip_round_r": "en:r", "tongue_up": "en:l"},
}

# Lv1 문항 → 소리 id (입모양 이름보다 정확한 목표가 있을 때)
ITEM_SOUNDS = {
    "ko-s-a": "ko:a", "ko-s-i": "ko:i", "ko-s-u": "ko:u", "ko-s-eu": "ko:eu",
    "ko-s-o": "ko:o", "ko-s-eo": "ko:eo",
    "ja-s-a": "ja:a", "ja-s-i": "ja:i", "ja-s-u": "ja:u", "ja-s-e": "ja:e", "ja-s-o": "ja:o",
    "en-s-f": "en:f", "en-s-p": "en:p", "en-s-v": "en:v", "en-s-b": "en:b",
    "en-s-th": "en:th", "en-s-s": "en:s", "en-s-l": "en:l", "en-s-r": "en:r",
}


def item_sounds(item: Item, targets: dict[str, SoundTarget]) -> list[str]:
    """문항의 목표 소리 id 목록. 대응이 없으면 KeyError."""
    if item.sounds:  # Lv2 단어: words.json(영어는 CMU 사전)으로 정한 소리 순서
        sounds = list(item.sounds)
    elif item.level == Level.SOUND and item.id in ITEM_SOUNDS:
        sounds = [ITEM_SOUNDS[item.id]]
    else:
        table = VISEME_SOUNDS[item.language]
        sounds = [table[v] for v in item.key_visemes]
    missing = [s for s in sounds if s not in targets]
    if missing:
        raise KeyError(f"targets.json 에 없는 소리: {missing}")
    return sounds


class Phase(str, Enum):
    IDLE = "idle"
    CALIBRATING = "calibrating"  # 무표정 입 폭 모으는 중
    PROMPT = "prompt"            # 문항 보여 주고 듣는 중 (잠시 뒤 자동 시작)
    ATTEMPT = "attempt"          # 따라 하는 중
    RESULT = "result"            # 점수 표시, 다음/다시 기다림
    LEVEL_CLEAR = "level_clear"  # 이 레벨 통과 (다음 레벨로 / 이 레벨 더 풀기 기다림)
    DONE = "done"                # 레슨 끝

BLURRY_LABEL = "화면이 흐려요"
NO_FACE_LABEL = "얼굴 인식"


@dataclass
class AttemptResult:
    """시도 한 번의 결과 (storage.record_attempt 에 그대로 넘길 수 있는 값)."""

    item: Item
    score: float
    grade: Grade
    wrong_segment: str | None
    review_cleared: bool = False
    features: dict = field(default_factory=dict)  # 숫자만 (평균 특징 등)
    detail: str = ""
    rhythm: RhythmScore | None = None  # Lv2·3 FFT 리듬 (비교할 수 없으면 None)
    coaching: Coaching | None = None  # 소리별로 무엇을 어떻게 고칠지


_SMALL_KANA = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")
_KANA = re.compile(r"[぀-ゟ゠-ヿ]")
_KANJI = re.compile(r"[一-鿿]")
_EN_VOWELS = re.compile(r"[aeiouy]+")


def count_syllables(item: Item, n_visemes: int = 0) -> int:
    """문항의 음절 수 (단어·문장 시간 계산용 근사).

    한국어: 한글 글자 수. 일본어: 가나 박자 수(작은 ゃ 등은 빼고), 한자는 글자당 2박으로 어림.
    영어: 단어마다 모음 묶음 수(끝의 묵음 e 는 뺌). 못 세면 viseme 2개를 1음절로 본다.
    """
    text = item.text or ""
    n = 0
    if item.language == "ko":
        n = sum(1 for ch in text if "가" <= ch <= "힣")
    elif item.language == "ja":
        n = sum(1 for ch in text if _KANA.match(ch) and ch not in _SMALL_KANA)
        n += 2 * len(_KANJI.findall(text))
    elif item.language == "en":
        for word in re.findall(r"[a-z']+", text.lower()):
            k = len(_EN_VOWELS.findall(word))
            if word.endswith("e") and not word.endswith(("le", "ee")) and k > 1:
                k -= 1
            n += max(k, 1)
    if n <= 0:
        n = max(1, round(n_visemes / 2))
    return n


class LessonRunner:
    """레슨 한 번(같은 언어·레벨 문항들)을 진행한다.

    시간 인자(now)는 초 단위 실수(time.perf_counter 등)를 바깥에서 넣는다.
    """

    # 아래 기본값은 테스트용. 앱은 configs/default.yaml 의 lesson 값을 넘긴다
    # (진입 70 / 이탈 60, 유지 0.2초, 소리 최대 10초, 음절당 3초, 레벨 통과 2문제)
    def __init__(self, items: list[Item], targets: dict[str, SoundTarget],
                 review: ReviewQueue | None = None, neutral_width: float | None = None,
                 calib_seconds: float = 1.5, prompt_seconds: float = 1.5,
                 sound_timeout: float = 8.0, hold_frames: int = 10,
                 seconds_per_viseme: float = 0.7, extra_reviews: int = 3,
                 judge_enter: float = 70.0, judge_exit: float = 60.0, judge_alpha: float = 0.4,
                 hold_seconds: float | None = None, seconds_per_syllable: float | None = None,
                 pass_to_clear: int = 2):
        if not items:
            raise ValueError("레슨 문항이 없습니다")
        self.items = list(items)
        self.targets = targets
        self.review = review or ReviewQueue()
        self.calibration = NeutralCalibration(calib_seconds)
        if neutral_width is not None:
            self.calibration.value = float(neutral_width)
        self.prompt_seconds = prompt_seconds
        # 예시 음성이 나오는 동안은 듣기 단계에 머문다 (UI 가 재생 끝에 release_prompt 를 부름).
        # 재생이 끝나지 않는 경우를 대비해 max_listen_seconds 가 지나면 그냥 시작한다.
        self.hold_prompt = False
        self.after_audio_seconds = 0.6
        self.max_listen_seconds = 20.0
        self.sound_timeout = sound_timeout
        self.hold_frames = hold_frames
        self.seconds_per_viseme = seconds_per_viseme
        # 값이 있으면 위 두 값 대신 쓴다: 유지는 초 단위(FPS 로 프레임 수 환산), 단어는 음절당 초
        self.hold_seconds = hold_seconds
        self.seconds_per_syllable = seconds_per_syllable
        self._frame_dt = 1 / 30  # 프레임 간격 EMA (유지 시간 → 프레임 수 환산용)
        self._last_now: float | None = None
        # SoundJudge 히스테리시스 설정 (개발 모드 슬라이더로 바꿀 수 있음, 다음 시도부터 반영)
        self.judge_enter = judge_enter
        self.judge_exit = judge_exit
        self.judge_alpha = judge_alpha
        self.extra_reviews = extra_reviews
        self.max_turns = len(self.items) + extra_reviews
        self.pass_to_clear = max(1, int(pass_to_clear))
        self.level_cleared = False   # 이번 레슨에서 레벨 통과 조건을 채웠는지
        self._clear_shown = False    # LEVEL_CLEAR 화면을 이미 보여 줬는지 (한 번만)
        self.skipped: list[str] = []  # 건너뛴 문항 id

        self.phase = Phase.IDLE
        self.current: Item | None = None
        self.sounds: list[str] = []
        self.remaining = [it.id for it in self.items]
        self.turns = 0
        self.results: list[AttemptResult] = []
        self.last_result: AttemptResult | None = None
        self.live_score = 0.0
        self.hold_progress = 0.0
        self._by_id = {it.id: it for it in self.items}
        self._t0 = 0.0
        self._judge: SoundJudge | None = None
        self._best = 0.0
        self._seq: list[MouthFeatures] = []
        self._seq_t: list[float] = []  # _seq 각 프레임의 시도 시작 후 시각 (리듬 FFT 용)
        self._key_miss: str | None = None  # Lv1: 점수는 통과선인데 핵심 입모양이 틀린 특징
        self._last_raw: SoundScore | None = None  # Lv1: 마지막으로 채점한 프레임 (흐린 채 시간이 끝날 때 씀)
        self._blurry_frames = 0  # 이번 시도에서 흐려서 건너뛴 프레임 수 (얼굴 없음과 구분용)
        # 연습 중 한 줄 코칭 힌트 (UI 가 ATTEMPT 동안 보여 줌)
        self.live_hint = ""
        self._hint = HintTracker()

    # ------------------------------------------------------------ 상태 조회
    @property
    def neutral_width(self) -> float | None:
        return self.calibration.value

    @property
    def passed_count(self) -> int:
        """이번 레슨에서 통과한 서로 다른 문항 수."""
        return len({r.item.id for r in self.results if r.grade == Grade.PASS})

    @property
    def is_word(self) -> bool:
        return self.current is not None and self.current.level != Level.SOUND

    @property
    def progress(self) -> float:
        """레슨 진행도 0~1 (푼 문항 수 기준)."""
        done = len(self.items) - len(self.remaining)
        return done / len(self.items)

    @property
    def syllables(self) -> int:
        if self.current is None:
            return 0
        return count_syllables(self.current, len(self.sounds))

    @property
    def viseme_seconds(self) -> float:
        """단어·문장에서 가이드 입모양 하나에 주는 시간."""
        if self.seconds_per_syllable and self.sounds:
            return self.seconds_per_syllable * self.syllables / len(self.sounds)
        return self.seconds_per_viseme

    def attempt_duration(self) -> float:
        if self.is_word:
            return self.viseme_seconds * len(self.sounds) + 0.8  # 앞뒤 준비 0.4초씩
        return self.sound_timeout

    def hold_frames_now(self) -> int:
        """지금 FPS 기준 유지 프레임 수."""
        if self.hold_seconds is None:
            return self.hold_frames
        return max(1, int(round(self.hold_seconds / max(self._frame_dt, 1e-3))))

    def time_left(self, now: float) -> float:
        if self.phase == Phase.ATTEMPT:
            return max(0.0, self.attempt_duration() - (now - self._t0))
        if self.phase == Phase.PROMPT:
            if self.hold_prompt:
                return self.prompt_seconds
            return max(0.0, self.prompt_seconds - (now - self._t0))
        return 0.0

    def current_index(self, now: float) -> int:
        """지금 따라 해야 할 viseme 위치. 단어는 시간에 따라 넘어간다."""
        if not (self.is_word and self.phase == Phase.ATTEMPT) or not self.sounds:
            return 0
        k = int((now - self._t0 - 0.4) / self.viseme_seconds)  # 앞 0.4초는 준비 (rhythm.LEAD_SECONDS)
        return int(np.clip(k, 0, len(self.sounds) - 1))

    def current_target(self, now: float) -> np.ndarray | None:
        """화면에 겹쳐 그릴 목표 입모양 평균."""
        if self.current is None or self.phase not in (Phase.PROMPT, Phase.ATTEMPT):
            return None
        return self.targets[self.sounds[self.current_index(now)]].mean

    # ------------------------------------------------------------ 진행
    def start(self, now: float) -> Phase:
        if self.calibration.done:
            self._next_item(now)
        else:
            self.calibration.reset()
            self.phase = Phase.CALIBRATING
            self._t0 = now
        return self.phase

    def recalibrate(self, now: float) -> None:
        self.calibration.reset()
        self.phase = Phase.CALIBRATING
        self._t0 = now

    def _next_item(self, now: float) -> None:
        reviews = self.review.count_in(self._by_id)  # 이번 레슨(레벨) 문항의 오답만
        if self.turns >= self.max_turns or (not self.remaining and reviews == 0):
            self.phase, self.current = Phase.DONE, None
            return
        item_id = self.review.next_item(self.remaining, allowed=self._by_id)
        if item_id is None or item_id not in self._by_id:
            self.phase, self.current = Phase.DONE, None
            return
        self.current = self._by_id[item_id]
        self.sounds = item_sounds(self.current, self.targets)
        self._begin_prompt(now)

    def _begin_prompt(self, now: float) -> None:
        self.phase = Phase.PROMPT
        self.hold_prompt = False
        self._t0 = now
        self.live_score = 0.0
        self.hold_progress = 0.0

    def _begin_attempt(self, now: float) -> None:
        self.phase = Phase.ATTEMPT
        self._t0 = now
        self._best = 0.0
        self._seq = []
        self._seq_t = []
        self._key_miss = None
        self._last_raw = SoundScore(0.0, "retry", False, np.full(len(FEATURE_NAMES), np.inf), "opening")
        self._blurry_frames = 0
        self._judge = None
        self._hint.reset()
        self.live_hint = ""
        if not self.is_word:
            self._judge = SoundJudge(self.targets[self.sounds[0]],
                                     enter=self.judge_enter,
                                     exit=min(self.judge_exit, self.judge_enter),
                                     hold_frames=self.hold_frames_now(), alpha=self.judge_alpha)

    def retry(self, now: float) -> None:
        """같은 문항을 다시 한다 (결과 화면에서)."""
        if self.current is not None:
            self._begin_prompt(now)

    def next(self, now: float) -> Phase:
        """결과 화면에서 다음 문항으로. 레벨 통과 조건을 처음 채웠으면 LEVEL_CLEAR 로 간다."""
        if self.level_cleared and not self._clear_shown:
            self._clear_shown = True
            self.phase = Phase.LEVEL_CLEAR
            return self.phase
        self._next_item(now)
        return self.phase

    def continue_level(self, now: float) -> Phase:
        """레벨 통과 뒤 '이 레벨 더 풀기': 안 푼 문항 → 복습 문항 순서로 계속한다."""
        if self.phase != Phase.LEVEL_CLEAR:
            return self.phase
        # 남은 문항과 복습을 다 풀 수 있게 차례 제한을 늘린다
        self.max_turns = max(self.max_turns, self.turns + len(self.remaining)
                             + self.review.count_in(self._by_id) + self.extra_reviews)
        self._next_item(now)
        return self.phase

    def skip(self, now: float) -> Phase:
        """듣기·시도 중에 이 문항을 건너뛴다.

        점수(결과·DB)는 남기지 않고, 복습 큐에만 오답으로 넣어 이 레벨에서 나중에 다시 나오게 한다.
        """
        if self.current is None or self.phase not in (Phase.PROMPT, Phase.ATTEMPT):
            return self.phase
        item_id = self.current.id
        self.review.record(item_id, 0.0)
        self.skipped.append(item_id)
        if item_id in self.remaining:
            self.remaining.remove(item_id)
        self.turns += 1
        self._judge = None
        if self.level_cleared and not self._clear_shown:  # 통과 뒤 '다시 하기'에서 건너뛴 경우
            self._clear_shown = True
            self.phase = Phase.LEVEL_CLEAR
            return self.phase
        self._next_item(now)
        return self.phase

    def release_prompt(self, now: float) -> None:
        """예시 음성이 끝났다: after_audio_seconds 뒤에 시도를 시작한다."""
        if self.phase == Phase.PROMPT and self.hold_prompt:
            self.hold_prompt = False
            self._t0 = now - max(0.0, self.prompt_seconds - self.after_audio_seconds)

    def skip_prompt(self, now: float) -> None:
        """듣기 단계를 건너뛰고 바로 시작."""
        if self.phase == Phase.PROMPT:
            self._begin_attempt(now)

    def feed(self, lip, mouth: MouthFeatures | None, now: float,
             blurry: bool = False) -> str | None:
        """프레임 하나를 넣는다. 상태가 바뀌면 이벤트 이름을 돌려준다.

        blurry: 흐림 검사(FFT)에서 흐리다고 나온 프레임. 입모양을 믿을 수 없어 채점하지 않고 건너뛴다.
        이벤트: "calibrated", "attempt", "result"
        """
        # 프레임 간격을 EMA 로 재서 hold_seconds 를 프레임 수로 바꿀 때 쓴다
        if self._last_now is not None and 0 < now - self._last_now < 1.0:
            self._frame_dt = 0.9 * self._frame_dt + 0.1 * (now - self._last_now)
        self._last_now = now
        if self.phase == Phase.CALIBRATING:
            if self.calibration.add(lip, now):
                self._next_item(now)
                return "calibrated"
            return None

        if self.phase == Phase.PROMPT:
            if self.hold_prompt and now - self._t0 < self.max_listen_seconds:
                return None
            if now - self._t0 >= self.prompt_seconds:
                self._begin_attempt(now)
                return "attempt"
            return None

        if self.phase != Phase.ATTEMPT:
            return None

        elapsed = now - self._t0
        self.live_hint = self._hint.update(None if blurry else mouth,
                                           self.targets[self.sounds[self.current_index(now)]])
        if blurry:  # 흐린 프레임은 입모양을 믿을 수 없어 건너뛴다 (판정 상태·유지 시간은 그대로)
            self._blurry_frames += 1
            if elapsed >= self.attempt_duration():
                if self.is_word:
                    self._finish_word()
                else:
                    self._finish_sound(passed=False, raw=self._last_raw)
                return "result"
            return None
        if self.is_word:
            if mouth is not None:
                self._seq.append(mouth)
                self._seq_t.append(elapsed)
            if elapsed >= self.attempt_duration():
                self._finish_word()
                return "result"
            return None

        if mouth is not None:
            self._seq.append(mouth)
        self._judge.hold_frames = self.hold_frames_now()
        state = self._judge.update(mouth)
        self._last_raw = state.raw
        if mouth is not None and state.state == "holding" and not state.raw.key_ok:
            key = self._judge.target.key_index
            self._key_miss = FEATURE_NAMES[key[int(np.argmax(state.raw.z[key]))]]
        self.live_score = state.score
        self.hold_progress = state.progress
        if state.state == "holding" or state.state == "passed":
            self._best = max(self._best, state.score)
        else:  # 유지하지 못한 순간 점수는 통과선(70) 아래로 둔다
            self._best = max(self._best, min(state.score, 69.0))
        if state.state == "passed":
            self._finish_sound(passed=True, raw=state.raw)
            return "result"
        if elapsed >= self.sound_timeout:
            self._finish_sound(passed=False, raw=state.raw)
            return "result"
        return None

    # ------------------------------------------------------------ 채점 마무리
    def _record(self, score: float, wrong: str | None, features: dict, detail: str,
                rhythm: RhythmScore | None = None, coaching: Coaching | None = None) -> None:
        score = float(np.clip(score, 0.0, 100.0))
        cleared = self.review.record(self.current.id, score)
        if self.current.id in self.remaining:
            self.remaining.remove(self.current.id)
        self.turns += 1
        res = AttemptResult(self.current, score, grade_score(score), wrong, cleared,
                            features, detail, rhythm, coaching)
        self.results.append(res)
        self.last_result = res
        self.phase = Phase.RESULT
        if self.passed_count >= self.pass_to_clear:
            self.level_cleared = True

    def _no_frames_label(self) -> tuple[str, str]:
        """쓸 프레임이 없을 때 (틀린 곳, 설명). 흐려서 건너뛴 프레임이 더 많으면 흐림으로 본다."""
        if self._blurry_frames > 0 and self._blurry_frames >= len(self._seq):
            return BLURRY_LABEL, "화면이 흐려서 입모양을 잴 수 없었어요"
        return NO_FACE_LABEL, "얼굴이 충분히 보이지 않았어요"

    def _finish_sound(self, passed: bool, raw) -> None:
        # 통과하면 최소 70점. 시간이 끝났으면 유지하지 못한 것이므로 점수가 높아도 통과선(70) 아래
        # (예: f 에서 치아만 빼고 나머지를 맞추면 점수는 80점대지만 통과가 아님)
        score = max(self._best, 70.0) if passed else min(self._best, 69.0)
        target = self.targets[self.sounds[0]]
        wrong = None
        if not passed and self._key_miss is not None:
            wrong = FEATURE_LABELS[self._key_miss]
        elif not passed and np.all(np.isfinite(raw.z)):
            wrong = FEATURE_LABELS[raw.worst_feature]
        no_frames = None
        if not passed and wrong is None and not np.all(np.isfinite(raw.z)):
            no_frames = self._no_frames_label()
            wrong = no_frames[0]
        detail = "핵심 입모양 유지 성공" if passed else "시간 안에 입모양을 유지하지 못함"
        if no_frames is not None:
            detail = no_frames[1]
        if not passed and self._key_miss is not None:
            detail += f"\n핵심 입모양을 놓쳤어요: {target.label} ({FEATURE_LABELS[self._key_miss]})"
        coaching = coach_sound(self._seq, target, passed)
        self._record(score, wrong, {"z": np.round(raw.z, 3).tolist()} if np.all(np.isfinite(raw.z)) else {},
                     detail, coaching=coaching)

    def _score_phonemes(self, seq: np.ndarray) -> PhonemeWordScore | None:
        """영어 Lv2 단어면 CMU 음소 구간별로 채점한다. 아니면(또는 음소 계획이 화면 가이드와 다르면) None."""
        item = self.current
        if item.language != "en" or item.level != Level.WORD:
            return None
        try:
            res = score_phonemes(seq, item.text, self.targets, lexicon=_cached_lexicon())
        except (KeyError, ValueError):  # 사전에 없는 단어 등 → 일반 DTW 채점
            return None
        if res.plan.visemes != self.sounds or res.plan.key != list(item.key or []):
            return None
        return res

    def _finish_word(self) -> None:
        if len(self._seq) < max(5, len(self.sounds)):
            wrong, why = self._no_frames_label()
            self._record(0.0, wrong, {"frames": len(self._seq), "blurry": self._blurry_frames}, why)
            return
        seq = np.array([f.to_array() for f in self._seq])
        item = self.current
        key = list(item.key) if item.key is not None else list(range(len(self.sounds)))
        phon = self._score_phonemes(seq)
        if phon is not None:  # 영어 단어: CMU 음소 구간별 채점
            ws = phon.word_score
            labels = [fb.label for fb in phon.feedback]
        else:
            ws = score_word(seq, self.sounds, self.targets, key=key, word=item.id)
            labels = [s.label for s in ws.segments]
        worst = ws.worst_segment
        wrong = None
        if phon is not None and phon.worst is not None:
            wrong = phon.worst.label
        elif worst is not None and (not ws.passed or worst.score < 70):
            wrong = worst.label
        score = ws.score
        if not ws.key_ok:  # 핵심 입모양을 놓치면 점수가 높아도 통과선(70) 아래, 최대 "아쉬움"
            score = min(score, 69.0)
        feats = {"frames": len(seq), "mean": seq.mean(axis=0).round(4).tolist(),
                 "segments": [round(s.score, 1) for s in ws.segments]}
        detail = " / ".join(f"{lb} {s.score:.0f}" for lb, s in zip(labels, ws.segments))
        if phon is not None and phon.worst is not None:
            detail += f"\n{phon.worst.message}"
        if not ws.key_ok:
            missed = ", ".join(lb for lb, s in zip(labels, ws.segments) if s.key and not s.key_ok)
            detail += f"\n핵심 입모양을 놓쳤어요: {missed}"
        rhythm = score_rhythm(self._seq_t, seq[:, 0], self.sounds, self.targets,
                              self.viseme_seconds, self.attempt_duration())
        if rhythm is not None:
            feats["rhythm"] = rhythm.to_dict()
            detail += "\n" + rhythm.summary()
        self._record(score, wrong, feats, detail, rhythm, coach_word(seq, ws, self.targets))


_LEXICON = None  # CMU 사전 (처음 영어 단어를 채점할 때 한 번만 읽음)


def _cached_lexicon():
    global _LEXICON
    if _LEXICON is None:
        from mouthlingo.learning.lexicon import Lexicon
        _LEXICON = Lexicon.default()
    return _LEXICON


def summarize_live(mouth: MouthFeatures | None, target: SoundTarget) -> float:
    """단어 모드에서 화면에 보여 줄 현재 프레임 점수 (참고용)."""
    if mouth is None:
        return 0.0
    return score_sound(mouth, target).score


__all__ = ["AttemptResult", "FEATURE_LABELS", "FEATURE_NAMES", "ITEM_SOUNDS", "LessonRunner",
           "Phase", "VISEME_SOUNDS", "item_sounds", "summarize_live"]
